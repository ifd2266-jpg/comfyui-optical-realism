#!/usr/bin/env python3
"""
Sony FE 85mm f/1.4 GM video bokeh pipeline (iced-coffee pour clip).

Stages
  1. depth   : Depth Anything V2 ONNX depth cache  (depth_cache_dav2.py)
  2. prep    : temporally aligned disparity -> signed CoC maps, with
               - per-frame affine alignment of the relative depth to the clip
                 median (removes Depth-Anything scale/shift flicker)
               - focus locked on the centre glass label (constant over clip),
                 depth-of-field slab wide enough to hold falling ice + spout
               - strong temporal Gaussian smoothing applied to the CoC map
                 itself, with a "sharp-now" clamp so moving in-focus objects
                 never inherit stale blur
               - glass-rim band (y 34%..44%): one STATIC CoC map computed as a
                 temporal near-envelope (low percentile of CoC over the clip)
               - static temporal-median RGB guide (clip median frame)
  3. render  : layered circular-disc gather bokeh in linear light with
               specular boost (bloom) + highlight roll-off.
               Inside the rim band, defocused pixels are taken from the blurred
               static guide with a static alpha, so the blur along the rim is
               bit-identical in every frame (cannot move or breathe).

Usage
  python3 video_bokeh_85mm.py preview   # 3-frame grid + rim_test.mp4
  python3 video_bokeh_85mm.py full --width 1080
"""
import argparse
import json
import math
import os
import subprocess
import sys
import time

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d, minimum_filter1d

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from apply_optical_85mm import (disc_kernel, highlight_boost_linear,  # noqa: E402
                                highlight_rolloff, layered_bokeh, smoothstep,
                                thin_lens_coc_px, to_display, to_linear,
                                vignette)

HERE = os.path.dirname(os.path.abspath(__file__))
VIDEO = os.path.join(HERE, "renders", "input.mov")
CACHE = os.path.join(HERE, "renders", "cache")
OUT = os.path.join(HERE, "renders")
FPS = 60

P = dict(
    # focus lock regions (fractions of frame: x0, x1, y0, y1)
    label_roi=(0.27, 0.47, 0.47, 0.60),      # "MADE JUST FOR YOU" label
    spout_roi=(0.36, 0.58, 0.16, 0.30),      # pitcher / spout above the glass
    rim_band=(0.34, 0.44),                    # stationary transparent rim band
    rim_feather=0.025,
    bg_radius_frac=0.026,      # background disc radius as fraction of width
    fg_scale=0.35,             # foreground bokeh = 35% of equivalent background
    tol_front=0.05,            # DOF slab in front of focus (disparity units)
    back_margin=0.04,          # extra slab behind the spout depth
    coc_sigma_t=8.0,           # temporal Gaussian on CoC (frames @60fps)
    sharp_now_slack=0.10,      # fraction of background CoC
    sharp_now_window=7,        # temporal near-envelope for the clamp (frames)
    near_dilate=2,             # spatial near-envelope (px @518)
    subject_col=(0.18, 0.80, 0.0, 0.76),  # pour column: glass + spout + ice path
    subject_dilate=6,          # stronger near-envelope inside the pour column
    dyn_thresh=0.035,          # |frame - median guide| marking a moving object
    rim_percentile=15,         # temporal near-envelope percentile for rim band
    bloom_threshold=0.80,
    bloom_gain=2.5,
    rolloff=4.0 / 3.0,
    vignette=0.06,
)


# ----------------------------------------------------------------------------
# video I/O
# ----------------------------------------------------------------------------
def probe(video):
    o = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets",
        "-show_entries", "stream=width,height,nb_read_packets", "-of", "json", video]))
    s = o["streams"][0]
    return int(s["width"]), int(s["height"]), int(s["nb_read_packets"])


def read_frames(video, w, h, start=0, count=None, step=1):
    """Yield (index, uint8 RGB HxWx3) frames scaled to w x h, frame-accurate."""
    sel = f"gte(n\\,{start})"
    if count is not None:
        sel += f"*lt(n\\,{start + count})"
    if step > 1:
        sel += f"*not(mod(n-{start}\\,{step}))"
    cmd = ["ffmpeg", "-v", "error", "-i", video, "-vf",
           f"select={sel},scale={w}:{h}:flags=lanczos", "-vsync", "0",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    fb = w * h * 3
    i = start
    while True:
        b = p.stdout.read(fb)
        if len(b) < fb:
            break
        yield i, np.frombuffer(b, np.uint8).reshape(h, w, 3)
        i += step
    p.stdout.close()
    p.wait()


class Writer:
    def __init__(self, path, w, h, fps=FPS, crf=16):
        self.p = subprocess.Popen([
            "ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", "-c:v", "libx264",
            "-preset", "slow", "-crf", str(crf), "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", path], stdin=subprocess.PIPE)

    def write(self, rgb):
        self.p.stdin.write(np.ascontiguousarray(rgb).tobytes())

    def close(self):
        self.p.stdin.close()
        self.p.wait()


# ----------------------------------------------------------------------------
# stage 2: CoC preparation (at depth resolution, all frames)
# ----------------------------------------------------------------------------
def roi(a, r):
    h, w = a.shape[-2:]
    x0, x1, y0, y1 = r
    return a[..., int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)]


def prepare_coc():
    path = os.path.join(CACHE, "coc_maps.npz")
    if os.path.exists(path):
        z = np.load(path)
        return z["coc"], z["coc_rim"], json.loads(str(z["meta"]))
    t0 = time.time()
    D = np.load(os.path.join(CACHE, "depth_raw.npy")).astype(np.float32)  # N,518,518
    n = D.shape[0]

    # -- 1) temporal affine alignment to the clip-median disparity ------------
    ref = np.median(D[::2], axis=0)
    A = np.empty_like(D)
    for i in range(n):
        d = D[i].ravel()
        r = ref.ravel()
        m = np.ones_like(d, bool)
        for _ in range(3):                      # robust re-weighted LSQ
            X = np.stack([d[m], np.ones(m.sum(), np.float32)], 1)
            a, b = np.linalg.lstsq(X, r[m], rcond=None)[0]
            res = np.abs(a * d + b - r)
            m = res < max(np.percentile(res, 60), 1e-3)
        A[i] = a * D[i] + b
    lo, hi = np.percentile(ref, 1), np.percentile(ref, 99.5)
    A = (A - lo) / (hi - lo)
    refn = (ref - lo) / (hi - lo)

    # -- 2) focus lock: constant over the whole clip ---------------------------
    d_focus = float(np.median(roi(A, P["label_roi"])))
    d_spout = float(np.percentile(roi(A[:240], P["spout_roi"]), 30))
    tol_back = max(d_focus - d_spout + P["back_margin"], 0.06)
    d_bg = float(np.percentile(refn, 3))
    # scale so the far background lands at bg_radius_frac of the frame width
    # (radius expressed in "518-px" units here; scaled at render time)
    bg_r518 = P["bg_radius_frac"] * 518
    max_coc = bg_r518 / max(d_focus - d_bg - tol_back, 1e-3)

    # -- 3) spatial near-envelope (sharp subject silhouettes) + per-frame CoC ---
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * P["near_dilate"] + 1,) * 2)
    ks = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * P["subject_dilate"] + 1,) * 2)
    col = np.zeros((518, 518), np.float32)
    x0, x1, y0, y1 = P["subject_col"]
    col[int(y0 * 518):int(y1 * 518), int(x0 * 518):int(x1 * 518)] = 1
    col = cv2.GaussianBlur(col, (0, 0), 8)
    C = np.empty_like(A)
    for i in range(n):
        g = cv2.GaussianBlur(A[i], (0, 0), 1.2)
        disp = cv2.dilate(g, k) * (1 - col) + cv2.dilate(g, ks) * col
        C[i] = thin_lens_coc_px(disp, d_focus, max_coc, P["fg_scale"],
                                P["tol_front"], tol_back)
    C = np.clip(C, -bg_r518 * 1.6, bg_r518 * 1.6)

    # -- 4) strong temporal smoothing of the CoC map itself ---------------------
    Cs = gaussian_filter1d(C, P["coc_sigma_t"], axis=0, mode="nearest")
    slack = P["sharp_now_slack"] * bg_r518
    abss = np.abs(Cs)
    # never let smoothing add blur to something that is in focus right now:
    # clamp to a short temporal near-envelope (min |CoC| over +-3 frames) so
    # fast objects (falling ice, pour stream) stay sharp despite the long filter
    absn = minimum_filter1d(np.abs(C), P["sharp_now_window"], axis=0, mode="nearest")
    lim = absn + slack
    Cs = np.where(abss > lim, np.sign(Cs) * lim, Cs)
    # light spatial smoothing so the radius field has no pixel-level texture
    for i in range(n):
        Cs[i] = cv2.GaussianBlur(Cs[i], (0, 0), 1.0)

    # -- 5) rim band: static temporal near-envelope ------------------------------
    # low percentile of |CoC| over the clip == "nearest the pixel ever is";
    # one 2-D map shared by every frame -> zero temporal change.
    coc_rim = np.percentile(np.abs(C), P["rim_percentile"], axis=0).astype(np.float32)
    coc_rim = cv2.GaussianBlur(coc_rim, (0, 0), 1.0)

    meta = dict(d_focus=d_focus, d_spout=d_spout, tol_back=tol_back, d_bg=d_bg,
                max_coc_518=max_coc, bg_r518=bg_r518)
    np.savez(path, coc=Cs.astype(np.float16), coc_rim=coc_rim, meta=json.dumps(meta))
    print("CoC prep", f"{time.time() - t0:.1f}s", meta)
    return Cs.astype(np.float16), coc_rim, meta


# ----------------------------------------------------------------------------
# static temporal-median RGB guide
# ----------------------------------------------------------------------------
def median_guide(w, h, n, step=4):
    path = os.path.join(CACHE, f"median_guide_{w}x{h}.png")
    if os.path.exists(path):
        return cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
    frames = np.stack([f for _, f in read_frames(VIDEO, w, h, 0, n, step)])
    g = np.empty((h, w, 3), np.uint8)
    for y in range(0, h, 64):
        g[y:y + 64] = np.median(frames[:, y:y + 64], axis=0).astype(np.uint8)
    cv2.imwrite(path, cv2.cvtColor(g, cv2.COLOR_RGB2BGR))
    return g


# ----------------------------------------------------------------------------
# stage 3: rendering
# ----------------------------------------------------------------------------
class Renderer:
    def __init__(self, w, h, n, y0=0, y1=None):
        """Render frames of size w x h; optionally only rows y0:y1 (ROI)."""
        self.w, self.h, self.n = w, h, n
        self.coc, self.coc_rim, self.meta = prepare_coc()
        self.scale = w / 518.0
        self.rmax = self.meta["bg_r518"] * self.scale * 1.6
        pad = int(math.ceil(self.rmax)) + 8
        self.y0, self.y1 = y0, (h if y1 is None else y1)
        self.py0, self.py1 = max(0, self.y0 - pad), min(h, self.y1 + pad)

        # rim band blend weight (full-frame rows)
        yy = (np.arange(h, dtype=np.float32) + 0.5) / h
        b0, b1 = P["rim_band"]
        f = P["rim_feather"]
        wb = np.minimum(smoothstep((yy - (b0 - f)) / f), smoothstep(((b1 + f) - yy) / f))
        self.wband = wb[self.py0:self.py1, None]

        # static rim products: CoC, alpha, blurred guide (computed once)
        rim = self.up(self.coc_rim)
        self.rim_alpha = smoothstep(rim / 1.5)[..., None]
        guide = median_guide(w, h, n)[self.py0:self.py1].astype(np.float32) / 255
        self.guide = guide
        glin = highlight_boost_linear(to_linear(guide), P["bloom_threshold"], P["bloom_gain"])
        self.guide_blur = layered_bokeh(glin, rim)
        self.vig = vignette(np.ones((h, w, 3), np.float32), P["vignette"])[self.py0:self.py1]

    def up(self, m518):
        m = cv2.resize(m518.astype(np.float32), (self.w, self.h), interpolation=cv2.INTER_CUBIC)
        return m[self.py0:self.py1] * self.scale

    def render(self, idx, rgb_u8):
        img = rgb_u8[self.py0:self.py1].astype(np.float32) / 255
        lin0 = to_linear(img)
        cs = self.up(self.coc[idx])                     # signed radius (px)

        # foreground blur spreads across its own silhouette edge (scatter-like)
        fg = np.clip(-cs, 0, None)
        coc = np.abs(cs)
        if fg.max() > 0.5:
            r = int(math.ceil(fg.max()))
            fgd = cv2.dilate(fg, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2))
            coc = np.maximum(coc, cv2.GaussianBlur(fgd, (0, 0), r / 2 + 0.5))

        lin = highlight_boost_linear(lin0, P["bloom_threshold"], P["bloom_gain"])
        out = layered_bokeh(lin, coc)
        # razor-sharp where in focus (exact source pixels, no boost)
        a = smoothstep(coc / 1.5)[..., None]
        out = lin0 + (out - lin0) * a

        # rim band: static guide blur with static alpha.  Where a moving
        # in-focus object (ice, stream, spout) covers the band, the frame
        # differs from the median guide -> keep the live sharp pixel instead
        # of painting the static background over it.
        diff = cv2.GaussianBlur(np.abs(img - self.guide).max(-1), (0, 0), 2.0)
        dyn = smoothstep((diff - P["dyn_thresh"]) / P["dyn_thresh"])
        dyn = cv2.dilate(dyn, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
        ra = self.rim_alpha * (1.0 - dyn[..., None])
        rim_out = lin0 + (self.guide_blur - lin0) * ra
        wb = self.wband[..., None]
        out = out + (rim_out - out) * wb
        alpha = a + (ra - a) * wb

        # highlight roll-off acts on the defocused (bloomed) light only, so the
        # in-focus subject keeps its exact tonality
        d0 = to_display(lin0)
        disp = d0 + (highlight_rolloff(to_display(out), P["rolloff"]) - d0) * alpha
        disp = np.clip(disp * self.vig, 0, 1)
        o = (disp * 255 + 0.5).astype(np.uint8)
        return o[self.y0 - self.py0:self.y1 - self.py0]


def label(img, text):
    img = img.copy()
    s = max(img.shape[1] / 1080, 0.4)
    cv2.putText(img, text, (int(16 * s), int(44 * s)), cv2.FONT_HERSHEY_SIMPLEX,
                1.1 * s, (0, 0, 0), int(5 * s), cv2.LINE_AA)
    cv2.putText(img, text, (int(16 * s), int(44 * s)), cv2.FONT_HERSHEY_SIMPLEX,
                1.1 * s, (255, 255, 255), int(2 * s), cv2.LINE_AA)
    return img


# ----------------------------------------------------------------------------
def cmd_preview(a):
    W0, H0, n = probe(VIDEO)
    w = a.width
    h = int(round(H0 * w / W0 / 2)) * 2
    R = Renderer(w, h, n)

    # 1) 3-frame grid: before (top) / after (bottom)
    tops, bots = [], []
    for t in (0.5, 3.0, 6.5):
        i = int(round(t * FPS))
        _, f = next(read_frames(VIDEO, w, h, i, 1))
        t0 = time.time()
        o = R.render(i, f)
        print(f"frame {i} rendered in {time.time() - t0:.1f}s")
        cv2.imwrite(os.path.join(OUT, f"preview_{t:.1f}s.png"), cv2.cvtColor(o, cv2.COLOR_RGB2BGR))
        tops.append(label(f, f"original {t:.1f}s"))
        bots.append(label(o, f"85mm f/1.4 GM {t:.1f}s"))
    grid = np.vstack([np.hstack(tops), np.hstack(bots)])
    gs = 0.5 if w >= 1080 else 1.0
    grid = cv2.resize(grid, None, fx=gs, fy=gs, interpolation=cv2.INTER_AREA)
    cv2.imwrite(os.path.join(OUT, "preview_grid.jpg"), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR),
                [cv2.IMWRITE_JPEG_QUALITY, 93])

    # 2) 2 s cropped rim-stability clip (original over processed)
    y0 = int(h * 0.26) // 2 * 2
    y1 = int(h * 0.52) // 2 * 2
    Rc = Renderer(w, h, n, y0, y1)
    start = int(a.rim_start * FPS)
    cnt = 2 * FPS
    W = Writer(os.path.join(OUT, "rim_test.mp4"), w, 2 * (y1 - y0))
    origs, outs = [], []
    t0 = time.time()
    for i, f in read_frames(VIDEO, w, h, start, cnt):
        o = Rc.render(i, f)
        oc = f[y0:y1]
        bh = y1 - y0
        guides = o.copy()
        for frac in P["rim_band"]:   # mark rim band on the processed half
            yy = int(frac * h) - y0
            if 0 <= yy < bh:
                guides[yy:yy + 2, :24] = (255, 60, 60)
                guides[yy:yy + 2, -24:] = (255, 60, 60)
        W.write(np.vstack([label(oc, "original"), label(guides, "85mm f/1.4 GM")]))
        origs.append(oc[::2, ::2].astype(np.float32))
        outs.append(o[::2, ::2].astype(np.float32))
    W.close()
    print(f"rim clip {cnt} frames in {time.time() - t0:.0f}s")

    # jitter metric on the rim band, background pixels only (outside the glass)
    O, S = np.stack(outs), np.stack(origs)
    by0 = (int(P["rim_band"][0] * h) - y0) // 2
    by1 = (int(P["rim_band"][1] * h) - y0) // 2
    alpha = Rc.rim_alpha[(y0 - Rc.py0)::2][:O.shape[1], ::2, 0][by0:by1]
    # background pixels never touched by a moving object during the clip
    still = (np.abs(S[:, by0:by1] - Rc.guide[(y0 - Rc.py0)::2][:O.shape[1], ::2][by0:by1] * 255)
             .max(-1) < P["dyn_thresh"] * 255 * 0.5).all(0)
    bgm = (alpha > 0.98) & still
    dO = np.abs(np.diff(O[:, by0:by1], axis=0)).mean(-1)[:, bgm]
    dS = np.abs(np.diff(S[:, by0:by1], axis=0)).mean(-1)[:, bgm]
    rep = dict(rim_band_bg_pixels=int(bgm.sum()),
               processed_mean_abs_frame_delta=float(dO.mean()),
               processed_max_abs_frame_delta=float(dO.max()),
               original_mean_abs_frame_delta=float(dS.mean()))
    print(json.dumps(rep, indent=1))
    json.dump(rep, open(os.path.join(OUT, "rim_test_metrics.json"), "w"), indent=1)


def cmd_full(a):
    W0, H0, n = probe(VIDEO)
    w = a.width
    h = int(round(H0 * w / W0 / 2)) * 2
    R = Renderer(w, h, n)
    out = os.path.join(OUT, f"coffee_85mm_f1.4_{w}x{h}.mp4")
    tmp = out + ".video.mp4"
    W = Writer(tmp, w, h, crf=a.crf)
    t0 = time.time()
    for i, f in read_frames(VIDEO, w, h):
        W.write(R.render(i, f))
        if i % 20 == 0:
            print(f"{i}/{n} {(time.time() - t0) / (i + 1):.1f}s/frame", flush=True)
    W.close()
    subprocess.check_call(["ffmpeg", "-v", "error", "-y", "-i", tmp, "-i", VIDEO, "-map", "0:v",
                           "-map", "1:a?", "-c", "copy", "-shortest", out])
    os.remove(tmp)
    print("wrote", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["preview", "full"])
    ap.add_argument("--width", type=int, default=1080)
    ap.add_argument("--rim-start", type=float, default=2.0)
    ap.add_argument("--crf", type=int, default=16)
    cmd_preview(ap.parse_args()) if ap.parse_args().mode == "preview" else cmd_full(ap.parse_args())
