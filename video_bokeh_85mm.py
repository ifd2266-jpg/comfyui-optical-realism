#!/usr/bin/env python3
"""
Sony FE 85mm f/1.4 GM video bokeh pipeline (iced-coffee pour clip) -- v2.

Stages
  1. depth   : Depth Anything V2 ONNX depth cache (depth_cache_dav2.py) -- reused
  2. prep    : per-frame affine alignment of the relative depth to the clip
               median (removes Depth-Anything scale/shift flicker), focus locked
               on the glass label, slab back edge just behind the pitcher spout.
               Builds three disparity fields at depth resolution:
                 A_static : temporal median            (static scene)
                 A_dyn    : light temporal smoothing + "sharp now" envelope
                 m_always : low-percentile focus matte (pixels in focus all clip,
                            i.e. the glass body -> its walls can never flicker)
  3. render  : per frame
               - motion mask = |frame - static temporal-median RGB guide|
               - in-focus matte = max(m_always, lerp(m_static, m_now, motion)),
                 snapped to the RGB contour (guided filter), ~1px soft edge,
                 NO dilation (background outside the glass is never kept sharp)
               - CoC = lerp(CoC(A_static), CoC(A_dyn), motion), steep ramp
               - subject excluded, background colours + CoC push-pull inpainted
                 underneath it, circular f/1.4 disc gather in linear light with
                 specular bloom, soft-alpha composite, roll-off on defocus only
               - rim band (y 34..44%) and all static background: blurred static
                 guide, so the blur there is identical in every frame
               - no sharpening / micro-contrast anywhere

Usage
  python3 video_bokeh_85mm.py preview            # preview_v2.jpg + rim_test_v2.mp4
  python3 video_bokeh_85mm.py full --width 1080  # full clip
  options: --max-blur (bg disc radius / width), --dof-range (slab margin behind
           the spout, disparity units), --fg-ratio (foreground / max blur)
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
from scipy.ndimage import gaussian_filter1d

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from apply_optical_85mm import (coc_ramp_px, defocus_composite,  # noqa: E402
                                depth_edge_weight, focus_matte, foreground_over,
                                highlight_rolloff, refine_matte_contour, smoothstep,
                                to_display, to_linear, vignette)

HERE = os.path.dirname(os.path.abspath(__file__))
VIDEO = os.path.join(HERE, "renders", "input.mov")
CACHE = os.path.join(HERE, "renders", "cache")
OUT = os.path.join(HERE, "renders")
FPS = 60

P = dict(
    label_roi=(0.27, 0.47, 0.47, 0.60),      # "MADE JUST FOR YOU" label (x0,x1,y0,y1)
    spout_roi=(0.36, 0.58, 0.16, 0.30),      # pitcher spout above the glass
    rim_band=(0.34, 0.44),                    # stationary transparent rim band
    rim_feather=0.025,
    max_blur=0.050,            # background disc radius / frame width (v1: 0.026)
    dof_range=0.04,            # slab extends this far behind the spout (v1: ~0.04+soft ramp)
    tol_front=0.06,            # slab in front of the label
    slab_soft=0.012,           # half-width of the matte transition (disparity)
    gamma_back=0.55,           # <1: blur rises steeply right behind the subject
    fg_ratio=0.38,             # foreground (plate) blur / max blur
    d_fg_full=0.78,            # disparity where fg blur reaches fg_ratio (plate)
    m_always_pct=8,            # percentile for the always-in-focus matte
    dyn_thresh=0.035,          # |frame - median guide| marking a moving object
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




# ----------------------------------------------------------------------------
# stage 2: depth preparation (depth resolution, uses cached ONNX output)
# ----------------------------------------------------------------------------
def aligned_disparity():
    path = os.path.join(CACHE, "disp_aligned.npy")
    if os.path.exists(path):
        return np.load(path).astype(np.float32)
    D = np.load(os.path.join(CACHE, "depth_raw.npy")).astype(np.float32)
    ref = np.median(D[::2], axis=0)
    A = np.empty_like(D)
    for i in range(len(D)):
        d, r = D[i].ravel(), ref.ravel()
        m = np.ones_like(d, bool)
        for _ in range(3):                      # robust re-weighted LSQ
            X = np.stack([d[m], np.ones(m.sum(), np.float32)], 1)
            a, b = np.linalg.lstsq(X, r[m], rcond=None)[0]
            res = np.abs(a * d + b - r)
            m = res < max(np.percentile(res, 60), 1e-3)
        A[i] = a * D[i] + b
    lo, hi = np.percentile(ref, 1), np.percentile(ref, 99.5)
    A = (A - lo) / (hi - lo)
    np.save(path, A.astype(np.float16))
    return A


def prepare():
    A = aligned_disparity()
    d_focus = float(np.median(roi(A, P["label_roi"])))
    d_spout = float(np.percentile(roi(A[:240], P["spout_roi"]), 30))
    slab_back = d_spout - P["dof_range"]
    slab_front = d_focus + P["tol_front"]
    A_static = np.median(A, axis=0)
    d_bg = float(np.percentile(A_static, 3))
    # dynamic field: light temporal smoothing, but never farther than "now"
    # (moving in-focus objects -- ice, stream, spout -- stay sharp)
    A_dyn = np.maximum(gaussian_filter1d(A, 2.0, axis=0, mode="nearest"), A)
    M = focus_matte(A, slab_back, slab_front, P["slab_soft"])
    m_always = np.percentile(M, P["m_always_pct"], axis=0).astype(np.float32)
    meta = dict(d_focus=d_focus, d_spout=d_spout, slab_back=slab_back,
                slab_front=slab_front, d_bg=d_bg)
    print("prep", json.dumps(meta))
    return A_static, A_dyn, m_always, meta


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
        self.w, self.h, self.n = w, h, n
        self.A_static, self.A_dyn, m_always518, self.meta = prepare()
        self.s = w / 1080.0
        self.r_bg = P["max_blur"] * w
        self.r_fg = P["fg_ratio"] * self.r_bg
        pad = int(math.ceil(self.r_bg * 1.2)) + 16
        self.y0, self.y1 = y0, (h if y1 is None else y1)
        self.py0, self.py1 = max(0, y0 - pad), min(h, self.y1 + pad)
        mt = self.meta

        yy = (np.arange(h, dtype=np.float32) + 0.5) / h
        b0, b1 = P["rim_band"]
        f = P["rim_feather"]
        wb = np.minimum(smoothstep((yy - (b0 - f)) / f), smoothstep(((b1 + f) - yy) / f))
        self.wband = wb[self.py0:self.py1, None]

        self.guide = median_guide(w, h, n)[self.py0:self.py1].astype(np.float32) / 255
        As = self.up(self.A_static)
        self.coc_static = self.coc(As)
        self.edge_static = depth_edge_weight(As, self.s)
        self.m_always = refine_matte_contour(np.clip(self.up(m_always518), 0, 1), self.guide,
                                             self.s, edge=self.edge_static)
        m_st = refine_matte_contour(self.matte(As), self.guide, self.s, edge=self.edge_static)
        self.m_static = np.maximum(m_st, self.m_always)
        # static background bokeh from the temporal-median guide (computed once)
        glin = to_linear(self.guide)
        self.bg_static, _ = defocus_composite(glin, self.m_static, np.abs(self.coc_static),
                                              bloom=(P["bloom_threshold"], P["bloom_gain"]))
        self.vig = vignette(np.ones((h, w, 3), np.float32), P["vignette"])[self.py0:self.py1]

    # helpers ---------------------------------------------------------------
    def up(self, m518):
        m = cv2.resize(m518.astype(np.float32), (self.w, self.h), interpolation=cv2.INTER_LINEAR)
        return m[self.py0:self.py1]

    def coc(self, disp):
        mt = self.meta
        return coc_ramp_px(disp, mt["slab_back"], mt["slab_front"], mt["d_bg"], self.r_bg,
                           P["fg_ratio"], P["d_fg_full"], P["gamma_back"])

    def matte(self, disp):
        mt = self.meta
        return focus_matte(disp, mt["slab_back"], mt["slab_front"], P["slab_soft"])

    # per frame -------------------------------------------------------------
    def render(self, idx, rgb_u8):
        img = rgb_u8[self.py0:self.py1].astype(np.float32) / 255
        lin0 = to_linear(img)

        # motion mask vs. the static temporal-median guide
        diff = cv2.GaussianBlur(np.abs(img - self.guide).max(-1), (0, 0), 2.0 * self.s)
        dyn = smoothstep((diff - P["dyn_thresh"]) / P["dyn_thresh"])
        k = max(3, int(7 * self.s) | 1)
        dyn = cv2.GaussianBlur(cv2.dilate(dyn, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))),
                               (0, 0), 2.0 * self.s)

        Ad = self.up(self.A_dyn[idx])
        m_now = refine_matte_contour(self.matte(Ad), img, self.s,
                                     edge=depth_edge_weight(Ad, self.s))
        matte = np.maximum(self.m_always, self.m_static + (m_now - self.m_static) * dyn)
        coc_s = self.coc_static + (self.coc(Ad) - self.coc_static) * dyn

        # background: subject excluded + inpainted underneath, disc bokeh
        out, alpha = defocus_composite(lin0, matte, np.abs(coc_s),
                                       bloom=(P["bloom_threshold"], P["bloom_gain"]))
        # static regions (and always the rim band) use the static guide bokeh;
        # widen the motion mask by the blur radius so moving blur is not cut off
        rw = max(3, int(self.r_bg) | 1)
        dyn_w = cv2.GaussianBlur(cv2.dilate(dyn, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (rw, rw))),
                                 (0, 0), self.r_bg / 3)
        use_static = np.clip(1.0 - dyn_w, 0, 1)[..., None]
        use_static = use_static + (1.0 - use_static) * self.wband[..., None]
        bg_mix = self.bg_static + (out - self.bg_static) * (1.0 - use_static)
        m3 = matte[..., None]
        out = lin0 * m3 + bg_mix * (1.0 - m3)

        # foreground (plate / front table) spills softly over the subject
        fg_alpha = smoothstep(np.clip(-coc_s, 0, None) / max(self.r_fg * 0.5, 1e-3))
        out = foreground_over(out, lin0, fg_alpha, self.r_fg * 0.8, matte)

        # highlight roll-off on defocused light only; subject tonality untouched
        d0 = to_display(lin0)
        disp = d0 + (highlight_rolloff(to_display(out), P["rolloff"]) - d0) * alpha[..., None]
        disp = np.clip(disp * self.vig, 0, 1)
        o = (disp * 255 + 0.5).astype(np.uint8)
        return o[self.y0 - self.py0:self.y1 - self.py0]


def label(img, text):
    img = img.copy()
    s = max(img.shape[1] / 1080, 0.4)
    for col, th in (((0, 0, 0), 5), ((255, 255, 255), 2)):
        cv2.putText(img, text, (int(16 * s), int(44 * s)), cv2.FONT_HERSHEY_SIMPLEX,
                    1.1 * s, col, int(th * s), cv2.LINE_AA)
    return img


def dims(width):
    W0, H0, n = probe(VIDEO)
    return width, int(round(H0 * width / W0 / 2)) * 2, n


# ----------------------------------------------------------------------------
def cmd_preview(a):
    w, h, n = dims(a.width)
    R = Renderer(w, h, n)
    t = 3.0
    i = int(round(t * FPS))
    _, f = next(read_frames(VIDEO, w, h, i, 1))
    t0 = time.time()
    o = R.render(i, f)
    print(f"frame {i} rendered in {time.time() - t0:.1f}s")
    cv2.imwrite(os.path.join(OUT, "preview_v2_3.0s.png"), cv2.cvtColor(o, cv2.COLOR_RGB2BGR))
    sbs = np.hstack([label(f, "original 3.0s"), np.full((h, 8, 3), 255, np.uint8),
                     label(o, "85mm f/1.4 GM v2 3.0s")])
    cv2.imwrite(os.path.join(OUT, "preview_v2.jpg"), cv2.cvtColor(sbs, cv2.COLOR_RGB2BGR),
                [cv2.IMWRITE_JPEG_QUALITY, 94])

    # 2 s rim-stability clip, cropped (original over processed), no debug marks
    y0 = int(h * 0.26) // 2 * 2
    y1 = int(h * 0.52) // 2 * 2
    Rc = Renderer(w, h, n, y0, y1)
    start, cnt = int(a.rim_start * FPS), 2 * FPS
    W = Writer(os.path.join(OUT, "rim_test_v2.mp4"), w, 2 * (y1 - y0))
    outs, origs = [], []
    t0 = time.time()
    for i, f in read_frames(VIDEO, w, h, start, cnt):
        o = Rc.render(i, f)
        W.write(np.vstack([label(f[y0:y1], "original"), label(o, "85mm f/1.4 GM v2")]))
        outs.append(o.astype(np.float32))
        origs.append(f[y0:y1].astype(np.float32))
    W.close()
    print(f"rim clip {cnt} frames in {time.time() - t0:.0f}s")

    O, S = np.stack(outs), np.stack(origs)
    by0, by1 = int(P["rim_band"][0] * h) - y0, int(P["rim_band"][1] * h) - y0
    g = Rc.guide[y0 - Rc.py0:y1 - Rc.py0] * 255
    still = (np.abs(S - g).max(-1) < P["dyn_thresh"] * 255 * 0.5).all(0)
    mt = Rc.m_static[y0 - Rc.py0:y1 - Rc.py0]
    bgm = (mt < 0.01) & still
    bgm[:by0] = False
    bgm[by1:] = False
    edge = (mt > 0.02) & (mt < 0.98)
    edge[:by0] = False
    dO = np.abs(np.diff(O, axis=0)).mean(-1)
    dS = np.abs(np.diff(S, axis=0)).mean(-1)
    rep = dict(rim_band_bg_pixels=int(bgm.sum()),
               processed_bg_mean_abs_frame_delta=float(dO[:, bgm].mean()),
               processed_bg_max_abs_frame_delta=float(dO[:, bgm].max()),
               original_bg_mean_abs_frame_delta=float(dS[:, bgm].mean()),
               glass_contour_pixels=int(edge.sum()),
               processed_contour_mean_delta=float(dO[:, edge].mean()),
               original_contour_mean_delta=float(dS[:, edge].mean()),
               params={k: P[k] for k in ("max_blur", "dof_range", "fg_ratio", "gamma_back")})
    print(json.dumps(rep, indent=1))
    json.dump(rep, open(os.path.join(OUT, "rim_test_v2_metrics.json"), "w"), indent=1)


def cmd_full(a):
    w, h, n = dims(a.width)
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
    ap.add_argument("--max-blur", type=float, default=P["max_blur"])
    ap.add_argument("--dof-range", type=float, default=P["dof_range"])
    ap.add_argument("--fg-ratio", type=float, default=P["fg_ratio"])
    args = ap.parse_args()
    P.update(max_blur=args.max_blur, dof_range=args.dof_range, fg_ratio=args.fg_ratio)
    (cmd_preview if args.mode == "preview" else cmd_full)(args)
