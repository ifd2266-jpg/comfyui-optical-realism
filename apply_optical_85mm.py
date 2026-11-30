#!/usr/bin/env python3
"""
apply_optical_85mm.py -- standalone lens-physics functions extracted from
optical_realism.py (the ComfyUI "Optical Realism & Physics" node), rewritten in
pure NumPy/OpenCV so they run without ComfyUI or PyTorch.  Every function also
accepts torch tensors if PyTorch is installed (they are converted to NumPy).

Conventions
-----------
* Images are float32 HxWx3 in display (sRGB-ish, gamma 2.2) space, range 0..1.
* Linear light uses the node's pure gamma 2.2 model (``x ** 2.2``).
* Depth-like maps are HxW float32.

What was extracted (node section -> function)
---------------------------------------------
  4. DEPTH OF FIELD (linear-light circular disc bokeh)   -> disc_kernel, disc_blur_linear,
                                                            depth_of_field_node (faithful port)
  7. PRO-MIST highlight halo                             -> promist
  8. HALATION                                            -> halation
 10. LENS VIGNETTE (cos^4-style)                         -> vignette
 12. HIGHLIGHT ROLL-OFF knee shoulder                    -> highlight_rolloff

Added for the Sony FE 85mm f/1.4 GM video pipeline
--------------------------------------------------
  thin_lens_coc_px          physically based circle-of-confusion from disparity
  highlight_boost_linear    pre-blur specular boost (natural highlight bloom)
  layered_bokeh             variable-radius gather bokeh in linear light using a
                            stack of circular f/1.4 discs + normalised convolution
                            (no sharp-subject halo leaking into the background)
  coc_ramp_px               signed CoC with a steep ramp right behind the focus slab
  focus_matte               soft in-focus slab matte from disparity (NO dilation)
  guided_filter /           edge-aware matte snap to the RGB contour + a ~1px
  refine_matte_contour      (1080p) / ~2px (4K) sub-pixel soft alpha edge
  push_pull_fill            pyramid inpainting: extends background colours / CoC
                            inward underneath the subject silhouette
  defocus_composite         exclude subject -> inpaint background under it ->
                            disc bokeh -> soft-alpha composite (no edge halo)
  foreground_over           near-plane (plate) blur spilling over the subject

Run ``python3 apply_optical_85mm.py in.png depth.png out.png`` for a still-image
demo (depth.png: white = near, like Depth Anything output).
"""
from __future__ import annotations

import math

import cv2
import numpy as np

GAMMA = 2.2
LUMA = np.array([0.299, 0.587, 0.114], np.float32)  # same weights as the node


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def _np(x):
    """Accept numpy arrays or torch tensors (CPU/GPU) and return float32 numpy."""
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype=np.float32)


def smoothstep(x):
    """Hermite smoothstep on an already-normalised 0..1 input (node's blur_mask curve)."""
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def luma(img):
    return img @ LUMA


def to_linear(img):
    return np.power(np.clip(_np(img), 1e-5, None), GAMMA)


def to_display(lin):
    return np.power(np.clip(lin, 1e-5, None), 1.0 / GAMMA)


# ----------------------------------------------------------------------------
# 4. circular disc bokeh (linear light)
# ----------------------------------------------------------------------------
def disc_kernel(radius: float, aa: bool = True) -> np.ndarray:
    """Normalised circular aperture kernel.

    The node uses a hard binary disc ``x^2+y^2 <= r^2``.  With ``aa=True`` the
    rim is anti-aliased (1px soft edge), which lets the radius vary
    continuously -- essential for video, where an integer-snapped disc would
    visibly pop as the radius changes.  The Sony 85/1.4 GM has an 11-blade
    rounded aperture, so the wide-open bokeh is a near-perfect circle.
    """
    radius = max(float(radius), 0.0)
    if radius < 0.5:
        k = np.zeros((1, 1), np.float32)
        k[0, 0] = 1.0
        return k
    R = int(math.ceil(radius + 1))
    y, x = np.mgrid[-R:R + 1, -R:R + 1].astype(np.float32)
    d = np.sqrt(x * x + y * y)
    k = np.clip(radius + 0.5 - d, 0.0, 1.0) if aa else (d <= radius).astype(np.float32)
    return (k / k.sum()).astype(np.float32)


def disc_blur_linear(img, radius: float):
    """Circular-disc convolution performed in linear light (node section 4)."""
    lin = to_linear(img)
    out = cv2.filter2D(lin, -1, disc_kernel(radius), borderType=cv2.BORDER_REFLECT)
    return to_display(out)


F_STOP_MAP = {  # node's f-stop presets
    "f/1.2": (0.80, 0.05), "f/1.4": (0.60, 0.10), "f/1.8": (0.45, 0.15),
    "f/2.0": (0.40, 0.20), "f/2.8": (0.30, 0.30), "f/4.0": (0.20, 0.45),
    "f/5.6": (0.10, 0.60), "f/8.0": (0.05, 0.75), "f/11": (0.02, 0.85),
    "f/16": (0.00, 1.00), "f/22": (0.00, 1.00),
}


def depth_of_field_node(img, depth_far, f_stop="f/1.4", focus=None, auto_focus=True):
    """Faithful NumPy port of the node's single-kernel DOF (depth: 0 near, 1 far)."""
    img, depth = _np(img), _np(depth_far)
    h, w = depth.shape
    intensity, sharp_r = F_STOP_MAP[f_stop]
    if intensity <= 0:
        return img
    if auto_focus:
        roi = depth[int(h * .2):int(h * .8), int(w * .2):int(w * .8)]
        dist = np.clip(depth - np.quantile(roi, 0.10), 0.0, None)
    else:
        dist = np.abs(depth - focus)
    radius = min(25, max(1, int(intensity * 25.0)))
    blurred = disc_blur_linear(img, radius)
    m = smoothstep((dist - sharp_r) * 2.5)[..., None]
    return img + (blurred - img) * m


# ----------------------------------------------------------------------------
# 12. highlight roll-off
# ----------------------------------------------------------------------------
def highlight_rolloff(img, strength: float, knee: float = 0.70):
    """Knee shoulder from the node: only values above ``knee`` are compressed.

    Unlike the node this is NOT clamped first, so it also acts as the tone
    shoulder for super-white bokeh highlights (> 1.0) produced by the linear
    blur: with strength 4/3 the curve asymptotes to exactly 1.0, giving a
    smooth, unclipped roll-off of bloomed highlights.
    """
    img = _np(img)
    headroom = 1.0 - knee
    excess = np.clip(img - knee, 0.0, None)
    comp = excess / (1.0 + (excess / headroom) * strength * 0.75)
    return np.where(img > knee, knee + comp, img).astype(np.float32)


# ----------------------------------------------------------------------------
# 7 / 8 / 10. diffusion, halation, vignette
# ----------------------------------------------------------------------------
def _gauss(img, sigma):
    return cv2.GaussianBlur(img, (0, 0), sigma, borderType=cv2.BORDER_REFLECT)


def promist(img, strength=0.035, sigma=15.0):
    img = _np(img)
    m = np.power(np.clip((luma(img) - 0.65) / 0.35, 0, 1), 1.5)[..., None]
    bloom = _gauss(img * m, sigma)
    return 1.0 - (1.0 - img) * (1.0 - np.clip(bloom * strength, 0, 1))


def halation(img, strength=0.05, sigma=7.0):
    img = _np(img)
    lu = luma(img)
    m = np.power(np.clip((lu - 0.72) / 0.28, 0, 1), 1.5)[..., None]
    hb = _gauss(img * m, sigma)
    recv = np.clip(1.0 - np.power(lu, 1.5) * 0.85, 0, 1)
    out = img.copy()
    out[..., 0] += hb[..., 0] * strength * recv
    out[..., 1] += hb[..., 1] * strength * 0.22 * recv
    return np.clip(out, 0, 1)


def vignette(img, intensity=0.08):
    img = _np(img)
    h, w = img.shape[:2]
    y = np.linspace(-1, 1, h, dtype=np.float32)[:, None]
    x = np.linspace(-1, 1, w, dtype=np.float32)[None, :]
    r = np.sqrt(x * x + y * y)
    m = 1.0 - smoothstep((r - 0.55) / 0.85) * intensity * 0.75
    return img * m[..., None]


# ----------------------------------------------------------------------------
# 85mm f/1.4 specific physics
# ----------------------------------------------------------------------------
def thin_lens_coc_px(disp, disp_focus, max_coc_px, fg_scale=0.35,
                     tol_front=0.0, tol_back=0.0):
    """Signed circle-of-confusion radius (pixels) from normalised disparity.

    Thin lens: blur-disc diameter c = (f^2 / N) * z_f/(z_f - f) * |1/z - 1/z_f|.
    Depth Anything predicts relative *inverse* depth (disparity ~ 1/z), so the
    CoC is linear in (disp - disp_focus).  ``max_coc_px`` is the radius at a
    unit disparity difference behind the focal plane (focal length, f/1.4 and
    sensor/pixel scale folded together).  ``tol_*`` is a depth-of-field dead
    zone (the 85mm's acceptably-sharp slab) in disparity units.

    Returns positive values behind focus, negative in front (foreground), with
    the foreground scaled by ``fg_scale`` (subtle ~35% foreground bokeh).
    """
    d = _np(disp) - disp_focus
    back = np.clip(-d - tol_back, 0.0, None)    # farther  -> smaller disparity
    front = np.clip(d - tol_front, 0.0, None)   # nearer   -> larger disparity
    return (back * max_coc_px - front * max_coc_px * fg_scale).astype(np.float32)


def highlight_boost_linear(lin, threshold=0.72, gain=3.0, power=2.0):
    """Restore specular energy that was clipped by the camera before blurring.

    Clipped speculars in an 8-bit frame carry far less energy than the real
    scene.  Boosting bright pixels in linear light before the disc convolution
    makes them spread into bright, defined bokeh discs (natural bloom) instead
    of dull grey smudges; ``highlight_rolloff`` then rolls them back into range.
    """
    lu = to_display(lin) @ LUMA
    w = np.power(smoothstep((lu - threshold) / (1.0 - threshold)), power)
    return lin * (1.0 + gain * w)[..., None]


def layered_bokeh(lin, coc_abs, levels=None, bg_guard=None):
    """Variable-radius circular bokeh by gathering from a stack of disc blurs.

    lin      : HxWx3 linear-light image (already highlight boosted)
    coc_abs  : HxW blur radius in pixels (>= 0)
    levels   : increasing radii of the disc stack (pixels)
    bg_guard : optional HxW weight (0..1) of pixels allowed to contribute to
               blurred pixels; defaults to a soft "is at least this blurry"
               test, i.e. *normalised convolution*.  Sharp in-focus subject
               pixels then do not smear into the background behind them --
               the subject correctly occludes the defocused background.

    Each output pixel linearly interpolates between the two stack levels that
    bracket its own radius, so the radius varies continuously (no popping).
    """
    if levels is None:
        mx = float(coc_abs.max())
        stack = (1.0, 2.0, 3.5, 5.5, 8.0, 11.0, 15.0, 20.0, 26.0, 33.0, 41.0, 50.0,
                 60.0, 72.0, 86.0, 102.0, 120.0, 140.0)
        levels = [0.0] + [r for r in stack if r < mx * 1.2 + 1.0]
        if len(levels) < len(stack) + 1 and levels[-1] < mx:
            levels.append(stack[len(levels) - 1])
    levels = list(levels)
    out = np.zeros_like(lin)
    prev = lin
    coc_abs = coc_abs.astype(np.float32)
    for i in range(1, len(levels)):
        r0, r1 = levels[i - 1], levels[i]
        k = disc_kernel(r1)
        if bg_guard is None:
            wgt = smoothstep(coc_abs / max(r1 * 0.5, 1e-3))
        else:
            wgt = bg_guard
        wgt = np.maximum(wgt, 1e-4).astype(np.float32)
        num = cv2.filter2D(lin * wgt[..., None], -1, k, borderType=cv2.BORDER_REFLECT)
        den = cv2.filter2D(wgt, -1, k, borderType=cv2.BORDER_REFLECT)
        cur = num / np.maximum(den, 1e-6)[..., None]
        # interpolation weight for pixels whose radius is inside [r0, r1]
        t = np.clip((coc_abs - r0) / (r1 - r0), 0.0, 1.0)
        inside = ((coc_abs >= r0) & (coc_abs < r1)) if i < len(levels) - 1 else (coc_abs >= r0)
        blend = prev + (cur - prev) * t[..., None]
        out = np.where(inside[..., None], blend, out)
        prev = cur
    return out


def coc_ramp_px(disp, slab_back, slab_front, d_bg, r_bg, fg_ratio=0.38,
                d_fg_full=0.78, gamma_back=0.55, gamma_front=0.7):
    """Signed CoC radius (px): + behind the focus slab, - in front of it.

    Behind: r_bg * x^gamma with x = (slab_back - d) / (slab_back - d_bg).
    gamma < 1 makes the blur rise steeply right behind the subject (a close-
    focused 85mm f/1.4 throws objects only a little behind the subject heavily
    out of focus) while still reaching ``r_bg`` at the far background.
    In front: up to ``fg_ratio`` * r_bg, reached at disparity ``d_fg_full``.
    """
    d = _np(disp)
    xb = np.clip((slab_back - d) / max(slab_back - d_bg, 1e-3), 0.0, 1.0)
    xf = np.clip((d - slab_front) / max(d_fg_full - slab_front, 1e-3), 0.0, 1.0)
    return (r_bg * np.power(xb, gamma_back)
            - fg_ratio * r_bg * np.power(xf, gamma_front)).astype(np.float32)


def focus_matte(disp, slab_back, slab_front, soft=0.015):
    """In-focus slab matte (1 = sharp) straight from disparity, no dilation."""
    d = _np(disp)
    back = smoothstep((d - (slab_back - soft)) / (2 * soft))
    front = 1.0 - smoothstep((d - (slab_front - soft)) / (2 * soft))
    return (back * front).astype(np.float32)


def _box(x, r):
    return cv2.boxFilter(x, -1, (2 * r + 1, 2 * r + 1), borderType=cv2.BORDER_REFLECT)


def guided_filter(guide, src, r, eps):
    """He et al. guided filter (grey guide) -- snaps a coarse matte to RGB edges."""
    I = _np(guide)
    p = _np(src)
    mI, mp = _box(I, r), _box(p, r)
    cov = _box(I * p, r) - mI * mp
    var = _box(I * I, r) - mI * mI
    a = cov / (var + eps)
    b = mp - a * mI
    return _box(a, r) * I + _box(b, r)


def depth_edge_weight(disp, scale=1.0, lo=0.04, hi=0.10):
    """1 at depth discontinuities (subject silhouette vs background), 0 on
    continuous surfaces (table, tray) -- where the sharp zone must fade out
    gradually instead of ending in a crisp cut-out line."""
    r = max(1, int(round(3 * scale)))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    d = _np(disp)
    grad = cv2.dilate(d, k) - cv2.erode(d, k)
    return smoothstep((grad - lo) / (hi - lo)).astype(np.float32)


def refine_matte_contour(matte, img, scale=1.0, gain=2.6, edge=None):
    """Edge-aware matte with a sub-pixel soft contour (~1px @1080, ~2px @4K).

    The depth-resolution matte is upsampled (soft, several px wide), snapped to
    the true glass contour with a guided filter on the frame luma, then the
    transition is re-steepened around 0.5 so only a thin anti-aliased band
    remains -- a natural lens-like edge instead of a hard cut-out step.
    """
    g = guided_filter(luma(_np(img)), matte, max(1, int(round(4 * scale))), 2e-3)
    crisp = smoothstep((g - 0.5) * gain + 0.5).astype(np.float32)
    if edge is None:
        return crisp
    # only steepen across real depth breaks; elsewhere keep the gradual matte
    return (matte + (crisp - matte) * edge).astype(np.float32)


def push_pull_fill(img, valid, min_size=4):
    """Fill pixels where ``valid`` == 0 from their valid neighbourhood.

    Pyramid push-pull: pre-multiplied colour and weight are box-reduced down to
    a tiny level, then each level's holes are filled from the coarser level on
    the way back up.  The result extends background colours smoothly inward
    underneath the excluded subject, so a disc blur centred near the subject
    edge gathers background (not glass) and flows seamlessly behind it.
    """
    img = _np(img)
    w = _np(valid)
    chan = img.ndim == 3
    if not chan:
        img = img[..., None]
    pyr = []
    c, a = img * w[..., None], w
    while min(a.shape[:2]) > min_size:
        pyr.append((c, a))
        h2, w2 = (a.shape[0] + 1) // 2, (a.shape[1] + 1) // 2
        c = cv2.resize(c, (w2, h2), interpolation=cv2.INTER_AREA)
        a = cv2.resize(a, (w2, h2), interpolation=cv2.INTER_AREA)
        if c.ndim == 2:
            c = c[..., None]
    fill = c / np.maximum(a, 1e-8)[..., None]
    for c, a in reversed(pyr):
        up = cv2.resize(fill, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_LINEAR)
        if up.ndim == 2:
            up = up[..., None]
        an = np.clip(a, 0.0, 1.0)[..., None]
        cur = c / np.maximum(a, 1e-8)[..., None]
        fill = cur * an + up * (1.0 - an)
    return fill if chan else fill[..., 0]


def defocus_composite(lin, matte, coc, levels=None, bloom=(0.80, 2.5)):
    """Background bokeh that never sees the in-focus subject.

    1. exclude subject pixels (matte > 1%, plus a 1px guard ring)
    2. push-pull inpaint background colour AND CoC underneath the subject
    3. highlight boost + variable-radius circular disc gather (linear light)
    4. soft-alpha composite of the untouched sharp subject over it
    Returns (linear result, defocus alpha).
    """
    hole = (matte > 0.01).astype(np.uint8)
    hole = cv2.dilate(hole, np.ones((3, 3), np.uint8))
    valid = 1.0 - hole.astype(np.float32)
    bg_lin = push_pull_fill(lin, valid)
    bg_coc = push_pull_fill(coc, valid)
    boosted = highlight_boost_linear(bg_lin, *bloom)
    blurred = layered_bokeh(boosted, bg_coc, levels)
    m = matte[..., None]
    return lin * m + blurred * (1.0 - m), (1.0 - matte)


def foreground_over(out_lin, lin, fg_alpha, radius, under):
    """Spill blurred near-plane pixels (``fg_alpha``) over ``under`` (subject)."""
    if radius < 0.5 or fg_alpha.max() <= 0:
        return out_lin
    k = disc_kernel(radius)
    fa = cv2.filter2D(fg_alpha, -1, k, borderType=cv2.BORDER_REFLECT)
    fc = cv2.filter2D(lin * fg_alpha[..., None], -1, k, borderType=cv2.BORDER_REFLECT)
    spill = (fa * under)[..., None]
    return out_lin * (1.0 - spill) + fc * under[..., None]


def render_85mm_frame(img, coc_signed, bloom_gain=3.0, rolloff=4.0 / 3.0):
    """One-call still render: signed CoC map -> creamy linear bokeh + roll-off."""
    lin = highlight_boost_linear(to_linear(img), gain=bloom_gain)
    coc = np.abs(coc_signed)
    # foreground blur must spread over its own silhouette edge: dilate its CoC
    fg = np.clip(-coc_signed, 0, None)
    if fg.max() > 0.5:
        r = int(math.ceil(fg.max()))
        fg = cv2.dilate(fg, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
        coc = np.maximum(coc, _gauss(fg, r / 2 + 0.5))
    out = layered_bokeh(lin, coc)
    sharp = coc < 0.5
    out[sharp] = to_linear(img)[sharp]
    return np.clip(highlight_rolloff(to_display(out), rolloff), 0, 1)


if __name__ == "__main__":
    import sys
    if len(sys.argv) != 4:
        print(__doc__)
        sys.exit(1)
    im = cv2.cvtColor(cv2.imread(sys.argv[1]), cv2.COLOR_BGR2RGB).astype(np.float32) / 255
    dp = cv2.imread(sys.argv[2], cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255
    dp = cv2.resize(dp, (im.shape[1], im.shape[0]))
    h, w = dp.shape
    f = float(np.median(dp[int(h * .4):int(h * .6), int(w * .4):int(w * .6)]))
    coc = thin_lens_coc_px(dp, f, max_coc_px=w / 40, tol_front=0.03, tol_back=0.03)
    res = render_85mm_frame(im, coc)
    cv2.imwrite(sys.argv[3], cv2.cvtColor((res * 255 + 0.5).astype(np.uint8), cv2.COLOR_RGB2BGR))
