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
        levels = [0.0] + [r for r in (1.0, 2.0, 3.5, 5.5, 8.0, 11.0, 15.0, 20.0, 26.0, 33.0, 41.0)
                          if r < mx + 4.0]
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
