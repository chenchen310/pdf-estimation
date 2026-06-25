"""Semi-blind PSF refinement via alternating Richardson-Lucy (secondary method).

Plain Richardson-Lucy is non-blind: it needs the PSF to recover the object. To
*estimate* the PSF we alternate RL updates of the object and of the PSF
(Fish et al., JOSA-A 1995). The iteration is ill-posed on a single image, so it
is seeded with the edge-based PSF and the observed (patterned) reference as the
object, and used only to refine tails / mild asymmetry the edge method may miss.

Update (per image g, object f, kernel h):
    f <- f * corr(g / (f conv h), h)
    h <- h * corr(g / (f conv h), f)   (kept on the psf_size support, renormalized)
"""

from __future__ import annotations

import numpy as np
from scipy.signal import fftconvolve

EPS = 1e-9


def _conv(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return fftconvolve(a, b, mode="same")


def _corr(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return fftconvolve(a, b[::-1, ::-1], mode="same")


def _crop_center(arr: np.ndarray, size: int) -> np.ndarray:
    h, w = arr.shape
    sy, sx = (h - size) // 2, (w - size) // 2
    return arr[sy : sy + size, sx : sx + size]


def refine_psf_single(
    image: np.ndarray,
    psf_init: np.ndarray,
    valid_mask: np.ndarray | None = None,
    *,
    psf_size: int,
    n_outer: int = 8,
) -> np.ndarray:
    """Alternating RL on one image, seeded by `psf_init`. Returns refined PSF."""
    g = np.clip(image.astype(np.float64), 0, None)
    g = g + EPS
    f = g.copy()
    h = psf_init.copy()
    h = np.clip(h, 0, None)
    h /= h.sum() + EPS

    for _ in range(n_outer):
        # Object update.
        ratio = g / (_conv(f, h) + EPS)
        if valid_mask is not None:
            ratio = np.where(valid_mask, ratio, 1.0)
        f = f * _corr(ratio, h)

        # PSF update, restricted to the kernel support and renormalized.
        ratio = g / (_conv(f, h) + EPS)
        if valid_mask is not None:
            ratio = np.where(valid_mask, ratio, 1.0)
        h_update = _crop_center(_corr(ratio, f), psf_size)
        h = np.clip(h * h_update, 0, None)
        total = h.sum()
        if total <= 0:
            break
        h /= total
    return h


def refine_psf(
    psf_init: np.ndarray,
    images: list[np.ndarray],
    masks: list[np.ndarray] | None = None,
    *,
    psf_size: int,
    n_outer: int = 8,
) -> np.ndarray:
    """Refine the seed PSF across images and return the median kernel.

    Median across images rejects per-image artifacts. Output is centered,
    non-negative, sum-normalized.
    """
    if masks is None:
        masks = [None] * len(images)
    estimates = [
        refine_psf_single(img, psf_init, mask, psf_size=psf_size, n_outer=n_outer)
        for img, mask in zip(images, masks)
    ]
    psf = np.median(np.stack(estimates, axis=0), axis=0)
    psf = np.clip(psf, 0, None)
    total = psf.sum()
    if total <= 0:
        return psf_init
    return psf / total
