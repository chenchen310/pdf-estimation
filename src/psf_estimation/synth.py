"""Forward simulator: known PSF -> synthetic BBP-like image pairs.

Produces ground-truth data for unit tests and end-to-end self-validation.
Synthetic dies are patterned with many straight edges at varied orientations
(so the edge-based estimator has angular coverage); the target adds an extended
defect. Both target and reference are blurred by the *same* PSF, then degraded
with photon + read noise and 12-bit saturation clipping.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.signal import fftconvolve

from psf_estimation.io import MAX_12BIT_VALUE

IMAGE_SIZE = 256


def gaussian_psf(size: int, sigma: float) -> np.ndarray:
    """Isotropic Gaussian PSF, sum-normalized, centered. Ground-truth kernel.

    Relation to FWHM: FWHM = 2*sqrt(2*ln 2) * sigma (~2.3548 * sigma).
    """
    coords = np.arange(size) - (size - 1) / 2.0
    yy, xx = np.meshgrid(coords, coords, indexing="ij")
    psf = np.exp(-(xx**2 + yy**2) / (2.0 * sigma**2))
    return psf / psf.sum()


def _rotated_bar(size: int, rng: np.random.Generator) -> np.ndarray:
    """A single rotated bright bar (two parallel straight edges)."""
    coords = np.arange(size) - size / 2.0
    yy, xx = np.meshgrid(coords, coords, indexing="ij")
    theta = rng.uniform(0, np.pi)
    proj = xx * np.cos(theta) + yy * np.sin(theta)
    center = rng.uniform(-size / 4, size / 4)
    half_width = rng.uniform(6, 24)
    return ((proj >= center - half_width) & (proj <= center + half_width)).astype(float)


def make_pattern(rng: np.random.Generator, size: int = IMAGE_SIZE, n_features: int = 12) -> np.ndarray:
    """Synthetic die: overlapping rotated bars giving many oriented sharp edges.

    Returns a sharp (pre-blur) reflectance field roughly in [0, 1].
    """
    base = np.full((size, size), 0.15)
    for _ in range(n_features):
        bar = _rotated_bar(size, rng)
        level = rng.uniform(0.4, 1.0)
        base = np.maximum(base, bar * level)
    return base


def add_extended_defect(pattern: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Add an extended (non-point) defect blob to a copy of the pattern."""
    size = pattern.shape[0]
    out = pattern.copy()
    cy, cx = rng.uniform(size * 0.3, size * 0.7, size=2)
    ry, rx = rng.uniform(8, 22, size=2)
    coords_y = np.arange(size)[:, None]
    coords_x = np.arange(size)[None, :]
    mask = ((coords_y - cy) / ry) ** 2 + ((coords_x - cx) / rx) ** 2 <= 1.0
    out[mask] += rng.choice([-1, 1]) * rng.uniform(0.2, 0.5)
    return np.clip(out, 0.0, None)


def _degrade(blurred: np.ndarray, rng: np.random.Generator, peak_counts: float, read_noise: float) -> np.ndarray:
    """Scale a blurred field to 12-bit counts with photon + read noise + clip."""
    scaled = blurred / max(blurred.max(), 1e-9) * peak_counts
    noisy = rng.poisson(np.clip(scaled, 0, None)) + rng.normal(0, read_noise, size=scaled.shape)
    return np.clip(np.round(noisy), 0, MAX_12BIT_VALUE).astype(np.uint16)


def simulate_pair(
    psf: np.ndarray,
    rng: np.random.Generator,
    *,
    size: int = IMAGE_SIZE,
    peak_counts: float = 3000.0,
    read_noise: float = 5.0,
    with_defect: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (def_image, ref_image) as 12-bit uint16 arrays, same PSF in both."""
    ref_sharp = make_pattern(rng, size)
    def_sharp = add_extended_defect(ref_sharp, rng) if with_defect else ref_sharp.copy()
    ref_blur = fftconvolve(ref_sharp, psf, mode="same")
    def_blur = fftconvolve(def_sharp, psf, mode="same")
    ref_img = _degrade(ref_blur, rng, peak_counts, read_noise)
    def_img = _degrade(def_blur, rng, peak_counts, read_noise)
    return def_img, ref_img


def write_dataset(
    out_dir: Path,
    psf: np.ndarray,
    n_pairs: int,
    *,
    seed: int = 0,
    **pair_kwargs,
) -> list[str]:
    """Generate `n_pairs` DID_{id}_{def,ref1}.npy pairs into `out_dir`.

    Returns the list of ids written. The ground-truth `psf` is the caller's to
    keep for comparison (it is not written into the dataset).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    ids: list[str] = []
    for i in range(n_pairs):
        did = str(i)
        def_img, ref_img = simulate_pair(psf, rng, **pair_kwargs)
        np.save(out_dir / f"DID_{did}_def.npy", def_img)
        np.save(out_dir / f"DID_{did}_ref1.npy", ref_img)
        ids.append(did)
    return ids
