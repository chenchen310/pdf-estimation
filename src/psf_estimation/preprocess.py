"""Preprocess a target/reference pair before PSF estimation.

Steps: convert to float, subtract background/dark level, flag saturated pixels
(12-bit clipping breaks the linear convolution model and must be excluded from
edge fitting), and register the reference to the target at sub-pixel accuracy so
the difference image does not leak misregistration edges.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import shift as ndi_shift
from skimage.registration import phase_cross_correlation

from psf_estimation.io import MAX_12BIT_VALUE

# Pixels at/above this fraction of full scale are treated as saturated.
SATURATION_FRACTION = 0.98


@dataclass
class PreprocessedPair:
    """Outputs of preprocessing one def/ref pair (all float, background-removed)."""

    target: np.ndarray
    reference: np.ndarray  # registered to target
    difference: np.ndarray  # target - registered reference
    valid_mask: np.ndarray  # True where neither image is saturated
    shift_yx: tuple[float, float]  # sub-pixel shift applied to reference


def estimate_background(image: np.ndarray, percentile: float = 5.0) -> float:
    """Estimate a scalar dark/background level from a low percentile."""
    return float(np.percentile(image, percentile))


def saturation_mask(image: np.ndarray, fraction: float = SATURATION_FRACTION) -> np.ndarray:
    """Boolean mask of saturated (near-full-scale) pixels."""
    return image >= fraction * MAX_12BIT_VALUE


def register(reference: np.ndarray, target: np.ndarray, upsample: int = 20) -> tuple[np.ndarray, tuple[float, float]]:
    """Sub-pixel align `reference` onto `target` via phase cross-correlation.

    Returns the shifted reference and the (dy, dx) shift applied.
    """
    shift_est, _, _ = phase_cross_correlation(target, reference, upsample_factor=upsample)
    shifted = ndi_shift(reference, shift_est, order=3, mode="nearest")
    return shifted, (float(shift_est[0]), float(shift_est[1]))


def preprocess_pair(
    target: np.ndarray,
    reference: np.ndarray,
    *,
    background: float | None = None,
    register_pair: bool = True,
) -> PreprocessedPair:
    """Background-subtract, register, difference, and mask a def/ref pair.

    `background`: subtract this scalar from both images; if None it is estimated
    per image from a low percentile.
    """
    target = target.astype(np.float64)
    reference = reference.astype(np.float64)

    sat = saturation_mask(target) | saturation_mask(reference)

    tgt_bg = background if background is not None else estimate_background(target)
    ref_bg = background if background is not None else estimate_background(reference)
    target_bs = target - tgt_bg
    reference_bs = reference - ref_bg

    if register_pair:
        reference_reg, shift_yx = register(reference_bs, target_bs)
    else:
        reference_reg, shift_yx = reference_bs, (0.0, 0.0)

    difference = target_bs - reference_reg
    valid_mask = ~sat
    return PreprocessedPair(
        target=target_bs,
        reference=reference_reg,
        difference=difference,
        valid_mask=valid_mask,
        shift_yx=shift_yx,
    )
