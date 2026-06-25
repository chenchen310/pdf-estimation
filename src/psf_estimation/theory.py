"""Theoretical / diffraction-limited PSF derived from the tool's optics.

Used as a physics anchor for validation: the estimated PSF FWHM should be
greater than or equal to the diffraction-limited FWHM computed here (real
systems broaden it via aberrations, defocus, and partial coherence).

Length-unit convention: `wavelength` and `pixel_pitch` must share the same
unit (e.g. micrometres). Returned FWHM values are in that same length unit;
`*_px` helpers convert to detector pixels using `pixel_pitch`.

This uses the scalar incoherent (intensity) Airy model, which is the standard
pragmatic anchor. Polarization / high-NA vectorial effects broaden the true PSF
slightly and are treated as a (documented) refinement rather than modelled here.
"""

from __future__ import annotations

import numpy as np
from scipy.special import j1

# Incoherent (intensity) Airy-disk FWHM coefficient: FWHM = k * lambda / NA.
AIRY_INTENSITY_FWHM_COEFF = 0.5145
# Airy first-zero (radius) coefficient: r0 = k * lambda / NA.
AIRY_FIRST_ZERO_COEFF = 0.61


def diffraction_limited_fwhm(wavelength: float, na: float) -> float:
    """Incoherent diffraction-limited PSF FWHM, in the unit of `wavelength`."""
    if na <= 0:
        raise ValueError("NA must be positive")
    return AIRY_INTENSITY_FWHM_COEFF * wavelength / na


def airy_radius(wavelength: float, na: float) -> float:
    """Airy first-zero radius, in the unit of `wavelength`."""
    if na <= 0:
        raise ValueError("NA must be positive")
    return AIRY_FIRST_ZERO_COEFF * wavelength / na


def airy_psf(
    size: int,
    pixel_pitch: float,
    wavelength: float,
    na: float,
) -> np.ndarray:
    """Sample the incoherent Airy intensity PSF onto a `size`x`size` pixel grid.

    Returns a non-negative array normalized to sum 1, centered on the grid.
    """
    if size <= 0:
        raise ValueError("size must be positive")
    coords = (np.arange(size) - (size - 1) / 2.0) * pixel_pitch
    yy, xx = np.meshgrid(coords, coords, indexing="ij")
    r = np.hypot(xx, yy)
    # v = (2*pi*NA/lambda) * r ; intensity = [2 J1(v)/v]^2, with limit 1 at v=0.
    v = (2.0 * np.pi * na / wavelength) * r
    with np.errstate(invalid="ignore", divide="ignore"):
        amp = np.where(v == 0.0, 1.0, 2.0 * j1(v) / v)
    psf = amp**2
    total = psf.sum()
    if total <= 0:
        raise ValueError("degenerate Airy PSF; check optical parameters")
    return psf / total


def fwhm_to_pixels(fwhm: float, pixel_pitch: float) -> float:
    """Convert an FWHM in physical length units to detector pixels."""
    if pixel_pitch <= 0:
        raise ValueError("pixel_pitch must be positive")
    return fwhm / pixel_pitch
