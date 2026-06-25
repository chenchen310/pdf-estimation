"""Measure PSF properties and compare the estimate against tool physics.

The headline validation metric is FWHM: the estimated PSF FWHM (in detector
pixels, converted to physical units via the pixel pitch) is compared to the
diffraction-limited FWHM from `theory`. A physically plausible estimate is at
or above the diffraction floor and within a modest factor of it.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.ndimage import zoom

from psf_estimation import theory


def _half_max_width_1d(profile: np.ndarray, upsample: int) -> float:
    """Full width at half maximum of a 1-D profile, in original samples."""
    if profile.size < 2:
        return float("nan")
    fine = zoom(profile.astype(float), upsample, order=3) if upsample > 1 else profile.astype(float)
    peak = fine.max()
    if peak <= 0:
        return float("nan")
    half = peak / 2.0
    above = np.where(fine >= half)[0]
    if above.size == 0:
        return float("nan")
    width_fine = above[-1] - above[0] + 1
    return width_fine / upsample


def measure_fwhm_px(psf: np.ndarray, upsample: int = 8) -> dict[str, float]:
    """Measure PSF FWHM in pixels by axis profiles and equivalent area.

    Returns fwhm_x_px / fwhm_y_px (through the peak) and fwhm_area_px (diameter
    of the circle whose area equals the above-half-max region — robust to
    asymmetry and the preferred summary number).
    """
    if psf.ndim != 2:
        raise ValueError("psf must be 2-D")
    peak_idx = np.unravel_index(int(np.argmax(psf)), psf.shape)
    fwhm_y = _half_max_width_1d(psf[:, peak_idx[1]], upsample)
    fwhm_x = _half_max_width_1d(psf[peak_idx[0], :], upsample)

    fine = zoom(psf.astype(float), upsample, order=3) if upsample > 1 else psf.astype(float)
    peak = fine.max()
    area_fine = int(np.count_nonzero(fine >= peak / 2.0))
    area_px = area_fine / (upsample**2)
    fwhm_area = 2.0 * np.sqrt(area_px / np.pi)

    return {"fwhm_x_px": float(fwhm_x), "fwhm_y_px": float(fwhm_y), "fwhm_area_px": float(fwhm_area)}


def build_report(
    psf: np.ndarray,
    *,
    pixel_pitch: Optional[float] = None,
    na: Optional[float] = None,
    wavelength: Optional[float] = None,
    n_edges: Optional[int] = None,
    model_params: Optional[dict] = None,
    model_fwhm_px: Optional[float] = None,
    extra: Optional[dict] = None,
) -> dict:
    """Assemble a JSON-serializable validation report for an estimated PSF.

    `model_fwhm_px`, when provided, is the continuous FWHM from the parametric
    fit and is used as the primary estimate for the theory comparison (it is
    not limited by the native-grid sampling). Falls back to the measured
    area-equivalent FWHM otherwise.
    """
    measured = measure_fwhm_px(psf)
    report: dict = {"measured_fwhm": measured}
    if n_edges is not None:
        report["n_edges"] = int(n_edges)
    if model_params is not None:
        report["model_params"] = model_params
    if model_fwhm_px is not None:
        report["model_fwhm_px"] = float(model_fwhm_px)

    estimated_fwhm_px = model_fwhm_px if model_fwhm_px is not None else measured["fwhm_area_px"]
    report["estimated_fwhm_px"] = float(estimated_fwhm_px)

    if na is not None and wavelength is not None:
        theo_fwhm = theory.diffraction_limited_fwhm(wavelength, na)
        comp: dict = {"theoretical_fwhm": float(theo_fwhm)}
        if pixel_pitch is not None:
            theo_fwhm_px = theory.fwhm_to_pixels(theo_fwhm, pixel_pitch)
            est_fwhm_phys = estimated_fwhm_px * pixel_pitch
            comp.update(
                theoretical_fwhm_px=float(theo_fwhm_px),
                estimated_fwhm_phys=float(est_fwhm_phys),
                fwhm_ratio=float(estimated_fwhm_px / theo_fwhm_px) if theo_fwhm_px > 0 else None,
                above_diffraction_floor=bool(estimated_fwhm_px >= theo_fwhm_px),
            )
        report["theory_comparison"] = comp

    if extra:
        report.update(extra)
    return report
