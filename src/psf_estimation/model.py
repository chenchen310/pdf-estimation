"""Parametric PSF models fitted to the empirical (edge-reconstructed) PSF.

The parametric fit denoises the empirical kernel, extrapolates the tails, and
yields a continuous, analytic FWHM that is not limited by the native pixel grid
-- this fitted FWHM is the number compared against the diffraction theory.

Models:
- ``gaussian``: elliptical Gaussian (core only; robust baseline).
- ``gaussian_lorentzian``: isotropic Gaussian core + Lorentzian tail, capturing
  the wide scatter skirt typical of inspection-tool PSFs.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import curve_fit, least_squares

GAUSSIAN_FWHM_FACTOR = 2.0 * np.sqrt(2.0 * np.log(2.0))  # ~2.3548


@dataclass
class ModelFit:
    name: str
    params: dict[str, float]
    fwhm_px: float
    model_psf: np.ndarray  # rendered on the same grid as the input, sum-normalized
    residual_rms: float


def _centered_coords(shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    ny, nx = shape
    y = np.arange(ny) - (ny - 1) / 2.0
    x = np.arange(nx) - (nx - 1) / 2.0
    yy, xx = np.meshgrid(y, x, indexing="ij")
    return yy, xx


def _moments(psf: np.ndarray) -> tuple[float, float, float, float]:
    """Centroid (y0,x0) and second-moment sigmas (sy,sx) of a PSF."""
    yy, xx = _centered_coords(psf.shape)
    w = np.clip(psf, 0, None)
    total = w.sum() + 1e-12
    y0 = (w * yy).sum() / total
    x0 = (w * xx).sum() / total
    sy = np.sqrt(max((w * (yy - y0) ** 2).sum() / total, 0.25))
    sx = np.sqrt(max((w * (xx - x0) ** 2).sum() / total, 0.25))
    return y0, x0, sy, sx


def _elliptical_gaussian(yy, xx, x0, y0, sx, sy, theta) -> np.ndarray:
    ct, st = np.cos(theta), np.sin(theta)
    xr = (xx - x0) * ct + (yy - y0) * st
    yr = -(xx - x0) * st + (yy - y0) * ct
    return np.exp(-0.5 * ((xr / sx) ** 2 + (yr / sy) ** 2))


def fit_gaussian(psf: np.ndarray) -> ModelFit:
    yy, xx = _centered_coords(psf.shape)
    y0, x0, sy0, sx0 = _moments(psf)
    target = psf / psf.sum()

    def residual(p):
        x0_, y0_, sx_, sy_, theta_ = p
        model = _elliptical_gaussian(yy, xx, x0_, y0_, abs(sx_), abs(sy_), theta_)
        model = model / (model.sum() + 1e-12)
        return (model - target).ravel()

    p0 = [x0, y0, sx0, sy0, 0.0]
    sol = least_squares(residual, p0, method="lm", max_nfev=5000)
    x0_, y0_, sx_, sy_, theta_ = sol.x
    sx_, sy_ = abs(sx_), abs(sy_)
    model = _elliptical_gaussian(yy, xx, x0_, y0_, sx_, sy_, theta_)
    model /= model.sum() + 1e-12
    fwhm = GAUSSIAN_FWHM_FACTOR * np.sqrt(sx_ * sy_)
    params = {
        "x0": float(x0_), "y0": float(y0_),
        "sigma_x": float(sx_), "sigma_y": float(sy_), "theta": float(theta_),
        "fwhm_x_px": float(GAUSSIAN_FWHM_FACTOR * sx_),
        "fwhm_y_px": float(GAUSSIAN_FWHM_FACTOR * sy_),
    }
    return ModelFit("gaussian", params, float(fwhm), model, float(np.sqrt(np.mean(sol.fun**2))))


def fit_gaussian_lorentzian(psf: np.ndarray) -> ModelFit:
    yy, xx = _centered_coords(psf.shape)
    y0, x0, sy0, sx0 = _moments(psf)
    target = psf / psf.sum()
    s0 = float(np.sqrt(sx0 * sy0))

    def render(p):
        x0_, y0_, s_, g_, f_ = p
        r2 = (xx - x0_) ** 2 + (yy - y0_) ** 2
        f_ = np.clip(f_, 0.0, 1.0)
        core = np.exp(-r2 / (2.0 * max(s_, 1e-3) ** 2))
        tail = 1.0 / (1.0 + r2 / max(g_, 1e-3) ** 2)
        m = (1.0 - f_) * core + f_ * tail
        return m / (m.sum() + 1e-12)

    def residual(p):
        return (render(p) - target).ravel()

    p0 = [x0, y0, s0, 2.0 * s0, 0.2]
    sol = least_squares(residual, p0, method="lm", max_nfev=10000)
    x0_, y0_, s_, g_, f_ = sol.x
    model = render(sol.x)
    fwhm = _numeric_fwhm(model)
    params = {
        "x0": float(x0_), "y0": float(y0_),
        "sigma": float(abs(s_)), "gamma": float(abs(g_)), "tail_fraction": float(np.clip(f_, 0, 1)),
    }
    return ModelFit("gaussian_lorentzian", params, float(fwhm), model, float(np.sqrt(np.mean(sol.fun**2))))


def _numeric_fwhm(model: np.ndarray, upsample: int = 8) -> float:
    """Area-equivalent FWHM (pixels) of a rendered model, sub-pixel via upsample."""
    from scipy.ndimage import zoom

    fine = zoom(model, upsample, order=3)
    peak = fine.max()
    area_fine = int(np.count_nonzero(fine >= peak / 2.0))
    area_px = area_fine / (upsample**2)
    return 2.0 * np.sqrt(area_px / np.pi)


def _gauss1d(x, a, mu, sigma):
    return a * np.exp(-((x - mu) ** 2) / (2.0 * sigma**2))


def fit_lsf_gaussian(
    grid: np.ndarray,
    lsfs: np.ndarray,
    angles: np.ndarray,
    psf_size: int,
) -> ModelFit:
    """Headline parametric fit, working directly on the pooled LSF projections.

    Each LSF is a 1-D projection of the 2-D PSF onto its edge-normal direction,
    so fitting a 1-D Gaussian to each yields the projected sigma at that angle --
    free of the inverse-Radon filter broadening that affects the empirical
    kernel. The projected variances vs angle are fit with the ellipse relation
    ``var(theta) = c0 + c1*cos(2 theta) + c2*sin(2 theta)`` to recover the full
    (possibly anisotropic) Gaussian, and hence an accurate continuous FWHM.
    """
    sig2: list[float] = []
    ang: list[float] = []
    for lsf, theta in zip(lsfs, angles):
        try:
            p, _ = curve_fit(_gauss1d, grid, lsf, p0=[lsf.max(), 0.0, 1.5], maxfev=5000)
        except (RuntimeError, ValueError):
            continue
        s = abs(p[2])
        if 0.3 < s < grid.max():
            sig2.append(s**2)
            ang.append(theta)
    if len(sig2) < 3:
        raise RuntimeError("too few LSF fits for a parametric PSF model")

    sig2 = np.array(sig2)
    ang = np.array(ang)

    # Reject contaminated edges (e.g. a second nearby edge broadens the LSF):
    # their projected variance is an upward outlier. Median/MAD gating keeps the
    # ellipse fit from being pulled wide by them.
    med = np.median(sig2)
    mad = np.median(np.abs(sig2 - med)) + 1e-9
    keep = np.abs(sig2 - med) <= 3.5 * 1.4826 * mad
    if keep.sum() >= 3:
        sig2, ang = sig2[keep], ang[keep]

    design = np.column_stack([np.ones_like(ang), np.cos(2 * ang), np.sin(2 * ang)])
    coeffs, *_ = np.linalg.lstsq(design, sig2, rcond=None)
    c0, c1, c2 = coeffs
    amp = np.hypot(c1, c2)
    var_major = max(c0 + amp, 1e-3)
    var_minor = max(c0 - amp, 1e-3)
    sigma_major = np.sqrt(var_major)
    sigma_minor = np.sqrt(var_minor)
    principal = 0.5 * np.arctan2(c2, c1)

    fwhm = GAUSSIAN_FWHM_FACTOR * np.sqrt(sigma_major * sigma_minor)
    yy, xx = _centered_coords((psf_size, psf_size))
    model = _elliptical_gaussian(yy, xx, 0.0, 0.0, sigma_major, sigma_minor, principal)
    model /= model.sum() + 1e-12
    residual = float(np.sqrt(np.mean((design @ coeffs - sig2) ** 2)))
    params = {
        "sigma_major": float(sigma_major),
        "sigma_minor": float(sigma_minor),
        "principal_angle": float(principal),
        "fwhm_major_px": float(GAUSSIAN_FWHM_FACTOR * sigma_major),
        "fwhm_minor_px": float(GAUSSIAN_FWHM_FACTOR * sigma_minor),
        "n_lsf_fits": int(len(sig2)),
    }
    return ModelFit("lsf_gaussian", params, float(fwhm), model, residual)


def fit_model(psf: np.ndarray, name: str = "gaussian_lorentzian") -> ModelFit:
    if name == "gaussian":
        return fit_gaussian(psf)
    if name == "gaussian_lorentzian":
        return fit_gaussian_lorentzian(psf)
    raise ValueError(f"unknown model '{name}' (use 'gaussian' or 'gaussian_lorentzian')")
