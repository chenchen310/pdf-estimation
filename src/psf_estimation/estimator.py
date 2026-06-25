"""Orchestrates the full PSF estimation pipeline.

Flow: preprocess every def/ref pair -> pool edges across all pairs -> edge-based
LSF collection -> inverse-Radon empirical PSF -> parametric model fit -> optional
semi-blind deconvolution refinement -> validation report.

PSF is assumed shift-invariant within the 256x256 field, so LSFs are pooled
across all pairs before reconstruction for robustness.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from psf_estimation import edge_psf, evaluate, model as model_mod, preprocess


@dataclass
class OpticalParams:
    """Known tool optics, used for the theoretical-FWHM validation anchor."""

    na: Optional[float] = None
    wavelength: Optional[float] = None  # effective/center wavelength, same unit as pixel_pitch
    pixel_pitch: Optional[float] = None
    polarization: Optional[str] = None


@dataclass
class EstimationConfig:
    psf_size: int = 15
    method: str = "edge"  # "edge", "deconv", or "auto"
    model_name: str = "gaussian_lorentzian"
    oversample: int = 4
    min_edge_length: int = 20
    background: Optional[float] = None
    optics: OpticalParams = field(default_factory=OpticalParams)


@dataclass
class EstimationResult:
    psf: np.ndarray
    report: dict


def estimate_psf(
    image_pairs: list[tuple[np.ndarray, np.ndarray]],
    config: EstimationConfig,
) -> EstimationResult:
    """Estimate the tool PSF from loaded (def, ref) image pairs.

    Returns the native-grid PSF (sum-normalized) plus a validation report.
    """
    if not image_pairs:
        raise ValueError("no image pairs provided")

    edge_images: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    for target, reference in image_pairs:
        pp = preprocess.preprocess_pair(target, reference, background=config.background)
        # The reference carries the full patterned structure -> richest edges.
        edge_images.append(pp.reference)
        masks.append(pp.valid_mask)

    collection = edge_psf.collect_lsfs(
        edge_images,
        masks,
        psf_size=config.psf_size,
        oversample=config.oversample,
        min_length=config.min_edge_length,
    )
    psf = edge_psf.reconstruct_psf(collection, config.psf_size, oversample=config.oversample)

    if config.method == "deconv":
        from psf_estimation import deconv

        psf = deconv.refine_psf(psf, edge_images, masks, psf_size=config.psf_size)

    # Headline parametric fit on the LSF projections (FWHM not limited by the
    # inverse-Radon kernel broadening); shape model on the kernel for the tails.
    lsf_fit = model_mod.fit_lsf_gaussian(
        collection.grid, collection.lsfs, collection.angles, config.psf_size
    )
    kernel_fit = model_mod.fit_model(psf, config.model_name)

    o = config.optics
    report = evaluate.build_report(
        psf,
        pixel_pitch=o.pixel_pitch,
        na=o.na,
        wavelength=o.wavelength,
        n_edges=collection.n_edges,
        model_params={"model": lsf_fit.name, **lsf_fit.params, "residual_rms": lsf_fit.residual_rms},
        model_fwhm_px=lsf_fit.fwhm_px,
        extra={
            "method": config.method,
            "polarization": o.polarization,
            "kernel_fit": {"model": kernel_fit.name, **kernel_fit.params, "residual_rms": kernel_fit.residual_rms},
        },
    )
    return EstimationResult(psf=psf, report=report)
