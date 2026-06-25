from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np
import typer

from psf_estimation.estimator import EstimationConfig, OpticalParams, estimate_psf
from psf_estimation.io import find_pairs, load_image

app = typer.Typer(add_completion=False)


@app.command()
def estimate(
    input_dir: Path = typer.Option(..., "--input-dir", exists=True, file_okay=False, help="Folder of DID_{id}_{def,ref1}.npy images."),
    output: Path = typer.Option(..., "--output", help="Path to write the estimated PSF (.npy)."),
    psf_size: int = typer.Option(15, "--psf-size", help="Side length (pixels) of the square PSF kernel to estimate."),
    method: str = typer.Option("edge", "--method", help="Estimation method: 'edge', 'deconv', or 'auto'."),
    model_name: str = typer.Option("gaussian_lorentzian", "--model", help="Parametric model: 'gaussian' or 'gaussian_lorentzian'."),
    na: Optional[float] = typer.Option(None, "--na", help="Objective numerical aperture (for theoretical FWHM)."),
    wavelength: Optional[float] = typer.Option(None, "--wavelength", help="Effective wavelength, same length unit as --pixel-pitch."),
    pixel_pitch: Optional[float] = typer.Option(None, "--pixel-pitch", help="Detector pixel pitch, same unit as --wavelength."),
    polarization: Optional[str] = typer.Option(None, "--polarization", help="Illumination polarization (recorded in the report)."),
    background: Optional[float] = typer.Option(None, "--background", help="Scalar dark/background level; estimated per-image if omitted."),
    report: Optional[Path] = typer.Option(None, "--report", help="Path to write the JSON validation report."),
) -> None:
    """Estimate the tool PSF from a folder of defect/reference image pairs."""
    pairs = find_pairs(input_dir)
    if not pairs:
        raise typer.BadParameter(f"No DID_*_def.npy / DID_*_ref1.npy pairs found in {input_dir}")
    typer.echo(f"Found {len(pairs)} def/ref pairs")

    image_pairs = [(load_image(p.def_path), load_image(p.ref_path)) for p in pairs]
    config = EstimationConfig(
        psf_size=psf_size,
        method=method,
        model_name=model_name,
        background=background,
        optics=OpticalParams(na=na, wavelength=wavelength, pixel_pitch=pixel_pitch, polarization=polarization),
    )
    result = estimate_psf(image_pairs, config)

    output.parent.mkdir(parents=True, exist_ok=True)
    np.save(output, result.psf)
    typer.echo(f"Wrote estimated PSF to {output}")

    comp = result.report.get("theory_comparison")
    typer.echo(f"Estimated FWHM (px): {result.report['estimated_fwhm_px']:.3f} from {result.report['n_edges']} edges")
    if comp and "theoretical_fwhm_px" in comp:
        typer.echo(f"Theoretical FWHM (px): {comp['theoretical_fwhm_px']:.3f}  ratio: {comp['fwhm_ratio']:.2f}  above floor: {comp['above_diffraction_floor']}")

    if report is not None:
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(json.dumps(result.report, indent=2))
        typer.echo(f"Wrote report to {report}")


if __name__ == "__main__":
    app()
