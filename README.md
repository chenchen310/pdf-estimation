# psf-estimation

Estimate the point spread function (PSF) of a **KLA Broadband Plasma (BBP)** wafer
inspection tool directly from optical images — no calibration target or known
point source required.

## What it does

Given a folder of defect/reference image pairs, the tool measures how the optical
system blurs the sharp edges present in the wafer patterns and reconstructs the 2-D
PSF from that blur.

**Input** — a directory of 12-bit, 256×256 `.npy` images named by convention:

| File | Meaning |
|------|---------|
| `DID_{id}_def.npy`  | target (defect) image |
| `DID_{id}_ref1.npy` | reference image |

`{id}` pairs a `def` with its `ref1`. Evidence is pooled across **all** pairs; the
PSF is assumed shift-invariant within the 256×256 field.

**Output**
- `--output` : the estimated PSF as a `.npy` array — non-negative, centered,
  sum-normalized to 1, on the native pixel grid (`--psf-size` × `--psf-size`).
- `--report` *(optional)* : a JSON validation report (estimated vs.
  diffraction-limited FWHM, model parameters, number of edges used).

## Install

Uses [`uv`](https://docs.astral.sh/uv/); Python 3.10 is pinned via `.python-version`.

```bash
uv sync --extra dev      # create the venv and install deps (incl. pytest)
```

## Usage

```bash
uv run psf-estimation \
    --input-dir path/to/images \
    --output psf.npy \
    --report report.json \
    --psf-size 15 \
    --na 0.9 --wavelength 0.266 --pixel-pitch 0.05 --polarization TE
```

### Options

| Option | Default | Description |
|--------|---------|-------------|
| `--input-dir` | *(required)* | Folder of `DID_{id}_{def,ref1}.npy` images. |
| `--output` | *(required)* | Path to write the estimated PSF (`.npy`). |
| `--report` | none | Path to write the JSON validation report. |
| `--psf-size` | `15` | Side length (px) of the square PSF kernel. |
| `--method` | `edge` | `edge` (primary) or `deconv` (edge + semi-blind RL refinement). |
| `--model` | `gaussian_lorentzian` | Kernel-shape model: `gaussian` or `gaussian_lorentzian`. |
| `--na` | none | Objective numerical aperture (enables the theoretical-FWHM check). |
| `--wavelength` | none | Effective wavelength of the band. |
| `--pixel-pitch` | none | Detector pixel pitch. |
| `--polarization` | none | Illumination polarization (recorded in the report). |
| `--background` | per-image estimate | Scalar dark/background level to subtract. |

> **Units:** `--wavelength` and `--pixel-pitch` must be given in the **same length
> unit** (e.g. µm). For the broadband source, pass the band's *effective/center*
> wavelength.

## How the algorithm works

**Imaging model.** Each recorded image is the true reflectance blurred by the tool
PSF plus noise: `I = PSF ⊗ O + noise`. Both target and reference pass through the
*same* PSF.

**Edge-based (slanted-edge) estimation.** Rather than needing a point-like defect,
the method uses the abundant sharp **step edges** already present in the wafer
patterns as the test signal:

```
   true edge:   ___|‾‾‾     a sharp step (the object)
   recorded:    __/‾‾       blurred step  = Edge Spread Function (ESF)
   derivative:  _/\_        d(ESF)/dx     = Line Spread Function (LSF)
```

The LSF is a **1-D projection (Radon projection) of the 2-D PSF** along the edge
normal. Collecting LSFs from edges at many orientations and applying an
**inverse Radon transform** reconstructs the full 2-D PSF — the same principle as
CT reconstruction, and the standard ISO-12233 technique for measuring optical MTF.
Sub-pixel edge positions let the ESF be sampled finer than the pixel grid, so a PSF
only a couple of pixels wide can still be resolved.

**Two FWHM products (important).** The saved kernel comes from inverse Radon, whose
reconstruction filter slightly *broadens* it. So the **headline FWHM is taken from a
separate parametric fit to the LSF projections** (`model.fit_lsf_gaussian`), which is
free of that broadening and recovers synthetic ground-truth FWHM to within ~3%. Do
not read the calibrated FWHM off the raw kernel.

**Optional refinement** (`--method deconv`). A semi-blind alternating
Richardson–Lucy step (Fish et al., 1995), seeded by the edge-based PSF, sharpens the
empirical kernel and cross-checks the result. Plain Richardson–Lucy alone cannot
estimate a PSF without a known sharp object, so it is only a refinement here.

**Validation.** From the known NA and wavelength, the diffraction-limited (Airy)
FWHM is computed as a physical floor. A valid estimate sits **at or above** that
floor — real aberrations and defocus only broaden the PSF.

### Report fields

| Key | Meaning |
|-----|---------|
| `model_fwhm_px` | Headline estimated FWHM (px), from the LSF-projection fit. |
| `n_edges` | Number of usable edges pooled across all pairs. |
| `theory_comparison.theoretical_fwhm_px` | Diffraction-limited FWHM (px) from NA/λ. |
| `theory_comparison.fwhm_ratio` | Estimated ÷ theoretical FWHM. |
| `theory_comparison.above_diffraction_floor` | `true` if the estimate is physically plausible. |
| `model_params`, `kernel_fit` | Fitted Gaussian / Gaussian+Lorentzian parameters. |

## Pipeline / modules

`src/psf_estimation/` (src-layout; the `psf-estimation` console script → `cli:app`):

| Module | Role |
|--------|------|
| `io` | Discover `DID_*` pairs; load + validate 12-bit 256×256 images. |
| `preprocess` | Background subtraction, saturation masking, sub-pixel registration, difference. |
| `edge_psf` | **Primary**: edge detection → sub-pixel ESF → LSF → inverse-Radon 2-D PSF. |
| `model` | LSF-projection fit (headline FWHM) + Gaussian / Gaussian+Lorentzian kernel fits. |
| `deconv` | Secondary semi-blind alternating Richardson–Lucy refinement. |
| `theory` | Diffraction-limited PSF and FWHM from NA/λ. |
| `evaluate` | Measure FWHM of arbitrary kernels; assemble the JSON report. |
| `synth` | Forward simulator (known PSF ⊗ patterns + noise + saturation) — test ground truth. |
| `estimator` | Orchestrates the full pipeline; returns `(psf, report)`. |
| `cli` | Typer command-line interface and file I/O. |

## Testing

```bash
uv run pytest
```

`synth.py` generates image pairs from a *known* PSF, so the end-to-end tests assert
that the recovered FWHM is within ~10% of ground truth and above the diffraction
floor. Tolerances are loose to avoid RNG flakiness.

## Status & limitations

- Validated against the **synthetic simulator only** — real BBP behavior (true
  patterns, partial coherence, field-dependent aberrations) is not yet exercised.
- Edge-detector thresholds (Canny σ, Hough length, monotonicity tolerance) are tuned
  to synthetic images and will likely need adjustment on real data.
- The Gaussian+Lorentzian scatter-tail model is untested on realistic PSFs.
- Assumes a single shift-invariant PSF across the 256×256 field.

When running on real images, inspect the detected-edge count and the ESF/LSF shapes
before trusting the FWHM number.
