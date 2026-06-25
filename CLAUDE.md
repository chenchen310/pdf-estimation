# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project purpose

Estimate the point spread function (PSF) of a KLA Broadband Plasma (BBP) wafer inspection tool directly from optical images, without a known calibration target. The deliverable is a CLI: given a folder of defect/reference image pairs and the tool's optical parameters, it outputs an estimated PSF and a validation report.

Domain context:
- Images are 12-bit (values 0-4095), 256x256, stored as `.npy` arrays.
- Input folder convention: `DID_{id}_def.npy` (target/defect image) paired with `DID_{id}_ref1.npy` (reference image) sharing the same `{id}`.
- Estimation pools evidence across many pairs; the PSF is assumed shift-invariant within the 256x256 field.
- **Defects are mostly extended (not sub-resolution point sources)**, which is why the primary method is edge-based rather than a point-source/delta-patch method.

## Commands

This project uses `uv`. Python 3.10 is pinned via `.python-version`.

```bash
uv sync --extra dev          # install/sync dependencies (incl. pytest)
uv run pytest                # run the full test suite
uv run pytest tests/test_estimator.py::test_deconv_method_runs  # run a single test
uv run psf-estimation --input-dir <dir> --output psf.npy --report report.json \
    --na 0.9 --wavelength 0.266 --pixel-pitch 0.05 --polarization TE --psf-size 15
```

`--wavelength` and `--pixel-pitch` must share a length unit (e.g. µm); pass the effective/center wavelength of the broadband band. There is no lint/format command configured.

## Core algorithm (read before changing estimation logic)

**Imaging model:** both images pass through the same PSF — `I = PSF ⊗ O + noise`. A blurred step **edge** is the Edge Spread Function (ESF); its derivative is the Line Spread Function (LSF), which is a 1-D **Radon projection** of the 2-D PSF onto the edge-normal direction. Edges at many orientations therefore determine the full 2-D PSF. This is the ISO-12233 slanted-edge principle and is the backbone of the pipeline.

Two FWHM-bearing products come out of this, and the distinction matters:
- **Empirical kernel** — the 2-D PSF from inverse-Radon (`iradon`) of the pooled LSFs. It is the saved `.npy`, but `iradon`'s Hann filter slightly *broadens* it, so do not read FWHM off it as the calibrated number.
- **Parametric LSF fit** (`model.fit_lsf_gaussian`) — fits a 1-D Gaussian to each LSF and fits the projected-variance-vs-angle ellipse. This is **free of iradon broadening** and is the **headline FWHM** reported and compared to theory. It recovers synthetic ground-truth FWHM to within ~3%.

**Validation anchor:** `theory.py` computes the diffraction-limited (incoherent Airy) FWHM from NA/λ. A physically valid estimate sits at or above this floor (`above_diffraction_floor` in the report); real aberrations/defocus broaden it.

## Module architecture

`src/psf_estimation/` (src-layout; `psf-estimation` console script → `cli:app`). Data flow:
input dir → `io.find_pairs` → `io.load_image` → `estimator.estimate_psf` → `.npy` + JSON report.

- `io.py` — pair discovery (`find_pairs`) and 12-bit/256x256-validated loading (`load_image`). Only module that knows the filename convention.
- `preprocess.py` — per pair: float conversion, background subtraction, **saturation mask** (clipped pixels break linearity and are excluded from edge fitting), sub-pixel **registration** (`phase_cross_correlation`) of ref→target, difference image. Returns `PreprocessedPair`.
- `edge_psf.py` — **primary estimator.** `detect_edges` (Canny + probabilistic Hough, with border/length/saturation rejection) → `extract_oversampled_esf` (sub-pixel ESF binning; rejects non-monotone double edges) → `esf_to_lsf` → `collect_lsfs` (pools LSFs on a common oversampled grid, tagged by normal angle) → `reconstruct_psf` (`iradon`, then block-averaged to the native grid).
- `model.py` — `fit_lsf_gaussian` (headline; robust MAD outlier rejection on per-LSF variances before the ellipse fit) and `fit_model` / `fit_gaussian` / `fit_gaussian_lorentzian` (kernel-shape + tail characterization).
- `deconv.py` — **secondary** semi-blind alternating Richardson–Lucy (Fish 1995), seeded by the edge PSF; sharpens the empirical kernel. Used only when `--method deconv`.
- `theory.py` / `evaluate.py` — diffraction-limited PSF & FWHM; FWHM measurement of arbitrary kernels and assembly of the JSON validation report.
- `synth.py` — forward simulator (known PSF ⊗ synthetic edged patterns + extended defect + Poisson/read noise + 12-bit saturation). **Ground truth for every test**; `gaussian_psf` builds known kernels and `write_dataset` writes `DID_*` pairs.
- `estimator.py` — orchestrator. `estimate_psf(image_pairs, EstimationConfig)` returns `EstimationResult(psf, report)`. Pools LSFs across all pairs before reconstruction.

## Conventions

- Keep estimation logic in terms of plain numpy arrays (not file paths / CLI options) so it stays testable without the filesystem; `cli.py` is the only layer that does I/O and parameter parsing.
- Every algorithmic change should be validated against `synth.py` ground truth — the end-to-end tests in `tests/test_estimator.py` assert recovered FWHM within 10% and above the diffraction floor. Tolerances are loose to avoid RNG flakiness; tighten only with care.
- PSFs are always returned non-negative, centered, and sum-normalized to 1.
