"""Edge-based (slanted-edge) PSF estimation -- the primary estimator.

A blurred step edge is the Edge Spread Function (ESF). Its derivative is the
Line Spread Function (LSF), which is a 1-D projection (Radon projection) of the
2-D PSF onto the edge-normal direction. Collecting LSFs from straight edges at
many orientations lets us reconstruct the 2-D PSF by inverse Radon transform.

Sub-pixel edge positions let the ESF be sampled finer than the pixel grid
(standard ISO-12233 technique); the reconstruction is computed on that fine grid
and then block-averaged down to the native pixel output grid.

Pipeline: detect_edges -> extract_oversampled_esf -> esf_to_lsf -> collect_lsfs
-> reconstruct_psf.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d
from skimage.feature import canny
from skimage.measure import block_reduce
from skimage.transform import iradon, probabilistic_hough_line


@dataclass
class EdgeSegment:
    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def length(self) -> float:
        return float(np.hypot(self.x1 - self.x0, self.y1 - self.y0))

    @property
    def mid(self) -> tuple[float, float]:
        return (0.5 * (self.x0 + self.x1), 0.5 * (self.y0 + self.y1))

    @property
    def direction(self) -> tuple[float, float]:
        L = self.length
        return ((self.x1 - self.x0) / L, (self.y1 - self.y0) / L)

    @property
    def normal_angle(self) -> float:
        """Angle of the edge normal in [0, pi), the Radon projection angle."""
        ex, ey = self.direction
        ang = np.arctan2(ex, -ey)  # normal = (-ey, ex); atan2(ny, nx) rotated
        return float(ang % np.pi)


def detect_edges(
    image: np.ndarray,
    valid_mask: np.ndarray | None = None,
    *,
    min_length: int = 20,
    canny_sigma: float = 2.0,
    border: int = 8,
) -> list[EdgeSegment]:
    """Detect straight step-edge segments via Canny + probabilistic Hough.

    Rejects segments that are too short, touch the border, or pass through
    invalid (saturated) pixels.
    """
    finite = np.nan_to_num(image, nan=0.0)
    norm = (finite - finite.min()) / (np.ptp(finite) + 1e-9)
    edge_map = canny(norm, sigma=canny_sigma)
    lines = probabilistic_hough_line(edge_map, threshold=10, line_length=min_length, line_gap=3)

    h, w = image.shape
    segments: list[EdgeSegment] = []
    for (x0, y0), (x1, y1) in lines:
        seg = EdgeSegment(x0, y0, x1, y1)
        if seg.length < min_length:
            continue
        if min(x0, x1) < border or max(x0, x1) >= w - border:
            continue
        if min(y0, y1) < border or max(y0, y1) >= h - border:
            continue
        if valid_mask is not None and not _segment_valid(seg, valid_mask):
            continue
        segments.append(seg)
    return segments


def _segment_valid(seg: EdgeSegment, valid_mask: np.ndarray, samples: int = 25) -> bool:
    ts = np.linspace(0, 1, samples)
    xs = np.round(seg.x0 + ts * (seg.x1 - seg.x0)).astype(int)
    ys = np.round(seg.y0 + ts * (seg.y1 - seg.y0)).astype(int)
    return bool(valid_mask[ys, xs].all())


def extract_oversampled_esf(
    image: np.ndarray,
    seg: EdgeSegment,
    *,
    half_window: float,
    oversample: int = 4,
    edge_fraction: float = 0.8,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Sample a band around `seg` and bin intensities vs signed edge distance.

    Returns (radial_positions, esf) on a uniform grid of step 1/oversample over
    [-half_window, half_window], or None if the edge is too weak / non-monotone.
    """
    ex, ey = seg.direction
    nx, ny = -ey, ex
    midx, midy = seg.mid
    margin = int(np.ceil(half_window)) + 2

    xlo = max(int(np.floor(min(seg.x0, seg.x1))) - margin, 0)
    xhi = min(int(np.ceil(max(seg.x0, seg.x1))) + margin, image.shape[1] - 1)
    ylo = max(int(np.floor(min(seg.y0, seg.y1))) - margin, 0)
    yhi = min(int(np.ceil(max(seg.y0, seg.y1))) + margin, image.shape[0] - 1)

    ys, xs = np.mgrid[ylo : yhi + 1, xlo : xhi + 1]
    du = (xs - midx) * ex + (ys - midy) * ey
    ds = (xs - midx) * nx + (ys - midy) * ny
    in_band = (np.abs(du) <= edge_fraction * seg.length / 2.0) & (np.abs(ds) <= half_window)
    if in_band.sum() < 30:
        return None

    dist = ds[in_band].ravel()
    vals = image[ys[in_band], xs[in_band]].ravel()

    # Sub-pixel edge offset: 50% crossing of a coarse-binned ESF.
    offset = _half_crossing(dist, vals)
    if offset is None:
        return None
    dist = dist - offset

    grid = np.arange(-half_window, half_window + 1e-9, 1.0 / oversample)
    esf = _bin_average(dist, vals, grid)
    if np.isnan(esf).any():
        esf = _interp_nans(esf)

    # Orient as a rising edge and check monotonicity (reject double edges).
    if esf[-1] < esf[0]:
        esf = esf[::-1].copy()
        grid = -grid[::-1].copy()
    if not _is_monotone_step(esf):
        return None
    return grid, esf


def _half_crossing(dist: np.ndarray, vals: np.ndarray, nbins: int = 21) -> float | None:
    edges = np.linspace(dist.min(), dist.max(), nbins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    idx = np.clip(np.digitize(dist, edges) - 1, 0, nbins - 1)
    prof = np.array([vals[idx == b].mean() if np.any(idx == b) else np.nan for b in range(nbins)])
    prof = _interp_nans(prof)
    lo, hi = np.percentile(prof, 10), np.percentile(prof, 90)
    if hi - lo < 1e-6:
        return None
    half = 0.5 * (lo + hi)
    crossings = np.where(np.diff(np.sign(prof - half)))[0]
    if crossings.size == 0:
        return None
    c = crossings[len(crossings) // 2]
    # Linear interpolation between adjacent bin centers for the crossing position.
    x0, x1 = centers[c], centers[c + 1]
    y0, y1 = prof[c], prof[c + 1]
    return float(x0 + (half - y0) * (x1 - x0) / (y1 - y0 + 1e-12))


def _bin_average(dist: np.ndarray, vals: np.ndarray, grid: np.ndarray) -> np.ndarray:
    step = grid[1] - grid[0]
    edges = np.concatenate([grid - step / 2, [grid[-1] + step / 2]])
    idx = np.digitize(dist, edges) - 1
    out = np.full(grid.size, np.nan)
    for b in range(grid.size):
        sel = idx == b
        if np.any(sel):
            out[b] = vals[sel].mean()
    return out


def _interp_nans(arr: np.ndarray) -> np.ndarray:
    arr = arr.copy()
    nans = np.isnan(arr)
    if nans.all():
        return np.zeros_like(arr)
    arr[nans] = np.interp(np.flatnonzero(nans), np.flatnonzero(~nans), arr[~nans])
    return arr


def _is_monotone_step(esf: np.ndarray, tol: float = 0.15) -> bool:
    """True if the ESF is a single rising step (not a bar's double edge)."""
    rng = esf.max() - esf.min()
    if rng < 1e-6:
        return False
    smoothed = gaussian_filter1d(esf, 1.0)
    drops = np.diff(smoothed)
    backslide = -drops[drops < 0].sum()
    return backslide <= tol * rng


def esf_to_lsf(grid: np.ndarray, esf: np.ndarray, smooth: float = 1.0) -> np.ndarray:
    """Differentiate an ESF into a normalized, non-negative LSF on `grid`."""
    esf_s = gaussian_filter1d(esf.astype(float), smooth)
    lsf = np.gradient(esf_s, grid)
    lsf = np.clip(lsf, 0, None)
    area = np.trapezoid(lsf, grid)
    if area <= 0:
        return np.zeros_like(lsf)
    return lsf / area


@dataclass
class LSFCollection:
    grid: np.ndarray  # common radial axis (pixels), length M
    angles: np.ndarray  # projection angle per LSF (radians), length K
    lsfs: np.ndarray  # (K, M) normalized LSFs
    n_edges: int

    def projection_for_angle(self, angle: float) -> np.ndarray:
        sel = np.isclose(self.angles, angle)
        return self.lsfs[sel].mean(axis=0)


def collect_lsfs(
    images: list[np.ndarray],
    masks: list[np.ndarray] | None = None,
    *,
    psf_size: int = 15,
    oversample: int = 4,
    min_length: int = 20,
) -> LSFCollection:
    """Detect edges across images and accumulate per-edge LSFs on a common grid."""
    half_window = psf_size / 2.0
    grid = np.arange(-half_window, half_window + 1e-9, 1.0 / oversample)
    angles: list[float] = []
    lsfs: list[np.ndarray] = []
    n_edges = 0

    if masks is None:
        masks = [None] * len(images)
    for image, mask in zip(images, masks):
        for seg in detect_edges(image, mask, min_length=min_length):
            res = extract_oversampled_esf(image, seg, half_window=half_window, oversample=oversample)
            if res is None:
                continue
            seg_grid, esf = res
            esf_on_grid = np.interp(grid, seg_grid, esf)
            lsf = esf_to_lsf(grid, esf_on_grid)
            if lsf.max() <= 0:
                continue
            angles.append(seg.normal_angle)
            lsfs.append(lsf)
            n_edges += 1

    if n_edges == 0:
        raise RuntimeError("No usable edges found for PSF estimation")
    return LSFCollection(grid=grid, angles=np.array(angles), lsfs=np.array(lsfs), n_edges=n_edges)


def reconstruct_psf(
    collection: LSFCollection,
    psf_size: int,
    *,
    oversample: int = 4,
    n_angle_bins: int = 24,
) -> np.ndarray:
    """Inverse-Radon reconstruct the 2-D PSF, block-averaged to the native grid.

    LSFs are averaged within fine angular bins (denoising and giving iradon a
    set of distinct projection angles), reconstructed on the oversampled grid,
    then block-reduced by `oversample` to the native pixel output.
    """
    bin_edges = np.linspace(0, np.pi, n_angle_bins + 1)
    bin_idx = np.clip(np.digitize(collection.angles, bin_edges) - 1, 0, n_angle_bins - 1)

    proj_angles_deg: list[float] = []
    projections: list[np.ndarray] = []
    for b in range(n_angle_bins):
        sel = bin_idx == b
        if not np.any(sel):
            continue
        projections.append(collection.lsfs[sel].mean(axis=0))
        proj_angles_deg.append(np.degrees(0.5 * (bin_edges[b] + bin_edges[b + 1])))

    sinogram = np.array(projections).T  # (radial, n_angles)
    fine_size = psf_size * oversample
    fine_psf = iradon(
        sinogram,
        theta=np.array(proj_angles_deg),
        output_size=fine_size,
        filter_name="hann",
        circle=True,
    )
    fine_psf = np.clip(fine_psf, 0, None)
    psf = block_reduce(fine_psf, (oversample, oversample), np.mean)
    psf = _crop_or_pad(psf, psf_size)
    total = psf.sum()
    if total <= 0:
        raise RuntimeError("Degenerate PSF reconstruction")
    return psf / total


def _crop_or_pad(arr: np.ndarray, size: int) -> np.ndarray:
    out = np.zeros((size, size))
    h, w = arr.shape
    sh, sw = (h - size) // 2, (w - size) // 2
    ah, aw = max(sh, 0), max(sw, 0)
    bh, bw = max(-sh, 0), max(-sw, 0)
    ch = min(size, h - ah) if sh >= 0 else min(size, h)
    cw = min(size, w - aw) if sw >= 0 else min(size, w)
    out[bh : bh + ch, bw : bw + cw] = arr[ah : ah + ch, aw : aw + cw]
    return out
