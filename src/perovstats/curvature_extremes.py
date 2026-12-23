"""Curvature-based peak/valley area detection for PerovStats (thresholding_method: "curvature").

Valleys: traced along trough lines by Hessian curvature, then grown into the surrounding hollow.
Peaks:   the highest `peak_percent` % of the image, minus anything inside a valley.
Regions smaller than `min_area_um2` are removed from both masks.
"""
import numpy as np
from scipy import ndimage as ndi
from skimage import morphology
from skimage.feature import hessian_matrix, hessian_matrix_eigvals


def _plane_level(z):
    """Subtract a least-squares plane (removes residual tilt)."""
    yy, xx = np.mgrid[: z.shape[0], : z.shape[1]]
    A = np.c_[xx.ravel(), yy.ravel(), np.ones(z.size)]
    coef, *_ = np.linalg.lstsq(A, z.ravel(), rcond=None)
    return z - (A @ coef).reshape(z.shape)


def curvature_extremes(
    lowpass,
    pixel_to_nm_scaling,
    sigma_nm=195.3,           # Hessian scale: roughly the half-width of the troughs to trace
    curvature_percent=20,     # % of pixels with the strongest trough curvature used as valley traces
    valley_cap_percent=30,    # valleys may not grow above this height percentile of the image
    peak_percent=30,          # peaks = highest this % of the image
    min_area_um2=0.1,         # peak/valley regions smaller than this are removed
    level=True,               # remove a fitted plane first
):
    """Return (peak_mask, valley_mask), boolean arrays the same shape as `lowpass`."""
    lowpass = np.squeeze(np.asarray(lowpass, float))
    if lowpass.ndim != 2:
        raise ValueError(f"lowpass must be a 2D image, got shape {lowpass.shape}")
    scale = np.asarray(pixel_to_nm_scaling, float).ravel()
    if scale.size != 1:
        raise ValueError(f"pixel_to_nm_scaling must be a single number, got {pixel_to_nm_scaling!r}")
    pixel_to_nm_scaling = float(scale[0])

    L = _plane_level(lowpass) if level else lowpass

    # 1. Trace valleys: strongest concave curvature, excluding saddles
    sigma_px = sigma_nm / pixel_to_nm_scaling
    H = hessian_matrix(L, sigma=sigma_px, order="rc", use_gaussian_derivatives=True, mode="reflect")
    l1, l2 = hessian_matrix_eigvals(H)                    # l1 >= l2 at every pixel
    t_valley = np.percentile(l1, 100 - curvature_percent)
    t_peak = np.percentile(l2, curvature_percent)
    traces = (l1 > t_valley) & (l2 > t_peak)

    # 2. Grow each trace into connected pixels no higher than its own median height (capped)
    cap = np.percentile(L, valley_cap_percent)
    lab, n = ndi.label(traces)
    valleys = traces.copy()
    for c in range(1, n + 1):
        comp = lab == c
        fill_level = min(np.median(L[comp]), cap)
        blab, _ = ndi.label((L <= fill_level) | comp)
        keep = np.unique(blab[comp])
        valleys |= np.isin(blab, keep[keep > 0])

    # 3. Peaks: highest peak_percent % of the image, valleys take priority
    peaks = (L > np.percentile(L, 100 - peak_percent)) & ~valleys

    # 4. Remove small regions
    min_px = max(1, round(min_area_um2 * 1e6 / pixel_to_nm_scaling**2))
    peaks = morphology.remove_small_objects(peaks, max_size=min_px - 1)
    valleys = morphology.remove_small_objects(valleys, max_size=min_px - 1)
    return peaks, valleys


def classify_grains(grain_labels, peak_mask, valley_mask, min_fraction=0.5):
    """Sort labelled grains (0 = background) by the fraction of their pixels inside a peak or valley area.

    min_fraction=1.0 keeps only grains wholly inside an area; 0.5 keeps grains at least half inside.
    """
    ids = np.unique(grain_labels)
    ids = ids[ids != 0]
    frac_peak = ndi.mean(peak_mask.astype(float), grain_labels, ids)
    frac_valley = ndi.mean(valley_mask.astype(float), grain_labels, ids)

    groups = {"Lowest": [], "Highest": []}
    for gid, fp, fv in zip(ids, frac_peak, frac_valley):
        if fv >= min_fraction and fv >= fp:
            groups["Lowest"].append(int(gid))
        elif fp >= min_fraction:
            groups["Highest"].append(int(gid))
    return groups
