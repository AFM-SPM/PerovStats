import numpy as np
import pandas as pd
import pytest

from perovstats.curvature_extremes import (
    _plane_level,
    classify_grains,
    curvature_extremes,
)

PX_NM = 10.0  # pixel size used for the synthetic surfaces


def make_surface(size=200, trough_col=100, dome_rc=(100, 165), width_px=15.0, depth=100.0, height=100.0):
    """A synthetic lowpass image: one straight trough running top to bottom, and one round dome beside it."""
    rr, cc = np.mgrid[:size, :size].astype(float)
    trough = -depth * np.exp(-((cc - trough_col) ** 2) / (2 * width_px**2))
    dome = height * np.exp(-((rr - dome_rc[0]) ** 2 + (cc - dome_rc[1]) ** 2) / (2 * width_px**2))
    return trough + dome


@pytest.fixture
def synthetic_surface() -> np.ndarray:
    return make_surface()


@pytest.fixture
def synthetic_masks(synthetic_surface) -> tuple[np.ndarray, np.ndarray]:
    return curvature_extremes(synthetic_surface, PX_NM, sigma_nm=150)


# ── _plane_level ─────────────────────────────────────────────────────────────

def test_plane_level_removes_plane():
    rr, cc = np.mgrid[:40, :60].astype(float)
    plane = 3.0 * cc - 2.0 * rr + 7.0
    assert np.allclose(_plane_level(plane), 0, atol=1e-9)


def test_plane_level_leaves_no_tilt(synthetic_surface):
    rr, cc = np.mgrid[:200, :200].astype(float)
    levelled = _plane_level(synthetic_surface + 0.5 * cc - 0.3 * rr + 40)

    # A plane fitted to the result should be flat and centred on zero
    A = np.c_[cc.ravel(), rr.ravel(), np.ones(rr.size)]
    coef, *_ = np.linalg.lstsq(A, levelled.ravel(), rcond=None)
    assert np.allclose(coef, 0, atol=1e-9)


# ── curvature_extremes ───────────────────────────────────────────────────────

def test_curvature_extremes_output_shape_and_type(synthetic_surface, synthetic_masks):
    peaks, valleys = synthetic_masks
    for mask in (peaks, valleys):
        assert mask.shape == synthetic_surface.shape
        assert mask.dtype == bool


def test_curvature_extremes_finds_trough_and_dome(synthetic_masks):
    peaks, valleys = synthetic_masks

    # The bottom of the trough is a valley, all the way along it
    assert valleys[:, 100].mean() > 0.9
    # The top of the dome is a peak
    assert peaks[100, 165]
    # ... and not the other way round
    assert not peaks[:, 100].any()
    assert not valleys[100, 165]


def test_curvature_extremes_valley_stays_connected(synthetic_masks):
    """The point of the method: a long trough is one connected valley, not a string of pits."""
    _, valleys = synthetic_masks
    from scipy import ndimage as ndi
    _, n = ndi.label(valleys)
    assert n == 1
    rows = np.flatnonzero(valleys.any(axis=1))
    assert rows.min() == 0 and rows.max() == valleys.shape[0] - 1


def test_curvature_extremes_peaks_and_valleys_do_not_overlap(synthetic_masks):
    peaks, valleys = synthetic_masks
    assert not (peaks & valleys).any()


def test_curvature_extremes_ignores_tilt(synthetic_surface, synthetic_masks):
    rr, cc = np.mgrid[:200, :200].astype(float)
    tilted = synthetic_surface + 2.0 * cc + 1.0 * rr
    peaks, valleys = curvature_extremes(tilted, PX_NM, sigma_nm=150)
    assert np.array_equal(peaks, synthetic_masks[0])
    assert np.array_equal(valleys, synthetic_masks[1])


@pytest.mark.parametrize(
    ("scale", "offset"),
    [
        pytest.param(9.766, 0.0, id="heights scaled"),
        pytest.param(1.0, -1500.0, id="heights offset"),
        pytest.param(1e-9, 0.0, id="heights in metres"),
    ],
)
def test_curvature_extremes_ignores_height_units(synthetic_surface, synthetic_masks, scale, offset):
    peaks, valleys = curvature_extremes(synthetic_surface * scale + offset, PX_NM, sigma_nm=150)
    assert np.array_equal(peaks, synthetic_masks[0])
    assert np.array_equal(valleys, synthetic_masks[1])


@pytest.mark.parametrize(
    ("pixel_to_nm_scaling"),
    [
        pytest.param(PX_NM, id="float"),
        pytest.param(np.float64(PX_NM), id="numpy scalar"),
        pytest.param(np.array(PX_NM), id="0-d array"),
        pytest.param(np.array([PX_NM]), id="1-element array"),
        pytest.param(pd.Series([PX_NM]), id="pandas Series (from image_statistics.csv)"),
    ],
)
def test_curvature_extremes_accepts_scaling_types(synthetic_surface, synthetic_masks, pixel_to_nm_scaling):
    peaks, valleys = curvature_extremes(synthetic_surface, pixel_to_nm_scaling, sigma_nm=150)
    assert np.array_equal(peaks, synthetic_masks[0])
    assert np.array_equal(valleys, synthetic_masks[1])


def test_curvature_extremes_squeezes_extra_axis(synthetic_surface, synthetic_masks):
    peaks, valleys = curvature_extremes(synthetic_surface[np.newaxis], PX_NM, sigma_nm=150)
    assert peaks.shape == synthetic_surface.shape
    assert np.array_equal(peaks, synthetic_masks[0])
    assert np.array_equal(valleys, synthetic_masks[1])


@pytest.mark.parametrize(
    ("lowpass", "pixel_to_nm_scaling", "message"),
    [
        pytest.param(np.zeros((5, 20, 20)), PX_NM, "2D image", id="3D image"),
        pytest.param(np.zeros(20), PX_NM, "2D image", id="1D image"),
        pytest.param(np.zeros((20, 20)), [10.0, 12.0], "single number", id="separate x and y scaling"),
    ],
)
def test_curvature_extremes_rejects_bad_input(lowpass, pixel_to_nm_scaling, message):
    with pytest.raises(ValueError, match=message):
        curvature_extremes(lowpass, pixel_to_nm_scaling)


@pytest.mark.parametrize(
    ("peak_percent"),
    [
        pytest.param(10, id="10%"),
        pytest.param(30, id="30%"),
        pytest.param(50, id="50%"),
    ],
)
def test_curvature_extremes_peak_percent_is_an_upper_limit(synthetic_surface, peak_percent):
    peaks, _ = curvature_extremes(synthetic_surface, PX_NM, sigma_nm=150, peak_percent=peak_percent)
    assert peaks.mean() <= peak_percent / 100


def test_curvature_extremes_higher_cap_grows_valleys(synthetic_surface):
    _, low_cap = curvature_extremes(synthetic_surface, PX_NM, sigma_nm=150, valley_cap_percent=10)
    _, high_cap = curvature_extremes(synthetic_surface, PX_NM, sigma_nm=150, valley_cap_percent=50)
    assert not (low_cap & ~high_cap).any()      # every valley pixel at the low cap is kept at the high cap
    assert high_cap.sum() >= low_cap.sum()


def test_curvature_extremes_removes_small_regions():
    """A small isolated pit is dropped by the area filter, but kept when the filter is off."""
    surface = make_surface()
    rr, cc = np.mgrid[:200, :200].astype(float)
    surface -= 100 * np.exp(-((rr - 30) ** 2 + (cc - 30) ** 2) / (2 * 2.0**2))   # pit ~ 4 px across
    _, kept = curvature_extremes(surface, PX_NM, sigma_nm=20, min_area_um2=0)
    _, filtered = curvature_extremes(surface, PX_NM, sigma_nm=20, min_area_um2=0.1)
    assert kept[30, 30]
    assert not filtered[30, 30]


def test_curvature_extremes_huge_min_area_removes_everything(synthetic_surface):
    peaks, valleys = curvature_extremes(synthetic_surface, PX_NM, sigma_nm=150, min_area_um2=1e6)
    assert not peaks.any()
    assert not valleys.any()


def test_curvature_extremes_on_example_lowpass(dummy_low_pass):
    """Smoke test on the real lowpass fixture used by the other tests."""
    peaks, valleys = curvature_extremes(dummy_low_pass, 10.0, sigma_nm=50, min_area_um2=0.001)
    assert peaks.shape == dummy_low_pass.shape == valleys.shape
    assert peaks.any() and valleys.any()
    assert not (peaks & valleys).any()


# ── classify_grains ──────────────────────────────────────────────────────────

@pytest.fixture
def grain_labels() -> np.ndarray:
    """Four 10-pixel grains in a row (ids 1, 2, 3, 4), with background (0) around them."""
    labels = np.zeros((3, 42), dtype=int)
    for gid in range(1, 5):
        labels[1, (gid - 1) * 10 + 1: gid * 10 + 1] = gid
    return labels


@pytest.fixture
def area_masks(grain_labels) -> tuple[np.ndarray, np.ndarray]:
    """Peak and valley masks covering set fractions of each grain:

    grain 1: 100 % peak
    grain 2:  60 % peak, 40 % valley
    grain 3: 100 % valley
    grain 4:  30 % peak, 30 % valley
    """
    peaks = np.zeros(grain_labels.shape, dtype=bool)
    valleys = np.zeros(grain_labels.shape, dtype=bool)
    peaks[1, 1:11] = True            # grain 1
    peaks[1, 11:17] = True           # grain 2: 6 of 10
    valleys[1, 17:21] = True         # grain 2: 4 of 10
    valleys[1, 21:31] = True         # grain 3
    peaks[1, 31:34] = True           # grain 4: 3 of 10
    valleys[1, 34:37] = True         # grain 4: 3 of 10
    return peaks, valleys


@pytest.mark.parametrize(
    ("min_fraction", "expected_lowest", "expected_highest"),
    [
        pytest.param(1.0, [3], [1], id="whole grain only"),
        pytest.param(0.5, [3], [1, 2], id="at least half"),
        pytest.param(0.4, [3], [1, 2], id="split grain goes to the larger share"),
        pytest.param(0.3, [3, 4], [1, 2], id="tie goes to valley"),
        pytest.param(0.1, [3, 4], [1, 2], id="every grain that touches an area"),
    ],
)
def test_classify_grains_min_fraction(grain_labels, area_masks, min_fraction, expected_lowest, expected_highest):
    groups = classify_grains(grain_labels, *area_masks, min_fraction=min_fraction)
    assert groups == {"Lowest": expected_lowest, "Highest": expected_highest}


def test_classify_grains_default_is_half(grain_labels, area_masks):
    assert classify_grains(grain_labels, *area_masks) == classify_grains(grain_labels, *area_masks, min_fraction=0.5)


def test_classify_grains_no_grain_in_both_groups(grain_labels, area_masks):
    for min_fraction in (0.01, 0.3, 0.5, 1.0):
        groups = classify_grains(grain_labels, *area_masks, min_fraction=min_fraction)
        assert not set(groups["Lowest"]) & set(groups["Highest"])


def test_classify_grains_returns_plain_ints(grain_labels, area_masks):
    groups = classify_grains(grain_labels, *area_masks)
    assert all(type(gid) is int for ids in groups.values() for gid in ids)
    assert list(groups) == ["Lowest", "Highest"]


def test_classify_grains_non_consecutive_ids(grain_labels, area_masks):
    relabelled = np.where(grain_labels > 0, grain_labels * 7, 0)     # ids 7, 14, 21, 28
    groups = classify_grains(relabelled, *area_masks, min_fraction=0.5)
    assert groups == {"Lowest": [21], "Highest": [7, 14]}


@pytest.mark.parametrize(
    ("labels"),
    [
        pytest.param(np.zeros((5, 5), dtype=int), id="no grains"),
        pytest.param(np.ones((5, 5), dtype=int), id="one grain, no areas"),
    ],
)
def test_classify_grains_empty_results(labels):
    empty = np.zeros(labels.shape, dtype=bool)
    assert classify_grains(labels, empty, empty) == {"Lowest": [], "Highest": []}


def test_curvature_extremes_and_classify_grains_together(synthetic_surface, synthetic_masks):
    """Grains on the trough are Lowest, grains on the dome are Highest."""
    labels = np.zeros(synthetic_surface.shape, dtype=int)
    labels[95:105, 95:105] = 1        # on the trough
    labels[95:105, 160:170] = 2       # on the dome
    groups = classify_grains(labels, *synthetic_masks)
    assert groups == {"Lowest": [1], "Highest": [2]}
