import numpy as np
import pytest

from perovstats.core.classes import ImageData, PerovStats
from perovstats.fourier import (
    apply_cutoff,
    create_frequency_mask,
    find_cutoff,
    perform_fourier,
    remove_extremes,
    split_frequencies,
)


def two_wave_image(n: int = 128, long_period_px: int = 64, short_period_px: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """An image made of one long wave and one short wave, both running left to right.

    Cosines centred on the pixel edges reflect seamlessly at the image border, so the mirror-padding in
    `perform_fourier` adds nothing and the two waves can be separated exactly.
    """
    x = np.arange(n) + 0.5
    rows = np.ones((n, 1))
    long_wave = 10 * np.cos(2 * np.pi * x / long_period_px)[None, :] * rows
    short_wave = np.cos(2 * np.pi * x / short_period_px)[None, :] * rows
    return long_wave, short_wave


# ── split_frequencies ────────────────────────────────────────────────────────

@pytest.fixture
def fourier_config(dummy_perovstats_object: PerovStats) -> dict:
    """The default config with the frequency-splitting options set explicitly, so the tests don't depend on them."""
    config = dummy_perovstats_object.config
    config["fourier"].update({"run": True, "edge_width": 0, "cutoff_nm": None, "cutoff_bounds": [None, None], "min_rms": 5})
    return config


@pytest.mark.parametrize(
    ("split_freq_nm", "config_cutoff_nm", "expected_cutoff_nm"),
    [
        pytest.param(10.0, None, 10.0, id="cutoff given (slider)"),
        pytest.param(None, 20.0, 20.0, id="cutoff from config"),
        pytest.param(10.0, 20.0, 10.0, id="given cutoff overrides config"),
    ],
)
def test_split_frequencies_set_cutoff(
    fourier_config: dict,
    dummy_image_data_object: ImageData,
    split_freq_nm: float | None,
    config_cutoff_nm: float | None,
    expected_cutoff_nm: float,
):
    fourier_config["fourier"]["cutoff_nm"] = config_cutoff_nm
    image_data = dummy_image_data_object
    image_data.high_pass = None
    image_data.low_pass = None

    split_frequencies(fourier_config, image_data, split_freq_nm=split_freq_nm)

    image = image_data.image_original
    assert image_data.success
    assert image_data.high_pass.shape == image.shape
    assert image_data.low_pass.shape == image.shape
    assert np.allclose(image_data.high_pass + image_data.low_pass, image)
    assert image_data.cutoff_freq_nm == expected_cutoff_nm
    # cutoff is kept as a fraction of the Nyquist wavelength (2 pixels) for reference
    assert np.isclose(image_data.cutoff, 2 * image_data.pixel_to_nm_scaling / expected_cutoff_nm)


def test_split_frequencies_finds_cutoff(fourier_config: dict, dummy_image_data_object: ImageData):
    """With no cutoff given or in the config, one is found automatically."""
    image_data = dummy_image_data_object
    split_frequencies(fourier_config, image_data, split_freq_nm=None)

    assert image_data.success
    assert image_data.cutoff_freq_nm == pytest.approx(7.124755859375)
    assert np.allclose(image_data.high_pass + image_data.low_pass, image_data.image_original)


def test_split_frequencies_no_cutoff_found(fourier_config: dict, dummy_image_data_object: ImageData):
    """If no cutoff can be found, the image is marked as failed and left unsplit."""
    fourier_config["fourier"]["min_rms"] = 1000
    image_data = dummy_image_data_object
    image_data.high_pass = None
    image_data.low_pass = None

    split_frequencies(fourier_config, image_data, split_freq_nm=None)

    assert image_data.success is False
    assert image_data.high_pass is None
    assert image_data.low_pass is None


def test_split_frequencies_disabled(fourier_config: dict, dummy_image_data_object: ImageData):
    """With splitting turned off, the whole image is used as the high-pass and the low-pass is empty."""
    fourier_config["fourier"]["run"] = False
    image_data = dummy_image_data_object

    split_frequencies(fourier_config, image_data, split_freq_nm=10.0)

    assert np.array_equal(image_data.high_pass, image_data.image_original)
    assert np.array_equal(image_data.low_pass, np.zeros_like(image_data.image_original))


# ── perform_fourier ──────────────────────────────────────────────────────────

def test_perform_fourier(dummy_original_image: np.ndarray):
    """The high-pass and low-pass images add back up to the original."""
    high_pass, low_pass = perform_fourier(dummy_original_image, cutoff_nm=10.0, edge_width=0, pixel_to_nm_scaling=1.0)

    assert high_pass.shape == dummy_original_image.shape
    assert low_pass.shape == dummy_original_image.shape
    assert np.allclose(high_pass + low_pass, dummy_original_image)


@pytest.mark.parametrize(
    ("pixel_to_nm_scaling"),
    [
        pytest.param(1.0, id="1 nm pixels"),
        pytest.param(5.0, id="5 nm pixels"),
    ],
)
def test_perform_fourier_separates_wavelengths(pixel_to_nm_scaling: float):
    """Waves shorter than the cutoff go to the high-pass, longer ones to the low-pass, whatever the pixel size."""
    long_wave, short_wave = two_wave_image(long_period_px=64, short_period_px=4)
    cutoff_nm = 16 * pixel_to_nm_scaling     # between the two wavelengths (4 and 64 pixels)

    high_pass, low_pass = perform_fourier(
        long_wave + short_wave, cutoff_nm=cutoff_nm, edge_width=0, pixel_to_nm_scaling=pixel_to_nm_scaling
    )

    assert np.allclose(high_pass, short_wave, atol=1e-9)
    assert np.allclose(low_pass, long_wave, atol=1e-9)


# ── find_cutoff ──────────────────────────────────────────────────────────────

@pytest.mark.parametrize(
    ("edge_width", "min_cutoff_nm", "max_cutoff_nm", "min_rms", "pixel_to_nm_scaling", "expected"),
    [
        pytest.param(0, None, None, 5, 1, 7.124755859375, id="Successful cutoff calculation"),
        pytest.param(0, 2, 50, 5, 1, 7.124755859375, id="Successful cutoff calculation within bounds"),
        pytest.param(0, None, None, 10, 1, 12.499267578125, id="Rougher target gives a longer cutoff"),
        pytest.param(0, None, None, 1000, 1, None, id="No cutoff found (target too rough)"),
        pytest.param(0.03, 400, 600, 0, 1, None, id="No cutoff found (bounds longer than the scan)"),
    ],
)
def test_find_cutoff(
    dummy_image_data_object: ImageData,
    edge_width: float,
    min_cutoff_nm: float | None,
    max_cutoff_nm: float | None,
    min_rms: float,
    pixel_to_nm_scaling: float,
    expected: float | None,
):
    """Test finding an ideal cutoff wavelength (nm) for the image."""
    cutoff = find_cutoff(
        image_object=dummy_image_data_object,
        edge_width=edge_width,
        min_cutoff_nm=min_cutoff_nm,
        max_cutoff_nm=max_cutoff_nm,
        min_rms=min_rms,
        pixel_to_nm_scaling=pixel_to_nm_scaling,
    )
    if expected is None:
        assert cutoff is None
    else:
        assert cutoff == pytest.approx(expected)


def test_find_cutoff_stays_within_bounds(dummy_image_data_object: ImageData):
    cutoff = find_cutoff(
        image_object=dummy_image_data_object,
        edge_width=0,
        min_cutoff_nm=5,
        max_cutoff_nm=30,
        min_rms=5,
        pixel_to_nm_scaling=1,
    )
    assert 5 <= cutoff <= 30


# ── apply_cutoff ─────────────────────────────────────────────────────────────

def test_apply_cutoff_hard_threshold() -> None:
    """With no edge width, frequencies at or above 1 / cutoff are kept (1) and the rest removed (0)."""
    f_grid = np.linspace(0, 1, 100).reshape(10, 10)      # cycles per nm
    cutoff_nm = 2.0                                      # i.e. 0.5 cycles per nm
    mask = apply_cutoff(f_grid, cutoff_nm=cutoff_nm, edge_width=0)

    assert mask.shape == (10, 10)
    assert np.all(np.isin(mask, [0, 1]))
    assert mask[f_grid < 1 / cutoff_nm].max() == 0
    assert mask[f_grid >= 1 / cutoff_nm].min() == 1


def test_apply_cutoff_soft_threshold() -> None:
    """With an edge width, the mask rises smoothly from 0 to 1, passing 0.5 at the cutoff frequency."""
    f_grid = np.linspace(0, 1, 101)                      # includes exactly 0.5
    cutoff_nm = 2.0
    mask = apply_cutoff(f_grid, cutoff_nm=cutoff_nm, edge_width=0.1)

    assert mask.min() >= 0
    assert mask.max() <= 1
    assert np.any((mask > 0) & (mask < 1))
    assert np.all(np.diff(mask) >= 0)                    # never decreases with frequency
    assert np.isclose(mask[f_grid == 0.5][0], 0.5)


@pytest.mark.parametrize(
    ("cutoff_nm"),
    [
        pytest.param(0, id="zero"),
        pytest.param(-5, id="negative"),
    ],
)
def test_apply_cutoff_rejects_non_positive_cutoff(cutoff_nm: float) -> None:
    with pytest.raises(ValueError, match="must be positive"):
        apply_cutoff(np.linspace(0, 1, 10), cutoff_nm=cutoff_nm)


# ── create_frequency_mask ────────────────────────────────────────────────────

@pytest.mark.parametrize(
    ("pixel_to_nm_scaling"),
    [
        pytest.param(1.0, id="1 nm pixels"),
        pytest.param(2.0, id="2 nm pixels"),
    ],
)
def test_create_frequency_mask(dummy_original_image, pixel_to_nm_scaling: float) -> None:
    """The grid holds the real spatial frequency of each Fourier component, in cycles per nm."""
    shape = dummy_original_image.shape
    nyquist = 0.5 / pixel_to_nm_scaling                  # highest frequency the image can hold

    freq_grid = create_frequency_mask(dummy_original_image, pixel_to_nm_scaling)

    assert freq_grid.shape == shape
    assert freq_grid[0, 0] == 0.0
    # The first step along each axis is one cycle across the whole image
    assert np.isclose(freq_grid[0, 1], 1 / (shape[1] * pixel_to_nm_scaling))
    assert np.isclose(freq_grid[1, 0], 1 / (shape[0] * pixel_to_nm_scaling))
    # Positive and negative frequencies are the same distance from zero
    assert np.isclose(freq_grid[0, 1], freq_grid[0, -1])
    assert np.isclose(freq_grid[1, 0], freq_grid[-1, 0])
    # The middle of each axis is the Nyquist frequency
    half_shape = (shape[0] // 2, shape[1] // 2)
    assert np.isclose(freq_grid[0, half_shape[1]], nyquist)
    assert np.isclose(freq_grid[half_shape[0], 0], nyquist)
    assert np.isclose(freq_grid[half_shape[0], half_shape[1]], nyquist * np.sqrt(2))


# ── remove_extremes ──────────────────────────────────────────────────────────

def test_remove_extremes():
    """Values are clipped to the 1st and 99th percentiles."""
    values = np.arange(1001, dtype=float)
    clipped = remove_extremes(values)

    assert clipped.min() == pytest.approx(np.percentile(values, 1))
    assert clipped.max() == pytest.approx(np.percentile(values, 99))
    assert np.array_equal(clipped[100:900], values[100:900])     # the middle is untouched
