# How PerovStats processes a scan

This page describes what goes into PerovStats, what happens to each scan, and what comes out. For how to run it, see the [usage guide](usage.md).

## Input

- **AFM scan files**, for example `.spm`. Every scan in one run should be of the same sample at the same scale, because the settings are worked out once and applied to all of them.
- **Settings**, from `src/perovstats/default_config.yaml`, then your own config file if you give one (see the [configuration guide](config.md)), then anything set in the notebook or on the command line.

## Processing steps

For each scan, PerovStats:

1. **Loads the height map** from the chosen data channel (usually `Height`).
2. **Splits the frequencies** (optional, `fourier: run`). A Fourier transform separates the fine detail of the perovskite grains (the **high-pass** image) from the large-scale shape of the material underneath (the **low-pass** image). The cutoff wavelength is set in the settings or found automatically.
3. **Segments the grains.** It outlines the grain boundaries in the high-pass image using the *cellpose* machine-learning model (or, for quick previews only, the *traditional* method; see the [segmentation guide](segmentation.md)), then tidies stray lines from the outline.
4. **Finds smears** (optional, `remove_smears: run`): scanning errors where the AFM tip couldn't drop back quickly enough after a tall feature, leaving horizontal streaks.
5. **Identifies and measures the grains.** It turns the outlines into individual grains, then removes:
   - grains smaller than the minimum size
   - grains touching the edge of the scan (only partly measured)
   - grains touching a smear
   - grains that are outliers in size or shape (optional, `outliers: remove_outliers`)

   It then measures every remaining grain, plus averages for the whole scan.
6. **Saves the results**: images, statistics (`.csv`) and the settings used (`.yaml`).

The optional [isolate_extremes](../notebooks/isolate_extremes.ipynb) notebook can then be run on the results to pick out the grains in the high (peak) and low (valley) areas of each scan.

## Output

Each scan gets its own folder, named after the scan file (including its extension, for example `my_scan.spm/`). It is placed:

- **From the command line:** directly in the output folder (`output_dir` in the settings, `./output` by default, or `-o`).
- **From the multi-process notebook:** in `output_dir / run_name`, so each run's results stay together.

```text
<output folder>/
└─ [scan name]/
   ├─ images/
   │  ├─ graphs/
   │  │  ├─ [scan name]_grain_areas_hist.png
   │  │  └─ [scan name]_grain_circularity_hist.png
   │  ├─ npz/
   │  │  ├─ [scan name]_grains.npz
   │  │  ├─ [scan name]_highpass.npz
   │  │  ├─ [scan name]_lowpass.npz
   │  │  └─ [scan name]_original.npz
   │  ├─ [scan name]_highpass.png
   │  ├─ [scan name]_highpass_mask.png
   │  ├─ [scan name]_lowpass.png
   │  ├─ [scan name]_original.png
   │  ├─ [scan name]_original_mask.png
   │  ├─ [scan name]_rgb_grains.png
   │  ├─ [scan name]_smears.png
   │  └─ [scan name]_extremes.png        ← only after running isolate_extremes
   ├─ config.yaml
   ├─ grain_statistics.csv
   └─ image_statistics.csv
```

### Images

Which images are saved is set by `image_set` in the settings.

| File | What it shows |
| --- | --- |
| `_original.png` | The scan as loaded |
| `_lowpass.png` | The large-scale shape of the material underneath (removed before finding grains) |
| `_highpass.png` | The perovskite detail that grains are found in |
| `_highpass_mask.png` | The high-pass image with the grain outlines drawn on (numbered if `number_grains` is on) |
| `_original_mask.png` | The original scan with the grain outlines drawn on |
| `_rgb_grains.png` | Each grain filled in a different colour |
| `_smears.png` | The grain outlines with any smears found highlighted |
| `graphs/_grain_areas_hist.png`, `graphs/_grain_circularity_hist.png` | Histograms of grain area and circularity |
| `_extremes.png` | Peak and valley grains, and the areas they were picked from (added by isolate_extremes) |

Every image has a scale bar if `scalebar` is on.

### Data files

| File | Contents |
| --- | --- |
| `grain_statistics.csv` | One row per grain: its area, circularity and other measurements. After isolate_extremes has run, it also has `is_lowest_extreme` / `is_highest_extreme` columns marking the valley and peak grains. |
| `image_statistics.csv` | One row for the scan: number of grains, grains per nm², mean, median and mode grain size, pixel size, and values chosen during processing (such as the cutoff wavelength and segmentation threshold). |
| `config.yaml` | Every setting used, so the run can be repeated exactly. After isolate_extremes has run, it also has an `extremes_isolation` section with the method and settings used. |
| `npz/*.npz` | The images and grain outlines as data arrays, for further analysis in Python (isolate_extremes reads these). |

The demo notebook saves slightly differently, because it runs both segmentation methods: images go in `images/traditional/` and `images/cellpose/`, and the statistics are saved as `grain_statistics_<method>.csv` and `image_statistics_<method>.csv`.
