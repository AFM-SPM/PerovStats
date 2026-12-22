# Segmentation: finding the grains

*Segmentation* is the step where PerovStats draws the boundary around each grain.

> **Use cellpose for your results.** Cellpose is the segmentation method PerovStats is designed around, and the only one intended for data you will analyse or publish. The traditional method is kept only for quick previews and testing. Its grain outlines are not reliable enough for real results.

Even cellpose isn't perfect: it will sometimes split a grain in two or merge neighbouring grains. Improvements are planned.

## The two methods

| | **Cellpose** (use this) | Traditional (previews only) |
| --- | --- | --- |
| **For** | All real results | Quick checks and testing |
| **Accuracy** | Good | Not reliable enough for results |
| **Tuning needed** | None | Yes, for every new kind of sample |
| **Speed** (512 × 512 scan) | Around 10 minutes on a normal computer; much faster with an Nvidia GPU | Seconds |
| **First run** | Downloads the model (about 1 GB, once) | Nothing extra |

The traditional method can still be handy for checking that a scan loads and splits properly before starting a long cellpose run. The [demo notebook](../notebooks/perovstats-demo.ipynb) runs both on the same scan, so you can see the difference for yourself.

---

## Cellpose (recommended)

### How it works

[Cellpose](https://www.cellpose.org/) is a machine-learning model trained to find the outlines of objects in images. It is designed for cells, but works well on grains too. PerovStats:

1. Runs the model on the high-pass image to find each grain.
2. Closes any small gaps in the outlines.
3. Traces the boundaries as thin lines, following the lowest points between grains (`height_bias`, as above).

### Things to know

- **No tuning:** cellpose has no settings to adjust in PerovStats.
- **GPU:** if the computer has an Nvidia GPU that PyTorch can use, cellpose uses it automatically and runs much faster. The [installation guide](installation.md) shows how to check this.
- **First run:** the model (about 1 GB) downloads automatically the first time. After that it's reused.
- **Warnings:** messages may appear when cellpose finishes. They can be ignored as long as a green `SUCCESS` line follows.

---

## Traditional (previews only)

> Not intended for results; see the note at the top of this page.

### How it works

1. **Smooths** the high-pass image to reduce noise.
2. **Thresholds** it in small blocks (*local thresholding*), so each region is compared with its own surroundings rather than one value for the whole scan. This separates the grains from the boundaries between them.
3. **Cleans** the result by filling small holes and closing small gaps.
4. **Traces the boundaries** as thin lines, following the lowest points between grains (see `height_bias` below).

### Settings

These are in the `segmentation` section of the config. Sizes are in nm, so they suit scans of any pixel size.

| Setting | Default | What it does |
|---|---|---|
| `traditional: threshold_offset` | `-0.5` | **The main one to tune.** Shifts the threshold up or down. *Lower* it if neighbouring grains are being merged; *raise* it if grains are being split into pieces. Change it by 0.5–1 at a time, or less for fine-tuning. |
| `traditional: threshold_block_size` | `1000` | Size (nm) of the blocks used for local thresholding. Smaller blocks are more sensitive to local detail. |
| `traditional: smoothing: sigma` | `4` | How much (nm) the image is smoothed first. More smoothing ignores more fine texture. |
| `traditional: cleaning: area_threshold` | `100` | Holes smaller than this (nm²) are filled in. |
| `traditional: cleaning: disk_radius_factor` | `50` | Size (nm) of the gaps that are closed. |
| `height_bias` | `100` | Used by both methods. How strongly the boundary lines are pulled towards the lowest point between grains. `100` is a strong pull. |

In the [multi-process notebook](../notebooks/perovstats-multi-process.ipynb), `threshold_offset` can be set with a slider and a live preview. The other settings go in a custom config file (see the [configuration guide](config.md)).

---

## Choosing the method

### In the notebooks

- **[perovstats-multi-process.ipynb](../notebooks/perovstats-multi-process.ipynb):** `segmentation_method` in section 4 of the **Settings** cell. Leave it as `"cellpose"` for results; set it to `"traditional"` only for a quick preview.
- **[perovstats-demo.ipynb](../notebooks/perovstats-demo.ipynb):** runs both methods side by side to show the difference (`compare_with_cellpose = True`). Setting it to `False` runs traditional only, which is quicker for trying the demo but doesn't show the method used for results.

### From the command line

Put `-s` (or `--segmentation`) followed by the method **before** the word `process`:

```console
perovstats -s cellpose process
```

### In a config file

In a custom config file (see the [configuration guide](config.md)):

```yaml
segmentation:
  segmentation_method: cellpose   # "traditional" for previews only
```

If you set the method in more than one place, the command line wins over the config file, and the config file wins over the default.
