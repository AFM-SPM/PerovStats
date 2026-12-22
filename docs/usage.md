# Using PerovStats

This guide explains how to run PerovStats, mostly through its notebooks, which need no coding. For a quick overview, see the [README](../README.md).

## Before you start

- **Install PerovStats first** by following the [installation guide](installation.md).
- **One sample per run.** Every scan in an input folder should be of the same sample at the same scale. PerovStats works out its settings once and applies them to every scan, so that runs are consistent and can be repeated.
- **Need help?** See the [issue reporting guide](issues.md), or email <t.allwood@sheffield.ac.uk>.

## Contents

- [Opening the notebooks](#opening-the-notebooks)
- [How every notebook works](#how-every-notebook-works)
- [perovstats-demo.ipynb: try it on one scan](#perovstats-demoipynb-try-it-on-one-scan)
- [perovstats-multi-process.ipynb: process a folder of scans](#perovstats-multi-processipynb-process-a-folder-of-scans)
- [isolate_extremes.ipynb: peak and valley grains](#isolate_extremesipynb-peak-and-valley-grains)
- [Running from the command line](#running-from-the-command-line)

---

## Opening the notebooks

The notebooks are in the [`notebooks`](../notebooks/) folder. Open them in either:

- **VS Code** (recommended): install [VS Code](https://code.visualstudio.com/) and its *Python* and *Jupyter* extensions. Open the `PerovStats` folder (File → Open Folder), then open a notebook. When asked to **select a kernel**, choose the virtual environment you made during installation (`venv`).
- **JupyterLab**: start your virtual environment (see [below](#preparing-the-terminal)), run `pip install jupyterlab` once, then run `jupyter lab` from the `PerovStats` folder. It opens in your web browser.

Always open the notebooks from inside the `PerovStats` folder. They look for PerovStats' code in the folders around them.

## How every notebook works

1. **Edit the Settings cell** near the top. It is the only cell you need to change. Each option has a short explanation next to it.
2. **Run the cells from top to bottom.** Click a cell and press **Shift + Enter** to run it and move to the next, or use **Run All**.
3. **Read the results** as they appear under each cell. Everything is also saved to the output folder you chose.

If a setting is wrong (a folder that doesn't exist, a misspelt option), the notebook stops straight away with a message saying what to fix in the Settings cell.

### Sliders

The demo and multi-process notebooks have **sliders** with a live preview, so you can tune a setting by eye:

- **Running cell by cell:** move the slider until the preview looks right, then run the next cell. It applies your choice to every scan.
- **Run All:** the notebook doesn't stop at the sliders. It uses the starting values from the Settings cell.
- **Changing a slider after the cells below it have run:** re-run everything below it to use the new value. Click the next cell and use **Run → Run All Below** (JupyterLab) or **Execute Cell and Below** (VS Code).

---

## [perovstats-demo.ipynb](../notebooks/perovstats-demo.ipynb): try it on one scan

**Start here.** The demo runs PerovStats on a single scan, one step at a time, showing and explaining what each step does. It also runs both grain-finding methods side by side: cellpose, the one used for results, and the quicker traditional method used for previews.

### Settings

| Setting | What it does |
|---|---|
| `scan_file` | The scan to process. Two example scans are included: one with smear areas, one without. Put a `#` in front of one line and remove it from the other to switch, or put the path to your own scan between the quotes. |
| `channel` | The data channel to read from the file, usually `"Height"`. |
| `output_dir`, `run_name` | Where results are saved: `output_dir / run_name / <scan name>`. Folders are created if they don't exist. |
| `config_path` | `None` to use PerovStats' default settings, or the path to your own config file (see the [configuration guide](config.md)). |
| `run_splitting` | `False` for scans with no background material, to skip frequency splitting. |
| `cutoff_nm`, `cutoff_bounds` | The cutoff wavelength (nm) for frequency splitting. `None` finds it automatically within `cutoff_bounds`. |
| `min_rms` | Steers the automatic cutoff. Lower it if background is still visible after splitting, raise it if the grains look poorly defined. |
| `threshold_offset` | Sensitivity of traditional segmentation. Lower it if grains are merged, raise it if they are split apart. |
| `compare_with_cellpose` | `True` to also run cellpose, the method used for real results. `False` skips it to save time on a computer without an Nvidia GPU, but then the demo only shows the preview method. |
| `image_set`, `number_grains`, `scalebar`, `font_size` | Which images are saved and how they look. |

A longer explanation of these settings is in the notebook itself, under **"The settings explained"**.

### What it does

1. **Load the scan:** shows the original height map.
2. **Split the scan:** separates the perovskite detail (high-pass) from the background (low-pass). Use the slider to choose the cutoff.
3. **Find the grain outlines:** runs traditional segmentation, plus cellpose if selected, and shows the outlines. Cellpose can take a few minutes.
4. **Find smear areas:** finds scanning errors to ignore.
5. **Identify the individual grains:** turns the outlines into measured grains, and removes those on the edge or in smears.
6. **Look at the results:** shows the masks, coloured grains, and histograms of grain area and circularity for each method.
7. **Save the results.**

### Output

In `output_dir / run_name / <scan name>/`:

- `images/traditional/` and `images/cellpose/`: images from each method
- `image_statistics_<method>.csv` and `grain_statistics_<method>.csv`: statistics from each method
- `config.yaml`: the settings used

---

## [perovstats-multi-process.ipynb](../notebooks/perovstats-multi-process.ipynb): process a folder of scans

**The main notebook for real data.** It processes every scan in a folder with the same settings.

### Settings

| Setting | What it does |
|---|---|
| `base_dir` | The **folder** containing your scans (not a single file). |
| `output_dir`, `run_name` | Where results are saved: `output_dir / run_name / <one folder per scan>`. Give each run a name that describes the sample. |
| `config_path` | `None` for the default settings, or your own config file (see the [configuration guide](config.md)). |
| `file_ext`, `channel` | The scan files' extension (e.g. `".spm"`) and the data channel to read (usually `"Height"`). |
| `run_splitting`, `cutoff_nm`, `cutoff_bounds`, `min_rms` | Frequency splitting, as in the demo. |
| `segmentation_method` | `"cellpose"` (default): **use this for results**. Machine learning, no tuning, but up to ~10 minutes per scan without an Nvidia GPU. `"traditional"`: seconds per scan, for quick previews only, not reliable enough for results. See the [segmentation guide](segmentation.md). |
| `threshold_offset` | Sensitivity of traditional segmentation (previews only); can also be set with a slider. |
| `preview_scan` | Which scan the sliders preview: `0` is the first. |
| `image_set`, `number_grains`, `scalebar`, `font_size` | Which images are saved and how they look. |

### What it does

1. **Load the settings and scans.** It warns you if the output folder already has results that would be overwritten.
2. **Choose the cutoff wavelength:** slider with a preview on one scan.
3. **Split every scan** with that cutoff.
4. **Choose the segmentation threshold:** slider with a preview (traditional only, so usually skipped).
5. **Segment every scan.**
6. **Measure the grains and save the results.** Warnings may appear while this runs. They can be ignored as long as a green `SUCCESS` line follows. Scans where no grains are found are skipped, with a warning.
7. **Summary:** how many scans were processed, and how long it took.

### Output

In `output_dir / run_name / <scan name>/`:

- `images/`: images of each stage (as chosen in `image_set`), with graphs in `images/graphs/` and data arrays in `images/npz/`
- `grain_statistics.csv`: one row per grain (area, circularity and more)
- `image_statistics.csv`: one row for the scan (number of grains, grains per nm², mean, median and mode grain size, and the cutoff and threshold used)
- `config.yaml`: every setting used, including the cutoff and threshold chosen with the sliders, so the run can be repeated exactly

---

## [isolate_extremes.ipynb](../notebooks/isolate_extremes.ipynb): peak and valley grains

**Run this after the multi-process notebook.** It finds the high (**peak**) and low (**valley**) areas of each scan, picks out the grains in them, and compares their properties.

### Settings

| Setting | What it does |
|---|---|
| `output_dir` | The folder holding your PerovStats runs (the multi-process notebook's `output_dir`). |
| `single_run`, `single_run_name` | `True` to analyse just the run named in `single_run_name`, `False` to analyse every run in `output_dir`. |
| `thresholding_method` | How grains are picked (see below): `"curvature"` (recommended), `"percent"` or `"absolute"`. |
| `curvature_settings`, `grain_min_fraction` | Settings for `"curvature"`. `grain_min_fraction` is how much of a grain must lie inside a peak or valley area: `1.0` is the whole grain, `0.5` at least half. |
| `lowest_percent`, `highest_percent` | Settings for `"percent"`. |
| `low_threshold_nm`, `high_threshold_nm` | Settings for `"absolute"`. |
| `update_output_files` | `True` to mark the selected grains in each scan's `grain_statistics.csv` and record the settings in its `config.yaml`. |
| `save_figures` | `True` to save the maps and box plots. |
| `PEAK_COLOUR`, `VALLEY_COLOUR`, `background_dim`, `show_area_outlines` | How the maps look. |

### The three methods

- **curvature** (recommended): finds peak and valley *areas* from the shape of the smoothed surface. Valleys are traced along the bottom of each trough, then grown into the surrounding hollow. Peaks are the highest part of the scan. This copes with valleys that are long, branching and uneven in depth.
- **percent**: grains lying entirely in the lowest or highest part of each scan's heights.
- **absolute**: grains lying entirely below or above fixed heights in nm. Only useful when all scans share the same height reference.

### What it does

1. **Load the scans** from the chosen run(s).
2. **Pick out the peak and valley grains** and show a summary table.
3. **Save the results** to the PerovStats output files (if `update_output_files` is on).
4. **Maps of each scan:** the valley grains and peak grains, plus (with `"curvature"`) the peak and valley areas.
5. **Compare grain properties:** a box plot for each property, comparing valley and peak grains.

### Output

- **In each scan's `grain_statistics.csv`:** the columns `is_lowest_extreme` and `is_highest_extreme` mark the selected grains. They are reset on every run, so they always match the latest settings.
- **In each scan's `config.yaml`:** the `extremes_isolation` section records the method and settings used.
- **Maps:** `<scan name>.spm_extremes.png` in each scan's `images` folder.
- **Box plots:** saved in the run folder.

---

## Running from the command line

PerovStats can also run without the notebooks. This needs the extra install step in the [installation guide](installation.md): `pip install -e .`, run from the `PerovStats` folder.

### Preparing the terminal

1. In a command prompt or terminal, go to the main `PerovStats` folder (the one containing `docs` and `src`).
2. Start your virtual environment, if `(venv)` isn't already shown at the start of the line:
   - **Windows:** `venv\Scripts\activate`
   - **macOS/Linux:** `source venv/bin/activate`

   `(venv)` should now appear:

   ![(venv) showing in terminal](./images/venv_check.jpg)

### Running with the default settings

```console
perovstats process
```

This uses the settings in `src/perovstats/default_config.yaml`. Please don't move or edit that file; use your own config file instead (see below). Running `perovstats` on its own, without `process`, only shows the help.

### Running with your own settings

Put a custom config file (see the [configuration guide](config.md)) or any of these options **before** the word `process`:

| Option | What it does | Example |
| --- | --- | --- |
| `-h`, `--help` | Lists the options. | `perovstats --help` |
| `-c`, `--config_file` | Use your own config file; its settings override the defaults. | `perovstats -c "C:/path/to/config.yaml" process` |
| `-d`, `--base_dir` | The **folder** to look for scans in (not a single file). | `perovstats -d "C:/path/to/scans/" process` |
| `-e`, `--file_ext` | The scans' file extension, e.g. `".spm"` or `".001"`. | `perovstats -e ".spm" process` |
| `-n`, `--channel` | The data channel to use, e.g. `"Height"`. | `perovstats -n "Height" process` |
| `-o`, `--output_dir` | The folder to save results in. Each scan gets its own sub-folder inside it. | `perovstats -o "C:/path/to/results/" process` |
| `-s`, `--segmentation` | `"cellpose"` for results, or `"traditional"` for a quick preview (see the [segmentation guide](segmentation.md)). | `perovstats -s "cellpose" process` |

You can combine several options, separated by spaces:

```console
perovstats -s cellpose -e ".spm" -o "C:/path/to/results/" process
```
