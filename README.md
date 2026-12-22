# PerovStats

PerovStats finds the individual grains in AFM scans of perovskite films and measures them, giving you images of each stage and spreadsheets (`.csv` files) of grain sizes, shapes and other statistics.

You don't need to know how to code to use it: everything is run from ready-made **notebooks**, where you fill in a few settings and press run.

<p align="center">
  <img src="./docs/images/TR_5um_ST4_14_26_per_Si_tapp2.0_00008.spm_highpass_mask.png" width="500" alt="An AFM scan of perovskite with the grains PerovStats found outlined">
</p>

---

## Getting started

### 1. Install PerovStats (once)

Follow the step-by-step **[installation guide](docs/installation.md)**. In short, it takes you through:

1. Installing **Python 3.11** (PerovStats needs this exact version).
2. Making a *virtual environment*, a self-contained space for PerovStats and the packages it uses.
3. Downloading PerovStats and installing its packages.

This takes about 15 minutes the first time.

### 2. Open the notebooks

The notebooks are in the [`notebooks`](notebooks/) folder. To open them, either:

- **VS Code** (recommended): install [VS Code](https://code.visualstudio.com/) and its *Python* and *Jupyter* extensions, open the `PerovStats` folder, then open a notebook. When asked to select a kernel, choose the virtual environment you made during installation.
- **JupyterLab**: with your virtual environment active, run `pip install jupyterlab`, then `jupyter lab` from the `PerovStats` folder. It opens in your web browser.

### 3. Choose a notebook

| Notebook | Use it to… |
|---|---|
| **[perovstats-demo.ipynb](notebooks/perovstats-demo.ipynb)** | **Start here.** Walks through every step on a single scan, explaining what happens and comparing the two grain-finding methods. Comes with two example scans. |
| **[perovstats-multi-process.ipynb](notebooks/perovstats-multi-process.ipynb)** | Process a whole folder of your own scans in one go. This is the one for real data. |
| **[isolate_extremes.ipynb](notebooks/isolate_extremes.ipynb)** | After a run: pick out the grains in the high (peak) and low (valley) areas of each scan and compare them. |

Every notebook works the same way:

1. Edit the **Settings** cell near the top. It's the only cell you need to change, and every option is explained next to it.
2. Run the cells from top to bottom: click a cell and press **Shift + Enter**, or use **Run All**.
3. Read the results as they appear. Everything is also saved to the output folder you chose.

Detailed instructions for each notebook are in the **[usage guide](docs/usage.md)**.

---

## What you get

For each scan, PerovStats makes a folder containing:

- **Images** of each stage: the original scan, the background removed, the grain outlines, the coloured grains, and any scan errors ("smears") found.
- **`grain_statistics.csv`**: one row per grain, with its area, circularity and more.
- **`image_statistics.csv`**: one row for the scan: number of grains, grains per nm², mean, median and mode grain size, and the values PerovStats chose while processing (for example the cutoff used to separate the perovskite from the background).
- **`config.yaml`**: every setting used, so the run can be repeated exactly.

### How it works

1. **Frequency splitting** (optional) separates the fine perovskite detail from the larger shape of the material underneath.
2. **Segmentation** outlines the grains using the machine-learning model *cellpose*. (A faster *traditional* method is also included for quick previews, but isn't intended for results.)
3. **Clean-up** removes grains on the edge of the scan or in scanning errors ("smears").
4. **Measurement** records each grain's statistics and saves the results.

<details>
<summary>Example images from each stage (click to expand)</summary>

<table>
  <tr>
    <td align="center" width="50%">
      <img src="./docs/images/TR_5um_ST4_14_26_per_Si_tapp2.0_00008.spm_original.png" width="400" alt="Original scan"><br>
      <b>1.</b> Original scan
    </td>
    <td align="center" width="50%">
      <img src="./docs/images/TR_5um_ST4_14_26_per_Si_tapp2.0_00008.spm_lowpass.png" width="400" alt="Background (low-pass)"><br>
      <b>2.</b> Background (low-pass)
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="./docs/images/TR_5um_ST4_14_26_per_Si_tapp2.0_00008.spm_highpass.png" width="400" alt="Perovskite detail (high-pass)"><br>
      <b>3.</b> Perovskite detail (high-pass)
    </td>
    <td align="center" width="50%">
      <img src="./docs/images/TR_5um_ST4_14_26_per_Si_tapp2.0_00008.spm_original_mask.png" width="400" alt="Grain outlines on the original scan"><br>
      <b>4.</b> Grain outlines on the original scan
    </td>
  </tr>
</table>
</details>

### Peak and valley grains

When perovskite is deposited on a textured surface, such as silicon, some grains sit on high ground and others in low hollows. The **[isolate_extremes](notebooks/isolate_extremes.ipynb)** notebook takes the results of a PerovStats run and finds the **peak** and **valley** areas of each scan from its large-scale shape (the background image). It then picks out the grains in those areas, marks them in `grain_statistics.csv`, and plots their sizes and shapes side by side, so you can see whether grains differ between the high and low parts of the surface.

<p align="center">
  <img src="./docs/images/TR_5um_ST4_14_26_per_Si_tapp2.0_00008.spm_extremes.png" width="800" alt="Lowest (valley) grains, highest (peak) grains, and the peak and valley areas they were picked from"><br>
  <em>Left to right: the valley grains, the peak grains, and the peak (pink) and valley (cyan) areas found on the background image.</em>
</p>

---

## Help

- **Something not working?** See the [issue reporting guide](docs/issues.md), [open a GitHub issue](https://github.com/AFM-SPM/PerovStats/issues/new?template=bug_report.yml), or email t.allwood@sheffield.ac.uk.
- **Updating to a newer version:** [updating guide](docs/updating.md).
- **Changing the processing settings in detail:** [configuration guide](docs/config.md).

---

## For command-line users

PerovStats can also run without the notebooks. After installing it with `pip install -e .` (from the `PerovStats` folder, see the [installation guide](docs/installation.md)):

```console
perovstats process
```

This uses the settings in `src/perovstats/default_config.yaml`. Options such as the input folder, output folder and segmentation method can be given on the command line (`perovstats --help` lists them; see the [usage guide](docs/usage.md)).

To install straight from GitHub instead of cloning:

```console
pip install git+https://github.com/AFM-SPM/PerovStats.git
```

## License

This software is licensed under the [GPLv3](LICENSE).
