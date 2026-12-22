# Installing PerovStats

These steps take about 15 minutes the first time. You only need to do them once. To get newer versions later, see the [updating guide](updating.md).

You'll type a few commands into a **terminal** (also called a command prompt). To open one:

- **Windows:** press the Windows key, type `cmd` and press **Enter**
- **macOS:** press **Command (⌘) + Space**, type `Terminal` and press **Enter**
- **Linux:** press **Ctrl + Alt + T**

To run a command, type it (or paste it) and press **Enter**.

---

## 1. Install Python 3.11

PerovStats needs **Python 3.11** specifically. Newer and older versions won't work. Check whether you already have it:

- **Windows:** type `py --list`. If you see a line like `-V:3.11   Python 3.11 (64-bit)`, you have it.
- **macOS/Linux:** type `python3.11 --version`. If it replies `Python 3.11.something`, you have it.

If you don't have it:

- **Windows and macOS:** download the installer from the [Python 3.11.9 page](https://www.python.org/downloads/release/python-3119/). Choose the one for your system from the **Files** list at the bottom of the page: *Windows installer (64-bit)* for most Windows PCs, or *macOS 64-bit universal2 installer* for a Mac. Run it and accept the defaults. (3.11.9 is the last version of 3.11 with a ready-made installer.)
- **Linux:** install `python3.11` and `python3.11-venv` with your package manager.

Then run the check above again to confirm.

## 2. Install Git

Git downloads PerovStats and later fetches updates. Check whether you have it by typing `git --version`. If you get an error, install it from [git-scm.com/downloads](https://git-scm.com/downloads) with the default options, then **close and reopen the terminal**.

## 3. Download PerovStats

1. In the terminal, go to the folder you want PerovStats to live in, for example your Documents folder:

   ```console
   cd Documents
   ```

   (`cd <folder>` moves into a folder; `cd ..` moves back up one.)

2. Download PerovStats:

   ```console
   git clone https://github.com/AFM-SPM/PerovStats.git
   ```

3. Move into the new `PerovStats` folder. **Run every command from here on inside this folder.**

   ```console
   cd PerovStats
   ```

## 4. Create a virtual environment

A *virtual environment* is a private space for PerovStats and the packages it uses, so they don't clash with anything else on your computer.

1. Create it. This makes a folder called `venv` inside `PerovStats`:

   - **Windows:** `py -3.11 -m venv venv`
   - **macOS/Linux:** `python3.11 -m venv venv`

2. Start it:

   - **Windows:** `venv\Scripts\activate`
   - **macOS/Linux:** `source venv/bin/activate`

   `(venv)` now appears at the start of the line:

   ![(venv) showing in terminal](./images/venv_check.jpg)

   You'll need to start the virtual environment like this whenever you open a new terminal to use PerovStats.

> **Windows PowerShell says "running scripts is disabled on this system"?** This happens in PowerShell, which is the default terminal in VS Code, but not in `cmd`. Run this once, then try activating again:
>
> ```console
> Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
> ```

## 5. Install PerovStats' packages

With `(venv)` showing, run:

```console
pip install -r requirements.txt
```

This can take several minutes. A **yellow** warning about upgrading pip can be ignored.

**To use PerovStats from the command line** as well as the notebooks, also run:

```console
pip install -e .
```

## 6. (Optional) Use an Nvidia GPU for cellpose

Cellpose, the more accurate way of finding grains, is much faster on a computer with an Nvidia graphics card, but only if the GPU version of its engine (PyTorch) is installed. To check, run:

```console
python -c "import torch; print(torch.cuda.is_available())"
```

- `True`: the GPU will be used. Nothing more to do.
- `False` on a computer **with** an Nvidia GPU: install the GPU version of PyTorch using the command that the [PyTorch website](https://pytorch.org/get-started/locally/) gives for your system (choose *Pip* and a *CUDA* version), with `(venv)` showing. Then run the check again.
- `False` on a computer without an Nvidia GPU: that's expected. Cellpose will still work, just more slowly, and the traditional method is unaffected.

---

## Done

PerovStats is ready to use. Next, see the [usage guide](usage.md) to open the notebooks. Start with `perovstats-demo.ipynb`.

When VS Code asks you to choose a **kernel** for a notebook, pick the `venv` you made in step 4. If it offers to install `ipykernel`, accept.
