# macOS Miniconda Setup

This note documents a clean macOS setup for running AMG-Routing experiments.
It is intended for cases where an old Anaconda/Navigator installation and a
new Miniconda installation may coexist and cause environment confusion.

## 1. Close Running Conda Applications

Close these first:

- Anaconda Navigator
- Terminals currently using conda environments
- Jupyter or Python IDE sessions using conda

Then open a new Terminal.

## 2. Remove Anaconda Navigator

If Anaconda Navigator exists as an application, remove it:

```bash
rm -rf "/Applications/Anaconda-Navigator.app"
```

You can also remove it from Finder:

```text
Applications -> Anaconda-Navigator.app -> Move to Trash
```

## 3. Remove Existing Anaconda / Miniconda Directories

Only remove conda-related installation directories. Do not remove project
folders or data folders.

```bash
sudo rm -rf /opt/anaconda3

rm -rf ~/anaconda3
rm -rf ~/miniconda3
rm -rf ~/opt/anaconda3
rm -rf ~/opt/miniconda3
```

## 4. Remove Conda User Configuration

```bash
rm -rf ~/.conda
rm -f ~/.condarc
rm -rf ~/.continuum
```

## 5. Clean Shell Initialization

For the default macOS `zsh` shell, open:

```bash
nano ~/.zshrc
```

Remove any conda initialization block:

```bash
# >>> conda initialize >>>
...
# <<< conda initialize <<<
```

Also remove manually added conda paths, for example:

```bash
export PATH="/opt/anaconda3/bin:$PATH"
export PATH="$HOME/anaconda3/bin:$PATH"
export PATH="$HOME/miniconda3/bin:$PATH"
```

Save and exit:

```text
Ctrl + O
Enter
Ctrl + X
```

Reload the shell config:

```bash
source ~/.zshrc
```

If `bash` was used before, also inspect:

```bash
nano ~/.bash_profile
nano ~/.bashrc
```

Remove conda initialization blocks and conda `PATH` entries there as well.

## 6. Confirm Conda Has Been Removed

```bash
which conda
conda --version
```

Expected result:

- `which conda` prints nothing, or reports no conda executable.
- `conda --version` reports `command not found`.

Also check common install paths:

```bash
ls /opt/anaconda3
ls ~/miniconda3
ls ~/anaconda3
```

These paths should not exist after cleanup.

## 7. Install Miniconda

Download and install the correct Miniconda package for the Mac:

- Apple Silicon, such as M1/M2/M3/M4/M5: use the macOS Apple M1 64-bit package.
- Intel Mac: use the macOS Intel x86 64-bit package.

After installation, close Terminal and open a new one.

## 8. Verify Miniconda

```bash
conda --version
conda info --base
python -c "import platform; print(platform.machine())"
```

For Apple Silicon, `platform.machine()` should print:

```text
arm64
```

`conda info --base` should point to the new Miniconda installation, for example:

```text
/Users/<username>/miniconda3
```

## 9. Configure Conda-Forge

```bash
conda config --add channels conda-forge
conda config --set channel_priority strict
```

## 10. Create the Project Environment

Use Python 3.8 to match the original experiment environment.

```bash
conda create -n amg-routing python=3.8 -y
conda activate amg-routing
```

## 11. Install Dependencies

Install the core scientific stack through conda-forge:

```bash
conda install -c conda-forge \
  numpy=1.24.4 \
  pandas=1.5.3 \
  scipy=1.10.1 \
  numba=0.57.1 \
  matplotlib=3.7.3 \
  streamlit \
  plotly \
  -y
```

Install the packages that match the reference environment's pip-installed
dependencies:

```bash
python -m pip install skyfield==1.46 torch==2.0.1
```

Install the local experiment package in editable mode:

```bash
python -m pip install -e . --no-deps --no-build-isolation
```

The dependency list is also mirrored by:

```text
requirements-common.txt
requirements-mac.txt
```

`requirements-mac.txt` is a pip requirements file. The mixed conda/pip commands
above are preferred for a fresh Miniconda environment because the reference
Windows environment uses conda-forge for the scientific stack and pip for
`skyfield` and `torch`.

Basemap is intentionally not installed in the recommended Mac setup. It is a
historical map-plotting dependency and is not required for the current
AMG-Routing workflow.

## 12. Verify the Environment

```bash
python - <<'PY'
import numpy, pandas, scipy, numba, matplotlib, skyfield, torch

print("ok")
print("torch:", torch.__version__)
print("mps:", torch.backends.mps.is_available())
PY
```

Seeing `ok` means the core environment is ready.

## 13. Run the Experiments

Enter the project directory and follow the canonical command sequence in
`RUNBOOK.md`.
