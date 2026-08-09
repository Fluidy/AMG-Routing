# AMG-Routing Paper Experiments

This package contains the reproduction code for the paper experiments,
including command-line entry points for snapshot generation, training,
validation, testing, and plotting.

The goal of this directory is to make the paper experiments runnable through
one self-contained command-line package.

## Installation

Use Python 3.8 for the closest match to the reference experiment environment.
Install the dependency file that matches the target platform:

```powershell
# Windows with CUDA 11.8
python -m pip install -r requirements-win-cuda-cu118.txt

# Windows CPU-only
python -m pip install -r requirements-win-cpu.txt
```

```bash
# macOS, including Apple Silicon
python -m pip install -r requirements-mac.txt
```

For a clean macOS Miniconda environment, see `MAC_MINICONDA_SETUP.md`.

Install the local experiment package in editable mode after the dependencies:

```powershell
python -m pip install -e . --no-deps --no-build-isolation
```

Editable installation makes `amg_routing` importable as a normal Python package
while still using the source tree in this directory. The `scripts/*.py` files
remain directly runnable, and the editable install also exposes optional console
commands such as `amg-paper-train`, `amg-paper-test`, and `amg-paper-plot`.

`requirements-common.txt` contains the shared scientific, training, plotting,
and live-dashboard dependencies used by all platform-specific files. The
Streamlit watcher needs both `streamlit` and `plotly`; without Plotly it falls
back to a static Matplotlib chart without zoom/pan controls.

Basemap is intentionally not part of the core dependency set. It is a
historical plotting dependency and should not be required for the
current dense-model training, validation, testing, or plotting workflow.

## Layout

```text
repository root/
  amg_routing/          # Simulation, training, validation, evaluation, plotting package
    topology.py         # Geometry-only topology matrices
    channel.py          # Link and channel-delay model
    traffic.py          # Poisson and MMPP traffic plans
    names.py            # Paper-facing algorithm names and figure labels
    results.py          # Standard output schema helpers
  scripts/              # Public command-line entry points
  configs/              # Experiment defaults
  data/
    snapshots/          # Generated topology snapshots
    sat_snapshots/      # Satellite trace input for snapshot generation
  results/              # Default output root for new runs
```

Run commands from the repository root, the directory containing this README:

```powershell
python scripts/generate.py ...
python scripts/train.py ...
python scripts/validate.py ...
python scripts/test.py ...
python scripts/plot.py ...
```

For the detailed reproduction sequence, see `RUNBOOK.md`.

## Scenario Definitions

- `default`: original 111-node topology, lambda=100 Poisson arrivals, no hello
  packet jitter, and random-walk UAV mobility.
- `uav-lissajous`: same 111-node topology and selected default checkpoints,
  but evaluated on a held-out snapshot trace with Lissajous UAV patrols.
- `scale-generalization`: checkpoints trained on the default 1x topology and
  tested directly on larger 2x/3x topologies.
- `scale-matched`: train and test on the same larger topology.
- `ablation`: 1x paper ablations, including no MAC state,
  topology-only input, synchronous action making, the no-PE GAT readout, and
  the ShortestPath baseline in test plots.
- `density`: 1x satellite, UAV, or ground-node density sweeps.
- `wide-area`: three copies of the original 9 km by 9 km regional topology
  separated by 300 km (600 km overall span), with 3 TLE-driven LEO satellites,
  a 5-degree elevation mask, bent-pipe forwarding, and no ISLs. This additional
  scenario is intended to expose simultaneous spatial elevation/path-loss
  variation while preserving the original per-region node density.

Random ground-to-ground NLOS fading is the default. Add `--no-g2g-fading`
only for an explicit deterministic G2G sensitivity run.

## Wide-Area Experiment

The final wide-area experiment uses three 9 km by 9 km regions whose adjacent
centers are separated by 300 km, giving a total span of 600 km. It combines
intra-region and inter-region flows through the balanced odd/even flow
schedule. The learning-based methods use the wide-area-only
`wide_area_common_enu` observation profile with a common 600 km coordinate
scale.

The generator creates 5001 snapshots from 100 TLE epochs. A fixed
geometry-stratified split assigns 80 epochs to training, 10 to validation, and
10 to testing. Five Monte Carlo models are trained with initial packet counts
`3,3,3,2,2,2`. Checkpoints are selected on the validation split at
`lambda=100` packets/s/flow and evaluated at the same load over five test
seeds, producing 500 held-out episodes for the paper CDFs.

See Section 5 of `RUNBOOK.md` for the exact generation, training, checkpoint
selection, testing, and plotting commands.

## Model Defaults

The default experiments expose the four main paper algorithms:

```text
ShortestPath
DQN_wo_MAC_randomID: hidden_1=256, hidden_2=256
GAT_noPE_wo_MAC_randomID: hidden_1=256, hidden_2=32
AMG_randomID: hidden_1=256, hidden_2=256
```

The GAT default uses a common bottleneck size from the usual
`32/64/128/256` search range. This keeps the flattened GAT readout input
`(K+2)*32 = 384` close to the 256-wide readout scale used by the other neural
baselines without adding positional encoding.

Paper ablation entry points expose:

```text
ShortestPath
AMG_randomID: hidden_1=256, hidden_2=256
AMG_wo_MAC_randomID: hidden_1=256, hidden_2=256
AMG_topology_only_randomID: hidden_1=256, hidden_2=256
AMG_sync_randomID: hidden_1=256, hidden_2=256
GAT_noPE_randomID: hidden_1=256, hidden_2=32
```

Use `--dqn-hidden-*`, `--amg-hidden-*`, and `--gat-hidden-*` for architecture
sensitivity runs.
For a three-layer GAT sensitivity run with `256 -> 256 -> 32`, add
`--gat-hidden-middle 256`; omitting this flag keeps the default two-layer GAT.
The package exposes the paper variants used by the reproduction workflow.

## Training Regularization

Regularization is configurable globally or per model. The default settings are:

```text
DQN_wo_MAC_randomID: --dqn-regularization none --dqn-regularization-coef 0.0 --dqn-weight-decay 1e-3
GAT_noPE_wo_MAC_randomID: --gat-regularization none --gat-regularization-coef 0.0 --gat-weight-decay 1e-3
AMG_randomID: --amg-regularization none --amg-regularization-coef 0.0 --amg-weight-decay 1e-3
AMG_wo_MAC_randomID: --amg-regularization none --amg-regularization-coef 0.0 --amg-weight-decay 1e-3
AMG_topology_only_randomID: --amg-regularization none --amg-regularization-coef 0.0 --amg-weight-decay 1e-3
AMG_sync_randomID: --amg-regularization none --amg-regularization-coef 0.0 --amg-weight-decay 1e-3
GAT_noPE_randomID: --gat-regularization none --gat-regularization-coef 0.0 --gat-weight-decay 1e-3
```

These defaults keep all neural models on Adam weight decay only. For
parameter-count-normalized L2 sensitivity runs, use:

```text
--regularization normalized_l2 --regularization-coef <lambda> --weight-decay 0
```

To reproduce the raw-L2 plus Adam weight-decay setting for all neural models, use:

```text
--regularization raw_l2 --regularization-coef 0.01 --weight-decay 1e-4
```

All Q-networks use small final-layer initialization by default:

```text
--output-init small --output-init-std 0.01
```

This keeps initial Q-values close to zero while preserving the model
architecture and MSE training objective. To use PyTorch's default final-layer
initialization, pass:

```text
--output-init default
```

## Live Training Curves

Use the Streamlit watcher to inspect partially completed Monte Carlo training
runs without stopping training:

```powershell
python -m streamlit run scripts/watch_training.py --server.port 8504 --server.headless true -- --results-dir results/train/default_1x --refresh-seconds 30
```

The watcher reads the per-run `.npy` files already written by training. Runs of
different lengths are padded with `NaN`, so early episodes from newly started
Monte Carlo jobs contribute to the average curve as soon as they are saved.
Interactive zoom and pan controls require Plotly, which is included in
`requirements-common.txt`.

## Algorithm Names

- `ShortestPath`: static Dijkstra shortest-path baseline used for the paper
  figures and scale experiments.
- `DQN_wo_MAC_randomID`: DQN-routing baseline without MAC-state observations.
- `GAT_noPE_wo_MAC_randomID`: no-PE GAT baseline without MAC-state
  observations.
- `AMG_randomID`: paper AMG-routing model with random-ID candidate ordering.
- `AMG_wo_MAC_randomID`: AMG ablation without MAC-state observations.
- `AMG_topology_only_randomID`: AMG ablation using topology-only input.
- `AMG_sync_randomID`: synchronous AMG ablation with a default 0.5 ms
  decision slot.
- `GAT_noPE_randomID`: no-PE GAT ablation used as the paper PE/readout
  comparison.

Exploratory variants outside the paper workflow are not part of this package.

## Output Schema

Experiment directories should expose these stable filenames:

- `raw_results.csv`: per-episode or per-run records.
- `summary.csv`: aggregated metrics used by plots and tables.
- `plan.json`: deterministic validation or test plan.
- `metadata.json`: run configuration and schema metadata.

## Plotting Modes

There are two plotting modes:

- Quick-look plots are the commands printed at the end of training and test
  runs, for example `python scripts/plot.py mmpp --results-dir ...`. They use
  concise algorithm labels and write figures into the current result directory.
- Paper figures use explicit paper-facing commands such as `paper-main`,
  `paper-mmpp`, `paper-hello-jitter`, `paper-ablation`, `response-lissajous`, and
  `topology-generalization`. These commands may read multiple result
  directories, use paper labels/layout, and write publication-ready PDFs under
  `results/figures`.

For MMPP specifically, `scripts/plot.py mmpp` is a quick-look CDF of the MMPP
run itself. `scripts/plot.py paper-mmpp` creates the publication-style MMPP
CDFs from the formal multiseed MMPP result directory.
