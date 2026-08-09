# AMG-Routing Reproduction Runbook

This runbook lists the recommended commands for reproducing the paper
experiments. The main workflow exposes four algorithms:

```text
ShortestPath, DQN_wo_MAC_randomID, GAT_noPE_wo_MAC_randomID, AMG_randomID
```

Run commands from the repository root, the directory containing this runbook.
All default data and result paths are relative to this directory:

```powershell
cd <repo-root>
```

## 0. Install Dependencies

Use Python 3.8 for the closest match to the reference environment. The README
is the dependency reference; for a fresh environment, install the
platform-specific dependency file and then the local package:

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

```powershell
python -m pip install -e . --no-deps --no-build-isolation
```

The direct `python scripts/*.py ...` workflow remains supported. Editable
installation also provides optional console commands such as `amg-paper-train`,
`amg-paper-test`, and `amg-paper-plot`.

On the 9950X + RTX 4090 workstation, CPU execution is usually the safer default
for these simulation-heavy runs:

```powershell
$env:FORCE_CPU='1'
```

## Plotting Modes

The plotting commands printed after training and test runs are quick-look plots
for checking current outputs. They use concise algorithm labels and write into
the active result directory.

Publication figures use explicit paper-facing commands such as `paper-main`,
`paper-mmpp`, `paper-ablation`, `response-lissajous`, and
`topology-generalization`. These commands may combine multiple result
directories, use manuscript labels/layout, and write publication-ready PDFs
under `results/figures`.

Paper-style commands assume the formal result directories produced by this
runbook. For example, default CDF figures use
`results/test/default_cdf_multiseed`, and MMPP paper figures use
`results/test/mmpp_multiseed`. Direct single-seed test commands such as
`python scripts/test.py default-cdf` and `python scripts/test.py mmpp` write to
`results/test/default_cdf` and `results/test/mmpp`; when plotting those
single-seed runs, pass the directory explicitly with `--results-dir`
or `--test-dir`.

## Pre-Rerun Archive

Before regenerating snapshots or rerunning training/tests, move previous
generated outputs out of the active paths. This keeps the formal run from
mixing with previous generated files while preserving prior outputs for
inspection.

Run this from the repository root:

```powershell
$stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
$archive = "tmp\pre_rerun_$stamp"
New-Item -ItemType Directory -Force -Path $archive | Out-Null

$targets = @(
  @{ Source = "results"; Dest = "results" },
  @{ Source = "data\snapshots"; Dest = "data_snapshots" }
)

foreach ($target in $targets) {
  if (-not (Test-Path -LiteralPath $target.Source)) { continue }
  $dest = Join-Path $archive $target.Dest
  New-Item -ItemType Directory -Force -Path $dest | Out-Null
  Get-ChildItem -Force -LiteralPath $target.Source |
    Where-Object { $_.Name -ne ".gitkeep" } |
    Move-Item -Destination $dest -Force
}
```

After this, the active `results/` and `data/snapshots/` directories should only
contain `.gitkeep` until new files are generated.

## Recommended Execution Order

Run the default 1x workflow first: generate snapshots, train the default 1x
models, select unified checkpoints, and run the default CDF tests. Most
scenario tests reuse those selected default checkpoints, including MMPP,
Lissajous mobility, scale generalization, density sweeps, and the latency
benchmark.

Ablation training can start after the default 1x training plan is stable; its
checkpoints must be validated before ablation tests. Matched-scale 2x/3x
training can start after the 2x/3x snapshots are confirmed, and matched-scale
tests should wait for the corresponding scale-specific checkpoint selection.

Avoid running default training, scale training, validation, and multi-seed
tests at the same time unless the machine has enough idle CPU threads, memory,
and disk bandwidth. These jobs compete for worker processes and I/O, which can
make runtime less predictable.

## 1. Generate Snapshots

Generate the default 1x topology first. Scale snapshots reuse the 1x satellite
trajectory tail.

```powershell
python scripts/generate.py default --num-snapshots 5001
python scripts/generate.py scale --scales 2 3 --num-snapshots 5001
```

Generated files are written under `data/snapshots/` by default. Existing files
are not overwritten unless `--overwrite` is passed.

## 2. Train Checkpoints

Default 1x training uses the paired protocol and produces the main
ShortestPath, DQN_wo_MAC_randomID, GAT_noPE_wo_MAC_randomID, and AMG_randomID
checkpoints. G2G fading is the package default:

```powershell
python scripts/train.py default `
  --seed 1 `
  --num-monte-carlo 50 `
  --results-dir results\train\default_1x `
  --algorithms ShortestPath DQN_wo_MAC_randomID GAT_noPE_wo_MAC_randomID AMG_randomID `
  --skip-existing
```

Default hidden dimensions are DQN_wo_MAC_randomID 256/256,
GAT_noPE_wo_MAC_randomID 256/32, and AMG_randomID 256/256.
Paper ablation tests include ShortestPath plus AMG_randomID 256/256,
AMG_wo_MAC_randomID 256/256,
AMG_topology_only_randomID 256/256, AMG_sync_randomID 256/256, and
GAT_noPE_randomID 256/32.
The GAT bottleneck is a common choice from the usual 32/64/128/256 range and
keeps the flattened GAT readout input `(K+2)*32 = 384` near the 256-wide
readout scale of the other neural baselines.
For a three-layer GAT sensitivity run with `256 -> 256 -> 32`, add
`--gat-hidden-middle 256`; omitting this flag keeps the default two-layer GAT.
Exploratory variants outside the paper workflow are not part of this package.

The default regularization is model-specific:

```text
DQN_wo_MAC_randomID: none, coef 0.0, Adam weight_decay 1e-3
GAT_noPE_wo_MAC_randomID: none, coef 0.0, Adam weight_decay 1e-3
AMG_randomID: none, coef 0.0, Adam weight_decay 1e-3
AMG_wo_MAC_randomID: none, coef 0.0, Adam weight_decay 1e-3
AMG_topology_only_randomID: none, coef 0.0, Adam weight_decay 1e-3
AMG_sync_randomID: none, coef 0.0, Adam weight_decay 1e-3
GAT_noPE_randomID: none, coef 0.0, Adam weight_decay 1e-3
```

For parameter-count-normalized explicit L2 sensitivity runs, add:

```powershell
--regularization normalized_l2 --regularization-coef 0.01 --weight-decay 0
```

To reproduce the raw-L2 plus Adam weight-decay setting, add:

```powershell
--regularization raw_l2 --regularization-coef 0.01 --weight-decay 1e-4
```

By default, all DQN/AMG/GAT Q-value output layers use small initialization:

```text
--output-init small --output-init-std 0.01
```

Use `--output-init default` to recover PyTorch's default final-layer
initialization for an initialization ablation.

Monitor a running default training job with Streamlit:

```powershell
python -m streamlit run scripts\watch_training.py `
  --server.port 8504 `
  --server.headless true `
  -- `
  --results-dir results\train\default_1x `
  --refresh-seconds 30
```

Open `http://localhost:8504/` in a browser. If the port is already in use,
change `--server.port` to another free port such as `8505`.

After training finishes, generate offline default training-curve PNGs:

```powershell
python scripts/plot.py training `
  --results-dir results\train\default_1x `
  --output-dir results\figures\default_training `
  --window 50 `
  --interval 50 `
  --band std
```

Train paired AMG ablation checkpoints. The ablation variants share the
same Monte Carlo episode plans and episode-level random seeds:

```powershell
python scripts/train.py ablation `
  --variants full-random-id wo-mac-random-id topology-only-random-id sync-random-id gat-random-id `
  --num-monte-carlo 50 `
  --results-dir results\train\ablation_1x
```

For `sync-random-id`, omitting `--sync-slot-ms` uses the default 0.5 ms
decision slot.

Train matched-scale checkpoints for scalability experiments. Use the same main
algorithm set and scenario settings as the default 1x run:

```powershell
python scripts/train.py scale `
  --scale 2 `
  --results-dir results\train\scale_2x `
  --train-split 4000 `
  --num-monte-carlo 50 `
  --pre-train 50 `
  --anneal 200 `
  --train 600 `
  --test 50 `
  --max-step 300 `
  --seed 1 `
  --algorithms ShortestPath DQN_wo_MAC_randomID GAT_noPE_wo_MAC_randomID AMG_randomID `
  --skip-existing

python scripts/train.py scale `
  --scale 3 `
  --results-dir results\train\scale_3x `
  --train-split 4000 `
  --num-monte-carlo 50 `
  --pre-train 50 `
  --anneal 200 `
  --train 600 `
  --test 50 `
  --max-step 300 `
  --seed 1 `
  --algorithms ShortestPath DQN_wo_MAC_randomID GAT_noPE_wo_MAC_randomID AMG_randomID `
  --skip-existing
```

Experiment entry points default to five-way experiment parallelism. If
CPU or memory pressure is high, reduce the relevant `--parallel-*` argument to
2 or 1. Add `--cache-env` only when the cache policy is part of the planned run.

## 3. Select the Unified 1x Checkpoint

The unified checkpoint selector scores default checkpoints on four validation
scenarios:

- default 1x with lambda=50;
- default 1x with lambda=250;
- default 1x with 3 UAVs per aerial cube;
- 3x scale-generalization validation.

The selector uses the risk-aware unified policy by default. Among complete
`status=ok` checkpoints, prefer checkpoints whose validation loss is below
`--max-loss-rate` in all scenarios, then find the best average `unified_score`.
Among checkpoints within `best_unified_score * (1 + --score-tolerance)`, choose
the checkpoint with the highest worst-case tail throughput
(`worst_throughput_cvar05`, falling back to p05/mean when unavailable). The
default `--score-tolerance 0.03` keeps checkpoints within 3% of the
best unified score. If no complete checkpoint satisfies the loss constraint, it
falls back to all complete `status=ok` checkpoints and records the fallback in
the selected checkpoint JSON.

```powershell
python scripts/validate.py unified `
  --checkpoint-dir results\train\default_1x\checkpoints `
  --output-dir results\validation\unified `
  --algorithms DQN_wo_MAC_randomID AMG_randomID GAT_noPE_wo_MAC_randomID `
  --max-model-id 50 `
  --num-val 100 `
  --score-tolerance 0.03
```

Default-CDF tests can load the selected public checkpoints directly from the
selected JSON with `--selected-checkpoints`. Other scenario tests should use
the same selected checkpoint paths, either explicitly or via the generated
helper file.

## 4. Run Default 1x Tests

Default CDF with lambda=100 Poisson arrivals:

```powershell
python scripts/test.py multiseed `
  --results-dir results\test\default_cdf_multiseed `
  --stop-on-failure `
  default-cdf `
  --selected-checkpoints results\validation\unified\selected_checkpoints_unified.json `
  --algorithms ShortestPath DQN_wo_MAC_randomID GAT_noPE_wo_MAC_randomID AMG_randomID

python scripts/plot.py default-cdf `
  --results-dir results\test\default_cdf_multiseed
```

Lambda sweep:

`lambda-sweep` writes CSV and standard outputs first. Plotting is intentionally
run as a separate step to keep long tests from failing because of a figure
backend or Windows console encoding issue.

```powershell
python scripts/test.py lambda-sweep `
  --selected-checkpoints results\validation\unified\selected_checkpoints_unified.json

python scripts/plot.py lambda-sweep `
  --results-dir results\test\lambda_sweep
```

Hello-packet jitter sweep:

```powershell
python scripts/test.py hello-jitter `
  --results-dir results\test\hello_jitter `
  --selected-checkpoints results\validation\unified\selected_checkpoints_unified.json `
  --hello-jitters 0 1 2 5 10 100 500 `
  --algorithms ShortestPath DQN_wo_MAC_randomID GAT_noPE_wo_MAC_randomID AMG_randomID

python scripts/plot.py hello-jitter `
  --results-dir results\test\hello_jitter
```

The jitter bound is the upper bound of the independent uniform delay applied
to neighbor fields carried by Hello packets before each routing decision. The
paper sweep uses `0, 1, 2, 5, 10, 100, 500` ms.

## 5. Run the Wide-Area Experiment

Generate 5001 snapshots with the fixed geometry-stratified 80/10/10 TLE split
used for wide-area training, validation, and testing:

```powershell
python scripts/generate.py wide-area `
  --output data\snapshots\sagin_wide_area_600km_stratified.npy `
  --validation-tle-epochs 10 `
  --tle-split-mode geometry_stratified_random `
  --overwrite

python scripts/analyze.py wide-area-preflight `
  --snapshot-path data\snapshots\sagin_wide_area_600km_stratified.npy `
  --results-dir results\wide_area\geometry_preflight_stratified
```

Train five Monte Carlo models. The first three balanced flows are
inter-region and start with three packets; the remaining three are
intra-region and start with two packets:

```powershell
python scripts/train.py wide-area `
  --results-dir results\train\wide_area_600km_balanced_coordnorm_v2 `
  --snapshot-path data\snapshots\sagin_wide_area_600km_stratified.npy `
  --train-split 4000 `
  --num-monte-carlo 5 `
  --pre-train 50 `
  --anneal 200 `
  --train 600 `
  --test 50 `
  --max-step 300 `
  --parallel-jobs 5 `
  --parallel-backend process `
  --seed 1 `
  --min-elevation-deg 5 `
  --geometry-norm-scale 67 `
  --observation-coordinate-profile wide_area_common_enu `
  --observation-coordinate-scale-km 600 `
  --initial-packet-counts 3,3,3,2,2,2 `
  --balanced-flow `
  --g2g-fading
```

Select one checkpoint for each learning-based method on the validation split
at `lambda=100` packets/s/flow:

```powershell
python scripts/validate.py wide-area `
  --model-ids 1 2 3 4 5 `
  --output-dir results\validation\wide_area_600km_balanced_coordnorm_v2_lambda100 `
  --train-results-dir results\train\wide_area_600km_balanced_coordnorm_v2 `
  --snapshot-path data\snapshots\sagin_wide_area_600km_stratified.npy `
  --lambda-rates 100 `
  --traffic-seeds-per-epoch 10 `
  --seed 2025 `
  --parallel-models 5 `
  --max-step 2000 `
  --score-tolerance 0.03 `
  --observation-coordinate-profile wide_area_common_enu `
  --observation-coordinate-scale-km 600 `
  --balanced-flow
```

Run five test seeds. Each seed evaluates 10 held-out TLE epochs with 10
traffic seeds per epoch, giving 500 test episodes in total. All methods share
the same episode plans within each seed:

```powershell
python scripts/test.py multiseed `
  --seeds 2026 2027 2028 2029 2030 `
  --results-dir results\test\wide_area_600km_balanced_coordnorm_v2_lambda100_multiseed `
  --parallel-seeds 5 `
  --stop-on-failure `
  wide-area `
  --selected-checkpoints results\validation\wide_area_600km_balanced_coordnorm_v2_lambda100\selected_checkpoints_wide_area.json `
  --snapshot-path data\snapshots\sagin_wide_area_600km_stratified.npy `
  --split test `
  --traffic-seeds-per-epoch 10 `
  --lambda-rates 100 `
  --balanced-flow `
  --observation-coordinate-profile wide_area_common_enu `
  --observation-coordinate-scale-km 600 `
  --algorithms ShortestPath DQN_wo_MAC_randomID GAT_noPE_wo_MAC_randomID AMG_randomID `
  --force-cpu

python scripts/plot.py wide-area-cdf `
  --results-dir results\test\wide_area_600km_balanced_coordnorm_v2_lambda100_multiseed `
  --output-dir results\figures\wide_area_600km_balanced_coordnorm_v2 `
  --lambda-rate 100 `
  --delay-xlim 10 100 `
  --throughput-xlim 0 4.5
```

Training, validation, and testing must use the same observation coordinate
profile and scale. Checkpoint loading rejects a legacy/common-ENU mismatch.
In addition to the legacy metrics, the wide-area workflow records admitted and
delivered packet counts, completion rate, unfinished packets, completed-packet
delay, deadline-capped delay, throughput, and packet-loss rate.

## 6. Run 1x Ablations

Select one checkpoint for each ablation variant from the held-out validation
split:

```powershell
python scripts/validate.py ablation `
  --variants full-random-id wo-mac-random-id topology-only-random-id sync-random-id gat-random-id `
  --max-model-id 50
```

The ablation evaluator has built-in multi-seed aggregation and includes
ShortestPath by default:

```powershell
python scripts/test.py ablation `
  --selected-checkpoints results\validation\ablation_1x\selected_checkpoints_ablation.json

python scripts/plot.py ablation `
  --results-dir results/test/ablation_1x

python scripts/plot.py paper-ablation `
  --results-dir results\test\ablation_1x
```

## 7. Run MMPP and UAV Mobility Tests

MMPP traffic model:

```powershell
python scripts/test.py multiseed `
  --results-dir results\test\mmpp_multiseed `
  --stop-on-failure `
  mmpp `
  --selected-checkpoints results\validation\unified\selected_checkpoints_unified.json

python scripts/plot.py mmpp `
  --results-dir results\test\mmpp_multiseed

python scripts/plot.py paper-mmpp `
  --results-dir results\test\mmpp_multiseed
```

Lissajous UAV mobility uses the same default 1x topology, selected checkpoints,
traffic convention, and CDF evaluator as the default test.  Generate the
held-out mobility trace first:

```powershell
python scripts/generate.py lissajous `
  --num-snapshots 5001 `
  --output data/snapshots/sagin_lissajous_1x.npy `
  --overwrite
```

Then test the final selected checkpoints on that trace:

```powershell
python scripts/test.py uav-lissajous `
  --results-dir results\test\uav_lissajous `
  --selected-checkpoints results\validation\unified\selected_checkpoints_unified.json `
  --algorithms ShortestPath DQN_wo_MAC_randomID GAT_noPE_wo_MAC_randomID AMG_randomID

python scripts/plot.py uav-lissajous `
  --results-dir results\test\uav_lissajous

python scripts/plot.py response-lissajous `
  --lissajous-results-dir results\test\uav_lissajous
```

## 8. Run Scale Tests

Scale generalization uses the selected 1x checkpoint on 2x and 3x topologies:

```powershell
python scripts/test.py scale-generalization `
  --scale 1 2 3 `
  --results-dir results\test\scale_generalization `
  --selected-checkpoints results\validation\unified\selected_checkpoints_unified.json `
  --algorithms ShortestPath DQN_wo_MAC_randomID GAT_noPE_wo_MAC_randomID AMG_randomID `
  --num-parts 10 `
  --geometry-norm-scale auto

python scripts/plot.py scale `
  --results-dir results\test\scale_generalization
```

Matched-scale testing uses checkpoints trained on the same scale:

```powershell
python scripts/validate.py scale `
  --scale 2 `
  --checkpoint-dir results\train\scale_2x\checkpoints `
  --output-dir results\validation\scale_2x `
  --algorithms DQN_wo_MAC_randomID AMG_randomID GAT_noPE_wo_MAC_randomID `
  --max-model-id 50 `
  --num-val 100 `
  --geometry-norm-scale auto

python scripts/test.py scale-matched `
  --scale 2 `
  --results-dir results\test\scale_matched_2x `
  --selected-checkpoints results\validation\scale_2x\selected_checkpoints_scale_generalization.json `
  --algorithms ShortestPath DQN_wo_MAC_randomID GAT_noPE_wo_MAC_randomID AMG_randomID `
  --geometry-norm-scale auto

python scripts/validate.py scale `
  --scale 3 `
  --checkpoint-dir results\train\scale_3x\checkpoints `
  --output-dir results\validation\scale_3x `
  --algorithms DQN_wo_MAC_randomID AMG_randomID GAT_noPE_wo_MAC_randomID `
  --max-model-id 50 `
  --num-val 100 `
  --geometry-norm-scale auto

python scripts/test.py scale-matched `
  --scale 3 `
  --results-dir results\test\scale_matched_3x `
  --selected-checkpoints results\validation\scale_3x\selected_checkpoints_scale_generalization.json `
  --algorithms ShortestPath DQN_wo_MAC_randomID GAT_noPE_wo_MAC_randomID AMG_randomID `
  --geometry-norm-scale auto
```

## 9. Run Node-Density Sweeps

Satellite density:

```powershell
python scripts/test.py density satellite `
  --selected-checkpoints results\validation\unified\selected_checkpoints_unified.json

python scripts/plot.py density-satellite `
  --results-dir results\test\density_satellite
```

UAV density:

```powershell
python scripts/test.py density uav `
  --selected-checkpoints results\validation\unified\selected_checkpoints_unified.json

python scripts/plot.py density-uav `
  --results-dir results\test\density_uav
```

Ground-node density:

```powershell
python scripts/test.py density ground `
  --selected-checkpoints results\validation\unified\selected_checkpoints_unified.json

python scripts/plot.py density-ground `
  --results-dir results\test\density_ground
```

For formal multi-seed density sweeps, wrap the same command with the generic
multi-seed runner:

```powershell
python scripts/test.py multiseed `
  --results-dir results/test/density_uav_multiseed `
  density uav
```

Current formal sweep values are:

- satellites: 1, 2, 3;
- UAVs per aerial cube: 2, 4, 8;
- ground nodes per ground cube: 2, 4, 8.

## 10. Regenerate Paper-Style Figures

Run these after the corresponding formal result directories exist. These are the
publication-style commands; quick-look plots are still the per-experiment
commands printed by training and test runs.

```powershell
python scripts\plot.py paper-main `
  --train-dir results\train\default_1x `
  --test-dir results\test\default_cdf_multiseed `
  --lambda-dir results\test\lambda_sweep

python scripts\plot.py paper-mmpp `
  --results-dir results\test\mmpp_multiseed

python scripts\plot.py topology-generalization `
  --default-results-dir results\test\default_cdf_multiseed `
  --lissajous-results-dir results\test\uav_lissajous `
  --satellite-results-dir results\test\density_satellite `
  --uav-results-dir results\test\density_uav `
  --ground-results-dir results\test\density_ground `
  --scale-results-dir results\test\scale_generalization `
  --include-lissajous

python scripts\plot.py topology-generalization `
  --default-results-dir results\test\default_cdf_multiseed `
  --satellite-results-dir results\test\density_satellite `
  --uav-results-dir results\test\density_uav `
  --ground-results-dir results\test\density_ground `
  --scale-results-dir results\test\scale_generalization

python scripts\plot.py response-lissajous `
  --lissajous-results-dir results\test\uav_lissajous

python scripts\plot.py paper-hello-jitter `
  --results-dir results\test\hello_jitter

python scripts\plot.py paper-ablation `
  --results-dir results\test\ablation_1x

python scripts\plot.py scale-convergence `
  --train-dir-1x results\train\default_1x `
  --train-dir-2x results\train\scale_2x `
  --train-dir-3x results\train\scale_3x

python scripts\plot.py scale-matched-test `
  --scale-1x-results-dir results\test\default_cdf_multiseed `
  --scale-2x-results-dir results\test\scale_matched_2x `
  --scale-3x-results-dir results\test\scale_matched_3x
```

`topology-generalization --include-lissajous` defaults to the compact paper
layout and omits `Sat-2`; add `--keep-sat-2` only when you intentionally want
the full, more crowded comparison version.

## 11. Run Inference-Latency Benchmark

The complexity benchmark measures routing-decision overhead only. It excludes
full episode simulation, packet arrivals, environment stepping, and logging.
ShortestPath timing is reported as classical path-computation and known-path
next-hop lookup metrics.

```powershell
python scripts\benchmark.py inference-latency `
  --results-dir results\benchmark\inference_latency `
  --selected-checkpoints results\validation\unified\selected_checkpoints_unified.json `
  --algorithms ShortestPath DQN_wo_MAC_randomID AMG_randomID GAT_noPE_wo_MAC_randomID `
  --scale 1 `
  --geometry-norm-scale auto `
  --torch-threads 1 `
  --num-samples 256 `
  --warmup 50 `
  --repeats 200 `
  --calls-per-repeat 20 `
  --batch-sizes 1 8 32 `
  --require-checkpoints
```

## 12. Output Schema Check

Every formal test directory should contain:

- `raw_results.csv`;
- `summary.csv`;
- `plan.json`;
- `metadata.json`.

## 13. Multi-Seed Support Matrix

- `default-cdf`: use `test.py multiseed ... default-cdf`.
- `lambda-sweep`: use `test.py lambda-sweep`; selected checkpoints can be
  passed directly with `--selected-checkpoints`.
- `hello-jitter`: use `test.py multiseed ... hello-jitter`; quick-look plots
  use `plot.py hello-jitter`, and paper figures use
  `plot.py paper-hello-jitter`.
- `mmpp`: use `test.py multiseed ... mmpp`; quick-look CDFs use
  `plot.py mmpp`, and paper traffic-generalization figures use
  `plot.py paper-mmpp`.
- `scale-generalization` and `scale-matched`: use `test.py multiseed ...`
  with the desired scale command.
- `density satellite/uav/ground`: use `test.py multiseed ... density <kind>`.
- `ablation`: use the built-in `--seeds` argument in `test.py ablation`.
- `wide-area`: use `test.py multiseed ... wide-area`; paper CDFs use
  `plot.py wide-area-cdf`.

