# Config Notes

`experiments.json` is a reference notes file for the public experiment settings.
It is not loaded by the command-line entry points; the authoritative defaults
are the CLI defaults documented in `README.md` and `RUNBOOK.md`. Use command-line
arguments to override one experiment without editing this file.

Useful run controls:

- `FORCE_CPU=1`: force CPU execution for scripts that read this variable.
- `--no-g2g-fading`: disable the default random G2G NLOS fading for
  deterministic G2G sensitivity runs.
- `AMG_DQN_WO_MAC_RANDOM_ID_CKPT`, `AMG_GAT_NOPE_WO_MAC_RANDOM_ID_CKPT`,
  `AMG_RANDOM_ID_CKPT`: override selected checkpoints for test scripts that
  support environment checkpoint defaults.
