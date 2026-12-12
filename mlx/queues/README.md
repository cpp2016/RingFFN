# Queue scripts

`run_reported_pilots.sh` is the cleaned, path-robust queue for the five arms in
the technical report (A / R4S / D0 / S4 / S4H12). It reads the repo root from
its own location, skips finished runs via `runs/<tag>/DONE`, and lets
`train.py` resume from `runs/<tag>/resume.json` after a crash.

`legacy/` contains the original launchd scripts in the order they were used
(`pilot_R.sh` → `queue_v2..v6` → `queue_s4h12.sh`). They are kept as provenance
only and will **not** run as-is after the repository reorganization:

- they assume the code lives in `code/` (now `mlx/`);
- they resolve the venv as `../.venv` from the code directory;
- they contain the superseded experiments (R4/R8/R16/Q4/W2/W4/S16).

On macOS, long runs were moved out of `Documents` into a TCC-approved temp
directory and supervised by LaunchAgents, because `nohup` does not survive an
OpenCode server restart. See §14 of the technical report.
