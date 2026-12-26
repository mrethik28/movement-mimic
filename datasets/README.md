# Public datasets

Raw data lives in `datasets/raw/` (gitignored). Run `uv run python datasets/download.py` to fetch
and verify everything, then `uv run python -m eval.run` to produce the baseline report.

## Killourhy & Maxion keystroke dynamics (CMU)

- Source: https://www.cs.cmu.edu/~keystroke/DSL-StrongPasswordData.csv
- File: `datasets/raw/DSL-StrongPasswordData.csv`
- SHA-256: `b11d23538b1865fa6ecf4e8b78567caa312e9c1027604bb022fcc6ad7eaa7a33`
- Reference: K. Killourhy and R. Maxion, "Comparing Anomaly-Detection Algorithms for Keystroke
  Dynamics," IEEE/IFIP International Conference on Dependable Systems & Networks (DSN), 2009.
- Contents: 51 subjects, 8 sessions each, 400 repetitions per subject of the fixed password
  `tie5Roanl<Return>` (20,400 rows). Columns are hold time (`H.<key>`), down-to-down interval
  (`DD.<prev>.<key>`), and up-to-down interval (`UD.<prev>.<key>`) in seconds.
- Adapter (`datasets/adapters/killourhy.py`) reconstructs per-key down/up timestamps from the
  hold and down-to-down intervals. Each row becomes one canonical session (22 key events,
  `task_id = fixed-password-tie5Roanl`).

## Balabit Mouse Dynamics Challenge

- Source: https://github.com/balabit/Mouse-Dynamics-Challenge (pinned commit
  `d00d6f779254a2a917deeab4a5b7a9e8643bd91e`)
- Checkout: `datasets/raw/balabit-mouse-dynamics/`
- Reference: Á. Fülöp, L. Kovács, T. Kurics, E. Windhager-Pokol, "Balabit Mouse Dynamics
  Challenge data set" (2016), available at the GitHub URL above.
- Contents: 10 training users (65 sessions) and 10 test users plus `public_labels.csv`; columns
  `record timestamp, client timestamp, button, state, x, y`. Timestamps are seconds from session
  start; button values are `NoButton`, `Left`, `Right`, `Scroll`, `XButton`.
- Adapter (`datasets/adapters/balabit.py`) emits one canonical `pointer` event per row with
  `buttons` mapped to a bitmask (left=1, right=2, scroll=4, x=8/16). Only training sessions
  (known legitimate owners) are used for the human class. `task_id = rdp-admin-session`.

## Usage notes

Both datasets were collected for *user authentication* research, not bot detection. They are used
here only as human behavioral reference distributions for within-dataset comparisons: synthetic
sessions are generated for the same task and compared against held-out sessions from the same
dataset, so task/device differences are not mistaken for bot signal.
