# Scripts of the follow-up study

All scripts of the 2026 follow-up study live in this folder. They import each other by module name, so run them
from the repository root as `uv run [--group explore] python scripts/<name>.py <stage>`; the exact commands,
in order, are in section 11 of [docs/report.md](../docs/report.md).

Each round was pre-registered before it ran. The pre-registrations are in [docs/](../docs/), the results in
[outputs/](../outputs/README.md).

| Round | Script | Pre-registration | What it does | Needs |
|---|---|---|---|---|
| 1 | `train.py` | — | v1: stack of a text LR, two XGBoost models and an MLP | GPU |
| 1 | `ablation.py` | — | Why the old models stopped at 52%: shift between splits, scaler, truncation, fusion | GPU |
| 2 | `explore.py` | `preregistration.md` | Text features, TabM, TabPFN; selects S\* | GPU |
| 3 | `explore3.py` | `preregistration_round3.md` | LLM zero-shot, Qwen3 embeddings, cluster distances; selects C3 | GPU |
| 3b | `explore3b.py` | `preregistration_round3b.md` | Qwen3.5-9B zero-shot | GPU |
| 4 | `explore4.py` | `preregistration_round4.md` | Cluster experts and mixture of experts; selects C4 | CPU and GPU stages |
| transductive | `transductive.py` | `preregistration_transductive.md` | Adjustments that use unlabelled target features | CPU and GPU stages |
| error analysis | `analysis_errors.py` | `preregistration_analysis.md` | Where and why C4 fails on the held-out splits | CPU |
| 5 | `round5.py` | `preregistration_round5.md` | Refitting the stacker with validation labels | CPU |
| 5 | `round5_diag.py`, `round5_diag_followup.py` | `preregistration_round5_diag.md` | Diagnostics: each split has its own output-to-genre relation | CPU |
| tuning | `tune.py` | `preregistration_tuning.md` | Hyper-parameter tuning of C4; selects C5 | GPU |
| 6 | `round6.py` | `preregistration_round6.md` | Removing one feature group at a time (v1 stack) | GPU |
| 6b | `round6b.py` | `preregistration_round6b.md` | C5 without the title features; selects C6, the final model | GPU |
| 7A | `round7a.py` | `preregistration_round7.md` | Ensembles trained on grouped folds; group-level confidence intervals | CPU, cache only |
| 7B | `round7b.py` | `preregistration_round7.md` | Label propagation inside a held-out split | CPU, cache only |
| 7B-2 | `round7b2.py` | `preregistration_round7.md` | Simulation of 7B on sparse, group-sampled sets of training songs | CPU, cache only |
| 7C-S | `round7c.py` | `preregistration_round7.md` | Cross-validation that holds out groups of similar-sounding songs | GPU |
| 8 | `round8_match.py`, `round8.py` | `preregistration_round8.md` | Artist of each training song (public MSD metadata), artist-grouped cross-validation | CPU, then GPU |
| 9 | `round9_match.py`, `round9.py` | `preregistration_round9.md` | Artists of validation and test songs; prediction when the artist is known | CPU, cache only |
| 10 | `round10.py` | `preregistration_round10.md` | Screen: artist-name n-grams under artist-grouped CV, train only, logistic regression proxy | CPU; artist-name file given on the command line |
| 11 | `round11.py` | `preregistration_round11.md` | Screen: artist-level model and artist-weighted training under artist-grouped CV, train only | CPU (about 9 minutes) |
| 12 | `round12.py` | `preregistration_round12.md` | One CPU linear model (no title, artist-weighted) with per-artist pooling against C6, scored once on valid/test | CPU (about 3 minutes); C6 from cache |
| 13 | `round13.py` | `preregistration_round13.md` | Screen: mixture of two logistic experts routed by artist (EM), artist-grouped CV, train only | CPU (about 25 minutes) |
| 14 | `round14.py` | `preregistration_round14.md` | Diagnostic: learning curve in the number of training artists (12.5%–100%) and a half-songs-per-artist control, artist-grouped CV, train only | CPU (about 5 minutes) |

Notes

- Later rounds read the cached models of earlier rounds from `outputs/cache/` (not in git), so the rounds have
  to be run in order on a fresh checkout.
- Every held-out step writes a `*.started` marker before it reads labels and refuses to run twice.
- Rounds 8 and 9 need `track_metadata.db` from the Million Song Dataset (746 MB, not in git); the path is given
  on the command line. No file with genre or tag data is used.
- The scripts were moved here from the repository root on 2026-11-28. Only the line that locates the repository
  root changed (and two paths to a sibling script). Pre-registrations and output files written before the move
  name the scripts without the `scripts/` prefix, and the script hashes recorded in the output files refer to
  the versions before the move (commit `b1c68eb`).
