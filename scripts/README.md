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
| 15 | `round15.py` | `preregistration_round15.md` | Screen: artist-level lyrics IDF versus the original W4, artist-grouped CV, train only | CPU |
| 16 | `round16.py` | `preregistration_round16.md` | Screen: add 31 Marsyas audio variability ratios to W4, artist-grouped CV, train only | CPU |
| 17 | `round17.py` | `preregistration_round17.md` | Screen: add tempo, loudness, and duration to W4, artist-grouped CV, train only | CPU |
| 18 | `round18_prepare.py`, `round18.py` | `preregistration_round18.md` | Audit overlap and coverage, then score the fixed Round 17 comparison only after all eight external genres are covered | CPU |
| 18, follow-up | `round18_recording_coverage.py` | `preregistration_round18.md` | Check recording and partner-ID aliases for coverage of the original lyrics | CPU, optional AcousticBrainz Echo Nest mapping archive via `--rosetta` |
| 19 | `round19.py` | `preregistration_round19.md` | Compare audio-only and audio plus three metadata fields on disjoint external artists and recordings | CPU, Round 18 cached inputs and coverage audit |
| 20 | `round20.py` | `preregistration_round20.md` | Full eight-combination metadata ablation on the original artist-grouped training folds | CPU, Round 17 reference |
| 21 | `round21_coverage.py` | `preregistration_round21.md` | Check the extent of the original labels and the coverage of Tagtraum and Lakh candidate data | CPU, cached MSD database, Tagtraum CD2C, and Lakh index |
| 22 | `round22.py` | `preregistration_round22.md` | Freeze candidates and inputs, then score all eight W4 variants on the Tagtraum transfer cohort | CPU, Lakh HDF5, h5py for feature extraction |
| 23 | `round23_duration.py` | `round23_duration_plan.md` | Rebuild original grouped CV predictions and compare metadata increments beyond duration in both cohorts | CPU, Round 20 report and frozen Round 22 predictions |
| 24 | `round24.py` | `preregistration_round24.md` | Pooled 543-group artist-stratified 5×5 CV comparing four pre-training sample-weight distributions on `W4 + duration` | CPU, original three splits and `outputs/round9_groups.csv` |
| 25 | `round25.py` | `preregistration_round25.md` | Pooled 543-group artist-stratified 5×5 CV comparing continuous feature distribution transforms (Yeo-Johnson, Quantile Normal, L2) on `W4 + duration` | CPU, original three splits and `outputs/round24_results.json` |
| 26 | `round26.py` | `preregistration_round26.md` | Pooled 543-group artist-stratified 5×5 CV testing additivity of artist-level IDF, Yeo-Johnson transform, and genre-balanced artist-equal weighting | CPU, original three splits and Round 24/25 references |
| 27 | `round27.py` | `preregistration_round27.md` | External unseen-artist transfer validation on frozen Round 22 Tagtraum (2,296 songs) and Round 19 MSD audio-only (29,133 songs) cohorts | CPU, frozen external cache |
| 28 | `round28.py` | `preregistration_round28.md` | Non-linear model comparison (`xgb_fusion`, `mlp_fusion`, equal blend) vs `linear_repr` on pooled 543-group split | CPU (XGB) + GPU (MLP) |
| 29 | `round29.py` | `preregistration_round29.md` | Closing nested artist-stratified `C` tuning (`linear_bal_tuned`), genre-balanced XGBoost, and 50/50 linear+XGB blend (`blend_lin_xgb_bal`) | CPU, original splits + frozen Round 22 cache |
| 30 | `round30.py` | `preregistration_round30.md` | Strictly `train+valid`-only (522 groups, zero `test`) 5×5 CV plus original `data/test` paired artist-level check vs C6 | CPU, original splits + `outputs/round6b_results.json` |
| 31 | `round31.py` | `preregistration_round31.md` | 100% pure original-column ablation (zero artist grouping in training or inference) across 522-group CV, original `data/test`, and external Tagtraum | CPU, original splits + frozen Round 22 cache |
| 32 | `round32.py` | `preregistration_round32.md` | 100% pure original-column GPU tabular models (`TabPFN v2` + `TabM`) on 157-dim dense features vs Round 31 `pure_blend_bal`; selects 4-family `blend_all4_gpu` | GPU (RTX 4060, ~31 min) + CPU, original splits + frozen Round 22 cache |
| 33 | `round33.py` | `preregistration_round33.md` | Final closing round: Stage A blend calibration (`prob_avg`, `zscore_lp`, leak-free inner-15% `temp_simplex`) and Stage B `TabPFN v2 (n_estimators=4)` refinement; retains `blend_all4_gpu` | GPU (RTX 4060, ~65 min total) + Round 32 cache |
| figures | `make_figures.py` | — | Generate four publication-ready summary figures in `outputs/figures/` covering Rounds 1–33 from archived JSON outputs | CPU, matplotlib |

Notes

- Later rounds read the cached models of earlier rounds from `outputs/cache/` (not in git), so the rounds have
  to be run in order on a fresh checkout.
- Every held-out step writes a `*.started` marker before it reads labels and refuses to run twice.
- Rounds 8 and 9 need `track_metadata.db` from the Million Song Dataset (746 MB, not in git); the path is given
  on the command line. No file with genre or tag data is used.
- Round 18 stores its external inputs under `outputs/cache/external/`. The precise input names and hashes are listed
  in `outputs/round18_coverage.json`. `round18_prepare.py` stops at the coverage audit when any genre is missing.
- Rounds 21 and 22 use the Round 18 cache and the frozen Round 19 manifest. The extra download locations are linked
  in report §9u. Put `lmd_matched_h5.tar.gz` in `outputs/cache/external/round17_validation/`. With h5py available,
  run `round22.py candidates`, `round22.py freeze`, and `round22.py score` in that order. Both frozen cohorts and
  per-song predictions are kept in the ignored external cache.
- The scripts were moved here from the repository root on 2026-11-28. Only the line that locates the repository
  root changed (and two paths to a sibling script). Pre-registrations and output files written before the move
  name the scripts without the `scripts/` prefix, and the script hashes recorded in the output files refer to
  the versions before the move (commit `b1c68eb`).
