# Output files, by round

Archived records and logs use repository-relative paths or placeholders for machine-specific locations.
Where an archived file cites the hash of another redacted file, the hash refers to the published copy.

The files are kept in one flat folder because the pre-registrations and the report cite them by path. This
index groups them. `*_log.txt` are run logs, `*_summary.md` are readable summaries, `*.started` are the markers
written before a one-off held-out step read any label. `outputs/cache/` (models and features, not in git) is
where later rounds find the fitted models of earlier rounds.

| Round | Files | Content |
|---|---|---|
| 1: v1 and the ablation | `results_train.json`, `test_predictions_train.csv`, `run_log.txt` | v1 scores and per-song test predictions; the ablation log (shift between splits, scaler, fusion) |
| Python 3.13 vs 3.14 | `bench_python/` | Training time and metrics under both versions |
| 2 | `explore_results.json`, `explore_log.txt`, `test_predictions_explore_train_valid.csv` | Feature variants, TabM, TabPFN, learning curve; S\* |
| 3 | `explore3_results.json`, `explore3_log.txt` | LLM zero-shot, Qwen3 embeddings, cluster distances; C3 |
| 3b | `explore3b_*` | Qwen3.5-9B |
| 4 | `explore4_*`, `loco_reference.json` | Cluster experts, mixture of experts; C4 |
| Transductive track | `transductive_*`, `tloco_reference.json` | Methods that use unlabelled target features |
| Error analysis | `analysis_errors*` | Errors of C4 on the held-out splits |
| 5 | `round5_results.json`, `round5_selection.json`, `round5_summary.md`, `round5_selftest.json`, `round5_dryrun.json`, `round5_log.txt`, `round5_final.started` | Stacker refitted with validation labels |
| 5, diagnostics | `round5_diag_*` | Readout decomposition and its follow-up checks |
| Tuning | `tune_*` | Search, selection, held-out scores and refit of C5 |
| 6 | `round6_train.json`, `round6_valid.json`, `round6_results.json`, `round6_summary.md`, `round6_log.txt`, `round6_*.started` | Removing feature groups from the v1 stack |
| 6b | `round6b_*` | C5 without the title features; C6 |
| 7A | `round7a*` | Ensembles trained on grouped folds; group-level confidence intervals |
| 7B | `round7b_*`, `round7b.started` | Label propagation inside a held-out split |
| 7B-2 | `round7b2_*` | Its simulation on training songs |
| 7C-S | `round7c_*` | Cross-validation with groups of similar-sounding songs held out |
| 8 | `round8_match.json`, `round8_train_groups.csv`, `round8_results.json`, `round8_summary.md`, `round8_log.txt` | Artist groups of the training songs (anonymous codes) and artist-grouped cross-validation |
| 9 | `round9_match.json`, `round9_groups.csv`, `round9_facts.json`, `round9_results.json`, `round9_summary.md`, `round9_log.txt`, `round9.started` | Artist groups of all three splits (anonymous codes); prediction when the artist is known |
| 10 | `round10_results.json`, `round10_summary.md`, `round10_log.txt` | Screen: artist-name n-grams under artist-grouped CV (train only); not passed |
| 11 | `round11_results.json`, `round11_summary.md`, `round11_log.txt` | Screen: artist-level model and artist-weighted training under artist-grouped CV (train only); not passed |
| 12 | `round12_gate.json`, `round12_results.json`, `round12_summary.md`, `round12_log.txt`, `round12.started` | One CPU linear model with per-artist pooling against C6 on valid/test; inconclusive |
| 13 | `round13_results.json`, `round13_summary.md`, `round13_log.txt` | Screen: artist-routed mixture of two logistic experts under artist-grouped CV (train only); not passed |
| 14 | `round14_results.json`, `round14_summary.md`, `round14_log.txt` | Diagnostic: learning curve in the number of artists (train only); flattens after about 300 artists |
| 15 | `round15_results.json` | Screen: artist-level lyrics IDF versus W4 in artist-grouped CV (train only) |
| 16 | `round16_results.json` | Screen: Marsyas audio variability ratios added to W4 in artist-grouped CV (train only) |
| 17 | `round17_results.json` | Screen: tempo, loudness, and duration added to W4 in artist-grouped CV (train only) |
| 18 | `round18_coverage.json`, `round18_lyricfind_coverage.json` | External data overlap and feature coverage audits. The original inputs covered only two genres after exclusions, so scoring did not start. |
| 18, follow-up | `round18_recording_coverage.json`, `round18_lrclib_coverage.json` | Audit of recording and partner-ID aliases in the original words, plus a bounded sample of LRCLIB recording coverage and word-set agreement. |
| 19 | `round19_results.json` | Paired external scores for audio-only and audio plus tempo, loudness, and duration, with artist-clustered uncertainty and source hashes. |
| 20 | `round20_results.json` | All eight W4 metadata combinations, paired artist bootstrap intervals, factorial effects, and the pre-registered simplification decision. |
| 21 | `round21_coverage.json` | Original-label reconstruction and Tagtraum transfer cohort coverage audit. |
| 22 | `round22_results.json` | Eight paired W4 comparisons on Tagtraum CD2C labels with verified original audio inputs and artist-clustered intervals. |
| 23 | `round23_duration_results.json` | Paired song and balanced accuracy increments beyond W4 plus duration in the original CV and the Tagtraum reanalysis. |
| 24 | `round24_results.json` | Pooled 543-group artist-stratified 5×5 CV results comparing pre-training artist and genre weighting schemes on `W4 + duration`. |
| 25 | `round25_results.json` | Pooled 543-group artist-stratified 5×5 CV results comparing continuous feature distribution transforms on `W4 + duration`. |
| 26 | `round26_results.json` | Pooled 543-group artist-stratified 5×5 CV results confirming near-exact additivity of artist IDF, Yeo-Johnson, and genre-balanced weighting (`repr_plus_genre_bal` passed). |
| 27 | `round27_results.json` | External unseen-artist transfer results on frozen Round 22 Tagtraum full-modality (2,296 songs) and Round 19 MSD audio-only (29,133 songs) cohorts. |
| 28 | `round28_results.json` | Pooled 543-group 5×5 CV comparison of `linear_repr`, `xgb_fusion`, `mlp_fusion`, and their equal blend. |
| 29 | `round29_results.json` | Closing nested `C` tuning (`linear_bal_tuned`), `xgb_genre_bal`, and winning `blend_lin_xgb_bal` (55.39% bacc, 59.72% acc) plus Tagtraum descriptive transfer. |
| 30 | `round30_results.json` | Zero-`test` `train+valid` 522-group 5×5 CV (`blend_lin_xgb_bal` 55.13% bacc / 60.09% acc) and paired artist-level check on original `data/test` (30 artists) vs C6. |
| 31 | `round31_results.json` | 100% pure original-column ablation (zero artist grouping in training): `pure_blend_bal` reaches 56.05% bacc / 60.24% acc on 522-group CV, 48.03% bacc / 42.33% acc on Tagtraum, and 56.07%–56.31% on original `data/test`. |
| 32 | `round32_results.json` | 100% pure original-column GPU tabular models (`TabPFN v2` + `TabM`): 4-family `blend_all4_gpu` passes Bonferroni 99.5% gates and reaches all-time highs 57.02% bacc / 60.73% acc / 57.12% macro-F1 on 522-group CV, 43.38% acc / 29.80% macro-F1 on Tagtraum, and 55.84% on original `data/test`. |
| 33 | `round33_results.json` | Final closing round: Stage A calibration confirms equal log-prob weighting is near-optimal (`temp_simplex` −0.18 pt); Stage B `TabPFN v2 (n_estimators=4)` nudges 3-/4-family blends to 57.32%/57.21% bacc and 60.83%/60.88% acc (Tagtraum 49.19% bacc / 43.42% acc; `data/test` 56.07%/55.84%), below Bonferroni 99.58% upgrade gates; retains Round 32 `blend_all4_gpu`. |
| Figures | `figures/fig1_split_diagnosis.png` … `fig4_per_genre_recall_and_external.png` | Four summary figures generated by `scripts/make_figures.py` covering split diagnosis, Rounds 15–33 unseen-artist progression, paired CIs, per-genre recall, and external Tagtraum transfer. |

The group files of rounds 8 and 9 hold anonymous integer codes only: no artist names and no Million Song
Dataset identifiers.
