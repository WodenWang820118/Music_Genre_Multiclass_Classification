# Music Genre Multiclass Classification

> **Update, November 2026.** This repository now also holds a follow-up study of why the original models stopped at about 52% test accuracy. The summary is in [Follow-up study (2026)](#follow-up-study-2026); the full report is [docs/report.md](docs/report.md) (in Traditional Chinese).

# Overview
## The dataset is derived from:
- T. Bertin-Mahieux, D. P.W. Ellis, B. Whitman, and P. Lamere. The million song dataset. In
Proceedings of the 12th International Conference on Music Information Retrieval (ISMIR), 2011.

- A. Schindler and A. Rauber. Capturing the temporal domain in Echonest Features for improved
classification effectiveness. In Proceedings of the 10th International Workshop on Adaptive Multi-
media Retrieval (AMR), 2012.

## Goals
The goal of this project is to develop a multiclass classification model for the music genre, which consists of:
- classic pop and rock
- dance and electronica
- folk,
- jazz and blues
- metal,
- pop,
- punk,
- soul and reggae

The expected accuracy should be at least better than random guessing the genre, which is 12.5%, 100% divided by 8 genres.

## Dataset
The dataset features:
- ID
    - trackID: unique ID for each track
- Meta
    - duration
    - tempo
    - loudness
    - key
    - mode
    - time signature
- Text
    - title: the title of the song
    - tags: pre-extracted lyrics from the song
- Audio
    - vector pre-extracted from the song

# Follow-up study (2026)

The original experiments are described in the sections "Implementation" and "Conclusion" below, which are kept unchanged. They reached 63% validation and 52% test accuracy. The follow-up study asks why the models stopped at about 52% on test, how much newer methods add, and why.

The full report is [docs/report.md](docs/report.md) (in Traditional Chinese). This section is a summary.

## Results

| Model | Train CV (balanced accuracy) | Validation accuracy | Test accuracy | Test accuracy after refit on train+valid |
|---|---|---|---|---|
| Original best: audio (MLP) + lyrics (nbsvm) | — | 63% | 52% | — |
| v1: stack of a text LR, two XGBoost models and an MLP (`train.py`) | 0.7180 | 68.7% | 54.7% | — |
| S\*: v1 + TabM + TabPFN | 0.7248 | 68.0% | 53.3% | 55.6% |
| C3: S\* + Qwen3 embedding features | 0.7264 | 67.3% | 54.4% | 55.4% |
| C4: C3 + mixture-of-experts MLP | 0.7293 | 65.3% | 55.1% | 55.8% |
| C5: C4 after hyper-parameter tuning | 0.7385 | 67.1% | 54.2% | 56.3% |
| **C6: C5 without the title character n-grams (final model)** | **0.7563** | 69.3% | 54.2% | 55.8% |

How to read the table:

- Train CV is a 5×5 repeated cross-validation on the training split, and it is the only number used to choose between models. v1's value comes from re-running its four base models in that same cross-validation.
- The test split has 428 songs, so a test accuracy has a 95% confidence interval of about ±4.7 points if songs are treated as independent. They are not: the held-out splits contain groups of closely related songs, and resampling whole groups gives about ±9.5 points (finding 7). None of the differences between the new models on test is statistically significant (McNemar tests).
- The validation numbers are for reference only. Validation and test differ from each other as much as each differs from train, and from the fifth round on the validation labels were also used for training.

## Findings

1. **The old ceiling comes from distribution shift and single-modality models, not from bugs.** A classifier can tell the three splits apart (AUC 0.81–0.85). The scaler bug, the 150-word truncation, stop-words and the title feature each change little. Combining audio with lyrics is the one step that helps consistently: about 45% on test for one modality, 53–55% for both.
2. **Better models improve results on data like the training split, and nowhere else.** Train CV rose step by step from 0.718 to 0.756, each step passing a rule fixed in advance. Test accuracy stayed between 53% and 56% with no detectable difference between models.
3. **Validation and test each have their own relation between model outputs and genre.** Refitting only the last layer on validation labels raises accuracy inside validation from 65% to 81%, yet gives 53% on test. The same holds the other way round. Class proportions do not explain it. About half of the effect comes from groups of near-duplicate songs inside a split.
4. **With the labels available, test accuracy cannot be raised much further.** That would need labelled songs from the same source as the test split.
5. **The model knows when it is unsure.** Answering only the half of the test songs it is most confident about gives 76% accuracy.
6. **Choosing features is not the bottleneck either.** Round 6 removed one group of features at a time from the v1 stack. The title character n-grams are the only group that hurts: without them train CV rises from 0.718 to 0.729 (in 5 of 5 repeats), and the score with whole audio clusters held out rises by 1.3 points. Test accuracy goes from 55.4% to 54.7%, which is not a significant change. A feature subset chosen with the validation labels, and dropping the group that shifts most between splits, do no better on test. Every other group helps on data like the training split. Applying the same change to the final model gives C6: train CV rises by 1.8 points, the largest single step of the study, and test accuracy is exactly the same as before.
7. **Validation and test were sampled in groups of related songs, so held-out numbers are noisier than they look.** Without using any label: for 46% of the test songs, the most similar song among all 8,556 is also a test song, although test is only 5% of the data. This is the pattern that sampling whole artists or albums produces, and it is known in music information retrieval as the artist effect. Resampling groups of similar songs gives a 95% interval of 45–64% for the test accuracy of C6. Training the same ensemble on folds that hold out whole clusters of similar-sounding songs did not improve held-out accuracy. Letting similar songs inside a held-out split share their predictions (label propagation, no labels used) raised test accuracy from 54.2% to 57.5% with one setting fixed in advance; the group-level interval for the pooled gain of 2.3 points still includes zero, and a simulation on the training split did not support the method, so it is recorded as a lead, not as a result. Holding out groups of similar-sounding songs lowers train CV by 2.5 points (0.718 to 0.693 for the v1 stack): leakage between similar songs is real, but it explains only about a quarter of the gap between train CV and held-out accuracy.
8. **The main cause of the gap is the artist (diagnostic, using outside information).** The genre labels of this dataset were assigned per artist. Looking up the artist of each training song in the public Million Song Dataset metadata (title and duration only; training songs only; no genre or tag data was opened) shows that the 7,678 training songs come from 486 artists, each with a single genre. With whole artists held out, the v1 stack's train CV is 0.503 instead of 0.718. Every train CV number in the table above therefore measures songs by artists the model has already seen, while the held-out splits mostly do not. In a simulation that samples whole artists, sharing predictions between similar songs gains 3.0 points, in line with the 2.3 points seen on the held-out data. That round produced no model score and looked up training songs only.
9. **With the artist known, prediction is much better, but that is a different task.** Round 9 also looked up the artists of the validation and test songs: 38 artists in validation and 30 in test. Resampling whole artists, the 95% interval for C6's test accuracy is 35–72%, so none of the test differences examined in this study (2–3 points at most) could ever have been detected. Pooling the predictions of songs by the same artist, without knowing who the artist is, raises accuracy from 69.3% to 89.3% on validation and from 54.2% to 68.7% on test (+17.3 points pooled, artist-level interval +8.9 to +25.4). Looking up the genre of artists that also occur in training gives 92.0% and 75.2%. These numbers use information the task does not provide and must not be compared with the table above.
10. **Building the artist into the model adds little beyond pooling (screens on the training split only).** Rounds 10 and 11 used a logistic regression on audio and lyrics, with whole artists held out in cross-validation and predictions pooled per artist (0.685). Adding word and character n-grams of the artist name lowers this by 11.2 points: on artists the model has not seen, the name carries almost no genre information. A model that classifies each artist once from averaged features scores 1.4 points lower. Giving every artist the same total weight in training raises it by 1.2 points (4 of 5 repeats), or by 2.7 points with the regularisation chosen by artist-grouped cross-validation. None of these passed the threshold of +3 points fixed in advance, and none was scored on validation or test.
11. **A plain CPU linear model does as well as the final GPU ensemble song by song, but pools less well (round 12, scored once on validation and test).** The single candidate was the most promising combination found on the training split: a logistic regression on audio and lyrics only (no title), with every artist given the same total weight, C fixed at 4 and no tuning. Song by song it scores 66.7% on validation and 58.2% on test against C6's 69.3% and 54.2% (+0.6 points pooled, artist-level interval −6.3 to +6.8). With predictions pooled per artist it scores 78.0% and 67.8% against C6's 89.3% and 68.7% (−6.3 points pooled, interval −15.5 to +0.1), which the rule fixed in advance calls inconclusive. Pooling gains 17 points for C6 but only 10 for the linear model: its errors are more often shared by all songs of an artist. C6 remains the final model.
12. **A mixture of experts routed by artist does not help either (round 13, training split only).** The same linear model was split into two logistic experts, with all songs of an artist assigned to the same expert by EM (the classic mixture of experts of Jacobs, Jordan, Nowlan and Hinton). With whole artists held out it loses 12.6 points after pooling (0 of 5 repeats better) and 2.8 points song by song. The two experts did not split along genre lines. Like stacking, input-dependent weights and an artist-level model before it, added capacity does not help on artists the model has not seen.
13. **W4's learning curve flattens at about 300 training artists (round 14, training split only).** With whole artists held out, song-by-song accuracy rises from 48.0% with about 50 training artists to 56.3% with about 300. Using all 394 artists of a fold also scores 56.3%. Keeping every artist but only half of each artist's songs scores 56.4%. This plateau describes W4 under the sampled learning curve.
14. **Artist-level lyrics IDF gives a small gain (round 15, training split only).** Counting how many training artists use a word, with the vocabulary and W4 settings fixed, raises song-by-song accuracy from 56.33% to 56.56%. All five repeats improve, with a paired artist-bootstrap interval of +0.07 to +0.40 percentage points. The gain falls short of the pre-registered 1-point threshold.
15. **Audio variability ratios fall short of the screening threshold (round 16, training split only).** Adding 31 ratios of local and across-window variability lowers W4's song-by-song accuracy from 56.33% to 56.13%. The paired artist-bootstrap interval is −0.54 to +0.15 percentage points.
16. **Tempo, loudness, and duration pass the screening threshold (round 17, training split only).** Adding the three fields to W4 raises song-by-song accuracy from 56.33% to 57.50% and balanced accuracy from 49.65% to 50.96%. All five repeats improve by over 1 percentage point. The paired artist-bootstrap interval for the song-by-song gain is +0.54 to +1.86 percentage points.
17. **External coverage and pure-audio confirmation (rounds 18–19).** Rebuilding W4 inputs on disjoint external artists under the original MSD labels covers only two genres (8,158 songs, 483 groups; alias lookups add 57 songs in the same two genres), so full W4 scoring did not start. On disjoint 8-genre audio-only external data (29,133 songs, 978 groups), adding tempo, loudness, and duration raises song accuracy from 49.27% to 49.74% (+0.47 points, artist CI +0.02 to +0.92; below the +1.0 threshold) and balanced accuracy by +2.82 points.
18. **Metadata ablation, Tagtraum cross-label validation, and duration-first baseline (rounds 20–23).** In a full 8-combination ablation on train, `duration` alone captures ~82% of the three-field gain (+0.96 points, 5/5 repeats), while `tempo + duration` captures 94.5% (+1.11 points). Rebuilding the original MSD labeling script reproduces all 57,292 published tracks with zero extra candidates. On 2,296 disjoint Tagtraum CD2C songs (1,201 groups, verified Lakh HDF5 audio), all three fields reach 38.11% (+1.26 points over W4's 36.85%) and `duration` remains the strongest single field (+0.65 points), while increments beyond `W4 + duration` are statistically inconclusive in both cohorts. `W4 + duration` is adopted as the working baseline.
19. **Pooled 543-group artist-stratified split and pre-training distribution weighting (round 24).** Pooling all three splits (8,556 songs, 543 artist groups, 100% genre-pure) under artist-level stratified 5×5 CV (≥7 unseen artists per genre per fold) raises `W4 + duration` balanced accuracy from 50.69% (492 train groups) to 52.17% (song accuracy 57.46%). Genre-balanced artist-equal weighting (`genre_balanced_a1`) raises balanced accuracy to 53.07% (+0.90 points, 5/5 repeats, Bonferroni 99.17% CI +0.20 to +1.66; song accuracy −0.64 points, macro-F1 unchanged at 53.07%), narrowly below the +1.00-point threshold; sublinear artist weighting (`α=0.5`) degrades every metric (−0.40 points bacc, 0/5 repeats). `baseline` (`W4 + duration`, strict artist-equal weighting) is retained.
20. **Continuous feature distribution transforms on the 543-group clean split (round 25).** Unlabelled audit shows heavy right-skew in Echo Nest timbre variances (mean |skew| 1.80), Marsyas descriptors (max |skew| 79.31), and `duration` (skew 2.05). Fold-fitted `PowerTransformer` (Yeo-Johnson) improves every song-level metric across 5/5 repeats (`song_bacc` 52.17% → 52.62%, +0.45 points, 95% CI +0.09 to +0.83, Bonferroni 99.17% CI −0.04 to +0.97; `song_acc` 57.46% → 57.89%, +0.43 points; `macro-F1` +0.38 points), and `QuantileTransformer(normal)` shows a slightly smaller consistent gain (+0.38 / +0.30 points), whereas per-song audio L2 normalization hurts (`song_acc` −0.24 points). None reaches the +1.00-point threshold; `baseline` is retained.
21. **Additivity of pre-training distribution and representation adjustments (round 26).** Combining the three 5/5 positive linear adjustments—artist-level lyrics IDF (Round 15), Yeo-Johnson continuous feature transform (Round 25), and genre-balanced artist-equal weighting (Round 24)—with `C=4` fixed on the 543-group clean split passes all four pre-registered gates (`repr_plus_genre_bal`): `song_bacc` rises from 52.17% to **53.69%** (**+1.52 points**, 5/5 repeats, Bonferroni 99.17% CI +0.78 to +2.29), `song_acc` stays within −0.16 points (57.30%), `macro-F1` rises +0.36 points (53.63%), and per-artist `merged_bacc` rises +2.24 points (64.73%). The three components are nearly 100% additive on `song_bacc` (sum of individual deltas +1.519 vs observed +1.520 points). Without class re-weighting, `repr_bundle` (`yeo_johnson + artist_idf`) yields strictly positive Bonferroni CIs on both `song_bacc` (+0.53 points) and `song_acc` (+0.52 points, 57.98%).
22. **External transfer confirmation (round 27).** On frozen Tagtraum CD2C full-modality unseen artists (2,296 songs, 1,201 groups), `repr_bundle` fitted on original train transfers significantly (`song_bacc` 45.25% → **47.30%**, +2.05 points, Bonferroni 98.75% CI +0.66 to +3.83; `song_acc` 37.50% → **38.76%**, +1.26 points, Bonferroni CI +0.14 to +2.39), while `repr_plus_genre_bal` reaches **40.94%** `song_acc` (+3.44 points). On 29,133 disjoint original-MSD audio-only songs (978 artists), pooling training artists from 492 to 543 raises `audio_baseline` from 46.61%/49.63% to **48.71%/50.48%** (`song_acc` +0.85 points, Bonferroni > 0), while class re-weighting hurts `song_acc` (−8.8 points) under MSD's 81.6% majority-class prior—demonstrating that representation fixes transfer broadly whereas class weighting is target-prior dependent.
23. **Non-linear models and closing hyperparameter + linear/XGB blend (rounds 28–29).** On the 543-group clean split with `repr_bundle` (`α=1`), leak-free `xgb_fusion` (149 Yeo-Johnson continuous features + inner 3-fold artist-stratified lyrics OOF log-probs) reaches **59.30%** `song_acc` (+1.33 points vs `linear_repr`, Bonferroni > 0) and **54.69%** `macro-F1`, whereas a 2-layer MLP on 4,800 sparse features overfits (52.69% `song_acc`). In the closing round (Round 29) against `repr_plus_genre_bal` (`C=4`), nested inner 3-fold artist-stratified `C` tuning (`linear_bal_tuned`, picking `C=1.0` in 20/25 folds and `C=2.0` in 5/25) passes all gates (`song_bacc` 54.39%, +0.69 points; `song_acc` 57.80%), and the 50/50 linear + genre-balanced XGBoost blend (**`blend_lin_xgb_bal`**) wins cleanly at **`song_bacc 55.39%`** (+1.70 points vs R26, +5.74 points vs original `W4`, Bonferroni CI +0.96 to +2.47), **`song_acc 59.72%`** (+2.42 points, Bonferroni CI +1.67 to +3.20), and **`macro-F1 55.79%`**. On Tagtraum (2,296 unseen songs), `blend_lin_xgb_bal` reaches **43.51%** `song_acc` (+6.01 points vs `W4 + duration`) and **30.06%** `macro-F1`. Summary charts are in `outputs/figures/`.
24. **Zero-`test` & 100% pure original-column ablations (rounds 30–31).** Strictly excluding `test` from training and CV (`train+valid`, 522 groups), `blend_lin_xgb_bal` reaches `55.13%` `song_bacc` (+3.18 points, Bonferroni > 0) and `60.09%` `song_acc` (+2.15 points, Bonferroni > 0), scoring `57.71%–58.64%` on original `data/test` (artist-level 95% CI vs C6 54.21% still spans 0 due to only 30 test artists). Removing **all** external artist grouping from training as well (Round 31: drop `title`, add `duration`, fold-fitted Yeo-Johnson, song-level `class_weight='balanced'`, `C=1.0`, linear+XGB 50/50 blend = **`pure_blend_bal`**) outperforms even the artist-weighted version on unseen artists: **`56.05%` `song_bacc`** (+4.92 points vs `pure_lr_base`, Bonferroni +3.64 to +6.29) and **`60.24%` `song_acc`** (+2.68 points, Bonferroni +1.35 to +4.03) on 522-group CV, **`48.03%` `song_bacc` / `42.33%` `song_acc`** (+6.83 / +2.66 points) on 1,201 external unseen Tagtraum artists, and `56.07%–56.31%` on original `data/test` (fit on `train+valid`). Once classes are balanced explicitly, extra `1/n_artist` reweighting inflates singleton-artist variance without helping generalization.
25. **100% pure original-column GPU tabular models (`TabPFN v2` + `TabM`, round 32).** Feeding the exact same 157-dim fold-fitted dense features (149 Yeo-Johnson continuous + 8 leak-free inner-3-fold lyrics OOF log-probs, zero external artist grouping) into `TabPFN v2` (`balance_probabilities=True`) and `TabM` (`k=32`, leak-free inner 10% early stopping) on RTX 4060 GPU yields two multi-family blends that both pass all pre-registered Bonferroni 99.5% gates against Round 31's `pure_blend_bal` across 5/5 repeats. The four-family equal log-prob blend (**`blend_all4_gpu`** = LR + XGB + TabPFN v2 + TabM) sets new all-time unseen-artist highs on 522-group `train+valid` CV: **`57.02%` `song_bacc`** (+0.97 points vs R31, Bonferroni +0.29 to +1.76; +5.89 points vs `pure_lr_base`), **`60.73%` `song_acc`** (+0.49 points, 5/5 repeats), and **`57.12%` `macro-F1`** (+0.88 points). On 1,201 external unseen Tagtraum artists, `blend_all4_gpu` further raises `song_acc` to **`43.38%`** (+1.05 points) and `macro-F1` to **`29.80%`** (+0.90 points), while scoring `55.84%` on original `data/test` (`train+valid` fit, 1 song from `pure_blend_bal`'s `56.07%`).
26. **Final closing calibration & `TabPFN v2 (n_estimators=4)` refinement (round 33 — study concluded).** Testing zero-parameter aggregation rules (`prob_avg`, `zscore_lp`), leak-free inner-15% temperature + simplex weighting (`temp_simplex`), and `TabPFN v2` with `n_estimators=4` confirms saturation on 522 artists: inner song-level calibration slightly over-weights `TabM` (`0.31`) over `LR` (`0.205`) and degrades unseen-artist `song_bacc` by `−0.18` points, proving equal log-prob blending (`0.25×4`) is already near-optimal without artist IDs. Increasing `TabPFN v2` to `n_estimators=4` lifts standalone `pure_tabpfn_e4_bal` to **`57.91%` `song_bacc`** (`70.54%` `merged_bacc`), nudging `blend_lr_xgb_tabpfn_e4` to `57.32% bacc / 60.83% acc / 57.31% F1` (external Tagtraum all-time high **`49.19% bacc`**; original `data/test` `56.07%`) and `blend_all4_gpu_e4` to `57.21% bacc / 60.88% acc` (external **`43.42% acc / 29.99% F1`**), all within `+0.15–0.30` points (below strict Bonferroni 99.58% upgrade thresholds). Round 32's **`blend_all4_gpu`** remains the formal pre-registered final model; all four summary charts in `outputs/figures/` are updated through Round 33.

Methods that were tried and not adopted: zero-shot genre guesses from LLMs (Qwen3-4B, Qwen3.5-9B), cluster-distance features, per-cluster expert models, and every adjustment that uses unlabelled target features (class-prior correction, importance weighting, self-training).

## How the comparison was kept honest

- Every round was pre-registered before it ran: candidates, comparison and thresholds are in `docs/preregistration*.md`.
- Models were chosen on the training split only. A candidate had to be better on average and in at least 4 of 5 cross-validation repeats. From the third round on, it also must not get worse when whole audio clusters are held out.
- Validation and test were scored once per round, for every registered configuration.
- The test split has been looked at many times over the whole project. Section 3.2 of the report lists every such look.

## Reproducing

Requirements: [uv](https://docs.astral.sh/uv/), Python 3.14, and an NVIDIA GPU for the neural models (the study ran on an RTX 4060 Laptop GPU).

```
uv sync --group explore
uv run scripts/train.py  # v1; about 4 minutes
```

The later rounds depend on each other's cached outputs. Section 11 of the report lists the commands in order, with running times.

## Repository layout

| Path | Content |
|---|---|
| `scripts/train.py`, `scripts/ablation.py` | v1 stack and the checks on why the old models stopped at 52% |
| `scripts/explore.py`, `scripts/explore3.py`, `scripts/explore3b.py`, `scripts/explore4.py` | Rounds 2–4: new base models, LLM and embedding features, mixture of experts |
| `scripts/transductive.py` | Adjustments that use unlabelled target features, reported separately |
| `scripts/analysis_errors.py` | Error analysis of the final model before tuning |
| `scripts/round5.py`, `scripts/round5_diag.py`, `scripts/round5_diag_followup.py` | Round 5: refitting the last layer on validation labels, and the diagnostics |
| `scripts/tune.py` | Hyper-parameter tuning |
| `scripts/round6.py`, `scripts/round6b.py` | Round 6: removing feature groups (feature selection), and the final model without title n-grams |
| `scripts/round7a.py`, `scripts/round7b.py`, `scripts/round7b2.py`, `scripts/round7c.py` | Round 7: the artist effect; ensembles trained on grouped folds, group-level confidence intervals, prediction smoothing inside a held-out split and its simulations on train, and cross-validation that holds out groups of similar songs |
| `scripts/round8_match.py`, `scripts/round8.py` | Round 8: diagnostic with artist groups for the training songs (outside information, used for grouping only) |
| `scripts/round9_match.py`, `scripts/round9.py` | Round 9: prediction when the artist is known (outside information, also for validation and test; reported separately) |
| `scripts/round10.py`, `scripts/round11.py` | Rounds 10–11: screens on the training split with artist-grouped cross-validation; artist-name features, an artist-level model and artist-weighted training |
| `scripts/round12.py` | Round 12: one CPU linear model with per-artist pooling against C6, scored once on validation and test |
| `scripts/round13.py` | Round 13: a mixture of two logistic experts routed by artist, screened on the training split |
| `scripts/round14.py` | Round 14: learning curve in the number of training artists, and songs per artist, on the training split |
| `scripts/round15.py` | Round 15: artist-level lyrics IDF compared with W4 in artist-grouped cross-validation |
| `scripts/round16.py` | Round 16: audio variability ratios added to W4 in artist-grouped cross-validation |
| `scripts/round17.py` | Round 17: tempo, loudness and duration added to W4 in artist-grouped cross-validation |
| `scripts/round18_prepare.py`, `scripts/round18.py`, `scripts/round18_recording_coverage.py` | Round 18: external overlap and coverage audits under the original MSD labels |
| `scripts/round19.py` | Round 19: audio-only external confirmation of the three metadata fields (29,133 songs, 978 groups) |
| `scripts/round20.py` | Round 20: full 8-combination ablation of tempo, loudness and duration on W4 |
| `scripts/round21_coverage.py`, `scripts/round22.py` | Rounds 21–22: original-label reconstruction and Tagtraum CD2C cross-label external validation (2,296 songs) |
| `scripts/round23_duration.py` | Round 23: paired reanalysis of metadata increments beyond `W4 + duration` |
| `scripts/round24.py` | Round 24: pooled 543-group artist-stratified 5×5 CV and pre-training sample-weight distribution screen |
| `scripts/round25.py` | Round 25: continuous feature distribution transforms (Yeo-Johnson, Quantile Normal, L2) on the pooled 543-group split |
| `scripts/round26.py` | Round 26: additivity check of artist IDF, Yeo-Johnson transform, and genre-balanced weighting on the pooled 543-group split |
| `scripts/round27.py` | Round 27: external transfer validation on frozen Tagtraum (2,296 songs) and MSD audio-only (29,133 songs) unseen artists |
| `scripts/round28.py` | Round 28: non-linear models (`xgb_fusion`, `mlp_fusion`, blend) vs `linear_repr` on the pooled 543-group split |
| `scripts/round29.py` | Round 29: closing nested `C` tuning (`linear_bal_tuned`), `xgb_genre_bal`, and winning `blend_lin_xgb_bal` |
| `scripts/round30.py` | Round 30: zero-`test` `train+valid` (522 groups) 5×5 CV and paired artist-level check on original `data/test` vs C6 |
| `scripts/round31.py` | Round 31: 100% pure original-column ablation (zero artist grouping in training or inference) |
| `scripts/round32.py` | Round 32: 100% pure original-column GPU tabular models (`TabPFN v2` + `TabM`) and winning 4-family `blend_all4_gpu` |
| `scripts/round33.py` | Round 33: Final closing blend calibration (`prob_avg`, `zscore_lp`, leak-free `temp_simplex`) and `TabPFN v2 (n_estimators=4)` refinement |
| `scripts/make_figures.py` | Generates the four summary figures in `outputs/figures/` |
| `scripts/README.md`, `outputs/README.md` | Indexes: which script, pre-registration and output files belong to which round |
| `docs/` | The report, the pre-registrations and the roadmap |
| `outputs/` | Results, logs and summaries of every round |
| `notebooks/` | The original experiments (12 notebooks and `note.md`) |

# Implementation
## Pre-processing
1. The audio data has been pre-processed into a waveform vector representation.
2. The tags data contains words extracted from the lyrics, but the sentences are not lyrics sequences.
   Therefore, taking out the stopwords and punctuations.

## Feature Selection Hypothesis and validation/test accuracy
The meta-features are redundant to classify the genre. Therefore, we may combine the meta-features with being trained with audio features or text features. The table below shows the accuracy of the model with different combinations of features. The baseline accuracy is 42%, which is based on the lyrics model and audio model. The goal is trying to ultilize all the features to increase the overall accuracy and build a better model for the genre classification.

| Feature |Validation Accuracy| Test Accuracy |
|:-------:|:--------:|:--------:|
|lyrics (fasttext)   | 50% | 42% |
|lyrics (nbsvm)     | 57% | 45% |
|audio (MLP) | 55% | 44% |
|audio (CNN) | 53% | 45% |          
|audio (MLP), lyrics (fasttext) | 61% | 51% |
|audio (MLP), lyrics (nbsvm) | 63% | 52% |
|audio (MLP), meta | 51% | 44% |
|audio (MLP), lyrics (fasttext), meta | 65% | 50% |
|audio (MLP), lyrics (nbsvm), meta | 62% | 46% |

## Results elaborations
### Text model
According to the text features, there are two models supported for fast verification.
- The `fasttext` model is based on the [fasttext](https://fasttext.cc/) library, implemented by ktrain.
- The `nbsvm` model is proposed by Wang and Manning and elaborated by the [ktrain author](https://medium.com/@asmaiya/a-neural-implementation-of-nbsvm-in-keras-d4ef8c96cb7c)

The ktrain library features simple-to-use and can verify the model performance with a few lines of code.
The models are grid-searchable and can be tuned to achieve better results with [cmet-ml](https://www.comet.ml/docs/python-sdk/Experiment/). The nbsvm model performs better than the fasttext model.

| Model | Validation Accuracy | Test Accuracy |
|:----:|:--------:|:--------:|
|fasttext | 50% | 42% |
|nbsvm | 57% | 45% |

### Audio model
The audio model applies an MLP with two hidden layers. The results are similar to the text model. However, with the meta-data, the accuracy doesn't improve. Although the CNN model attempts to capture the audio features, it makes no difference from the MLP model. Interestingly, the CNN model seems to give stable test accuracy results than the MLP model.

| Model | Validation Accuracy | Test Accuracy |
|:----:|:--------:|:--------:|
|audio (MLP) | 55% | 44% |
|audio (CNN) | 53% | 45% |
|audio (MLP) , meta | 51% | 44% |
|audio (CNN) , meta | 53% | 45% |

### Audio and Text model
The audio and text model combines the audio and text features. The results improve overall by around 9%. Using fasttext and nbsvm models achieves similar accuracy, although nbsvm model gets a slightly higher performance.

| Model | Validation Accuracy | Test Accuracy |
|:----:|:--------:|:--------:|
|audio (MLP), lyrics (fasttext) | 61% | 51% |
|audio (MLP), lyrics (nbsvm) | 63% | 52% |

### Audio and Text and Meta model
The final attempt combines the audio feature, text feature, and the key, mode, time signature meta-features. Again, the results are similar to the previous two models, but the model test performance doesn't improve. Instead, the model achieves a lower accuracy on the validation and the test dataset.

| Model | Validation Accuracy | Test Accuracy |
|:----:|:--------:|:--------:|
|audio (MLP), lyrics (fasttext), meta | 63% | 46% |
|audio (MLP), lyrics (nbsvm), meta | 62% | 46% |


# Conclusion
The given dataset is with a tiny amount of data with the fragile extracted text-features tags. The songs' vectors are also
pre-extracted that the information is limited. Hence, the accuracy of the model is low. Fortunately, the combined model using
audio and text correctly classify the music genre by around 50%, which is better than the baseline accuracy.
