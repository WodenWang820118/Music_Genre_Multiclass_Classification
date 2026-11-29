# Round 5: stacker-level domain calibration (B) and shift diagnostics (A)

Pre-registration `docs/preregistration_round5.md` (sha256 `d047f630143408d6…`); script `round5.py` (sha256 `8a903eda5411b292…`); data: real. Final finished 2026-11-27 18:52:58 +0800. Full numbers: `outputs/round5_results.json`.

Disclosure: round 5 trains the stacker on the valid labels; from here on valid is not a clean held-out set for any method (to be added to the disclosure list in docs/report.md).

## B: C4 reproduction with w = 0 (train-only stacker)

| split | max abs diff vs recorded probabilities (checked before any label of the split) | argmax identical | metrics | match |
|---|---|---|---|---|
| valid | 0.00e+00 | yes | accuracy 0.6533 (recorded 0.6533) | yes |
| test | 0.00e+00 | yes | accuracy 0.5514 (recorded 0.5514); macro_f1 0.5594 (recorded 0.5594); ci95 [0.5047, 0.5981] (recorded [0.5047, 0.5981]) | yes |

## B: selection by valid-internal CV (RepeatedStratifiedKFold(5, 5, random_state=7) on the 450 valid rows; pooled accuracy per repeat)

| candidate | r1 | r2 | r3 | r4 | r5 | mean | repeats > w=0 | passes |
|---|---|---|---|---|---|---|---|---|
| w = 0 | 0.6533 | 0.6533 | 0.6533 | 0.6533 | 0.6533 | 0.6533 | — | control |
| w = 1 | 0.6933 | 0.7022 | 0.6956 | 0.7000 | 0.6933 | 0.6969 | 5/5 | yes |
| w = 4 | 0.7333 | 0.7378 | 0.7356 | 0.7222 | 0.7378 | 0.7333 | 5/5 | yes |
| w = 21 | 0.7822 | 0.7911 | 0.7800 | 0.7778 | 0.7844 | 0.7831 | 5/5 | yes |
| w = inf | 0.8156 | 0.8089 | 0.8067 | 0.8111 | 0.8222 | 0.8129 | 5/5 | yes |

Rule: a candidate passes if its mean pooled valid-CV accuracy over the 5 repeats is higher than w=0's AND it is higher in at least 4 of the 5 repeats; among passing candidates the highest mean is selected (ties -> the smaller w); none passes -> keep C4. Compared as integer counts of correct songs: every repeat scores each valid row exactly once, so mean accuracy = total correct / (5 * n_valid).

Decision: **採用 w = inf** (adopt w = inf); re-derived in `final` from the stored per-repeat counts: identical.

Design note: final 中 w = 21 時 valid 的總權重（9450）大於 train（7678），與 CV 中（valid 訓練部分 360 列 × 21 ≈ 7560）約略相等的設計略有不同；5 個 repeat 重切同一組 450 列，彼此相關，證據力有限。 (in final, w = 21 gives the valid rows a total weight of 9450, more than train's 7678, while in the CV (360 valid training rows x 21 = 7560) the two were about equal; the 5 repeats re-split the same 450 rows, so they are correlated and the evidence is limited.) w = inf: valid rows only in both the CV folds and final.

Diagnostic: valid rows with weight 0 vs the train-only fit (repeat 1, fold 1): max |Δp| = 2.58e-03, argmax identical: no. Stacker hit max_iter in the CV: no.

## B: per-class recall on the valid-internal CV, w = inf vs w = 0 (selected; mean of the 5 repeats)

| class | n | w = 0 | w = inf | change |
|---|---|---|---|---|
| classic pop and rock | 55 | 0.4182 | 0.6836 | +0.2655 |
| dance and electronica | 45 | 0.4444 | 0.5467 | +0.1022 |
| folk | 64 | 0.6719 | 0.7812 | +0.1094 |
| jazz and blues | 44 | 0.5682 | 0.7409 | +0.1727 |
| metal | 66 | 0.5909 | 0.9424 | +0.3515 |
| pop | 74 | 0.9730 | 0.9865 | +0.0135 |
| punk | 44 | 0.7955 | 0.8545 | +0.0591 |
| soul and reggae | 58 | 0.6379 | 0.8310 | +0.1931 |

## B: test (scored once)

| model | n | test accuracy | macro-F1 | bootstrap 95% CI |
|---|---|---|---|---|
| w = 0 (C4, train-only stacker) | 428 | 0.5514 | 0.5594 | [0.5047, 0.5981] |
| w = inf (train OOF + all valid rows) | 428 | 0.5304 | 0.5132 | [0.4836, 0.5771] |

McNemar vs C4 train-only: C4-only correct 45, w = inf-only correct 36, exact p = 0.3742.

McNemar vs C4 train+valid refit: not available. outputs/explore4_results_Sstar+qemb.json stores only aggregate refit numbers and explore4 `final` writes no per-song predictions; the test_predictions*.csv files in outputs/ are v1 (train.py) and the round-2 train+valid refit (explore.py), not C4. McNemar is reported vs C4 train-only only.

## A: pending (amendment 3: moved to `round5_diag.py`, `docs/preregistration_round5_diag.md`)

