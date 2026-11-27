# Round 5 diagnostics (A): why the valid-fitted readout does not transfer

Pre-registration `docs/preregistration_round5_diag.md` (sha256 `fe492b7ce35f4751…`); script `round5_diag.py` (sha256 `e9a5b8b92c978931…`); data: real. Finished 2026-11-27 19:23:55 +0800. Full numbers: `outputs/round5_diag_results.json`.

Disclosure: the round-5 diagnostics fit diagnostic readouts on the test labels (A1 target = test, A4); they are not model scores and are not carried forward (to be added to the disclosure list in docs/report.md).

Readouts scored on held-out rows of a target-internal CV: R0 = reference readout; R1 = R0 + intercept shift fitted on the target training rows (class prior only); R2 = readout fitted on the target training rows + the same intercept shift; R2raw = R2 without the shift. Δprior = acc(R1) − acc(R0); Δmap = acc(R2) − acc(R1); row-bootstrap 95% CIs (models not refitted). Flagged = the CI of Δmap is above 0.

## A1 readout decomposition (reference = all train OOF rows)

| target | n | acc R0 | acc R1 | acc R2 | acc R2raw | Δprior [95% CI] | Δmap [95% CI] | flagged | conclusion |
|---|---|---|---|---|---|---|---|---|---|
| valid | 450 | 0.6533 | 0.7093 | 0.8160 | 0.8129 | +0.0560 [+0.0316, +0.0813] | +0.1067 [+0.0680, +0.1453] | yes | 目標的最佳 readout 與 train 的不同，而且不能由類別先驗解釋（只代表在表示 z 上 P(y|z) 不同；無法區分標籤條件偏移與「共變量偏移＋z 遺失資訊」） |
| test | 428 | 0.5514 | 0.5654 | 0.7425 | 0.7416 | +0.0140 [-0.0089, +0.0374] | +0.1771 [+0.1318, +0.2238] | yes | 目標的最佳 readout 與 train 的不同，而且不能由類別先驗解釋（只代表在表示 z 上 P(y|z) 不同；無法區分標籤條件偏移與「共變量偏移＋z 遺失資訊」） |

Placebo targets (450 random train rows each, reference = the other train rows): 20 of 20 computed, **0 flagged** (unreliable from 3); Δmap mean -0.0288, range [-0.0653, 0.0018]; Δprior mean 0.0148.

Guards vs round 5 B: R0_valid_per_repeat_correct_equals_round5_w0: yes; R2raw_valid_per_repeat_correct_equals_round5_winf: yes; R0_test_accuracy_equals_round5_w0: yes.

## A2 audio clusters of train as targets (reference = train rows outside the cluster)

| cluster | size | acc R0 | acc R1 | acc R2 | Δprior [95% CI] | Δmap [95% CI] | flagged |
|---|---|---|---|---|---|---|---|
| 0 | 804 | — | — | — | — | — | skipped: a genre has 8 rows (< 10) among the drawn rows |
| 1 | 700 | — | — | — | — | — | skipped: a genre has 1 rows (< 10) among the drawn rows |
| 2 | 901 | 0.7356 | 0.7324 | 0.7373 | -0.0031 [-0.0276, +0.0213] | +0.0049 [-0.0218, +0.0311] | no |
| 3 | 1007 | 0.6667 | 0.6938 | 0.6880 | +0.0271 [-0.0022, +0.0573] | -0.0058 [-0.0356, +0.0236] | no |
| 4 | 697 | — | — | — | — | — | skipped: a genre has 5 rows (< 10) among the drawn rows |
| 5 | 673 | — | — | — | — | — | skipped: a genre has 1 rows (< 10) among the drawn rows |
| 6 | 954 | — | — | — | — | — | skipped: a genre has 3 rows (< 10) among the drawn rows |
| 7 | 972 | — | — | — | — | — | skipped: a genre has 0 rows (< 10) among the drawn rows |
| 8 | 960 | — | — | — | — | — | skipped: a genre has 7 rows (< 10) among the drawn rows |
| 9 | 10 | — | — | — | — | — | skipped: only 10 rows (< 450) |

Computed 2 of 10 clusters, 0 flagged; largest Δmap 0.0049. Δmap of the real targets larger than every cluster's: valid yes, test yes. Limitation: the base models saw songs of the same cluster in training, so this simulates a shift at the readout level only: milder than a genuinely new domain.

## A3 target-internal CV with whole audio clusters held out

| target | acc R0 | acc R1 | acc R2 | Δmap [95% CI] | flagged | interpretation |
|---|---|---|---|---|---|---|
| valid | 0.6533 | 0.7027 | 0.7862 | +0.0836 [+0.0453, +0.1222] | yes | 目標自己的對應可推廣到同一 split 內未見過的聲音群 |
| test | 0.5514 | 0.5421 | 0.6738 | +0.1318 [+0.0879, +0.1757] | yes | 目標自己的對應可推廣到同一 split 內未見過的聲音群 |

Limitation: the data has no artist column: audio clusters are only a proxy for neighbour dependence.

## A4 transfer between the splits (rows = fitted on, columns = evaluated on; accuracy)

| fitted on | train | valid | test |
|---|---|---|---|
| train | 0.7309 | 0.6533 | 0.5514 |
| valid | n/a | 0.8129 | 0.5304 |
| test | n/a | 0.6111 | 0.7416 |

Note: rows = fitted on, columns = evaluated on; train -> train is C4's nested-CV OOF accuracy, valid -> valid and test -> test are the target-internal CV of R2raw (A1); the other cells are single fits scored on the whole evaluation split.

valid → test: accuracy 0.5304, 95% CI [0.4836, 0.5771]; McNemar vs R0 (C4): C4-only correct 45, readout-only correct 36, exact p = 0.3742.
test → valid: accuracy 0.6111, 95% CI [0.5667, 0.6556]; McNemar vs R0 (C4): C4-only correct 68, readout-only correct 49, exact p = 0.0957.

Guard: {'checked': True, 'valid_to_test_identical_to_round5_pred_winf': True}.

## A5 confound check: correct ~ z(rank t) + z(rank c) + z(rank d) (bootstrap 95% CI)

| split | term | coef | 95% CI |
|---|---|---|---|
| valid | intercept | 0.9967 | [0.7565, 1.2896] |
| valid | z_rank_t | -0.2477 | [-0.5179, 0.0150] |
| valid | z_rank_c | 1.5932 | [1.3403, 1.9382] |
| valid | z_rank_d | 0.3178 | [0.0643, 0.5998] |
| test | intercept | 0.2735 | [0.0618, 0.4967] |
| test | z_rank_t | -0.2838 | [-0.5340, -0.0441] |
| test | z_rank_c | 0.9866 | [0.7703, 1.2566] |
| test | z_rank_d | -0.1488 | [-0.3815, 0.0801] |

| split | t coefficient negative with CI excluding 0 | interpretation | Spearman(t, d) | Spearman(c, d) |
|---|---|---|---|---|
| valid | no | 反向關係可能來自落在曲風重疊的密集區域 | -0.0509 | -0.1756 |
| test | yes | 反向關係無法由 train 的局部難度解釋 | +0.1961 | -0.2684 |

Reference, train OOF (n = 7678, C4 OOF accuracy 0.7309): correct ~ z(rank d): coef -0.6184 (point estimate). analysis_errors' logistic recomputed from its per-song values: max |diff| valid 0.0e+00, test 0.0e+00. lbfgs iteration cap hit: no.

