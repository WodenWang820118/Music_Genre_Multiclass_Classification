# Error analysis: tables

Pre-registration: `docs/preregistration_analysis.md`. Model: C4 = C3 + M5 (train-only fit). Inputs: `outputs/analysis_inputs.npz` (sha256 `4a49ce371f5c756a…`). Generated 2026-11-27 16:00:44 +0800. Full numbers: `outputs/analysis_errors.json`.

## A2 H1 (primary): Spearman ρ between t(x) and C4 correctness, one-sided permutation test

| split | n | ρ | p (one-sided) | permutations | p < 0.05 |
|---|---|---|---|---|---|
| valid | 450 | -0.1792 | 1.0000 | 10000 | no |
| test | 428 | -0.2268 | 1.0000 | 10000 | no |

Pre-registered wording rule: **錯誤無法由相似度解釋** (the errors cannot be explained by similarity).

## A2 domain classifier (train vs split, cross-fitted)

| split | AUC | t mean | t q25 | t median | t q75 |
|---|---|---|---|---|---|
| valid | 0.8056 | 0.8516 | 0.8201 | 0.9240 | 0.9661 |
| test | 0.8298 | 0.8839 | 0.8430 | 0.9218 | 0.9587 |

Note: t(x) means/quartiles are comparable only within a split: valid and test t(x) come from different domain classifiers (amendment 2, item 2).

## A2 accuracy by t(x) quintile (Q1 = least like train, Q5 = most like train)

| split | quintile | n | t range | accuracy | bootstrap 95% CI |
|---|---|---|---|---|---|
| valid | Q1 | 90 | 0.0740–0.7664 | 0.7889 | [0.7000, 0.8667] |
| valid | Q2 | 90 | 0.7713–0.9018 | 0.7000 | [0.6000, 0.7889] |
| valid | Q3 | 90 | 0.9030–0.9430 | 0.6667 | [0.5667, 0.7556] |
| valid | Q4 | 90 | 0.9431–0.9704 | 0.5667 | [0.4667, 0.6667] |
| valid | Q5 | 90 | 0.9704–0.9949 | 0.5444 | [0.4444, 0.6444] |
| test | Q1 | 86 | 0.3675–0.8132 | 0.7326 | [0.6395, 0.8256] |
| test | Q2 | 86 | 0.8144–0.8969 | 0.6512 | [0.5465, 0.7558] |
| test | Q3 | 85 | 0.8979–0.9403 | 0.4353 | [0.3294, 0.5412] |
| test | Q4 | 86 | 0.9404–0.9656 | 0.4884 | [0.3837, 0.5930] |
| test | Q5 | 85 | 0.9658–0.9916 | 0.4471 | [0.3412, 0.5529] |

## A2 risk–coverage (risk = error rate of the kept songs; highest score kept first)

| split | ordering | 10% | 20% | 30% | 40% | 50% | 60% | 70% | 80% | 90% | 100% | AURC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| valid | t(x) | 0.4667 | 0.4556 | 0.4222 | 0.4444 | 0.4178 | 0.4074 | 0.3968 | 0.3806 | 0.3630 | 0.3467 | 0.4154 |
| valid | confidence c(x) | 0.0000 | 0.0222 | 0.0370 | 0.0611 | 0.1289 | 0.1481 | 0.2063 | 0.2472 | 0.3062 | 0.3467 | 0.1323 |
| valid | oracle |  |  |  |  |  |  |  |  |  |  | 0.0689 |
| test | t(x) | 0.5814 | 0.5465 | 0.5581 | 0.5349 | 0.5514 | 0.5409 | 0.5200 | 0.4927 | 0.4819 | 0.4486 | 0.5280 |
| test | confidence c(x) | 0.0000 | 0.0116 | 0.1240 | 0.1802 | 0.2383 | 0.3074 | 0.3467 | 0.3936 | 0.4326 | 0.4486 | 0.2280 |
| test | oracle |  |  |  |  |  |  |  |  |  |  | 0.1209 |

## A2 logistic regression (bootstrap 95% CI; same bootstrap rows for both models)

Primary (amendment 2): correct ~ z(rank t) + z(rank c). Secondary (original): correct ~ z(t) + z(c).

| split | term | primary: rank covariates, coef [95% CI] | secondary: linear covariates, coef [95% CI] |
|---|---|---|---|
| valid | intercept | 0.9681 [0.7261, 1.2464] | 0.9130 [0.6758, 1.1986] |
| valid | z_t | -0.2579 [-0.5223, -0.0010] | -0.1908 [-0.5939, 0.1085] |
| valid | z_c | 1.5051 [1.2577, 1.8279] | 1.4173 [1.1847, 1.7171] |
| test | intercept | 0.2720 [0.0586, 0.4922] | 0.2858 [0.0737, 0.5156] |
| test | z_t | -0.3048 [-0.5497, -0.0709] | -0.3643 [-0.6849, -0.0954] |
| test | z_c | 1.0142 [0.7988, 1.2745] | 0.9831 [0.7688, 1.2403] |

lbfgs iteration cap (10000) hit by any fit: no.

## A2 reference

| quantity | n | accuracy |
|---|---|---|
| C4 train OOF accuracy (not balanced) | 7678 | 0.7309 |
| test, 20% most like train by t(x) | 86 | 0.4535 |
| test, all | 428 | 0.5514 |

## A1 per-class recall

| class | C4 train OOF | C4 valid | C4 test | v1 test | C3 valid | C3 test |
|---|---|---|---|---|---|---|
| classic pop and rock | 0.5905 | 0.4182 | 0.2969 | 0.2969 | 0.4909 | 0.2812 |
| dance and electronica | 0.6548 | 0.4444 | 0.5625 | 0.5000 | 0.4667 | 0.5156 |
| folk | 0.7002 | 0.6719 | 0.6164 | 0.7397 | 0.6719 | 0.6438 |
| jazz and blues | 0.7525 | 0.5682 | 0.2500 | 0.1944 | 0.6136 | 0.2500 |
| metal | 0.9195 | 0.5909 | 0.5714 | 0.5714 | 0.5909 | 0.5476 |
| pop | 0.7534 | 0.9730 | 1.0000 | 0.9318 | 0.9730 | 1.0000 |
| punk | 0.8271 | 0.7955 | 0.5000 | 0.4750 | 0.7955 | 0.5000 |
| soul and reggae | 0.7172 | 0.6379 | 0.6000 | 0.5846 | 0.6724 | 0.6000 |
| **accuracy** | 0.7309 | 0.6533 | 0.5514 | 0.5467 | 0.6733 | 0.5444 |

## A1 C4 per-class precision / F1 / support

| class | train OOF P / F1 / n | valid P / F1 / n | test P / F1 / n |
|---|---|---|---|
| classic pop and rock | 0.7206 / 0.6491 / 1629 | 0.4423 / 0.4299 / 55 | 0.2405 / 0.2657 / 64 |
| dance and electronica | 0.5089 / 0.5727 / 478 | 0.4651 / 0.4545 / 45 | 0.6545 / 0.6050 / 64 |
| folk | 0.7585 / 0.7282 / 1601 | 0.6615 / 0.6667 / 64 | 0.6164 / 0.6164 / 73 |
| jazz and blues | 0.3918 / 0.5153 / 303 | 0.5556 / 0.5618 / 44 | 0.2368 / 0.2432 / 36 |
| metal | 0.9260 / 0.9227 / 1143 | 0.8667 / 0.7027 / 66 | 0.9600 / 0.7164 / 42 |
| pop | 0.7322 / 0.7427 / 657 | 0.8889 / 0.9290 / 74 | 0.7213 / 0.8381 / 44 |
| punk | 0.8611 / 0.8438 / 937 | 0.5469 / 0.6481 / 44 | 0.8333 / 0.6250 / 40 |
| soul and reggae | 0.6970 / 0.7069 / 930 | 0.6727 / 0.6549 / 58 | 0.5342 / 0.5652 / 65 |
| **macro F1** | 0.7102 | 0.6310 | 0.5594 |

## A1 top-5 confusion pairs (true → predicted)

| split | rank | true | predicted | count | share of true class |
|---|---|---|---|---|---|
| train_oof | 1 | classic pop and rock | folk | 217 | 0.1332 |
| train_oof | 2 | folk | classic pop and rock | 189 | 0.1181 |
| train_oof | 3 | classic pop and rock | jazz and blues | 132 | 0.0810 |
| train_oof | 4 | folk | jazz and blues | 129 | 0.0806 |
| train_oof | 5 | classic pop and rock | soul and reggae | 128 | 0.0786 |
| valid | 1 | metal | punk | 21 | 0.3182 |
| valid | 2 | folk | classic pop and rock | 17 | 0.2656 |
| valid | 3 | soul and reggae | dance and electronica | 14 | 0.2414 |
| valid | 4 | classic pop and rock | soul and reggae | 13 | 0.2364 |
| valid | 5 | classic pop and rock | jazz and blues | 11 | 0.2000 |
| test | 1 | folk | classic pop and rock | 23 | 0.3151 |
| test | 2 | jazz and blues | classic pop and rock | 17 | 0.4722 |
| test | 3 | classic pop and rock | folk | 14 | 0.2188 |
| test | 4 | classic pop and rock | pop | 11 | 0.1719 |
| test | 5 | dance and electronica | jazz and blues | 10 | 0.1562 |

## A1 C4 confusion matrix, valid (rows true, columns predicted; counts)

| true \ pred | classic | dance | folk | jazz | metal | pop | punk | soul |
|---|---|---|---|---|---|---|---|---|
| classic | 23 | 1 | 7 | 11 | 0 | 0 | 0 | 13 |
| dance | 3 | 20 | 6 | 3 | 2 | 5 | 4 | 2 |
| folk | 17 | 1 | 43 | 1 | 1 | 0 | 0 | 1 |
| jazz | 1 | 3 | 8 | 25 | 2 | 1 | 2 | 2 |
| metal | 0 | 4 | 0 | 0 | 39 | 2 | 21 | 0 |
| pop | 1 | 0 | 0 | 0 | 0 | 72 | 1 | 0 |
| punk | 3 | 0 | 1 | 4 | 0 | 1 | 35 | 0 |
| soul | 4 | 14 | 0 | 1 | 1 | 0 | 1 | 37 |

## A1 C4 confusion matrix, test (rows true, columns predicted; counts)

| true \ pred | classic | dance | folk | jazz | metal | pop | punk | soul |
|---|---|---|---|---|---|---|---|---|
| classic | 19 | 4 | 14 | 8 | 0 | 11 | 1 | 7 |
| dance | 1 | 36 | 9 | 10 | 0 | 2 | 0 | 6 |
| folk | 23 | 1 | 45 | 4 | 0 | 0 | 0 | 0 |
| jazz | 17 | 1 | 1 | 9 | 0 | 1 | 0 | 7 |
| metal | 6 | 2 | 0 | 2 | 24 | 1 | 3 | 4 |
| pop | 0 | 0 | 0 | 0 | 0 | 44 | 0 | 0 |
| punk | 6 | 2 | 0 | 0 | 1 | 1 | 20 | 10 |
| soul | 7 | 9 | 4 | 5 | 0 | 1 | 0 | 39 |

## A3 class-prior reweighting of C4 train OOF recall

| split | train OOF accuracy | expected at split's class prior | actual | prior part | beyond-prior part |
|---|---|---|---|---|---|
| valid | 0.7309 | 0.7429 | 0.6533 | 0.0120 | -0.0896 |
| test | 0.7309 | 0.7228 | 0.5514 | -0.0081 | -0.1714 |

## A4 test: t(x) by true class, and recall in the lower / upper half of t(x)

| class | n | t mean | t q25 | t median | t q75 | n lower | n upper | recall lower | recall upper |
|---|---|---|---|---|---|---|---|---|---|
| classic pop and rock | 64 | 0.9265 | 0.9023 | 0.9452 | 0.9648 | 20 | 44 | 0.2000 | 0.3409 |
| dance and electronica | 64 | 0.8849 | 0.8460 | 0.9066 | 0.9629 | 34 | 30 | 0.6176 | 0.5000 |
| folk | 73 | 0.8665 | 0.7969 | 0.8890 | 0.9472 | 46 | 27 | 0.6304 | 0.5926 |
| jazz and blues | 36 | 0.9256 | 0.8960 | 0.9347 | 0.9635 | 14 | 22 | 0.2857 | 0.2273 |
| metal | 42 | 0.8965 | 0.8851 | 0.9442 | 0.9693 | 14 | 28 | 0.7143 | 0.5000 |
| pop | 44 | 0.8317 | 0.7883 | 0.8673 | 0.9217 | 33 | 11 | 1.0000 | 1.0000 |
| punk | 40 | 0.9130 | 0.9050 | 0.9336 | 0.9609 | 16 | 24 | 0.7500 | 0.3333 |
| soul and reggae | 65 | 0.8471 | 0.7586 | 0.9015 | 0.9614 | 37 | 28 | 0.7297 | 0.4286 |
| **all** | 428 |  |  |  |  | 214 | 214 | 0.6542 | 0.4486 |

## A5 jazz and blues

| quantity | value |
|---|---|
| train OOF n / recall | 303 / 0.7525 |
| test n / recall | 36 / 0.2500 |
| test accuracy | 0.5514 |
| upper-bound test accuracy gain (recall at train OOF level) | 0.0423 |
| upper-bound test accuracy | 0.5937 |

| true jazz predicted as | test count | test share | train OOF count | train OOF share |
|---|---|---|---|---|
| classic pop and rock | 17 | 0.4722 | 19 | 0.0627 |
| dance and electronica | 1 | 0.0278 | 8 | 0.0264 |
| folk | 1 | 0.0278 | 27 | 0.0891 |
| metal | 0 | 0.0000 | 2 | 0.0066 |
| pop | 1 | 0.0278 | 4 | 0.0132 |
| punk | 0 | 0.0000 | 1 | 0.0033 |
| soul and reggae | 7 | 0.1944 | 14 | 0.0462 |

