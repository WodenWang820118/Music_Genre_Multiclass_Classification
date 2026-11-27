# Round 5 diagnostics: post-hoc robustness checks F1–F4

Added after the independent review (`docs/preregistration_round5_diag.md`, amendment 2); descriptive, **not part of the original registration**. Script `round5_diag_followup.py`. Finished 2026-11-27 21:50:36 +0800.

R1T = T × (train readout's logits) + intercept shift; R0s = train readout fitted on 360 train rows + intercept shift; other readouts as in the diagnostics. CIs are row-bootstrap CIs widened by 1.28; a difference holds if its widened lower end is above 0.

| target | check | difference [widened 95% CI] |
|---|---|---|
| valid | F1 near-duplicate groups held out: R2 − R1 | +0.0760 [+0.0265, +0.1255] |
| valid | F2 same number of models: R2 − R1 | +0.1040 [+0.0556, +0.1535] |
| valid | F3 temperature + prior: R2 − R1T | +0.1071 [+0.0576, +0.1572] |
| valid | F4 360-row train readout: R2 − R0s | +0.1253 [+0.0855, +0.1669] |
| test | F1 near-duplicate groups held out: R2 − R1 | +0.0794 [+0.0166, +0.1422] |
| test | F2 same number of models: R2 − R1 | +0.1846 [+0.1265, +0.2426] |
| test | F3 temperature + prior: R2 − R1T | +0.1766 [+0.1186, +0.2359] |
| test | F4 360-row train readout: R2 − R0s | +0.1729 [+0.1233, +0.2237] |

| target | setting | R0 | R1 | R1T | R0s | R2 | R2raw |
|---|---|---|---|---|---|---|---|
| valid | A1 setting | 0.6533 | 0.7093 | 0.7089 | 0.6907 | 0.8160 | 0.8129 |
| valid | F1 | 0.6533 | 0.6960 | 0.6964 | 0.6756 | 0.7720 | 0.7760 |
| valid | F2 | 0.6733 | 0.7107 | 0.7116 | 0.6951 | 0.8147 | 0.8116 |
| test | A1 setting | 0.5514 | 0.5654 | 0.5659 | 0.5696 | 0.7425 | 0.7416 |
| test | F1 | 0.5514 | 0.5271 | 0.5224 | 0.5318 | 0.6065 | 0.6136 |
| test | F2 | 0.5350 | 0.5598 | 0.5631 | 0.5673 | 0.7444 | 0.7388 |

valid: 27 rows in 15 lyric near-duplicate pairs; groups per repeat after merging [17, 17, 19, 17, 18], largest [96, 106, 68, 101, 69]; fitted temperature mean 0.969; all four checks hold: yes.

test: 25 rows in 14 lyric near-duplicate pairs; groups per repeat after merging [17, 17, 17, 17, 17], largest [89, 96, 85, 61, 79]; fitted temperature mean 0.616; all four checks hold: yes.

