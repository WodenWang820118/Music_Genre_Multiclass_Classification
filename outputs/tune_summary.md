# Hyper-parameter tuning of C4 (final step)

Pre-registration `docs/preregistration_tuning.md` (sha256 `10386086a87c89ea…`); script `tune.py`. Finished 2026-11-27 22:49:02 +0800. Full numbers: `outputs/tune_search.json`, `outputs/tune_selection.json`, `outputs/tune_results.json`.

## Step 1: search on repeat 0 (objective = repeat-0 stack balanced accuracy with the member swapped)

| member | min | median | max | winner | winner single OOF | above C4 (candidate) | winner hyper-parameters |
|---|---|---|---|---|---|---|---|
| xgb_audio | 0.7202 | 0.7262 | 0.7290 | t12 | 0.6169 | yes | {"max_depth": 8, "learning_rate": 0.03, "subsample": 0.8702556891398492, "colsample_bytree": 0.6463065026977195, "min_child_weight": 8.0, "reg_lambda": 2.0, "reg_alpha": 1.0} |
| xgb_stack | 0.7239 | 0.7256 | 0.7277 | t04 | 0.6650 | yes | {"max_depth": 4, "learning_rate": 0.03, "subsample": 0.8865430655752549, "colsample_bytree": 0.8454468436350366, "min_child_weight": 3.0, "reg_lambda": 0.5, "reg_alpha": 1.0} |
| mlp | 0.7245 | 0.7266 | 0.7291 | t04 | 0.6770 | yes | {"lr": 0.0005, "wd": 0.01, "h1": 1024, "h2": 512, "p": 0.5, "p_in": 0.4, "bs": 256} |
| tabm | 0.7207 | 0.7269 | 0.7343 | t03 | 0.7072 | yes | {"lr": 0.002, "wd": 0.0003, "bs": 128} |
| moe | 0.7203 | 0.7237 | 0.7308 | t09 | 0.7111 | yes | {"n_experts": 6, "h1": 384, "h2": 192, "lr": 0.001, "wd": 0.001, "bs": 128} |

C4 on the search repeat: 0.7268. 16 configurations per member. The search repeat is the first of the 5 repeats (column r1 below; called repeat 0 in the code and registration).

All configurations:

| member | trial | objective | single OOF bal-acc | hyper-parameters |
|---|---|---|---|---|
| xgb_audio | t00 | 0.7279 | 0.6042 | {"max_depth": 8, "learning_rate": 0.02, "subsample": 0.8559652662860617, "colsample_bytree": 0.5803610406860911, "min_child_weight": 1.0, "reg_lambda": 1.0, "reg_alpha": 0.5} |
| xgb_audio | t01 | 0.7264 | 0.6178 | {"max_depth": 5, "learning_rate": 0.05, "subsample": 0.9620575346708695, "colsample_bytree": 0.4064119150938292, "min_child_weight": 5.0, "reg_lambda": 10.0, "reg_alpha": 0.5} |
| xgb_audio | t02 | 0.7202 | 0.6120 | {"max_depth": 3, "learning_rate": 0.02, "subsample": 0.9867848800649562, "colsample_bytree": 0.8519100963223669, "min_child_weight": 2.0, "reg_lambda": 5.0, "reg_alpha": 0.5} |
| xgb_audio | t03 | 0.7247 | 0.6086 | {"max_depth": 7, "learning_rate": 0.02, "subsample": 0.930358103350228, "colsample_bytree": 0.569028327240062, "min_child_weight": 3.0, "reg_lambda": 2.0, "reg_alpha": 0.1} |
| xgb_audio | t04 | 0.7237 | 0.6186 | {"max_depth": 3, "learning_rate": 0.02, "subsample": 0.6905332227373614, "colsample_bytree": 0.615490106007149, "min_child_weight": 1.0, "reg_lambda": 2.0, "reg_alpha": 0.1} |
| xgb_audio | t05 | 0.7277 | 0.6016 | {"max_depth": 6, "learning_rate": 0.05, "subsample": 0.7790807606154884, "colsample_bytree": 0.5191084806794348, "min_child_weight": 1.0, "reg_lambda": 0.5, "reg_alpha": 0.0} |
| xgb_audio | t06 | 0.7276 | 0.6233 | {"max_depth": 5, "learning_rate": 0.03, "subsample": 0.7741252623802578, "colsample_bytree": 0.4799949022470899, "min_child_weight": 8.0, "reg_lambda": 1.0, "reg_alpha": 1.0} |
| xgb_audio | t07 | 0.7282 | 0.6170 | {"max_depth": 8, "learning_rate": 0.05, "subsample": 0.8426838706739916, "colsample_bytree": 0.5070603472003753, "min_child_weight": 5.0, "reg_lambda": 2.0, "reg_alpha": 1.0} |
| xgb_audio | t08 | 0.7255 | 0.6028 | {"max_depth": 7, "learning_rate": 0.03, "subsample": 0.7731050958479808, "colsample_bytree": 0.8402697594025332, "min_child_weight": 1.0, "reg_lambda": 1.0, "reg_alpha": 0.1} |
| xgb_audio | t09 | 0.7278 | 0.6092 | {"max_depth": 7, "learning_rate": 0.03, "subsample": 0.70462121852472, "colsample_bytree": 0.7205045337005134, "min_child_weight": 2.0, "reg_lambda": 2.0, "reg_alpha": 0.0} |
| xgb_audio | t10 | 0.7287 | 0.6118 | {"max_depth": 6, "learning_rate": 0.03, "subsample": 0.8320113812082225, "colsample_bytree": 0.41334381885267507, "min_child_weight": 1.0, "reg_lambda": 5.0, "reg_alpha": 1.0} |
| xgb_audio | t11 | 0.7254 | 0.6221 | {"max_depth": 6, "learning_rate": 0.03, "subsample": 0.748857726718732, "colsample_bytree": 0.5521159559523803, "min_child_weight": 5.0, "reg_lambda": 5.0, "reg_alpha": 0.1} |
| xgb_audio | t12 | 0.7290 | 0.6169 | {"max_depth": 8, "learning_rate": 0.03, "subsample": 0.8702556891398492, "colsample_bytree": 0.6463065026977195, "min_child_weight": 8.0, "reg_lambda": 2.0, "reg_alpha": 1.0} |
| xgb_audio | t13 | 0.7224 | 0.6187 | {"max_depth": 3, "learning_rate": 0.02, "subsample": 0.8077536884577342, "colsample_bytree": 0.495926798286762, "min_child_weight": 5.0, "reg_lambda": 5.0, "reg_alpha": 0.1} |
| xgb_audio | t14 | 0.7260 | 0.6113 | {"max_depth": 4, "learning_rate": 0.02, "subsample": 0.9618816290213411, "colsample_bytree": 0.8938417005507022, "min_child_weight": 2.0, "reg_lambda": 0.5, "reg_alpha": 0.1} |
| xgb_audio | t15 | 0.7237 | 0.6206 | {"max_depth": 5, "learning_rate": 0.05, "subsample": 0.725695252487153, "colsample_bytree": 0.6402298550186694, "min_child_weight": 5.0, "reg_lambda": 5.0, "reg_alpha": 0.1} |
| xgb_stack | t00 | 0.7250 | 0.6664 | {"max_depth": 6, "learning_rate": 0.02, "subsample": 0.7543530203540338, "colsample_bytree": 0.34951236936518204, "min_child_weight": 3.0, "reg_lambda": 2.0, "reg_alpha": 1.0} |
| xgb_stack | t01 | 0.7252 | 0.6647 | {"max_depth": 5, "learning_rate": 0.05, "subsample": 0.7191153948801979, "colsample_bytree": 0.6727588143373199, "min_child_weight": 5.0, "reg_lambda": 2.0, "reg_alpha": 0.5} |
| xgb_stack | t02 | 0.7263 | 0.6705 | {"max_depth": 3, "learning_rate": 0.02, "subsample": 0.6035762736326125, "colsample_bytree": 0.5293682840947117, "min_child_weight": 5.0, "reg_lambda": 10.0, "reg_alpha": 0.5} |
| xgb_stack | t03 | 0.7250 | 0.6697 | {"max_depth": 3, "learning_rate": 0.05, "subsample": 0.8980822624522198, "colsample_bytree": 0.7341322324288699, "min_child_weight": 8.0, "reg_lambda": 2.0, "reg_alpha": 0.0} |
| xgb_stack | t04 | 0.7277 | 0.6650 | {"max_depth": 4, "learning_rate": 0.03, "subsample": 0.8865430655752549, "colsample_bytree": 0.8454468436350366, "min_child_weight": 3.0, "reg_lambda": 0.5, "reg_alpha": 1.0} |
| xgb_stack | t05 | 0.7255 | 0.6710 | {"max_depth": 3, "learning_rate": 0.02, "subsample": 0.918439302530084, "colsample_bytree": 0.5153124694035771, "min_child_weight": 8.0, "reg_lambda": 5.0, "reg_alpha": 0.0} |
| xgb_stack | t06 | 0.7264 | 0.6632 | {"max_depth": 7, "learning_rate": 0.03, "subsample": 0.9688210008503697, "colsample_bytree": 0.4253614602010636, "min_child_weight": 5.0, "reg_lambda": 5.0, "reg_alpha": 0.0} |
| xgb_stack | t07 | 0.7239 | 0.6668 | {"max_depth": 4, "learning_rate": 0.02, "subsample": 0.6558990218964641, "colsample_bytree": 0.8948199263251608, "min_child_weight": 5.0, "reg_lambda": 10.0, "reg_alpha": 0.0} |
| xgb_stack | t08 | 0.7256 | 0.6690 | {"max_depth": 4, "learning_rate": 0.03, "subsample": 0.8564652302345441, "colsample_bytree": 0.672727556294596, "min_child_weight": 1.0, "reg_lambda": 0.5, "reg_alpha": 0.5} |
| xgb_stack | t09 | 0.7252 | 0.6715 | {"max_depth": 3, "learning_rate": 0.03, "subsample": 0.688081994455047, "colsample_bytree": 0.7422698375261576, "min_child_weight": 2.0, "reg_lambda": 1.0, "reg_alpha": 0.1} |
| xgb_stack | t10 | 0.7260 | 0.6663 | {"max_depth": 4, "learning_rate": 0.05, "subsample": 0.9892368412680984, "colsample_bytree": 0.7152783124943758, "min_child_weight": 8.0, "reg_lambda": 1.0, "reg_alpha": 0.1} |
| xgb_stack | t11 | 0.7275 | 0.6650 | {"max_depth": 7, "learning_rate": 0.02, "subsample": 0.7884846087333367, "colsample_bytree": 0.6454612873142058, "min_child_weight": 8.0, "reg_lambda": 10.0, "reg_alpha": 0.1} |
| xgb_stack | t12 | 0.7243 | 0.6684 | {"max_depth": 4, "learning_rate": 0.05, "subsample": 0.6820169941238994, "colsample_bytree": 0.735689955010142, "min_child_weight": 3.0, "reg_lambda": 10.0, "reg_alpha": 0.1} |
| xgb_stack | t13 | 0.7267 | 0.6554 | {"max_depth": 7, "learning_rate": 0.05, "subsample": 0.6624027643115257, "colsample_bytree": 0.8326514072143663, "min_child_weight": 1.0, "reg_lambda": 5.0, "reg_alpha": 0.5} |
| xgb_stack | t14 | 0.7257 | 0.6696 | {"max_depth": 3, "learning_rate": 0.02, "subsample": 0.9420206823651861, "colsample_bytree": 0.6410826088586219, "min_child_weight": 8.0, "reg_lambda": 2.0, "reg_alpha": 1.0} |
| xgb_stack | t15 | 0.7262 | 0.6561 | {"max_depth": 7, "learning_rate": 0.03, "subsample": 0.8996317403187466, "colsample_bytree": 0.48996816793826725, "min_child_weight": 3.0, "reg_lambda": 1.0, "reg_alpha": 0.0} |
| mlp | t00 | 0.7270 | 0.6855 | {"lr": 0.001, "wd": 0.0001, "h1": 512, "h2": 256, "p": 0.5, "p_in": 0.1, "bs": 512} |
| mlp | t01 | 0.7279 | 0.6977 | {"lr": 0.001, "wd": 0.01, "h1": 1024, "h2": 512, "p": 0.6, "p_in": 0.1, "bs": 256} |
| mlp | t02 | 0.7249 | 0.6768 | {"lr": 0.001, "wd": 0.01, "h1": 512, "h2": 256, "p": 0.4, "p_in": 0.4, "bs": 256} |
| mlp | t03 | 0.7279 | 0.6785 | {"lr": 0.0005, "wd": 1e-05, "h1": 512, "h2": 256, "p": 0.3, "p_in": 0.4, "bs": 128} |
| mlp | t04 | 0.7291 | 0.6770 | {"lr": 0.0005, "wd": 0.01, "h1": 1024, "h2": 512, "p": 0.5, "p_in": 0.4, "bs": 256} |
| mlp | t05 | 0.7251 | 0.6866 | {"lr": 0.002, "wd": 1e-05, "h1": 512, "h2": 256, "p": 0.4, "p_in": 0.4, "bs": 128} |
| mlp | t06 | 0.7282 | 0.6813 | {"lr": 0.001, "wd": 1e-05, "h1": 1024, "h2": 512, "p": 0.6, "p_in": 0.4, "bs": 128} |
| mlp | t07 | 0.7270 | 0.6813 | {"lr": 0.0005, "wd": 1e-05, "h1": 1024, "h2": 512, "p": 0.4, "p_in": 0.4, "bs": 128} |
| mlp | t08 | 0.7266 | 0.6860 | {"lr": 0.002, "wd": 0.0001, "h1": 1024, "h2": 512, "p": 0.3, "p_in": 0.25, "bs": 512} |
| mlp | t09 | 0.7257 | 0.6754 | {"lr": 0.001, "wd": 0.0001, "h1": 256, "h2": 128, "p": 0.4, "p_in": 0.25, "bs": 256} |
| mlp | t10 | 0.7245 | 0.6780 | {"lr": 0.0005, "wd": 1e-05, "h1": 256, "h2": 128, "p": 0.5, "p_in": 0.25, "bs": 128} |
| mlp | t11 | 0.7266 | 0.6838 | {"lr": 0.001, "wd": 0.01, "h1": 256, "h2": 128, "p": 0.3, "p_in": 0.25, "bs": 128} |
| mlp | t12 | 0.7270 | 0.6943 | {"lr": 0.0005, "wd": 0.01, "h1": 1024, "h2": 512, "p": 0.3, "p_in": 0.1, "bs": 128} |
| mlp | t13 | 0.7266 | 0.6834 | {"lr": 0.001, "wd": 0.001, "h1": 256, "h2": 128, "p": 0.3, "p_in": 0.25, "bs": 128} |
| mlp | t14 | 0.7258 | 0.6869 | {"lr": 0.0005, "wd": 1e-05, "h1": 1024, "h2": 512, "p": 0.5, "p_in": 0.25, "bs": 512} |
| mlp | t15 | 0.7261 | 0.6863 | {"lr": 0.002, "wd": 1e-05, "h1": 256, "h2": 128, "p": 0.5, "p_in": 0.1, "bs": 256} |
| tabm | t00 | 0.7231 | 0.7033 | {"lr": 0.001, "wd": 0.001, "bs": 128} |
| tabm | t01 | 0.7227 | 0.7017 | {"lr": 0.0005, "wd": 0.0, "bs": 256} |
| tabm | t02 | 0.7256 | 0.7022 | {"lr": 0.0005, "wd": 0.001, "bs": 128} |
| tabm | t03 | 0.7343 | 0.7072 | {"lr": 0.002, "wd": 0.0003, "bs": 128} |
| tabm | t04 | 0.7282 | 0.7001 | {"lr": 0.002, "wd": 0.0001, "bs": 128} |
| tabm | t05 | 0.7248 | 0.6988 | {"lr": 0.001, "wd": 0.0001, "bs": 256} |
| tabm | t06 | 0.7326 | 0.6997 | {"lr": 0.005, "wd": 0.0001, "bs": 128} |
| tabm | t07 | 0.7213 | 0.6954 | {"lr": 0.0005, "wd": 0.001, "bs": 512} |
| tabm | t08 | 0.7299 | 0.7028 | {"lr": 0.005, "wd": 0.0001, "bs": 256} |
| tabm | t09 | 0.7230 | 0.7039 | {"lr": 0.0005, "wd": 1e-05, "bs": 128} |
| tabm | t10 | 0.7283 | 0.7033 | {"lr": 0.003, "wd": 0.0, "bs": 512} |
| tabm | t11 | 0.7286 | 0.7052 | {"lr": 0.003, "wd": 0.001, "bs": 512} |
| tabm | t12 | 0.7286 | 0.7052 | {"lr": 0.003, "wd": 0.001, "bs": 512} |
| tabm | t13 | 0.7244 | 0.7002 | {"lr": 0.001, "wd": 0.01, "bs": 128} |
| tabm | t14 | 0.7207 | 0.6944 | {"lr": 0.0005, "wd": 0.0, "bs": 512} |
| tabm | t15 | 0.7288 | 0.7012 | {"lr": 0.002, "wd": 0.01, "bs": 128} |
| moe | t00 | 0.7218 | 0.6909 | {"n_experts": 2, "h1": 256, "h2": 128, "lr": 0.0005, "wd": 0.01, "bs": 128} |
| moe | t01 | 0.7278 | 0.7065 | {"n_experts": 6, "h1": 256, "h2": 128, "lr": 0.001, "wd": 0.0001, "bs": 128} |
| moe | t02 | 0.7232 | 0.6993 | {"n_experts": 6, "h1": 256, "h2": 128, "lr": 0.0005, "wd": 1e-05, "bs": 128} |
| moe | t03 | 0.7236 | 0.6823 | {"n_experts": 2, "h1": 128, "h2": 64, "lr": 0.002, "wd": 0.01, "bs": 128} |
| moe | t04 | 0.7255 | 0.6991 | {"n_experts": 4, "h1": 384, "h2": 192, "lr": 0.0005, "wd": 0.001, "bs": 256} |
| moe | t05 | 0.7232 | 0.6943 | {"n_experts": 3, "h1": 384, "h2": 192, "lr": 0.001, "wd": 0.001, "bs": 256} |
| moe | t06 | 0.7242 | 0.6999 | {"n_experts": 4, "h1": 384, "h2": 192, "lr": 0.001, "wd": 0.0001, "bs": 256} |
| moe | t07 | 0.7239 | 0.6641 | {"n_experts": 2, "h1": 128, "h2": 64, "lr": 0.0005, "wd": 0.0001, "bs": 512} |
| moe | t08 | 0.7218 | 0.6909 | {"n_experts": 2, "h1": 256, "h2": 128, "lr": 0.0005, "wd": 0.01, "bs": 128} |
| moe | t09 | 0.7308 | 0.7111 | {"n_experts": 6, "h1": 384, "h2": 192, "lr": 0.001, "wd": 0.001, "bs": 128} |
| moe | t10 | 0.7203 | 0.6825 | {"n_experts": 3, "h1": 128, "h2": 64, "lr": 0.0005, "wd": 0.001, "bs": 256} |
| moe | t11 | 0.7267 | 0.6992 | {"n_experts": 6, "h1": 128, "h2": 64, "lr": 0.001, "wd": 0.001, "bs": 256} |
| moe | t12 | 0.7239 | 0.6888 | {"n_experts": 6, "h1": 128, "h2": 64, "lr": 0.0005, "wd": 1e-05, "bs": 512} |
| moe | t13 | 0.7219 | 0.6880 | {"n_experts": 2, "h1": 256, "h2": 128, "lr": 0.0005, "wd": 1e-05, "bs": 256} |
| moe | t14 | 0.7235 | 0.6855 | {"n_experts": 3, "h1": 128, "h2": 64, "lr": 0.001, "wd": 1e-05, "bs": 256} |
| moe | t15 | 0.7247 | 0.6926 | {"n_experts": 2, "h1": 384, "h2": 192, "lr": 0.0005, "wd": 0.01, "bs": 128} |

## Step 2: confirmation on all 5 repeats (stack balanced accuracy)

| configuration | r1 | r2 | r3 | r4 | r5 | mean | repeats > C4 | mean of repeats 2–5 higher | passes |
|---|---|---|---|---|---|---|---|---|---|
| C4 | 0.7268 | 0.7262 | 0.7337 | 0.7282 | 0.7317 | 0.7293 | — | — | — |
| C4 with tuned xgb_audio | 0.7290 | 0.7315 | 0.7370 | 0.7306 | 0.7325 | 0.7321 | 5/5 | yes | yes |
| C4 with tuned xgb_stack | 0.7277 | 0.7254 | 0.7310 | 0.7287 | 0.7310 | 0.7287 | 2/5 | no | no |
| C4 with tuned mlp | 0.7291 | 0.7276 | 0.7323 | 0.7297 | 0.7314 | 0.7300 | 3/5 | yes | no |
| C4 with tuned tabm | 0.7343 | 0.7270 | 0.7352 | 0.7334 | 0.7320 | 0.7324 | 5/5 | yes | yes |
| C4 with tuned moe | 0.7308 | 0.7303 | 0.7409 | 0.7335 | 0.7326 | 0.7336 | 5/5 | yes | yes |
| C4 with tuned xgb_audio+tabm+moe | 0.7379 | 0.7372 | 0.7412 | 0.7386 | 0.7357 | 0.7381 | 5/5 | yes | adopted |

Members swapped: ['xgb_audio', 'tabm', 'moe'].

## Step 3: stacker C

| C | r1 | r2 | r3 | r4 | r5 | mean | passes vs C = 0.05 |
|---|---|---|---|---|---|---|---|
| 0.005 | 0.7369 | 0.7368 | 0.7400 | 0.7385 | 0.7334 | 0.7371 | no |
| 0.01 | 0.7389 | 0.7384 | 0.7421 | 0.7397 | 0.7335 | 0.7385 | yes |
| 0.02 | 0.7402 | 0.7378 | 0.7405 | 0.7406 | 0.7350 | 0.7388 | no |
| 0.05 | 0.7379 | 0.7372 | 0.7412 | 0.7386 | 0.7357 | 0.7381 | — |
| 0.1 | 0.7381 | 0.7365 | 0.7390 | 0.7375 | 0.7350 | 0.7372 | no |
| 0.2 | 0.7360 | 0.7362 | 0.7381 | 0.7348 | 0.7350 | 0.7360 | no |
| 0.5 | 0.7341 | 0.7366 | 0.7366 | 0.7337 | 0.7332 | 0.7348 | no |
| 1.0 | 0.7329 | 0.7364 | 0.7359 | 0.7329 | 0.7331 | 0.7342 | no |
| 2.0 | 0.7327 | 0.7358 | 0.7363 | 0.7325 | 0.7329 | 0.7340 | no |

Selected C = 0.01.

## Step 4: leave-cluster-out gate

C4 0.6216, tuned 0.6334 -> pass.

## Step 5: held-out (scored once)

C5 = C4 with {"xgb_audio": {"tid": "t12", "hp": {"max_depth": 8, "learning_rate": 0.03, "subsample": 0.8702556891398492, "colsample_bytree": 0.6463065026977195, "min_child_weight": 8.0, "reg_lambda": 2.0, "reg_alpha": 1.0}}, "tabm": {"tid": "t03", "hp": {"lr": 0.002, "wd": 0.0003, "bs": 128}}, "moe": {"tid": "t09", "hp": {"n_experts": 6, "h1": 384, "h2": 192, "lr": 0.001, "wd": 0.001, "bs": 128}}} and stacker C = 0.01; train CV mean 0.7385 (C4 0.7293).

| model | valid acc (not a clean held-out since round 5) | test acc | test macro-F1 | test 95% CI |
|---|---|---|---|---|
| C4 | 0.6533 | 0.5514 | 0.5594 | [0.5047, 0.5981] |
| C5 | 0.6711 | 0.5421 | 0.5456 | [0.4953, 0.5888] |

McNemar C5 vs C4: C4-only correct 9, C5-only correct 5, exact p = 0.4240.

