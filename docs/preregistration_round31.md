# 第 31 輪預先登記：100% 純原欄位消融對照（訓練端亦完全不使用歌手分組）

登記日期 2026-11-30（Asia/Taipei）。在本輪實作、訓練與計分前寫定。

## 研究目的

第 30 輪的 `blend_lin_xgb_bal` 在推理時完全只用原題欄位，但在**訓練階段**仍使用公開 MSD 比對出的 `train`/`valid` 匿名歌手群號（用於 `α=1` 歌手等權、`artist_idf` 與 XGBoost 內層歌詞 OOF 切分）。本輪嚴格遵守**「訓練與推理皆 100% 不使用任何外部歌手分組」**，只靠原題 CSV 特徵與標籤訓練，量化拆解：

- **純原欄位特徵工程＋類別平衡＋線性/XGB 融合**本身能帶來多少未見歌手增益；
- **訓練端外部歌手分組**額外貢獻了多少增益（直接對照第 30 輪同切分結果）。

（註：`outputs/round9_groups.csv` 在本輪**嚴格禁止傳入任何訓練函式**，僅於外部評估切分與歌手層級 bootstrap 不確定性計算時作為量尺使用。）

## 四組 100% 純原欄位模型

全部四組只輸入原 CSV 的 `vect_1…148`、`duration`、`tags` 與 `genre`（不含 `title`，沿用第 6b 輪結論），且全程不讀取歌手群號：

1. **`pure_lr_base`**：`RobustScaler` + 歌曲級 TF-IDF + `duration` + `LogisticRegression(C=4.0, max_iter=5000)`，無歌手加權、無類別平衡（最純粹的原欄位線性基準）。
2. **`pure_lr_yj_bal`**：折內 `PowerTransformer(yeo-johnson)`（148 維音訊 + `duration`）+ 歌曲級 TF-IDF + `LogisticRegression(C=1.0, class_weight='balanced', max_iter=5000)`。
3. **`pure_xgb_bal`**：折內 149 維 `yeo_johnson` + 內層 3 折標準 `StratifiedKFold`（非歌手分組）之純歌詞 `LogisticRegression(C=1.0, class_weight='balanced')` 8 維 OOF 對數機率，輸入固定超參數之 `XGBClassifier`（同第 28–30 輪樹參數），訓練權重僅採純類別等權（`w_i = N / (8 * n_{c(i)})`）。
4. **`pure_blend_bal`**：`pure_lr_yj_bal` 與 `pure_xgb_bal` 對數機率之 50/50 等權平均。

## 三層評估基準（完全沿用第 30 輪）

- **Part A（零 `test` 之 `train+valid` 522 群 5×5 歌手分層 CV）**：與第 30 輪使用完全相同 5×5 折（守門核對 `round30_results.json`），報 `song_bacc`、`song_acc`、`macro-F1` 及相對 `pure_lr_base` 與第 30 輪 `blend_lin_xgb_bal` 之配對歌手區間。
- **Part B（原 `data/test` 428 首／30 群）**：分別僅用 `train`（7,678 首）與 `train+valid`（8,128 首）擬合一次，對原 `test` 計分並與 C6（54.21%）做歌手層級配對 95% CI 及逐首 McNemar 對照（沿用第 30 輪歷史對照揭露，不作處女盲測宣稱）。
- **Part C（外部 Tagtraum 2,296 首／1,201 未見歌手）**：僅以原 `train` 擬合一次，檢驗 100% 純原欄位模型的外部遷移能力。

## 事前預期

- 少了訓練端歌手等權（`α=1`）與歌手內折 OOF 後，純原欄位模型在 522 群未見歌手 CV 上預期比第 30 輪含歌手分組的 `blend_lin_xgb_bal`（55.13% bacc / 60.09% acc）略低約 `1.0–2.5 pt`，但仍應明顯高於 `pure_lr_base`；其中 `pure_xgb_bal` 因內層 `StratifiedKFold` 歌詞 OOF 含有同歌手洩漏，可能較依賴歌詞、使 `pure_blend_bal` 的增幅小於第 30 輪。
- 在原 `data/test` 上，純原欄位模型預期仍高於 C6（54.21%）約 `+1` 至 `+3 pt`，歌手層級 95% CI 仍含 0。
