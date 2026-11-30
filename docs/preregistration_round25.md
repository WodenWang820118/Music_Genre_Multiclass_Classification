# 第 25 輪預先登記：連續特徵分布轉換（543 群乾淨切分）

登記日期 2026-11-30（Asia/Taipei）。在本輪實作、訓練與計分前寫定。

## 假說與動機

不看標籤檢查合併資料集（8,556 首）的 149 維連續特徵分布，發現現行 `W4 + duration` 的輸入存在劇烈右偏：

- Echo Nest 音色變異數（`vect_13…24`，12/12 非負）：平均 `|skew| = 1.80`，最大 `2.48`；
- Marsyas 124 維（`vect_25…148`，111/124 非負）：四組平均 `|skew| = 3.35–3.69`，最大 `|skew|` 高達 **79.31**，在現行 `RobustScaler` 下最高有 5.08% 歌曲被硬裁切於 `±5`；
- `duration`：最小值 5.3 秒、中位數 227.8 秒、最大值 1,271.7 秒，`skew = 2.05`（取對數後 `|skew|` 降至 1.02）。

現行線性分類器（`LogisticRegression`）直接對高度右偏特徵做線性 `RobustScaler` 與 `±5` 裁切，會壓縮低值區間的區分解析度、並讓右尾極端值飽和。本輪在固定第 24 輪建立的 543 群歌手層級分層 5×5 CV 與 `W4 + duration`（歌手等權 `α=1`、`C=4`）架構下，檢驗三種無標籤、純折內擬合的連續特徵分布轉換是否能實質提升未見歌手的八類表徵可分性。

## 固定切分、守門與來源核對

- **資料與切分**：完全沿用第 24 輪的合併資料集（8,556 首、543 個獨立歌手群、曲風純度 100%）與歌手層級分層 5×5 CV（`StratifiedKFold(5, shuffle=True, random_state=repeat)` 於排序後的 543 群，每折八類皆至少 7 位獨立歌手，零歌手重疊）。
- **歷史守門**：本輪 `baseline` 在全部 5 次 repeat 的六項彙總指標與八類召回皆須在 `1e-12` 容差內重現 `outputs/round24_results.json` 的 `baseline`。
- **固定不變項目**：歌詞 `tags` 詞袋 TF-IDF（折內擬合、`min_df=2, sublinear_tf=True`）、歌手等權 `sample_weight`（`α=1`，每折總和等於訓練歌數）、`LogisticRegression(C=4.0, max_iter=5000)` 皆完全不變。

## 四組連續特徵轉換對照

所有補值、轉換與縮放參數嚴格只在每個訓練折擬合，再套用於留出折（零洩漏）：

1. **`baseline`（對照組，沿用第 24 輪 `W4 + duration`）**：148 維音訊以 `RobustScaler` 縮放、裁切 `[-5, 5]`、乘以 `1/√148`；`duration` 以折內中位數補值、`RobustScaler`、裁切 `[-5, 5]`、乘以 `1/√3`。
2. **`yeo_johnson`（參數式冪次轉換）**：對 148 維音訊與折內補值後的 `duration` 分別擬合 `PowerTransformer(method='yeo-johnson', standardize=True)`，裁切至 `[-5, 5]`，沿用相同區塊尺度（音訊 `1/√148`、`duration` `1/√3`）。
3. **`quantile_normal`（分位數常態化）**：對 148 維音訊與折內補值後的 `duration` 分別擬合 `QuantileTransformer(n_quantiles=1000, output_distribution='normal', subsample=100000, random_state=0)`，裁切至 `[-5, 5]`（避免留出折極端分位產生無限值），沿用相同區塊尺度（音訊 `1/√148`、`duration` `1/√3`）。
4. **`quantile_normal_l2`（分位數常態化 + 逐首音訊 L2 正規化）**：同 `quantile_normal`，但將裁切後的 148 維音訊向量改做逐首 L2 正規化（與歌詞 L2 正規化對齊，抑制單曲離群範數主導線性邊界）；`duration` 維持裁切後乘以 `1/√3`。

## 指標、不確定性與判定門檻

- **主指標**：逐首 **balanced accuracy**（`song_bacc`）。
- **副指標**：逐首 **accuracy**（`song_acc`）、逐首 **macro-F1**（`song_macro_f1`）、八類逐類召回（`recall`）。
- **描述性指標**：同歌手合併 `merged_acc`、`merged_bacc` 與歌手等權逐首 `artist_weighted_song_acc`。
- **配對不確定性**：三個候選各與 `baseline` 配對，以 543 個歌手群為重抽單位，固定種子 `15`，取 10,000 次包含八類的有效重抽樣本，以 5 次 repeat 之同曲表現平均計算 `song_bacc` 與 `song_acc` 差值。同報雙側 **95%** 區間與 Bonferroni 校正之雙側 **99.17%** 區間（`1 − 0.05/6`，控制家族覆蓋率 ≥ 95%）。
- **通過條件**（候選須同時滿足四項）：
  1. 平均 `song_bacc` 較 `baseline` 提高 **至少 +1.00 個百分點**；
  2. 5 次 repeat 中**至少 4/5 次** `song_bacc` 優於 `baseline`；
  3. `song_bacc` 差值的 Bonferroni 99.17% 配對區間下界 **大於 0**；
  4. 副指標 `song_acc` 平均降幅**至多 0.50 個百分點**（`Δsong_acc >= -0.005`，特徵轉換應提升表徵而非犧牲整體準確率）。
- **決勝規則**：若多個候選同時通過，選平均 `song_bacc` 最高者；若差值小於 0.05 個百分點，選 `song_acc` 較高者。若皆未通過，維持 `baseline`。

## 事前預期

- `quantile_normal` 與 `yeo_johnson` 預期同時改善 `song_bacc` 與 `song_acc`（不同於第 24 輪的邊界重分配），因為修正偏度高達 79 的 Marsyas 與右偏 `duration` 可提升線性可分性；預期 `song_bacc` 與 `song_acc` 增益約在 `+0.5` 至 `+2.5` 個百分點之間。
- `quantile_normal_l2` 預期與 `quantile_normal` 相近或略佳（逐首 L2 正規化與歌詞區塊尺度更一致）。

## 實作與自測要求

- 程式路徑：`scripts/round25.py`（純 CPU）；輸出路徑：`outputs/round25_results.json`。
- 合成自測須驗證：四種轉換皆只依訓練折擬合（改變留出折不影響訓練折輸出）、極端偏態與留出折極值經轉換與裁切後全為有限值、`quantile_normal_l2` 音訊列範數為 1（零向量除外）、`duration` 缺值以訓練折中位數補值且無資料洩漏。
