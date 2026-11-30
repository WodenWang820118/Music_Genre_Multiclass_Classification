# 第 26 輪預先登記：無調參微調項的疊加效應驗證（543 群乾淨切分）

登記日期 2026-11-30（Asia/Taipei）。在本輪實作、訓練與計分前寫定。

## 研究問題與動機

先前各輪在固定線性架構（`C=4`，不調參）下，發現三項彼此作用在不同環節、且在 5/5 次 repeat 皆呈現一致正向的純資料前處理／分布調整：

1. **歌手級歌詞 IDF（第 15 輪）**：作用於歌詞文字區塊，在原 `train` 492 群上逐首 accuracy `+0.23 pt`、balanced accuracy `+0.22 pt`、macro-F1 `+0.24 pt`（5/5 正），尚未在 543 群乾淨切分上量測。
2. **Yeo-Johnson 連續特徵常態化（第 25 輪）**：作用於 148 維音訊與 `duration`，在 543 群上 `song_bacc +0.45 pt`、`song_acc +0.43 pt`、`macro-F1 +0.38 pt`（5/5 正）。
3. **曲風等權 × 歌手等權樣本權重 `genre_balanced_a1`（第 24 輪）**：作用於訓練損失的類別先驗，在 543 群上 `song_bacc +0.90 pt`（5/5 正，Bonferroni CI `[+0.20, +1.66]`），但伴隨 `song_acc −0.64 pt` 且距 `+1.00 pt` 門檻差 0.10 個百分點。

本輪檢驗兩個具體問題：
- 兩項純表徵改進（`yeo_johnson` + `artist_idf`）在 543 群乾淨切分上是否具有可疊加性，同時推升 `song_bacc`、`song_acc` 與 `macro-F1`？
- 將表徵改進與類別平衡權重（`genre_balanced_a1`）合併後，是否能讓 `song_bacc` 明確跨過 `+1.00 pt` 門檻（Bonferroni 下界 `> 0`），同時抵銷類別平衡帶來的 `song_acc` 降幅（壓在 `≤ 0.50 pt` 之內）？

本輪遵守「先不調超參數」原則，固定 `C=4.0`、`max_iter=5000`、不使用 GPU，不做 grid search。

## 固定切分、守門與四組配置

- **資料與切分**：完全沿用第 24、25 輪的合併資料集（8,556 首、543 個獨立歌手群）與歌手層級分層 5×5 CV（`repeat = 0..4`，每折零歌手重疊、八類每折至少 7 位獨立歌手）。
- **歷史守門**：本輪 `baseline` 在全部 5 次 repeat 的六項彙總指標與八類召回皆須在 `1e-12` 內重現 `outputs/round24_results.json`（亦與第 25 輪一致）。
- **四組配置（所有前處理、IDF 與樣本權重皆嚴格在每個訓練折內擬合）**：
  1. **`baseline`**：第 24、25 輪 `W4 + duration`（`RobustScaler`、歌曲級歌詞 IDF、純歌手等權 `α=1`）。
  2. **`artist_idf`**：`W4 + duration` 僅將歌詞 IDF 改為訓練折歌手級 IDF（補齊 543 群上的單獨基線以進行疊加分解）。
  3. **`repr_bundle`**：`W4 + duration` + `yeo_johnson` + `artist_idf`（純表徵升級組合，維持 `α=1` 無類別平衡）。
  4. **`repr_plus_genre_bal`**：`W4 + duration` + `yeo_johnson` + `artist_idf` + `genre_balanced_a1`（表徵與訓練類別分布完整組合）。

## 指標、疊加檢驗與判定門檻

- **主指標**：逐首 **balanced accuracy**（`song_bacc`）。
- **副指標**：逐首 **accuracy**（`song_acc`）、逐首 **macro-F1**（`song_macro_f1`）、八類逐類召回（`recall`）。
- **描述性指標**：同歌手合併 `merged_acc`、`merged_bacc`、歌手等權逐首 `artist_weighted_song_acc`，以及與第 24、25 輪單項增量之和比較的可疊加性差值（interaction = 組合實測增量 − 單項增量總和）。
- **配對不確定性**：三個候選各與 `baseline` 配對，以 543 個歌手群為重抽單位，固定種子 `15`，取 10,000 次涵蓋八類的有效重抽樣本，同報雙側 **95%** 與 Bonferroni **99.17%** 區間（`1 − 0.05/6`，控制家族覆蓋率 ≥ 95%）。
- **通過條件**（候選須同時滿足四項）：
  1. 平均 `song_bacc` 較 `baseline` 提高 **至少 +1.00 個百分點**；
  2. 5 次 repeat 中**至少 4/5 次** `song_bacc` 優於 `baseline`；
  3. `song_bacc` 差值的 Bonferroni 99.17% 配對區間下界 **大於 0**；
  4. 副指標 `song_acc` 平均降幅**至多 0.50 個百分點**（`Δsong_acc >= -0.005`）。
- **決勝規則**：若多個候選同時通過，選平均 `song_bacc` 最高者；差值小於 0.05 個百分點時選 `song_acc` 較高者。若皆未通過，維持 `baseline`。
- **外部驗證提醒**：本輪仍屬於合併 543 群乾淨切分下的篩選；若任一候選通過，要宣稱外部未見歌手泛化仍須於獨立外部資料另行登記確認。

## 事前預期

- `artist_idf` 單獨在 543 群上預期帶來約 `+0.15` 至 `+0.35 pt` 的 `song_bacc` 與 `song_acc` 增益。
- `repr_bundle` 預期大致可疊加，達到 `song_bacc` 與 `song_acc` 約 `+0.5` 至 `+0.8 pt`（正向上升但可能仍低於 `+1.00 pt` 門檻）。
- `repr_plus_genre_bal` 預期最有機會通過全部四項條件：估計 `song_bacc` 約 `+1.2` 至 `+1.6 pt`（5/5 正，Bonferroni 下界 `> 0`），且 `song_acc` 因表徵增益抵銷部分權重取捨，落在 `−0.3` 至 `+0.2 pt` 之間（守住 `≥ −0.50 pt` 護欄）。

## 實作與自測要求

- 程式路徑：`scripts/round26.py`（純 CPU）；輸出路徑：`outputs/round26_results.json`。
- 合成自測須驗證：歌手級 IDF 縮放比例僅依訓練折計算（改動留出折不影響訓練折輸出）、L2 正規化後非零歌詞列範數為 1、`repr_plus_genre_bal` 在各曲風與類內歌手權重總和嚴格正確，以及疊加分解公式正確無誤。
