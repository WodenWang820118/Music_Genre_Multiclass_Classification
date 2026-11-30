# 第 24 輪預先登記：合併 543 群乾淨切分與訓練前分布調整

登記日期 2026-11-30（Asia/Taipei）。在本輪實作、訓練與計分前寫定。

## 研究問題與定位

原始切分（`train`／`valid`／`test`）存在三項結構問題：跨切分歌手重疊（`valid` 的 `soul and reggae` 與 `test` 的 `folk` 皆 100% 出現於 `train`）、單一曲風由極少數歌手壟斷（`test` 的 `folk` 與 `pop` 各僅 1 位歌手、`punk` 僅 2 位），以及類別先驗在三個切分間嚴重錯配。此外，現行基準 `W4 + duration` 僅採每位歌手等權（`1 / n_g`），未平衡各曲風的歌手數（`folk` 占 26.0% 總權重、`jazz and blues` 僅占 6.3%），也將單首歌手的單曲權重相對多產歌手放大最高達 135 倍。

本輪分兩件事處理：

1. **重建乾淨的歌手互斥評估基準**：合併原始三個切分的全部 8,556 首歌曲、543 個獨立歌手群（含 7 個未比對成功的單首群；群內曲風純度 100%），以**歌手層級分層 5×5 CV**評估未見歌手泛化能力。
2. **在 `W4 + duration` 上比較訓練前樣本權重分布調整**：檢驗「次線性歌手加權」與「曲風等權」對未見歌手八類平衡表現的影響。

**方法論邊界**：本輪合併了過去已檢視過的 `valid` 與 `test` 標籤（揭露清單見報告 §3.2），因此分數屬於**新的乾淨切分基準**，不與原題 `test`（52%、54.2%）直接並列比較。本輪定位為訓練分布調整的篩選實驗；通過門檻的候選若要宣稱外部泛化，仍須在獨立未見歌手資料（第 21–22 輪體系）上另行登記確認。

## 資料與切分設計

- **來源**：`data/{train,valid,test}_features.csv`、`data/{train,valid,test}_labels.csv` 與 `outputs/round9_groups.csv`。執行前後核對全部來源與本輪檔案的 SHA-256。
- **切分方法（修正單歌手獨占折問題）**：先前 `StratifiedGroupKFold` 以歌曲數分層，會讓單一高產歌手（如 77 首的 `jazz and blues` 歌手）獨占一整折。因 543 群皆為單一曲風，本輪將 543 個歌手群依匿名群號遞增排序後，直接對歌手群執行 5 次 `StratifiedKFold(n_splits=5, shuffle=True, random_state=repeat)`（`repeat = 0..4`），再映回各歌手的全部歌曲。每折零歌手重疊，且每個留出折在八個曲風皆至少包含 7 位獨立歌手（`pop` 與 `jazz and blues` 各 7–8 位）。
- **歷史守門**：執行正式實驗前，須以同一模型與特徵管線在原 `train`（7,678 首、492 群）重跑 `StratifiedGroupKFold` repeat 0 的 `W4 + duration`，核對四項指標與 `outputs/round20_results.json` 中 `duration` repeat 0 之誤差小於 `1e-12`。

## 固定模型與四組權重候選

全部四組固定採用 **`W4 + duration`**：

- 歌詞 `tags` 詞袋 TF-IDF（`min_df=2, sublinear_tf=True`，折內擬合）；
- 148 維音訊 `vect_1…148`（折內 `RobustScaler`，裁切 `[-5, 5]`，乘以 `1/√148`）；
- `duration`（沿用第 17、20 輪：非有限值或 `<= 0` 視為缺值，折內中位數補值、折內 `RobustScaler`，裁切 `[-5, 5]`，乘以 `1/√3`）；
- 分類器：`LogisticRegression(C=4.0, max_iter=5000)`，不調參。

設訓練折內共 $N$ 首歌，歌曲 $i$ 所屬歌手群在訓練折內有 $n_{g(i)}$ 首歌，曲風為 $c(i)$。四組只在訓練折 `sample_weight` 不同，且每組最終皆正規化使 $\sum_{i=1}^{N} w_i = N$，維持對等的有效正則化強度：

1. **`baseline`（對照組：現行 `W4 + duration`，純歌手等權 $\alpha=1$）**：$\tilde{w}_i = 1 / n_{g(i)}$。
2. **`sublinear_a05`（次線性歌手加權 $\alpha=0.5$）**：$\tilde{w}_i = 1 / \sqrt{n_{g(i)}}$。
3. **`genre_balanced_a1`（曲風等權 × 類內歌手等權 $\alpha=1$）**：先取 $u_i = 1 / n_{g(i)}$，再除以同曲風總和 $S_{c(i)} = \sum_{j: c(j)=c(i)} u_j$（即訓練折內該曲風的歌手群數）。
4. **`genre_balanced_a05`（曲風等權 × 次線性歌手加權 $\alpha=0.5$）**：先取 $u_i = 1 / \sqrt{n_{g(i)}}$，再除以同曲風總和 $S_{c(i)} = \sum_{j: c(j)=c(i)} u_j$。

## 指標、不確定性與判定門檻

- **主指標**：逐首 **balanced accuracy**（`song_bacc`，八類召回平均）。
- **副指標**：逐首 **accuracy**（`song_acc`）、逐首 **macro-F1**（`song_macro_f1`）、八類逐類召回（`recall`）。
- **描述性指標**：同歌手合併準確率（`merged_acc`、`merged_bacc`）與歌手等權逐首準確率（`artist_weighted_song_acc`）。
- **配對不確定性**：三個候選各與 `baseline` 配對，以 543 個歌手群為重抽單位，固定種子 `15`，取 10,000 次包含全部八類的有效重抽樣本，以 5 次 repeat 之同曲表現平均計算 `song_bacc` 與 `song_acc` 差值。同報雙側 **95%** 區間（描述）與 Bonferroni 校正之雙側 **99.17%** 區間（`1 − 0.05/6`，控制 3 候選 × 2 指標的家族覆蓋率至少 95%）。
- **通過條件**（候選須同時滿足四項）：
  1. 平均 `song_bacc` 較 `baseline` 提高 **至少 +1.00 個百分點**；
  2. 5 次 repeat 中**至少 4/5 次** `song_bacc` 優於 `baseline`；
  3. `song_bacc` 差值的 Bonferroni 99.17% 歌手配對區間下界 **大於 0**；
  4. 副指標 `song_acc` 平均降幅**至多 1.00 個百分點**（`Δsong_acc >= -0.01`）。
- **決勝規則**：若多個候選同時通過，選平均 `song_bacc` 最高者；若差值小於 0.05 個百分點，選 `song_acc` 較高者。若皆未通過，維持 `baseline`。

## 事前預期

- 合併 543 群後，`baseline` 的 `song_bacc` 預期約 51%–53%（略高於原 `train` 492 群的 50.69%）。
- `genre_balanced_a1` 與 `genre_balanced_a05` 預期明顯拉升 `jazz and blues` 與 `dance and electronica` 的召回，帶動 `song_bacc` 上升約 `+2` 至 `+4` 個百分點；但因 `folk` 與 `classic pop and rock` 訓練權重下降，`song_acc` 可能小幅下降約 `−0.5` 至 `−2.0` 個百分點，是否觸及 `−1.0` 個百分點護欄是主要觀察重點。
- `sublinear_a05` 預期對 `song_acc` 有小幅正向效果（約 `+0.2` 至 `+1.0` 個百分點），對 `song_bacc` 影響較小（約 `−0.5` 至 `+0.5` 個百分點）。

## 實作與自測要求

- 程式路徑：`scripts/round24.py`（純 CPU）；輸出路徑：`outputs/round24_results.json`。
- 合成自測須驗證：四組權重正規化總和等於 `len(y_train)`、曲風等權組在各曲風總權重相等、歌手等權組在各歌手總權重相等、次線性組單曲與多曲權重比正確、歌手層級分層切分零重疊且每折覆蓋全部八類、特徵縮放不洩漏留出折。
