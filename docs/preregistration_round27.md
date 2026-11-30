# 第 27 輪預先登記：第 26 輪獲選方案之外部未見歌手遷移驗證

登記日期 2026-11-30（Asia/Taipei）。在本輪實作、擬合與計分前寫定。

## 定位與資料透明揭露

第 26 輪在合併 543 群乾淨切分上選出 `repr_plus_genre_bal`（`yeo_johnson` + `artist_idf` + `genre_balanced_a1`，`song_bacc +1.52 pt`）並記錄無取捨純表徵組 `repr_bundle`（`yeo_johnson` + `artist_idf`）。本輪在兩套**已凍結且與全部 543 群零歌手重疊**的既有外部資料上，檢驗這套無調參改良是否能遷移到完全未見過的外部歌手：

1. **外部集 A（第 22 輪 Tagtraum CD2C 全模態，2,296 首、1,201 個未見歌手群）**：具原版 musiXmatch 詞袋、Marsyas 124 維、Lakh HDF5 24 維音色與 `duration`；跨標註八類（與原標註一致率 62.3%，folk 10 群、punk 7 群）。
2. **外部集 B（第 19 輪原 MSD 標註純音訊，29,133 首、978 個未見歌手群）**：無歌詞，僅 148 維音訊與 `duration`，沿用原始 MSD 八類標註（metal 4 群、pop 9 群）。

**透明揭露**：上述兩批外部標籤已分別於第 19 輪與第 22 輪開啟過一次，本輪屬於**既有凍結外部集之預先登記遷移驗證**，非全新未曾開啟之盲測標籤；執行前後須核對既有凍結檔與 manifest 之 SHA-256 皆未變動。

## 固定比較與守門

- **歷史守門**：以原 `train`（7,678 首、492 群）擬合 `baseline`（`W4 + duration`）並預測外部集 A，其 `song_acc`、`song_bacc`、`song_macro_f1` 與八類召回須在 `1e-12` 內重現 `outputs/round22_results.json` 中 `duration` 的結果。
- **外部集 A（全模態，2,296 首／1,201 群）**：分別以「原 `train` 492 群」與「合併 543 群」擬合一次，各比較三組（固定 `C=4.0`、`max_iter=5000`）：
  1. `baseline`：`W4 + duration`（`RobustScaler`、歌曲級 IDF、歌手等權 `α=1`）
  2. `repr_bundle`：`yeo_johnson` + `artist_idf`（`α=1`）
  3. `repr_plus_genre_bal`：`yeo_johnson` + `artist_idf` + `genre_balanced_a1`
  另比較「合併 543 群之 `repr_plus_genre_bal`」相對「原 `train` 492 群之 `baseline`」的端到端總增量。
- **外部集 B（純音訊，29,133 首／978 群）**：因無歌詞，固定 `audio + duration`（`C=4.0`、`max_iter=5000`），分別以「原 `train` 492 群」與「合併 543 群」擬合一次，各比較三組：
  1. `audio_baseline`：`RobustScaler` + `α=1`
  2. `audio_yeo_johnson`：`yeo_johnson` + `α=1`
  3. `audio_yj_genre_bal`：`yeo_johnson` + `genre_balanced_a1`

## 指標、不確定性與判讀規則

- **指標**：主指標為 `song_bacc`，副指標為 `song_acc`、`song_macro_f1` 與八類召回。
- **配對不確定性**：以各外部集的獨立歌手群為重抽單位，固定種子 `15`，取 10,000 次涵蓋八類的有效重抽樣本。每子組（2 候選 × 2 指標 = 4 個區間）同報雙側 **95%** 區間與 Bonferroni **98.75%** 區間（`1 − 0.05/4`，控制每子組家族覆蓋率 ≥ 95%）。
- **判讀**：在主遷移對照（外部集 A）中，若候選之 `song_bacc` 增量為正且 Bonferroni 98.75% 區間下界 `> 0`，且 `song_acc` 降幅 `≤ 0.50 pt`，記為「獲外部遷移支持」；否則標示為「不確定」或「未支持」。外部集 B 供原標註純音訊端對照判讀。

## 事前預期

- 在外部集 A（跨標註）上，`yeo_johnson + artist_idf` 預期維持小幅正向（約 `+0.3` 至 `+0.8 pt`）；`genre_balanced_a1` 在 Tagtraum 類別分布高度偏斜（classic pop and rock 52%、pop 32%，而 folk 僅 10 首、punk 僅 7 首）下，對 `song_bacc` 的正向效果應會出現但變異較大（因 folk／punk 群數極少）。
- 合併 543 群擬合預期較原 `train` 492 群穩定小幅提升外部表現（約 `+0.5` 至 `+1.5 pt` `song_bacc`）。
- 在外部集 B（29,133 首原 MSD 標註純音訊）上，`audio_yj_genre_bal` 預期顯著拉升 `song_bacc`（因原標註與訓練標註定義一致），並同時觀察 `song_acc` 變化。
