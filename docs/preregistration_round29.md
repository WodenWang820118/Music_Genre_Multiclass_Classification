# 第 29 輪預先登記：最終收尾超參數調整與線性＋XGB 平衡融合（543 群乾淨切分）

登記日期 2026-11-30（Asia/Taipei）。在本輪實作、訓練與計分前寫定。

## 研究目的

依路線圖「超參數調整放在整個研究的最後收尾」原則，並承接第 26 輪獲選之 `repr_plus_genre_bal`（`song_bacc 53.69%`、`song_acc 57.30%`）與第 28 輪在未見歌手表現亮眼的 `xgb_fusion`（`song_acc 59.30%`、`macro-F1 54.69%`、`song_bacc 53.48%`，但未經類別平衡），本輪以純 CPU 在完全相同的 543 群歌手層級分層 5×5 CV 上完成最後一輪模型收尾比較：

1. **`baseline_r26_bal`（對照組，第 26 輪獲選 `repr_plus_genre_bal`，`C=4.0`）**：全部 5 次 repeat 須在 `1e-12` 內重現 `outputs/round26_results.json` 之 `repr_plus_genre_bal`（歷史守門）。
2. **`linear_bal_tuned`（巢狀歌手分組超參數收尾）**：針對第 11 輪曾觀察到 `C` 幾乎觸及上限 4 的問題，在每個外層訓練折內以 3 折**歌手層級分層 CV**（零洩漏，僅在內層訓練折擬合特徵與權重）從 `C ∈ {1.0, 2.0, 4.0, 8.0, 16.0}` 挑選 `song_bacc` 最高者，再以該 `C` 擬合整個外層訓練折。記錄 25 個外層折實際選中的 `C` 分布。
3. **`xgb_genre_bal`（平衡權重梯度提升樹）**：沿用第 28 輪 `xgb_fusion` 的架構（149 維折內 `yeo_johnson` + 內層 3 折歌手分層純歌詞 `artist_idf` OOF 8 維對數機率、固定超參數），僅將內外層訓練權重全面改為 `genre_balanced_a1`（曲風等權 × 歌手等權 `α=1`）。
4. **`blend_lin_xgb_bal`（零調參線性＋XGB 等權融合）**：移除第 28 輪過擬合的 MLP，將 `baseline_r26_bal` 與 `xgb_genre_bal` 的對數機率取 50/50 等權平均。

## 指標與判定門檻

- **主指標**：`song_bacc`；**副指標**：`song_acc`、`song_macro_f1`、八類召回；**描述性指標**：`merged_acc`、`merged_bacc`、`artist_weighted_song_acc`。
- **配對不確定性**：三個候選各與 `baseline_r26_bal` 配對，以 543 個歌手群重抽 10,000 次（固定種子 15，涵蓋八類），同報雙側 95% 與 Bonferroni 99.17% 區間（`1 − 0.05/6`）。
- **通過條件**（收尾精修門檻，因基準已提升至 53.69% `bacc`）：
  1. 平均 `song_bacc` 較 `baseline_r26_bal` 提高 **至少 +0.50 個百分點**；
  2. 至少 **4/5 次 repeat** `song_bacc` 優於 `baseline_r26_bal`；
  3. `song_bacc` 差值之 Bonferroni 99.17% 配對區間下界 **> 0**；
  4. 副指標 `song_acc` 平均降幅 **≤ 0.50 個百分點**（`Δsong_acc >= -0.005`）。
- **決勝規則**：多組通過時選平均 `song_bacc` 最高者（差 `< 0.05 pt` 時選 `song_acc` 較高者）；若皆未通過，維持 `baseline_r26_bal` 為最終線性模型。
- **外部遷移描述檢查**：另以原 `train` 492 群擬合 `xgb_fusion`（`α=1`）、`xgb_genre_bal` 與 `blend_lin_xgb_bal`，在凍結之第 22 輪 Tagtraum 2,296 首／1,201 群外部集上計分一次供描述對照（標明標籤已於第 22、27 輪開啟過，不作獨立盲測宣稱）。

## 事前預期

- `linear_bal_tuned` 預期選中的 `C` 多落在 `2–8` 之間，增益有限（約 `−0.2` 至 `+0.4 pt`，不通過門檻），驗證 `C=4` 已接近最佳且線性模型未因欠調參而受限。
- `xgb_genre_bal` 與 `blend_lin_xgb_bal` 預期在 `song_bacc` 與 `song_acc` 上大幅領先（特別是 `blend_lin_xgb_bal` 結合線性高召回與 XGB 高逐首精準度，預期 `song_bacc` 可達 **54.5%–55.5%**、`song_acc` 達 **58.5%–59.5%**、`macro-F1` 達 **55%+**，最有機會通過全部門檻）。
