# 第 28 輪預先登記：543 群乾淨切分下之非線性模型對照（XGBoost、MLP 與融合）

登記日期 2026-11-30（Asia/Taipei）。在本輪實作、訓練與計分前寫定。

## 研究問題與動機

先前第 1–6 輪的非線性模型（MLP、XGBoost、TabM、TabPFN）全數是在「隨機逐首 CV（洩漏歌手）」下篩選與早停。第 24–27 輪建立了無歌手洩漏的 543 群歌手層級分層 5×5 CV，並確認 `repr_bundle`（`yeo_johnson` + `artist_idf`，歌手等權 `α=1`）在內部 CV（`song_bacc 52.71%`、`song_acc 57.98%`）與外部 1,201 位 Tagtraum 未見歌手（`bacc +2.05 pt`、`acc +1.26 pt`）皆具穩健遷移力。

本輪在完全相同的 543 群歌手分層 5×5 CV 與 `repr_bundle` 特徵上，檢驗三個固定、無調參的非線性／融合模型能否在未見歌手上實質超越線性分類器（`LogisticRegression C=4.0`）：

1. **`linear_repr`（對照組，第 26 輪 `repr_bundle`）**：`LogisticRegression(C=4.0, max_iter=5000)`，必須在全部 5 次 repeat 與 `outputs/round26_results.json` 之 `repr_bundle` 誤差 `< 1e-12`（自動守門）。
2. **`xgb_fusion`（梯度提升樹，CPU 8 執行緒）**：輸入為折內 149 維 `yeo_johnson` 連續特徵（148 維音訊 + `duration`），加上由訓練折內 3 折**歌手分層 CV** 產生的純歌詞 `artist_idf` 線性模型 8 維 OOF 對數機率（留出折由整訓練折純歌詞模型預測，零洩漏）。固定超參數：`n_estimators=400, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.5, min_child_weight=5, reg_lambda=5.0, tree_method='hist'`，以歌手等權 `α=1` 作為 `sample_weight`。
3. **`mlp_fusion`（PyTorch 神經網路，RTX 4060 GPU）**：直接輸入與 `linear_repr` 相同的稀疏拼接特徵（149 維 `yeo_johnson` + `artist_idf` 歌詞 TF-IDF），架構為兩層全連接網路（`Linear(D, 256) → LayerNorm → SiLU → Dropout(0.4) → Linear(256, 128) → LayerNorm → SiLU → Dropout(0.3) → Linear(128, 8)`），AdamW（`lr=1e-3, weight_decay=2e-2`）、CosineAnnealingLR、batch size 128、固定 25 epochs（不使用留出折早停），損失函數採逐樣本歌手等權 `α=1` 加權交叉熵。每折以固定種子初始化。
4. **`blend_linear_nonlin`（零調參等權融合）**：將上述三個不同家族模型（線性 + 樹 + 神經網路）的預測對數機率直接取等權平均（`1/3` 各一），檢驗跨家族多樣性在逐首與同歌手合併（`merged_acc`、`merged_bacc`）上的增益。

## 切分、指標與判定門檻

- **資料與切分**：完全沿用第 24–26 輪之 8,556 首、543 群歌手層級分層 5×5 CV（`repeat = 0..4`）。
- **主指標**：`song_bacc`；**副指標**：`song_acc`、`song_macro_f1`、八類召回；**描述性指標**：`merged_acc`、`merged_bacc`、`artist_weighted_song_acc`。
- **配對不確定性**：三個候選各與 `linear_repr` 配對，以 543 個歌手群重抽 10,000 次（固定種子 15，涵蓋八類），同報雙側 95% 與 Bonferroni 99.17% 區間（`1 − 0.05/6`）。
- **通過條件**（相對 `linear_repr`）：
  1. 平均 `song_bacc` 增益 **≥ +1.00 個百分點**；
  2. 至少 **4/5 次 repeat** `song_bacc` 優於 `linear_repr`；
  3. `song_bacc` 差值之 Bonferroni 99.17% 配對區間下界 **> 0**；
  4. 副指標 `song_acc` 降幅 **≤ 0.50 個百分點**（`Δsong_acc >= -0.005`）。
- **決勝規則**：多組通過時選平均 `song_bacc` 最高者（差 `< 0.05 pt` 時選 `song_acc` 較高者）；若皆未通過，維持 `linear_repr`。

## 事前預期

- 單獨的 `xgb_fusion` 與 `mlp_fusion` 在 543 位獨立歌手（每折僅約 434 位訓練歌手）下，對未見歌手預期與 `linear_repr` 相近或小幅波動（約 `−1.5` 至 `+1.0 pt`）。
- `blend_linear_nonlin` 預期最有機會因跨家族錯誤分散而同時提升 `song_bacc`、`song_acc` 與同歌手合併分數（估計逐首 `+0.5` 至 `+1.5 pt`，同歌手合併 `+1.0` 至 `+2.5 pt`）。
