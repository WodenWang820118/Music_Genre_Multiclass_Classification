# 第 30 輪預先登記：排除 test 之 train+valid 乾淨 CV 與原 test 配對檢定

登記日期 2026-11-30（Asia/Taipei）。在本輪實作、訓練與計分前寫定。

## 研究問題與透明揭露

回應使用者提問：「只拿 `train`/`valid`、完全不碰 `test` 的情況下，新模型對 `test` 準確率是否已達顯著提升？」本輪嚴格禁止 `test` 進入任何訓練折與前處理擬合，分兩部分驗證：

1. **Part A（完全排除 `test` 之 `train+valid` 5×5 歌手分層 CV）**：僅使用 `train + valid`（8,128 首、522 個獨立歌手群，零 `test` 樣本），在歌手層級分層 5×5 CV（每折零歌手重疊）上比較固定配置：`w4_duration`（對照）、`linear_bal_c1`（`yeo_johnson + artist_idf + genre_balanced_a1, C=1.0`）、`xgb_genre_bal` 與 `blend_lin_xgb_bal`（`C=4.0` 線性＋XGB，沿用第 29 輪定義，以及 `blend_c1_xgb_bal` 作為 `C=1.0` 變體對照）。
2. **Part B（原 `data/test` 428 首／30 位歌手配對檢定）**：分別僅用 `train`（7,678 首／492 群）與 `train + valid`（8,128 首／522 群）擬合一次，在原 `data/test` 計分，並以 `outputs/round6b_results.json` 保存的 **C6（`N1`，`train` 擬合 54.21%）** 逐首預測做配對檢定：
   - 主檢定：以 `test` 30 個真實歌手群為重抽單位之配對 bootstrap 95% CI（固定種子 15、10,000 次有效重抽）；
   - 輔助對照：逐首 Exact McNemar p-value（偏樂觀，僅供對照早期報告 §5–§9f），以及拆分為「歌手見於 train（158 首、9 群）」與「未見歌手（270 首、21 群）」兩個子集。

**透明揭露**：
- 原 `data/test` 標籤在過去多輪已揭露（報告 §3.2），且 `blend_lin_xgb_bal` 的方法設計是在第 24–29 輪合併 543 群（含 `test`）的 CV 上選出的；因此 Part B 的 `test` 分數雖完全沒有用 `test` 訓練，仍屬於**已看過 `test` 之後的歷史基準對照檢核**，不宣稱為處女盲測。
- 歷史守門：從 `outputs/round6b_results.json` 讀入的 C6 逐首預測在 `data/test` 上須重現 `0.542056...`（232/428 首）。

## 判定原則

- **Part A（522 群 `train+valid` CV）**：主指標 `song_bacc`、副指標 `song_acc`；相對 `w4_duration` 報 95% 與 Bonferroni 99.17% 配對歌手區間（3 個主候選 × 2 指標）。
- **Part B（原 `test` 428 首／30 群）**：對 C6（54.21%）的配對差，須以**歌手層級配對 95% CI 下界 > 0** 才可視為在原 `test` 上達統計顯著提升；若 95% CI 仍含 0，誠實判為「點估計領先但不顯著（受限於 30 位歌手檢定力）」。
