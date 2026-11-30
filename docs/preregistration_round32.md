# 第 32 輪預先登記：100% 純原欄位 GPU 表格模型（TabPFN v2 + TabM）對決第 31 輪冠軍

- **日期**：2026-11-30
- **研究問題**：在第 31 輪建立的 **100% 純原欄位規則**（訓練與推理皆零外部歌手分組、CV 與選模零 `test` 參與、去 `title`、加 `duration`、折內 `Yeo-Johnson`、歌曲層級類別平衡）與 **157 維純密集特徵**（149 維 Yeo-Johnson 連續特徵 + 8 維折內 3 折歌詞 OOF log-prob）下，將現代 GPU 表格模型 **`TabPFN v2`**（預訓練表格基礎模型）與 **`TabM`**（參數共享批次集成深層表格模型）單獨或融入集成後，能否在未見歌手泛化上顯著超越第 31 輪 CPU 冠軍 `pure_blend_bal`（`song_bacc 56.05%` / `song_acc 60.24%`）？
- **硬體與時間控管**：NVIDIA GeForce RTX 4060 Laptop GPU（8.59 GB VRAM）。實測 1 折 `TabPFN v2 (n_estimators=1)` 約 25 秒、`TabM (k=32)` 約 8–12 秒，預計全流程約 20–25 分鐘內完成，並於 `outputs/cache/round32_gpu/` 保留每 repeat 快取。

## 1. 基準線與候選模型（全部 100% 禁止存取 `group` 欄位）

### 基準線（Anchor）
- `pure_blend_bal`：沿用第 31 輪完全相同之 `0.5 * lp(pure_lr_yj_bal) + 0.5 * lp(pure_xgb_bal)`（CPU `hist`, `n_jobs=8`），確保與第 31 輪數值精確對齊。

### 5 組預先登記 GPU 候選（零 `test` 調參）
1. `pure_tabpfn_bal`：`TabPFNClassifier`（`ModelVersion.V2`, `device="cuda"`, `n_estimators=1`, `balance_probabilities=True`, `random_state=seed`），輸入 157 維折內純密集特徵。
2. `pure_tabm_bal`：`TabM`（`device="cuda"`, `PiecewiseLinearEmbeddings(n_bins=48, d_embedding=16, activation=False, version="B")`, `k=32`, `lr=2e-3`, `wd=3e-4`, `bs=256`, `max_epochs=100`, `patience=15`，類別平衡交叉熵損失，且 **early stopping 僅使用外層訓練折內部切出的 10% `StratifiedShuffleSplit` 驗證集**，絕不觸碰外層評估折）。
3. `blend_lr_tabpfn`：`0.5 * lp_lr + 0.5 * lp_tabpfn`（等權 log-prob 融合）。
4. `blend_lr_xgb_tabpfn`：`(lp_lr + lp_xgb + lp_tabpfn) / 3`（三家族等權融合：線性 + GBDT + Tabular Foundation Model）。
5. `blend_all4_gpu`：`0.25 * (lp_lr + lp_xgb + lp_tabpfn + lp_tabm)`（四家族等權融合：線性 + GBDT + TabPFN v2 + TabM）。

## 2. 評估協議與通過門檻

- **Part A（主選模：`train+valid` 522 歌手群組 5×5 分層 CV，零 `test`）**
  - 外部歌手分組僅用於切分外層 5 折與成對歌手自助法（10,000 次抽樣），絕不進入任何訓練或特徵建構函數。
  - 以 `pure_blend_bal` 為對照，對 5 組候選 × 2 項核心指標（`song_bacc`, `song_acc`）共 10 次檢定採 Bonferroni 校正（個別雙尾 99.5% 區間，`α/20 = 0.0025`）。
  - **通過升級門檻**：滿足以下任一條件且 `song_macro_f1` 不退步（`Δ ≥ 0`）：
    - `song_bacc` 5/5 repeats 皆為正且 Bonferroni 99.5% CI 下界 `> 0.00`；或
    - `song_bacc` 與 `song_acc` 點估計皆 `≥ 0`（至少 4/5 repeats 為正），且其中至少一項 Bonferroni 99.5% CI 下界 `> 0.00`。
  - 若多組通過，以 `song_bacc` 最高者為勝出模型（平手時取 `song_acc` 較高者）。
- **Part C（獨立外部遷移驗證：Tagtraum CD2C 2,296 首 / 1,201 位未見歌手）**
  - 僅以純原欄位 `train` 擬合全部模型，於凍結的 Tagtraum 2,296 首上驗證相對於 `pure_blend_bal`（`48.03% bacc / 42.33% acc`）是否同步提升（10,000 次歌手自助法）。
- **Part B（原始 `data/test` 428 首 / 30 位歌手輔助紀錄）**
  - 分別記錄純 `train` 與純 `train+valid` 擬合後對原始 `data/test` 的表現（對照 C6 `54.21%` 與 `pure_blend_bal`），**不用於選模，且不在 30 位歌手上過度宣稱統計顯著**。
