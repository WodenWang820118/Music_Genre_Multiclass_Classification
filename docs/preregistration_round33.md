# 第 33 輪預先登記（規劃稿，尚未執行）：最終輕量收尾——融合校準、`TabPFN v2 (n_estimators=4)` 精煉與圖表更新

- **規劃日期**：2026-11-30（狀態：**已規劃、尚未執行**）
- **定位**：本研究在現有資料集上的**正式最終收尾輪**。歷經第 1–32 輪，純原欄位四家族 GPU 集成 `blend_all4_gpu`（`LR + XGB + TabPFN v2 + TabM`）已於 522 群未見歌手 CV 達成 `song_bacc 57.02% / song_acc 60.73% / macro-F1 57.12%`，並於外部 Tagtraum 1,201 位全新歌手達 `47.62% bacc / 43.38% acc / 29.80% macro-F1`。為避免在 522 位獨立歌手上過度搜尋樹深度或神經網路超參而過擬合，本輪**不做**大規模 `XGBoost / TabM` 網格搜尋，只執行兩項低變異、高性價比的最終收尾，並更新全系列總結圖表。

---

## 1. 嚴格紀律（沿用第 31–32 輪）

1. **100% 純原欄位訓練與推理**：所有模型、前處理、溫度校準與融合權重均**嚴禁**存取 `group` 欄位（不使用外部歌手權重、歌手 IDF 或歌手內折）。
2. **選模零 `test` 參與**：`data/test` 絕不進入 CV、校準或權重擬合；外部 522 歌手群號僅用於外層 5 折評估切分與成對歌手自助法信賴區間。
3. **重用第 32 輪基底快取**：第 32 輪已在 `outputs/cache/round32_gpu/` 完整保存 `cv_repeat_{0..4}.npz`、`test_train_only.npz`、`test_train_valid.npz`、`ext_tagtraum.npz`（含 `pure_lr_yj_bal`、`pure_xgb_bal`、`pure_tabpfn_bal`、`pure_tabm_bal`），可大幅節省重算時間；**切勿刪除該快取目錄**。

---

## 2. 執行階段與候選設計

### 基準線（Anchor）
- `blend_all4_gpu`（第 32 輪冠軍）：`0.25 * (lp_lr + lp_xgb + lp_tabpfn_e1 + lp_tabm)`，522 群 CV 為 `57.02% bacc / 60.73% acc / 57.12% macro-F1`。

### 階段 A：低自由度融合方式與溫度校準（純 CPU／輕量，約 5–10 分鐘）
目的：檢驗四家族的機率銳利度差異（如 `TabPFN v2` 合併 `merged_bacc 69.02%` 最高但單曲 `acc` 偏保守）是否可透過無調參聚合規則或零洩漏校準再取增益。

1. `blend_all4_prob_avg`（**零參數、直接讀第 32 輪快取，約 10 秒**）：改以機率空間等權算術平均 `0.25 * (p_lr + p_xgb + p_tabpfn + p_tabm)`（對比 log-prob 幾何平均）。
2. `blend_all4_zscore_lp`（**零參數、直接讀第 32 輪快取，約 10 秒**）：將各模型每首歌的 8 維 log-prob 各自做零均值／單位標準差正規化後再等權相加，消除不同模型溫度尺度差異而不擬合任何標籤參數。
3. `blend_all4_temp_simplex`（**零洩漏巢狀校準，僅當需要學習權重時執行**）：
   - **防洩漏鐵則**：**嚴禁**直接拿同一 repeat 的其餘 4 折 OOF 擬合權重（因該 OOF 的模型訓練過外層 `te`）。
   - 正確做法：在每個外層訓練折 `tr` 內切出 15% `StratifiedShuffleSplit` 內部驗證集（或 3 折 `StratifiedKFold`），用 `tr_in` 擬合 4 個基底模型並於 `va_in` 產出嚴格折內 OOF，僅於 `va_in` 以 L2 正則化（懲罰偏離 `T=1` 與均勻權重 `0.25`）最小化類別平衡 NLL，學出 4 個溫度 $T_m > 0$ 與 4 個非負權重 $w_m \ge 0, \sum w_m = 1$（共 7 自由度），再套用至全 `tr` 擬合後的模型預測 `te`。

### 階段 B：`TabPFN v2` 多估計器精煉（RTX 4060 GPU，約 45–50 分鐘）
目的：第 32 輪因關機時限將 `TabPFN v2` 設為 `n_estimators=1`；本階段恢復官方建議的 `n_estimators=4` 以降低單次特徵排列變異，並直接重用第 32 輪已快取之 `pure_lr_yj_bal`、`pure_xgb_bal`、`pure_tabm_bal`（**只重跑 `TabPFN v2`，每折約 100 秒 × 25 折 ≈ 42 分鐘 ＋ Part B/C 約 5 分鐘**）。

4. `pure_tabpfn_e4_bal`：`TabPFNClassifier(ModelVersion.V2, device="cuda", n_estimators=4, balance_probabilities=True, random_state=seed)` 單模對照。
5. `blend_lr_xgb_tabpfn_e4`：`(lp_lr + lp_xgb + lp_tabpfn_e4) / 3`。
6. `blend_all4_gpu_e4`：`0.25 * (lp_lr + lp_xgb + lp_tabpfn_e4 + lp_tabm)`。
7. `blend_all4_gpu_e4_bestA`：若階段 A 有候選通過門檻，將該聚合／校準規則套用至 `e4` 版本（條件式，未通過則不計入多重檢定分母）。

### 階段 C：全系列視覺化圖表最終更新（純 CPU，約 1 分鐘）
- 更新 `scripts/make_figures.py`，將第 30–33 輪（零 `test` 522 群純原欄位進展：`51.13% → 56.05% → 57.02% → 第 33 輪最終值` 與外部 Tagtraum 遷移曲線）整合進 `outputs/figures/fig1`–`fig4`，並目視檢查無文字重疊後入庫。

---

## 3. 預先登記檢定與通過門檻

- **主選模（Part A：522 群 `train+valid` 5×5 CV，對照 `blend_all4_gpu`）**：
  - 10,000 次配對歌手自助法，對實際測試之 $K$ 個候選 × 2 指標（`song_bacc`, `song_acc`）採 Bonferroni 校正（雙尾個別信賴水準 `1 - 0.05 / (2K)`）。
  - **通過門檻**：滿足以下任一條件且 `song_macro_f1` 不退步（`Δ ≥ 0`）：
    - `song_bacc` 5/5 repeats 皆為正且 Bonferroni CI 下界 `> 0.00`；或
    - `song_bacc` 與 `song_acc` 點估計皆 `≥ 0`（至少 4/5 repeats 為正），且至少一項 Bonferroni CI 下界 `> 0.00`。
- **外部遷移驗證（Part C：Tagtraum 2,296 首 / 1,201 未見歌手，僅用純 `train` 擬合）**：
  - 檢驗勝出候選相對於 `blend_all4_gpu`（`47.62% bacc / 43.38% acc / 29.80% macro-F1`）是否維持或再提升。
- **原始 `data/test` 輔助紀錄（Part B：428 首 / 30 歌手）**：
  - 記錄純 `train` 與純 `train+valid` 擬合分數（對照 C6 `54.21%` 與 `blend_all4_gpu` `55.84%`），不用於選模，不在 30 位歌手上宣稱單獨顯著。

---

## 4. 停止條件與收尾承諾

- 無論本輪候選是否超越第 32 輪的 `blend_all4_gpu`，**第 33 輪完成後即正式結束本資料集之建模實驗**（不再對 522 位歌手進行細碎調參），以最終勝出模型與更新後的 `docs/report.md`、`README.md`、`outputs/figures/` 作為完整結案版本。

## 5. 下次開機建議執行順序

1. 先實作並執行階段 A 的零參數快取驗證（`blend_all4_prob_avg`、`blend_all4_zscore_lp`，約 1 分鐘），確認尺度校準方向。
2. 視時間預算（預留約 55 分鐘 GPU）執行 `scripts/round33.py selftest` → `scripts/round33.py final`（完整涵蓋階段 A/B，並自動逐折快取至 `outputs/cache/round33_gpu/`）。
3. 更新 `scripts/make_figures.py` 重繪 4 張總結圖表，完成 SHA-256 與隱私掃描後 `commit + push`。
