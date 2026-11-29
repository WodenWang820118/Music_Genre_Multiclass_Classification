# 預先登記：第 6 輪 b——把「移除 title」套到 C5

登記時間：2026-11-28 13:57 (+08:00)，在任何本輪模型計算之前寫下。

使用者（2026-11-28）對「是否把『移除 title』套到 C5」與「是否 commit 並更新 README」的回答：「都要」。
依據：第 6 輪登記 §5.4——主路線（train-only 規則）在代理模型 S 上選中「移除 title」；套到 C5 需要另一份登記。

## 1. 登記當下已看過的資訊

- 第 6 輪的全部結果（`docs/report.md` §9e、§3.2 第 22–23 項）：在 S 上移除 title 的字元 n-gram，train CV 0.7180 → 0.7290（5/5）、LOCO 0.6255 → 0.6380、valid 0.6622 → 0.6867、**test 0.5537 → 0.5467**（p = 0.72）。增益來自 MLP（單模型 OOF 0.684 → 0.711）。
- C5 的全部結果（§9d）：train CV 0.7385（各 repeat 0.7389、0.7384、0.7421、0.7397、0.7335）、LOCO 0.6334、valid 0.6711、test 0.5421、train+valid 重訓 test 0.5631。
- 第 3 輪：qemb（tags 與 title 各自的 Qwen3 embedding 串接後做 PCA-64）加入 S\* 通過（+0.16 pt，4/5）。
- **尚未看過**：C5 的任何成員在沒有 title 時的結果。

## 2. title 進入 C5 的路徑

| 路徑 | 受影響的成員 |
|---|---|
| (a) `text` 矩陣中的 title 字元 n-gram TF-IDF（8000 維） | text_lr、mlp_qemb、moe（直接輸入）；tabm（`text` 的 SVD-64） |
| (b) text_lr 的 OOF 機率 | xgb_stack_qemb、tabpfn |
| (c) qemb：tags embedding（1024 維）與 title embedding（1024 維）串接後的 PCA-64 | mlp_qemb、xgb_stack_qemb |

xgb_audio 不使用任何文字特徵，不受影響。

## 3. 候選（2 個）

- **N1（只移除 n-gram）**：`text` 只留 tags 的 TF-IDF；`svd` 以 tags-only 的 `text` 重新擬合（`TruncatedSVD(64, random_state=0)` + `StandardScaler`，同 `explore.prepare`）；qemb 不變。這是第 6 輪發現的直接套用。
- **N2（移除所有 title 資訊）**：N1，另外 qemb 改為只用 tags embedding（快取陣列的前 1024 欄），`PCA(64, random_state=0)` + `StandardScaler` 只在 pool 上擬合（同 `explore4.add_round3_subset`）。
- 兩者都**不改**：C5 的超參數（xgb_audio t12、tabm t03、moe t09）、stacker C = 0.01、成員組成、切分、seed。xgb_audio 的輸入不變，沿用 C5 的快取。
- N2 與 N1 的 text_lr、tabm、tabpfn、moe 輸入相同，共用同一份結果；N2 只多訓練 mlp_qemb 與 xgb_stack_qemb。

## 4. 預期（先寫下）

- train CV：N1 高於 C5，但增益小於 S 上的 +1.1 pt（C5 有 xgb_audio、tabpfn、xgb_stack 等不直接吃 n-gram 的成員，stacker 已經部分繞開 MLP 的過擬合）。預期 +0.3 到 +0.8 pt，通過規則。
- N2 對 N1：方向不確定。title 的 embedding 是 64 維中的一部分，不像 8000 維 n-gram 那樣容易過擬合；預期差異在 ±0.2 pt 內。
- held-out：依第 6 輪與之前各輪，預期 **test 沒有可偵測的差異**。本輪的目的是把「同分布下能做到多少」補完整，並再驗證一次「train 上的改進帶不到 test」，不是為了提高 test。

## 5. 步驟與規則

### 5.1 `check`（不訓練、不讀 held-out 標籤）

- 從快取重算 C5 的 5 個 repeat 的 stack 分數（C = 0.01），須與 `outputs/tune_selection.json` 的紀錄相符（容差 1e-9）；C5 的 LOCO 須重現 0.6334（容差 1e-9）。
- N1、N2 的特徵形狀檢查：`text` 的欄數 = tags 詞彙數；`num`、`raw`、tags 的 TF-IDF 與 C5 的完全相同；N1 的 qemb 與 C5 相同；N2 的 qemb 是 64 維且不同於 C5。

### 5.2 `cv`（GPU；不讀 valid／test 標籤）

1. N1：以 5×5 CV 訓練 text_lr、mlp_qemb、xgb_stack_qemb、tabpfn、tabm（t03）、moe（t09）；xgb_audio（t12）用 C5 的快取。N2：再訓練 mlp_qemb 與 xgb_stack_qemb。
2. 每個候選的 stack 分數 = 與 C5 相同的巢狀 CV（LR stacker、C = 0.01、`StratifiedKFold(5, shuffle=True, random_state=100 + r)`）。
3. **通過** = 平均高於 C5 **且**至少 4/5 個 repeat 較高（各輪的規則；本輪只有 2 個候選，不另外加嚴）。
4. 選擇：沒有通過 → 維持 C5。一個通過 → 選它。兩個都通過 → 選平均較高者（相同則選 N1，改動較小）。
5. **LOCO 關卡**（與各輪相同：`KMeans(10, n_init=10, random_state=0)` 聲音分群、`GroupKFold(5)`、stacker C = 0.01）：被選中候選的 LOCO 分數不得低於 C5 的 0.6334。不通過時，若另一個候選也通過了第 3 步，改檢查它；都不通過 → 維持 C5。
6. 寫出 `outputs/round6b_selection.json`，包含兩個候選的各 repeat 分數、各成員的單模型 OOF 分數、LOCO、最終選擇。

### 5.3 `final`（讀 valid／test 標籤，只執行一次）

- 報告 C5、N1、N2 三者的 valid／test accuracy、test macro-F1、bootstrap 95% CI，以及 N1、N2 各自對 C5 的 exact McNemar（依 §3.1 規則 4，所有登記的配置都報告，不只被選中的）。
- C5 的 held-out 機率由快取重建，valid／test 準確率須等於紀錄（0.6711／0.5421）。
- 讀標籤前先建立「已開始」標記 `outputs/round6b_final.started`；標記之前先載入所有不含標籤的檔案，並以隨機假標籤把組裝、JSON 與摘要完整跑過一次。
- valid 已在第 5 輪用於訓練 stacker、在第 6 輪用於選擇特徵子集，不是乾淨的 held-out；本輪不用 valid／test 的標籤做任何選擇。

### 5.4 `refit`（只在有候選被採用時；只執行一次）

- 被採用的候選以 train+valid 為訓練池重訓（與各輪相同的研究對照；xgb_audio 用 C5 重訓時的快取）→ test accuracy、macro-F1、CI；與 C5 的重訓（0.5631）並列。標記 `outputs/round6b_refit.started`。

### 5.5 對最終模型的影響

- 候選通過 5.2 的 CV 規則與 LOCO 關卡 → 主路線的最終模型改為它（記為 **C6**），不論 held-out 結果如何（選擇只由 train 決定，與各輪相同）。
- 否則最終模型維持 C5。

## 6. 執行規則

- `cv` 的程式路徑不得載入 valid／test 的標籤檔（以標籤檔防火牆強制）。
- `selftest`（CPU、合成資料）：特徵轉換、選擇規則、held-out 報告的組裝與寫檔、標記；真實執行前必須通過，並以 `&&` 串接。
- 快取：`outputs/cache/explore/` 下以新的 tag 開頭（N1：`nt_*`、`ntloco_*`、`nttv_*`；N2：`na_*`、`naloco_*`、`natv_*`），不覆寫任何既有快取。
- 各輸出檔記錄本登記與程式的 sha256。獨立審查在 `final` 之前完成。
- GPU（RTX 4060），同時只跑一個 Python。預估：`cv` 約 100 分鐘（tabpfn 每個 repeat 約 8 分鐘），`refit` 約 70 分鐘。
- 輸出：`outputs/round6b_selection.json`、`outputs/round6b_results.json`、`outputs/round6b_summary.md`、`outputs/round6b_refit.json`、`outputs/round6b_log.txt`。

## 7. 本輪不做的事

- 不重新調整超參數或 stacker 的 C（C5 的設定是在含 title 的特徵上調出來的；重調會把「移除 title」與「重調」混在一起）。
- 不嘗試第 6 輪的其他配置（它們都沒有通過 train 規則）。
