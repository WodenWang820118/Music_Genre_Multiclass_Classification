# 預先登記：錯誤分析輪（解釋用，不做模型選擇）

登記時間：2026-11-27 15:25 (+08:00)，在任何本輪分析執行之前寫下。

使用者（2026-11-27）：「之前會常常碰到一個議題，例如次數少的銀行詐領的預測。那個做法有助於我們往下一步的研究方向走嗎?」→ 同意以「漂移」工具箱（異常偵測＋選擇性預測）為主、「稀少」為次的錯誤分析（「好」）。

## 目的

回答報告的核心問題「瓶頸在模型還是在分布偏移」，並量化偏移的代價。**本輪不訓練新模型、不改變任何選擇**；主路線最終模型維持第四輪選定的 C4 = C3 + M5（C3 = S\* + qemb）。

## 登記當下已看過的資訊

- 所有輪次的 valid／test 準確率、CI、McNemar（見 `docs/report_draft.md` §3.2 揭露清單第 1–17 項），包含 C4 的 valid 0.6533 / test 0.5514、train+valid 重訓 test 0.5584。
- v1 在 test 上的逐類 precision／recall（`outputs/run_log.txt`）：jazz recall 0.194、classic pop and rock 0.297、punk 0.475、dance 0.500、metal 0.571、soul 0.585、folk 0.740、pop 0.932；train 類別比例（jazz 3.9% 最少、classic pop and rock 21.2% 最多）。
- adversarial AUC（audio+meta）：train↔valid 0.806、train↔test 0.826、valid↔test 0.851。
- **尚未看過**：C4 的逐類結果、混淆矩陣、任何「相似度 × 正確率」的關係。

## 資料

- C4（train-only 擬合）在 valid 與 test 上的逐首機率。若 `explore4.py final` 未存逐首預測，以相同快取與相同程式（`explore.fit_stack` 路徑）重建，並**必須逐位重現已記錄的 valid 0.6533 / test 0.5514**（不重現即中止；重建不算新的 held-out 抽樣）。
- 比較用：v1（`outputs/test_predictions_train.csv`）與 C3 的逐首預測（同樣須重現 0.6733 / 0.5444）。
- C4 的 train OOF 機率（5 個 repeat 平均）作為「同分布」參照。

## 分析

### A1 逐類與混淆（描述）

C4 在 valid、test 上的逐類 precision／recall／F1、混淆矩陣（計數與列正規化），以及 train OOF 的同一表格；最常見的 5 組混淆對。與 v1 的逐類 recall 並列（描述，不檢定）。

### A2 相似度與正確率（**主要假說**）

- **相似度分數 t(x)**（只用特徵、不用標籤）：以 audio+meta 的 151 個 quantile 欄位（`feats["num"][:, :N_AUDIO_META]`）訓練 domain classifier 區分「train」與「目標 split」，
  XGBoost（`train.XGB_PARAMS`、`n_estimators=300`、`device="cpu"`、`n_jobs=8`、`random_state=0`，不 early stop），5 折 cross-fitting（`StratifiedKFold(5, shuffle=True, random_state=0)`，依 domain 分層）。
  目標列的 t(x) = 1 − P̂(目標 | x)（越大越像 train）。valid、test 各自與 train 配對、各算一次。
- **H1（主要，單尾）**：在目標 split 上，t(x) 與 C4 的正確與否（0/1）呈正相關。檢定：Spearman ρ，置換檢定 10,000 次（`np.random.default_rng(0)`），單尾 p。
  **test 與 valid 各自檢定；只有兩者皆 p < 0.05 才寫成「準確率隨與 train 的相似度上升」**；只有一個成立寫成「部分支持」；皆不成立寫成「錯誤無法由相似度解釋」。
- 描述：依 t(x) 五分位的準確率（各附 bootstrap 95% CI，10,000 次，`default_rng(0)`）；risk–coverage 曲線（依 t(x) 與依信心 c(x) = 最大後驗機率兩種排序，coverage 10%–100%，每 10%）與 AURC；
  logistic regression：正確 ~ 標準化 t(x) + 標準化 c(x)（statsmodels 或 sklearn 無正則化），係數附 bootstrap CI。
- 參照：C4 train OOF 準確率（非 balanced）與「test 最像 train 的 20%」的準確率並列（描述）。

### A3 先驗偏移的份額（描述）

把 C4 的 train OOF 逐類 recall 依 **test 的類別比例**重新加權，得到「同分布模型在 test 類別組成下的預期準確率」；與 test 實際準確率的差，視為類別先驗以外（共變量／概念偏移）造成的落差。valid 同理。（使用 test／valid 標籤計數；已在揭露清單第 2、7 項。）

### A4 類別 × 相似度（描述）

各真實類別在 test 中的 t(x) 分布（平均、四分位數），以及各類在 t(x) 上、下半部的 recall。用來判斷低 recall 類別（classic pop and rock、metal、punk）是否集中在不像 train 的區域。

### A5 稀少類別（次要，描述）

jazz and blues：train OOF recall 與 test recall、被誤判成哪些類別。若把 jazz recall 提高到 train OOF 的水準，test 準確率的上限增益（純計算）。

## 修訂 1：實作解讀（2026-11-27 15:40 (+08:00)，在 `run` 之前；`reproduce` 已重現 C4 0.6533 / 0.5514、C3 0.6733 / 0.5444）

〔時間更正 15:49：本節原寫「16:05」，是撰寫者未查時鐘的錯誤；檔案實際寫入時間為 15:40:03（`analysis_inputs.npz` 建立於 15:38:59），由獨立審查發現。內容未變。〕

1. C4 的 train OOF = 每個 repeat 選擇時的 stacker 巢狀 CV 預測（`StratifiedKFold(5, shuffle=True, random_state=100+r)`），5 個 repeat 平均。
2. 快取只讀不訓練；缺快取即中止。
3. Domain classifier：`tree_method="hist"`、不加樣本權重。
4. 置換檢定：打亂正確與否向量；p = (1 + #{置換 ρ ≥ 觀察 ρ}) / 10001；每個 split 各用新的 `default_rng(0)`。
5. 五分位：依 t(x) 排名等分（Q1 = 最不像 train）；bootstrap 與 `explore.ci95` 相同抽樣方式。
6. Risk–coverage：取前 ceil(p% · n) 首；AURC = k = 1..n 的平均風險；另報 oracle AURC。
7. statsmodels 未安裝 → sklearn `LogisticRegression(penalty=None)`；z 每個 split 標準化一次；bootstrap 重抽列。
8. 混淆對為有序的（真→預測）格子；A1 另列 C3 的逐類 recall。
9. A3 分解：實際 − train OOF =（先驗重新加權後的預期 − train OOF）〔先驗〕+（實際 − 預期）〔先驗以外〕。
10. A2 的參照、A4、A5 只用 test；A4 以 test 全體排名分成上下各 214 首；A5 的上限增益 = (OOF recall − test recall) × n_jazz / n_test，不截斷。
11. `run` 先擬合不用標籤的 domain classifier，再寫入「已開始」標記，之後才讀 valid／test 標籤；任何輸出已存在即拒絕。

## 修訂 2：2026-11-27 15:50 (+08:00)，在 `run` 之前（依獨立審查）

1. **A2 的 logistic regression 改用排名轉換的共變量為主**：domain classifier 的類別極不平衡（train 7678 對目標 450／428），t(x) 大多集中在 1 附近、左偏，線性 z(t) 會低估 t 的效果。
   主要：正確 ~ z(rank t) + z(rank c)（排名百分位再標準化）；次要（並列報告）：原定的 z(t) + z(c)。H1、五分位、risk–coverage 都只用排名，不受影響。
2. t(x) 的平均與四分位數（A2、A4）只能在同一 split 內比較；valid 與 test 的 t 來自不同分類器，跨 split 只做定性比較。
3. 紀錄完整性：輸出內容全部建好後才寫檔；「已開始」標記之後的任何失敗都把 traceback 寫入 log 再拋出；標記內記錄本文件與程式的 sha256；守門條件改為明確的 raise（不用 assert）；記錄 lbfgs 迭代上限是否被觸及；逐首輸出附 trackID。

## 修訂 3：第一次執行失敗與重跑（2026-11-27 15:59 (+08:00)）

- **第一次執行**（「已開始」標記 15:53:32）在**全部分析算完之後**、組裝結果 JSON 時以 `NameError: npz_sha`（變數作用域錯誤：在 `stage_run` 定義、在 `after_marker` 使用；修訂 2 第 4 點加入雜湊時引入）中止，沒有寫出結果檔與摘要。
- **已看到的數字**（第一次執行的 log）：domain AUC train↔valid 0.8056、train↔test 0.8298；H1：valid ρ = −0.1792（單尾 p = 1.0000）、test ρ = −0.2268（單尾 p = 1.0000）；措辭規則 →「錯誤無法由相似度解釋」。其餘結果（A1、A3–A5、五分位、risk–coverage、迴歸）未出現在 log、未被看過。
- **處理**：只修正該變數（改用標記內已記錄的 `inputs_sha256`），分析程式其餘不變；以合成資料完整 dry run 驗證組裝與寫檔。第一次執行的標記與 log 改名保存為 `outputs/analysis_errors_attempt1.started`、`outputs/analysis_errors_attempt1_log.txt`（不刪除）。
- **重跑條件**：本分析為確定性計算（CPU XGBoost、固定 seed 的置換與 bootstrap），重跑**必須**逐字重現上列 AUC 與 ρ／p；若不一致，兩次結果都報告並以第一次為準。重跑不是新的抽樣，不得因結果而修改任何分析。

## 規則

- 本輪的結果**不得**用來改變任何模型、特徵、超參數或選擇；任何由本輪產生的新想法，若要測試，需另行預先登記並揭露本輪結果。
- 唯一的假說檢定是 A2 的 H1（valid、test 各一次）；其餘皆為描述，不報 p 值。
- 程式只執行一次；輸出 `outputs/analysis_errors.json` 與 `outputs/analysis_errors_log.txt`，已存在即拒絕覆寫。
- CPU 執行；不需 GPU。
