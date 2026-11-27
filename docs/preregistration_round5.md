# 預先登記：第五輪（用 valid 標籤做領域校正＋偏移診斷）

登記時間：2026-11-27 16:13 (+08:00)，在任何本輪計算之前寫下。

使用者（2026-11-27）：「可以開始做後續分析。看有無辦法增加整體預測能力。」
（超參數調整依使用者指示仍留到最後收尾，不在本輪。）

## 登記當下已看過的資訊

- 所有輪次的 valid／test 結果（`docs/report.md` §3.2 揭露清單），包含 C4 = S\*+qemb+M5：valid 0.6533 / test 0.5514，train+valid 重訓 test 0.5584。
- 錯誤分析（`outputs/analysis_errors_summary.md`）的全部結果：H1 反向（越像 train 越錯）、先驗以外的落差 −17.1 pt、C4 在 valid／test 的逐類 recall 與混淆矩陣（例如 test 的 jazz 有 47% 被判成 classic pop and rock）、依信心的 risk–coverage。
- 轉導路線（只用無標籤目標特徵）全部未通過。

## 動機

錯誤分析指向標籤條件偏移（P(y|x) 在 train 與目標 split 之間不同）。若如此，只用 train 的改進無法轉移；唯一的槓桿是**其他領域的有標籤資料**。valid 是現有唯一的這種資料（與 train 偏移 AUC 0.81；與 test 也偏移 AUC 0.85，所以不保證轉移到 test）。
第二輪與之後的「train+valid 重訓」只把 valid 當成多 450 筆、權重相同的訓練列；本輪測試**在 stacker 層提高 valid 的權重**，讓最後一層學習新領域的「基底模型輸出 → 標籤」對應。

## B：stacker 層的領域校正（改善，唯一的選擇）

- **基底模型**：C4 的 6 + 1 個基底模型，**只用 train 訓練**（沿用快取：train OOF 以 5 個 repeat 平均、valid／test 為 25 個 fold 模型平均，與 `explore.fit_stack` 相同）。
- **stacker**：與 C4 相同的 LR（C=0.05、`class_weight="balanced"`、max_iter=5000），輸入為各基底模型的 log-prob（`train.stack_features`）。
  訓練資料 = train OOF 列（樣本權重 1）＋ valid 列（樣本權重 w）。
- **候選 w**：w = 0（= C4 的 stacker，對照）、1、4、**21**（≈ 7678 / 360：valid 訓練部分的總權重 ≈ train 總權重）、**∞**（只用 valid 列）。
- **選擇用的 valid 內部 CV**：`RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=7)` 在 valid 的 450 列上；每一折以「train OOF ＋ valid 的訓練部分（權重 w）」擬合 stacker，預測 valid 的留出部分；每個 repeat 合併 5 折得到一個 accuracy。
- **規則**：候選須在 5 個 repeat 的平均 **accuracy** 高於 w = 0，**且**至少 4/5 個 repeat 較高；通過者取平均最高者（平手取較小的 w）。沒有候選通過 → 第五輪的 B 結論為「維持 C4」。
- **最終（只跑一次）**：以 train OOF ＋ **全部** valid 列（選定的 w）擬合 stacker，預測 test；報告 test accuracy、macro-F1、bootstrap 95% CI，McNemar 對 C4（train-only）與對 C4 train+valid 重訓（`outputs/explore4_results_Sstar+qemb.json` 的重訓預測若未存逐首結果，則只報告 C4 train-only 的 McNemar 並註明）。
  不論是否通過，都在 test 上報告 w = 0 與選定 w（若通過）；未通過時只報告 w = 0（即已知的 C4）。
- 次要描述：選定 w（或 w = 21，若沒有通過）在 valid 內部 CV 上的逐類 recall 變化。

## A：偏移診斷（描述，不參與選擇）

### A1 條件偏移檢驗：加入 y 是否幫助區分 domain

- domain classifier：與錯誤分析 A2 相同的 XGBoost（`train.XGB_PARAMS`、`n_estimators=300`、CPU、`n_jobs=8`、`random_state=0`、5 折 cross-fitting `StratifiedKFold(5, shuffle=True, random_state=0)` 依 domain 分層）。
- 兩個版本：輸入 x（151 個 audio+meta 欄位）與 x + onehot(y)。**先以類別權重讓兩個 domain 的類別比例相同**（目標 split 的列乘上 p_train(y) / p_target(y)；用於訓練與 AUC 計算），排除純先驗偏移。
- 比較：train↔valid、train↔test、valid↔test。報告兩個 AUC、差值與 bootstrap 95% CI（10,000 次，`default_rng(0)`，對列重抽、模型不重訓、只重算加權 AUC）。
- 解讀規則：若差值的 CI 不含 0 且為正 → 「加入標籤後 domain 更可區分，支持 P(y|x) 不同」；否則 → 「無法支持」。

### A2「越像 train 越錯」的混淆檢查

- 局部難度 d(x)：每首目標歌曲在 train 中（151 欄、歐氏距離）的 k=25 個最近鄰的曲風分布熵（只用 train 標籤）。
- 在 valid、test 上：正確 ~ z(rank t) + z(rank c) + z(rank d)（無正則化 logistic regression，bootstrap 95% CI，10,000 次），t、c 與錯誤分析相同（由 `outputs/analysis_errors.json` 的逐首值讀入，不重算）。
- 解讀規則：若 t 的係數仍為負且 CI 不含 0 → 「反向關係無法由 train 的局部難度解釋」；否則 → 「反向關係可能來自落在曲風重疊的密集區域」。
- 參照：train OOF 上 正確 ~ z(rank d)（看局部難度本身的效果）。

## 修訂 1：實作解讀（2026-11-27 16:41 (+08:00)，在 `cv`／`final`／`diag` 之前；只跑過合成資料的 selftest 與 dryrun）

1. w = 0 即 C4 的 stacker（不含 valid 列），擬合一次、各折共用；w = ∞ 為只用 valid 列（權重 1）；w = 1、4、21 以 `sample_weight` 傳入（sklearn 1.9.1 中 `class_weight="balanced"` 加樣本權重，與列複製一致）。
2. 「較高」與平手以正確歌曲的整數個數比較。
3. C4 重現檢查：w = 0 的 valid／test 機率須與 `outputs/analysis_inputs.npz` 的 C4 機率一致（容差 1e-12、argmax 相同）；`cv` 只檢查 valid 0.6533，test 0.5514（含 macro-F1 0.5594 與 CI）只在 `final` 的標記之後檢查。
4. 逐類 recall 的次要描述在 `cv` 中計算，5 個 repeat 平均。
5. C4 train+valid 重訓沒有存逐首預測（`outputs/` 只有 v1 與第二輪重訓的 CSV）→ 只報告對 C4 train-only 的 McNemar，並註明。
6. A1 的每一對中，第一個 split 為參照（權重 1），第二個為目標（乘 p_參照(y) / p_目標(y)）；bootstrap 對該對的合併列重抽。
7. A2：x 為 `analysis_inputs.npz` 的 151 個 quantile-normal 欄位；熵以 nats 計；train 列用 leave-one-out 鄰居；train OOF 參照只報點估計；另報 Spearman(t, d)、(c, d) 作描述；以 `analysis_errors` 的 logistic 係數重現作為守門。
8. `diag` 有自己的「已開始」標記；把 A 加入 `round5_results.json`，以原子替換重寫摘要，並檢查 B 段不變。
9. 順序強制：`cv`／`final`／`diag` 只在 `outputs/round5_selftest.json` 與 `outputs/round5_dryrun.json` 存在、且其中的程式與本文件 sha256 相符時執行；無標籤階段以攔截 `pandas.read_csv` 阻擋讀取標籤檔。

## 修訂 2：2026-11-27 16:55 (+08:00)，在 `cv`／`final`／`diag` 之前（依獨立審查）

〔時間更正 17:12：原寫「16:56」；檔案實際寫入時間為 16:55:34，依檔案時間更正。內容未變。〕

審查結論：無必修 bug、無 held-out 標籤影響選擇或擬合的路徑；以真實快取重建的 w = 0 機率與 C4 完全相同（差 0.0）。審查只用合成資料與阻擋 valid／test 標籤的檢查。

1. **A1 加入 placebo 對照**：合成資料顯示原檢定在「無條件偏移」時有負向偏差（one-hot 欄位過擬合）且檢定力低。
   新增第三個版本 x + onehot(y_perm)（y 在**各 domain 內**隨機打亂，`default_rng(0)`，同樣的類別先驗均等權重）。
   **主要比較改為 AUC(x + y) − AUC(x + y_perm)**（bootstrap 95% CI，同一組重抽列）；原本的 AUC(x + y) − AUC(x) 並列為次要。
   解讀規則：主要差值的 CI 不含 0 且為正 →「加入真標籤後 domain 更可區分，存在**超出純類別先驗偏移的偏移**（與 P(y|x) 不同一致）」；否則 →「無法支持（不代表不存在；此檢定保守、檢定力低）」。CI 為負不做解讀。
   CI 只反映列的重抽，不含模型重訓的變異，報告時註明。
2. **final 的無標籤檢查移到標記之前**：w = 0 的 test 機率與 `analysis_inputs.npz` 的比對（容差 1e-12、argmax 相同）不需要標籤，改在建立「已開始」標記之前執行。
3. **final 重新推導選擇**：以 `round5_selection.json` 中逐 repeat 的正確數重新套用選擇規則，必須與記錄的選擇相同。
4. **寫檔安全**：標記之前檢查不存在殘留的 `.tmp`；標記之後若寫檔失敗，把記憶體中的 JSON 與摘要另存為 `*.failed.json`／`*.failed.md` 再拋出。
5. `diag` 讀取逐首「C4 是否答對」（由 held-out 標籤衍生）的步驟移到 `diag` 的標記之後。
6. 報告須註明：final 中 w = 21 時 valid 的總權重（9450）大於 train（7678），與 CV 中（valid 訓練部分 360 列 × 21 ≈ 7560）約略相等的設計略有不同；5 個 repeat 重切同一組 450 列，彼此相關，證據力有限。

## 修訂 3：2026-11-27 18:33 (+08:00)，在 `cv`／`final`／`diag` 之前（本輪尚未對真實資料做任何計算；`outputs/` 沒有任何 round5 檔案）

1. **A（A1、A2）移出本登記與 `round5.py` 的真實資料執行。**
   原因：修訂 2 的 A1 placebo 設計在合成資料的虛無情境（沒有條件偏移）下不成立。
   類別比例相同＋共變量偏移時，5 次中 4 次主要差值的 CI 為正（偽陽性）；只有先驗偏移時主要差值恆為負（y_perm 在真標籤的權重下保留各 domain 的類別組成）。
   這是實作時 selftest 的「null characterisation」以合成資料發現的，沒有用到任何真實資料。
2. A 改在另一份登記 `docs/preregistration_round5_diag.md` 與程式 `round5_diag.py` 進行。
   A1 重新設計，且須先在合成資料上驗證虛無情境下的偽陽性率，才可對真實資料執行；A2 的定義沿用本文件（含修訂 1 第 7 點、修訂 2 第 5 點）。
   本文件中 A1 的兩版解讀規則（原版與修訂 2 第 1 點）作廢，不會對真實資料執行。
3. `round5.py diag` 對真實資料一律拒絕執行。
   `diag` 的程式碼保留，只供 `dryrun` 的合成端到端檢查使用（避免改動已審查的 B 路徑）；`final` 的結果檔與摘要把 A 標為「移至 `round5_diag.py`」。
4. B（候選、選擇規則、最終步驟）完全不變。本文件的執行順序改為 selftest → dryrun → cv → final。
   A 仍在 B 的 `final` 之後才執行，輸出寫入 `outputs/round5_diag_*`，不改寫 `outputs/round5_results.json`。

## 規則

- B 的選擇只用 valid 內部 CV；test 只在 B 的最終步驟計分一次。A 為描述，不影響 B。
- 本輪使用 valid 標籤訓練 stacker，之後 valid 不能再當作任何方法的乾淨 held-out（揭露清單需新增）。
- 輸出：`outputs/round5_results.json`、`outputs/round5_log.txt`、`outputs/round5_summary.md`；「已開始」標記在讀 test 標籤前建立；已存在即拒絕；標記之後的程式先以合成資料完整 dry run（含組裝與寫檔）才可對真實資料執行。
- CPU 執行。
