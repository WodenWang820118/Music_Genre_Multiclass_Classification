# 預先登記：第五輪診斷（A；解釋用，不做模型選擇）

登記時間：2026-11-27 18:57 (+08:00)，在任何本文件的計算之前寫下。
依 `docs/preregistration_round5.md` 修訂 3，A 由該登記移到本文件與 `round5_diag.py`。

## 目的

第五輪 B 的結果是：只用 valid 標籤擬合的 stacker 在 valid 內部大幅勝過 C4，但搬到 test 沒有進步。
本文件要回答「為什麼搬不過去」：這個差異是類別比例造成的、是 valid 內部鄰近歌曲互相洩漏造成的，還是 valid 與 test 各自有不同的「模型輸出 → 標籤」對應。
**本文件不訓練要報告成績的模型、不改變任何選擇**；主路線最終模型維持 C4。

## 登記當下已看過的資訊

- `docs/preregistration_round5.md`「登記當下已看過的資訊」的全部內容。
- 第五輪 B 的全部結果（`outputs/round5_summary.md`）：
  valid 內部 CV 的 accuracy 為 w = 0：0.6533、1：0.6969、4：0.7333、21：0.7831、∞：0.8129（每個候選 5/5 個 repeat 都高於 w = 0）；
  w = ∞ 對 w = 0 的逐類 recall 變化（metal +0.35、classic pop and rock +0.27、soul and reggae +0.19、jazz and blues +0.17）；
  test：w = 0（C4）0.5514、w = ∞ 0.5304（CI [0.4836, 0.5771]），McNemar C4 獨對 45、w = ∞ 獨對 36、p = 0.37。
- 修訂 2 的 A1（placebo 設計）在合成資料上的失敗情形（見該文件修訂 3）。該設計從未對真實資料執行。
- **尚未看過**：下列 A1–A4 的任何真實資料結果，包含「只修正類別先驗」的 valid 內部準確率、test 內部 CV、任何 placebo 或分群結果。
  因此 A1 對 valid 的「原始」差值（w = ∞ 對 w = 0，+0.16）已知，A1 的新資訊是其餘部分。

## 共同設定

- 表示 z：C4 的 6 + 1 個基底模型（只用 train 訓練）的 log-prob，共 56 欄（`train.stack_features`），與第五輪 B 完全相同的快取與組裝（`round5.RealSource.b_inputs`）。
  train 用 OOF（5 個 repeat 平均），valid／test 用 25 個 fold 模型平均。
- readout：C4 的 stacker，`LogisticRegression(C=0.05, class_weight="balanced", max_iter=5000)`。
- 截距修正：固定一個 readout 的 logits，只擬合 8 個類別的截距位移 b，使 softmax(logits + b) 在指定列上的平均負對數概似最小（無正則化，L-BFGS，由 0 起始）。這等於只調整類別先驗。
- 三個 readout，都在目標 split 的 CV 留出列上評估：
  - **R0**：參照 readout（在參照列上擬合一次）。
  - **R1（只修正先驗）**：R0 的 logits ＋ 在該折的目標訓練列上擬合的截距位移。
  - **R2（目標自己的對應）**：只用該折的目標訓練列擬合的 readout，再以同一批列做截距修正。
  - 另記 R2raw（R2 不做截距修正）；目標為 valid 時即第五輪 B 的 w = ∞，須重現 0.8129（守門）。
- 目標內部 CV：`RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=7)`，依曲風分層（與第五輪 B 相同）。
- 每一列的分數 = 該列在 5 個 repeat 中答對的比例；accuracy = 各列分數的平均。
- 兩個 readout 的差值附 bootstrap 95% CI：對列重抽 10,000 次（`default_rng(0)`），重抽「各列分數的差」，不重新擬合模型。
- 主要統計量 **Δmap = acc(R2) − acc(R1)**；次要 **Δprior = acc(R1) − acc(R0)**。
  「**標示**」的定義：Δmap 的 CI 下界 > 0。

## A1 readout 分解（主要）

- 目標 = valid（450 列）、目標 = test（428 列），參照 = 全部 train OOF 列（R0 即 C4 的 stacker）。
- 報告 acc(R0)、acc(R1)、acc(R2)、acc(R2raw)、Δprior、Δmap 與 CI。
- **真實資料的負對照（placebo 目標）**：對 seed s = 0…19，以 `default_rng(s).choice(7678, 450, replace=False)` 從 train 抽 450 列當假目標，參照 = 其餘的 train OOF 列，其餘程序完全相同。
  假目標與 train 同分布，所以不應被標示。報告 20 個假目標的 Δmap 分布與被標示的個數。
  若某個假目標有曲風在抽出的 450 列中少於 10 列，記錄並跳過（不補抽）。
- **解讀規則**（valid、test 各自判定）：
  - placebo 被標示的個數 ≥ 3（共 20）→ 本檢定在真實資料上不可靠，A1 只報告數字、不下結論。
  - 否則，目標的 Δmap 被標示 →「目標的最佳 readout 與 train 的不同，而且不能由類別先驗解釋」；未被標示 →「無法支持（不代表不存在）」。
- 措辭限制：被標示只代表**在表示 z 上** P(y|z) 不同。原因可以是標籤條件偏移（P(y|x) 不同），也可以是共變量偏移加上 z 遺失資訊；本檢定無法區分這兩者，結論不得寫成「P(y|x) 不同」。

## A2 train 內部以共變量定義的子群（描述，協助解讀 A1）

- 問題：train 自己的標註之下，一群「聲音相近」的歌是否也有自己的 readout？若有，A1 對 valid／test 的標示就不需要用標註差異來解釋。
- 分群：`KMeans(10, n_init=10, random_state=0)`，在 train 的 151 個 quantile-normal audio+meta 欄位上（`outputs/analysis_inputs.npz` 的 `X_train`；與先前各輪 LOCO 相同的做法）。
- 對每一群 c：若該群 ≥ 450 列，以 `default_rng(100 + c)` 不放回抽 450 列當目標；參照 = **該群以外**的全部 train OOF 列；程序與 A1 相同。
  群太小，或抽出的 450 列中有曲風少於 10 列 → 記錄原因並跳過。
- 限制（報告時註明）：基底模型訓練時看過同群的歌，所以這只模擬 readout 層的偏移，比真正的新領域輕。
- 報告各群的 Δprior、Δmap 與 CI、被標示的群數。
  描述用的比較：valid 與 test 的 Δmap 是否大於所有可計算群的 Δmap 最大值。不設解讀規則。

## A3 目標內部的鄰近依賴（描述）

- 問題：R2 的優勢是否只來自「訓練折裡有聲音很近的歌」（例如同一位歌手），而不是整個 split 一致的對應？
- 對 valid、test 各自：以該 split 自己的 151 個 audio+meta 欄位做 `KMeans(25, n_init=10, random_state=r)`，
  以 `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=r)` 讓同一群的歌整群留出，r = 0…4 為 5 個 repeat；參照 = 全部 train OOF 列；其餘程序與 A1 相同。
- 任何訓練折缺少某個曲風 → 該 split 的 A3 記為「無法計算」（不改設定重試）。
- 解讀規則：分群留出下 Δmap 仍被標示 →「目標自己的對應可推廣到同一 split 內未見過的聲音群」；否則 →「R2 的優勢可能依賴 split 內的鄰近歌曲」。
- 限制（報告時註明）：資料沒有歌手欄位，聲音分群只是鄰近依賴的代理。

## A4 跨 split 轉移（描述）

- 以全部 valid 列擬合的 readout（即第五輪 B 的最終 w = ∞ 模型）預測 test：須逐首重現 `outputs/round5_results.json` 的 `pred_winf`（守門）。
- 以全部 test 列擬合的 readout 預測 valid。
- 各報告 accuracy、bootstrap 95% CI、對 R0（C4）的 McNemar。
- 與 A1 的目標內部 R2raw 並列成「擬合於 × 評估於」的表格（train 內部的參照值取已記錄的 C4 train OOF 準確率，由 `p_c4_oof_train` 計算）。不設解讀規則。

## A5「越像 train 越錯」的混淆檢查

定義與解讀規則完全沿用 `docs/preregistration_round5.md` 的 A2（含修訂 1 第 7 點、修訂 2 第 5 點），以 `round5.py` 已審查的函式執行：
局部難度 d(x) = 每首歌在 train 中 25 個最近鄰的曲風分布熵；在 valid、test 上擬合「正確 ~ z(rank t) + z(rank c) + z(rank d)」，bootstrap 95% CI 10,000 次。
t 的係數仍為負且 CI 不含 0 →「反向關係無法由 train 的局部難度解釋」；否則 →「反向關係可能來自落在曲風重疊的密集區域」。

## 執行前的合成資料驗證（守門，`round5_diag.py validate`）

對真實資料執行之前，必須先通過以下驗證；任何一項未過就不執行，改以修訂重新設計。

- 合成的 z：7 個基底模型的輸出為 softmax(s·onehot(y) + 1.2·雜訊)（前 4 個模型 s = 2.0，其餘 1.6），8 類，參照 2400 列、目標 450 列，train 類別比例不平衡。
- 三種虛無情境（P(y|z) 相同），各 100 次重複，bootstrap 2,000 次：
  - N1 完全同分布；
  - N2 只有類別先驗偏移（目標類別平衡）；
  - N3 只依 z 篩選（從 6000 列的母體中，以正比於 exp(2·u) 的機率不放回抽出目標，u 為 7 個模型平均機率的正規化熵；越難分的歌越容易被抽到）。
  **通過條件：每種情境被標示的次數 ≤ 5 / 100。**
- 檢定力情境 P1：目標中前 4 個模型把類別 0–3 以 0.7 的機率認成另一類（與 `round5.py` 的合成 shift 情境相同），100 次重複。**通過條件：被標示 ≥ 80 / 100。**
- 截距修正、分群留出、各守門的單元檢查，以及用合成資料把真實資料的整條流程（含組裝 JSON、產生摘要、寫檔）完整跑一次。
- 驗證紀錄寫入 `outputs/round5_diag_validate.json`（含程式與本文件的 sha256）；`run` 只在紀錄與目前的程式、文件相符時執行。

## 修訂 1：2026-11-27 19:03 (+08:00)，在 `validate` 的守門與任何真實資料計算之前

已看過的資訊：單元檢查的輸出；原登記的合成設定下四種情境**各一次**重複的結果（N1、N2、N3 未被標示，P1 被標示）；以及下列較難設定的參照準確率（只有準確率，沒有任何守門統計量）。

1. 原登記的合成設定太容易：參照 readout 的準確率約 0.98（真實資料為 0.55–0.73）。接近滿分時 R2 幾乎不可能勝過 R1，偽陽性守門形同虛設。
2. 新增「接近真實難度」的合成設定：各基底模型的 logits = s·onehot(y) + 1.2·共同雜訊 + 0.6·個別雜訊（共同雜訊每首歌一份、7 個模型共用，模擬基底模型的錯誤彼此相關）；前 4 個模型 s = 2.4，其餘 2.0。此設定下參照 readout 的準確率約 0.70。
3. 守門改為 **兩種設定 × 四種情境共 8 項**，每項 100 次重複；通過條件不變（虛無情境 ≤ 5 / 100 被標示，P1 ≥ 80 / 100），**8 項都必須通過**。
4. 其餘不變。

## 修訂 2：2026-11-27 19:50 (+08:00)，事後補充檢查（依獨立審查的建議；在這些檢查執行之前寫下）

已看過的資訊：A1–A5 的全部真實資料結果（`outputs/round5_diag_summary.md`），以及獨立審查的報告：
數字完全重現、沒有洩漏；valid／test 約 6% 的歌在同一 split 內有歌詞詞集幾乎相同的歌（Jaccard ≥ 0.5；train 隨機 450 首為 0–0.9%），A3 的聲音分群只把其中 27–47% 的配對留在同一群；
CI 約窄 28%；A2 只有 2 群可算；審查者以 train 內部的壓力測試排除了「模型平均數量不同」與「z 上的共變量偏移」兩種解釋。
以下檢查是**事後**加入的穩健性檢查，報告時須標明；它們不改寫 A1–A5 的結果。程式：`round5_diag_followup.py`；輸出：`outputs/round5_diag_followup.json`、`outputs/round5_diag_followup_summary.md`。

共同設定與 A1 相同（參照 = 全部 train OOF 列；R0、R1、R2 的定義不變）。目標 = valid、test。新增兩個 readout：

- **R1T（溫度＋先驗）**：T·(R0 的 logits) ＋ 截距位移，T 為一個正的純量；T 與位移都在該折的目標訓練列上以無正則化的最大概似擬合（9 個參數）。用來檢查 Δmap 是否只是 logits 尺度不對。
- **R0s（小樣本 train readout）**：從 train 以 `default_rng(1000 + 5·repeat + fold)` 不放回抽 360 列擬合 readout（若缺曲風，seed 加 100 重抽並記錄），再以該折的目標訓練列做截距修正。用來檢查 R2 的優勢是否只是「用很少的列擬合」造成的。

三項檢查：

- **F1 合併歌詞相近歌曲的分群留出**：以 A3 的聲音分群（`KMeans(25, n_init=10, random_state=r)`）為起點，凡是兩首歌的歌詞詞集（`train.split_tags`，視為集合）Jaccard ≥ 0.5，就把它們所在的群合併（聯集）；之後與 A3 相同（`StratifiedGroupKFold(5, shuffle=True, random_state=r)`，r = 0…4）。
  任何訓練折缺少曲風 → 該 split 記為「無法計算」。主要量：Δmap = acc(R2) − acc(R1)。
- **F2 相同的模型數量**：valid／test 的 z 只用 repeat 0 的 5 個 fold 模型平均（與 train OOF「5 個 repeat 平均」的模型數相同），其餘與 A1 相同。主要量：Δmap。
- **F3、F4**：在 A1 的原設定下，報告 acc(R1T)、acc(R0s)，以及 acc(R2) − acc(R1T)、acc(R2) − acc(R0s)。

判定與措辭：

- CI 以列重抽的 bootstrap 計算後，依審查的估計放寬 1.28 倍（以點估計為中心）；「成立」= 放寬後的下界 > 0。
- 守門：A1 原設定下 R0、R1、R2、R2raw 各 repeat 的答對數須與 `outputs/round5_diag_results.json` 完全相同。
- 某個 split 的 F1–F4 全部成立 →「即使把歌詞與聲音相近的歌整群留出、模型數量相同、允許調整 logits 尺度、並與同樣小樣本的 train readout 比較，該 split 自己的對應仍然較好」。
- F1 不成立 →「R2 的優勢可能來自 split 內成群的相近歌曲」；F2–F4 任一不成立 → 寫明是哪一項，結論保留對應的但書。

## 規則

- 本文件的分析都是描述與診斷；不選模型、不產生要報告為成績的預測。
- **test 標籤會用來擬合診斷用的 readout**（A1 目標 = test、A4）。這些 readout 不是模型成績，不會被沿用；揭露清單須新增此項。
- 「已開始」標記 `outputs/round5_diag_run.started` 在讀 test 標籤與逐首正確性之前建立；已存在即拒絕。
- 輸出：`outputs/round5_diag_results.json`、`outputs/round5_diag_summary.md`、`outputs/round5_diag_log.txt`；不改寫 `outputs/round5_results.json`。
- CPU 執行。
