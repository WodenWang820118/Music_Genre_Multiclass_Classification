# 預先登記（定稿）：轉導路線（transductive track）

狀態：**定稿**，2026-11-27 12:54 (+08:00)，T0 = S\* + qemb（見 §5.16）。原為草稿，2026-11-26 17:00 (+08:00) 起草；定稿前沒有執行任何轉導實驗。

> 2026-11-27 補充（新增，未改動 §1–§4 原文）：§5 為「定稿候選」，寫定兩階段設計、所有超參數與選擇規則；狀態仍為草稿，唯一待決項目是 T0。

使用者決定（2026-11-26）：「設計成兩個平行的路線。」

## 1. 兩條路線

| | 主路線（inductive） | 轉導路線（transductive） |
|---|---|---|
| 可用資料 | train 的特徵與標籤 | 主路線全部 + **目標 split 的無標籤特徵** |
| 永不使用 | valid/test 的特徵與標籤（選擇時） | **test 的標籤**（只在最終報告計分一次） |
| 目的 | 與舊模型公平比較 | 研究「能取得無標籤新資料時」能否縮小分布偏移造成的落差 |
| 報告 | 照各輪預先登記 | **分開報告**，不與主路線排名混在一起 |

## 2. 候選方法（依文獻，皆可在 RTX 4060 上執行）

| 代號 | 方法 | 用到目標資料的方式 |
|---|---|---|
| T0 | 不調整（基準）：主路線選定模型 | 無 |
| T1 | **類別先驗校正（EM，Saerens et al. 2002）** | 用目標資料的預測機率估計目標類別比例，再調整後驗機率。動機：TableShift 指出標籤分布偏移解釋大部分 OOD 落差 |
| T2 | **判別式重要性加權**（domain classifier 估 p_target(x)/p_train(x)，權重截斷） | 用目標特徵訓練 train-vs-target 分類器 |
| T3 | **分群式重要性加權**：在 train ∪ target 上做 e-means（比較 k-means），以每群「目標/訓練」比例當訓練樣本權重 | 用目標特徵參與分群 |
| T4 | **分 domain 正規化**：音訊/meta 的 quantile 轉換對目標 split 另外 fit（舊 notebook 的「bug」其實是這個的粗糙版） | 用目標特徵 fit 轉換 |
| T5 | **Self-training**：高信心的目標樣本加上 pseudo-label 再訓練（信心門檻固定） | 用目標特徵與模型預測 |

T2–T5 可與 T1 疊加，但組合數要在定稿時限制，避免多重比較。

## 3. 方法選擇：不能看 test 標籤，改用「有標籤的模擬目標」

1. **LOCO 模擬偏移（主要訊號）**：把 train 以音訊特徵分群（同第 3 輪 LOCO 設定），每次留出一組群當「目標」：
   只給方法目標的**特徵**做調整，再用目標的**標籤**計分。5 個 fold 即 5 個有標籤的模擬偏移場景。
2. **valid 當真實偏移的代理目標（第二訊號）**：方法只看 valid 的特徵做調整，再用 valid 標籤計分。
   （valid 與 test 彼此也偏移，AUC 0.85，所以這只是代理，不保證轉移到 test。）
3. **採用門檻**（定稿時確認）：LOCO 平均優於 T0 **且** 至少 4/5 個 fold 較好，**且** valid 不低於 T0。
4. 選定方法後，**以 test 的特徵**做調整，test 標籤只計分一次；附 bootstrap 95% CI 與對 T0 的 McNemar。

## 4. 定稿前待決

- 基準模型 T0：第 3 輪選定結果（或 S\*）。
- 每個方法的固定超參數（權重截斷值、self-training 信心門檻、分群 k）。
- 疊加組合的上限。

> 2026-11-27（新增）：後兩項已在 §5 寫定（定稿候選）；只剩 T0 待第 3 輪決定。

## 5. 定稿候選（2026-11-27）

寫下時間：2026-11-27 (+08:00)，在任何轉導實驗、任何 LOCO 結果之前。
兩階段、組合上限、選擇訊號由 lead 決定；超參數依文獻的標準值寫定，每項附一行理由。
**本節的所有數值都在執行合成資料自我測試（`transductive.py selftest`）之前寫下**；
自我測試只驗證程式是否正確，沒有依其結果修改任何數值。

### 5.0 登記當下已看過的資訊（揭露）

- 草稿 §1–§4 寫下時已知的資訊：第 1、2 輪所有 valid/test 結果（S\* valid 0.6800 / test 0.5327）；
  train 類別不平衡，valid/test **接近平衡、彼此不同**（類別分布已知）；adversarial validation AUC
  train↔valid 0.81、train↔test 0.83、valid↔test 0.85；同分布 CV 約 0.72 vs test 0.53–0.56；
  舊 notebook「各 split 分別 fit 正規化」的現象（T4 的動機）。
- 第 3 輪只在 train 上的部分結果（與第四輪登記所列相同）：`+llm` 未通過；Qwen3-4B zero-shot bal-acc 0.224；
  k-means loss 65.44 vs e-means 67.36。第四輪已登記，撰寫者未看過任何第四輪結果。
- **未看過**：任何 LOCO 結果與 `loco_*` 快取、任何轉導方法在專案資料上的結果、
  `outputs/cache/explore/*.npz` 的內容、`outputs/explore3_log.txt`。本次準備工作只用合成資料。
- 文獻查證見 §5.11。

### 5.1 兩階段與 CPU/GPU 依賴

| 階段 | 方法 | 需要的輸入 | 硬體 |
|---|---|---|---|
| **第 1 階段** | T0、T1、T2s、T3s、T1+W | 已快取的基底模型預測：LOCO OOF（`loco_<模型>_r0.npz`）與主路線的 `train_<模型>_r{0..4}.npz`（OOF、valid、test）〔§5.12-3 修訂：valid/test 改用 `train_<模型>_r0_folds.npz`〕 | CPU，只重 fit stacker 與目標端的估計 |
| **第 2 階段** | T2、T3、T4、T5〔§5.12-2：T4 移出，改為只報告，由第 0 階段的逐折檔案在 final 計算〕 | 重訓（或重跑）基底模型 | GPU，只在 §5.8 的條件成立時執行 |
| **第 0 階段**〔§5.13-1 新增〕 | T0 的 6 個基底模型（乾淨版：內層 early stopping） | train 的特徵與標籤、valid/test 的特徵 | GPU，`transductive.py stage0`，定稿後執行 |

- T2s / T3s 的「s」= 只在 **stacker 層**加權（基底模型不變）；T2 / T3 = 基底模型也用同一份權重重訓。
- 〔§5.13-1 取代本點：轉導路線改用自己的第 0 階段（`tloco_*`、`tr0_*`），不再讀主路線的 `loco_*`〕**依賴**：第 1 階段的 LOCO 訊號需要 LOCO 基底 OOF。它需要 GPU，與第 3、4 輪共用同一個任務與快取
  （`explore3.loco_score` 的切法：`KMeans(10, n_init=10, random_state=0)` 分群 `feats["pool"]["num"][:, :151]`，
  `GroupKFold(5)`）。T0 ≠ S\* 時，需要 T0 的基底模型對應的 `loco_*` 快取。
  `transductive.py` 不會自己訓練基底模型（不碰 GPU）；快取不存在時直接停止。
- 〔§5.12-3 取代本點：改為 repeat 0 的相同結構；5 個 repeat 的快取只用於完整性檢查〕第 1 階段的 valid 代理訊號只需要主路線的快取（train OOF 取 5 個 repeat 平均、valid 預測取 25 個 fold 模型平均，
  與 `explore.fit_stack` 相同），**不需要** valid/test 的原始特徵。
- 程式防呆：本文件的狀態列不是以「狀態：**定稿**」開頭時，`transductive.py stage1` / `final` 拒絕執行；
  `final` 的輸出檔已存在時也拒絕執行（只跑一次）。

### 5.2 共用設定

- **stacker**：與 S\* 相同，`LogisticRegression(C=0.05, max_iter=5000)`，輸入 `T.stack_features`（log-prob，下限 1e-6）。
  T0 使用 `class_weight="balanced"`。
- **z 空間**：T2s / T3s 的域分類器與分群都在 stacker 的輸入 z（6 模型 × 8 類 = 48 維 log-prob）上做，不用原始音訊特徵。理由：
  1. 第 1 階段只能用快取的預測。
  2. stacker 學的是 p(y|z)，所以 stacker 層的共變量偏移校正需要的正是 z 的密度比（在低維表示上估密度比，見 §5.11 的 latent-space importance weighting）。
  3. **LOCO 的目標群是音訊+meta 空間裡 k-means 的 Voronoi 區塊**：在同一空間上，線性域分類器可以把它完全分開，分群也會與 LOCO 群重合。
     這時來源與目標的支撐集不重疊，重要性權重沒有定義。z 空間能減輕這個問題，但不能消除。
- **加權 stacker 的樣本權重**〔§5.13-4：維持此設計，並寫明它在 LOCO 上的結構性不利〕：s_i = w_i · c_{y_i}，其中 c_k = Σw / (K · Σ_{y_i=k} w_i)，再整體縮放使 Σs = n。
  理由：重要性權重 w 讓來源分布模仿目標的 p(z)；c 在加權後的分布上重新做類別平衡，讓決策與 T0 一樣對準 balanced accuracy；
  Σs = n 讓 C=0.05 的有效正則化強度與 T0 相同。w ≡ 1 時與 `class_weight="balanced"` 完全相同（自我測試驗證）。
- **巢狀（LOCO）**：每個 LOCO fold 中，stacker、BCTS 校準、域分類器、分群比例都只用來源列（其餘 4 組）的標籤與 z，
  以及目標列的 z；目標列的標籤只用來計分。自我測試以「打亂目標標籤，預測完全不變」驗證。
- 〔§5.13-1 補充：除了下述單層 OOF，主路線的 LOCO 基底模型還以留出群做 early stopping；轉導路線改用第 0 階段的乾淨模型〕**已知限制**（第 3 輪 LOCO 定義本身的限制，T0 與各方法共同承擔，因此比較仍然公平）：
  來源列的 LOCO OOF 是由看過留出群標籤的基底模型產生（單層 OOF）。完全巢狀需要 5×4 次基底模型訓練，不做。
- 〔§5.12-1 取代本點：選擇指標改為目標 accuracy，balanced accuracy 列為次要〕**指標**：選擇訊號一律用 balanced accuracy（同第 3 輪；每個 LOCO fold 只計留出群中出現的類別）。
  最終 test 報告的主指標是 accuracy（與主路線一致）。

### 5.3 T1：BCTS 校準 + EM 先驗校正

- **校準**：BCTS（bias-corrected temperature scaling，Alexandari et al. 2020），q = softmax(log p_stk / T + b)，
  共 1 個溫度與 8 個類別偏差（b_0 = 0 固定，避免平移不定）。
  - 擬合方式：**未加權** NLL，擬合在**來源端 stacker 的巢狀 OOF** 上（`StratifiedKFold(5, shuffle=True, random_state=100)`，與 `stack_cv_score` r=0 的切法相同）；
    再套用到「以全部來源列 fit 的 stacker」對目標的輸出。
  - 理由：Alexandari et al. 指出沒有偏差項的 TS 用在 EM 上效果差，BCTS/VS 最好；Garg et al. 2020 證明 MLLS（即 EM）的一致性需要校準。
  - 選 BCTS 而不選 VS：參數較少（9 個 vs 16 個）。校準資料必須是 OOF，因為 stacker 在自己的訓練列上過度自信。
- **來源先驗 π_s**：依 Alexandari et al. 的 Lemma A，取**校準後來源 OOF 機率的平均**。
  BCTS 的偏差項在 NLL 最適解滿足 Σ_i (q_ik − 1[y_i=k]) = 0，所以這個平均**恰好等於 train 的經驗類別比例**（自我測試驗證到 1e-4）。
- **推理：為什麼 π_s 是經驗比例，而不是均勻先驗**
  1. stacker 與基底模型都用 class-balanced 權重訓練，所以**未校準的 stacker 輸出近似「均勻先驗下的後驗」**，不是 train 先驗下的後驗。
  2. 若直接對未校準輸出做 EM，同時令 π_s = train 經驗比例，等於把模型已經做過的先驗修正再算一次，π̂_t 會系統性地偏離（自我測試示範）。
     不校準時，正確的 π_s 是均勻 1/8。
  3. 未加權 NLL 擬合的 BCTS 會用偏差項把 train 先驗「加回來」（b_k 吸收 log π_train,k − log(1/8)），
     所以校準後的後驗對應 train 經驗先驗，π_s = 經驗比例。
  4. 兩種寫法在理論上一致，錯在混用。選用「未加權 BCTS + 經驗比例」：這正是 Alexandari 的設定，而且 π_s 由一階條件精確決定，不需另外假設。
- **EM**（Saerens et al. 2002）：
  1. 初始 π^(0) = π_s。
  2. E 步：q_i ∝ q_i^cal · π / π_s。M 步：π = mean_i q_i。
  3. 停止條件：‖Δπ‖_∞ < 1e-8，最多 10 000 次。似然是凹函數，所以 EM 收斂到全域最大（Alexandari et al. 的 Lemma B/C）。不做平滑。
- **決策**：argmax 調整後的後驗。
- **事先寫明的理論預期**
  - balanced accuracy 的最適決策是 argmax_k p(x|y=k)。在純標籤偏移下，這個決策與目標先驗無關，所以 **T1 對 balanced accuracy 的理論增益為 0**。
    T1 的增益在 accuracy 與 log-loss，而且只在目標先驗 ≠ 均勻時出現。valid/test 接近平衡（已知），所以預期 T1 ≈ T0。
  - 風險：共變量偏移若使模型在目標上系統性地多預測某些類別，EM 會把這個偏差當成先驗改變而**放大**它。
  - 保留 T1 是為了檢驗「標籤偏移是否解釋部分落差」（TableShift 的發現），不是因為預期它會贏。
  - 〔§5.12-1 補充〕選擇指標改為目標 accuracy 後，上述 balanced accuracy 的理論衝突不再影響選擇，T1 不再受結構性懲罰；
    「EM 放大共變量偏移偏差」的風險仍在。
- **診斷（不參與選擇）**：每個 LOCO fold 的 ‖π̂_t − π_t‖_1（π_t 由留出群的標籤算出，只用於診斷）、LOCO accuracy（非 balanced）、EM 迭代次數、T。

### 5.4 T2s：域分類器重要性加權的 stacker

- **域分類器**：`LogisticRegression(C=1.0, max_iter=5000)`，不加類別權重。
  輸入是標準化的 z（`StandardScaler` fit 在來源 ∪ 目標上），標籤為來源 0 / 目標 1。
  理由：判別式密度比估計（Bickel et al. 2009）；z 是對數機率，log-linear 的密度比模型 w ∝ exp(βᵀz) 很自然；C=1 是 sklearn 預設值，不調。
- **cross-fitting**：`StratifiedKFold(5, shuffle=True, random_state=0)`，依域標籤分層。
  每個來源列的權重來自沒看過它的那一折模型，以免域分類器記住個別樣本。
- **密度比**：w_raw = P(目標|z) / P(來源|z)。常數 n_s/n_t 會被下一步的正規化吸收；計算在對數空間進行，避免溢位。
- **截斷與正規化**：
  1. 自我正規化，使來源平均 = 1。
  2. truncated importance sampling（Ionides 2008）：w ← min(w, √n_s · mean(w))。
  3. 再正規化到平均 1。
  - 理由：這個截斷讓權重變異有限且估計量一致，是 PSIS 論文引用的標準規則，而且沒有可調參數。
  - 不用分位數截斷，也不做 flattening w^λ（Shimodaira 2000）：λ 要靠 IWCV 選，會多一個超參數。
- **診斷（不參與選擇）**：cross-fitted 域 AUC、Kish 有效樣本數 ESS = (Σw)² / Σw²、被截斷的比例。

### 5.5 T3s：分群比例重要性加權的 stacker

- **分群**：`KMeans(10, n_init=10, random_state=0)`，在標準化 z 的「來源 ∪ 目標」上 fit（不加權）。
  理由：Cortes et al. 2008 分析過的 cluster-based estimation。k=10 與 LOCO 分群相同；目標 n=428 時，每群平均約 43 筆。
- **只用 k-means，不比較 e-means（相對草稿的變更）**。理由：少一個候選，也就少一次多重比較；
  第 3 輪的 train 診斷顯示 e-means 的 k-means loss 較高（67.36 vs 65.44），沒有理由認為它較好。
- **平滑**：每群的兩邊計數各加 α=1（Laplace）：w_c = ((n_t,c + 1) / (n_t + k)) / ((n_s,c + 1) / (n_s + k))。
- **截斷與正規化**：與 T2s 相同（Ionides √n 截斷、平均 1）。兩者只差在密度比估計器。

### 5.6 T4：分 domain 的邊際分位數對齊（第 2 階段）

- **做法**：對目標 split 的 151 個音訊+數值 meta 欄位，逐欄做邊際分位數對齊 x' = F_s⁻¹(F_t(x))。
  F_t 是目標的經驗 CDF，只 fit 在目標上；F_s 是來源的 CDF（train；LOCO 時為來源 fold）。
  - 對 quantile-normal 欄位而言，這等價於「對目標另外 fit 轉換」；同時讓 XGB 的 raw 欄位也拿到一致的值。
- **參數**：`QuantileTransformer(output_distribution="uniform", n_quantiles=min(1000, n), random_state=0)`。
  目標 n=428 時 n_quantiles = 428，即每筆一個分位點，等於精確的經驗 CDF（sklearn 本來也會把 n_quantiles 截到 n）；來源端用 1000，與 `train.build_features` 相同。
- 類別 meta（key / mode / time_signature）與文字特徵不變。
- 訓練資料不變，但基底模型沒有存檔，需要在 GPU 上重跑，才能得到對齊後目標的預測。
- **事先寫明的結構性問題**
  - LOCO 的目標群就是這 151 維空間裡的 k-means 區塊。T4 會把一個緊密的區域拉伸成整個分布，所以 LOCO 對 T4 **結構性不利**：
    LOCO 模擬的是子族群偏移，T4 假設的是逐欄單調失真（批次效應）。
  - 仍照同一條採用規則判定，不事後豁免；預期 T4 很可能不通過。〔§5.12-2 取代：T4 改為只報告（探索性），不可被選、不可組合〕
  - 另一個風險：目標的類別組成不同時，邊際分布本來就應該不同，T4 會把真實訊號一起抹掉。

### 5.7 T5：self-training（第 2 階段）

- **偽標籤來源**：T0 對目標的預測。
- **選擇規則**：類別平衡選擇（CBST，Zou et al. 2018）。在每個預測類別內，取信心（最大後驗）最高的 20%（向上取整）。理由：
  - 絕對門檻（例如 FixMatch 的 0.95）取決於模型的信心尺度；C=0.05 的 LR stacker 輸出偏保守，固定門檻可能幾乎選不到樣本，而我們不能先看目標的信心分布。
  - CBST 官方範例的初始比例是 0.15–0.2；逐類選取可以避免大類主導偽標籤。
- **回合**：1 回合，不迭代。理由：偏移大時，多回合 self-training 會累積確認偏誤；Kumar et al. 2020 的理論只保證「漸進」偏移。
- **權重**：每筆偽標籤樣本的權重是 1（與一筆 train 樣本相同），類別平衡權重在「train ∪ 偽標籤」上重算。
- **協定**：偽標籤列只加入基底模型每一折的訓練列，不進驗證折，也不進 stacker 的訓練資料；stacker 照 T0。

### 5.8 選擇規則（定稿候選）

> 〔§5.12 修訂〕第 1、3、7、8、9 點依 §5.12 更新：指標改為 accuracy、T4 只報告、valid/test 改為相同結構、
> LOCO 參照改讀 `outputs/loco_reference.json`。原文保留如下。

1. **訊號**：主要訊號是 LOCO 5 個 fold 各自的 balanced accuracy；第二訊號是 valid 的 balanced accuracy（以 valid 的 z 為目標調整，用 valid 標籤計分）。
2. **採用門檻**（同草稿 §3.3）：LOCO 5 fold 的平均 > T0，**且**至少 4/5 個 fold 嚴格較高，**且** valid ≥ T0。
3. **組合上限**：只評估以下幾種。
   - T1 單獨。
   - 每個加權方法單獨：T2s、T3s；第 2 階段的 T2、T3。
   - T1 + 最佳單一加權方法（W = 通過的加權方法中 LOCO 平均最高者）。
   - T4、T5 只單獨評估。除此之外不做任何組合。
4. **T1+W 的條件**：只在 T1 與 W 都通過時可被選，而且必須在 LOCO 規則下贏過 T1 與 W 中較好的一個。
   - T1+W 的做法：BCTS 擬合在「以 W 加權的 stacker」的巢狀 OOF 上，NLL 以重要性權重 w 加權（不含類別權重），
     π_s 取 w 加權的平均校準機率，EM 同 §5.3。
   - （補記：這一點在自我測試之前已經寫進程式，文件在自我測試之後才補寫；不是依結果修改。）
   第 1 階段先以 W ∈ {T2s, T3s} 計算 T1+W（暫定）；若第 2 階段改變了最佳 W，只有以新的 W 重算的 T1+W 算數（比照第四輪）。
   若沒有任何加權方法通過，T1+W 仍以 LOCO 平均較高者計算，只作紀錄。
5. **第 2 階段方法的額外條件**：除了贏過 T0，T2 必須在 LOCO 規則下贏過 T2s，T3 必須贏過 T3s；否則改用較便宜的第 1 階段版本（若它通過）。T4、T5 只需贏過 T0。
6. **最終選擇**：在所有通過者中取 LOCO 平均最高者；同分時取第 1 階段的方法。沒有任何方法通過時，結論為「轉導方法無增益，維持 T0」。
7. **第 2 階段的執行條件**（第 1 階段結束後判定，這是篩選，不是採用）：
   - T2：T2s 的 LOCO 平均 > T0（不要求 4/5）。
   - T3：T3s 的 LOCO 平均 > T0。
   - T5：在 LOCO 上，由 T0 的目標預測依 §5.7 選出的偽標籤，5 個 fold 合併的精確度 ≥ 0.80。
     這是啟發式門檻（偽標籤雜訊 ≤ 20%），沒有文獻標準值，事先固定。
   - T4：沒有第 1 階段的對應物，所以只要第 2 階段有任何 GPU 任務就一併執行，不篩選。
   - 第 2 階段的 T2 / T3 沿用第 1 階段的 z 空間權重（同一份 w，不另訓練域分類器），stacker 也同樣加權。
   - 第 2 階段 valid/test 的重訓只做 repeat r=0（5 折），對照組 T0 也改用 r=0 的快取，做配對比較。
8. **再現檢查**（執行任何候選之前）：
   - 第 1 階段 T0 的 LOCO 合併 balanced accuracy，必須與第 3/4 輪 LOCO 紀錄中同一組基底模型的值相同（差 < 1e-9）。若當時沒有紀錄，註明「無參照」。
   - T0 的 valid accuracy 必須等於主路線的紀錄值（S\* 為 0.6800）。
   - 任一項不符就停止。
9. **最終報告**（只跑一次：`transductive.py final`）：
   - 以 test 的 z 為目標做調整，報告 test accuracy（主指標）、balanced accuracy、macro-F1，
     bootstrap 95% CI（10 000 次，seed 0，同 `explore.ci95`），以及對 T0 的 McNemar（exact binomial）。
   - 所有第 1 階段候選的 test 分數一併列出供紀錄，只有選定者算數。
   - 基底模型只用 train，不做 train+valid 重訓（避免額外的 GPU 任務）。
   - 若選定的是第 2 階段方法，test 預測由第 2 階段的 GPU 程式產生（尚未撰寫）。

### 5.9 限制（事先寫明）

- **多重比較**：第 1 階段 4 個候選（T1、T2s、T3s、T1+W），第 2 階段最多 4 個。
  LOCO 的 5 個 fold 共用資料、彼此相關，4/5 規則仍可能產生偽陽性；valid n=450 的 95% CI 約 ±4.6 pt，「不低於 T0」是很弱的條件。
- **管線差異**〔§5.12-3 已以相同結構解決〕：在 valid/test 上，來源 z 是 OOF（每列是 5 個模型的平均），目標 z 是 25 個 fold 模型的平均，兩者的平滑程度不同。
  z 空間的域分類器可能部分偵測到這個管線差異，而不是真實的偏移。LOCO 兩邊都是單一模型的 OOF，沒有這個問題。報告域 AUC 供判斷。
- **共同假設**：T1–T5 都假設 Y|X（或 Y|z）不變。WhyShift（Liu et al. 2023）發現表格資料中 Y|X 偏移最常見，而且穩健方法不比一般方法好；
  若本資料的落差主要來自 Y|X 偏移，所有不用目標標籤的轉導方法都不會有效。
- **方法本身的偏差**：T1 與 balanced accuracy 的理論衝突見 §5.3；T4 與 LOCO 的結構衝突見 §5.6。

### 5.10 尚待決定（只剩一項）

〔§5.16：已決定，T0 = S\* + qemb；`--components` 改為 `--t0-groups`，預設讀第 3 輪的選定結果〕

- **T0**：第 3 輪的選定結果（S\* 或 S\* + G）。
  決定後，把 `transductive.py --components` 設為 T0 的基底模型快取名稱
  （S\* 為 `text_lr xgb_audio mlp_F0 xgb_stack_F0 tabm tabpfn`；第 3 輪若選 G，則為 `mlp_r3_<G>`、`xgb_stack_r3_<G>`）。
- 定稿時，把狀態列改為以「狀態：**定稿**」開頭，並註明 T0 與定稿時間。

### 5.11 文獻查證（2026-11-27）

- **EM 先驗校正**：Saerens, Latinne & Decaestecker 2002, *Neural Computation* 14(1):21–41, https://doi.org/10.1162/089976602753284446
- **BCTS + EM**：Alexandari, Kundaje & Shrikumar, ICML 2020, https://arxiv.org/abs/1901.06852
  - TS 不含偏差項時效果差；以來源驗證集的平均校準後機率當 π_s（Lemma A）；似然為凹函數。
- **MLLS 與 BBSE 的統一觀點**：Garg, Wu, Balakrishnan & Lipton, NeurIPS 2020, https://arxiv.org/abs/2003.07554
  - MLLS 的一致性需要校準；BBSE 的效率損失來自粗糙的校準。
- **只記錄、不加入候選**：
  - BBSE：Lipton, Wang & Smola, ICML 2018, https://arxiv.org/abs/1802.03916
  - RLLS：Azizzadenesheli et al., ICLR 2019, https://arxiv.org/abs/1903.09734
  - 依 Alexandari 與 Garg 的結果，在有校準時 EM 不劣於兩者，所以不另列候選。
- **判別式密度比**：Bickel, Brückner & Scheffer 2009, *JMLR* 10:2137–2155, https://jmlr.org/papers/v10/bickel09a.html
- **flattening / IWCV**：
  - Shimodaira 2000, *J. Stat. Plan. Inference* 90(2):227–244。
  - Sugiyama, Krauledat & Müller 2007, *JMLR* 8:985–1005, https://jmlr.org/papers/v8/sugiyama07a.html
- **權重截斷**：
  - Ionides 2008, truncated importance sampling, *JCGS* 17(2):295–311, https://ionides.github.io/pubs/ionides08-jcgs.pdf
  - Vehtari et al., Pareto smoothed importance sampling（引用 √S·mean 截斷規則）, https://arxiv.org/abs/1507.02646
- **重要性加權與模型容量**：Byrd & Lipton, ICML 2019, https://arxiv.org/abs/1812.03372
  - 過參數化網路訓練到收斂時加權的效果會消失；對有 L2 正則化的 LR stacker 仍有效。這與第 2 階段 MLP 重訓有關。
- **低維表示上的密度比**：Jiao et al. 2026, Latent-space importance weighting under covariate shift, https://arxiv.org/abs/2610.15571
- **分群式加權**：Cortes, Mohri, Riley & Rostamizadeh, ALT 2008, https://arxiv.org/abs/0805.2775
- **TableShift**：Gardner, Popovic & Schmidt, NeurIPS 2023 D&B, https://arxiv.org/abs/2312.07577
  - ID 與 OOD 準確率呈線性關係。
  - shift gap 與標籤分布偏移強相關（ρ=0.71）。
  - 該研究中的標籤偏移穩健方法（訓練期方法，不是 EM 後處理）沒有消除落差，常同時降低 ID 與 OOD。
  - 與共變量偏移、概念偏移的關係不明確。
- **WhyShift**：Liu, Wang, Cui & Namkoong, NeurIPS 2023（期刊版改名後收錄於 *Management Science*）, https://arxiv.org/abs/2307.05284
  - 表格資料中 Y|X 偏移最常見；穩健演算法不比一般方法好。
- **表格資料的 test-time adaptation（2024–2026）**：
  - AdapTable（Kim et al., NeurIPS 2024 TRL workshop, https://arxiv.org/abs/2407.10784）：先做偏移感知的校準，再依目標標籤分布調整。結構與 T1 相同（校準 → 先驗調整）。
  - FTAT（Zhou et al., AAAI 2025, https://arxiv.org/abs/2412.10871）：同時處理標籤偏移與共變量偏移，指出調整過程敏感、缺乏資料增強。
  - DistPFN（Lee, ICML 2026, https://arxiv.org/abs/2605.04363）：對 TabPFN 做 test-time 後驗調整，降低 context 先驗的權重。
    與 T1 同屬「只改後驗」；本專案的 TabPFN 已以 class-balanced 方式使用，且它只是 stacker 的一個輸入。
  - Zeng et al. 2024（https://arxiv.org/abs/2410.07395）：在 Y|X 偏移下，32 筆有標籤的目標資料就能有效調整。這屬於有標籤的調整，不在本路線範圍內，只作對照。
- **self-training**：
  - CBST：Zou et al., ECCV 2018；官方程式 https://github.com/yzou2/CBST 的範例使用 `--init-tgt-port` 0.15–0.2。
  - FixMatch：Sohn et al. 2020, https://arxiv.org/abs/2001.07685，門檻 0.95。
  - 漸進偏移下 self-training 的理論：Kumar, Ma & Liang, ICML 2020, https://arxiv.org/abs/2002.11361

### 5.12 Lead 決定（2026-11-27 10:35，任何轉導結果之前）

針對 §5 的 5 個未決問題，由 lead 決定如下。凡與 §5.1–§5.10 衝突處，以本節為準；原文保留，並以〔§5.12-n〕標記。

1. **選擇指標改為目標 accuracy**（取代 §5.2「指標」與 §5.8 第 1 點）。
   - LOCO：留出群以其自然的類別組成計 accuracy。valid：accuracy。
   - 理由：held-out 的主指標是 accuracy，而這些方法針對的是目標分布。
   - 所有方法（含 T0）都另報告 balanced accuracy 作為次要指標。
   - 效果：T1 不再受結構性懲罰（§5.3）。風險：LOCO 群的先驗可能比 test 更偏斜，所以 valid 仍是第二訊號。
   - 採用門檻的形式不變（LOCO 平均較高、≥4/5 fold 較高、valid 不低於 T0），只是指標換成 accuracy。
2. **T4 改為只報告（探索性）**（取代 §5.6 的判定方式，以及 §5.8 第 3、7 點中關於 T4 的部分）。
   - 理由：LOCO 無法檢驗 T4 的假設，因為 LOCO 目標群的差異正是 T4 要正規化的那個空間裡的區域差異。
   - T4 不可被選、不可組合，也不再是第 2 階段候選。
   - 只在最終步驟對 valid 與 test 各計算一次，報告中標示為探索性。
   - 計算方式：同一組 repeat-0 fold 模型，對 T4 對齊後的目標特徵做預測，存為 `<split>_t4_folds`，再套用 T0 的 stacker。
3. **相同結構（matched structure）**（取代 §5.1 的 valid/test 輸入；解決 §5.9 的管線差異）。
   - (a) 之後每個為 valid/test 產生基底模型預測的 GPU 任務，都必須另存**逐折預測**。
     - 檔名：`<tag>_<模型>_r<r>_folds.npz`。
     - 鍵：`oof`（n_train×K）、`train_fold_id`（n_train）、`<split>_folds`（n_folds×n_split×K），可選 `<split>_t4_folds`。
     - 寫入用 `transductive.save_fold_predictions`。〔§5.13-5 更正措辭〕`transductive.run_cv_keep_folds` 接受與 `train.run_cv` 相同的 fit 函式（`fit(X, y, tr, va, evals)`），
       但回傳值不同：多了逐折預測與 `train_fold_id`。其中的平均輸出與 `run_cv` 逐位元相同。
   - (b) valid/test 只用 repeat r=0。
     - 目標列 i 取 repeat 0 第 (i mod 5) 個 fold 模型的預測，來源 z 為 repeat 0 的 OOF。兩邊都是「每列一個模型」。
     - 來源與目標都讀自 `train_<模型>_r0_folds.npz`〔§5.13-1 改為第 0 階段的 `tr0_<模型>_r0_folds.npz`〕，程式檢查其 fold 與主路線 repeat 0 的切法相同。
     - T0 也以完全相同的結構重算，所以 T 與 T0 的比較是內部比較；主路線的 S\* 數字另計，不混用。
     - 原本 §5.8 第 8 點的「T0 valid accuracy = 0.6800」改為**資料完整性檢查**：以 5 個 repeat 平均的結構重算，確認快取讀取正確；不再作為 T0 的對照值。
       〔§5.13-3 取代：改由 trackID 逐列核對，加上第 0 階段 text_lr 與主路線快取完全相同的檢查；不再讀 5 個 repeat 的快取〕
   - (c) LOCO 本來就是相同結構：來源列與留出列都是 OOF（每列一個模型），不需更改。
4. **共用 LOCO 任務**由 lead 排程（取代 §5.8 第 8 點的 LOCO 參照來源）。〔§5.13-1 取代本點：參照改為第 0 階段寫出的 `outputs/tloco_reference.json`〕
   - 第四輪的 `explore4.py gpu` 計算 C3 的 LOCO 基底 OOF（快取 `loco_*`）。
   - lead 把 T0 的 LOCO 合併 balanced accuracy 寫入 `outputs/loco_reference.json`，格式：
     `{"components": [...], "loco_pooled_bal_acc": <float>, "source": "<紀錄出處>"}`。
   - 第 1 階段讀取它做再現檢查（差 < 1e-9）。這個檔案或任何快取不存在時，程式明確報錯並停止。
5. **接受**：T5 精確度門檻 0.80；第 2 階段只重訓 repeat r=0。

### 5.13 Lead 決定 2（2026-11-27 10:55，任何轉導結果之前）

獨立審查者核對了 `transductive.py`：EM、BCTS、權重、CBST、T4 的數學，fold 對應與選擇邏輯都正確，程式內沒有洩漏，但提出以下問題。
lead 的決定如下；與前文衝突處以本節為準，原文保留並以〔§5.13-n〕標記。

1. **上游 early stopping 洩漏 → 轉導路線使用自己的乾淨基底模型**（新增第 0 階段，`transductive.py stage0`，需 GPU，定稿後執行）。
   - 問題：LOCO 中，XGB/MLP/TabM 以該折的 `va`（即留出的目標群）做 early stopping，目標標籤因此影響了基底模型。
     在 r0 的 valid/test 結構中，來源 OOF 列是其模型的 early stopping 集，目標列不是，兩者並不對等。
   - 第 0 階段為 T0 的 6 個基底模型產生兩種輸出：
     - (a) 乾淨的 LOCO OOF：`tloco_<模型>_r0_folds.npz`，LOCO 切法與 explore3 完全相同。
     - (b) 乾淨的 repeat-0 逐折預測：`tr0_<模型>_r0_folds.npz`，包含 train OOF 與 valid/test 的逐折預測、T4 對齊後的逐折預測，以及 trackID。
   - 第 0 階段另寫出 `outputs/tloco_reference.json`（T0 的 LOCO 合併 balanced accuracy，以及每個檔案的 sha256）。
   - 轉導路線**不再讀**主路線的 `loco_*` 或 `outputs/loco_reference.json`。
   - **內層 early stopping**：每一折的訓練列以 `StratifiedShuffleSplit(1, test_size=0.15, random_state=0)` 切出內層驗證集；
     若某個出現的類別少於 2 筆，改用不分層的 `ShuffleSplit`。
     - XGBoost：在內層切分上 early stop，再以 `n_estimators = best_iteration + 1` 用該折全部訓練列重訓。
     - MLP（`train.train_mlp`）與 TabM（`explore.train_tabm`）：在內層 85% 上訓練，以內層 15% 為驗證集並保留最佳 checkpoint；不重訓，因為它們的學習率排程依賴驗證損失。
     - text_lr 與 TabPFN 不變（本來就沒有 early stopping）。
   - fit 包裝函式寫在 `transductive.py`，不修改 `train.py`、`explore.py`、`explore3.py`。
   - 〔§5.16：已擴充至 T0 = S\* + qemb〕目前只支援 S\* 的 6 個元件名稱；若第 3 輪選了 S\* + G，需要擴充第 0 階段的特徵與元件。
2. **level-2 的 text_oof 對齊**：第 0 階段中，level-2 模型（xgb_stack_F0、tabpfn）在目標列上拿到的是**同一折**的 text_lr 預測
   （第 f 折模型配第 f 折 text_lr 的預測），不是 5 折平均，所以目標 z 不含被平滑過的輸入。
   - 程式中由 `run_cv_keep_folds(fold_inputs=…)` 處理；train 列仍用 text_lr 的 OOF。
3. **第 0 階段的檢查**
   - text_lr 的 r0 OOF 必須與快取 `train_text_lr_r0.npz` 的 OOF **完全相同**（同樣的 fold、沒有 early stopping），否則停止。
   - 其他模型與主路線 r0 快取的最大 |Δ| 只作紀錄：它們本來就會不同。
   - 不覆寫既有檔案；中斷後重跑要加 `--resume`，且會檢查檔案確實屬於這次執行（trackID 與 fold 一致）。
   - 以 trackID 逐列核對，並加上 text_lr 完全相同的檢查，取代 §5.12-3 的「5 個 repeat 重算 0.6800」完整性檢查。
4. **保留 c_k 類別重新平衡**。理由：
   - W 只負責在固定的類別平衡下修正 p(x) 的偏移，先驗偏移是 T1 的工作，T1+W 同時處理兩者。
   - 若把權重改為以 accuracy 為目標（不重新平衡），會與 T1 重複計算先驗。
   - **因此產生的結構性不利（事先寫明）**：
     - 選擇指標是目標 accuracy，而 LOCO 留出群的類別先驗可能很偏斜。單獨的 W（T2s、T3s，以及第 2 階段的 T2、T3）以平衡類別訓練，不利用目標先驗。
     - 所以在先驗偏斜的 LOCO 目標上，W 單獨相對於 T1、T1+W 天生吃虧。
     - W 與 T0 的比較仍公平，因為兩者都以平衡類別訓練。
     - 但在「通過者中取 LOCO 平均最高者」這一步，LOCO 的先驗比 test 更偏斜，會偏好含 T1 的方法；valid 仍是第二訊號。
5. **審查者的其他項目全部修正**
   - `final`：讀任何標籤之前，先以獨占建立的方式寫出 `transductive_final.started` 標記，所以 final 只能執行一次。
     便宜的前置檢查（stage 1 輸出存在、輸入 sha256 未變、stage 2 名稱不重疊、選定者不是第 2 階段方法）在標記之前完成。
   - 合併 stage 2 結果時，名稱與 stage 1 重疊就拒絕。
   - stage 1 記錄所有輸入檔（`tloco_*`、`tr0_*`、`tloco_reference.json`、train/valid 的資料檔）的 sha256，`final` 逐一驗證。
   - `final` 在讀 test 之前，先以相同結構重算 T0 的 valid accuracy，必須與 stage 1 的值完全相同。
   - `save_fold_predictions` 與所有結果 JSON（stage 0、stage 1、final、reference）都以獨占建立寫入，不會靜默覆寫。
   - 參照檢查改為 NaN 安全：`not abs(a − b) <= tol` 再加上 isfinite。
   - **收斂紀錄**：`explore` 的全域 warning filter 會吞掉 ConvergenceWarning，所以改為明確記錄：
     LR 的 `n_iter_ < max_iter` 次數、BCTS 的 `res.success` 與一階殘差（最大梯度）、EM 是否在上限內收斂。
     這些只是診斷，不參與選擇。
   - 文件措辭：§5.1 的 T4 標記；§5.12-3(a) `run_cv_keep_folds` 的介面描述。
   - 自我測試擴充為以合成檔案端到端執行 stage0 → stage1 → final。
     - 只在測試內關閉草稿防呆，並另外驗證「開啟防呆時三個階段都被擋下」。
     - XGB/MLP/TabM 用真的包裝函式在 CPU 上跑；TabPFN 以 CPU 替身（相同輸入 raw + text_oof）代替，因為它需要權重檔與 GPU。

### 5.14 與草稿的差異（標明變更；原 §5.12，先後因插入兩次 lead 決定而改號）

| 草稿原文 | 定稿候選 | 原因 |
|---|---|---|
| T2：domain classifier 估 p_target(x)/p_train(x) | 第 1 階段 T2s 在 z 空間做、只加權 stacker；第 2 階段 T2 用同一份權重重訓基底模型 | LOCO 在 x 空間的支撐集不重疊；第 1 階段只能用快取 |
| T3：e-means（比較 k-means） | 只用 k-means，在 z 空間做 | 少一個候選；e-means 的 loss 較差 |
| T4：quantile 轉換對目標另外 fit | 逐欄分位數對齊 F_s⁻¹∘F_t（對 quantile-normal 欄等價），也作用於 raw 欄 | 讓 XGB 的 raw 輸入一致 |
| T5：信心門檻固定 | 每個預測類別取前 20%（CBST），1 回合 | 絕對門檻依賴信心尺度 |
| §2「T2–T5 可與 T1 疊加」 | 只允許 T1 + 最佳單一加權方法 | lead 決定的組合上限 |
| §3.4 test 報告 | 主指標 accuracy，另附 bal-acc、macro-F1；不做 train+valid 重訓 | 與主路線一致；避免額外的 GPU 任務 |
| （無） | 兩階段設計、第 2 階段條件、再現檢查、程式防呆 | 新增 |
| §3.3 / §5.2 指標 balanced accuracy | 目標 accuracy（balanced accuracy 為次要） | §5.12-1 |
| T4 為候選 | 只報告（探索性） | §5.12-2 |
| valid/test 用 5 個 repeat 平均 | repeat 0、每列一個 fold 模型（相同結構） | §5.12-3 |
| 共用主路線 `loco_*` | 轉導路線自己的第 0 階段乾淨基底模型（內層 early stopping、逐折 text_oof） | §5.13-1、§5.13-2 |
| 完整性檢查 0.6800 | trackID 核對 + text_lr 完全相同 | §5.13-3 |

### 5.15 合成資料自我測試紀錄（原 §5.13；2026-11-27，在 §5.1–§5.8 寫定之後執行；沒有因此修改任何數值）

指令：`CUDA_VISIBLE_DEVICES=-1 uv run --group explore python transductive.py selftest`。全部 20 項檢查通過，只用 sklearn 合成資料。

| 檢查項目 | 結果 |
|---|---|
| EM（已知後驗）還原目標先驗 | L1 誤差 0.021 |
| 純標籤偏移：π_s 等於經驗比例 | 差 6e-12 |
| 純標籤偏移：BCTS+EM 的先驗 L1 | 0.039 |
| 純標籤偏移：accuracy | 0.690 → 0.710 |
| 純標籤偏移：NLL | 0.781 → 0.731 |
| 純標籤偏移：balanced accuracy | 0.705 → **0.668**（符合 §5.3 的理論：標籤偏移校正會降低 balanced accuracy） |
| 未校準的 balanced 模型：π_s 用均勻先驗 vs 用經驗比例 | 先驗 L1 0.031 vs 0.625（§5.3 推理的示範） |
| T2s 權重與真實密度比（log-linear 偏移） | Spearman 0.95 |
| T3s 權重與真實密度比（群集混合比例偏移） | Spearman 0.996 |
| w ≡ 1 的加權 stacker vs `class_weight="balanced"` | 差 0 |
| T0 vs `explore3.loco_score` 的 stacker | 差 0 |
| 打亂留出群標籤後，該群的預測 | 完全不變 |

- 端到端的合成替身資料有強共變量偏移、T0 很弱（LOCO 約 0.38）。在這組資料上，T1 讓 balanced accuracy 大幅下降（valid 0.60 → 0.34）。
  原因：T0 在 valid 上多預測某一類，EM 把該類的 π̂ 推到 0.86（真實值 0.60）。這正是 §5.3 事先寫明的「EM 放大共變量偏移造成的偏差」，不是程式錯誤（純標籤偏移下同一段程式正確）。
- 這只說明方法在何種情況下會失敗，不代表本專案的結果。
- **依 §5.12 修改程式後重跑**（同樣只用合成資料）：26 項檢查全部通過。新增的檢查涵蓋：
  - 逐折格式：存取往返、與 `run_cv` 平均逐位元相同、目標列 i 取 fold (i mod 5)、拒絕錯誤形狀。
  - 選擇指標確為 accuracy，balanced accuracy 保留為次要。
  - T4 不會被選，也不是第 2 階段候選。
  - `loco_reference.json` 讀取器的格式檢查與缺檔報錯。
  - 原有的 20 項結果不變。
- **依 §5.13 修改程式後重跑**（CPU、只用合成資料）：40 項檢查全部通過。
  - 新增的端到端測試：在 scratchpad 內寫出合成的 CSV 與快取，依序執行 stage0 → stage1 → final。
    stage0 用真的 XGB/MLP/TabM 內層 early stopping 包裝函式，在 CPU 上約 10 分鐘。
  - text_lr 的 r0 OOF 與 `train.run_cv` 產生的「主路線」快取完全相同；level-2 的逐折 text_oof 可逐位元重現。
  - 以下各項都被擋下：stage 2 名稱重疊、輸入檔變更、重跑 stage0/stage1/final、覆寫檔案；開啟防呆時三個階段也都被擋下。
  - BCTS 與 LR 全部收斂。
  - 合成資料第一次太容易（text_lr OOF = 1.0），所以把標籤詞改成一半列來自隨機類別後重跑；
    重跑結果 text_lr 0.59、T0 LOCO bal-acc 0.71。這只是測試資料的修正，不涉及任何方法參數。

### 5.16 定稿（2026-11-27 12:54 +08:00）

本節在任何轉導實驗之前寫下，決定 §5.10 唯一的待決項目 T0。§5.1–§5.15 的其他已決定項目都不變。
寫下時沒有任何轉導結果：`outputs/cache/explore` 沒有 `tloco_*` / `tr0_*`，`outputs/` 沒有 `tloco_reference.json` 或 `transductive_*.json`。

1. **T0 = S\* + qemb**（第 3 輪的選定結果 C3）。
   - 出處：`outputs/explore3_results.json` 的 `summary.selected` = `"S*+qemb"`。
   - 依草稿 §4 與 §5.10 事先寫定的規則（T0 = 第 3 輪的選定結果）機械地決定；下列 held-out 結果沒有影響這個選擇。
   - 6 個元件，依 `explore.Runner.components` 的順序：

     | 元件 | 輸入（與第 3 輪相同） | 第 0 階段的 early stopping（§5.13-1） |
     |---|---|---|
     | `text_lr` | TF-IDF（`train.fit_text_lr`） | 無，不變 |
     | `xgb_audio` | `raw` | 內層 15% early stop，再以 best_iteration + 1 用該折全部訓練列重訓 |
     | `mlp_r3_qemb` | `num` + `qemb_std` + `text`（`explore3.mlp_dense3`） | 內層 85% 訓練，保留內層 15% 的最佳 checkpoint |
     | `xgb_stack_r3_qemb` | `raw` + `qemb_raw` + `text_oof`（`explore3.Runner3.xgb_stack`）；level 2 | 同 `xgb_audio` |
     | `tabm` | 不變（音訊+meta、text SVD、類別 meta） | 同 `mlp_r3_qemb` |
     | `tabpfn` | 不變（`raw` + `text_oof`）；level 2 | 無，不變 |

   - **qemb 特徵**
     - 讀取第 3 輪在 GPU 上建好的 `outputs/cache/explore/r3_qemb.npz`（Qwen3-Embedding-0.6B，tags 與 title 各一半），只讀、不重建。
     - PCA-64（`random_state=0`）與 StandardScaler 只 fit 在 train 上，與 `explore3.add_round3_features` 的 qemb 部分逐行相同（自我測試逐位元驗證）。
     - 不建 llm / km / em。
     - 第 0 階段把 `r3_qemb.npz` 的 sha256 記在 `transductive_stage0.json` 與 `tloco_reference.json`。
   - **T4**：只改 151 個音訊+數值 meta 欄位。qemb 是文字特徵，T4 版本的 valid/test 沿用同一份 qemb（§5.6「文字特徵不變」）。
   - T0 的 LOCO 與 valid/test 數字全部由第 0 階段的乾淨模型重算。下列主路線數字不作為轉導路線的對照值（§5.12-3(b)、§5.13-1）。
2. **程式**（落實 §5.10 與 §5.13-1 最後一點）
   - `transductive.py stage0` / `stage1` 改以 `--t0-groups` 指定 T0，取代 §5.10 的 `--components`。
     - 預設讀 `outputs/explore3_results.json` 的 `summary.selected`，即 `qemb`。
     - 只給旗標、不給值時為 S\*（保留，供測試）；與登記值不同時印出警告。
     - stage 1 以 `tloco_reference.json` 的元件清單核對，T0 與第 0 階段不同就停止。`final` 沿用第 1 階段記錄的元件。
   - **快取名稱**：`tloco_<元件>_r0_folds.npz`、`tr0_<元件>_r0_folds.npz`，共 12 個檔案。
     - 定稿時 `outputs/cache/explore` 共 173 個項目，前綴只有 `emb_`、`loco_`、`nltk_data`、`r3_`、`train_`、`tv_`，沒有 `tloco_` / `tr0_`，不會衝突。
     - 第 0 階段本來就不覆寫既有檔案。
   - **防呆不變**：草稿狀態擋下三個階段；所有輸出以獨占建立寫入；`--resume` 檢查檔案屬於這次執行；
     text_lr 的 r0 OOF 必須與 `train_text_lr_r0.npz` 完全相同，否則停止。
   - **GPU 指令**（lead 在 GPU 空出後執行）：`uv run --group explore python transductive.py stage0`。
     依第 2、3 輪 log 的單模型時間估計約 35 分鐘（30–45 分鐘），其中 TabPFN 約 17 分鐘。
3. **定稿當下已看過的資訊（揭露）**
   - 第 3 輪的全部結果：`outputs/explore3_results.json` 全文，以及 `outputs/explore3_log.txt` 的末段。
     - train 上 5×5 repeated CV 的平均 balanced accuracy：S\* 0.7248、+llm 0.7232、+qemb 0.7264、+km 0.7250、+em 0.7238；只有 qemb 通過。
     - 主路線 LOCO 閘門的 balanced accuracy：S\* 0.6173、S\* + qemb 0.6208。
       這是主路線的 LOCO（基底模型以留出群做 early stopping，即 §5.13-1 指出的洩漏），不是轉導路線的 T0 參照值。
     - log 中主路線 LOCO 各基底模型的 OOF balanced accuracy：text_lr 0.4282、xgb_audio 0.5420、mlp_F0 0.6321、xgb_stack_F0 0.6084、
       tabm 0.6352、tabpfn 0.6188、mlp_r3_qemb 0.6216、xgb_stack_r3_qemb 0.5998。
     - held-out（只以 train 訓練）：

       | 設定 | valid acc | test acc | test macro-F1 |
       |---|---|---|---|
       | S\* | 0.6800 | 0.5327 | 0.5401 |
       | S\* + llm | 0.6778 | 0.5350 | 0.5456 |
       | **S\* + qemb（選定）** | 0.6733 | 0.5444 | 0.5503 |
       | S\* + km | 0.6756 | 0.5444 | 0.5496 |
       | S\* + em | 0.6778 | 0.5397 | 0.5470 |

     - 選定者：test 95% CI [0.4977, 0.5911]；McNemar 對 v1 為 19 vs 18（p = 1.0），對 S\* 為 5 vs 10（p = 0.3018）。
     - train+valid 重訓後 test 0.5537（95% CI [0.507, 0.6005]）。
     - 診斷：Qwen3-4B zero-shot 在 train 上 acc 0.2333 / balanced accuracy 0.2236；記憶化子集 tags only 0.2435 / 0.2328，tags+title 0.2825 / 0.2691；
       k-means loss km 65.44、em 67.36。
   - S\* + qemb 的 valid 比 S\* 低（0.6733 vs 0.6800），test 比 S\* 高；T0 照規則取第 3 輪選定結果，沒有因此改變。
   - **撰寫者未看過**：任何轉導方法在專案資料上的結果（尚不存在）；`outputs/cache/explore/*.npz` 的內容（只列出檔名以檢查名稱衝突）；
     `data/valid_labels.csv`、`data/test_labels.csv`；第 3b 輪與第四輪的任何輸出（`outputs/explore3b_*`、`outputs/explore4_*`）。
4. **自我測試**（CPU、只用合成資料，在本節的 T0 寫定之後執行；沒有因此修改任何數值）
   - 指令：`CUDA_VISIBLE_DEVICES=-1 uv run --group explore python transductive.py selftest`。結果：48 項檢查全部通過（原 40 項 + 新增 8 項），約 13 分鐘。
   - 新增或改寫的檢查：
     - 元件名稱與 `explore3.vname` 相同；`summary.selected` 的解析；llm / km / em 與重複的組被拒絕。
     - qemb 特徵與 `explore3.add_round3_features` 逐位元相同（km / em 以替身略過）；T4 版本沿用同一份 qemb；缺檔或列數不符時停止。
     - mlp / xgb_stack 的名稱與輸入矩陣，和 `explore3.Runner3`（S\* 則為 `explore.Runner`）實際建出的完全相同。
     - 合成 `r3_qemb.npz` 上的 stage0 → stage1 → final 端到端（stage0 約 10 分鐘）；第 0 折的 `xgb_stack_r3_qemb`（含逐折 text_oof）與 `mlp_r3_qemb` 逐位元重現。
     - S\* 路徑：stage0 `--resume` 重用 8 個與組無關的檔案，只重訓 mlp_F0 / xgb_stack_F0；stage1 拒絕與第 0 階段不同的 T0。
     - 防呆改為對合成的狀態列檢查（草稿擋下三個階段、定稿通過），所以自我測試不受本文件狀態影響。

### 5.17 實作解讀（stage 2）（2026-11-27 (+08:00)，任何第 2 階段結果之前）

第 1 階段的 `stage2_run` 為 `{T2: False, T3: False, T5: True}`（LOCO 偽標籤合併精確度 0.848 ≥ 0.80），所以依 §5.8 第 7 點須執行 T5。
本節只寫下實作 §5.7 T5 時需要、但前文沒有逐字規定的細節的讀法；§5.1–§5.16 已決定的項目一律不變。

- **寫下當下**：`outputs/` 沒有 `transductive_stage2.json`，`outputs/cache/explore` 沒有任何 `t5` 開頭的檔案（只列檔名檢查名稱衝突）。
- **撰寫者已看過（揭露）**：第 0、1 階段的 log 與 JSON（`transductive_stage0*`、`transductive_stage1*`），包括第 1 階段各方法的 LOCO / valid 分數、沒有方法通過、選定 T0。
- **撰寫者未看過**：`data/valid_labels.csv`、`data/test_labels.csv`，以及任何 `outputs/explore3b_*`、`outputs/explore4_*`。
- 程式：`transductive.py stage2`（GPU）；自我測試只用合成資料。

1. 〔理由見 §5.17 更正 4〕**stacker**：§5.7 寫「偽標籤列不進 stacker 的訓練資料；stacker 照 T0」。讀法：T5 的 stacker 就是 T0 的 stacker。
   - 同一份來源 z（第 0 階段的 LOCO OOF；valid 為 repeat-0 OOF）、同樣的標籤與 `class_weight="balanced"`。
   - 只有目標端的輸入換成重訓後基底模型對目標的預測。
   - 重訓後的基底模型沒有來源端 OOF（需要每折再巢狀 5×4 次訓練，§5.2 已寫明不做），所以 stacker 不以新的 z 重新擬合。
2. **偽標籤的來源與範圍**
   - LOCO 第 f 折：T0 對留出群 f 的預測（stacker 只用其他 4 群的 z 與標籤）。
   - valid：T0 在相同結構下對 valid 的預測（每列一個 fold 模型）。這一組偽標籤由 5 個 fold 模型共用。
   - test：只在 `final`、且 T5 被選定時才做，方式同 valid（見第 9 點）。
   - CBST 在整個目標（留出群或整個 split）上，逐「預測類別」取最大後驗最高的 20%（向上取整）；1 回合；權重 1。
3. **內層 early stopping**：內層 85/15 切分只在該折的**真標籤訓練列**上做，切法與第 0 階段相同，所以真標籤列的內層切分與第 0 階段逐列相同。
   偽標籤列不參與切分，一律放在訓練側，永遠不在任何 early stopping 集中：
   - XGB：early stopping 模型的訓練列（內層 85% + 偽標籤列），以及以 `best_iteration + 1` 重訓的列（該折全部訓練列 + 偽標籤列），都含偽標籤列。
   - MLP、TabM：在「內層 85% + 偽標籤列」上訓練，以內層 15%（只有真標籤）選 checkpoint。
   - text_lr、TabPFN（沒有 early stopping）：訓練列 = 該折訓練列 + 偽標籤列。
4. 〔MLP / TabM 的 early stopping 損失權重見 §5.17 更正 1〕**類別平衡權重**（§5.7「在 train ∪ 偽標籤上重算」）：沿用各模型在第 0 階段原本的平衡方式，只是改在「含偽標籤列的訓練列」上計算。
   - 各模型：XGB 的 `compute_sample_weight("balanced")`、MLP / TabM 的 `compute_class_weight("balanced")`、text_lr 的 `class_weight="balanced"`、TabPFN 的 `balance_probabilities`。
   - early stopping 集的權重只由真標籤列計算。
   - 「權重 1」：偽標籤列在類別平衡之前與一筆 train 列相同，不另乘係數。
5. **level-2 的 text_oof**：xgb_stack 與 tabpfn 的 text_oof 一律沿用第 0 階段的 text_lr 預測。
   - 真標籤訓練列：第 0 階段的 text_lr OOF。
   - 目標列（不論作為偽標籤訓練列，或作為被預測的列）：第 0 階段第 f 折 text_lr 對它的預測（LOCO 即其 OOF）。
   - 理由：訓練列的 text_oof 必須來自沒訓練過該列的模型，而重訓後的 text_lr 已用偽標籤訓練過這些列；這樣同一列在訓練與預測時也取相同的值。
   - 重訓後的 text_lr 只作為 z 裡的 text_lr 元件。
6. **其餘照第 0 階段**
   - 同一組 LOCO / repeat-0 fold，超參數與種子不變（MLP `1000·s + va[0]`、TabM / TabPFN `va[0]`、XGB 0；`va` 與第 0 階段相同）。
   - valid 結構中，每個 fold 模型也預測自己的留出折，即 T5 的 train OOF。它只作診斷，依 §5.12-3(a) 存檔。
7. **目標標籤**
   - LOCO 留出群的標籤在任何 fit 之前被 T0 的預測類別覆蓋；valid / test 的標籤不是重訓的輸入。
   - 目標標籤只用於計分與診斷（偽標籤精確度）。
   - 第 0 階段的單層 OOF 限制（§5.2）由 T0 與 T5 共同承擔。
8. **採用規則**（§5.8 第 2、5 點與 §5.12-1）：T5 只需贏過 T0。
   - 條件：LOCO 5 個 fold 的 accuracy 平均 > T0，且至少 4/5 個 fold 嚴格較高，且 valid accuracy ≥ T0（相等算「不低於」）。
   - stage 2 記錄是否通過與暫定選擇；最終選擇由 `final` 依 §5.8 第 6 點重算。
9. **test 只在 final**
   - 〔措辭更正見 §5.17 更正 3〕stage 2 不載入 test（連特徵都不讀）。特徵只用 train + valid 建立；所有轉換只 fit 在 train，所以與第 0 階段相同（自我測試逐位元驗證）。
   - 若 `final` 選定 T5：在 `transductive_final.started` 標記之後、讀取 test 標籤之前，只用 train 標籤與 test 特徵完成 test 的偽標籤與重訓（存為 `t5te_*`），之後才讀 test 標籤計分。
     這就是 §5.8 第 9 點「test 預測由第 2 階段的 GPU 程式產生」：同一段 stage-2 程式，在 `final` 內執行。
   - T5 的 test 分數照 §5.8 第 9 點附 bootstrap 95% CI 與對 T0 的 McNemar。
   - T5 未被選定時，不計算它的 test 分數（§5.8 第 9 點只要求列出第 1 階段候選，另算需要 GPU）。
   - 若 test 重訓在標記之後中斷，依 §5.13-5，`final` 不能重跑，由 lead 決定如何處理。
10. **防呆與再現檢查**（全部在重訓之前，任一不符就停止）
    - stage 2 只在 `stage2_run["T5"]` 為 True 時執行；若有其他方法被標記但沒有實作，也拒絕執行。
    - 再現：
      - T0 的 LOCO 合併 balanced accuracy = `tloco_reference.json`（差 < 1e-9）。
      - T0 各 fold 與 valid 的結果 = 第 1 階段（差 < 1e-12）。
      - LOCO 偽標籤合併精確度 = 第 1 階段的值，且與旗標一致。
    - 第 1 階段輸入的 sha256 未變；`r3_qemb.npz` 的 sha256 = 第 0 階段紀錄；由 stage-2 特徵重算的 LOCO 分群與第 0 階段相同。
    - 不含偽標籤時走 T5 程式路徑的第 0 折：text_lr 必須與第 0 階段完全相同（LOCO 與 repeat 0）。其餘有 early stopping 的模型只記錄最大差異，因為 GPU 不保證逐位元相同。
    - 輸出以獨占建立寫入；中斷後加 `--resume`，只重用屬於這次執行的檔案（trackID、fold、偽標籤都一致）。
    - `final`：
      - 第 1 階段標記需要第 2 階段、而 stage-2 輸出不存在時，拒絕執行。
      - 核對 stage-2 輸出所對應 stage-1 檔案的 sha256，以及 stage-2 的輸入與 T5 檔案的 sha256。
      - 標記之後，以 T5 檔案重算 T5 的 LOCO / valid 結果，必須與 `transductive_stage2.json` 相同。
11. **檔案**
    - `t5loco_<模型>_r0_folds.npz`：每列由留出它的 fold 模型預測；`train_fold_id` = LOCO fold；另存 `pseudo_rows` / `pseudo_labels` / `pseudo_fold`。
    - `t5r0_<模型>_r0_folds.npz`：`oof`、`valid_folds`，另存 `pseudo_rows` / `pseudo_labels`。
    - `t5te_<模型>_r0_folds.npz`：只在 `final` 選定 T5 時寫出。
    - 結果寫入 `outputs/transductive_stage2.json`，鍵 `results.T5` 的格式與第 1 階段的結果相同。
12. T4 不在 stage 2 執行（§5.12-2）。
13. **GPU 指令與時間估計**（lead 在 GPU 空出後執行）：`uv run --group explore python transductive.py stage2`，中斷後加 `--resume`。
    - 依 `transductive_stage0_log.txt` 的單模型時間估計約 25 分鐘（23–32 分鐘；與其他 GPU 任務共用時更久）：
      - LOCO：第 0 階段 597 秒，訓練列多約 5%，約 630 秒。
      - valid：非 TabPFN 模型約 335 秒；TabPFN 每折預測 1986 列（第 0 階段 tr0 為約 3300 列，718 秒），約 340–430 秒。
      - 檢查與特徵：約 2–3 分鐘。
    - 若 `final` 選定 T5，`final` 需要 GPU，並另需約 12 分鐘重訓 test 端。
14. **自我測試紀錄**（CPU、只用合成資料，在第 1–13 點寫下之後執行；沒有因此修改任何數值）
    - 指令：`CUDA_VISIBLE_DEVICES=-1 uv run --group explore python transductive.py selftest`。
    - 結果：58 項檢查全部通過，約 27 分鐘（其中 stage2 約 11 分鐘、final 的 T5 test 重訓約 4 分鐘）。
    - 新增的 stage-2 檢查：
      - 旗標為 False、或有被標記但沒有實作的方法時，stage2 拒絕執行，且不寫出任何檔案。
      - 不含 test 建立的特徵與第 0 階段逐位元相同。
      - 以 spy 監看每個 early stopping 集：40 次含偽標籤的 fit 中，偽標籤列都不在 early stopping 集，且都在訓練側。
      - CBST 的列數與標籤正確，12 個 T5 檔案寫出。
      - 〔範圍更正見 §5.17 更正 2〕T0 與第 1 階段完全相同；不含偽標籤的 T5 路徑在 CPU 上與第 0 階段逐位元相同。
      - 採用規則與手算一致；由檔案重算的 T5 結果與 JSON 相同。
      - 目標標籤只用於計分：打亂 LOCO 第 0 折的留出標籤、或把 valid 標籤全設為 −1，6 個模型重訓後的預測完全不變。
      - `--resume` 只重用屬於這次執行的檔案；stage 2 只能執行一次。
      - `final`：
        - 合併 T5 並依 §5.8 選擇。
        - 標記前拒絕：缺少 stage 2、名稱重疊、T5 檔案變更、stage-1 輸入變更。
        - 在測試內強制選定 T5 後跑完整的 T5 test 路徑：所有標籤讀取都在標記之後，test 標籤只在 6 個 `t5te_*` 檔案寫完後才讀。
      - 草稿狀態列也擋下 stage2。
    - 合成資料上 T5 未通過（LOCO 平均 0.700 vs T0 0.706，valid 0.860 vs 0.877）。這只說明程式行為，不代表本專案的結果。

#### §5.17 更正（2026-11-27 15:00 (+08:00)，獨立審查之後、任何第 2 階段結果之前）

獨立審查核對了 stage2 / final：沒有洩漏，CBST、stacker、種子與 fold、採用規則、防呆都與 §5.7 / §5.8 一致；
在合成資料第 0 折上，不含偽標籤的 held-out 路徑 6 個模型都與第 0 階段相同。
本更正修正第 1–14 點中的錯誤敘述，並記錄依審查補上的程式檢查。第 1–14 點原文保留，以〔§5.17 更正 n〕標記；
**沒有改變任何方法上的讀法或數值**，T5 的定義不變。寫下時，`outputs/` 仍沒有 `transductive_stage2.json`。

1. **第 4 點的敘述對 MLP 與 TabM 不正確**：「early stopping 集的權重只由真標籤列計算」只對 XGB 成立
   （`sample_weight_eval_set` 由內層 15% 自己的標籤計算）。
   - MLP：`train.train_mlp` 的 early stopping 損失沿用由訓練標籤算出的類別權重（`train.py:149`、`:155`）。
   - TabM：`explore.train_tabm` 同樣如此（`explore.py:169`、`:183`）。
   - 在 stage 2 中，這些訓練標籤包含偽標籤列。這是第 0 階段配方本身的行為，不是洩漏：
     偽標籤列不在 early stopping 集內，只有 early stopping 損失的類別權重受訓練標籤計數影響。
   - 同樣地，TabM 的分箱（`explore.py:164`，`compute_bins(xn[tr])`）與 TabPFN 內部的前處理，都 fit 在包含偽標籤列的訓練列上。
2. **第 14 點「不含偽標籤的 T5 路徑與第 0 階段逐位元相同」的範圍**：實際檢查的範圍如下。
   - 自我測試（CPU）：
     - LOCO 第 0 折：text_lr、xgb_audio、mlp、xgb_stack、tabm。
     - repeat-0 第 0 折（valid 結構）：text_lr、xgb_audio、xgb_stack。
     - 以上最大差異皆為 0。TabPFN（CPU 替身）不在這項檢查內。
   - 專案執行時（GPU）：
     - text_lr、xgb_audio、xgb_stack 在 LOCO 與 repeat-0 第 0 折都必須逐位元相同，否則 stage 2 停止。
     - MLP / TabM 只在 LOCO 第 0 折記錄差異，因為 torch 的 GPU kernel 不保證逐位元相同。TabPFN 不檢查。
   - XGB 要求完全相同、不設容許差，理由如下：
     - XGBoost 1.1 之後，單機 GPU `hist` 的分類以預先捨入的直方圖加總做到確定性；文件只把 GPU ranking objective 列為不確定。
       來源：https://github.com/dmlc/xgboost/issues/5023 、https://github.com/dmlc/xgboost/pull/5361 、
       https://xgboost.readthedocs.io/en/release_1.6.0/gpu/index.html 。
     - 本專案以同一張 RTX 4060、同一個鎖定的 xgboost 版本（3.4.1）重跑。
     - 若這項檢查停止，視為再現失敗，交 lead 調查；不事後放寬。
3. **第 9 點措辭**：「stage 2 不載入 test（連特徵都不讀）」不精確。
   - stage 2 不讀 test 的標籤，也不讀 test 的特徵 CSV。
   - 但 `explore.prepare` 經 `explore.embeddings` 載入快取的 e5 檔 `emb_train.npz`，其中含一個 `test` 陣列：只是特徵，沒有被使用。
   - 第 0 階段的 `tr0_*` 檔也含 test 的預測；stage 2 只讀取需要的鍵，不載入它。
4. **第 1 點的理由更正**：原文說「重訓後的基底模型沒有來源端 OOF」，這只對 LOCO 成立。
   - valid / test 結構中，T5 的 fold 模型確實有 train OOF（`t5r0_*` 的 `oof`，診斷用）。
   - 改正後的理由：
     - stacker 一律用第 0 階段的來源 z（即 T0 的 stacker），是為了與主要訊號 LOCO 一致：LOCO 上沒有巢狀訓練就沒有 T5 的來源 OOF。
     - 這也符合 §5.7「stacker 照 T0」。
     - 這樣兩個訊號（LOCO 與 valid）評估的是同一個 T5 定義。
   - 讀法本身不變。
5. **依審查補上的程式檢查**（不改變 T5 的定義）
   - 第 2 點的嚴格再現檢查（見上）。
   - `--resume`：每個 T5 檔案與 stage-2 / final 報告都記錄 `transductive.py`、`train.py`、`explore.py`、`explore3.py` 的 sha256；
     程式不同時拒絕重用。
   - text_lr 重訓的收斂次數記入 `FIT_LOG`（`text_lr_fits` / `text_lr_not_converged`）。
     為此 text_lr 改由 `transductive.fit_text_lr_logged` 擬合，與 `train.fit_text_lr` 的估計器和參數相同；
     自我測試（與主路線快取完全相同）與 stage 2 的嚴格再現檢查都驗證兩者一致。
   - 移除沒有使用的 `t5_sample_weights`。對應的自我測試改為直接檢查 XGB 實際的樣本權重在「train ∪ 偽標籤」上類別平衡。
   - `final` 選定 T5 時，在標記之前先做一次不讀任何標籤的 smoke：
     - 第 0 折中 1024 筆訓練列，假標籤 = 列索引 mod K，假偽標籤 = text_lr 第 0 階段的 test 預測。
     - 6 個模型各 fit 一次並預測 test 特徵，不寫任何檔案。
     - 它只是程式路徑檢查，不產生任何結果。讓 GPU / 權重檔 / 形狀錯誤在標記之前出現，`final` 因此仍可重跑。
6. **自我測試重跑**（CPU、只用合成資料）：`CUDA_VISIBLE_DEVICES=-1 uv run --group explore python transductive.py selftest`。
   - 59 項檢查全部通過，約 25 分鐘。
   - 相對第 14 點：移除 1 項（`t5_sample_weights`），新增 2 項。
     - 嚴格再現元件即使只差 1e-9，stage 2 也會停止。
     - smoke 中途失敗時不留下標記。
   - 擴充的檢查：XGB 權重在「train ∪ 偽標籤」上平衡；`--resume` 拒絕程式不同的檔案；final 報告記錄 smoke 與程式 sha256。
   - 第 2 點的 8 個零偽標籤差異全為 0；text_lr（`fit_text_lr_logged`）與主路線 `train.fit_text_lr` 的快取完全相同。
