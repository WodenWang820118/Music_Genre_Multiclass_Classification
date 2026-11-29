# 預先登記：第 6 輪——特徵選擇（適度放棄特徵能否提高預測）

登記時間：2026-11-28 08:55 (+08:00)，在任何本輪模型計算之前寫下。

使用者（2026-11-28）：「目前的研究已經卡在受限於資料本身的分布而預測率沒有顯著拉高。但是是否有挑選特徵的問題? 也就是適度放棄某些特徵反而能提升整體的預測機率? 請上網找相關資料並開始假設、實作、驗證。」

## 0. 文獻（登記前查證）

- **贊成「丟掉偏移的特徵」**：Uber 的 adversarial validation（Pan et al., AdKDD 2020, arXiv 2004.03045）依 train／test 判別器的特徵重要度排序、移除漂移特徵；DataFix（Barrabés et al., NeurIPS 2023, arXiv 2312.04546）反覆移除判別器最重要的特徵直到偵測不到偏移。兩者的目標是偵測與修正偏移，不保證 OOD 準確率提高。
- **贊成「選不變的特徵」**：Rojas-Carulla et al.（JMLR 2018）、Magliacane et al.（NeurIPS 2018, arXiv 1707.06422）：挑選 P(y|x_S) 在各環境不變的特徵子集；一般的特徵選擇器不知道分布會變，可能選到無法轉移的特徵。
- **反對**：Nastl & Hardt（NeurIPS 2024, arXiv 2402.09891）在 16 個表格資料集上發現，用全部特徵的模型 OOD 準確率不低於只用因果特徵的模型，沒有任何一個資料集例外。TableShift（arXiv 2312.07577）：ID 與 OOD 準確率呈線性關係（ρ = 0.81）。
- **同分布下的雜訊特徵**：Cherepanova et al.（NeurIPS 2023, arXiv 2311.05877）：無資訊、重複的特徵會傷害表格神經網路，樹模型有內建的選擇；Lasso 類方法在困難設定下最好。
- **模型選擇用哪一份資料**：Gulrajani & Lopez-Paz（ICLR 2021, arXiv 2007.01434）：領域泛化的結論高度取決於模型選擇用的驗證資料（訓練領域、留出領域、或目標領域的 oracle）。本輪因此把三種選擇依據分成三條路線，分開報告。
- MIR 領域：沒有找到針對 Million Song Dataset 曲風特徵的可靠 ablation（只有學生報告，結論互相矛盾）。

結論：文獻對「丟特徵能改善偏移下的準確率」沒有一致的支持；需要在本資料上直接檢驗。

## 1. 登記當下已看過的資訊

- 所有輪次的 train CV、valid、test 結果（`docs/report.md` §3.2 第 1–21 項）。
- 與本輪直接相關、已知的 held-out 結果（融合 MLP，`outputs/run_log.txt`）：
  - 只用音訊+meta（等於丟掉 tags 與 title）：valid 0.540、test 0.449；只用 tags：valid 0.584、test 0.449；音訊+meta+tags：valid 0.693、test 0.526。
  - 加 title：valid 0.693 → 0.669、test 0.526 → 0.547（方向不一致）。所以「丟 title」與「丟 tags」在 held-out 上的大致方向已知。
  - 單模型：text_lr valid 0.558／test 0.437；xgb_audio valid 0.533／test 0.463。
- KS 檢定：train 對 test 有 76/151 個數值欄在 p < 0.001 下分布不同；adversarial AUC 0.81–0.85（全部音訊+meta 一起）。**尚未看過**逐群或逐欄的偏移量。
- 今天為了定義特徵群，看了 train 148 個音訊欄的平均、標準差、最小、最大與相鄰欄的相關係數（**只用 train 特徵，沒有用標籤，也沒有用 valid／test**）。
- **尚未看過**：任何「丟掉一群音訊或 meta 特徵」的結果（train CV 或 held-out）。

## 2. 特徵群（由欄位尺度與相鄰相關的結構決定，不看標籤）

音訊欄的結構：前 24 欄（12 + 12）之後是 4 個長度 31 的重複區塊（4 + 13 + 12 + 2）。括號內的名稱是依結構推測的（MSD timbre；MARSYAS 式的 4 種統計量），**只當標籤用，本輪的任何結論都不依賴這個推測**。

| 群 | 欄位 | 維度 |
|---|---|---|
| `a_tmean`（timbre 平均） | vect_1–12 | 12 |
| `a_tvar`（timbre 變異） | vect_13–24 | 12 |
| `a_spec`（頻譜 4 項 × 4 統計量） | vect_25–28、56–59、87–90、118–121 | 16 |
| `a_mfcc`（MFCC 13 × 4） | vect_29–41、60–72、91–103、122–134 | 52 |
| `a_chroma`（chroma 12 × 4；區塊內相鄰相關 0.97–1.00） | vect_42–53、73–84、104–115、135–146 | 48 |
| `a_csum`（每區塊最後 2 欄 × 4） | vect_54–55、85–86、116–117、147–148 | 8 |
| `m_num` | loudness、tempo、duration | 3 |
| `m_cat` | key、mode、time_signature | 3 |
| `t_tags` | 歌詞詞袋 TF-IDF | 詞彙 4760 |
| `t_title` | 歌名字元 n-gram TF-IDF | 8000 |

## 3. 配置（13 個）

代理模型 = **S**（v1 的 4 個成員：text_lr、xgb_audio、mlp、xgb_stack；LR stacker C = 0.05），設定與第 2 輪的 S／F0 完全相同（5×5 repeated CV、MLP 每折 3 個 seed、同樣的切分與 stacker 巢狀 CV）。
用 S 而不用 C5 的理由：每個配置都要重訓所有成員，C5 的成本約為 S 的 5 倍以上；S、S\*、C4、C5 在 held-out 上彼此沒有可偵測的差異（§5.3、§9d）。

- `full`：全部特徵，經本輪的新程式路徑重跑（A/A 對照：與快取的 S 比較，量出「同一設定重跑」的雜訊）。
- `drop_<群>` × 10：從**所有成員**的輸入移除該群（title 或 tags 被移除時，text_lr 只用剩下的那一個；`m_cat` 同時移除 one-hot 與 raw 欄）。
- `corr95`（細粒度、不看標籤）：151 個數值欄（音訊 + loudness／tempo／duration），依欄位順序貪婪處理；某欄與任何已保留欄的 |Spearman ρ|（train）> 0.95 就移除。
- `tags_mindf10`（細粒度、不看標籤）：tags 的 TF-IDF 由 `min_df=2` 改為 `min_df=10`。

所有轉換只在 train 上 fit。valid／test 的**特徵**照各輪慣例用於產生預測（無標籤）。

## 4. 假說與預期（先寫下）

- **H1（同分布）**：存在一個配置，train CV 高於 `full`。預期：**不成立**。樹模型對無用特徵不敏感；MLP 已有輸入 dropout 0.25 與 dropout 0.5。預期 `drop_a_chroma`、`drop_a_csum`、`corr95`、`tags_mindf10` 接近 0（|Δ| < 0.003）；`drop_t_tags`、`drop_a_mfcc`、`drop_a_tmean` 下降最多。
- **H2（偏移）**：存在一個特徵群，移除後 valid 與 test 的準確率**都**提高。預期：**不成立**（Nastl & Hardt；第 5 輪顯示 valid 與 test 的偏移彼此不通用）。最可能出現正值的是 `drop_t_title`（已知 valid +、test −）。
- **H3（adversarial 剪除的前提）**：偏移越大的群，移除後 target 準確率改善越多。預期：不成立，偏移大的群同時是最有資訊的群（timbre、MFCC）。
- 若 H1、H2 都不成立，結論是：「在群的層級，沒有特徵選擇的問題；天花板不在特徵子集」。

## 5. 步驟與規則

### 5.1 `train` 階段（不讀 valid／test 標籤）

1. 13 個配置各訓練 5 個 repeat；記錄每個 repeat 的 stack 分數（巢狀 CV balanced accuracy）與各成員的單模型 OOF 分數；存下各配置的 held-out 機率（stacker 在 repeat 平均的 OOF 上訓練；held-out = 25 個折模型的平均，同 `explore.fit_stack`）。輸入完全相同的成員共用快取（例如移除音訊群不影響 text_lr）。
2. **守門**：`full` 的 text_lr OOF 須與快取的 S 相符（容差 1e-6）；xgb_audio、mlp、xgb_stack 的單模型 OOF balanced accuracy 相差 ≤ 0.01；每個 repeat 的 stack 分數相差 ≤ 0.005。不符即中止。
3. **主路線選擇（只用 train）**。對照 = `full`（新路徑）。配置**通過** = 以下三項都成立：
   - 平均 stack 分數較高；
   - **5/5** 個 repeat 都較高（比各輪的 4/5 嚴格：本輪有 12 個候選，4/5 規則在虛無下每個候選約有 19% 的機率通過）；
   - 平均增益 ≥ 0.003（已知同一設定重跑可差 0.002）。
   各輪的 4/5 規則的結果也並列報告，但不用於選擇。
   - 沒有配置通過 → 主路線維持全部特徵。
   - 一個通過 → 選它。
   - 兩個以上通過 → 訓練聯集（同時套用所有通過的移除）；聯集須以同樣三項條件勝過 `full` 且平均不低於最好的單一配置才採用，否則採用最好的單一配置。
4. **LOCO 關卡**（只在有配置被選中時）：與第 3 輪相同的 LOCO（`KMeans(10, n_init=10, random_state=0)`，以 `full` 的音訊+meta 151 欄分群；`GroupKFold(5)`）。被選中配置的 LOCO 分數低於 `full`（同一路徑重算）→ 放棄，維持全部特徵。限制同前：基底模型以留出群做 early stopping。
5. **逐群偏移量（無標籤）**：對 10 個群，各自只用該群的特徵計算 adversarial AUC（train 對 valid、train 對 test；做法同 `ablation.py` 的 `adversarial_auc`：數值群用 XGBoost、文字群用 LR）。
   **轉導候選 T-adv**：對每個 target，「移除 AUC 最高的那一群」；這就是已訓練的某個 `drop_<群>`，不需額外訓練。選擇在讀標籤前寫入檔案。
6. **單群模型（描述用，只用 repeat 0）**：每個數值群各訓練一個只用該群的 XGBoost，tags、title 各一個 LR；記錄 OOF balanced accuracy 並存下 held-out 機率。
7. 寫出 `outputs/round6_train.json`（含主路線選擇、T-adv 的選擇、A/A）。

### 5.2 `valid` 階段（讀 valid 標籤；不讀 test 標籤）

- 12 個候選各自對 `full` 計算 valid 準確率差與 exact McNemar p。
- **valid 選擇路線 V**：候選集 = {Δvalid > 0 且 McNemar p < 0.05}。
  - 空 → V = `full`（結論：valid 上沒有可偵測的有害配置）。
  - 一個 → V = 該配置。
  - 兩個以上 → 訓練聯集；V = 聯集（若它的 valid 準確率 ≥ 最好的單一配置），否則 V = 最好的單一配置。
- 寫出 `outputs/round6_valid.json`。valid 的標籤在這裡用於**選擇**，所以 V 的 valid 分數不是 held-out 成績。

### 5.3 `final` 階段（讀 test 標籤，只執行一次）

對所有配置報告 test 準確率、macro-F1、bootstrap 95% CI、對 `full` 的差與 exact McNemar p；12 個候選的 p 做 Holm 校正。

- **主路線**：若 5.1 選中某配置 → 它對 `full` 的 valid／test 比較；否則只報 `full`。
- **路線 V**：V ≠ `full` 時，V 對 `full` 的 test 比較（McNemar）。
- **T-adv**：兩個 target 各自的配置對 `full` 的 target 準確率比較；並報告 10 個群的「AUC」與「移除後 target 準確率差」的 Spearman 相關（H3；n = 10，只做描述）。
- **診斷 D（H2，解釋用，不做選擇）**：
  - 「確認有害」= Δvalid > 0 且 Δtest > 0 且 test 的 Holm 校正 p < 0.05。
  - 「有跡象」= Δvalid > 0 且 Δtest > 0，且 valid 或 test 至少一個未校正 p < 0.05。
  - 其餘 = 沒有證據。
  - 並列「oracle」：12 個候選中 test 最高者。這是事後挑選，**不可當成模型成績**；12 個純雜訊的差值，最大值的期望約 +2 到 +2.5 pt（單一差值的標準誤約 1.5 pt），低於這個幅度的 oracle 增益沒有意義。
- 單群模型的 held-out 準確率（描述：哪一群在 train 上有資訊但轉移不過去）。
- 輸出：`outputs/round6_results.json`、`outputs/round6_summary.md`、`outputs/round6_log.txt`。

### 5.4 對最終模型的影響

- 只有主路線（5.1，train-only 規則）選中的配置可以改變主路線模型；即使選中，把它套到 C5（7 個成員）需要另一份登記（C5 全部成員以該特徵子集重訓、同樣的 CV 規則與 LOCO、held-out 一次）。
- 路線 V、T-adv 與診斷 D 的結果**不改變最終模型**；它們回答的是「特徵選擇是不是瓶頸」。

## 6. 執行規則

- `valid` 與 `final` 各有「已開始」標記（`outputs/round6_valid.started`、`outputs/round6_final.started`），在讀標籤前建立，只能執行一次。`train` 階段的程式路徑不得載入 valid／test 的標籤檔。
- `selftest`：以合成的小資料把 `train` → `valid` → `final` 完整跑過（含組裝、摘要與寫檔），輸出寫到暫存資料夾；真實執行前必須通過，並以 `&&` 串接。
- 每個成員的結果都存快取（`outputs/cache/explore/r6_*`），檔名含輸入特徵的指紋；中斷後重跑同一指令會續跑。
- 各輸出檔記錄本登記與程式的 sha256。
- 獨立審查在 `valid` 階段之前完成（`train` 階段不讀 held-out 標籤，可以先跑）。
- GPU（RTX 4060）執行，同時只跑一個 Python；預估 `train` 約 3 小時。

## 修訂 1（2026-11-28 10:36，`train` 階段執行中、尚未讀取任何 held-out 標籤）

`train` 階段在 10:31 以 `round6.py` sha256 `7d4ab91d…673851c`、本文件修訂前的 sha256 `599baf27…f7df72ac` 啟動。獨立審查（agy，Gemini，唯讀）對標籤洩漏、特徵建構、快取指紋、計分規則四項沒有發現；依它的其他意見，在 `valid`／`final` 之前做以下修改。**`train` 階段的訓練與計分路徑沒有改動。**

1. **不可行的聯集**（原登記沒有規定）：若通過的配置同時包含 `drop_t_tags` 與 `drop_t_title`，聯集會沒有任何文字特徵，無法訓練 text_lr。規則：這種情況不訓練聯集，採用最好的單一配置（主路線與路線 V 相同）。
2. `final` 階段改為：先載入所有不含 held-out 標籤的檔案，並以**隨機假標籤**把組裝、JSON 與摘要完整跑一次，通過後才建立「已開始」標記並讀取標籤（防止記帳錯誤燒掉一次性的執行）。
3. `valid` 階段訓練聯集時啟用與 `train` 階段相同的 TF32 設定；`valid` 在標記之後失敗時把已算出的部分寫到 `round6_valid.failed.json`。
4. 摘要加上「是否通過主路線規則／4/5 規則」兩欄與 sha256；LOCO 否決時更新選擇理由的文字。
5. LOCO 的快取檔名是 `r6loco_*`（§6 寫的是 `r6_*`）；不改程式，在此更正說明。

修改後的 `round6.py` sha256 `8d0a1be9…27e071b5`，selftest 通過（含上述 1、2、4 的新檢查）。`train` 階段結束後才把它換進主資料夾，所以 `round6_train.json` 記錄的程式 sha256 是修訂前的版本，`valid`／`final` 的輸出記錄修訂後的版本。

## 7. 本輪不做的事

- 逐欄的有監督選擇（Boruta、置換重要度、chi2）：需要在每一折內做選擇以避免選擇偏差，成本高；若群層級出現訊號再另行登記。
- 以 test 標籤選擇任何東西。
- 把結果套到 C5（見 5.4）。
