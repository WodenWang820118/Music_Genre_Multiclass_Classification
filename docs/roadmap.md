# 研究路線圖與 GPU 排程（2026-11-27）

研究目標：回答原始問題第 4 點（舊模型為何卡在約 52%、新方法進步多少、原因），以有預先登記、可重現的方法比較為準，不是部署。
報告草稿：`docs/report_draft.md`（目前在 worktree `<workspace>/wt-report-draft`，分支 `work/report-draft`）。

## 各路線狀態

| 路線 | 預先登記 | 程式 | 已完成 | 等待 |
|---|---|---|---|---|
| 第 3 輪（LLM／Qwen3 embedding／k-means／e-means） | `docs/preregistration_round3.md` | `explore3.py` | `+llm` 未通過；快取停在 `+qemb` r0 | GPU：續跑 `+qemb`、`+km`、`+em`、組合、LOCO、held-out |
| 第 3 輪 b（Qwen3.5-9B） | `docs/preregistration_round3b.md`（含修訂 1） | `explore3b.py` | CPU 可行性、dry run、假模型單元測試；獨立審查後已修正 | GPU：smoke → features；第 3 輪完成後 select、final |
| 第 4 輪（分群專家／MoE） | `docs/preregistration_round4.md`（含修訂 1–3） | `explore4.py` | CPU 階段（M1–M4，對照暫定 S\*）執行中；獨立審查後已修正 | GPU：M5 + LOCO；若 C3 ≠ S\* 重跑 CPU 階段；final |
| 轉導路線 | `docs/preregistration_transductive.md`（草稿，§5.12–5.13 已定） | `transductive.py` | 合成資料自我測試 40/40；獨立審查後已修正 | 第 3 輪選出 T0 → 定稿 → GPU stage 0 → stage 1 → 條件式 stage 2 → final |

## GPU 排程（RTX 4060 空出後依序執行）

| # | 指令 | 預估時間 | 產出／前提 |
|---|---|---|---|
| 1 | `uv run --group explore explore3.py` | 40–60 分 | 第 3 輪選擇 C3 與 held-out（只一次）。只有候選通過時才跑 LOCO |
| 2 | `explore3b.py smoke` → `explore3b.py features` | 10 分 + 45–60 分（最壞 2 小時） | Qwen3.5-9B 特徵快取；需 ≥ 8 GiB 可用系統記憶體、≥ 6.5 GiB 可用 GPU |
| 3 | 若 C3 ≠ S\*：`explore4.py cpu --control-groups <C3>` | 40–60 分（CPU；C3 含 km/em 時需 GPU 可見） | 第 4 輪正式 CPU 結果（S\* 暫定結果保留在另一個檔） |
| 4 | `explore4.py gpu --control-groups <C3>` | M5 約 10 分 + C3 LOCO 約 15–20 分 | `loco_<component>_r0`（主路線共用）與 `outputs/loco_reference.json` |
| 5 | `explore3b.py select --control-groups <C3>` | 約 10 分 + LOCO（共用 #4 的快取） | 3b 的 5×5 CV 與 LOCO 判定 |
| 6 | 轉導路線定稿（填 T0）→ `transductive.py stage0` | 30–40 分 | clean LOCO（`tloco_*`）、clean r0 逐 fold 預測（`tr0_*`）、`outputs/tloco_reference.json`。若 C3 ≠ S\*，stage 0 需先擴充 |
| 7 | `transductive.py stage1`（CPU）→ 條件式 stage 2（GPU） | 數分鐘 + 視條件 | 轉導方法選擇 |
| 8 | held-out（各一次，依序）：3b `final` → 第 4 輪 `final` → 轉導 `final` | 各數分鐘（含 train+valid 重訓） | 若 3b 與第 4 輪都有通過項，整合方式在執行前另行預先登記 |

運作規則：

- 不要同時執行共用快取名稱的工作（`explore3.py`、`explore3b.py select`、`explore4.py`）：`cached` 是先檢查再寫入，後寫者覆蓋。
- 每一個 held-out 步驟都有「已開始」標記，只能執行一次。
- GPU 與其他 session 共用：執行前確認可用顯存；CPU 工作的 XGBoost 固定 8 執行緒。

## iGPU／NPU（2026-11-27 評估）

- Radeon 880M／XDNA 2 NPU 可跑 Qwen3.5-9B 推論（Ollama Vulkan 或 FastFlowLM），但比 4060 慢 5–10 倍，且與系統共用記憶體（需 7–9 GB）。
- 訓練工作（MLP／TabM）在 Windows 上沒有實用的 iGPU 路徑；XGBoost 不支援。
- 若改用 iGPU／NPU 執行 3b，runtime 不同（GGUF Q4 vs bitsandbytes NF4）會改變數字，必須在執行前修訂預先登記。目前維持 4060。

## 收尾順序（使用者 2026-11-27：「先不調參數。那是最後收尾的最後方法」）

超參數調整（stacker C、MLP／TabM／M5 的寬度、dropout、weight decay、lr；Optuna 內層 CV、外層 5×5 + 4/5 規則 + LOCO）放在**整個研究的最後**，
另開預先登記。已看過的相關診斷（須在該登記中揭露）：C3 的 stacker C 敏感度（train OOF，C=0.005–2.0 → 0.7243–0.7276，C=0.05 為 0.7264）。

## 待使用者決定

- 是否 commit 本日新增的檔案（目前全部未 commit；分支 `feat/gpu-ensemble-exploration` 未 push）。
- 報告的讀者（給自己或給他人；若給他人，發佈成可分享的頁面）。
- 研究結束後是否刪除 Hugging Face 模型快取（記錄於 `<workspace>/temp-folders.md`）。

---

# 2026-11-28 更新：目前狀態與後續規劃

上面的內容是 2026-11-27 的排程紀錄，其中「待使用者決定」的項目已處理如下。程式已移到 `scripts/`、notebooks 移到 `notebooks/`（索引見 `scripts/README.md`、`outputs/README.md`）。

## 目前狀態

- 第 1–9 輪、轉導路線、錯誤分析、調參都已完成並寫入 `docs/report.md`；分支 `feat/gpu-ensemble-exploration` 已 push，並開了合併回 `main` 的 PR。
- 主路線（只用題目所給的特徵）的最終模型是 C6：train CV 0.7563、test 0.5421。
- 已確認：曲風標籤是歌手層級；train 486 位歌手、valid 38 位、test 30 位；C6 的 test 準確率以歌手計的 95% CI 是 [0.349, 0.721]。

## 使用者的決定（2026-11-28）

1. 開 PR 合併回 `main`：可以。
2. 「已知歌手」另列為獨立路線：同意；先記錄規劃，之後另找時間執行。
3. 之後要製作圖表與相關報告。
4. 下載的 `track_metadata.db`（746 MB）與 Hugging Face 模型快取：先不要刪除。
5. 訓練模型前先確認（「先別用 GPU 跑模型」）。

## 規劃一：「已知歌手」路線（尚未登記、尚未執行）

**定位**：與主路線不同的題目。模型多知道了歌手的資訊（題目只給歌名），分數不與 C6 或舊的 52% 相比，報告中分層並列（`docs/report.md` §9i）。

**已有的基準（第 9 輪，沒有訓練任何模型，只用 C6 的機率）**

| 層級 | 多知道的資訊 | valid | test | 合併 |
|---|---|---|---|---|
| 0 | 無（C6） | 0.6933 | 0.5421 | 0.6196 |
| 1 | 哪些歌同一位歌手（合併預測） | 0.8933 | 0.6869 | 0.7927 |
| 2 | 歌手是誰（train 出現過就查表） | 0.9200 | 0.7523 | 0.8383 |

**執行前要先寫的登記，至少要定下這些事**

- 選擇指標：以歌手分組的 CV（`outputs/round9_groups.csv` 的 train 群號，`GroupKFold`），而且是「合併同歌手的預測之後」的分數。train 的模擬基準：S 逐首 0.515、合併後 0.634（§9h.8）。
- 候選（每一項都要先寫下預期）：
  - 成員與堆疊：歌手分組下，單一成員（MLP 0.537）高於堆疊（0.503）；要先確認這是不是計分方式不對等造成的。
  - 把「同歌手」納入模型，而不只在最後合併：例如先把同歌手的特徵或機率彙總再判斷、或直接訓練歌手層級的模型。
  - 特徵群：歌手分組下 MFCC 沒有貢獻（§9h.4），可以重新檢查。
- 評估：以歌手為單位的 bootstrap（函式在 `scripts/round7a.py`）。valid 與 test 都已看過，而且只有 38 與 30 位歌手，只偵測得到約 10 pt 以上的效應；任何新設定都只能再計分一次。
- 歌手 ID 當特徵（層級 2）若要做，只當對照，並標明它量到的是歌手重疊的比例（valid 18%、test 37%），不是預測能力。
- 規則沿用第 8、9 輪：唯一的外部檔是 `track_metadata.db`；不開啟任何含曲風、tag、term 的外部檔；輸出只存匿名群號。
- 需要 GPU；每個候選重訓 C6 等級的成員約 100 分鐘（TabPFN 每個 repeat 約 9 分鐘），用代理模型 S 約 2 分鐘。

## 規劃二：圖表與報告（尚未開始）

讀者與形式待定。目前想到值得畫的圖（數字都已在 `outputs/`）：

- 「留出單位」的階梯：隨機逐首 0.718 → 相近聲音的細群 0.693 → 整片聲音區域 0.626 → 整位歌手 0.503，對照合併 held-out 0.609（`outputs/round7c_results.json`、`round8_results.json`）。
- 各輪模型的 train CV 與合併 held-out：train 一路上升、held-out 持平（`docs/report.md` §9g.3 的表）。
- held-out 準確率的誤差範圍：逐首、聲音分群、真正的歌手三種算法（§9g.3、§9i.3）。
- 「已知歌手」四個層級的準確率，分成歌手在／不在 train 兩個子集（`outputs/round9_results.json`）。
- 12 個特徵配置在隨機 CV 與歌手分組 CV 下的差（§9h.4）。
- 每位歌手的歌數分布（train、valid、test；`outputs/round9_groups.csv`）。

# 2026-11-29 更新：第 10 輪篩選

- 使用者：「依建議，做最低成本的檢證」。執行了第 10 輪（`docs/preregistration_round10.md`，只用 train、CPU、約 2 分鐘）：把歌手名字的字詞特徵加進代理模型 L，以歌手分組 CV 檢驗。
- 結果：**不通過**。合併 acc −11.2 pt（0/5 repeat 為正），名字權重越大越差（報告 §9j）。
- 決定依登記：不用歌手名字跑 GPU 大訓練。「已知歌手」路線的候選清單中，「歌手名字當特徵」移除；其餘候選（成員與堆疊、把同歌手納入模型、特徵群）不受影響，仍待另行登記。
- 使用者同意後 commit、push，開 PR #2（合進 `feat/gpu-ensemble-exploration`）。

# 2026-11-29 更新：第 11 輪篩選

- 使用者：「好，請進行」（篩做法 1：歌手層級模型；做法 3：按歌手校正的訓練）。執行了第 11 輪（`docs/preregistration_round11.md`，只用 train、CPU、約 9 分鐘）。
- 結果：**兩個主要候選都不通過**。歌手層級模型 −1.4 pt（0/5）；按歌手加權 +1.2 pt（4/5），加上分組 CV 選 C 後 +2.7 pt（5/5，次要，仍低於 +3 pt 門檻）（報告 §9k）。
- 決定依登記：已知歌手路線不另做歌手層級的模型，multiple-instance learning 不進入 GPU 階段。「任何逐首模型 + 同歌手合併」維持為做法。
- 留到收尾（超參數調整）時考慮：按歌手加權、C 的格點上限（選到的 C 幾乎都是上限 4）。
- 使用者同意後 commit、push，開 PR 疊在 #2 上（合進 `round10-artist-name-screen`）。

# 2026-11-29 更新：第 12 輪（held-out 計分）

- 使用者問「拔掉歌名」與「加上歌手」的 CPU 模型是否在 held-out 上驗證過；答覆是各自驗證過，組合沒有。使用者：「可以。先做做看。」「僅針對最有機會之組合做試驗即可。別做 grid。」→ 第 12 輪（`docs/preregistration_round12.md`，含修訂 1）只測一個候選：W4（CPU logistic regression，不含歌名，按歌手加權，C = 4）+ 同歌手合併，與 C6 + 合併對照。
- 結果（報告 §9l）：合併後 −6.3 pt（歌手層級 CI [−15.5, +0.1]）→ **無法判定**；逐首與 C6 幾乎相同（+0.6 pt），test 0.582 對 0.542（不顯著）。C6 的合併增益（+17 pt）比 W4（+10 pt）大。
- 決定依登記：不改變任何模型選擇；主路線最終模型仍是 C6。
- 另外：第 11 輪在本機（Python 3.14.6）重現，主要配置的數字完全相同（報告 §9k）；報告 §3.2 補上 2026-11-28 雲端 session 的揭露（#30）。
- 尚待使用者決定：MoE 篩選（歌手綁定路由的 logistic 專家混合，CPU）是否進行；PR #3 之上的新 commit 是否 push。

# 2026-11-29 更新：第 13 輪篩選（MoE）

- 使用者：「如果加入歌手分組，是否有機會更往 MoE 的方向去做?」→ 提案 → 「皆同意」。依「只測最有機會的組合」，第 13 輪（`docs/preregistration_round13.md`，只用 train、CPU、約 25 分鐘）只測 MoE2：W4 改成 2 個 logistic 專家，路由綁在歌手上（EM）。
- 結果：**不通過**。合併 acc −12.6 pt（0/5），逐首 −2.8 pt；專家沒有按曲風分開（NMI 0.16–0.23）（報告 §9m）。
- 決定依登記：「MoE + 歌手分組」方向停止，不進入 GPU 階段。
- 至此，增加容量的做法（堆疊、依輸入改權重、歌手層級模型、專家混合）在歌手整位留出時都沒有幫助。尚未做、而我建議過的：以歌手數量為軸的學習曲線；合併三個 split 做歌手分組 CV；圖表與報告。

# 2026-11-29 更新：第 14 輪（歌手數量的學習曲線）

- 使用者：「皆同意」（push 第 13 輪為 PR #5；做學習曲線）。第 14 輪（`docs/preregistration_round14.md`，只用 train、CPU、約 5 分鐘）。
- 結果（報告 §9n）：逐首 acc 從 53 位歌手的 0.480 升到約 300 位的 0.563，之後持平（全部 394 位也是 0.563）；D = +1.9 pt → 「部分趨平」。保留全部歌手、每位只留一半的歌，逐首 0.564，與全部的歌相同；E = +1.9 pt → 「多一些歌手比較有用」。外推：歌手再加倍，逐首最多約 +2 pt。
- 對「做到極限了嗎」的回答：在這份資料與這組特徵下，主路線大致到了上限（沒聽過的歌手逐首約 56%）。模型容量、同一批歌手的更多歌都沒有用；更多歌手的效益在遞減。再往上需要新的資訊來源（例如原始音訊的預訓練表徵）。
- 研究主線沒有待執行的項目。下一步：圖表與報告（候選清單見本檔 2026-11-28 一節），讀者與形式待使用者決定。

# 2026-11-30 更新：第 15 輪特徵工程

- 以固定 W4 做 CPU、只用 train 的 5×5 歌手分組比較。歌手級 IDF 的逐首 accuracy 為 56.56%，較 W4 的 56.33% 高 0.23 個百分點。雖然五次均為正，增益未達登記門檻。保留 W4 作比較基準。見報告 §9o。
- 從 TU Wien 公開 Marsyas 檔頭與數值確認 `vect_25…148` 的欄位順序（報告 §2）。前 24 維仍待查。後續可用已核對的描述量設計音訊區塊特徵。
- 下一個音訊假說：同一描述量的局部波動與區段間變化的相對大小，有助區分陌生歌手的曲風。可用 31 個描述量的 `log((Mean_Acc5_Std_Mem20 + ε) / (Std_Acc5_Mean_Mem20 + ε))` 作單獨的新增區塊，`ε` 依各描述量的訓練折尺度決定。這會直接檢驗兩種波動的比例能否補足 W4。

# 2026-11-30 更新：第 16 輪音訊波動比例

- 31 維波動比例的逐首 accuracy 為 56.13%，較 W4 的 56.33% 低 0.20 個百分點。只有 1/5 個 repeat 上升，配對歌手 bootstrap 95% 區間為 −0.54 至 +0.15 個百分點。候選未達登記門檻，保留 W4 為比較基準。見報告 §9p。
- 下一個候選是把 tempo、loudness、duration 加入 W4，用同樣的歌手分組方式單獨檢驗。

# 2026-11-30 更新：第 17 輪數值中繼資料

- W4 加上 tempo、loudness、duration，逐首 accuracy 由 56.33% 升至 57.50%，balanced accuracy 由 49.65% 升至 50.96%。五次 repeat 的逐首增益都超過 1 個百分點，候選通過登記門檻。見報告 §9q。
- 下一步可用全新的歌手與錄音作獨立確認，固定本輪的三欄、前處理及模型設定。

# 2026-11-30 更新：第 18 輪獨立驗證的資料覆蓋

- 按登記的資料規格重建 W4 輸入，排除既有歌手與錄音後，留下 8,158 首、483 個歌手群，僅兩類有完整的特徵。LyricFind 的候選覆蓋很薄，且已知歌曲的詞集合對合平均最高為 83.99%。本輪未擬合或計分。見報告 §9r。
- 要延續已登記的八類確認，需補上六類可可靠對合錄音、且與 W4 相容的歌詞輸入。特別是 metal 與 pop，即使尚未要求歌詞，在現有公開音訊候選中也各只剩 58 首與 52 首。
- 原始詞袋的錄音與 AcousticBrainz 識別碼反查補到 57 首，仍集中在原有兩類。LRCLIB 抽查 174 首候選，對到 38 首，已知歌曲的詞集合平均相似度最高為 90.48%。純音訊八類資料共 29,133 首，但錄音去重後 metal 只有 4 個歌手群，pop 只有 9 個。若考慮純音訊比較，需另列為不同模型的實驗，並按歌手報告不確定性。見報告 §9r.1。

# 第 19 輪純音訊外部確認

- 八類外部資料共有 29,133 首、978 個歌手群。加入 tempo、loudness、duration 的逐首 accuracy 增益為 +0.47 個百分點，歌手配對 95% 區間 +0.02 至 +0.92，未達預定的 +1 個百分點門檻。Balanced accuracy 增加 2.82 個百分點。見報告 §9s。
- 含歌詞的 W4 外部確認仍需要足夠的八類相容歌詞。純音訊結果可供評估數值特徵在缺歌詞時的作用。

# 第 20 輪三欄完整消融

- 八種組合均在原 train 的相同 5×5 歌手分組上評估。duration 單欄較 W4 提高 0.96 個百分點。tempo、duration 提高 1.11 個百分點，保留三欄增益的 94.5%，通過預先登記的精簡條件，同欄數中逐首 accuracy 最高。
- 選出 tempo、duration 作為精簡候選，等待八類相容資料做獨立確認。見報告 §9t。

# 第 21 輪三欄組合外部比較

- 計分前擴充比較至全部八組，使用同一批未見歌手與錄音。保留三欄相對 tempo + duration 的 loudness 主比較，實用門檻為逐首 +0.25、balanced accuracy +0.50 個百分點。現有可重建 W4 輸入的外部資料只有兩類。見 [第 21 輪預先登記](preregistration_round21.md)。
- 重建原八類標註，57,292 首與原公開檔一致，沒有新增候選。替代來源的標註映射一致率為 62.3%。依使用者選擇，另登記第 22 輪驗證八組對這套標註的表現。見報告 §9u 與 [第 22 輪預先登記](preregistration_round22.md)。

# 第 22 輪跨標註驗證結果

- 八組在 2,296 首、1,201 個歌手群上計分。Duration 仍是逐首點估計最高的單欄，三欄合用的逐首準確率為 38.11%，較 W4 高 1.26 個百分點。
- 在 tempo、duration 上加入 loudness 的逐首與 balanced accuracy 增益分別為 +0.48 和 +0.87 個百分點。兩個配對區間都跨過各自的實用門檻，保留判定仍不確定。見報告 §9v。

# 第 23 輪 duration 優先

- 以 `W4 + duration` 作為研究基準，重建原 train 歌手分組預測，並重用第 22 輪凍結預測。比較 tempo、loudness 及兩欄一起加入的配對增量。三個方案在兩批資料的判定均不確定。見報告 §9w。

# 第 24 輪合併 543 群乾淨切分與訓練前分布調整

- 合併原三個分割（8,556 首、543 個獨立歌手群），改以歌手層級分層 5×5 CV（每折各曲風至少 7 位獨立歌手）消除跨切分歌手洩漏與單歌手獨占折問題。於固定 `W4 + duration` 上檢驗四組訓練前樣本權重配置（主指標 `song_bacc`，門檻 ≥ +1.00 pt、≥ 4/5、Bonferroni 99.17% 下界 > 0、且 `song_acc` 降幅 ≤ 1.00 pt）。
- 結果：`baseline`（歌手等權 `α=1`）`song_bacc` 52.17%、`song_acc` 57.46%。`genre_balanced_a1`（曲風等權 × `α=1`）達 53.07%（+0.90 pt，5/5 正，Bonferroni CI +0.20 至 +1.66，`song_acc` −0.64 pt），逼近門檻但未達 +1.00 pt；`sublinear_a05` 全面退步（−0.40 pt，0/5）。三個候選皆不通過，維持 `baseline`。見報告 §9x。

# 第 25 輪連續特徵分布轉換

- 沿用第 24 輪合併 543 群歌手分層 5×5 CV 與 `W4 + duration`，檢驗三種折內連續特徵分布轉換（`yeo_johnson`、`quantile_normal`、`quantile_normal_l2`）對高度右偏音訊與曲長的改善效果。
- 結果：`yeo_johnson` 在 5/5 repeat 同步提升 `song_bacc`（52.17% → 52.62%，+0.45 pt，95% CI +0.09 至 +0.83，Bonferroni CI −0.04 至 +0.97）、`song_acc`（57.46% → 57.89%，+0.43 pt）與 `macro-F1`（+0.38 pt）；`quantile_normal` 同向略弱（+0.38 / +0.30 pt）；`quantile_normal_l2` 退步（`song_acc` −0.24 pt）。皆未達 `+1.00 pt` 門檻，維持 `baseline`。見報告 §9y。

# 第 26 輪無調參微調項疊加驗證

- 沿用第 24、25 輪合併 543 群歌手分層 5×5 CV 與固定 `C=4`，檢驗 `artist_idf`、`yeo_johnson`、`genre_balanced_a1` 組合後的疊加效應。
- 結果：**`repr_plus_genre_bal` 通過全部四項預先登記門檻並獲選**：`song_bacc` 由 52.17% 升至 **53.69%**（**+1.52 pt**，5/5 正，Bonferroni 99.17% CI +0.78 至 +2.29），`song_acc` 僅差 −0.16 pt（守住 −0.50 pt 護欄），`macro-F1` +0.36 pt，`merged_bacc` +2.24 pt（64.73%）。三項元件在 `song_bacc` 上呈現近乎完全可疊加（單項總和 +1.519 pt vs 實測 +1.520 pt）。純表徵組合 `repr_bundle` 亦在 `song_bacc`（+0.53 pt）與 `song_acc`（+0.52 pt，57.98%）雙雙跨過 Bonferroni 下界 > 0，但未達 +1.00 pt 門檻。見報告 §9z。

# 第 27–29 輪收尾完成：外部遷移、非線性模型、超參數調整與圖表

- **第 27 輪（外部遷移確認）**：在凍結之 Tagtraum 2,296 首／1,201 未見歌手全模態集上，`repr_bundle` 明確獲遷移支持（`bacc +2.05 pt`、`acc +1.26 pt`，Bonferroni 皆 `> 0`）；在原 MSD 標註 29,133 首／978 未見歌手純音訊集上，合併 543 群顯著優於原 492 群（`bacc +2.11 pt`、`acc +0.85 pt`），而 `genre_balanced_a1` 呈現明顯的目標先驗依賴性。見報告 §9aa。
- **第 28 輪（543 群非線性對照）**：在 `repr_bundle`（`α=1`）上，`xgb_fusion` 取得 `song_acc 59.30%`（+1.33 pt，Bonferroni `> 0`）、`macro-F1 54.69%`（+0.95 pt）、`song_bacc 53.48%`（+0.78 pt，5/5 正，略低於 +1.00 pt 門檻）；高維稀疏直入的 `mlp_fusion` 明顯過擬合（`acc 52.69%`）。見報告 §9ab。
- **第 29 輪（最終收尾超參數調整與線性＋XGB 融合）**：巢狀 3 折歌手分層選參使 `linear_bal_tuned`（20/25 折選 `C=1.0`、5/25 選 `C=2.0`）達 `song_bacc 54.39%`（+0.69 pt）通過門檻；無 MLP 拖累的 **`blend_lin_xgb_bal` 通過全部門檻並獲選為最終模型**，在 543 群乾淨切分達 **`song_bacc 55.39%`**（+1.70 pt，Bonferroni `[+0.96, +2.47]`）、**`song_acc 59.72%`**（+2.42 pt，Bonferroni `[+1.67, +3.20]`）、**`macro-F1 55.79%`**；在外部 Tagtraum 2,296 首上 `song_acc` 達 **43.51%**（較 `W4 + duration` +6.01 pt）、`macro-F1` 達 **30.06%**。見報告 §9ac。
- **圖表收尾**：已完成 `scripts/make_figures.py`，於 `outputs/figures/` 產出 4 張完整總結圖表。研究主線與收尾項目均已完結。
- **第 30 輪（排除 `test` 之 `train+valid` CV 與原 `test` 配對檢定）**：在完全排除 `test` 的 522 群 `train+valid` 5×5 CV 上，`blend_lin_xgb_bal` 達 `song_bacc 55.13%`（+3.18 pt，Bonferroni `[+2.15, +4.23]`）、`song_acc 60.09%`（+2.15 pt，Bonferroni `[+0.89, +3.41]`）。僅以 `train`／`train+valid` 擬合後測原 `data/test`（428 首／30 群），新模型點估計達 57.71%–58.64%（領先 C6 54.21% 約 +3.5 至 +4.4 pt，逐首 McNemar 最低 `p=0.023`），但歌手層級配對 95% CI 皆仍含 0（約 `−2.5%` 至 `+11%`），確認原 `test` 30 位歌手的檢定力不足以證實 3–5 pt 提升。見報告 §9ad。
- **第 31 輪（100% 純原欄位消融：訓練與推理皆零外部歌手分組）**：拿掉所有外部歌手權重與 `artist_idf`，僅靠原 CSV 欄位之 **`pure_blend_bal`**（去 `title` + `duration` + `yeo_johnson` + `class_weight='balanced'` + `C=1.0` + 線性/XGB 融合）在 522 群 `train+valid` 5×5 CV 創全研究新高 **`song_bacc 56.05%`**（+4.92 pt，Bonferroni `[+3.64, +6.29]`）、**`song_acc 60.24%`**（+2.68 pt，Bonferroni `[+1.35, +4.03]`）、`macro-F1 56.25%`，反超含外部歌手權重的第 30 輪版本；在外部 Tagtraum 1,201 未見歌手亦創 **`bacc 48.03%`**（+6.83 pt）與 **`acc 42.33%`**（+2.66 pt，Bonferroni `> 0`）；在原 `data/test` 上 `train+valid` 擬合達 `56.07%–56.31%`（優於舊 52% 與 C6 重訓 55.84%，受 30 群限制 CI 仍含 0）。見報告 §9ae。
- **第 32 輪（100% 純原欄位 GPU 表格模型：`TabPFN v2` + `TabM`）**：在 RTX 4060 GPU 上以相同 157 維純原欄位折內密集特徵（149 維 Yeo-Johnson 連續特徵 + 8 維折內歌詞 OOF）正面對決第 31 輪冠軍 `pure_blend_bal`。兩組多家族 GPU 融合皆通過全部 Bonferroni 99.5% 門檻並於 5/5 repeats 雙指標完勝，由四家族等權融合 **`blend_all4_gpu`（LR + XGB + TabPFN v2 + TabM）獲選為最終冠軍**：522 群 CV 創全研究新高 **`song_bacc 57.02%`**（+0.97 pt，Bonferroni `[+0.29, +1.76]`）、**`song_acc 60.73%`**（+0.49 pt）、**`macro-F1 57.12%`**（+0.88 pt）；外部 Tagtraum 1,201 未見歌手達 **`acc 43.38%`**（+1.05 pt）與 **`macro-F1 29.80%`**（+0.90 pt）；原 `data/test`（`train+valid` 擬合）達 `55.84%`（與 `pure_blend_bal` 56.07% 僅差 1 首）。見報告 §9af。
- **第 33 輪（正式最終收尾完成）**：已完成 [第 33 輪預先登記](preregistration_round33.md) 三階段實驗與圖表收尾（RTX 4060 GPU，階段 A 19.6 分鐘、階段 B 45.8 分鐘）：階段 A 確認折內 15% 學習溫度／權重（`blend_all4_temp_simplex` 56.84% bacc, −0.18 pt）因內折含已知歌手偏重 `TabM` 而略降，零自由度等權 log-prob 融合最穩健；階段 B 將 `TabPFN v2` 升至 `n_estimators=4` 使單模 `song_bacc` 躍升至 `57.91%`（`merged_bacc 70.54%`），集成 `blend_lr_xgb_tabpfn_e4`（`57.32% bacc / 60.83% acc / 57.31% F1`，外部 Tagtraum 創全研究最高 **`49.19% bacc`**，原 `test` `56.07%`）與 `blend_all4_gpu_e4`（`57.21% bacc / 60.88% acc`，外部 **`43.42% acc / 29.99% F1`**）均小幅推進 `+0.15–0.30 pt`，未跨 Bonferroni 99.58% 門檻，證實已達 522 歌手平台飽和。依預先登記正式保留第 32 輪 **`blend_all4_gpu`** 為最終獲選模型，並更新 `outputs/figures/fig1`–`fig4`。見報告 §9ag，**本研究正式結案**。
