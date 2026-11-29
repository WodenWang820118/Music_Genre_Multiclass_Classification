# 研究路線圖與 GPU 排程（2026-11-27）

研究目標：回答原始問題第 4 點（舊模型為何卡在約 52%、新方法進步多少、原因），以有預先登記、可重現的方法比較為準，不是部署。
報告草稿：`docs/report_draft.md`（目前在 worktree `C:\software-dev\wt-report-draft`，分支 `work/report-draft`）。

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
- 研究結束後是否刪除 Hugging Face 模型快取（記錄於 `C:\software-dev\temp-folders.md`）。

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
