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
