# 預先登記：超參數調整（最後收尾）

登記時間：2026-11-27 19:37 (+08:00)，在任何本輪計算之前寫下。

使用者（2026-11-27）：「先不調參數。那是最後收尾的最後方法」；第五輪結束後：「感覺最好的那輪可以做調參」。
對象：主路線最終模型 **C4 = S\*+qemb + M5**。它是依預先登記的 train CV 規則選出的方案，所以以它為調參對象。

## 登記當下已看過的資訊

- 所有輪次的 train CV、valid、test 結果（`docs/report.md` §3.2 揭露清單第 1–20 項），包含 C4：train CV 0.7293（各 repeat 0.7268、0.7262、0.7337、0.7282、0.7317）、LOCO 0.6216、valid 0.6533、test 0.5514、train+valid 重訓 test 0.5584。
- **stacker C 的敏感度（只用 train）**：C3 的 train OOF 上，C = 0.005–2.0 對應 0.7243–0.7276（C = 0.05 為 0.7264）。也就是已經知道 C 的影響很小。
- 各基底模型在 repeat 0 的單模型 OOF balanced accuracy（各輪 log）：text_lr 0.474、xgb_audio 0.629、mlp_qemb 0.687、xgb_stack_qemb 0.676、tabm 0.711、tabpfn 0.686、moe 0.699。
- 第五輪與其診斷的全部結果：valid／test 各有自己的「模型輸出 → 曲風」對應，train 分布上的改進搬不到 test。
- **尚未看過**：任何一組非預設超參數的結果（v1 的 `--tune` 選項存在但從未執行）。

## 預期（先寫下）

- 調參只會改善同分布（train CV）的表現，幅度預期很小（各成員早已是合理的預設值，stacker C 已知不敏感）。
- 依第五輪的結論，預期 test 上沒有顯著差異。本輪的目的是把「同分布下能做到多少」做完整，並再檢驗一次「模型端的改進帶不到 test」，不是為了提高 test。

## 範圍

C4 的 7 個成員中調整 5 個，另外調整 stacker 的 C。

| 成員 | 是否調整 | 預設 |
|---|---|---|
| text_lr | 否 | 它的 OOF 是 xgb_stack 與 tabpfn 的輸入；改它等於重訓那兩個成員 |
| xgb_audio | 是 | `train.XGB_PARAMS` |
| mlp_qemb | 是 | lr 1e-3、wd 1e-4、(512, 256)、dropout 0.5、輸入 dropout 0.25、batch 256 |
| xgb_stack_qemb | 是 | `train.XGB_PARAMS` |
| tabm | 是 | lr 2e-3、wd 3e-4、batch 256 |
| tabpfn | 否 | 預訓練模型，沒有可訓練的超參數 |
| moe（M5） | 是 | 4 個專家、(256, 128)、lr 1e-3、wd 1e-4、batch 256 |

### 搜尋空間（隨機搜尋，每個成員 16 組）

- **xgb_audio、xgb_stack_qemb**（與 `train.tune_xgb` 相同）：max_depth 3–8（整數）；learning_rate {0.02, 0.03, 0.05}；subsample U(0.6, 1.0)；colsample_bytree U(0.3, 0.9)；
  min_child_weight {1, 2, 3, 5, 8}；reg_lambda {0.5, 1, 2, 5, 10}；reg_alpha {0, 0.1, 0.5, 1}。
- **mlp_qemb**：lr {5e-4, 1e-3, 2e-3}；wd {1e-5, 1e-4, 1e-3, 1e-2}；(h1, h2) {(256, 128), (512, 256), (1024, 512)}；dropout p {0.3, 0.4, 0.5, 0.6}；輸入 dropout {0.1, 0.25, 0.4}；batch {128, 256, 512}。
- **tabm**：lr {5e-4, 1e-3, 2e-3, 3e-3, 5e-3}；wd {0, 1e-5, 1e-4, 3e-4, 1e-3, 1e-2}；batch {128, 256, 512}。
- **moe**：專家數 {2, 3, 4, 6}；專家 (h1, h2) {(128, 64), (256, 128), (384, 192)}；lr {5e-4, 1e-3, 2e-3}；wd {1e-5, 1e-4, 1e-3, 1e-2}；batch {128, 256, 512}。
- 抽樣：成員依上列順序編號 j = 0…4（xgb_audio、xgb_stack_qemb、mlp_qemb、tabm、moe），`default_rng(2026 + j)`；每組依上列參數順序各自獨立均勻抽取；與預設相同或彼此重複的組合照樣保留，不補抽。
- **不調整**：訓練回合上限、early stopping 的設定、seed 與每折 3 個 seed 的平均、label smoothing、類別權重、XGBoost 的樹數上限、TabM 的分箱與 embedding 維度、特徵。

## 步驟

### 0 守門（正式搜尋前）

- 預設超參數經由本輪的新程式路徑重跑 repeat 0：5 個成員的單模型 OOF balanced accuracy 須與快取中的原模型相差 ≤ 0.01，否則中止（抓接線錯誤；GPU 訓練不是逐位可重現，所以不要求相等）。
- C4 在 5 個 repeat 的 stack 分數須重現已記錄的值（容差 1e-9）。

### 1 搜尋（只用 repeat 0）

- 每一組超參數只在 repeat 0 的 5 折上訓練。
- 目標值 = **repeat 0 的 stack 分數**：把 C4 的該成員換成這一組的 OOF，其餘 6 個成員用原本的快取，以與各輪相同的巢狀 CV（LR stacker、C = 0.05、`StratifiedKFold(5, shuffle=True, random_state=100)`）計算 balanced accuracy。
- 每個成員取目標值最高的一組（平手取編號較小者）。目標值高於 C4 在 repeat 0 的分數（0.7268）才成為該成員的候選；否則該成員維持預設。

### 2 確認（全部 5 個 repeat）

- 候選以同一組超參數訓練 repeat 1–4。
- 每個成員單獨替換後，與 C4 比較 5 個 repeat 的 stack 分數。**通過** = 以下三項都成立：
  1. 平均較高；
  2. 至少 4/5 個 repeat 較高（與各輪相同的規則）；
  3. 只看沒有參與搜尋的 repeat 1–4，平均也較高（repeat 0 被用來挑選，分數偏樂觀）。
- 組合：
  - 沒有成員通過 → 成員維持 C4。
  - 只有一個通過 → 採用該成員的替換。
  - 兩個以上通過 → 把通過的成員全部替換；這個組合須以同樣三項條件勝過 C4，且平均不低於最好的單一替換，才採用；否則採用平均最高的單一替換。不試其他子集。

### 3 stacker 的 C

- 在步驟 2 定案的成員上，C ∈ {0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2}，以同一個巢狀 CV 計算 5 個 repeat 的分數。
- 候選 C 須比 C = 0.05「平均較高且至少 4/5 個 repeat 較高」；通過者取平均最高（平手取 log 尺度上離 0.05 較近者）。沒有通過 → C = 0.05。
- 註記：8 個候選是多重比較，且 C 的不敏感已知；即使通過，證據力有限。

### 4 LOCO 關卡

- 若步驟 2、3 的結果與 C4 不同：以與第 3、4 輪相同的 LOCO（`KMeans(10)` 聲音分群、`GroupKFold(5)`；調過的成員以新超參數在 LOCO 折上重訓，其餘用既有的 `loco_*` 快取；stacker 用步驟 3 的 C）計算分數。
- 須先重現 C4 的 LOCO 0.6216（容差 1e-9）。
- 調整後的 LOCO 分數低於 C4 → **整個放棄，維持 C4**（不做部分退回）。
- 限制同第 3、4 輪：LOCO 的基底模型以留出群做 early stopping，分數偏樂觀，對照與候選對稱。

### 5 held-out（只計分一次）

- 若最後與 C4 不同（記為 **C5**）：
  - C5 的 valid／test accuracy、test macro-F1、bootstrap 95% CI、對 C4 的 McNemar；C4 的數字並列（已知）。
  - train+valid 重訓 C5 → test（研究對照，與各輪相同；調過的成員須在 train+valid 上重訓）。
- 若最後就是 C4：不再對 held-out 計分，結論為「調參沒有通過規則」。
- valid 已在第五輪用於訓練 stacker，不是乾淨的 held-out；本輪不使用 valid／test 的標籤做任何選擇，valid 的數字只並列參考。

## 規則

- 選擇只用 train（步驟 1–4）；valid／test 的**特徵**照各輪慣例用於產生預測（無標籤），標籤只在步驟 5 讀取。
- 每一組訓練結果都存成快取（`outputs/cache/explore/train_hp_*`），中斷後重跑同一指令會續跑；已存在的快取不重算。
- 「已開始」標記在讀 held-out 標籤前建立；標記之後的組裝、摘要與寫檔先以合成資料完整跑過。
- 輸出：`outputs/tune_search.json`、`outputs/tune_selection.json`、`outputs/tune_results.json`、`outputs/tune_summary.md`、`outputs/tune_log.txt`。
- 報告所有 80 組搜尋的目標值與各成員的單模型 OOF 分數，不只報告勝出者。
- GPU（RTX 4060）執行；預估 2.5–3 小時。
