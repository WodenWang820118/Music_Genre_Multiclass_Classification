# 預先登記：第四輪（分群後的專家模型／Mixture of Experts）

登記時間：2026-11-27 10:10 (+08:00)，在任何第四輪候選執行之前寫下。

使用者提問（2026-11-26）：「有沒有機會分群之後，各自有一個小的預測模型。到時候到 test 的時候，各小型依 train 的權重去預測?」
屬於主路線（inductive）：分群只在 train 上 fit，valid/test 只做分派。

## 登記當下已看過的資訊

- 第一、二輪的所有 valid/test 結果（`outputs/results_train.json`、`outputs/explore_results.json`）。
- 第三輪只看過 train 上的結果（未看任何第三輪 held-out）：`+llm` 未通過（0.7232 vs S\* 0.7248，1/5）；
  Qwen3-4B zero-shot bal-acc 0.224；k-means loss 65.44 vs e-means 67.36。`+qemb`、`+km`、`+em` 尚未執行。
- 第二輪學習曲線（同分布保留集）：mlp_fusion 1467 筆 0.657、2936 筆 0.682、5873 筆 0.681；
  xgb_audio 0.594 / 0.622 / 0.660；text_lr 0.467 / 0.499 / 0.526。→ 每個專家只拿到約 1/3 的資料，起跑就低 1.5–5 pt。
- 分群診斷：k-means 群與曲風 NMI ≤ 0.23。
- 文獻（2026-11-27 查證）：GG MoE（arXiv 2502.03608）只與 MLP 比較；TabArena（arXiv 2506.16791）GBDT 仍強；
  Hambauer et al.（HICSS 2025）k-means cluster-then-predict 在 20 個資料集 11 個模型中排第 4；
  Feature-Weighted Linear Stacking（Sill et al. 2009, arXiv 0911.0460）；Bayesian hierarchical stacking（Yao et al., arXiv 2101.08954）。
- S\* 的結構：6 個基底模型的 OOF log-prob（48 維）→ 全域 LR stacker（C=0.05, class_weight=balanced）。
  每首歌對各模型的權重相同，與輸入無關。

## 研究問題

- **Q1**（使用者的原始想法）：把一個全域模型換成「每群一個專家」（硬路由），會不會更好？
- **Q2**：各基底模型的可靠程度是否隨輸入而變（"some models are somewhere useful"）？若是，依輸入改變組合權重是否更好？

## 對照組

**C3 = 第三輪選定的模型。** 第三輪尚未完成，因此 CPU 階段先以 **S\*** 為對照組執行（暫定）：

- 若第三輪結論為「維持 S\*」，暫定結果即為正式結果。
- 若第三輪選定 S\* + G，CPU 階段以 C3 的基底模型重跑（專家的輸入與 C3 的 xgb_stack 相同），**只有重跑的結果算數**。

## 共用的路由設定（所有候選相同，看到任何第四輪結果前固定）

- 路由特徵：音訊 + 數值 meta 的 quantile-normal 欄位（`feats["num"][:, :N_AUDIO_META]`，151 維；與第三輪 km 相同）。
- **k-means，k=3**（sklearn `KMeans(3, n_init=10, random_state=0)`）。k=3 由資料量決定：jazz 只有 303 首，k=3 時每個專家每折約 80 首。
- **在每一折內只用該折的訓練列 fit**；該折的驗證列與 valid/test 只做「最近群中心」分派。
- 某群在某折的訓練列少於 200 筆時，該群改由同一折的全域模型（k=1）負責。

## 候選

### CPU 階段（GPU 被占用時即可執行）

| 代號 | 內容 | 層級 | 回答 |
|---|---|---|---|
| **M1** | **硬路由專家（取代）**：把 xgb_stack 換成 `xgb_local_k3`：每群一個 XGBoost（參數同 xgb_stack，輸入同 xgb_stack = raw + text_oof），在該群訓練列上訓練（群內 balanced 權重），early stopping 用該群的驗證列；每首歌由所屬群的專家預測 | 基底 | Q1 |
| **M2** | **全域 + 局部（加入）**：S\* 保留全域 xgb_stack，再加 `xgb_local_k3` 當第 7 個基底模型 | 基底 | Q1 |
| **M3** | **分群閘控 stacker**：stacker 輸入 = [L, L ⊗ onehot(群)]，L 為 48 維 log-prob；L2 正則化讓各群的偏差往共享權重收縮（階層式） | stacker | Q2 |
| **M4** | **Feature-weighted linear stacking**：stacker 輸入 = [L, L ⊗ z]，z = 歌詞統計 3 維（log1p(不重複詞數)、英文停用詞比例、西文停用詞比例，即第二輪 `text_stats`），標準化只在 stacker 該折訓練列上 fit | stacker | Q2 |

- XGBoost 在 CPU 執行（`device="cpu"`）。為了排除 CPU/GPU 的數值差異，另跑 **M1-k1**：同一段程式、k=1（= CPU 上的全域 xgb_stack）。
  **M1 必須同時贏過 C3 與 M1-k1 才算通過**；M2 的局部專家同樣來自這段程式。
- 某群的訓練列缺少某個類別時，該專家對該類別的機率設為 0，其餘重新正規化（以 1e-6 下限避免 log 0）。
- M3/M4 的 stacker：與對照組相同的 LR（C=0.05, balanced, max_iter=5000）、相同的 stacker CV 切法
  （`StratifiedKFold(5, shuffle=True, random_state=100+r)`）。路由 k-means 與 z 的標準化在 stacker 每一折的訓練列上 fit。
  實作必須先以「無閘控」設定重現對照組的 5 個 repeat 分數（差異 < 1e-9），才可執行候選。

### GPU 階段（GPU 空出後執行，同樣在此登記）

| 代號 | 內容 |
|---|---|
| **M5** | **端到端 MoE-MLP**（加入，第 7 個基底模型）：輸入同 mlp_F0；閘控網路 = Linear(數值特徵 171 維 → K) + softmax（dense MoE，Jordan & Jacobs 式）；K=4 個專家，各為 MLP(d_in, 256, 128)，結構同 `train.MLP` 但寬度減半；loss、optimizer、early stopping、class weight、每折 3 個 seed 皆與 mlp_F0 相同 |
| **LOCO 關卡** | 同第三輪：k-means（k=10，音訊+meta）分群、GroupKFold(5)；基底 OOF 以 LOCO 切法重算（與第三輪及轉導路線共用快取 `loco_*`）。M1–M3 的路由 k-means 只在 LOCO 訓練折上 fit（留出的區域會被分派到最近的已見區域）。最終候選的 LOCO balanced accuracy **不得低於** C3 |

## 選擇規則

1. **單項**：M1–M5 各自對 C3 比較（5×5 repeated CV、stacker 巢狀 CV 的 balanced accuracy）。
   通過條件同前幾輪：**平均較高且 5 個 repeat 中至少 4 個較高**（M1 另須贏過 M1-k1）。
2. **組合**：若 ≥2 項通過，測「可相容的通過項合併」對「最佳單項」，同樣規則。
   M1 與 M2 互斥（取代 vs 加入），兩者都通過時只取平均較高者進入組合；M3、M4 可與任一者及彼此合併（stacker 特徵取聯集）。
3. **LOCO 關卡**（GPU 階段）：最終候選不得低於 C3。
4. 沒有候選通過時，第四輪結論為「維持 C3」。

## 只做診斷、不參與選擇

- **D1 專長異質性**：依路由群（k=3，為了描述在整個 train 上 fit 一次）與語言組（西文停用詞比例 > 英文停用詞比例 vs 其他），
  列出 6 個基底模型的 OOF balanced accuracy（5 個 repeat 平均）。若各組的模型排名相同，閘控沒有可利用的空間。
- **D2**：各候選與對照組在各路由群內的 OOF balanced accuracy。
- **D3**：各群大小、各群各類別數（特別是 jazz）、路由群與曲風的 NMI。
- **D4**：M3 各群偏差係數的範數相對於共享係數的比例（看閘控實際用了多少）。

## 限制（事先寫明）

- 4 個 CPU 候選 + 1 個 GPU 候選；5 個 repeat 共用同一份資料、彼此相關，因此「4/5 規則」仍有偽陽性的可能。LOCO 關卡與 held-out 只用來確認，不用來挑選。
- 第二輪顯示 CV 進步不一定轉移到 test（S\* CV 較高，但 test 0.5467 → 0.5327）；test n=428 的 95% CI 約 ±4.7 pt。

## 修訂紀錄

### 修訂 1：2026-11-27 10:25 (+08:00)，在任何候選分數計算之前

依據：實作 `explore4.py` 時只跑了對照組重現（S\* 5 個 repeat 與 `explore.stack_cv_score` 完全相同）、單一 fold 的計時 smoke 與 M5 合成資料測試，**沒有計算任何候選的 balanced accuracy**。

1. **新增 M2-k1 對照**：M2（S\* + `xgb_local_k3`）可能只因多加了一個 CPU 訓練的 xgb_stack 複本（不同裝置的近似 ensemble）而勝出，與分群無關。
   因此 **M2 必須同時贏過 C3 與 M2-k1（= C3 + `xgb_local_k1`）**，與 M1 對 M1-k1 的要求對稱。M2-k1 只做對照，不參與選擇。
2. **C3 含 `em` 時**：第三輪的 e-means 特徵在 GPU 上計算，CPU 重算可能不同。若 C3 含 `em`（或任何以裝置相關方式計算的第三輪特徵），
   第四輪 CPU 階段的重跑必須在 GPU 可用時執行，第三輪特徵以與第三輪相同的裝置重建（XGBoost 仍固定 `device="cpu"`），並在報告中註明。
3. **規格未寫明、實作採用的解讀**（一併登記）：
   - 1e-6 下限與重新正規化只在某群缺少類別時套用，因此 M1-k1 與全域 xgb_stack 的程式完全相同（只差 CPU）。
   - 某群的訓練列少於 2 個類別時，同樣改由該折的全域模型負責。
   - 語言組：西文停用詞比例 > 英文停用詞比例（`stats_raw` 第 2、1 欄），相等歸入「其他」。
   - D2 使用 D1 的整個 train k=3 分群（描述用），5 個 repeat 平均；D4 報告 25 次 M3 stacker fit 各群偏差係數範數 / 共享係數範數（群編號跨 fold 不對齊）。
   - M5 為機率混合（輸出 log p，`train.train_mlp` 的 label-smoothed cross-entropy 即混合似然）；閘控為 171 維 `num` 上的 Linear，無 dropout；
     M5 的輸入固定為 mlp_F0（即使 C3 ≠ S\*）；可與 M1–M4 任一組合。
   - 組合步驟：若通過項合併後只剩一項（如 M1 與 M2 皆通過且無其他），直接取最佳單項，不另做組合測試；含 M1 的組合不需再贏 M1-k1。
   - LOCO 關卡即使最終候選只含 CPU 項，也在 GPU 階段執行（基底 OOF 需以 LOCO 切法重算）。
   - `final` 只在 `outputs/explore3_results.json` 存在且其選擇與 `--control-groups` 一致時執行，報告選定模型與 C3。

### 修訂 2：2026-11-27 10:45 (+08:00)，在任何候選分數計算之前

依據：獨立審查 `explore4.py`（只跑 smoke 與不計分的檢查；**沒有計算任何候選分數**）。審查結論為 cpu/smoke/gpu 路徑沒有讀取 valid/test 標籤，但指出下列問題。

1. **專家的 early stopping 不再使用被計分的 OOF 列。** 原設計中每個專家以該群的驗證列（即之後被計分的 OOF 列）決定停止回合；k=3 有 3 個依 OOF 列調整的停止點，k=1 只有 1 個，比較會偏向 M1/M2。
   改為：**所有局部專家（含 k=1）**在該群的訓練列內以 `StratifiedShuffleSplit(1, test_size=0.15, random_state=0)` 切出內部驗證集
   （某類別在群內少於 2 列時改用不分層的 `ShuffleSplit`），以內部驗證集的 balanced 權重 mlogloss 做 early stopping 取得最佳回合數，
   再以該回合數（不 early stop）在該群**全部**訓練列上重訓。內部驗證集缺少某些類別時照常（只限訓練列中存在的類別）。
   影響：M1 對 M1-k1、M2 對 M2-k1 公平；M1/M2 對 C3（沿用 OOF early stopping 的既有做法）變得較保守。C3 本身不變。
2. **XGBoost 執行緒固定為 `n_jobs=8`**（與其他 session 共用 CPU；固定以利重現）。
3. **共用 LOCO 快取**：`gpu` 階段**不論選擇結果**都計算 C3 的 LOCO 基底 OOF（與 `explore3.loco_score` 相同的快取名稱 `loco_<component>_r0`，供第三輪、第三輪 b、第四輪與轉導路線共用），
   並把 C3 的 pooled LOCO balanced accuracy 寫入 `outputs/loco_reference.json`。
4. **第三輪 b 與第四輪的關係**：兩者都以 C3 為對照組、各自獨立判定。若兩者都有通過的候選，兩者的整合（是否合併、如何比較）在執行前另行預先登記；
   `--control-groups` 只表達第三輪的特徵群。
5. 規格未寫明、實作採用的解讀（補登）：專家沒有屬於其訓練類別的驗證列時改由全域模型負責；early stopping 的評估集只限訓練列中存在的類別。
6. 紀錄完整性（不影響分數）：局部專家的 fit 資訊以 JSON sidecar 隨快取保存、續跑時讀回；cpu 階段強制隱藏 CUDA 並斷言裝置為 CPU；
   `final` 在讀取 held-out 標籤前先寫入「已開始」標記，存在即拒絕再次執行；`final` 檢查 valid/test 列順序與特徵檔一致；
   C3 含 km/em 時比對重建的 k-means loss 與第三輪紀錄，不符即中止；結果檔名包含對照組名稱（暫定的 S\* 結果不會被 C3 重跑覆蓋）；記錄每次 LR 的 `n_iter_`。

### 修訂 3：2026-11-27 10:55 (+08:00)，在任何候選分數計算之前

依據：轉導路線程式的獨立審查指出，`explore3.loco_score` 的 LOCO 基底模型（XGB、MLP、TabM）以**留出群**做 early stopping，留出群的標籤因而影響基底模型。

1. 轉導路線改用自己的 clean LOCO（內部 early stopping，見 `docs/preregistration_transductive.md` §5.13），**不再讀取**本輪的 `loco_*` 或 `outputs/loco_reference.json`；修訂 2 第 3 點中「供轉導路線共用」一語作廢，其餘照舊（`gpu` 階段仍計算 C3 的 LOCO 並寫入 `outputs/loco_reference.json` 作為主路線紀錄）。
2. **主路線 LOCO 關卡維持第三輪登記時的實作**（第三輪、第三輪 b、第四輪一致），列為已知限制：對照組與候選的基底模型同樣以留出群做 early stopping，比較大致對稱，但 LOCO 分數本身偏樂觀。
   第四輪的局部專家已改為內部 early stopping（修訂 2），而 C3 的 xgb_stack 仍以留出群 early stopping，因此 LOCO 關卡對 M1/M2 **偏保守**。

### 修訂 4：2026-11-27 13:50 (+08:00)，事後歸因 ablation（不參與選擇）

**登記當下已看過**：第四輪正式結果（對照 C3 = S\*+qemb；`outputs/explore4_cpu_results_Sstar+qemb.json`、`outputs/explore4_gpu_results_Sstar+qemb.json`）：
M1–M4 未通過；**M5 通過**（5×5 CV [0.7268, 0.7262, 0.7337, 0.7282, 0.7317] mean 0.7293 vs C3 0.7264，5/5；LOCO 0.6216 vs 0.6208）→ 第四輪選定 M5。尚未看任何第四輪 held-out。

問題：M5 是「加入」的第 7 個基底模型，原登記沒有 M5 的容量對照，無法區分增益來自 MoE 閘控結構，還是單純多一個神經網路成員（ensemble 多樣性）。

- **M5-K1**：同一段 M5 程式，K=1 個專家（閘控恆為 1，等於一個 MLP(d_in, 256, 128)），其餘訓練設定、輸入、seed 規則、加入方式完全相同。
- 比較：M5 對 M5-K1，用同一規則（平均較高且 ≥4/5 repeat）。**只用於歸因**：
  M5 贏 → 報告「MoE 結構有貢獻」；未贏 → 報告「增益主要來自多一個 MLP 成員，而非 MoE 閘控」。
- **第四輪的選擇維持 M5，不因此 ablation 改變**（依原登記規則）；held-out 只評估原登記的模型，M5-K1 不做 held-out。

## 最終報告（只跑一次，在第三輪 held-out 報告之後）

- CPU 階段的程式不得有讀取 valid/test 標籤的路徑；held-out 報告是獨立的子指令，整輪只執行一次。
- 最終方案（train only）→ valid、test、bootstrap 95% CI；McNemar 對 v1 及對 C3。
- 若最終方案 ≠ C3，再以 train+valid 重訓 → test。
