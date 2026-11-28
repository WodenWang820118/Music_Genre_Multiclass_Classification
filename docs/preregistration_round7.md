# 預先登記：第 7 輪——歌手／專輯效應（artist effect）與分組訓練

登記時間：2026-11-28 16:25 (+08:00)。本文件登記 **7A**（不需要訓練，只用既有快取）；7B、7C 是規劃，執行前各自以修訂補上細節。

使用者（2026-11-28）：「做的同時，也可以思考或上網找尋 特徵 engineering 的相關資料。同時擘劃可能性。說不定有理論上突破的機會。」

## 0. 理論

MIR 文獻的 artist／album effect：同一歌手（或專輯）的歌同時出現在訓練與評估資料時，曲風準確率被高估，而且會偏袒特定方法、扭曲特徵選擇（Pampalk et al. 2005；Flexer, ISMIR 2007；Flexer & Schnitzer, CMJ 2010；Vatolkin et al., ISMIR 2015）。

本專案的假說：

1. train 內有成群的同歌手歌曲；隨機切分的 CV（0.72–0.76）量到的是「聽過的歌手」。
2. valid、test 各自是少數歌手的整群樣本，與 train 的歌手不重疊；它們量到的是「沒聽過的歌手」，而且彼此的差異主要是歌手層級的抽樣變異。
3. 因此（a）在隨機 CV 上的改進不保證帶到 held-out；（b）以隨機切分做 early stopping 與擬合 stacker 的模型，對沒聽過的歌手而言訓練過頭、也過度信任會記歌手的成員。

## 1. 登記當下已看過的資訊

- 所有輪次的結果（`docs/report.md` §3.2 第 1–23 項）與第 6 輪 b 的 `cv`／`final`（C6 = N1：train CV 0.7563、LOCO 0.6557、valid 0.6933、test 0.5421；N2：valid 0.6889、test 0.5467）。
- **今天的探索性檢查（`scratchpad/artist_probe.py`，只用 train 標籤與 valid／test 的特徵）**：
  - 每首歌在全部 8556 首中的最近鄰落在同一個 split 的比例：valid 39.6%（valid 占 5.2%）、test 45.6%（占 5.0%）（音訊+meta）；歌詞 TF-IDF：23.8%、22.2%。
  - train 留一法 1-NN 同曲風比例 0.629（音訊；隨機 0.153）；最相近的 5% 配對 98.4% 同曲風。
  - trackID 沒有結構（相鄰 ID 同曲風 0.151，隨機 0.153）。
- **由已記錄的數字算出的合併 valid+test 準確率（878 首）**：S 0.609、S\* 0.608、C3 0.610、C4 0.604、C5 0.608、C6 0.620、N2 0.620、S 去掉 title 0.618。也就是：從 S 到 C5，train CV +2.1 pt，合併 held-out 持平；只有移除 title 的兩個模型高約 1 pt。
- LOCO（聲音分 10 群整群留出）：S 0.6255、S\* 0.6173、C3 0.6208、C4 0.6216、C5 0.6334、C6 0.6557。
- **尚未看過**：以分組折（LOCO 折）訓練的模型在 valid／test 上的任何分數。這些模型的 held-out 機率已存在快取中（`loco_*`、`ntloco_*` 的 `valid`／`test` 欄），從未計分。
- 未查證：資料的曲風標籤是否為歌手層級（LabROSA 的原始頁面連不上）；7A 不依賴這一點。

## 2. 7A：分組折訓練的集成（不需訓練）

### 2.1 比較的模型

對 base ∈ {C6, C5}，成員、特徵、超參數完全相同，只差「折怎麼切」：

- **R1（隨機折，單一 repeat）**：7 個成員取 repeat 0 的快取；stacker（LR、C = 0.01、`class_weight="balanced"`、`max_iter=5000`）在 repeat 0 的 OOF 上擬合；held-out 機率 = 5 個折模型的平均再過 stacker。
- **G（分組折）**：7 個成員取 LOCO 折的快取（`KMeans(10)` 聲音分群、`GroupKFold(5)`；各成員的 early stopping 以留出的群為準）；stacker 在這份分組 OOF 上擬合；held-out 機率 = 5 個分組折模型的平均再過 stacker。
- **R5（隨機折，5 個 repeat）**：現行的 C6／C5，已知分數，並列參考（它有 25 個折模型，與 G 的 5 個不對等，所以主要比較是 G 對 R1）。

快取檔（全部已存在）：
C6 的 R1：`nt_text_lr`、`train_hp_xgb_audio_t12`、`nt_mlp_r3_qemb`、`nt_xgb_stack_r3_qemb`、`nt_hp_tabm_t03`、`nt_tabpfn`、`nt_hp_moe_t09`（皆 `_r0`）；G：同名把 `nt_`／`train_` 換成 `ntloco_`／`loco_`。
C5 的 R1：`train_text_lr`、`train_hp_xgb_audio_t12`、`train_mlp_r3_qemb`、`train_xgb_stack_r3_qemb`、`train_hp_tabm_t03`、`train_tabpfn`、`train_hp_moe_t09`；G：把 `train_` 換成 `loco_`。

### 2.2 指標與檢定

- **主要指標**：合併 valid+test（878 首）的準確率差 Δ = G − R1。分別報告 valid、test。
- 不確定性：
  - exact McNemar（以歌為單位；歌曲不獨立，所以偏樂觀，只並列）。
  - **群集 bootstrap 的 95% CI**（主要）：在每個 split 內以 `KMeans(k = round(n/6), n_init=10, random_state=0)` 對音訊+meta（151 欄，QuantileTransformer 在 train 上擬合）分群，當作擬歌手群；在 split 內重抽「群」10000 次（seed 0）。
- 守門：R5 由快取重建後，C6 的 valid／test 準確率須等於 0.6933／0.5421，C5 須等於 0.6711／0.5421（讀標籤後才能驗證，不符則在結果中標示，不中止）。

### 2.3 假說與判定（先寫下）

- **H7a**：G 在合併 held-out 上優於 R1。
  - 「成立」= C6 的 Δ > 0 且群集 bootstrap 的 95% CI 不含 0。
  - 「方向一致」= C6 與 C5 的 Δ 都 > 0，但 CI 含 0。
  - 其餘 = 不成立。
- 預期：Δ 為正但小（+0.5 到 +2 pt），CI 很可能含 0（配對差的標準誤約 1–1.5 pt）。G 只有一組分群，而且 10 群是「聲音區域」不是歌手，模擬的偏移與真實的不同。
- 描述用（不判定）：
  - stacker 係數：G 相對 R1，各成員的權重（各成員 8×8 區塊的平均絕對係數）如何改變。
  - 各成員單模型的 held-out 準確率（R1 對 G）：分組 early stopping 是否讓單一成員在 held-out 上較好。
  - 設計效應：C6（R5）在 valid、test、合併上的準確率，群集 bootstrap CI 對逐首 bootstrap CI 的寬度比。

### 2.4 對最終模型的影響

- 7A 不改變最終模型。H7a 成立或方向一致時，進入 7C（以多組分群、足夠的折模型正式訓練分組版本，另行登記規則）。

### 2.5 執行規則

- 程式 `round7a.py`：`selftest`（合成資料）與 `run`（一次性；`outputs/round7a.started` 在讀 held-out 標籤前建立；標記前先載入所有快取，並以隨機假標籤把組裝、JSON、摘要跑過一次）。
- 不訓練任何模型；不寫入 `outputs/cache/`。只需 CPU。
- 輸出：`outputs/round7a_results.json`、`outputs/round7a_summary.md`、`outputs/round7a_log.txt`；記錄本登記與程式的 sha256。

## 修訂 1（2026-11-28 17:08）：7A 的結果與 7B 的登記

**7A 已執行**（`outputs/round7a_summary.md`；本文件修訂前的 sha256 `c8e24308…3de99f97`）：H7a 不成立（合併 valid+test 的 G − R1：C6 −0.2 pt，群集 CI [−1.7, +1.2]；C5 −0.6 pt）。群集 bootstrap 的 CI 寬度是逐首的 1.5–2.0 倍。依 §2.4，不進行分組版本的正式訓練（7C 的 b 項取消）。

**7B 登記前新增的已看資訊**：7A 的全部結果；不看標籤的估算（`scratchpad/smooth_room.py`，用 C6 的 held-out 預測與特徵）：split 內最近鄰比 train 留一法 1-NN 距離的中位數（7.01）還近的歌，valid 30%、test 38%；其中與該鄰居預測相同的比例 valid 85%、test 71%。**尚未看過**：任何平滑後的預測或其分數（train 或 held-out）。

### 7B：目標集合上的集體推論（轉導路線；不用 held-out 標籤做選擇）

**方法**（label propagation，Zhou et al. 2004）。目標集合 T 的 stacker 機率為 P（n×8）。

- 親和矩陣（只在 T 內部）：每首歌取 T 內最近的 k 首（不含自己），`w_ij = exp(−d_ij² / σ²)`，再取 `W = max(W, Wᵀ)`。
  - 音訊空間：音訊+meta 151 欄經 train 擬合的 QuantileTransformer，歐氏距離；`σ = c × d0`，d0 = train 內留一法 1-NN 距離的中位數。
  - 歌詞空間：tags 的 TF-IDF（train 擬合，同 `train.py`），cosine 距離；`σ = c × d0`，d0 同樣以 train 的留一法 1-NN cosine 距離中位數定義。
  - 兩者合併：兩個 W 的平均。
  - σ 用 train 定出的絕對尺度：目標集合較稀疏時，遠的鄰居權重自然趨近 0。
- `S = D^{-1/2} W D^{-1/2}`；`F = (1 − α)(I − αS)^{-1} P`；預測 = argmax F。沒有鄰居的歌預測不變。
- 格點（36 組）：空間 ∈ {音訊, 歌詞, 合併} × k ∈ {5, 10} × c ∈ {0.5, 1.0} × α ∈ {0.5, 0.8, 0.95}。

**選擇（只用 train）**。以 C6 的分組折（LOCO，`ntloco_*` 快取）模擬：stacker 以 `GroupKFold(5)`（同一組聲音分群）做巢狀預測，得到每首 train 歌的 OOF 機率；5 個留出折各自當成一個目標集合，在折內平滑。

- 守門：未平滑的巢狀預測須重現 C6 的 LOCO 分數 0.6557300775（容差 1e-9）。
- 指標：全部 7678 首的 balanced accuracy（平滑後 − 未平滑），以及 5 個折各自的 accuracy。
- 取 balanced accuracy 增益最大的一組（相同時依格點順序取先者）。**採用** = 增益 ≥ +0.5 pt **且** 至少 4/5 個折的 accuracy 較高；否則結論為「train 模擬下沒有通過的設定」。
- 限制（先寫下）：LOCO 折是整片聲音區域，折內鄰居很密；真實的 valid／test 是稀疏樣本加上成群的相近歌曲。模擬偏樂觀，所以另外固定一組事前的預設值。

**held-out（各計分一次，`outputs/round7b.started`）**。對 valid、test 各自在 split 內平滑 C6 的機率：

- 「選中」的設定（若有採用）；
- **事前預設值**（探索用，不論選擇結果都報告）：音訊、k = 10、c = 1.0、α = 0.8。
- 指標同 7A：合併 valid+test 的準確率差（平滑 − C6）、群集 bootstrap 的 95% CI（同 7A 的擬歌手群）、exact McNemar；分別報告 valid、test。
- 判定（對「選中」的設定；沒有採用時對預設值，並標示為探索性）：「成立」= 合併 Δ > 0 且群集 CI 下界 > 0；「方向一致」= valid 與 test 的 Δ 都 > 0 但 CI 含 0；其餘不成立。
- 預期：train 模擬 +0.5 到 +2 pt；held-out 合併 +0.5 到 +1.5 pt，CI 很可能含 0。

**定位**：轉導路線（使用目標集合的特徵，不用標籤），與主路線分開報告，不改變主路線的最終模型 C6。

程式 `round7b.py`：`selftest`、`select`（只用 train；寫 `outputs/round7b_selection.json`）、`final`（一次性）。不訓練模型、不寫入快取、不需 GPU。

## 3. 規劃（執行前以修訂登記）

- **7B：目標集合上的集體推論（轉導，不用標籤）。** valid／test 內部有成群的相近歌曲，預測不應逐首獨立。做法：在目標集合的 kNN 相似圖上平滑 stacker 機率（label propagation，Zhou et al. 2004）；平滑強度與 k 由 train 的分組折模擬決定（留出的折當成目標集合），再對 valid、test 各計分一次。屬於轉導路線，與主路線分開報告。
- **7C：以細粒度擬歌手群做分組 CV。**（a）量出「沒聽過的歌手」的 train 估計值，對照合併 held-out；（b）以多組分群訓練分組版本的最終模型；（c）在分組 CV 下重做第 6 輪的特徵群選擇（預測：結論會改變，例如 chroma）。
- **統計**：往後的 held-out 比較以合併 valid+test 與群集 bootstrap 為主（歌手層級的抽樣變異使單看 test 的 428 首雜訊過大）。這個改變本身是看過資料後提出的，須在報告中明示。
