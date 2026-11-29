# 預先登記：第 13 輪（篩選）——路由綁在歌手上的 logistic 專家混合（MoE），以歌手分組 CV 檢驗（只用 train，CPU）

登記時間：2026-11-29 16:15 (+08:00)，在本輪任何實作、模型訓練或計分之前寫下。

使用者（2026-11-29）：「如果加入歌手分組，是否有機會更往 MoE 的方向去做?」；我提出 CPU 篩選，並依使用者「僅針對最有機會之組合做試驗即可。別做 grid。」只留一個組合之後：「皆同意」。

## 0. 定位

- 篩選，不產生成績，不碰 valid／test（不讀它們的特徵或標籤）。
- 問題只有一個：**在第 12 輪的候選 W4 上，把它換成 2 個專家、路由綁在歌手上的專家混合，能不能提高沒聽過的歌手合併後的準確率？**
- 若不通過，「MoE 加歌手分組」這個方向在這份資料上結束；若通過，下一步才是另寫登記（例如在歌手分組 CV 下重驗第 4 輪的 M5，需要 GPU，執行前先問使用者）。

### 為什麼是這一個組合

- 「每位歌手一個專家」行不通：標籤以歌手為單位、純度 100%，那樣的專家就是查表，對沒聽過的歌手沒有用。閘控只能依內容（音訊、歌詞）分派。
- 歌手分組能改變 MoE 的地方，是把**路由綁在歌手上**：同一位歌手的歌屬於同一個專家，訓練時以整位歌手估計歸屬（EM），預測時以整位歌手的證據一起判斷。這符合資料的產生方式（曲風是歌手的屬性），也和唯一顯著的做法（同歌手合併）一致。
- 專家數 K = 2：train 只有 486 位歌手，K 越大，每個專家分到的歌手越少；K = 2 是增加容量最少的版本。
- 底座用 W4（第 12 輪：C = 4、按歌手加權、不含歌名），它是目前 train 歌手分組 CV 合併 acc 最高的單一設定（0.715）。K = 1 時本輪的模型就是 W4。

### 文獻（2026-11-29 查證）

- Jacobs、Jordan、Nowlan、Hinton（1991），Adaptive mixtures of local experts，Neural Computation 3:79–87；Jordan 與 Jacobs（1994），Hierarchical mixtures of experts and the EM algorithm，Neural Computation 6:181–214：本輪的閘控 + 專家 + EM 即此架構，差別只在潛在的專家歸屬以歌手為單位共享。
- Li 等（ICLR 2023，GMoE，arXiv 2206.04046）：sparse MoE 在 domain generalization 上有效，但用 ViT 與大資料。Zhong 等（NeurIPS 2022，Meta-DMoE）：每個來源領域一個專家，需要每個領域有足夠資料。我們每位歌手平均 16 首。
- Arevalo 等（2017，Gated Multimodal Units，arXiv 1702.01992）：電影曲風的多模態分類上，MoE 基準輸給 GMU。
- Pampalk、Flexer 等（2005、ISMIR 2007）：加了歌手過濾後準確率大幅下降，各方法間的差距也縮小。
- 本研究：第 4 輪 M5（dense MoE-MLP）在隨機 CV 下通過，但在歌手分組下沒有驗過；第 4 輪 M3、M4（依群或依歌詞改權重）5/5 變差；第 11 輪歌手層級模型 −1.4 pt。

## 1. 規則

1. 只讀：`data/train_features.csv`（只用 `trackID`、`vect_1`–`vect_148`、`tags`）、`data/train_labels.csv`、`outputs/round9_groups.csv`（只取 `split == train` 的列）、`outputs/round12_gate.json`（守門）。不讀歌手名字、不讀任何 valid／test 檔、不讀任何外部檔。
2. 分組與折：第 9 輪的 train 群號（492 群）；5×5 `StratifiedGroupKFold(5, shuffle=True, random_state=r)`，r = 0–4，與第 10–12 輪完全相同。
3. 輸出只有彙總數字。
4. 硬體：CPU，不 import torch。
5. 本登記之後不改模型設定；只有一個候選，沒有格點。

## 2. 登記當下已看過的資訊

- 報告 §3.2 第 1–32 項、§9h–§9l 的全部結果。最相關的：
  - W4 在 train 歌手分組 CV（`outputs/round12_gate.json`）：逐首 acc 0.563、合併 acc 0.715（各 repeat 0.712–0.723）。
  - 第 12 輪 held-out：C6 從逐首到合併 +17.3 pt，W4 只有 +10.5 pt；W4 的錯誤比較常是整位歌手一起錯。我的解讀（未檢驗）是集成的多樣性讓合併更有效；2 個專家也是一種多樣性，這是本輪的一部分動機。
  - 我在對話中的預期：「不預期大幅提升」。

## 3. 模型 MoE2（唯一的候選，事先固定）

符號：訓練部分的歌 i 屬於歌手 a(i)；x_i 是逐首特徵；X̄_a 是歌手層級特徵；r_ak 是歌手 a 屬於專家 k 的責任（responsibility），K = 2。

- **逐首特徵**：與 W4 相同（`round11.song_blocks`、`round11.song_matrix`：音訊向量 RobustScaler、裁到 ±5、除以 √148，加歌詞 TF-IDF，只用訓練部分 fit）。
- **歌手層級特徵**：`round11.aggregate`（歌詞 TF-IDF 平均後 L2 正規化、音訊的平均與標準差）。
- **專家 k**：`LogisticRegression(C=4, max_iter=5000)`，以全部訓練歌曲 fit，sample weight = w_i × r_{a(i)k}，其中 w_i 是 W4 的權重（1／該歌手歌數，在訓練部分縮放到平均 1），不再另外縮放。K = 1、r ≡ 1 時就是 W4。
- **閘控**：`LogisticRegression(C=1, max_iter=5000)`，以歌手層級特徵預測專家；每位歌手展開成 K 列（標籤 k、權重 r_ak），所以每位歌手的總權重是 1。
- **初始化**：以訓練部分各歌手的音訊平均與標準差（`aggregate` 的前兩個區塊）跑 `KMeans(n_clusters=2, n_init=10, random_state=r)`，得到硬性的初始 r。
- **EM**：固定 10 次 M 步、9 次 E 步（M、E、M、…、M）。不依收斂提前停止。
  - M 步：以目前的 r fit 兩個專家與閘控。
  - E 步：log r_ak = log g_k(X̄_a) + Σ_{i∈a} log p_k(y_i | x_i)，再以 logsumexp 正規化。
  - **崩塌**：若某個專家的總責任 Σ_a r_ak < 1（少於一位歌手），就移除它，該折之後以 K = 1（即 W4）繼續，並記錄崩塌的折數。
- **預測（判定用，合併）**：held-out 的歌手 a，對每個類別 y 計算 s(y) = logsumexp_k [log g_k(X̄_a) + Σ_{i∈a} log p_k(y | x_i)]，取 argmax，整位歌手判同一類。K = 1 時等同 W4 的合併（同歌手對數機率平均後取 argmax）。
- 逐首預測（描述）：p(y | x_i) = Σ_k g_k(x_i 視為只有一首歌的歌手) p_k(y | x_i)。

## 4. 守門

- 同一段程式以 K = 1 執行（r ≡ 1、不 fit 閘控、不做 E 步），在 5 個 repeat 上的逐首 acc 與合併 acc 必須與 `outputs/round12_gate.json` 的 W4 逐 repeat 相差 < 1e-12。不符就中止、不寫結果檔。

## 5. 指標

- 主要：合併 acc（5 個 repeat 的平均與範圍），MoE2 − W4 的每個 repeat 的差。
- 描述：合併 bacc；逐首 acc；每折的專家大小（以 argmax r 計的歌手數）、最終責任的平均最大值、專家歸屬與曲風的 NMI（訓練部分）、崩塌的折數；每次 M 步之後的訓練對數概似（只記錄，EM 加上正則化不保證單調）。

## 6. 判定規則

- **通過**：合併 acc 的 MoE2 − W4 平均 ≥ +3.0 pt，且 ≥ 4/5 個 repeat 為正（與第 10、11 輪相同的門檻；依 §9i.3，3 pt 以下的差在現有 held-out 上偵測不到）。
- **不通過**：「MoE + 歌手分組」的方向停止，不進入 GPU 階段。

## 7. 預測（先寫下）

- **MoE2 − W4：合併 acc −2 到 +1 pt，預期不通過。** 理由：瓶頸是獨立的歌手數（486），不是容量；每個專家只分到約一半的歌手。
- 兩個專家大致按曲風家族分開（例如 metal／punk／classic pop and rock 與 pop／dance／soul），專家歸屬與曲風的 NMI 0.2–0.5；責任幾乎是硬性的（平均最大值 > 0.95），因為 E 步把一位歌手的所有歌的概似相乘。
- 崩塌：0–3 折。

## 8. 執行

- `scripts/round13.py`（CPU；import `round11` 的函式，所以不以 `-I` 執行）：
  - `selftest`：合成資料測試 E 步、預測公式、K = 1 時與 W4 的合併相同、崩塌的處理；不讀真實資料。
  - `final`：先跑 §4 的守門，通過後跑 MoE2 的 5×5，輸出 `outputs/round13_results.json`、`outputs/round13_summary.md`、`outputs/round13_log.txt`。可以平行處理各折（結果與順序無關）。
- 輸出檔記錄本登記與程式的 sha256、scikit-learn 版本。
- 預估成本：每折 10 次 M 步 × 3 次 fit；5 折平行時約 10–20 分鐘。
- 審查：Codex 實作、agy 審查；審查修正在 `final` 之前完成。
