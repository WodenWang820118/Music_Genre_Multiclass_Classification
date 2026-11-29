# 預先登記：第 12 輪——CPU 線性模型（不含歌名）在 valid／test 上的計分，與 C6 對照（含已知歌手的層級）

登記時間：2026-11-29 15:48 (+08:00)，在本輪任何模型訓練或計分之前寫下。

使用者（2026-11-29）：「那麼有無 1. 拔掉歌名 2. 加上歌手 之 CPU 的模型做過驗證?」；在我回答「兩者都分別驗證過，但 CPU 模型 + 拔掉歌名 + 加上歌手在 valid／test 上的登記計分沒做過」並提出本輪之後：「可以。先做做看。」

## 0. 定位與問題

- 第 10、11 輪的代理模型 L（logistic regression，只用音訊向量與歌詞，本來就沒有歌名）只在 train 上以歌手分組 CV 驗證過。本輪把它（與一個按歌手加權的版本）用整個 train 訓練一次，在 valid／test 上各計分一次，與 C6 的同一層級逐首配對比較。
- 要回答兩個問題：
  1. **已知歌手路線**：「幾分鐘的 CPU 線性模型 + 同歌手合併」能不能抵得上「GPU 集成 C6 + 同歌手合併」（第 9 輪層級 1：valid 0.8933／test 0.6869）？
  2. **主路線**（測試時不用任何歌手資訊）：L 逐首預測與 C6（0.6933／0.5421）差多少？
- 這是診斷，不是選擇：**主路線的最終模型仍是 C6，不因本輪改變**（test 已被看過太多次，§3.2）。本輪的結果只寫進報告的結論，不產生新的「最終模型」。
- 層級 1、2 使用題目沒有提供的歌手資訊，屬於第 9 輪定義的另一個題目，不與主路線或舊的 52% 相比。

## 1. 規則

1. 只讀：`data/{train,valid,test}_features.csv`（只用 `trackID`、`vect_1`–`vect_148`、`tags` 三類欄位；**不讀 `title`**，也不用 loudness／tempo／duration／key／mode／time_signature，與第 10、11 輪的 L 相同）、`data/train_labels.csv`、`outputs/round9_groups.csv` 與 `outputs/round9_match.json`（三個 split 的匿名群號）、`outputs/round10_results.json`（守門）、C6 的快取機率（經 `round7a.preload()` 重建，同第 9 輪）。
2. **不讀**：任何歌手名字、任何 MSD 檔案（`track_metadata.db`、`msd_genre_dataset.txt`）、任何含曲風或 tag 的外部檔。
3. **valid 標籤不用於訓練或調參**。模型只用 train 訓練；設定全部在本登記固定。
4. valid／test 標籤只讀**一次**：先在標籤防火牆（`round7a.block_label_files`）下算完所有預測，以假標籤把組裝、寫檔跑過一次，建立 `outputs/round12.started`，然後才讀標籤、計分、寫結果。若 `round12.started` 或結果檔已存在，程式拒絕重跑。
5. 輸出只有彙總數字與匿名群號層級的統計，不存歌手名字。
6. 硬體：CPU。不 import torch，不使用 GPU。

## 2. 登記當下已看過的資訊

- 報告 §3.2 第 1–31 項與 §9h–§9k 的全部結果。與本輪最相關的：
  - C6 的各層級（第 9 輪）：L0 0.6933／0.5421、L1 0.8933／0.6869、L2 0.9200／0.7523；合併 878 首中，歌手在 train 的 241 首、不在的 637 首；C6 L0 在兩個子集為 0.652／0.608。
  - L 在 train 歌手分組 CV（第 10 輪 B）：逐首 acc 0.577、合併 acc 0.685；第 11 輪：W（按歌手加權，C = 1）合併 0.697，W_Cg 0.711；巢狀選 C 時 W 有 16/25 折選 C = 4。
  - **2026-11-28 雲端 session 的未登記計分（§3.2 #30）**：一個 audio + lyrics 的 sklearn logistic regression（在 valid 上調出 C = 1、區塊權重 0.5／0.5）的逐首 valid 0.69／test 0.54。它與本輪的 L 很接近（差在區塊權重與前處理細節），所以**本輪 L0 的結果大致已被預見**，不是完全未知的數字。那個 session 沒有計分「不含歌手名字 + 合併」的組合。
- **尚未看過**：L 或 W 在 valid／test 上合併後（L1）與查表（L2）的分數；L 與 C6 的逐首配對差。

## 3. 模型（全部事先固定）

共同的特徵與前處理（與第 10 輪 B 完全相同，只用 train fit）：
- `lyrics`：歌詞 tags 的 TF-IDF（以逗號切詞，`min_df=2`，sublinear tf）；
- `audio`：`vect_1`–`vect_148`，RobustScaler，裁到 ±5，再除以 √148；
- 兩個區塊權重 1，水平串接。

| 代號 | 內容 | 角色 |
|---|---|---|
| **L** | `LogisticRegression(C=1, max_iter=5000)`，以全部 7678 首 train 訓練 | **主要** |
| W4 | 同 L，但 sample weight = 1／該歌手在 train 的歌數（縮放到平均 1），C = 4 | 次要。C = 4 是第 11 輪巢狀選擇中 W 最常選到的值（16/25），只來自 train |

每個模型產生三個層級的預測（定義同第 9 輪，程式沿用 `round9.pool` 與 `round9.lookup_prediction`）：
- **L0**：逐首預測（不用歌手資訊）。
- **L1**：在每個 split 內，同一位歌手的歌取對數機率平均，整組判同一類；沒有比對到的歌自成一組。
- **L2**：歌手在 train 出現過 → 判為該歌手在 train 的曲風（查表）；否則用 L1。L2 在「歌手在 train」的子集上與 C6 的 L2 完全相同，兩者的差只來自沒聽過的歌手。

## 4. 守門

1. 管線守門：用同一段特徵程式在 train 上跑第 10 輪 B 的 repeat 0（`StratifiedGroupKFold(5, shuffle=True, random_state=0)`，C = 1），逐首 acc、逐首 bacc、合併 acc、合併 bacc 必須與 `outputs/round10_results.json` 的 B repeat 0 相差 < 1e-12。不符就中止，不讀 held-out 標籤。
2. C6 守門：由快取重建的 C6 L0 必須是 valid 0.6933／test 0.5421，L1 是 0.8933／0.6869（四位小數）。這一步需要標籤，所以在讀標籤之後檢查；不符則結果檔標明 `guard_failed`，比較照常輸出但不下判定。
3. 描述（train only，不影響判定）：W4 在 5×5 歌手分組 CV 下的逐首與合併 acc，與第 10 輪 B 用同樣的折。

## 5. 指標與比較

- 每個模型 × 層級：valid、test、合併（878 首）的 accuracy；合併另分「歌手在 train」與「不在 train」兩個子集。另報 macro-F1。
- 配對差（同一首歌，模型 − C6 的同一層級）：差的平均、以歌手為單位的群集 bootstrap 95% CI（10000 次、seed 0，沿用 `round9.bootstrap`：合併時跨 split 的同一位歌手一起抽）、逐首 bootstrap CI、McNemar。
- **主要比較**（都用合併 878 首、歌手群集 CI）：
  - P1（已知歌手路線）：L 的 L1 − C6 的 L1；
  - P2（主路線）：L 的 L0 − C6 的 L0。
- 次要：W4 的同樣兩個比較；L2 的比較；各 split 與子集的差（描述）。

## 6. 判讀規則（事先固定；門檻 5 pt 是「實務上可以忽略的差」）

依合併 878 首、歌手群集 95% CI 的 [下界, 上界]，依序判定：

1. 下界 > 0 → **CPU 模型顯著較好**；
2. 上界 < 0 且下界 > −5 pt → **C6 較好，但差距小於 5 pt**；
3. 上界 < 0 → **C6 顯著較好**；
4. 下界 > −5 pt → **CPU 模型不劣於 C6**（邊界 5 pt）；
5. 其他 → **無法判定**（CI 同時涵蓋 0 與 −5 pt 以下）。

結論只寫進報告；不改變主路線的模型，也不改變已知歌手路線「任何逐首模型 + 同歌手合併」的做法，只會說明「逐首模型」需要多複雜。

## 7. 預測（先寫下）

- L 的 L0：valid 0.62–0.69、test 0.48–0.55；P2（L0 − C6 L0）合併 −6 到 0 pt，判讀多半是「無法判定」或「C6 較好」。理由：C6 有 meta 欄位、7 個成員與堆疊；它的優勢應主要在「歌手在 train」的子集（241 首），在沒聽過的歌手上差距較小。
- L 的 L1：合併 0.74–0.80；**P1（L1 − C6 L1）合併 −5 到 +1 pt，判讀最可能是「不劣」或「無法判定」**。理由：合併把每位歌手的許多首歌的證據加起來，逐首的小差距會被稀釋；第 10 輪 L 在 train 歌手分組 CV 的合併 acc 0.685 高於第 8 輪 S 的 0.634（折不同，只是方向）。
- W4 與 L 的差在 ±2 pt 內。
- L2 的差小於 L1 的差（查表的部分兩者相同）。

## 8. 執行

- `scripts/round12.py`（CPU；import `round7a`、`round9` 的函式，所以不以 `-I` 執行，同第 9 輪）：
  - `selftest`：合成資料測試合併、查表、配對差與判讀規則的邊界；不讀真實資料。
  - `gate`：只跑 §4.1 的管線守門與 §4.3 的描述，寫 `outputs/round12_gate.json`；不讀 valid／test 標籤。
  - `final`：守門通過後，以全部 train 訓練 L、W4，在防火牆下算完 valid／test 的預測，假標籤試跑，建立 `outputs/round12.started`，讀標籤一次，輸出 `outputs/round12_results.json`、`outputs/round12_summary.md`、`outputs/round12_log.txt`。
- 輸出檔記錄本登記、程式與群號檔的 sha256，以及 scikit-learn 版本。
- 預估成本：守門與描述約 3 分鐘；final 約 1 分鐘（含 C6 的快取重建）。
- 審查：實作交給 Codex，審查交給 agy（Gemini），主 session 跑 selftest 與真實執行。審查修正必須在 `final` 之前完成。
