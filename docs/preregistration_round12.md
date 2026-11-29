# 預先登記：第 12 輪——一個 CPU 線性模型（不含歌名、按歌手加權）+ 同歌手合併，在 valid／test 上與 C6 + 合併對照

登記時間：2026-11-29 15:48 (+08:00)，在本輪任何模型訓練或計分之前寫下。
**修訂 1**：2026-11-29 15:51 (+08:00)，仍在任何訓練、計分與實作之前。原版（commit `5fdb357`）有兩個模型（L、W4）與三個層級（L0、L1、L2）。使用者：「僅針對最有機會之組合做試驗即可。別做 grid。」→ 只留一個模型（W4）與一個判定的比較（合併，L1）；L 與查表（L2）移除，逐首（L0）只當描述。

使用者（2026-11-29）：「那麼有無 1. 拔掉歌名 2. 加上歌手 之 CPU 的模型做過驗證?」；在我回答「兩者都分別驗證過，但 CPU 模型 + 拔掉歌名 + 加上歌手在 valid／test 上的登記計分沒做過」並提出本輪之後：「可以。先做做看。」

## 0. 定位與問題

- 問題只有一個：**一個幾分鐘的 CPU 線性模型 + 同歌手合併，能不能抵得上 GPU 集成 C6 + 同歌手合併**（第 9 輪層級 1：valid 0.8933／test 0.6869）？
- 「最有機會的組合」依第 10、11 輪（只用 train）的證據選定：
  - 拔掉歌名：第 6、6b、8 輪，移除歌名在隨機 CV 與歌手分組 CV 下都是正的；
  - 加上歌手：歌手名字當特徵在第 10 輪 −11.2 pt（排除）；同歌手合併是唯一在 held-out 上顯著的用法（第 9 輪）；按歌手加權在第 11 輪是唯一一致為正的訓練方式（W_Cg +2.7 pt，5/5），巢狀選 C 時最常選到 C = 4（16/25）。
- 這是診斷，不是選擇：**主路線的最終模型仍是 C6，不因本輪改變**。結果只寫進報告的結論。
- 合併使用題目沒有提供的歌手資訊，屬於第 9 輪定義的另一個題目，不與主路線或舊的 52% 相比。

## 1. 規則

1. 只讀：`data/{train,valid,test}_features.csv`（只用 `trackID`、`vect_1`–`vect_148`、`tags`；**不讀 `title`**，也不用 loudness／tempo／duration／key／mode／time_signature，與第 10、11 輪相同）、`data/train_labels.csv`、`outputs/round9_groups.csv` 與 `outputs/round9_match.json`（三個 split 的匿名群號）、`outputs/round10_results.json`（守門）、C6 的快取機率（經 `round7a.preload()` 重建，同第 9 輪）。
2. **不讀**：任何歌手名字、任何 MSD 檔案、任何含曲風或 tag 的外部檔。
3. **valid 標籤不用於訓練或調參**。模型只用 train 訓練；設定全部在本登記固定，沒有任何格點搜尋。
4. valid／test 標籤只讀**一次**：先在標籤防火牆（`round7a.block_label_files`）下算完所有預測，以假標籤把組裝、寫檔跑過一次，建立 `outputs/round12.started`，然後才讀標籤、計分、寫結果。若 `round12.started` 或結果檔已存在，程式拒絕重跑。
5. 輸出只有彙總數字，不存歌手名字。
6. 硬體：CPU。不 import torch，不使用 GPU。

## 2. 登記當下已看過的資訊

- 報告 §3.2 第 1–31 項與 §9h–§9k 的全部結果。與本輪最相關的：
  - C6 的各層級（第 9 輪）：L0 0.6933／0.5421、L1 0.8933／0.6869；合併 878 首中，歌手在 train 的 241 首、不在的 637 首。
  - 第 10 輪 B（C = 1、不加權）在 train 歌手分組 CV：逐首 acc 0.577、合併 acc 0.685；第 11 輪 W（C = 1）合併 0.697，W_Cg 0.711。**W 在 C = 4 固定時的 train 分數沒有算過。**
  - **2026-11-28 雲端 session 的未登記計分（§3.2 #30）**：一個 audio + lyrics 的 sklearn logistic regression（在 valid 上調出 C = 1、區塊權重 0.5／0.5）的逐首 valid 0.69／test 0.54。它與本輪的模型相近（差在加權、C、區塊權重），所以**本輪逐首（L0）的結果大致已被預見**。那個 session 沒有計分「不含歌手名字 + 合併」。
- **尚未看過**：本輪模型合併後在 valid／test 的分數；它與 C6 的逐首配對差。

## 3. 模型（唯一的候選，事先固定）

**W4**：`LogisticRegression(C=4, max_iter=5000)`，以全部 7678 首 train 訓練；sample weight = 1／該歌手在 train 的歌數（縮放到平均 1；群號取 `outputs/round9_groups.csv` 的 train 列，與第 11 輪相同）。

特徵與前處理（與第 10 輪 B、第 11 輪完全相同，只用 train fit）：
- `lyrics`：歌詞 tags 的 TF-IDF（以逗號切詞，`min_df=2`，sublinear tf）；
- `audio`：`vect_1`–`vect_148`，RobustScaler，裁到 ±5，再除以 √148；
- 兩個區塊權重 1，水平串接。

預測：
- **L1（判定用）**：在每個 split 內，同一位歌手的歌取對數機率平均，整組判同一類；沒有比對到的歌自成一組（沿用 `round9.pool`，與 C6 的 L1 完全相同的做法）。
- L0（描述）：逐首 argmax。

## 4. 守門

1. 管線守門（train only）：用同一段特徵程式跑第 10 輪 B 的 repeat 0（`StratifiedGroupKFold(5, shuffle=True, random_state=0)`，C = 1、不加權），逐首 acc、逐首 bacc、合併 acc、合併 bacc 必須與 `outputs/round10_results.json` 的 B repeat 0 相差 < 1e-12。不符就中止，不讀 held-out 標籤。
2. 描述（train only，不影響判定）：W4 在同樣 5 個 repeat 的歌手分組折（`random_state` 0–4）下的逐首與合併 acc，補上「C = 4 固定」的 train 分數。
3. C6 守門：由快取重建的 C6 L0 必須是 valid 0.6933／test 0.5421，L1 是 0.8933／0.6869（四位小數）。讀標籤後檢查；不符則結果標明 `guard_failed`，數字照常輸出但不下判定。

## 5. 指標與比較

- **唯一的判定比較**：合併 878 首上，W4 的 L1 − C6 的 L1（同一首歌配對）：差的平均、以歌手為單位的群集 bootstrap 95% CI（10000 次、seed 0，沿用 `round9.bootstrap`：跨 split 的同一位歌手一起抽）。
- 描述：W4 L1 與 C6 L1 在 valid、test、合併的 accuracy 與 macro-F1，合併另分「歌手在 train」「不在 train」兩個子集；逐首 bootstrap CI 與 McNemar；W4 L0 與 C6 L0 的 accuracy 與配對差。

## 6. 判讀規則（事先固定；門檻 5 pt 是「實務上可以忽略的差」）

依合併 878 首、歌手群集 95% CI 的 [下界, 上界]，依序判定：

1. 下界 > 0 → **CPU 模型顯著較好**；
2. 上界 < 0 且下界 > −5 pt → **C6 較好，但差距小於 5 pt**；
3. 上界 < 0 → **C6 顯著較好**；
4. 下界 > −5 pt → **CPU 模型不劣於 C6**（邊界 5 pt）；
5. 其他 → **無法判定**（CI 同時涵蓋 0 與 −5 pt 以下）。

結論只寫進報告，不改變任何模型的選擇。

## 7. 預測（先寫下）

- W4 L1：合併 0.74–0.80；**W4 L1 − C6 L1 合併 −5 到 +1 pt，判讀最可能是「不劣」或「無法判定」**。理由：合併把每位歌手許多首歌的證據加起來，逐首的小差距會被稀釋；在 train 歌手分組 CV 下，線性模型合併後（0.685–0.711）高於第 8 輪 S 的 0.634（折不同，只是方向）。
- W4 L0：valid 0.62–0.69、test 0.48–0.55，比 C6 L0 低 0–6 pt；差距主要在「歌手在 train」的子集。
- W4 在 train 歌手分組 CV 的合併 acc：0.69–0.72。

## 8. 執行

- `scripts/round12.py`（CPU；import `round7a`、`round9`、`round11` 的函式，所以不以 `-I` 執行，同第 9 輪）：
  - `selftest`：合成資料測試判讀規則的邊界、合併與組裝；不讀真實資料。
  - `gate`：§4.1 的管線守門與 §4.2 的描述，寫 `outputs/round12_gate.json`；不讀 valid／test 標籤。
  - `final`：檢查守門檔已通過且登記與程式的 sha256 未變；以全部 train 訓練 W4，在防火牆下算完 valid／test 的預測，假標籤試跑，建立 `outputs/round12.started`，讀標籤一次，輸出 `outputs/round12_results.json`、`outputs/round12_summary.md`、`outputs/round12_log.txt`。
- 輸出檔記錄本登記、程式與群號檔的 sha256，以及 scikit-learn 版本。
- 預估成本：守門與描述約 3 分鐘；final 約 1 分鐘（含 C6 的快取重建）。
- 審查：實作交給 Codex，審查交給 agy（Gemini），主 session 跑 selftest 與真實執行。審查修正必須在 `final` 之前完成。
