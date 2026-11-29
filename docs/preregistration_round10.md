# 預先登記：第 10 輪（篩選）——歌手名字的字詞特徵，以歌手分組 CV 檢驗（只用 train，CPU）

登記時間：2026-11-29 10:13 (+08:00)，在本輪任何模型訓練或計分之前寫下。

使用者（2026-11-28）：「那麼推薦利用歌手名字跑一個大的模型訓練嗎？」；在我建議先用代理模型、以歌手分組 CV 在 train 上篩選之後（2026-11-29）：「依建議，做最低成本的檢證」。

## 0. 定位

- 這是 roadmap「規劃一：已知歌手路線」的**篩選**，不產生成績，不碰 valid／test（不讀它們的特徵、也不讀標籤）。
- 要回答的問題只有一個：**把歌手名字的字詞當成特徵，對「沒聽過的歌手」有沒有用？** 若沒有，就不值得用 GPU 跑大的訓練。
- 代理模型不是 S。S 含 XGBoost 與 PyTorch 的 MLP，本輪的執行環境（雲端、2 核 CPU、無 GPU、不能安裝套件）跑不動。本輪用 CPU 的 logistic regression（下稱 L），只比較 L 加與不加歌手名字的差，不與 S、C6 的數字直接比。

## 1. 規則與偏離

1. 只讀：`data/train_features.csv`、`data/train_labels.csv`、`outputs/round9_groups.csv`（只取 `split == train` 的列）、歌手名字檔（命令列給路徑，只讀 `trackID`、`artist_name` 兩欄，只取 train 的 trackID）。
2. 分組：第 9 輪的 train 群號（與第 8 輪相同；486 位歌手 + 6 首沒有比對到的歌各自一群，共 492 群）。同一群的歌永遠在同一折。
3. 輸出只有彙總數字，不存歌手名字。
4. **偏離（必須在報告揭露）**：
   - 歌手名字的來源不是 `track_metadata.db`（它不在本環境），而是 2026-11-28 在另一個雲端 session 中，從 MSD genre dataset 原始檔（`msd_genre_dataset.txt`，同一列有歌手與曲風）比對出來的。本輪程式只讀上述兩欄，不讀曲風欄。兩個檔的 `artist_name` 都來自 MSD 的同一個欄位，預期字串相同，但沒有逐一核對。
   - 同一個 session 在 2026-11-28 違反了第 8、9 輪的規則：開啟了上述含曲風的檔案，並把它的曲風欄與三個 split 的標籤比對（一致率 100%）；另外用一個 sklearn 模型（在 valid 上調參）在 valid／test 上計分了 6 個設定。這些不屬於任何登記的輪次，數字見 §2。
   - 本輪沒有獨立審查（Codex／Gemini）。

## 2. 登記當下已看過的資訊

- 報告 §3.2、§9h、§9i 的全部結果。特別是：歌手分組折的 S 逐首 0.515、合併後 0.634（§9h.8）；歌手分組下移除歌名 +1.5 pt、MFCC 的貢獻消失（§9h.4）。
- 2026-11-28 那個 session 的結果（逐首計分，test 有 37% 的歌來自 train 出現過的歌手）：audio + lyrics：valid 0.69／test 0.54；只用歌手名字：0.52／0.43；audio + lyrics + 歌手名字：0.71／0.58；同上再按歌手合併：0.80／0.58。在 valid 上選到的參數：audio + lyrics 為 C = 1、權重 0.5／0.5；加歌手名字為 C = 8。
- 同一個 session 的觀察（不用標籤）：歌手名字字串在三個 split 之間沒有重複，但用第 9 輪的群號看，有 17 群橫跨不同 split（例如 “Huey Lewis & The News” 與 “Huey Lewis And The News”）。因此那 +4 pt 有一部分可能是字元 n-gram 認出了同一位歌手的不同寫法。本輪的分組折把這些寫法放在同一群，量的是真正沒聽過的歌手。

## 3. 模型 L 與設定（全部事先固定，不調參）

- 分類器：`LogisticRegression(C=1, max_iter=5000)`（lbfgs、多類別），所有區塊權重 1。C 與權重不採用前一個 session 在 valid 上調出的值。
- 特徵區塊（每一折只用該折的訓練部分 fit）：
  - `lyrics`：歌詞 tags 的 TF-IDF（以逗號切詞，`min_df=2`，sublinear tf）；
  - `audio`：`vect_1`–`vect_148`，RobustScaler，裁到 ±5，再除以 √148；
  - `artist`：歌手名字的 TF-IDF，字詞 1–2 gram（`analyzer=word`）加上字元 2–5 gram（`analyzer=char_wb`，`min_df=2`），皆轉小寫、sublinear tf。
- 配置：

| 代號 | 特徵 | 用途 |
|---|---|---|
| B | audio + lyrics | 基準 |
| BA | audio + lyrics + artist | **主要比較：BA − B** |
| A | 只有 artist | 描述 |
| BA½、BA2 | 同 BA，artist 區塊權重 0.5 與 2 | 敏感度，描述，不做選擇 |

- CV：`StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=r)`，r = 0–4（5×5）。每個 repeat 得到全部 7678 首的 OOF 機率。

## 4. 指標

- 逐首：accuracy、balanced accuracy。
- **合併（主要）**：在每一個 repeat 的 OOF 中，把同一群的歌的機率取對數平均，整群判同一類（同第 9 輪層級 1；一群必在同一折）。
- 各配置報 5 個 repeat 的平均與範圍；BA − B 報每個 repeat 的差。

## 5. 判定規則

- **通過**（值得進入 GPU 階段）：合併 accuracy 的 BA − B 平均 ≥ +3.0 pt，且 ≥ 4/5 個 repeat 為正。門檻依 §9h.7：現有的 valid／test 只偵測得到約 10 pt 的差，3 pt 以下的增益即使是真的，也無法在 held-out 上確認。
- **不通過**：不用歌手名字跑大的訓練；已知歌手路線只保留第 9 輪的層級 1（同歌手合併）。
- 逐首的差、BA½／BA2、A 只用來描述，不改變判定。

## 6. 預測（先寫下）

- B：逐首 accuracy 0.48–0.56；合併 0.58–0.68。
- **BA − B：逐首 0 到 +2 pt；合併 −1 到 +2 pt。預期不通過。** 理由：名字在同一位歌手內是常數，合併之後它只像一個歌手層級的先驗，而沒聽過的歌手的名字大多不帶曲風訊息（例外是含 “DJ”、“Trio”、“Orchestra”、金屬團名常見字的名字）。
- A：逐首 accuracy 明顯高於多數類別的比例，但比 B 低 15 pt 以上。
- 若 BA − B 在合併後反而 ≥ +3 pt，代表名字的字詞對沒聽過的歌手真的有訊號，下一步才是另寫登記，把 artist 區塊加進 S，在 4060 上用同樣的分組折訓練。

## 7. 執行

- `scripts/round10.py`（以 `python -I` 執行；只 import numpy、pandas、scipy、scikit-learn）：
  - `smoke`：只跑 1 個 repeat、2 折，**標籤隨機打亂**，確認管線能跑、輸出格式正確；不寫結果檔。
  - `final`：跑 §3 的全部配置一次，輸出 `outputs/round10_results.json`、`outputs/round10_summary.md`、`outputs/round10_log.txt`。
- 輸出檔記錄本登記與程式的 sha256。
- 預估成本：5 個配置 × 25 折 ≈ 125 次 fit，在 2 核 CPU 上約 3–5 分鐘。
