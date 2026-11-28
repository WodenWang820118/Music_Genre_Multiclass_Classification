# 預先登記：第 8 輪——以歌手分組的診斷（使用外部資訊，只用於 train）

登記時間：2026-11-28 18:08 (+08:00)，在下載的檔案被開啟、任何比對或計算之前寫下。

使用者（2026-11-28）問：「用 Million Song Dataset 的部分算是作弊嗎?」我的回答：只把歌手 ID 當成 train 的分組工具、不進入模型、不碰 valid／test，不算；用在 valid／test 或當特徵則算。使用者：「好。請進行。」

## 0. 這一輪的定位

- **診斷，不是模型。** 本輪回答「為什麼」，不產生新的模型成績。主路線的最終模型（C6）與所有 held-out 數字都不變。
- 報告中另列為「外部資訊診斷」，不與只用題目所給特徵的結果混在一起。

## 1. 規則（硬性）

1. **唯一允許的外部檔案**：Million Song Dataset 的 `track_metadata.db`（`http://millionsongdataset.com/sites/default/files/AdditionalFiles/track_metadata.db`）。只使用其中的歌名、長度與歌手 ID。使用前先列出它的欄位；若含有曲風、tag、term 之類的欄位，立即中止。
2. **禁止開啟**：任何含曲風或標籤替身的檔案——MSD genre dataset（`msd_genre_dataset`，同一列有歌手與曲風）、`artist_term.db`、Last.fm tags、tagtraum、MAGD、MusicBrainz 的歌手 tag。
3. **只比對 train 的歌。** 比對程式不讀 valid／test 的任何檔案。valid／test 的歌不做任何去匿名化。
4. **歌手資訊不進入任何模型的輸入。** 它只用來決定 train 的折怎麼切，以及模擬時怎麼抽樣。
5. **不讀取任何 held-out 標籤，不做新的 held-out 計分**（全程在標籤檔防火牆內）。成員訓練時照既有程式會順帶算出 valid／test 的機率並存進快取，本輪不對它們計分。
6. 比對結果只存匿名的整數群號（`outputs/round8_train_groups.csv`：trackID、群號、是否比對成功），不存歌手名稱或 MSD 的 ID。下載的原始檔放在被 git 忽略的 `outputs/cache/external/`。

## 2. 登記當下已看過的資訊

- 所有先前的結果（`docs/report.md` §3.2 第 1–27 項、§9g）。
- **今天查證到的**：MSD genre dataset 的說明頁——標籤是歌手層級（挑出只帶單一曲風 tag 的歌手，把該歌手的所有歌標成那個曲風）；特徵是 loudness、tempo、time_signature、key、mode、duration 與 timbre 的平均／變異（對應本資料的 meta 與音訊前 24 維）。
- 第 7 輪：以聲音分出的細群整群留出，S 的 CV 由 0.7180 降到 0.6928（細群的曲風純度只有 66%）；合併 valid+test 的準確率 0.609。
- **尚未看過**：`track_metadata.db` 的內容；任何以歌手分組的結果。

## 3. 比對（`round8_match.py`，只用標準函式庫與 pandas）

- 對每首 train 的歌，在 `track_metadata.db` 中找「歌名完全相同（去除頭尾空白）且長度相差 < 0.01 秒」的紀錄；找不到時再以「歌名不分大小寫、連續空白合併後相同」加上同樣的長度條件找一次。
- 候選紀錄都屬於同一位歌手 → 比對成功；候選分屬不同歌手 → 視為沒有比對到。
- 沒有比對到的歌各自成為單獨的一群。
- 先寫下的檢查：
  - 比對率 ≥ 80% 才把後續結果當成「歌手層級」的結論；否則照做但標示為受限。
  - **標籤純度**（用 train 標籤）：若標籤是歌手層級，比對成功的歌手應該只有一種曲風。純度 < 98% 表示比對有誤，須標示。

## 4. 分析（`round8.py`；全部只用 train）

### 4.1 描述

歌手數、每位歌手的歌數分布、來自「至少 5 首歌的歌手」的歌曲比例、標籤純度。

### 4.2 以歌手分組的 CV（代理模型 S）

- 折：`GroupKFold(5)`（以歌手群為單位）。成員以這組折訓練一次；stacker 以同一組折做巢狀預測；分數為 balanced accuracy。限制同 LOCO：成員以留出折做 early stopping。
- 配置：第 6 輪的 13 個（`full`、10 個移除一群、`corr95`、`tags_mindf10`）。快取 tag 為 `r6ag_*`。

**預測 P8-1**（S，`full` 的歌手分組 CV 分數 g）：門檻沿用第 7 輪的 P1——g ≤ 0.664 強支持「歌手洩漏解釋 CV 與 held-out 落差的一半以上」；0.664 < g ≤ 0.700 部分支持；g > 0.700 不支持。
我的預期：0.62–0.66（強支持）。若 g 接近合併 held-out 的 0.609，CV 與 held-out 的落差就幾乎完全由「歌手沒看過」解釋。

**P8-2（特徵群，描述用，不做選擇）**：12 個候選在歌手分組 CV 下相對 `full` 的差。只有一組折、沒有 repeat，小於 0.5 pt 的差視為雜訊。預期：移除 title 仍為正；移除 tags、MFCC、timbre 平均仍明顯為負；其餘接近 0。若某一群由負轉為明顯的正（≥ +0.5 pt），記為「在隨機 CV 下被歌手洩漏掩蓋的有害特徵」的候選，需另行登記才會進一步檢驗。

### 4.3 平滑的模擬（真正的歌手群）

- 以 `full` 的巢狀機率，在 5 個留出折內照 7B-2／7C-S 的方式抽樣：每折 40 個「整位歌手」抽樣的目標集合（大小為折的 25%）與 40 個逐首抽樣的對照，`default_rng(0)`；音訊空間的 12 組設定。
- **H8-b**（對事前預設值：音訊、k = 10、c = 1.0、α = 0.8）：整位歌手抽樣下，至少 4/5 折為正且平均 ≥ +0.5 pt（H7b-1 的規則）；整位歌手抽樣大於逐首抽樣至少 4/5 折（H7b-2 的規則）。
- 忠實度統計照樣報告，對照真實的 valid 39.6%／test 45.6%。
- 預期：這是三次模擬中最接近真實情況的一次。若 H8-b 成立，7B 在 held-out 的 +2.3 pt 就得到機制上的支持；若仍不成立，那個增益很可能是雜訊。我估計成立的機率約四成。

### 4.4 對結論的影響

- 無論結果如何，主路線的模型與分數不變；7B 的 held-out 結果仍是探索性的，不因本輪而升格為成績。
- 本輪能改變的是解釋：CV 與 held-out 的落差有多少來自歌手、平滑的機制是否成立。

## 5. 執行

- `round8_match.py`（以 `python -I` 執行，只讀下載檔與 train 的檔案）→ `outputs/round8_train_groups.csv`、`outputs/round8_match.json`。
- `round8.py`：`selftest`、`run`（GPU，預估 30–40 分鐘；可重跑，成員走快取）。輸出 `outputs/round8_results.json`、`outputs/round8_summary.md`、`outputs/round8_log.txt`。
- 各輸出檔記錄本登記與程式的 sha256。
