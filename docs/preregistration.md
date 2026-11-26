# 預先登記：第二輪模型探索

登記時間：2026-11-26 13:40 (+08:00)，在任何候選模型執行之前寫下。
目的：避免「看了 test 才挑模型」的事後諸葛。之後的結論必須能對照這份規則。

## 登記當下已經看過的資訊（誠實揭露）

- `train.py`（第一版）在 valid / test 的分數：final 0.6867 / 0.5467，其他基底模型見 `outputs/results_train.json`。
- `ablation.py` 的結果：分布偏移（adversarial AUC 0.81–0.85）、scaler、截斷、title、融合、bootstrap CI。
- 資料檢查時看過 test 的**類別數量**（未看特徵、未看預測之外的東西）。

因此 test 已經不是「完全沒看過」。以下規則的作用是：之後的每個選擇都只由 train 決定。

## 規則

1. **選擇訊號只來自 train**：5×5 repeated stratified CV（5 個 repeat，每個 5 fold）。
   valid 和 test 不參與任何訓練、調參、挑選或 early stopping。
2. **選擇指標**：LR stacker 在 train OOF 機率上做巢狀 CV 的 balanced accuracy，取 5 個 repeat 的平均。
3. **採用門檻**：候選方案必須比對照方案「平均更好」，**且**在 5 個 repeat 中至少 4 個更好，才採用；否則保留較簡單的方案。
4. **兩階段 forward 選擇**
   - 階段 A（特徵）：F0 = 現有特徵；F1 = +文字統計特徵（詞數、英文虛詞比例、西語虛詞比例）；
     F2 = +多語言預訓練 embedding（tags 詞向量 IDF 加權平均 + title 句向量）；F3 = F1+F2。
     套用在 `mlp_all` 與 `xgb_stack`。
   - 階段 B（模型）：在階段 A 選出的特徵上，比較 S = 現有 4 個基底模型，S+TabM，S+TabPFN v2，S+兩者。
5. **最終報告（只跑一次）**
   - 主比較（與 README 公平比較）：只用 train 訓練的選定方案 → valid、test，附 bootstrap 95% CI。
   - 部署模型：選定方案用 train+valid 重訓 → test。不論分數高低都報告。
   - 與第一版 final 的配對比較（McNemar），並註明 test 已看過一次。

## 只做診斷、不參與選擇的實驗

- **Stopword 對照**：NLTK 英文 stopwords 去除與否（檢驗舊 notebook 的前處理）。
- **Learning curve**：train 的 10/25/50/75/100%；同時看 train 內部保留集（同分布）、valid、test。

## 明確排除

- Domain adaptation 或任何使用 valid/test **特徵**（即使無標籤）的方法。
- 任何外部**標籤**或標籤替身（曲風、社群標籤、歌手曲風）。
  預訓練語言模型（multilingual-e5）只是通用詞向量，不含本資料集的標籤。
