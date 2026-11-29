# 預先登記：第三輪（LLM、較大 embedding、分群）

登記時間：2026-11-26 15:35 (+08:00)，在任何第三輪候選執行之前寫下。

## 登記當下已看過的資訊

- 第一、二輪的所有 valid/test 結果（`outputs/results_train.json`、`outputs/explore_results.json`）。
- 第二輪結論：特徵 F1/F2/F3 未通過；TabM 通過；選中 S\* = text_lr + xgb_audio + mlp_F0 + xgb_stack_F0 + TabM + TabPFN。
  S\* 的 valid 0.6800 / test 0.5327，與 v1（0.6867 / 0.5467）無顯著差異（McNemar p=0.36）。
- 文獻調查（見對話紀錄）：embedding 接在原特徵後、較大模型通常較好、需處理各向異性（arXiv 2603.17737）；
  ID 與 OOD 準確率線性相關（TableShift）。

## 對照組

第二輪選中的 S\*，使用第二輪快取的 5×5 repeated CV OOF（同一組 fold）。

## 候選特徵群（只加到 mlp 與 xgb_stack 的輸入；TabM / TabPFN 不變）

| 代號 | 內容 | MLP 輸入 | XGB 輸入 |
|---|---|---|---|
| G1 | **LLM zero-shot**：Qwen3-4B-Instruct-2507（4-bit NF4），**只給 tags**，取 A–H 八個選項的下一個 token log-prob | 標準化 8 維 | 原始 8 維 |
| G2 | **Qwen3-Embedding-0.6B**：tags 整串、title 各自加指令前綴後編碼，串接 | PCA-64（標準化） | PCA-64 |
| G3 | **k-means**（k=32）在音訊+meta（quantile）上的群中心距離 | 標準化 32 維 | 原始 32 維 |
| G4 | **e-means**（FAISS `contrib.e_means`，k=32）同上 | 標準化 32 維 | 原始 32 維 |

- 所有非監督轉換（PCA、分群、標準化）只在 train 上 fit。
- LLM 若無法以 4-bit 載入，改用 Qwen3-1.7B（bf16）。此替換只依「能否載入」決定，在看到任何準確率之前。
- LLM prompt 固定如下（不含曲風答案、不含 title）：

```
The following words occur in a song's lyrics. They are stemmed and listed in no meaningful order.
Words: {tags}

Which genre is this song most likely? Choose one option.
A) classic pop and rock
B) dance and electronica
C) folk
D) jazz and blues
E) metal
F) pop
G) punk
H) soul and reggae
Answer with a single letter.
```

## 選擇規則

1. **單項**：每個 Gi 對 S\* 比較（5×5 CV、LR stacker 巢狀 CV balanced accuracy）。
   通過條件與第二輪相同：平均較高 **且** 5 個 repeat 中至少 4 個較高。
2. **組合**：若 ≥2 項通過，測「所有通過項合併」對「最佳單項」，同樣規則。
3. **分布偏移關卡（LOCO-CV）**：以 k-means（k=10，音訊+meta）把 train 分群，GroupKFold(5) 以群為單位切分；
   基底模型重新產生 OOF，stacker 也以群切分做巢狀 CV。
   最終候選的 LOCO balanced accuracy **不得低於** S\*，否則不採用。
4. 若沒有任何候選通過，第三輪結論為「維持 S\*」。

## 只做診斷、不參與選擇

- **LLM 記憶檢查**：在 train 上比較 zero-shot 準確率：(a) 只給 tags；(b) tags + title。
  (b) 明顯高於 (a) 代表可能有記憶或 title 語意，兩者無法完全區分，因此 title 版本**永不**作為特徵。
- e-means 與 k-means 在本資料上的 k-means loss 比較。
- 各候選單獨的 LOCO 結果。

## 最終報告（只跑一次）

- 最終方案（train only）→ valid、test、bootstrap 95% CI；McNemar 對 v1 及對 S\*。
- 若最終方案 ≠ S\*，再以 train+valid 重訓 → test。
