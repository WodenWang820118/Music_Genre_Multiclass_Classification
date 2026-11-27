# 音樂曲風多類別分類：方法比較研究報告

> 狀態：定稿，2026-11-27。主路線（第 1–4 輪、第 3 輪 b）、轉導路線與錯誤分析皆已完成；超參數調整依使用者指示留到最後收尾（尚未進行）。

本報告要回答：舊模型為什麼卡在 test 約 52%？新方法進步了多少？為什麼？（簡答見 §12）
所有數字都取自 repo 內的檔案，數字或表格後以括號標註來源檔；「工作紀錄」表示只在當時的分析輸出中出現、未另存成檔案的數字。
名詞：**OOF** = 交叉驗證的 out-of-fold 預測；**v1** = `train.py` 的堆疊模型；**S\*** = 第 2 輪選中的堆疊模型；**pt** = 百分點。

---

## 1. 摘要

- **舊模型的瓶頸主要是分布偏移與單模態，而不是程式錯誤。** train／valid／test 三個 split 彼此可以被分類器區分（audio+meta adversarial AUC 0.806–0.851）；scaler bug、150 詞截斷、stop-words、title 特徵的影響都小且方向不一致（`outputs/run_log.txt`、`outputs/explore_results.json`）。
- **音訊＋歌詞融合是唯一穩定的增益。** 同一個 MLP，單模態 test 0.436–0.449，融合後 0.526–0.547（`outputs/run_log.txt`）。
- **新方法在 train CV 上有小幅進步，但在 held-out 上不顯著。** S\* 的巢狀 CV balanced accuracy 0.7248（對照 S 為 0.7180）；test 0.5327，與 v1 的 0.5467 相比 McNemar p = 0.3616；以 train+valid 重訓後 test 0.5561（`outputs/explore_results.json`）。舊最佳 52% 落在 v1 的 test 95% CI [0.500, 0.593] 之內（`outputs/run_log.txt`）。
- **多加資料的幫助有限。** 學習曲線在同分布 hold-out 上約 0.69 趨平；CV 約 0.72 與 test 0.53–0.56 的落差主要反映 split 之間的偏移（`outputs/explore_results.json`）。
- **最終方案**：C4 = S\* + Qwen3-Embedding（qemb）+ 端到端 MoE-MLP（M5）。train CV 0.7293（S 為 0.7180）；test 0.5514（CI [0.5047, 0.5981]），train+valid 重訓 0.5584（CI [0.5117, 0.6051]）。與 v1、C3 的 McNemar 皆不顯著（p = 0.87、0.51）（`outputs/explore4_results_Sstar+qemb.json`）。
- **未採用**：LLM zero-shot（4B、9B）、分群特徵、分群專家與閘控 stacker、所有轉導調整（EM 先驗校正、重要性加權、self-training）都沒有通過預先登記的規則。
- **錯誤分析**：落差的 17 pt 幾乎全部在類別先驗以外；「越像 train 越錯」與 jazz → classic rock 的大量誤判，指向標籤條件偏移（P(y|x)）（§9b）。依信心只回答最有把握的 50%，test 準確率 0.76。

---

## 2. 問題與資料

- **任務**：8 類曲風（classic pop and rock、dance and electronica、folk、jazz and blues、metal、pop、punk、soul and reggae）；隨機猜測為 12.5%（`README.md`）。
- **資料量**：train 7678 首（`basic_analysis.ipynb`）、valid 450 首（`data/valid_labels.csv`）、test 428 首（`outputs/run_log.txt`）。
- **特徵**：148 維預先抽取的音訊向量 `vect_1…vect_148`；meta：loudness、tempo、duration、key、mode、time_signature；歌名 `title`；歌詞詞袋 `tags`（`train.py`）。v1 的特徵維度：num=171、raw=154、tags 詞彙 4760、title 字元 n-gram 8000（`outputs/run_log.txt`）。
- **`tags` 的性質**：去重、Porter stemming 後的歌詞詞，依全域詞彙索引排序；是**詞袋**，不是句子，沒有語序可用（`train.py` 的 `split_tags` 註解；stemmer 種類：工作紀錄）。
- **多語言**：pop 有 46%、punk 有 16% 的歌是西班牙語歌詞（第 1 輪資料檢查的工作紀錄，未另存成輸出檔）。
- **類別分布**：train 類別不平衡；valid、test 較接近平衡，但兩者的分布不同。test 每類 36–73 首（`outputs/run_log.txt` 的 support 欄）。因此 CV 選擇一律用 balanced accuracy（`train.py`）。

**三個 split 互相偏移**（adversarial validation：訓練分類器區分兩個 split，AUC 0.5 = 無法區分）：

| 比較 | audio+meta AUC（XGBoost） | tags AUC（LR） |
|---|---|---|
| train vs valid | 0.806 | 0.690 |
| train vs test | 0.826 | 0.695 |
| valid vs test | 0.851 | 0.726 |

（`outputs/run_log.txt`）KS 檢定：train vs test 有 76/151 個數值欄在 p<0.001 下分布不同（`outputs/run_log.txt`）。
重點：valid↔test 的 AUC 最高，**valid 不是 test 的好代理**；任何在 valid 上調出來的分數，都會高估 test。

---

## 3. 評估方法與防止事後諸葛的規則

### 3.1 規則

1. **預先登記**：每一輪執行前先寫下候選、比較方式與門檻（第 2 輪：`docs/preregistration.md`，2026-11-26 13:40；第 3 輪：`docs/preregistration_round3.md`，2026-11-26 15:35；第 4 輪：`docs/preregistration_round4.md`，2026-11-27 10:10）。
2. **只用 train 選擇**：5×5 repeated stratified CV（5 個 repeat × 5 fold）。選擇指標 = LR stacker 在 train OOF 機率上做巢狀 CV 的 balanced accuracy，取 5 個 repeat 的平均。valid／test 不參與任何訓練、調參、挑選或 early stopping（`docs/preregistration.md`）。
3. **採用門檻**：候選必須「平均較高」**且**「5 個 repeat 中至少 4 個較高」，否則保留較簡單的方案（`explore.py` 的 `beats`）。
4. **valid／test 在每一輪結束時各評分一次**，而且報告所有預先登記的配置（不只選中的那一個）。
5. **不確定性**：test 準確率附 bootstrap 95% CI（10000 次重抽）；與 v1 的配對比較用 McNemar（exact binomial）（`explore.py`）。test n=428 的 95% CI 約 ±4.7 pt（例：v1 的 [0.500, 0.593]，`outputs/run_log.txt`），因此 held-out 上約 ±2 pt 的差異視為雜訊。實例：同樣 4 個基底模型，只換 CV 切分、seed 與 repeat 平均方式，valid 就從 0.6867（v1，`outputs/results_train.json`）變成 0.6622（第 2 輪 S，`outputs/explore_results.json`），約 2.5 pt。
6. **第 3 輪新增分布偏移關卡（LOCO-CV）**：以 k-means（k=10，音訊+meta）把 train 分群，以群為單位做 GroupKFold(5)；最終候選的 LOCO 分數不得低於 S\*（`docs/preregistration_round3.md`）。
7. **主路線明確排除**：使用 valid／test **特徵**的 domain adaptation（即使無標籤），以及任何外部曲風標籤（`docs/preregistration.md`）。這類方法另列為轉導路線（§9）。

注意：CV 選擇指標是 balanced accuracy；held-out 報告 accuracy（才能與 README 比較）。兩者不能直接相減。

### 3.2 揭露清單：到目前為止看過的 test 資訊

test 已經**不是**「完全沒看過」的資料。下表列出至今所有看過的 test 資訊；本報告的規則只能保證「選擇本身」只由 train 決定。

| # | 來源 | 看過的 test 資訊 |
|---|---|---|
| 1 | 舊 notebooks／`README.md` | 9 組特徵組合的 test 準確率（42%–52%）；舊流程在 valid 上調參後反覆報告 test |
| 2 | 資料檢查 | test 各類別數量（第 2 輪登記時已揭露，`docs/preregistration.md`） |
| 3 | v1 `train.py` | 6 個輸出（text_lr、xgb_audio、mlp_all、xgb_stack、final、avg_mlp_xgbstack）的 test acc／macro-F1／logloss；final 的 test confusion matrix、各類 precision／recall／F1 與 support（`outputs/results_train.json`、`outputs/run_log.txt`）；逐首 test 預測 `outputs/test_predictions_train.csv` |
| 4 | Python 版本比較 | v1 在 Python 3.13／3.14 各重跑 2 次的 test 指標與 confusion matrix（與 v1 相同，`outputs/bench_python/`） |
| 5 | ablation [0] | adversarial validation 與 KS 檢定使用了 valid／test 的**特徵**（無標籤）（`outputs/run_log.txt`） |
| 6 | ablation [1]–[3] | scaler 重現（8 seeds）、文字因素、融合（5 seeds 單一與 ensemble）的 test 準確率（`outputs/run_log.txt`） |
| 7 | ablation [3] valid@test-mix | 以 **test 標籤的類別數量**把 valid 的各類 recall 重新加權（`ablation.py` 的 `class_mix_acc`、`outputs/run_log.txt`） |
| 8 | ablation [4] | v1 test 準確率 0.547 的 bootstrap CI [0.500, 0.593]（`outputs/run_log.txt`） |
| 9 | 第 2 輪 stop-word 診斷 | 保留／去除 stop-words 的 test 0.4252／0.4252（`outputs/explore_results.json`） |
| 10 | 第 2 輪學習曲線 | 13 列 × 3 個模型（text_lr、xgb_audio、mlp_fusion）的 test 準確率，例如 frac=1.0 為 0.4276／0.4813／0.5561（`outputs/explore_results.json`） |
| 11 | 第 2 輪 final | 4 個階段 B 配置的 valid／test／test macro-F1，含未選中的 S（test 0.5537，高於選中的 S\* 0.5327）；S\* 的 CI [0.486, 0.5794]；McNemar（只有 v1 答對 18、只有 S\* 答對 12、p = 0.3616）（`outputs/explore_results.json`） |
| 12 | 第 2 輪 train+valid 重訓 | test 0.5561、macro-F1 0.5622、CI [0.5093, 0.6028]（`outputs/explore_results.json`）；逐首 test 預測 `outputs/test_predictions_explore_train_valid.csv` |
| 13 | 第 3 輪 | 5 個登記配置的 valid／test／macro-F1、選定模型的 CI、McNemar、train+valid 重訓 test（`outputs/explore3_results.json`）；LLM、Qwen3 embedding 對 valid／test 特徵（無標籤）計算並快取 |
| 14 | 第 3 輪 b | C3 與 C3+llm9b 的 valid／test、McNemar（`outputs/explore3b_results.json`）；9B 對 valid／test 特徵（無標籤）計算 |
| 15 | 第 4 輪 | C3 與 C4 的 valid／test、CI、McNemar、C4 train+valid 重訓 test（`outputs/explore4_results_Sstar+qemb.json`） |
| 16 | 轉導路線 stage 1 | 以 **valid 標籤**評分各轉導方法（依定稿的登記，valid 是代理目標）（`outputs/transductive_stage1.json`）；test 尚未使用 |
| 17 | 診斷（只用 train） | C3 的 stacker C 敏感度（C=0.005–2.0 → 0.7243–0.7276）；未來若做超參數調整須揭露 |

---

## 4. 舊模型為何卡在約 52%

舊 notebooks 的結果（節錄）：

| 特徵／模型 | valid | test |
|---|---|---|
| lyrics (fasttext) | 50% | 42% |
| lyrics (nbsvm) | 57% | 45% |
| audio (MLP) | 55% | 44% |
| audio (CNN) | 53% | 45% |
| audio (MLP), lyrics (fasttext) | 61% | 51% |
| audio (MLP), lyrics (nbsvm)（舊最佳） | 63% | 52% |

（`README.md`）每一列的 valid 都明顯高於 test。附註：README 對 "audio (MLP), lyrics (fasttext), meta" 給了兩組不同的數字（65%／50% 與 63%／46%），無法從 README 判斷哪一組正確。

### 4.1 逐項檢查（每次只改一個因素，同時看 valid 與 test）

| 舊流程問題 | 對照實驗 | valid | test | 結論 |
|---|---|---|---|---|
| scaler 在 valid、test 上各自 `fit_transform`（`nn_audio_comet.ipynb`、`audio_text_nbsvm_cmet.ipynb`） | 重現舊 audio MLP，8 seeds：各自 fit → 只在 train fit | 0.509 ± 0.025 → 0.491 ± 0.030 | 0.409 ± 0.028 → 0.435 ± 0.029 | 效果小、方向不一致，與 seed 標準差同一量級 |
| fastText／ktrain `maxlen=150` 把詞袋當序列並截斷 | text LR：前 150 詞 vs 全部詞 | 0.567 vs 0.562 | 0.416 vs 0.425 | 可忽略 |
| title 特徵（文字模型） | text LR：tags → tags + title 字元 n-gram | 0.562 → 0.542 | 0.425 → 0.435 | 方向不一致 |
| title 特徵（融合模型） | 融合 MLP 5-seed ensemble：不加 → 加 title | 0.693 → 0.669 | 0.526 → 0.547 | 方向不一致 |
| NLTK 英文 stop-words 去除 | text LR：保留 → 去除（train OOF 0.4764 → 0.4675） | 0.5622 → 0.5844 | 0.4252 → 0.4252 | 無一致效果 |
| 在 valid 上調參（Comet bayes 搜尋）與 early stopping；單一 seed | — | — | — | valid 分數被調得偏樂觀；seed 間標準差 0.025–0.030（上列 scaler 重現） |

（`outputs/run_log.txt`；stop-words 一列：`outputs/explore_results.json`）

### 4.2 單模態 vs 融合（與 `train.py` 相同的 MLP，early stopping 用 train 內 10% 切片）

| 輸入 | 單一 seed valid | 單一 seed test | 5-seed ens valid | 5-seed ens test | valid@test-mix |
|---|---|---|---|---|---|
| audio+meta | 0.531 ± 0.008 | 0.447 ± 0.003 | 0.540 | 0.449 | 0.540 |
| tags | 0.578 ± 0.006 | 0.436 ± 0.009 | 0.584 | 0.449 | 0.539 |
| audio+meta+tags | 0.675 ± 0.013 | 0.530 ± 0.011 | 0.693 | 0.526 | 0.657 |
| audio+meta+tags+title | 0.661 ± 0.012 | 0.541 ± 0.008 | 0.669 | 0.547 | 0.632 |

（`outputs/run_log.txt`）`valid@test-mix` = 把 valid 的各類 recall 依 **test 的類別數量**重新加權；這用到了 test 標籤計數（見 §3.2 #7）。

### 4.3 結論

- 舊的單模態模型（test 42%–45%）受限於**單一模態**：單模態 MLP 的 test 為 0.436–0.449，融合後為 0.526–0.547。
- 舊的融合模型停在約 52%，主因是**分布偏移**：valid↔test AUC 0.851，加上在 valid 上調參，使 valid 分數高估 test。
- 類別比例的差異只能解釋融合模型 valid–test 落差的約 1/4（融合列：valid 0.693 → 0.657，test 0.526；0.669 → 0.632，test 0.547）；audio+meta 單模態重新加權前後相同（0.540）。其餘來自特徵分布（共變量）偏移（`outputs/run_log.txt`）。
- **scaler bug 不是主因**：修正後 valid 下降、test 上升，幅度與 seed 雜訊相當。

---

## 5. 新方法與進步幅度

### 5.1 方法

- **v1（`train.py`）**：所有轉換只在 train 上 fit（音訊+數值 meta 用 QuantileTransformer、類別 meta 用 one-hot、tags TF-IDF、title 字元 2–4-gram TF-IDF）。第一層以 5-fold OOF 訓練 `text_lr`（tags+title 的 LR）、`xgb_audio`（CUDA XGBoost，音訊+meta）、`mlp_all`（PyTorch MLP，全部特徵，每 fold 5 seeds）；第二層 `xgb_stack`（音訊+meta+text_lr OOF）；最後以多項式 LR stacker（C=0.05、class_weight=balanced）合併 4 個模型的 log OOF 機率。
- **S\*（`explore.py`，第 2 輪選中）**：同樣 4 個基底模型（`mlp_F0`、`xgb_stack_F0`，MLP 每 fold 3 seeds），再加 **TabM**（piecewise-linear 數值 embedding；輸入音訊+meta、text 的 SVD-64 與類別 meta）與 **TabPFN v2**（raw 特徵 + text_lr OOF、`balance_probabilities=True`、4 estimators）。5×5 repeated CV；held-out 機率取 25 個 fold 模型的平均；stacker 在 repeat 平均後的 OOF 上訓練。
- **S\* train+valid 重訓**：同一流程以 train+valid 為訓練池，只報 test（valid 已用於訓練）。

### 5.2 主比較

| 方案 | train CV 選擇分數 | valid acc | test acc | test macro-F1 | test 95% CI |
|---|---|---|---|---|---|
| 舊最佳：audio (MLP) + lyrics (NBSVM) | —（在 valid 上調參） | 63% | 52% | — | — |
| v1 final | — | 0.6867 | 0.5467 | 0.5433 | [0.500, 0.593] |
| S\* | 0.7248 | 0.6800 | 0.5327 | 0.5401 | [0.486, 0.5794] |
| S\* train+valid 重訓 | — | —（valid 已用於訓練） | 0.5561 | 0.5622 | [0.5093, 0.6028] |
| C3 = S\*+qemb（第 3 輪） | 0.7264 | 0.6733 | 0.5444 | 0.5503 | [0.4977, 0.5911] |
| C3 train+valid 重訓 | — | — | 0.5537 | — | [0.507, 0.6005] |
| **C4 = C3+M5（第 4 輪）** | **0.7293** | 0.6533 | 0.5514 | — | [0.5047, 0.5981] |
| **C4 train+valid 重訓** | — | — | **0.5584** | 0.5634 | [0.5117, 0.6051] |

（舊最佳：`README.md`；v1：`outputs/results_train.json`、CI 見 `outputs/run_log.txt`；S\* 與重訓：`outputs/explore_results.json`）

第 2 輪階段 B 的 4 個配置（全部在選擇**之後**才各評分一次）：

| 配置 | 5×5 CV 平均 | valid | test | test macro-F1 |
|---|---|---|---|---|
| S（v1 的 4 個基底模型） | 0.7180 | 0.6622 | 0.5537 | 0.5491 |
| S+TabM | 0.7235 | 0.6822 | 0.5374 | 0.5427 |
| S+TabPFN | 0.7185 | 0.6711 | 0.5327 | 0.5318 |
| **S+TabM+TabPFN（= S\*，選中）** | **0.7248** | 0.6800 | 0.5327 | 0.5401 |

（`outputs/explore_log.txt`、`outputs/explore_results.json`）

### 5.3 差異是否顯著

- **S\* vs v1**：只有 v1 答對 18 首、只有 S\* 答對 12 首，McNemar p = 0.3616，**不顯著**（`outputs/explore_results.json`）。
- **v1 vs 舊最佳**：52% 落在 v1 的 test 95% CI [0.500, 0.593] 之內；舊結果沒有 CI，也沒有逐首預測可做配對檢定（`outputs/run_log.txt`、`README.md`）。
- **train+valid 重訓**：第 2 輪未對它做配對檢定；它的 CI 與 v1、S\* 的 CI 重疊（`outputs/explore_results.json`）。
- 4 個階段 B 配置的 test 落在 0.5327–0.5537，差異在 ±2 pt 雜訊範圍內；test 最高的是**未選中**的 S。依規則不能因此改選 S。
- 第 3、4 輪的新方案也一樣：C3 對 v1 p = 1.0、對 S\* p = 0.3018；C4 對 v1 p = 0.8714、對 C3 p = 0.5078（`outputs/explore3_results.json`、`outputs/explore4_results_Sstar+qemb.json`）。
- 結論：新方法的進步**只在 train CV 上看得到**（0.7180 → 0.7293，每一步都通過預先登記的規則）；held-out 上無法與舊最佳或 v1 區分。

---

## 6. 進步的原因

### 6.1 融合是主要來源

v1 內部，單模態基底模型與融合模型的對比：

| 模型 | 輸入 | train OOF bal-acc | valid acc | test acc |
|---|---|---|---|---|
| text_lr | tags + title | 0.4740 | 0.5578 | 0.4369 |
| xgb_audio | 音訊 + meta | 0.6228 | 0.5333 | 0.4626 |
| mlp_all | 全部特徵 | 0.6897 | 0.6756 | 0.5421 |
| xgb_stack | 音訊 + meta + text_lr OOF | 0.6793 | 0.6867 | 0.5467 |
| final（LR stacker） | 4 個模型的 OOF | — | 0.6867 | 0.5467 |

（`outputs/run_log.txt`、`outputs/results_train.json`）融合模型的 test（0.5421–0.5467）高於單模態（0.4369–0.4626），與 §4.2 的受控實驗一致。第 2 輪新增的 TabM 在 CV 上有穩定增益（S → S+TabM：5/5 repeat 較高；單獨 TabM OOF 0.7040），但 held-out 上看不出來（`outputs/explore_log.txt`）。

### 6.2 學習曲線趨平

train 先保留 15% 作為同分布 hold-out，其餘依比例抽樣訓練融合 MLP（early stopping 用抽樣內 10%；每格 3 次重複，frac=1.0 只跑 1 次）：

| train 比例 | n_train | hold-out（同分布） | valid | test |
|---|---|---|---|---|
| 0.10 | 586 | 0.6172 / 0.6163 / 0.6042 | 0.6156 / 0.5778 / 0.6044 | 0.4322 / 0.4509 / 0.493 |
| 0.25 | 1467 | 0.6597 / 0.651 / 0.6589 | 0.6756 / 0.6222 / 0.64 | 0.507 / 0.507 / 0.5491 |
| 0.50 | 2936 | 0.678 / 0.6944 / 0.6736 | 0.6689 / 0.66 / 0.6533 | 0.521 / 0.5187 / 0.5771 |
| 0.75 | 4404 | 0.6944 / 0.6884 / 0.6918 | 0.6578 / 0.6956 / 0.6711 | 0.5748 / 0.5748 / 0.5444 |
| 1.00 | 5873 | 0.6814 | 0.6511 | 0.5561 |

（`outputs/explore_results.json`）hold-out 在 50% 之後約 0.69 趨平；**test 在每個資料量下都低於 hold-out**，所以這個落差不是資料不夠造成的。

### 6.3 CV 約 0.72 對 test 0.53–0.56 的落差主要來自偏移

- 同一個模型、同一份訓練資料（frac=1.0）：同分布 hold-out 0.6814，test 0.5561；唯一的差別是評估資料的分布（`outputs/explore_results.json`）。
- test 與 train 可被區分（audio+meta AUC 0.826）（`outputs/run_log.txt`）。
- 類別比例只解釋融合模型約 1/4 的 valid–test 落差（§4.3）。
- 指標不同（CV 為 stacker 的 balanced accuracy，held-out 為 accuracy），所以 0.72 與 0.53 只能定性比較。
- 文獻：同分布（ID）與分布外（OOD）準確率常呈線性關係（TableShift；`docs/preregistration_round3.md` 的文獻調查），所以 CV 上的小幅進步預期只會以更小的幅度轉移到 test；WhyShift 進一步指出表格資料中 Y|X（標籤條件）偏移最常見（書目見 §13）。§9b 的錯誤分析與此一致。

---

## 7. 探索過但未採用的方法

| 輪次 | 方法 | 結果（train CV 除非另註） | 為什麼不採用 |
|---|---|---|---|
| v1 | `avg_mlp_xgbstack`（mlp_all 與 xgb_stack 平均） | valid 0.7044 / test 0.5491（`outputs/results_train.json`） | 不是事先指定的主模型；因 held-out 較高而改用即屬事後諸葛 |
| 2（診斷） | NLTK 英文 stop-words 去除 | OOF 0.4764 → 0.4675；valid 0.5622 → 0.5844；test 0.4252 → 0.4252（`outputs/explore_results.json`） | 方向不一致；只做診斷 |
| 2 A | F1：文字統計（詞數、英語／西語虛詞比例） | 平均 0.7182 vs F0 0.7180；只在 3/5 repeat 較高（`outputs/explore_results.json`） | 未達 ≥4/5 門檻 |
| 2 A | F2：multilingual-e5-small（tags 的 IDF 加權詞向量 + title 句向量） | 平均 0.7137（`outputs/explore_log.txt`） | 平均低於 F0 |
| 2 A | F3：F1 + F2 | 平均 0.7130（`outputs/explore_log.txt`） | 平均低於 F0 |
| 2 B | TabPFN v2 單獨加入（S+TabPFN） | 平均 0.7185 vs S 0.7180；只在 3/5 repeat 較高（`outputs/explore_results.json`） | 單獨未達門檻；但 S+TabM+TabPFN 對 S 與 S+TabM 都通過（0.7248 vs 0.7235），所以以組合形式進入 S\* |
| 3 | +llm：Qwen3-4B-Instruct-2507（4-bit NF4）只看 tags 的 zero-shot 8 選項 log-prob | 單獨 zero-shot：acc 0.233 / balanced acc 0.224（隨機 0.125）；加入 S\*：5 個 repeat [0.7237, 0.7205, 0.7273, 0.7219, 0.7225]，平均 0.7232 vs S\* 0.7248，只有 1/5 較高 | 未通過 |
| 3（診斷） | LLM 記憶檢查：2000 首 train 歌，tags vs tags+title | 0.2435 → 0.2825（+3.9 pt） | 無法區分記憶與 title 語意；依登記，title 版本永不作為特徵 |
| 3 | **+qemb**：Qwen3-Embedding-0.6B（tags、title 各自編碼，PCA-64） | [0.7247, 0.7229, 0.7308, 0.7264, 0.7272]，平均 0.7264 vs S\* 0.7248（4/5）；LOCO 0.6208 vs 0.6173 | **通過 → C3 = S\*+qemb** |
| 3 | +km：k-means（k=32）群中心距離，音訊+meta | 平均 0.7250（3/5）；train 上 k-means loss 65.44 | 未達 ≥4/5 |
| 3 | +em：FAISS e-means（k=32）群中心距離 | 平均 0.7238；train 上 k-means loss 67.36 | 平均低於 S\* |
| 3b | +llm9b：Qwen3.5-9B（4-bit NF4、只看 tags）zero-shot（對照 C3） | zero-shot acc 0.2576 / bal 0.2554；加入 C3：平均 0.7253 vs 0.7264（2/5）；LOCO 0.6272 vs 0.6208 | 未通過（CV 規則）；但 LOCO 較高，見 §8.1 |
| 3b（診斷） | 9B 記憶檢查（同 2000 首） | 0.267 → 0.308（+4.1 pt；4B 為 +3.9 pt） | title 版本永不作為特徵 |

第 3 輪：`outputs/explore3_results.json`、`outputs/explore3_log.txt`；第 3 輪 b：`outputs/explore3b_results.json`、`outputs/explore3b_select_log.txt`。

**第 3 輪 held-out（選定後評分一次；所有登記配置）**（`outputs/explore3_results.json`）：

| 配置 | valid | test | test macro-F1 |
|---|---|---|---|
| S\* | 0.6800 | 0.5327 | 0.5401 |
| S\*+llm | 0.6778 | 0.5350 | 0.5456 |
| **S\*+qemb（選定）** | 0.6733 | 0.5444 | 0.5503 |
| S\*+km | 0.6756 | 0.5444 | 0.5496 |
| S\*+em | 0.6778 | 0.5397 | 0.5470 |

S\*+qemb：test CI [0.4977, 0.5911]；McNemar 對 v1 p = 1.0（19 / 18）、對 S\* p = 0.3018（5 / 10）；train+valid 重訓 test 0.5537（CI [0.507, 0.6005]）。未通過 CV 的 +km 在 test 上與 +qemb 同分，再次說明 held-out 差異在雜訊範圍內。

---

## 8. 第 3 輪 b（Qwen3.5-9B）與第 4 輪（分群／Mixture of Experts）

### 8.1 第 3 輪 b：Qwen3.5-9B

- 動機：4B 模型只看 tags 的 zero-shot 只有 acc 0.233（§7），較大的模型可能較好。
- 預先登記：`docs/preregistration_round3b.md`（含修訂 1、2）。同一 prompt、只看 tags；只載入文字 decoder、lm_head 只保留 8 個選項字母列（數學上等價）、embedding 留在 CPU；GPU 權重 3.63 GiB，全部 10,556 個 prompt 38 分鐘。為了避開 Windows 上 safetensors mmap 的 commit 限制，改為逐 tensor 讀取，前 4 層量化權重與標準路徑逐位元相同。
- 結果：zero-shot 比 4B 高約 3 pt（bal-acc 0.255 vs 0.224），但加入 C3 後 5×5 CV 平均 0.7253 vs 0.7264（2/5），**未通過**；第 3 輪 b 結論維持 C3。
- held-out（登記的兩個配置各一次）：C3 valid 0.6733 / test 0.5444；C3+llm9b valid 0.6667 / test 0.5350；McNemar（C3+llm9b 對 C3）p = 0.3438（`outputs/explore3b_results.json`）。
- 值得記錄的診斷：LOCO（模擬分布偏移）上 C3+llm9b 為 0.6272、C3 為 0.6208。LLM 的知識不受訓練分布限制，可能較耐偏移；但依規則候選必須先通過 CV，這只作為未來假說（需新登記）。

### 8.2 第 4 輪：分群／Mixture of Experts

- 動機（train 上的分群診斷）：k-means 群與曲風的 NMI ≤ 0.23、以 multilingual-e5 embedding 分群只有 0.02（第 2 輪工作紀錄）；第 4 輪的路由群（k=3）與曲風 NMI 0.190（`outputs/explore4_cpu_results_Sstar+qemb.json` D3）。也就是說，資料中的群結構大多不是曲風。
- 預先登記：`docs/preregistration_round4.md`（2026-11-27 10:10）。對照組為第 3 輪選定的模型（C3）；路由為每折內只用訓練列 fit 的 k-means（k=3，音訊+meta）。
  候選：M1 每群一個 XGBoost 取代全域 xgb_stack（須同時贏過 C3 與同一程式的 k=1 版本）、M2 全域＋局部專家並存、M3 依群閘控的 stacker、M4 feature-weighted linear stacking（依歌詞長度與語言）、M5 端到端 MoE-MLP（GPU）；門檻同前（平均較高且 ≥4/5 repeat），再加 LOCO 關卡。
- **CPU 階段結果（暫定，對照組 = S\*；只用 train 5×5 CV，未看任何 held-out）**（`outputs/explore4_cpu_results_Sstar.json`、`outputs/explore4_cpu_Sstar_log.txt`）：

  | 候選 | 5 個 repeat | 平均 | 判定 |
  |---|---|---|---|
  | S\*（對照） | 0.7235 / 0.7214 / 0.7324 / 0.7221 / 0.7249 | 0.7248 | — |
  | M1-k1（對照：同一程式、k=1、CPU、內部 early stopping） | 0.7236 / 0.7250 / 0.7294 / 0.7230 / 0.7251 | 0.7252 | 只做對照 |
  | M2-k1（對照：S\* + CPU 全域複本） | 0.7233 / 0.7215 / 0.7288 / 0.7211 / 0.7248 | 0.7239 | 只做對照 |
  | M1 每群一個 XGBoost（取代） | 0.7253 / 0.7216 / 0.7284 / 0.7228 / 0.7284 | 0.7253 | 未通過：對 S\* 4/5，但對 M1-k1 只有 2/5 |
  | M2 全域＋局部專家 | 0.7260 / 0.7200 / 0.7317 / 0.7215 / 0.7269 | 0.7252 | 未通過：對 M2-k1 4/5，但對 S\* 只有 2/5 |
  | M3 分群閘控 stacker | 0.7175 / 0.7145 / 0.7235 / 0.7176 / 0.7245 | 0.7195 | 未通過（5/5 較低） |
  | M4 feature-weighted stacker | 0.7145 / 0.7125 / 0.7201 / 0.7133 / 0.7173 | 0.7156 | 未通過（5/5 較低） |

  - 專家本身較弱：k=3 專家的單模型 OOF balanced accuracy 0.657–0.664，全域版約 0.679–0.682；某些折的某一群只有 3–6 首 jazz（D3）。
  - 模型專長確實隨輸入而變（D1）：西語歌詞的 606 首中，text_lr 降到 0.250、依賴文字的 mlp／TabM／TabPFN 約 0.44–0.46，只看音訊的 xgb_audio 最好（0.594）；其他歌曲則是 TabM 最好（0.671）。
    但讓 stacker 依群或依歌詞統計改變權重（M3、M4）在 OOF 上 5/5 變差：閘控學到的差異大多不能推廣（M3 各群偏差係數範數約為共享係數的 0.84 倍，D4）。
  - 路由群與曲風的 NMI 0.190；群 1 以 metal／punk 為主（D3）。
- **正式結果（對照組 C3 = S\*+qemb；上表為 C3 確定前以 S\* 為對照的暫定結果）**（`outputs/explore4_cpu_results_Sstar+qemb.json`、`outputs/explore4_gpu_results_Sstar+qemb.json`）：

  | 候選 | 5×5 CV 平均 | 判定 |
  |---|---|---|
  | C3（對照） | 0.7264 | — |
  | M1-k1／M2-k1（對照） | 0.7264／0.7261 | 只做對照 |
  | M1 每群一個 XGBoost | 0.7264 | 未通過（對 C3、M1-k1 皆 3/5） |
  | M2 全域＋局部專家 | 0.7263 | 未通過 |
  | M3 分群閘控 stacker | 0.7202 | 未通過（5/5 較低） |
  | M4 feature-weighted stacker | 0.7159 | 未通過（5/5 較低） |
  | **M5 端到端 MoE-MLP（第 7 個基底模型）** | **0.7293**（[0.7268, 0.7262, 0.7337, 0.7282, 0.7317]） | **通過（5/5）；LOCO 0.6216 vs 0.6208 → 選定 C4 = C3+M5** |

- **事後歸因 ablation（修訂 4，看過 M5 結果後登記，不參與選擇）**：M5-K1（同一程式、K=1，即一個同尺寸的普通 MLP 當第 7 個成員）平均 0.7256，**低於 C3**；M5 對 M5-K1 為 5/5（`outputs/explore4_ablation_m5k1_Sstar+qemb.json`）。
  → 增益不是「多一個神經網路成員」造成的。剩下的混淆：M5 有 4 個專家，參數約為 M5-K1 的 4 倍，尚未分開「依輸入閘控」與「4 個子網路的 ensemble／容量」（可用 K=4、均分閘控的對照分開，需另行登記）。
- **held-out（一次）**（`outputs/explore4_results_Sstar+qemb.json`）：C3 valid 0.6733 / test 0.5444；**C4 valid 0.6533 / test 0.5514**（CI [0.5047, 0.5981]）；McNemar 對 v1 p = 0.8714（18 / 20）、對 C3 p = 0.5078（3 / 6）；
  train+valid 重訓 **test 0.5584**（macro-F1 0.5634，CI [0.5117, 0.6051]）。

---

## 9. 轉導路線（與主路線分開報告）

- 定義：可以使用**目標 split（valid 或 test）的無標籤特徵**，但不使用其標籤。
- 第 2 輪登記已把這類方法排除在主路線之外（`docs/preregistration.md`），所以轉導結果**不與主路線混在同一張表**，也不用來改寫主路線的結論。
- 動機：三個 split 之間的強烈共變量偏移（AUC 0.806–0.851，§2）。
- 預先登記：`docs/preregistration_transductive.md`（§5.16 定稿 2026-11-27 12:54；T0 = S\*+qemb）。基底模型全部改為「訓練列內部 early stopping」的乾淨版本（stage 0），避免 LOCO 的留出群標籤經由 early stopping 影響模型；valid／test 每首歌只用一個 fold 模型（與來源端結構一致），因此 T0 的數字與主路線 C3（25 個模型平均）分開報告。
- 選擇：LOCO（模擬偏移；主要）+ valid（代理目標）；指標為目標 accuracy；採用條件 = LOCO 平均較高且 ≥4/5 fold，且 valid 不低於 T0。
- **stage 1／2 結果**（`outputs/transductive_stage1.json`、`outputs/transductive_stage2.json`）：

  | 方法 | LOCO acc 平均 | valid acc | 判定 |
  |---|---|---|---|
  | T0 不調整 | 0.6282 | 0.6778 | — |
  | T1 EM 先驗校正（BCTS） | 0.5596 | 0.6667 | ✗ |
  | T2s domain classifier 加權 stacker | 0.6167 | 0.6733 | ✗ |
  | T3s 分群比例加權 stacker | 0.6227 | 0.6822 | ✗（valid 略高、LOCO 較低） |
  | T1+T3s | 0.6020 | 0.6733 | ✗ |
  | T5 self-training（CBST 20%，1 回合） | 0.6126（2/5） | **0.6933** | ✗（valid +1.6 pt，但 LOCO 變差） |

  LOCO 各 fold 的 domain AUC 0.87–0.99，T2s 權重的有效樣本數只剩 112–663：偏移強到重要性加權退化。T5 在一種偏移（valid）有幫助、在另一種（LOCO）有害。
- **test（只計分一次）**（`outputs/transductive_final.json`）：**T0 0.5280**（CI [0.4813, 0.5748]，選定）；T1 0.5187（McNemar 對 T0 p = 0.5716）、T2s 0.5467（p = 0.1516）、T3s 0.5397、T1+T3s 0.5397；T4（探索性，不可選）valid 0.6733 / test 0.5374。
  test 最高的 T2s 在 LOCO 已被淘汰且差異不顯著，依規則不改選。
- **結論：在本資料上，只用無標籤目標特徵的轉導調整，沒有可靠地縮小偏移造成的落差。**

---

## 9b. 錯誤分析（解釋用，不做選擇）

預先登記：`docs/preregistration_analysis.md`（15:25 登記；修訂 1–3）。對象：主路線最終模型 C4 的 train-only 逐首預測（重現 valid 0.6533 / test 0.5514）。結果：`outputs/analysis_errors.json`、`outputs/analysis_errors_summary.md`。
第一次執行在組裝結果時因變數作用域錯誤中止；修正後重跑，AUC 與 ρ／p 逐字相同（修訂 3）。

- **H1（主要假說：越像 train 越容易答對）不成立，方向相反**：valid ρ = −0.1792、test ρ = −0.2268（單尾 p 皆 1.0000）。依登記措辭：**錯誤無法由相似度解釋**。
  t(x) 五分位的 test 準確率由最不像 train 的 0.7326 降到最像 train 的 0.4471（valid 0.7889 → 0.5444）；控制信心後，z(rank t) 係數 test −0.3048 [−0.5497, −0.0709]。
- **類別先驗幾乎不能解釋落差（A3）**：同分布 OOF 準確率 0.7309，依 test 類別比例重新加權後預期 0.7228，實際 0.5514 → 先驗部分 −0.8 pt、先驗以外 −17.1 pt（valid：+1.2 / −9.0 pt）。
- **錯誤集中在特定類別的「換標籤」（A1、A5）**：jazz 的 recall 由 train OOF 0.7525 降到 test 0.2500，test 的 jazz 有 47% 被判成 classic pop and rock（train OOF 只有 6%）；classic pop and rock 0.5905 → 0.2969，folk → classic 的誤判占 test folk 的 32%；pop 在 test 為 1.0000。
  若 jazz 回到 train OOF 的 recall，test 準確率上限 +4.2 pt。
- **模型知道自己沒把握（risk–coverage）**：依信心保留 30%／50% 的 test 歌曲，準確率 0.876／0.762（全部 0.551）；AURC 0.228（oracle 0.121）。依 t(x) 排序則沒有這種效果。
- **解讀（看過結果才提出，非登記結論，需另行驗證）**：結果最符合「標籤條件偏移」（P(y|x) 在 train 與 test 之間不同；例如 test 的 jazz 在特徵上像 train 的 classic rock），而不是「test 落在 train 沒涵蓋的區域」。
  這同時說明：模型端改進為何帶不到 test、假設 P(y|x) 不變的轉導方法為何全部失敗、以及為何「越像 train 越錯」。混淆因素：「像 train」也可能代表落在曲風重疊的密集區域（較難分），兩者需另外設計分析才能分開。

## 10. 限制與未來方向

**限制**

- test 已被看過多次（§3.2），只能當作「已受污染」的最終確認，不是未見過的資料。
- test n=428，95% CI 約 ±4.7 pt；小於約 2 pt 的進步無法在 held-out 上偵測。
- valid 與 test 彼此偏移（AUC 0.851），兩者都不能代表對方；train CV 也只能代表 train 的分布。
- 選擇指標（balanced accuracy）與報告指標（accuracy）不同。
- 音訊向量是預先抽取的，抽取方式不明（`README.md`）；tags 是 stemmed 詞袋，序列模型沒有語序可用。
- 部分歌詞是西班牙語；多語言 embedding（F2）沒有帶來增益。
- LLM 特徵的記憶效應無法完全排除（§7）。
- ablation 的 JSON 輸出因序列化錯誤沒有寫出，結果只存在 `outputs/run_log.txt`；現行 `ablation.py` 已修正，但未重跑（GPU 時間優先給後續各輪）。
- 主路線的 LOCO 關卡沿用第 3 輪登記的實作：基底模型以留出群做 early stopping，LOCO 分數偏樂觀（對照組與候選對稱；第 4 輪修訂 3）。轉導路線已改用內部 early stopping 的乾淨版本。
- M5 的增益已排除「多一個 MLP 成員」的解釋，但未分開「依輸入閘控」與「4 個子網路的容量」（§8.2）。
- 只有一個資料集（衍生自 Million Song Dataset，`README.md`）。

**未來方向**

- 超參數調整（stacker C、神經網路成員）：使用者指定為最後收尾，另行預先登記；須揭露已看過的 stacker C 敏感度（§3.2 第 17 項）。
- 區分「標籤條件偏移」與「曲風重疊的密集區域較難分」（§9b），並驗證 Qwen3.5-9B 在 LOCO 上的優勢（§8.1）。
- 若要可信地比較方法，需要一份新的、未看過的有標籤 test split（目前沒有；現有 test 已被看過多次）。

---

## 11. 重現方式

- 環境：uv；Python 3.14（`pyproject.toml` 的 `requires-python = ">=3.14,<3.15"`，PyTorch 用 cu130 wheel）；GPU：NVIDIA GeForce RTX 4060 Laptop GPU（`outputs/run_log.txt`）。
- 資料：`data/{train,valid,test}_{features,labels}.csv`（已納入 repo）。
- 依序執行（後面的步驟會讀前面的輸出）：

```
uv sync --group explore
uv run train.py                       # v1 → outputs/results_train.json、test_predictions_train.csv
uv run ablation.py                    # 需要 test_predictions_train.csv（bootstrap CI）
uv run --group explore explore.py     # 第 2 輪；快取在 outputs/cache/explore，中斷後可續跑
uv run --group explore explore3.py    # 第 3 輪；沿用第 2 輪快取的 S* OOF
HF_HUB_OFFLINE=1 uv run --group explore explore3b.py smoke|features|select|final [--control-groups qemb]   # 第 3 輪 b
CUDA_VISIBLE_DEVICES=-1 uv run --group explore python explore4.py cpu --control-groups qemb            # 第 4 輪 CPU 階段
uv run --group explore python explore4.py gpu|ablate_m5k1|final --control-groups qemb                 # 第 4 輪 GPU 階段／ablation／held-out
uv run --group explore python transductive.py stage0 && CUDA_VISIBLE_DEVICES=-1 uv run --group explore python transductive.py stage1
uv run --group explore python transductive.py stage2 && CUDA_VISIBLE_DEVICES=-1 uv run --group explore python transductive.py final
CUDA_VISIBLE_DEVICES=-1 uv run --group explore python -B analysis_errors.py reproduce|run                 # 錯誤分析
```

每個 held-out 步驟都有「已開始」標記，只能執行一次。GPU 排程與運作規則見 `docs/roadmap.md`。

- 執行時間（RTX 4060 Laptop）：第 2 輪全程約 153.4 分鐘（`outputs/explore_log.txt`）；第 3 輪 LLM 特徵約 20 分鐘、續跑（qemb／km／em、LOCO、held-out、重訓）48 分鐘（`outputs/explore3_log.txt`）；
  第 3 輪 b 的 9B 特徵 38 分鐘（`outputs/explore3b_features_log.txt`）；第 4 輪 CPU 階段 56 分鐘、GPU 階段 16 分鐘；轉導 stage 0 約 28 分鐘、stage 2 約 23 分鐘；錯誤分析 1.5 分鐘（CPU）。
- Python 3.13 vs 3.14：4 次重跑的評估指標完全相同；同一版本兩次重跑之間的訓練時間差異比版本之間更大（例：mlp_all 在 3.13 為 87.02 s／80.8 s，在 3.14 為 72.16 s／105.49 s），所以沒有可測量的差異（`outputs/bench_python/`）。

---

## 12. 對原始問題的回答

**Q1：舊模型為什麼卡在 test 約 52%？**
主因是**分布偏移**，不是程式錯誤。train／valid／test 三者可被分類器區分（AUC 0.81–0.85），而舊流程在 valid 上調參與 early stopping，使 valid 分數（63%）高估 test（52%）。
scaler、截斷、stop-words、title 的影響都小且方向不一致；單模態本身也是限制（單模態 test 約 45%，融合 53–55%）（§4）。

**Q2：新方法進步多少？**
- 同分布（train 5×5 CV）：0.7180 → **0.7293**，每一步都通過預先登記的規則（§5、§8）。
- held-out：test 由舊最佳 52% 到 C4 的 **0.5514**（train+valid 重訓 **0.5584**），名目 +3.5 pt；但 test n=428 的 95% CI 約 ±4.7 pt，所有新方案之間的 McNemar 皆不顯著，舊模型也沒有逐首預測可做配對檢定 → **在 test 上是不顯著的進步**。

**Q3：為什麼進步帶不到 test？**
- CV 約 0.73 與 test 約 0.55 的 17 pt 落差中，類別比例只占約 −0.8 pt，其餘都在類別先驗以外（§9b A3）。
- 「越像 train 的 test 歌曲越容易錯」、test 的 jazz 有 47% 被判成 classic rock（train OOF 6%）：最符合**標籤條件偏移（P(y|x) 不同）**的解釋（看過結果後提出，需另行驗證）。
- 這也說明：模型端的改進（更多模型、LLM、embedding、MoE）只改善同分布表現；假設 P(y|x) 不變的轉導方法（先驗校正、重要性加權、self-training）全部沒有通過（§9）。
- 實用面：依模型信心只回答最有把握的 50%，test 準確率 0.76（§9b）。

## 13. 參考文獻（本研究實際查證過的來源）

- TableShift：Gardner et al., 2023, https://arxiv.org/abs/2312.07577
- WhyShift：Liu et al., 2023, https://arxiv.org/abs/2307.05284
- TabArena：https://arxiv.org/abs/2506.16791
- (GG) MoE vs. MLP on Tabular Data：Chernov, 2025, https://arxiv.org/abs/2502.03608
- Cluster-then-predict 基準：Hambauer et al., HICSS 2025, https://scholarspace.manoa.hawaii.edu/items/6cd8108a-4767-451d-a6f3-f115c8c5a40f
- Feature-Weighted Linear Stacking：Sill et al., 2009, https://arxiv.org/abs/0911.0460
- Bayesian hierarchical stacking：Yao et al., https://arxiv.org/abs/2101.08954
- EM 先驗校正：Saerens et al., 2002；BCTS 校準：Alexandari et al., 2020, https://arxiv.org/abs/1901.06852
- CBST self-training：Zou et al., ECCV 2018；漸進偏移理論：Kumar et al., 2020, https://arxiv.org/abs/2002.11361
- SMOTE 與強分類器：Elor & Averbuch-Elor, 2022, https://arxiv.org/abs/2201.08528（批評：https://arxiv.org/abs/2402.03819）
- FAISS e-means：Meta FAIR, https://arxiv.org/abs/2611.09501
- 其餘轉導路線文獻見 `docs/preregistration_transductive.md` §5.11。
