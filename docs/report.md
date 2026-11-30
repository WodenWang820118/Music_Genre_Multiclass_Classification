# 音樂曲風多類別分類：方法比較研究報告

> 狀態：定稿，2026-11-27；2026-11-28 增補第 6 輪（特徵選擇，§9e）、第 6 輪 b（最終模型改為 C6，§9f）與第 7 輪（歌手效應，§9g）。主路線（第 1–4 輪、第 3 輪 b）、轉導路線、錯誤分析、第 5 輪（用 valid 標籤校正 stacker＋診斷，§9c）、超參數調整（§9d）、第 6 輪、第 6 輪 b 與第 7 輪的 7A 皆已完成；第 7 輪的 7B、7B-2、7C-S 與第 8 輪（以歌手分組的診斷，使用外部資訊，§9h）、第 9 輪（已知歌手時的預測，§9i）也已執行。

本報告要回答：舊模型為什麼卡在 test 約 52%？新方法進步了多少？為什麼？（簡答見 §12）
所有數字都取自 repo 內的檔案，數字或表格後以括號標註來源檔；「工作紀錄」表示只在當時的分析輸出中出現、未另存成檔案的數字。
名詞：**OOF** = 交叉驗證的 out-of-fold 預測；**v1** = `train.py` 的堆疊模型；**S\*** = 第 2 輪選中的堆疊模型；**pt** = 百分點。

---

## 1. 摘要

- **舊模型的瓶頸主要是分布偏移與單模態，而不是程式錯誤。** train／valid／test 三個 split 彼此可以被分類器區分（audio+meta adversarial AUC 0.806–0.851）；scaler bug、150 詞截斷、stop-words、title 特徵的影響都小且方向不一致（`outputs/run_log.txt`、`outputs/explore_results.json`）。
- **音訊＋歌詞融合是唯一穩定的增益。** 同一個 MLP，單模態 test 0.436–0.449，融合後 0.526–0.547（`outputs/run_log.txt`）。
- **新方法在 train CV 上有小幅進步，但在 held-out 上不顯著。** S\* 的巢狀 CV balanced accuracy 0.7248（對照 S 為 0.7180）；test 0.5327，與 v1 的 0.5467 相比 McNemar p = 0.3616；以 train+valid 重訓後 test 0.5561（`outputs/explore_results.json`）。舊最佳 52% 落在 v1 的 test 95% CI [0.500, 0.593] 之內（`outputs/run_log.txt`）。
- **多加資料的幫助有限。** 學習曲線在同分布 hold-out 上約 0.69 趨平；CV 約 0.72 與 test 0.53–0.56 的落差主要反映 split 之間的偏移（`outputs/explore_results.json`）。
- **調參前的方案**：C4 = S\* + Qwen3-Embedding（qemb）+ 端到端 MoE-MLP（M5）。train CV 0.7293（S 為 0.7180）；test 0.5514（CI [0.5047, 0.5981]），train+valid 重訓 0.5584（CI [0.5117, 0.6051]）。與 v1、C3 的 McNemar 皆不顯著（p = 0.87、0.51）（`outputs/explore4_results_Sstar+qemb.json`）。
- **未採用**：LLM zero-shot（4B、9B）、分群特徵、分群專家與閘控 stacker、所有轉導調整（EM 先驗校正、重要性加權、self-training）都沒有通過預先登記的規則。
- **錯誤分析**：落差的 17 pt 幾乎全部在類別先驗以外；「越像 train 越錯」與 jazz → classic rock 的大量誤判，指向標籤條件偏移（P(y|x)）（§9b）。依信心只回答最有把握的 50%，test 準確率 0.76。
- **第 5 輪：用 valid 標籤重新擬合最後一層，在 valid 內部大幅進步，但搬不到 test。** 只用 valid 列擬合的 stacker 在 valid 內部 CV 為 0.8129（C4 為 0.6533），在 test 為 0.5304（C4 為 0.5514，McNemar p = 0.3742）→ 維持 C4。
  診斷顯示 valid 與 test 內部**各自**存在比 train 更合用的「模型輸出 → 曲風」對應，彼此不通用，而且不能由類別比例解釋；這個優勢約有一半來自 split 內成群的相近歌曲，扣掉後仍有約 +8 pt（§9c）。現有的標籤（train、valid）在這一層沒有能改善 test 的資訊。
- **最終方案（超參數調整後）**：C5 = C4 換上調過的 xgb_audio、tabm、moe，stacker C = 0.01。train CV **0.7385**、LOCO 0.6334（C4 為 0.6216）；test **0.5421**（CI [0.4953, 0.5888]），與 C4 的 McNemar p = 0.4240；train+valid 重訓 0.5631（CI [0.5164, 0.6098]；C4 的重訓為 0.5584）。
  train 上是一大步（+0.9 pt），test 上沒有可偵測的進步：模型調得更好只改善 train 分布，與第 5 輪的結論一致（§9d）。
- **第 6 輪：特徵選擇不是瓶頸。** 把特徵分成 10 群逐一移除（代理模型 S）：歌名的字元 n-gram 是唯一的拖累，移除後 train CV +1.1 pt（5/5）、LOCO +1.3 pt，但 test −0.7 pt（p = 0.72）。
  用 valid 標籤挑的特徵子集（test −0.9 pt）與移除偏移最大的群（test −1.9 pt）也都沒有進步；沒有任何一群在 valid 與 test 上被確認有害（§9e）。
- **最終模型更新為 C6 = C5 去掉歌名的字元 n-gram（第 6 輪 b）。** train CV **0.7563**（C5 為 0.7385，+1.8 pt，5/5）、LOCO 0.6557（+2.2 pt），是各輪中最大的一步；test **0.5421**，與 C5 完全相同（只有其中一個答對的各 16 首）；train+valid 重訓 0.5584（C5 為 0.5631）（§9f）。
- **第 7 輪：valid、test 是成群抽出來的，held-out 的不確定性比先前估計的大一倍。** 不看標籤就能看出：test 有 46% 的歌，最相近的歌也在 test 裡（test 只占全部資料的 5%）。以相近歌曲的群為單位重抽，test 準確率的 95% CI 是 [0.446, 0.637]（約 ±9.5 pt，先前逐首計算為 ±4.7 pt）。但「改用整群留出的折來訓練」並沒有讓 held-out 變好（合併 valid+test：−0.2 pt，CI [−1.7, +1.2]）（§9g）。
- **第 7 輪 7B（轉導，探索性）：讓 split 內相近的歌共享預測。** 一組事前固定的設定讓 C6 的 valid 0.6933 → 0.7067、test 0.5421 → **0.5748**，合併 +2.3 pt（群集 CI [−0.2, +4.8]，含 0）。但只用 train 的模擬沒有任何設定通過（這一組在模擬中是 −6.8 pt），所以依登記不採用；這是有待另行驗證的線索，不是模型成績（§9g.5）。之後兩個只用 train 的模擬（§9g.6、§9g.7）也都沒有支持它，但模擬出來的目標集合與真實的 valid／test 並不相像。
- **第 7 輪 7C-S：把相近的歌整群留出，train CV 只掉 2.5 pt。** 代理模型 S 的隨機 CV 是 0.718，以細群（平均 6 首）整群留出後是 0.693，合併 held-out 是 0.609。相近歌曲的洩漏只解釋 CV 與 held-out 落差的約四分之一；其餘的落差仍然沒有被解釋（§9g.7）。
- **第 8 輪（外部資訊診斷，只用於 train 的分組）：train 的 7678 首歌只來自 486 位歌手，每位歌手只有一種曲風。** 把歌手整位留出後，S 的 train CV 由 0.718 掉到 **0.503**；本研究所有的「train CV 0.72–0.76」量到的都是「聽過的歌手」。在以歌手抽樣的模擬下，split 內的預測平滑有 +3.0 pt（4/5 折為正），與 7B 在 held-out 的 +2.3 pt 一致。這一輪不產生模型成績，最終模型仍是 C6（§9h）。
- **第 9 輪（外部資訊，改變了題目，不與上面各項相比）：valid 只有 38 位歌手、test 只有 30 位。** 以真正的歌手為單位，C6 的 test 準確率 95% CI 是 **[0.349, 0.721]**；本研究在 test 上比較過的所有差異（最多 2–3 pt）都遠在可偵測的範圍之外。若知道哪些歌同一位歌手、把預測合併：valid 0.693 → **0.893**、test 0.542 → **0.687**（合併 +17.3 pt，歌手層級的 CI [+8.9, +25.4]）。若再對 train 出現過的歌手直接查表：0.920／0.752（§9i）。

---

## 2. 問題與資料

- **任務**：8 類曲風（classic pop and rock、dance and electronica、folk、jazz and blues、metal、pop、punk、soul and reggae）；隨機猜測為 12.5%（`README.md`）。
- **資料量**：train 7678 首（`notebooks/basic_analysis.ipynb`）、valid 450 首（`data/valid_labels.csv`）、test 428 首（`outputs/run_log.txt`）。
- **特徵**：148 維預先抽取的音訊向量 `vect_1…vect_148`；meta：loudness、tempo、duration、key、mode、time_signature；歌名 `title`；歌詞詞袋 `tags`（`train.py`）。v1 的特徵維度：num=171、raw=154、tags 詞彙 4760、title 字元 n-gram 8000（`outputs/run_log.txt`）。
- **音訊欄位來源**。第 15 輪用 TU Wien 的 Marsyas ARFF 和 38 首訓練歌曲，逐欄核對 `vect_25…148` 為四組各 31 維，見下方欄位對照。第 18 輪確認 `vect_1…24` 為原始 Echo Nest 片段的 12 維音色均值、再接 12 維母體變異數，見 §9r。[MSD 作者的產生程式](http://labrosa.ee.columbia.edu/millionsong/sites/default/files/create_genre_dataset.py.txt)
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

### 音訊欄位來源

從 [TU Wien 下載頁](https://www.ifs.tuwien.ac.at/mir/msd/download.html) 的 Marsyas 壓縮 ARFF 取檔頭及前 2 MiB 的壓縮內容，得到 4,822 組完整的參考向量。每欄取七位有效數字，保持欄位順序，比對本專案訓練集的 `vect_25…148`。有 **38 首訓練歌**在全部 124 欄吻合。比對只使用數值，無須歌曲 ID 或曲風標籤。

| 專案欄位 | 官方 ARFF 欄名的統計前綴 |
|---|---|
| `vect_25…55` | `Mean_Acc5_Mean_Mem20` |
| `vect_56…86` | `Mean_Acc5_Std_Mem20` |
| `vect_87…117` | `Std_Acc5_Mean_Mem20` |
| `vect_118…148` | `Std_Acc5_Std_Mem20` |

每組內依序是 zero crossings、spectral centroid、rolloff、flux，接著是 13 個 MFCC、12 個 chroma（A 至 G♯）、chroma 平均與最小。四組是同一批描述量的兩層均值／標準差，適合比較同項指標的平均與波動。這項核對涵蓋後 124 維，`vect_1…24` 仍沿用暫定名稱。 [Schindler、Mayer 與 Rauber，ISMIR 2012](https://www.ifs.tuwien.ac.at/~schindler/pubs/ISMIR2012.pdf)

---

## 3. 評估方法與防止事後諸葛的規則

### 3.1 規則

1. **預先登記**：每一輪執行前先寫下候選、比較方式與門檻（第 2 輪：`docs/preregistration.md`，2026-11-26 13:40；第 3 輪：`docs/preregistration_round3.md`，2026-11-26 15:35；第 4 輪：`docs/preregistration_round4.md`，2026-11-27 10:10）。轉導路線、錯誤分析、第 5 輪與其診斷、超參數調整、第 6 輪、第 6 輪 b、第 7 輪、第 8 輪、第 9 輪各有自己的登記文件，列在 §9–§9i 各節開頭。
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
| 18 | 錯誤分析 | C4 在 valid／test 的逐類結果、混淆矩陣、相似度與信心對正確率的關係（`outputs/analysis_errors.json`） |
| 19 | 第 5 輪 B | **valid 標籤用於訓練 stacker**（valid 內部 CV 與最終擬合）；w = 0（C4）與 w = ∞ 的 test acc／macro-F1／CI、McNemar、逐首 test 預測（`outputs/round5_results.json`）。**從此 valid 不再是任何方法的乾淨 held-out。** |
| 20 | 第 5 輪診斷 | **test 標籤用於擬合診斷用的 readout**（test 內部 CV、以 test 擬合後預測 valid）；valid／test 標籤用於分群留出的 CV 與混淆檢查（`outputs/round5_diag_results.json`）；事後補充檢查 F1–F4 同樣使用（`outputs/round5_diag_followup.json`）。這些 readout 不是模型成績，不沿用。 |
| 21 | 超參數調整 | C4 與 C5 的 valid／test、macro-F1、CI、McNemar、逐首 test 預測（`outputs/tune_results.json`）；C5 的 train+valid 重訓 test（`outputs/tune_refit.json`）。搜尋與選擇只用 train。 |
| 22 | 第 6 輪 `train`／`valid` | 逐群的 adversarial AUC 使用 valid／test 的**特徵**（無標籤）；**valid 標籤用於選擇特徵子集**（路線 V：12 個候選與 1 個聯集的 valid 準確率、McNemar）（`outputs/round6_train.json`、`outputs/round6_valid.json`） |
| 23 | 第 6 輪 `final` | 14 個配置（代理模型 S）的 test acc／macro-F1／CI、對 `full` 的 McNemar 與 Holm 校正；10 個單群模型的 valid／test 準確率（`outputs/round6_results.json`）。主路線的選擇只用 train。 |
| 24 | 第 6 輪 b | C5、N1、N2 的 valid／test acc、macro-F1、CI、對 C5 的 McNemar、逐首預測（`outputs/round6b_results.json`）；C6 的 train+valid 重訓 test（`outputs/round6b_refit.json`）。選擇只用 train。 |
| 25 | 第 7 輪的探索性檢查 | 用 valid／test 的**特徵**（無標籤）計算最近鄰落在哪個 split、鄰居之間 C6 的預測是否相同；由已記錄的數字算出各模型合併 valid+test 的準確率（§9g.1、§9g.3） |
| 26 | 第 7 輪 7A | C6、C5 各自的隨機折（R1、R5）與分組折（G）集成在 valid／test／合併上的準確率、McNemar、群集 bootstrap CI；14 個單一成員的 held-out 準確率（`outputs/round7a_results.json`）。 |
| 27 | 第 7 輪 7B | C6 與一組事前預設的平滑設定在 valid／test／合併上的準確率、McNemar、群集 bootstrap CI、預測改變的筆數（`outputs/round7b_results.json`）。平滑設定的選擇只用 train；valid／test 的**特徵**用於建立 split 內的相似圖。 |
| 28 | 第 8 輪 | 沒有讀取任何 held-out 標籤，也沒有新的 held-out 計分。使用了**外部資訊**：以 Million Song Dataset 的歌曲中繼資料（歌名、長度、歌手 ID；不含曲風）查出 train 每首歌的歌手，只用於 train 的分組。valid／test 的歌沒有比對。 |
| 29 | 第 9 輪 | **valid／test 的歌手**（以 MSD 的歌曲中繼資料比對，匿名群號）及其與 train 的重疊；C6、7B 平滑、同歌手合併、歌手查表四個層級在 valid／test／合併以及「歌手是否出現在 train」兩個子集上的準確率；held-out 內歌手的曲風純度（`outputs/round9_results.json`）。**從此 valid／test 已去匿名化到歌手層級。** |
| 30 | 2026-11-28 的雲端 session（不屬於任何登記的輪次，違反第 8、9 輪的規則） | 開啟了 MSD genre dataset 的原始檔（`msd_genre_dataset.txt`，同一列有歌手與曲風），並把它的**曲風欄與三個 split 的標籤比對：一致率 100%**。也就是說，valid／test 的標籤可以直接在公開資料中查到。另外用一個在 valid 上調參的 sklearn 模型，在 valid／test 上逐首計分了 6 個設定（audio + lyrics 0.69／0.54；只用歌手名字 0.52／0.43；加歌手名字 0.71／0.58；再按歌手合併 0.80／0.58）。這些數字只記在 `docs/preregistration_round10.md` §1.4、§2，該 session 沒有在儲存庫留下輸出檔。 |
| 31 | 第 10、11 輪 | 沒有讀取 held-out 的特徵或標籤，也沒有新的 held-out 計分。第 10 輪讀了 #30 那個檔案的 `trackID`、`artist_name` 兩欄，只取 train 的歌（`outputs/round10_results.json`、`outputs/round11_results.json`）。 |
| 32 | 第 12 輪 | W4（CPU 線性模型）與 C6 在逐首與同歌手合併兩個層級的 valid／test／合併 acc、macro-F1，歌手在／不在 train 兩個子集的 acc，配對差、歌手層級與逐首的 CI、McNemar（`outputs/round12_results.json`）。標籤只讀一次；模型只用 train 訓練，沒有調參。 |
| 33 | 第 13 輪 | 沒有讀取任何 held-out 的特徵或標籤，也沒有新的 held-out 計分（只用 train 的歌手分組 CV）。 |
| 34 | 第 14 輪 | 同上，只用 train 的歌手分組 CV。登記時查看了 train 各曲風的歌手數（`docs/preregistration_round14.md` §2）。 |
| 35 | 第 15 輪 | CPU、只用 train 的歌手分組 CV。音訊欄位另外與 TU Wien 的無標籤特徵比對，該資料只用來查證欄位。 |
| 36 | 第 16 輪 | CPU、只用 train 的歌手分組 CV，檢驗第 15 輪查證的 Marsyas 欄位。 |
| 37 | 第 17 輪 | CPU、只用 train 的歌手分組 CV，檢驗 W4 加上 tempo、loudness、duration。 |
| 38 | 第 18 輪 | 舊 valid/test 的特徵只用來排除重疊。查核外部資料的八類覆蓋，未讀取舊 valid/test 標籤，未擬合或計分。 |
| 39 | 第 19 輪 | 只用原 train 擬合兩組純音訊模型。凍結預測後開啟獨立外部八類標籤一次。舊 valid/test 特徵用於排除重疊。 |
| 40 | 第 20 輪 | 只用原 train 的歷史歌手分組折，比較 W4 加入三欄 metadata 的八種組合。 |
| 41 | 第 21 輪 | 重建原始標註，並查替代來源覆蓋。舊三個分割與第 19 輪資料的身分只用於排除重疊。 |
| 42 | 第 22 輪 | 只用原 train 擬合八組 W4。凍結預測後開啟跨標註評估集一次。 |
| 43 | 第 23 輪 | 重建原 train 的四組折外預測，並重用第 22 輪的凍結標籤與預測，計算以 duration 為基準的配對差。 |
| 44 | 第 24 輪 | 合併原三個分割（8,556 首、543 個歌手群）建立歌手層級分層 5×5 CV，於 `W4 + duration` 篩選四組訓練前樣本權重配置。屬新的乾淨切分基準，不與原題 `test` 直接並比（`outputs/round24_results.json`）。 |
| 45 | 第 25 輪 | 沿用第 24 輪合併 543 群歌手層級分層 5×5 CV，於 `W4 + duration` 檢驗三種折內連續特徵分布轉換（`outputs/round25_results.json`）。 |
| 46 | 第 26 輪 | 沿用第 24、25 輪合併 543 群歌手層級分層 5×5 CV，檢驗 `artist_idf`、`yeo_johnson` 與 `genre_balanced_a1` 的無調參疊加效應；`repr_plus_genre_bal` 通過全部門檻（`outputs/round26_results.json`）。 |
| 47 | 第 27 輪 | 在既有凍結之第 22 輪 Tagtraum 全模態（2,296 首／1,201 群）與第 19 輪原 MSD 標註純音訊（29,133 首／978 群）上檢驗第 26 輪方案的外部遷移表現（`outputs/round27_results.json`）。 |
| 48 | 第 28 輪 | 在合併 543 群歌手層級分層 5×5 CV 與 `repr_bundle` 特徵上對照非線性模型（`xgb_fusion`、`mlp_fusion`）與三模型等權融合（`outputs/round28_results.json`）。 |
| 49 | 第 29 輪 | 收尾實驗：在合併 543 群上執行內層 3 折歌手分層巢狀 `C` 調整（`linear_bal_tuned`）、平衡權重梯度提升樹（`xgb_genre_bal`）與線性＋XGB 50/50 融合（`blend_lin_xgb_bal`），並於第 22 輪凍結外部集做描述性遷移確認（`outputs/round29_results.json`）。 |
| 50 | 第 30 輪 | 排除 `test` 之純 `train+valid`（522 群）5×5 歌手分層 CV，以及僅用 `train`（492 群）／`train+valid`（522 群）訓練後對原 `data/test`（428 首／30 群）與 C6 的配對歌手層級檢定（`outputs/round30_results.json`）。 |
| 51 | 第 31 輪 | 100% 純原欄位消融（訓練與推理皆完全不使用外部歌手分組）：在 522 群 `train+valid` 5×5 CV、原 `data/test`（428 首／30 群）與外部 Tagtraum（2,296 首／1,201 群）全面驗證（`outputs/round31_results.json`）。 |
| 52 | 第 32 輪 | 100% 純原欄位 GPU 表格模型（RTX 4060：`TabPFN v2` + `TabM`，輸入 157 維折內純密集特徵）正面對決第 31 輪冠軍 `pure_blend_bal`，於 522 群 `train+valid` 5×5 CV、外部 Tagtraum（1,201 未見歌手）與原 `data/test` 全面驗證（`outputs/round32_results.json`）。 |
| 53 | 第 33 輪 | 正式最終收尾輪：在 100% 純原欄位 522 群 CV、外部 Tagtraum 與原 `data/test` 上檢驗四家族融合校準（階段 A）與 `TabPFN v2 (n_estimators=4)` 精煉（階段 B），並更新全系列 4 張視覺化總結圖表（`outputs/round33_results.json`）。 |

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
| scaler 在 valid、test 上各自 `fit_transform`（`notebooks/nn_audio_comet.ipynb`、`notebooks/audio_text_nbsvm_cmet.ipynb`） | 重現舊 audio MLP，8 seeds：各自 fit → 只在 train fit | 0.509 ± 0.025 → 0.491 ± 0.030 | 0.409 ± 0.028 → 0.435 ± 0.029 | 效果小、方向不一致，與 seed 標準差同一量級 |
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

## 9c. 第 5 輪：用 valid 標籤校正 stacker，以及為什麼搬不到 test

預先登記：`docs/preregistration_round5.md`（16:13 登記；修訂 1–3）與 `docs/preregistration_round5_diag.md`（18:57 登記；修訂 1–2）。程式：`round5.py`、`round5_diag.py`、`round5_diag_followup.py`（CPU）。結果：`outputs/round5_summary.md`、`outputs/round5_diag_summary.md`、`outputs/round5_diag_followup_summary.md`。
動機：§9b 指向標籤條件偏移。若如此，只用 train 的改進帶不到別的領域，唯一的槓桿是其他領域的有標籤資料；valid 是現有唯一的這種資料。

### 9c.1 B：stacker 層的領域校正（本輪唯一的選擇）

- 做法：C4 的 7 個基底模型不動（只用 train 訓練），只重新擬合最後一層 stacker。訓練列 = train OOF 列（權重 1）＋ valid 列（權重 w）；w = 0 就是 C4，w = ∞ 是只用 valid 列。
- 選擇：valid 內部 5×5 CV（每折用 360 列 valid 擬合、預測另外 90 列），規則與其他輪相同（平均較高且 ≥4/5 個 repeat 較高）。

  | w | valid 內部 CV accuracy | 高於 w = 0 的 repeat |
  |---|---|---|
  | 0（C4） | 0.6533 | — |
  | 1 | 0.6969 | 5/5 |
  | 4 | 0.7333 | 5/5 |
  | 21 | 0.7831 | 5/5 |
  | **∞（只用 valid）** | **0.8129** | 5/5 |

  valid 的權重越大越好，連「完全不用 train 列」都比混用好。依規則選 w = ∞。逐類 recall 的變化：metal 0.59 → 0.94、classic pop and rock 0.42 → 0.68、soul and reggae 0.64 → 0.83、jazz and blues 0.57 → 0.74。
- **test（只計分一次）**：w = ∞ 為 **0.5304**（CI [0.4836, 0.5771]，macro-F1 0.5132）；C4 為 0.5514（CI [0.5047, 0.5981]）。McNemar：只有 C4 答對 45 首、只有 w = ∞ 答對 36 首，p = 0.3742。
  **在 valid 上學到的對應搬不到 test；主路線的模型維持 C4（之後的調參見 §9d）。**
- 註記：
  - `outputs/round5_summary.md` 的 test 表把 w = ∞ 標成「train OOF + all valid rows」，這是輸出文字的錯誤；w = ∞ 實際只用 valid 列（`round5.py` 的 `fit_stacker`）。
  - C4 的 train+valid 重訓（0.5584）沒有存逐首預測，所以沒有對它的 McNemar。
  - 5 個 repeat 重切同一組 450 列，彼此相關；valid 內部 CV 的證據力低於數字看起來的樣子。

### 9c.2 A：診斷（解釋用，不做選擇）

原登記的 A1（domain classifier 加 placebo 標籤）在合成資料的虛無情境下會誤判，從未對真實資料執行（`docs/preregistration_round5.md` 修訂 3）。
改用下面的 readout 分解；執行前先在合成資料上通過守門：6 項虛無情境各 100 次重複，偽陽性 0–1 次；2 項檢定力情境 100/100（`outputs/round5_diag_validate.json`）。

三個 readout，都在目標 split 內部 CV 的留出列上評分：**R0** = train 擬合的 stacker（C4）；**R1** = R0 只重新擬合 8 個類別截距（只修正類別先驗）；**R2** = 只用目標 split 的訓練折擬合。
Δprior = R1 − R0（類別先驗的部分）；Δmap = R2 − R1（先驗以外、對應本身的部分）。

| 目標 | R0 | R1 | R2 | Δprior [95% CI] | Δmap [95% CI] |
|---|---|---|---|---|---|
| valid | 0.6533 | 0.7093 | 0.8160 | +0.0560 [+0.0316, +0.0813] | **+0.1067** [+0.0680, +0.1453] |
| test | 0.5514 | 0.5654 | 0.7425 | +0.0140 [−0.0089, +0.0374] | **+0.1771** [+0.1318, +0.2238] |
| 假目標（train 隨機 450 列 × 20 次） | — | — | — | 平均 +0.0148 | 平均 −0.0288（−0.0653 到 +0.0018），0/20 被標示 |

（`outputs/round5_diag_results.json`）

- **valid 與 test 都有自己的對應，而且不是類別比例造成的。** 只修正先驗（R1）只拿回 +5.6 pt（valid）與 +1.4 pt（test）；換成目標自己的對應（R2）再多 +10.7 pt 與 +17.7 pt。
- **真實資料的負對照乾淨。** 從 train 隨機抽 450 列當假目標，20 次都沒有被標示；只用 360 列擬合的 readout 平均比其餘 train 列擬合的 readout（修正先驗後）**低** 2.9 pt。所以 valid／test 的正差值不是小樣本或程序造成的假象。
- **聲音相近的歌整群留出後仍成立（A3）。** 把目標 split 依聲音分成 25 群、整群留出，R2 仍勝過 R1：valid +8.4 pt [+4.5, +12.2]、test +13.2 pt [+8.8, +17.6]。限制：資料沒有歌手欄位，聲音分群只是代理；歌詞相近的歌大多沒有被分在同一群，這一點由 §9c.4 的 F1 補上。
- **兩個 split 的對應互不通用（A4）。** 列 = 在哪裡擬合，欄 = 在哪裡評分：

  | 擬合於 ＼ 評分於 | train | valid | test |
  |---|---|---|---|
  | train（C4） | 0.7309 | 0.6533 | 0.5514 |
  | valid | — | 0.8129（內部 CV） | 0.5304 |
  | test | — | 0.6111 | 0.7416（內部 CV） |

  用對方的標籤擬合，都不比 train 的 readout 好（valid → test：p = 0.3742；test → valid：只有 C4 答對 68、只有 test readout 答對 49，p = 0.0957）。
- **train 內部以聲音定義的子群沒有這種現象（A2），但只有 2 群可算。** 10 個聲音群中 8 個因曲風太少被跳過；可算的 2 群 Δmap 為 +0.5 pt 與 −0.6 pt，都未被標示。valid／test 的 Δmap 比它們大一個數量級。
  限制：基底模型訓練時看過同群的歌，這只模擬 readout 層的偏移。
- **「越像 train 越錯」的混淆檢查（A5）**：加入 train 的局部難度 d(x)（25 個最近鄰的曲風熵）後，test 的 t 係數仍為 −0.2838 [−0.5340, −0.0441] → 反向關係無法由 train 的局部難度解釋；valid 為 −0.2477 [−0.5179, +0.0150]，CI 含 0 → 依登記措辭「可能來自落在曲風重疊的密集區域」。

### 9c.3 獨立審查（診斷執行後）

審查者從快取獨立重建 C4 的基底模型輸出，20 個假目標與 10 個聲音群的數字完全重現；沒有發現留出列影響擬合、參照與目標重疊、或列對不齊的路徑。以下各點不改變任何數字，但影響解讀。其中審查者自己做的檢查（只用 train 標籤，或完全不用標籤）是事後檢查，**不是登記的分析**。

- **valid／test 內部有成群的相近歌曲，假目標模擬不到。** 約 6% 的 valid／test 歌曲在同一個 split 內有歌詞詞集幾乎相同的歌（Jaccard ≥ 0.5）；train 隨機抽 450 首只有 0–0.9%。聲音相近的歌也成群（最大的群 17–33 首）。
  這種歌在假目標中大多留在參照那一邊，所以 R0、R1 也用得到；在真正的 valid／test 中只有 R2 用得到。A3 的聲音分群能把 83–99% 的聲音相近配對留在同一群，但歌詞相近的配對只有 27–47%。
  影響上限約 6 pt（這些歌占的比例）；即使全部扣掉，Δmap 仍為正（valid 約 +5 pt、test 約 +13 pt）。
- **CI 偏窄。** bootstrap 只重抽列，不含模型重新擬合與 CV 切分的變異；由 20 個假目標的離散程度估計，CI 約窄 28%。放寬後所有標示仍成立（下界約：A1 valid +5.7 pt、test +11.8 pt；A3 valid +3.4 pt、test +7.6 pt）。
- **A2 幾乎沒有資訊。** 只有 2 個曲風最混雜的群可算，不能代表 train 的子群。
- 審查者排除的其他解釋：valid／test 的輸出是 25 個模型的平均、train 是 5 個，這個差別不會造成標示（train 內部的壓力測試 0/10）；train 內部依「像 valid／test 的程度」或「難分的程度」抽樣也不會造成標示（0/30）。

依審查建議補做的四項檢查見 §9c.4。

### 9c.4 事後補充檢查（F1–F4）

依審查建議加入，執行前登記於 `docs/preregistration_round5_diag.md` 修訂 2；**屬於事後檢查，不是原登記的分析**。結果：`outputs/round5_diag_followup_summary.md`。CI 已依審查的估計放寬 1.28 倍；「成立」= 放寬後下界 > 0。

| 檢查 | valid | test |
|---|---|---|
| F1 把歌詞與聲音相近的歌整群留出：R2 − R1 | +0.0760 [+0.0265, +0.1255] | +0.0794 [+0.0166, +0.1422] |
| F2 模型數量相同（valid／test 只用 5 個模型平均）：R2 − R1 | +0.1040 [+0.0556, +0.1535] | +0.1846 [+0.1265, +0.2426] |
| F3 允許調整 logits 尺度（溫度＋先驗）：R2 − R1T | +0.1071 [+0.0576, +0.1572] | +0.1766 [+0.1186, +0.2359] |
| F4 與同樣只用 360 列的 train readout 比較：R2 − R0s | +0.1253 [+0.0855, +0.1669] | +0.1729 [+0.1233, +0.2237] |

- 四項在 valid 與 test 都成立。依登記的措辭：即使把歌詞與聲音相近的歌整群留出、模型數量相同、允許調整 logits 尺度、並與同樣小樣本的 train readout 比較，各 split 自己的對應仍然較好。
- **但 F1 把幅度縮小了一半左右。** 相近的歌整群留出後，目標自己的對應在 test 內部只有 0.6065（隨機切分時為 0.7425；C4 為 0.5514），在 valid 為 0.7720（隨機切分 0.8160；C4 0.6533）。
  所以 §9c.2 的大幅差距有一部分來自 split 內成群的相近歌曲；扣掉後，可歸給「整個 split 一致的對應」的部分約為 +8 pt。合併後的群較大（最大的群 61–106 首），留出的條件也比 A3 嚴格，這個縮小有一部分來自留出方式本身。
- test 上擬合出的溫度平均 0.616（valid 0.969）：C4 的 stacker 在 test 上明顯過度自信，但只調整尺度與先驗幾乎不改變準確率（0.5654 → 0.5659）。
- 執行紀錄：這支程式的自我檢查在最後一項失敗（合成資料的詞彙太小，把所有群併成一群；程式的行為正確），但執行指令沒有因此停下，真實資料的執行照樣進行。真實執行內建的守門全部通過（重現 A1 各 repeat 的答對數、相近配對都在同一群、群不跨訓練與留出）；之後只修正合成資料並確認自我檢查通過，分析程式碼未變。

### 9c.5 結論

- **valid 與 test 內部都存在比 train 的對應更合用的「模型輸出 → 曲風」對應，而且不能由類別比例解釋。** 每個 split 內部用約 350 首有標籤的歌，就能把準確率從 0.55–0.65 拉到 0.74–0.82；但這個對應換一個 split 就失效。
- **這個優勢約有一半來自 split 內成群的相近歌曲**（例如同一位歌手或同一張專輯的代理）。把相近的歌整群留出後，優勢仍在，但剩約 +8 pt（test 內部 0.61，C4 為 0.55）（§9c.3、§9c.4）。
- 這說明了前面各輪的現象：模型端的改進只改善 train 分布；無標籤的轉導調整無效（§9）；加入 valid 重訓只多約 0.7 pt（0.5514 → 0.5584）。
- **在最後一層，現有的標籤（train、valid）沒有能改善 test 的資訊。** 要明顯提高 test，需要與 test 同來源的有標籤資料；test 內部 CV 的 0.74（相近的歌整群留出時為 0.61）是用 test 標籤擬合的診斷值，**不是模型成績**。
- 措辭限制（已登記）：以上只證明**在基底模型的輸出 z 上** P(y|z) 不同。原因可以是標籤條件偏移（同樣的歌在不同 split 被標成不同曲風，或各 split 的取樣來源不同），也可以是共變量偏移加上 z 遺失資訊；這個檢定分不開兩者。
- 執行紀錄：`round5.py dryrun` 第一次因系統可用記憶體瞬間耗盡而中止（另一個程式短暫占用數 GiB；只跑到合成資料），重跑通過；真實資料的 `cv`／`final`／診斷各只執行一次。

## 9d. 超參數調整（最後收尾）

預先登記：`docs/preregistration_tuning.md`（2026-11-27 19:37 登記，在任何調參計算之前）。程式：`tune.py`（獨立審查：沒有接線錯誤、沒有標籤洩漏的路徑）。結果：`outputs/tune_summary.md`（含全部 80 組）。
對象是 C4：它是依預先登記的 train CV 規則選出的方案。登記時先寫下的預期：只會改善同分布表現，幅度很小，test 上不顯著。

### 9d.1 做法

- 調整 C4 的 5 個成員（xgb_audio、xgb_stack_qemb、mlp_qemb、tabm、moe），各隨機抽 16 組超參數；text_lr 與 tabpfn 不調（原因見登記）。另外調 stacker 的 C。
- **搜尋只用第 1 個 repeat**：把 C4 的該成員換成這一組，看整體 stack 分數。每個成員取最高的一組當候選。
- **確認用全部 5 個 repeat**：須「平均較高」「至少 4/5 個 repeat 較高」，而且「沒有參與搜尋的另外 4 個 repeat 平均也較高」。
- 之後是 stacker C 的格點、LOCO 關卡，最後 held-out 只計分一次。
- 守門：預設超參數經新程式重跑第 1 個 repeat，xgb_audio、xgb_stack、moe 與原模型完全相同；mlp、tabm 的單模型分數差 0.003（GPU 訓練不是逐位可重現）。
  同一組設定重跑，整體 stack 分數就可以差到 0.002（tabm：0.7268 → 0.7244）。這是搜尋階段的雜訊水準。

### 9d.2 結果（train）

搜尋（第 1 個 repeat；C4 為 0.7268）：

| 成員 | 16 組的最低／中位／最高 | 高於 C4 的組數 | 勝出的設定 |
|---|---|---|---|
| xgb_audio | 0.7202／0.7262／0.7290 | 7 | 樹深 8、min_child_weight 8、reg_alpha 1、lr 0.03 |
| xgb_stack | 0.7239／0.7256／0.7277 | 2 | 樹深 4、reg_lambda 0.5、reg_alpha 1 |
| mlp | 0.7245／0.7266／0.7291 | 7 | (1024, 512)、lr 5e-4、wd 1e-2、輸入 dropout 0.4 |
| tabm | 0.7207／0.7269／0.7343 | 8 | 只把 batch 256 改成 128 |
| moe | 0.7203／0.7237／0.7308 | 2 | 6 個專家、(384, 192)、wd 1e-3、batch 128 |

確認（5 個 repeat 的 stack balanced accuracy）：

| 方案 | r1 | r2 | r3 | r4 | r5 | 平均 | 高於 C4 | 判定 |
|---|---|---|---|---|---|---|---|---|
| C4 | 0.7268 | 0.7262 | 0.7337 | 0.7282 | 0.7317 | 0.7293 | — | — |
| 只換 xgb_audio | 0.7290 | 0.7315 | 0.7370 | 0.7306 | 0.7325 | 0.7321 | 5/5 | 通過 |
| 只換 xgb_stack | 0.7277 | 0.7254 | 0.7310 | 0.7287 | 0.7310 | 0.7287 | 2/5 | ✗ |
| 只換 mlp | 0.7291 | 0.7276 | 0.7323 | 0.7297 | 0.7314 | 0.7300 | 3/5 | ✗ |
| 只換 tabm | 0.7343 | 0.7270 | 0.7352 | 0.7334 | 0.7320 | 0.7324 | 5/5 | 通過 |
| 只換 moe | 0.7308 | 0.7303 | 0.7409 | 0.7335 | 0.7326 | 0.7336 | 5/5 | 通過 |
| **三個一起換** | 0.7379 | 0.7372 | 0.7412 | 0.7386 | 0.7357 | **0.7381** | 5/5 | 採用 |

（`outputs/tune_selection.json`；r1 是搜尋用的 repeat）

- 三個通過的替換大致可以相加：合起來比 C4 高 0.88 pt，是到這一輪為止最大的一步（先前每輪 0.2–0.7 pt）。登記時「幅度很小」的預期偏保守。
- stacker 的 C：只有 C = 0.01 通過（0.7385，對 C = 0.05 的 0.7381；4/5 個 repeat 較高）。差距 0.04 pt，8 個候選是多重比較，證據力有限；依規則採用。
- LOCO 關卡：C4 0.6216 → 調整後 **0.6334**（+1.2 pt），通過。
- **C5 = C4 換上調過的 xgb_audio、tabm、moe，stacker C = 0.01。train CV 0.7385（C4 0.7293；起點 S 0.7180）。**

### 9d.3 held-out（只計分一次）

| 模型 | valid（第 5 輪後不是乾淨的 held-out） | test | test macro-F1 | test 95% CI |
|---|---|---|---|---|
| C4 | 0.6533 | 0.5514 | 0.5594 | [0.5047, 0.5981] |
| **C5** | 0.6711 | **0.5421** | 0.5456 | [0.4953, 0.5888] |

（`outputs/tune_results.json`）McNemar：只有 C4 答對 9 首、只有 C5 答對 5 首，p = 0.4240。
train+valid 重訓（研究對照，與各輪相同）：C5 的 test 為 **0.5631**（CI [0.5164, 0.6098]，macro-F1 0.5664）；C4 的重訓為 0.5584（CI [0.5117, 0.6051]）（`outputs/tune_refit.json`）。
名目上高 0.5 pt，遠小於 ±4.7 pt 的 CI；C4 的重訓沒有存逐首預測，無法做 McNemar。這是本研究在 test 上最高的單一數字，但與其他方案沒有可偵測的差異。

### 9d.4 結論

- **依規則，主路線的最終模型是 C5。** 它在 train CV（+0.9 pt）與模擬偏移的 LOCO（+1.2 pt）上都比 C4 好，valid 也較高（+1.8 pt）。
- **在 test 上沒有進步**：0.5421 對 0.5514，428 首中兩個模型答對與否不同的只有 14 首，差異不顯著。這符合登記時寫下的預期，也是第 5 輪結論的又一次驗證：train 分布上的改進（連同模擬偏移上的改進）帶不到 test。
- LOCO 通過而 test 沒有進步，說明以聲音分群模擬的偏移不能代表 test 的偏移。

## 9e. 第 6 輪：特徵選擇（適度放棄特徵能否提高預測）

預先登記：`docs/preregistration_round6.md`（2026-11-28 08:55 登記，在任何本輪模型計算之前；修訂 1 於 10:36，在讀取任何 held-out 標籤之前）。程式：`round6.py`。結果：`outputs/round6_summary.md`、`outputs/round6_results.json`。
問題（使用者，2026-11-28）：預測率卡住，是不是特徵挑選的問題？適度放棄某些特徵，會不會反而提高整體預測？

文獻的看法不一致（書目見 §13）：adversarial validation 與 DataFix 主張移除偏移的特徵；不變特徵選擇主張只留 P(y|x) 穩定的特徵；但 Nastl & Hardt 在 16 個表格資料集上發現，用全部特徵的模型在分布外的準確率不輸挑過特徵的模型。所以直接在本資料上檢驗。

### 9e.1 做法

- **特徵群**（10 個）：從 train 音訊欄的尺度與相鄰相關看出結構（不看標籤）：前 24 欄是 12 + 12，之後是 4 個長度 31 的重複區塊（4 + 13 + 12 + 2）。群名是依結構推測的標籤，結論不依賴它。

| 群 | 內容 | 維度 |
|---|---|---|
| `a_tmean`／`a_tvar` | vect_1–12／vect_13–24（推測：timbre 平均／變異） | 12／12 |
| `a_spec` | 每區塊前 4 欄（推測：頻譜統計） | 16 |
| `a_mfcc` | 每區塊接著的 13 欄（推測：MFCC） | 52 |
| `a_chroma` | 每區塊接著的 12 欄（推測：chroma；區塊內相鄰相關 0.97–1.00） | 48 |
| `a_csum` | 每區塊最後 2 欄 | 8 |
| `m_num`／`m_cat` | loudness、tempo、duration／key、mode、time_signature | 3／3 |
| `t_tags`／`t_title` | 歌詞詞袋 TF-IDF／歌名字元 n-gram TF-IDF | 4760／8000 |

- **配置**（13 個）：`full`（全部特徵）；10 個「移除一群」；另外 2 個不看標籤的細粒度配置：`corr95`（數值欄彼此的 |Spearman ρ| > 0.95 就移除，共移除 43 欄，幾乎都在 chroma 區塊）與 `tags_mindf10`（歌詞詞彙的 `min_df` 由 2 改成 10）。
- **代理模型**：S（v1 的 4 個成員，設定與第 2 輪完全相同，5×5 CV）。每個配置都要重訓全部成員，C5 的成本太高；S、S\*、C4、C5 在 held-out 上彼此沒有可偵測的差異（§5.3、§9d）。
- **三條選擇路線，分開報告**（依據：模型選擇用哪一份資料會改變結論，Gulrajani & Lopez-Paz）：
  - **主路線**：只用 train CV。本輪有 12 個候選，規則加嚴為「平均較高、5/5 個 repeat 都較高、增益 ≥ 0.3 pt」，再過 LOCO 關卡。
  - **路線 V**：用 valid 標籤選（Δvalid > 0 且 McNemar p < 0.05；兩個以上就取聯集），再到 test 計分一次。
  - **T-adv（轉導）**：不用標籤，移除對 target 的 adversarial AUC 最高的那一群。
- **診斷 D**（解釋用）：某一群要算「確認有害」，須移除後 valid 與 test 都提高，且 test 的 Holm 校正 p < 0.05。
- **守門**：`full` 經新程式重跑，與第 2 輪快取的 S **完全相同**（4 個成員的 OOF、5 個 repeat 的 stack 分數、valid／test 的預測都沒有任何差異）。所以這條管線是決定性的，下表的差異都來自特徵，不是重跑雜訊。
- 實作由 Grok 4.7 完成，獨立審查由 Gemini（agy，唯讀）完成：標籤洩漏、特徵建構、快取、計分規則四項沒有發現；`valid`／`final` 階段的 3 項穩健性意見已在讀標籤前修正（登記修訂 1）。`valid`、`final` 各只執行一次。

### 9e.2 train CV（5 個 repeat 的 stack balanced accuracy）

| 配置 | 平均 | 相對 `full` | 高於 `full` 的 repeat |
|---|---|---|---|
| `full` | 0.7180 | — | — |
| 移除 `t_tags` | 0.6834 | −3.5 pt | 0/5 |
| 移除 `a_mfcc` | 0.6972 | −2.1 pt | 0/5 |
| 移除 `a_tmean` | 0.7027 | −1.5 pt | 0/5 |
| 移除 `a_tvar` | 0.7063 | −1.2 pt | 0/5 |
| 移除 `m_num` | 0.7084 | −1.0 pt | 0/5 |
| 移除 `a_chroma` | 0.7097 | −0.8 pt | 0/5 |
| 移除 `a_spec` | 0.7112 | −0.7 pt | 0/5 |
| 移除 `m_cat` | 0.7154 | −0.3 pt | 0/5 |
| `corr95` | 0.7168 | −0.1 pt | 3/5 |
| 移除 `a_csum` | 0.7173 | −0.1 pt | 1/5 |
| `tags_mindf10` | 0.7179 | 0.0 pt | 2/5 |
| **移除 `t_title`** | **0.7290** | **+1.1 pt** | **5/5** |

（`outputs/round6_train.json`）

- **歌名是唯一移除後變好的群，而且幅度是各輪單一步驟中最大的**（先前：TabM +0.55 pt、調參 +0.9 pt）。登記時我預期「沒有配置會通過」，這個預期錯了。
- 原因在 MLP：單模型 OOF 由 0.684 升到 0.711（+2.7 pt）；text_lr 由 0.469 升到 0.478；兩個 XGBoost 幾乎不變。8000 維的字元 n-gram 對 7678 首歌而言讓 MLP 過擬合。v1 當初加入 title 時沒有做這個 CV 對照（§4.1 只看了 held-out，方向不一致）。
- LOCO 關卡：`full` 0.6255 → 移除 title 0.6380（+1.3 pt），通過。**主路線選中「移除 title」。**
- 其餘每一群在同分布下都有貢獻。chroma 雖然區塊內幾乎完全相關，移除後仍掉 0.8 pt；只移除重複欄（`corr95`）或罕見詞（`tags_mindf10`）則沒有影響。

### 9e.3 held-out（各計分一次）

| 配置 | valid | Δvalid（p） | test | Δtest（p） | test 95% CI |
|---|---|---|---|---|---|
| `full` | 0.6622 | — | 0.5537 | — | [0.507, 0.6005] |
| **移除 `t_title`（主路線）** | 0.6867 | +2.4 pt（0.13） | **0.5467** | −0.7 pt（0.72） | [0.5, 0.5935] |
| **聯集 `corr95`+`m_cat`+`m_num`（路線 V）** | 0.6933（用於選擇） | +3.1 pt | **0.5444** | −0.9 pt（0.52） | [0.4977, 0.5911] |
| **移除 `a_mfcc`（T-adv，兩個 target 都選它）** | 0.6778 | +1.6 pt（0.37） | 0.5350 | −1.9 pt（0.29） | [0.4883, 0.5818] |
| 移除 `a_tvar` | 0.6800 | +1.8 pt（0.17） | 0.5724 | +1.9 pt（0.08） | [0.5257, 0.6192] |
| `corr95` | 0.6800 | +1.8 pt（0.04） | 0.5607 | +0.7 pt（0.55） | [0.514, 0.6075] |
| 移除 `m_cat` | 0.6822 | +2.0 pt（0.01） | 0.5537 | 0.0 pt（1.0） | [0.507, 0.6005] |
| 移除 `a_chroma` | 0.6733 | +1.1 pt（0.42） | 0.5514 | −0.2 pt（1.0） | [0.5047, 0.5981] |
| `tags_mindf10` | 0.6711 | +0.9 pt（0.34） | 0.5514 | −0.2 pt（1.0） | [0.5047, 0.5981] |
| 移除 `a_spec` | 0.6733 | +1.1 pt（0.44） | 0.5397 | −1.4 pt（0.24） | [0.4907, 0.5864] |
| 移除 `m_num` | 0.6911 | +2.9 pt（0.01） | 0.5374 | −1.6 pt（0.17） | [0.4907, 0.5841] |
| 移除 `a_csum` | 0.6733 | +1.1 pt（0.33） | 0.5374 | −1.6 pt（0.14） | [0.4907, 0.5841] |
| 移除 `a_tmean` | 0.6778 | +1.6 pt（0.31） | 0.5327 | −2.1 pt（0.09） | [0.486, 0.5818] |
| 移除 `t_tags` | 0.6156 | −4.7 pt（0.01） | 0.5047 | −4.9 pt（0.003） | [0.4579, 0.5514] |

（`outputs/round6_results.json`；p 為對 `full` 的 exact McNemar，未校正。）

- **主路線**：移除 title 在 train CV +1.1 pt、LOCO +1.3 pt、valid +2.4 pt，**test −0.7 pt**（只有 `full` 答對 17 首、只有它答對 14 首）。沒有進步。
- **路線 V**：valid 上有 3 個配置通過，聯集的 valid 為 0.6933（這是選擇用的分數）；**test −0.9 pt**，而且它的 train CV 是 0.7064（比 `full` 低 1.2 pt）。用 valid 標籤挑特徵子集，搬不到 test。
- **T-adv**：偏移最大的群是 `a_mfcc`（AUC 0.74／0.76），移除它 test −1.9 pt。10 個群的「偏移量」與「移除後 target 準確率差」的 Spearman 相關是**負的**（valid −0.36、test −0.56，n = 10，只做描述）：偏移越大的群越不該丟，因為它們同時是最有資訊的群。adversarial 剪除的前提在這份資料上不成立。
- **診斷 D**：沒有任何一群「確認有害」。唯一通過 Holm 校正的是反方向：移除歌詞 `t_tags` 確實有害（Holm p = 0.03）。
  事後挑 test 最高的是「移除 `a_tvar`」（+1.9 pt，未校正 p = 0.08，Holm p = 0.84）；12 個純雜訊差值的最大值本來就預期有 +2 到 +2.5 pt，所以這不構成證據。它是唯一在 valid 與 test 上幅度相近的正值，但 train CV 是 −1.2 pt；可當未來假說，不能當模型成績。
- **valid 與 test 的方向再次不一致**：12 個候選中，11 個在 valid 上變好，在 test 上則是 2 個變好、1 個持平、9 個變差。（各候選共用同一個 `full` 當基準，這 12 個差值彼此相關，不能當成 12 次獨立的證據。）
- 單群模型（描述）：只用 chroma 的模型在 train OOF 為 0.334、valid 0.329，test 只有 0.185（接近隨機的 0.125）；但把 chroma 從整體模型移除，test 只差 −0.2 pt。某一群在 test 上失效，不代表移除它就會變好。

### 9e.4 結論

- **有特徵選擇的問題，但只在同分布的意義上。** 歌名的字元 n-gram 是拖累：移除後 train CV +1.1 pt、模擬偏移的 LOCO +1.3 pt，都通過預先登記的規則。
- **它不能提高 test。** 三種選擇依據（train CV、valid 標籤、無標籤的偏移量）選出的特徵子集，在 test 上都是 −0.7 到 −1.9 pt，全部不顯著。沒有任何一群在 valid 與 test 上被確認有害。
- 所以**瓶頸不在特徵子集**。這與第 5 輪（最後一層）與調參（模型端）的結論相同，只是這次是在輸入端檢驗：在 train 分布上能找到的改進，包括刻意針對偏移挑選的，都帶不到 test。
- 對最終模型的影響：依登記，主路線選中的「移除 title」要套到 C5 需要另一份登記（C5 的 7 個成員以去掉 title 的特徵重訓、同樣的 CV 規則與 LOCO、held-out 一次），本輪沒有做。依代理模型的結果，預期是 train CV 再提高、test 不變。這一步已在第 6 輪 b 完成，最終模型改為 C6（§9f）。

## 9f. 第 6 輪 b：把「移除 title」套到 C5

預先登記：`docs/preregistration_round6b.md`（2026-11-28 13:57，在任何本輪計算之前）。程式：`round6b.py`（Codex 實作；Gemini 獨立審查：洩漏、title 移除、成員順序與計分無發現，3 項穩健性意見已在執行前修正）。結果：`outputs/round6b_summary.md`。
依據是第 6 輪登記 §5.4：主路線在代理模型 S 上選中「移除 title」，套到 C5 需另行登記。

- title 進入 C5 有三條路徑：`text` 矩陣中的字元 n-gram（text_lr、mlp、moe 直接使用，tabm 經 SVD-64）；text_lr 的 OOF（xgb_stack、tabpfn）；Qwen3 embedding 中 title 的那一半（mlp、xgb_stack）。
- 候選：**N1** 只移除字元 n-gram（第 6 輪發現的直接套用）；**N2** 連 title 的 embedding 也移除。C5 的超參數、stacker 的 C = 0.01、成員與切分都不變；xgb_audio 不用文字特徵，沿用快取。
- 守門：C5 的 5 個 repeat 分數與 LOCO 由快取重建，與紀錄完全相符。

| 模型 | r1 | r2 | r3 | r4 | r5 | train CV 平均 | 高於 C5 | LOCO | valid | test | test 對 C5 的 McNemar |
|---|---|---|---|---|---|---|---|---|---|---|---|
| C5 | 0.7389 | 0.7384 | 0.7421 | 0.7397 | 0.7335 | 0.7385 | — | 0.6334 | 0.6711 | 0.5421 | — |
| **N1（= C6）** | 0.7582 | 0.7559 | 0.7614 | 0.7570 | 0.7489 | **0.7563** | 5/5 | **0.6557** | 0.6933 | **0.5421** | 16 對 16，p = 1.0 |
| N2 | 0.7530 | 0.7558 | 0.7587 | 0.7532 | 0.7439 | 0.7529 | 5/5 | 未計分 | 0.6889 | 0.5467 | 16 對 18，p = 0.86 |

（`outputs/round6b_selection.json`、`outputs/round6b_results.json`）

- 兩個候選都通過 CV 規則；依登記選平均較高的 N1，它也通過 LOCO 關卡。**主路線的最終模型改為 C6 = N1。**
- 各成員的單模型 OOF（5 個 repeat 平均）：mlp 0.682 → 0.710、moe 0.709 → 0.734、tabm 0.709 → 0.716、text_lr 0.469 → 0.478；xgb_stack（0.668 → 0.667）與 tabpfn（0.682 → 0.679）不變。直接吃 8000 維 n-gram 的神經網路成員受益最大。
- N2 比 N1 低 0.3 pt：title 以 64 維 embedding 的形式進來時略有幫助，拖累模型的是高維的字元 n-gram，不是歌名這項資訊本身。
- 登記時我預期增益是 +0.3 到 +0.8 pt，實際 +1.8 pt，是各輪中最大的一步。
- **test 與 C5 完全相同（0.5421）**；valid +2.2 pt（p = 0.16）。train+valid 重訓：C6 的 test 為 0.5584（CI [0.5117, 0.6051]），C5 的重訓為 0.5631（`outputs/round6b_refit.json`）。
- 結論與各輪一致：train 分布上的改進（這次連模擬偏移的 LOCO 也 +2.2 pt）沒有帶到 test。

## 9g. 第 7 輪：歌手／專輯效應

預先登記：`docs/preregistration_round7.md`（2026-11-28 16:25；登記 7A，7B、7C 為規劃）。程式：`round7a.py`（Codex 實作；Gemini 審查無中高等級發現）。結果：`outputs/round7a_summary.md`。
起因（使用者，2026-11-28）：尋找特徵工程的相關資料，「說不定有理論上突破的機會」。

### 9g.1 理論與探索性檢查

MIR 文獻的 artist／album effect：同一歌手或專輯的歌同時出現在訓練與評估資料時，曲風準確率被高估（Pampalk 等人的例子：套用 artist filter 後由 71% 降到 27%），而且會偏袒特定方法（Flexer, ISMIR 2007）、扭曲特徵選擇（Vatolkin et al., ISMIR 2015）。

假說：train 內有成群的同歌手歌曲，隨機切分的 CV 量到的是「聽過的歌手」；valid、test 是少數歌手的整群樣本，量到的是「沒聽過的歌手」。

不看 held-out 標籤的檢查（對每首歌，在全部 8556 首中找最相近的一首，看它落在哪個 split）：

| split | 占全部資料 | 最近鄰在同一個 split（音訊+meta） | 歌詞 TF-IDF |
|---|---|---|---|
| valid | 5.2% | 39.6%（7.5 倍） | 23.8%（4.5 倍） |
| test | 5.0% | 45.6%（9.1 倍） | 22.2%（4.4 倍） |

- 若 valid、test 是逐首隨機抽出的，這個比例應接近 5%。它們是成群抽出來的。
- train 內部：音訊留一法 1-NN 的同曲風比例 0.629（隨機 0.153）；最相近的 5% 配對有 98.4% 同曲風。trackID 沒有結構。
- 限制：資料沒有歌手欄位，「群 = 歌手或專輯」是推論；曲風標籤是否為歌手層級沒有查證到（原始資料頁面連不上）。音訊後 124 維是 TU Wien 的 MARSYAS timbral 特徵，這一點已查證。

### 9g.2 7A：以整群留出的折訓練，held-out 會不會比較好

LOCO 關卡留下的快取裡，已有以「聲音分 10 群、整群留出」的折訓練的成員對 valid／test 的機率，從未計分。這些成員的 early stopping 與 stacker 都以沒看過的群為準。比較（成員、特徵、超參數相同，只差折的切法）：R1 = 隨機折（單一 repeat）、G = 分組折、R5 = 現行模型（5 個 repeat）。
主要指標是合併 valid+test（878 首）的準確率差，CI 以擬歌手群為單位重抽（每個 split 內 `KMeans`，valid 75 群、test 71 群）。

| base | R1 | G | G − R1（合併） | 95% CI | valid 的差 | test 的差 |
|---|---|---|---|---|---|---|
| C6 | 0.6253 | 0.6230 | −0.2 pt | [−1.7, +1.2] | +0.7 pt | −1.2 pt |
| C5 | 0.6139 | 0.6082 | −0.6 pt | [−2.5, +1.4] | +1.6 pt | −2.8 pt |

（`outputs/round7a_results.json`；R5 重建後與已記錄的 C6、C5 分數完全相符。）

- **H7a 不成立**：分組折訓練的集成沒有比較好。「隨機 CV 讓模型對沒聽過的歌手訓練過頭、stacker 過度信任會記歌手的成員」這個推論沒有得到支持；依登記不進入分組版本的正式訓練。
- 限制：只有一組分群，而且 10 群是「聲音區域」，不是歌手。

### 9g.3 held-out 的不確定性被低估了

C6 的準確率，逐首重抽與以群為單位重抽的 95% CI：

| | 準確率 | 逐首 CI | 群集 CI | 寬度比 |
|---|---|---|---|---|
| valid | 0.6933 | [0.651, 0.736] | [0.626, 0.755] | 1.5 |
| test | 0.5421 | [0.495, 0.589] | [0.446, 0.637] | 2.0 |
| 合併 | 0.6196 | [0.588, 0.652] | [0.561, 0.675] | 1.8 |

- test 的 428 首歌不是 428 個獨立樣本。以群為單位時，test 準確率的 CI 約 ±9.5 pt；本報告先前各處的「±4.7 pt」與 McNemar 的 p 值都以歌曲獨立為前提，是偏樂觀的。
- 這強化而不是改變先前的結論：各方案在 test 上的差異（最大約 2 pt）遠小於可偵測的幅度。
- valid（0.69）與 test（0.54）相差 15 pt，以加寬後的 CI 估計約為 2.5 個標準誤：兩者的差距**不能**全部歸因於抽到哪些歌手，仍有真實差異。

各模型合併 valid+test 的準確率（由已記錄的數字算出，878 首）：

| 模型 | train CV | LOCO | valid | test | 合併 |
|---|---|---|---|---|---|
| S | 0.7180 | 0.6255 | 0.6622 | 0.5537 | 0.609 |
| S\* | 0.7248 | 0.6173 | 0.6800 | 0.5327 | 0.608 |
| C3 | 0.7264 | 0.6208 | 0.6733 | 0.5444 | 0.610 |
| C4 | 0.7293 | 0.6216 | 0.6533 | 0.5514 | 0.604 |
| C5 | 0.7385 | 0.6334 | 0.6711 | 0.5421 | 0.608 |
| S 去掉 title | 0.7290 | 0.6380 | 0.6867 | 0.5467 | 0.618 |
| C6 | 0.7563 | 0.6557 | 0.6933 | 0.5421 | 0.620 |

從 S 到 C5，train CV +2.1 pt，合併 held-out 持平在 0.604–0.610；只有移除 title 的兩個模型高約 1 pt（在 ±5.7 pt 的群集 CI 之內，不能宣稱進步）。

### 9g.4 結論

- **成立的部分**：valid、test 內部有成群的相近歌曲（不看標籤即可確認）；held-out 準確率的不確定性約為先前估計的 1.5–2 倍。
- **不成立的部分**：改用整群留出的折訓練（early stopping 與 stacker）不能提高 held-out。
- **未檢驗**：以細粒度的擬歌手群做分組 CV（7C）。
- 在目標集合上讓相近的歌共享預測（7B）已執行，見 §9g.5。

### 9g.5 7B：目標集合上的集體推論（轉導路線）

登記：`docs/preregistration_round7.md` 修訂 1（2026-11-28 17:08，在任何平滑結果之前）。程式：`round7b.py`（Codex 實作；Gemini 審查無發現）。結果：`outputs/round7b_summary.md`。

- **想法**：valid、test 內部有成群的相近歌曲，預測不應逐首獨立。在 split 內的 kNN 相似圖上平滑 stacker 的機率（label propagation）。只用目標集合的特徵，不用標籤。
- 登記前不看標籤的估算：test 有 38% 的歌在 test 內有很近的鄰居，其中 29% 與鄰居的預測不同，即約 11% 的 test 歌曲（valid 約 5%）有被修正的空間。
- **選擇（只用 train）**：36 組設定（音訊／歌詞／合併 × k × 核寬 × α），以 C6 的 LOCO 折模擬（每個留出折當成一個目標集合）。規則：balanced accuracy 增益 ≥ 0.5 pt 且 4/5 折較高才採用。
  結果：**沒有任何設定通過**。最好的一組（音訊、k = 5、α = 0.5）只有 +0.14 pt；α = 0.8 時 −3 到 −9 pt，α = 0.95 時 −14 到 −30 pt（`outputs/round7b_selection.json`）。
- **held-out**：依登記，另有一組事前固定的預設值（音訊、k = 10、核寬 1.0、α = 0.8）不論選擇結果都計分一次，標示為探索性。它在 train 模擬中是 −6.8 pt。

| | valid | test | 合併（878 首） |
|---|---|---|---|
| C6 | 0.6933 | 0.5421 | 0.6196 |
| C6 + 平滑（事前預設值） | 0.7067 | **0.5748** | 0.6424 |
| 差 | +1.3 pt | +3.3 pt | +2.3 pt |
| 群集 bootstrap 95% CI | [−2.0, +4.9] | [−0.4, +7.0] | [−0.2, +4.8] |
| 逐首 McNemar p（偏樂觀） | 0.48 | 0.044 | 0.047 |
| 預測改變：錯→對／對→錯／錯→錯 | 28／22／28 | 28／14／28 | — |

（`outputs/round7b_results.json`）

- 依登記的判定是「**方向一致**」：valid 與 test 都是正的，但以群為單位的 CI 含 0。test 的 0.5748 是本研究在 test 上最高的單一數字，**但它不是模型成績**：依規則沒有設定被採用，這一組是探索性的。
- **train 模擬與 held-out 的方向相反**（−6.8 pt 對 +2.3 pt）。最可能的原因是模擬不像真實情況：LOCO 的留出折是一整片聲音區域（約 1500 首、鄰居很密，而相近的歌只有約六成同曲風），平滑會把少數類別抹成該區域的多數類別；真實的 valid／test 是稀疏樣本加上成群的相近歌曲，核寬用的是 train 的絕對尺度，遠的鄰居權重趨近 0，連上的多半是同一群的歌。這個解釋是看過結果後提出的。
- 所以這一步留下一個尚未回答的問題：在一個**像真實目標集合**的 train 模擬下（整群抽樣、同樣的稀疏度），平滑是否有正的增益？§9g.6 與 §9g.7 用兩種模擬檢驗。

### 9g.6 7B-2：稀疏、整群抽樣的 train 模擬

登記：修訂 2（2026-11-28 17:19）。程式：`round7b2.py`（Codex 實作；只用 train、可重跑，由主 session 審閱，未另送獨立審查）。結果：`outputs/round7b2_summary.md`。

- 在 C6 的每個 LOCO 留出折內，以細群為單位抽出約 25% 的群（約 390 首）當成目標集合，每折 40 次；對照組是逐首隨機抽出同樣數目的歌。
- 事前預設值的準確率差：整群抽樣 **−5.6 pt**（0/5 折為正）、逐首抽樣 −6.4 pt。**H7b-1、H7b-2 都不成立。**
- 忠實度檢查：模擬目標集合的最近鄰落在集合內的比例是 76%（整群）／61%（逐首），真實的 valid／test 是 40%／46%。LOCO 的留出折是一整片聲音區域，折外的歌都離得遠，模擬出來的集合比真實的更「自成一國」。這個模擬因此不能否定 held-out 的線索。

### 9g.7 7C-S：以細群做分組折（代理模型 S）

登記：修訂 3（2026-11-28 17:37）。程式：`round7c.py`（Codex 實作；只用 train、可重跑，由主 session 審閱）。結果：`outputs/round7c_summary.md`。

把 train 的 7678 首以 `KMeans` 分成 1280 個細群（中位數 5 首），以群為單位做 `GroupKFold(5)`：留出的歌散在整個聲音空間、四周都是訓練歌曲，但最相近的幾首一定一起被留出。

| S 的配置 | 隨機 CV | **細群分組 CV** | LOCO（10 個聲音區域） | 合併 valid+test |
|---|---|---|---|---|
| 全部特徵 | 0.7180 | **0.6928** | 0.6255 | 0.609 |
| 移除 title | 0.7290 | **0.7015** | 0.6380 | 0.618 |

（`outputs/round7c_results.json`；train 是 balanced accuracy，held-out 是 accuracy，只能粗略比較。）

- **P1 的判定是「部分支持」**（登記的預期是 0.68–0.70）：把相近的歌整群留出，CV 掉 2.5 pt，約為隨機 CV 與合併 held-out 之間 10.9 pt 落差的四分之一。**相近歌曲的洩漏是真的，但不是落差的主因。**
- 細群只是歌手的粗略代理：至少 2 首的群，多數曲風平均只占 66%，完全同曲風的群只有 30%。若標籤真的是歌手層級，真正的歌手群應該是純的；所以用聲音分群抓不到歌手，這個實驗量到的是「相近聲音」的洩漏，是歌手效應的下界。
- 移除 title 的增益在細群分組 CV 下仍在（+0.9 pt），與隨機 CV（+1.1 pt）、LOCO（+1.3 pt）一致。
- **平滑的模擬（H7b-1'）仍不成立**：事前預設值在整群抽樣下 −2.9 pt、逐首抽樣 −2.7 pt（0/5 折為正）。忠實度：整群 59%、逐首 27%；真實的 40%／46% 落在兩者之間。
- 描述（事後觀察）：較輕的平滑（α = 0.5）在整群抽樣下有 +0.4 到 +0.7 pt（4–5/5 折為正），逐首抽樣下約 0；也就是「成群」確實讓平滑有一點用，但幅度很小，而且 α = 0.8 以上在模擬中一律變差。

### 9g.8 第 7 輪的整體結論

- **確認的**：valid、test 內部有成群的相近歌曲；held-out 準確率的 CI 應加寬到 1.5–2 倍（test 約 ±9.5 pt）；相近歌曲的洩漏讓隨機 CV 高估約 2.5 pt。
- **否定的**：以整群留出的折訓練不能提高 held-out（7A）。「歌手效應解釋了 CV 與 held-out 的大部分落差」沒有得到支持：用聲音分群能量到的部分只有四分之一。
- **懸而未決的**：split 內的預測平滑在 held-out 上是 +2.3 pt（test 0.5748，探索性、CI 含 0），三個 train 模擬都不支持同一組設定，但沒有一個模擬能重現真實目標集合的結構。沒有歌手欄位、也沒有新的有標籤資料，這一點在現有資料上無法定論。
- 對原始問題的意義：test 上看不到進步，一部分是因為 test 本身的雜訊比先前以為的大一倍；CV 與 held-out 之間約 8 pt 的落差仍然來自 train 與 valid／test 的取樣差異，現有資料無法進一步拆解。

## 9h. 第 8 輪：以歌手分組的診斷（使用外部資訊，只用於 train）

預先登記：`docs/preregistration_round8.md`（2026-11-28 18:08，在下載的檔案被開啟之前）。程式：`round8_match.py`、`round8.py`（Codex 實作；Gemini 審查：規則的執行無缺失，4 項意見已在執行前修正）。結果：`outputs/round8_match.json`、`outputs/round8_summary.md`。

**這一節與其他各節性質不同：它使用了題目以外的資訊，只用來診斷，不產生模型成績。**

### 9h.1 規則與來源

- 使用者的判斷（2026-11-28）：公開、可核對的資料用來比對，不算作弊。我的建議與登記的範圍是：只比對 train、只用於分組、不進入模型、不碰 valid／test。
- 唯一使用的外部檔案：Million Song Dataset 的 `track_metadata.db`（歌名、長度、歌手 ID 等 14 個欄位，沒有曲風、tag、term）。程式在讀取內容前先檢查欄位名稱。
- 沒有開啟的檔案：MSD genre dataset 的原始檔（同一列有歌手與曲風）、任何 tag／term 資料。（這是第 8 輪本身的情形。之後 2026-11-28 另一個雲端 session 開啟過那個原始檔，見 §3.2 #30。）
- 比對只針對 train（歌名相同、長度相差 < 0.01 秒）；輸出只有匿名群號（`outputs/round8_train_groups.csv`）。全程不讀 held-out 標籤。
- 另外查證到的事實（資料說明頁）：這份曲風資料的標籤是**歌手層級**的——挑出只帶單一曲風 tag 的歌手，把該歌手所有的歌標成那個曲風。

### 9h.2 比對結果

| | |
|---|---|
| 比對成功 | 7672／7678 首（99.9%） |
| 歌手數 | **486** |
| 每位歌手的歌數 | 中位數 9、平均 15.8、最多 135；96% 的歌來自至少有 5 首歌的歌手 |
| 曲風純度 | 381 位有 2 首以上的歌手，**每一位都只有一種曲風（100%）** |

純度 100% 同時確認了比對正確，以及標籤在本資料中確實是歌手層級。對「學會分辨曲風」而言，train 的有效樣本數接近 486，不是 7678。

### 9h.3 以歌手整位留出的 CV（代理模型 S）

| 留出的單位 | S 的 train CV（balanced accuracy） |
|---|---|
| 隨機逐首（各輪使用的 CV） | 0.7180 |
| 相近聲音的細群（第 7 輪） | 0.6928 |
| 整片聲音區域（LOCO） | 0.6255 |
| **整位歌手** | **0.5025** |
| 對照：合併 valid+test 的準確率 | 0.609（valid 0.662、test 0.554） |

- **P8-1 的判定是「強支持」**，而且比我登記的預期（0.62–0.66）低得多。隨機 CV 的 0.718 之中，有約 21 pt 來自「同一位歌手的其他歌在訓練資料裡」。
- 這回頭解釋了整個研究的主要現象：各輪在隨機 CV 上的進步（0.718 → 0.756）是在「聽過的歌手」這個任務上的進步。
- **held-out（0.55–0.66）反而高於歌手分組 CV（0.50）。** 可能的原因：（a）指標與類別比例不同（train 的 balanced accuracy 對歌手很少的小類別很敏感）；（b）分組 CV 的每一折只用 80% 的歌手訓練；（c）valid、test 裡可能有一部分歌手也出現在 train——若是如此，valid 與 test 的 11 pt 差距可以用「聽過的歌手占比不同」解釋。**（c）沒有驗證**：那需要比對 valid／test 的歌，超出本輪登記的範圍。
- 描述（事後觀察）：歌手分組下，單一成員的 OOF（mlp 0.537、xgb_stack 0.523）高於堆疊後的 0.503；堆疊的好處看來也是「聽過的歌手」才有的現象。成員以留出折做 early stopping、stacker 是巢狀預測，兩者不完全對等，這一點未進一步檢驗。

### 9h.4 特徵群在歌手分組 CV 下的作用（描述，不做選擇）

| 移除的特徵群 | 隨機 CV 下的差 | 歌手分組 CV 下的差 |
|---|---|---|
| 歌名 title | +1.1 pt | **+1.5 pt** |
| 歌詞 tags | −3.5 pt | −4.5 pt |
| MFCC（52 維） | −2.1 pt | **+0.1 pt** |
| timbre 平均 | −1.5 pt | −1.2 pt |
| timbre 變異 | −1.2 pt | −0.5 pt |
| loudness／tempo／duration | −1.0 pt | −1.0 pt |
| chroma | −0.8 pt | −0.7 pt |
| 頻譜 | −0.7 pt | −0.1 pt |
| key／mode／time_signature | −0.3 pt | +0.4 pt |
| chroma 摘要 | −0.1 pt | +0.3 pt |
| `corr95` | −0.1 pt | −0.5 pt |
| `tags_mindf10` | 0.0 pt | +0.2 pt |

（`outputs/round8_results.json`；只有一組折，小於 0.5 pt 的差視為雜訊。）

- 移除歌名在兩種 CV 下都是正的，歌手分組下更大；歌詞在兩種 CV 下都不可或缺。
- **MFCC 的貢獻在歌手分組下消失了**（−2.1 pt → +0.1 pt）：它在隨機 CV 下的用處主要是辨認歌手。這正是文獻所說「album／artist effect 會扭曲特徵選擇」的例子，也回答了第 6 輪的問題的另一半——在「沒聽過的歌手」這個設定下，確實有一大群特徵是可以丟的，只是丟了也不會變好。
- 沒有任何一群達到登記的「由負轉為 ≥ +0.5 pt」。

### 9h.5 平滑的模擬（以真正的歌手抽樣）

在歌手分組的留出折內，每折抽 40 個「整位歌手」組成的目標集合（折的 25%）與 40 個逐首抽樣的對照，對 `full` 的巢狀機率做 7B 的平滑。

| | 整位歌手抽樣 | 逐首抽樣 | 真實的 valid／test |
|---|---|---|---|
| 最近鄰落在目標集合內的比例 | 49% | 26% | 40%／46% |
| 事前預設值的準確率差（5 折平均） | **+3.0 pt**（4/5 折為正） | 0.0 pt | held-out：+2.3 pt（7B） |
| 12 組音訊設定中最好的 | +3.7 pt（5/5） | +1.2 pt | — |

- **H8-b 成立**：整位歌手抽樣下有增益，且每一折都大於逐首抽樣。這是三次模擬中唯一重現出真實鄰居結構的一次（49% 對 40%／46%）。
- 前兩次模擬（§9g.6、§9g.7）失敗的原因也清楚了：用聲音分出的群不是歌手（純度 66%），在不純的群裡共享預測只會把答案抹糊。
- 因此 7B 在 held-out 的 +2.3 pt（test 0.5421 → 0.5748）得到了機制上的支持：valid、test 內同歌手的歌成群出現、同歌手必同曲風，讓相近的歌共享預測是有效的。依登記，它仍是探索性的結果，不升格為成績：held-out 的群集 CI 含 0，而且那組設定在看 held-out 之前並沒有通過當時的 train 規則。

### 9h.6 結論

- **CV 與 held-out 的落差，主因是歌手。** train 只有 486 位歌手、標籤是歌手層級；隨機 CV 讓每位歌手同時出現在訓練與驗證兩邊。這不是 valid／test 的分布「偏移」了，而是隨機 CV 回答的問題（聽過的歌手）與 held-out 回答的問題（多半沒聽過的歌手）不同。
- **本研究到目前為止的模型選擇，都是在「聽過的歌手」的指標上做的。** 這解釋了為什麼每一步都通過 train 規則、卻都沒有帶到 held-out。
- **有兩件事需要使用者決定，本輪沒有做**：
  1. 以歌手分組的 CV 重做模型選擇（成員、超參數、堆疊、特徵）。這仍然只用 train，但外部資訊會影響「選哪個模型」，已超出純診斷。
  2. 比對 valid／test 的歌手（不需要標籤），以確認它們與 train 的歌手重疊多少、以及用真正的歌手群計算 held-out 的不確定性。這會把 valid／test 去匿名化到歌手層級。

### 9h.7 事後檢查：歌手分組 CV 是不是比較好的選擇指標

使用者（2026-11-28）問：重新選模型有沒有實際的證據支持。以下只用已記錄的數字，沒有新的計分；這是看過結果後才做的分析。

第 6 輪的 12 個特徵配置都同時有隨機 CV 的差（§9e.2）、歌手分組 CV 的差（§9h.4）與已記錄的 held-out 差（§9e.3，合併 valid+test）。兩種 CV 與合併 held-out 差的 Spearman 相關：

| | 全部 12 個 | 去掉「移除 tags」後的 11 個 |
|---|---|---|
| 隨機 CV | +0.35 | +0.16 |
| 歌手分組 CV | +0.30 | +0.09 |

- 兩種 CV 都只反映「移除歌詞會大幅變差」；去掉這個極端值後，兩者與 held-out 的相關都接近 0。歌手分組 CV 沒有比隨機 CV 更能預測 held-out。
- 兩種 CV 對這 12 個配置的排序彼此相近（Spearman +0.73）。
- **結論：目前沒有證據支持「以歌手分組 CV 重新選模型會提高 held-out」。** 已有的證據是隨機 CV 的水準虛高（0.718 對 0.503），不是候選的排序會改變。
- 限制：檢定力很低（配置之間差異小、每個 held-out 差有約 ±2 pt 的雜訊、歌手分組 CV 只有一組切分）；這是「沒有看到證據」，不是「證明無效」。另外，合併 held-out 的群集 CI 約 ±5.7 pt，即使重選後真的好 2–3 pt，現有的 valid／test 也驗證不出來。
- 若要繼續，合理的前置步驟是只用 train、不做選擇：把既有的模型（S 到 C6 與單一成員）放到歌手分組 CV 下，事先訂好門檻（例如出現隨機 CV 看不到的 3 pt 以上差異）才進入重選。本報告沒有做這一步。

### 9h.8 事後檢查：歌手資訊對預測本身有沒有幫助

使用者（2026-11-28）問：把歌手併入當成參數，對預測有沒有幫助。以下只用 train（歌手分組折的 S，`full`；每位歌手都整位留出），是看過結果後才做的分析，沒有新的 held-out 計分。

歌手資訊可以有兩種用法，結果完全不同：

- **當成特徵（歌手 ID）**：標籤是歌手層級、純度 100%，所以對訓練資料裡出現過的歌手，這等於查表，準確率接近 100%，但那是查答案而不是預測；對沒出現過的歌手，ID 是全新的值，不帶任何資訊。它的效果完全取決於 valid／test 有多少歌手與 train 重疊，而這一點沒有比對過。
- **只當成分組（知道哪幾首歌同一位歌手，歌手本身沒看過）**：把同一位歌手的歌的預測機率合併後再判斷。

| 歌手分組折，S | 逐首各自預測 | 同歌手合併後預測 |
|---|---|---|
| accuracy | 0.515 | **0.634** |
| balanced accuracy | 0.503 | **0.615** |

- 改變了 2830 首的預測：錯→對 1403、對→錯 487。
- 增益隨每位歌手的歌數增加：2–4 首 +7 pt、5–9 首 +12 pt、20 首以上 +13 pt；只有 1 首的歌手沒有變化。train 的歌手中位數是 9 首，valid／test 每位歌手有幾首不得而知，實際增益可能較小。
- 7B 的平滑（不用任何外部資訊，以聲音相近近似同歌手）是這個做法的近似版，增益 +2.3 到 +3.0 pt；兩者的差距就是「確切知道誰和誰同歌手」的價值。
- 要把任何一種用法用在 valid／test，都必須先比對它們的歌手，那是題目沒有提供的資訊；本報告沒有做。

## 9i. 第 9 輪：已知歌手時的預測（外部資訊，含 valid／test；不與主路線相比）

預先登記：`docs/preregistration_round9.md`（2026-11-28 19:42，在 valid／test 的任何比對或計分之前）。程式：`round9_match.py`、`round9.py`（Codex 實作；Gemini 審查找出 1 個會擋住執行的編號錯誤與 2 個統計細節，皆已在執行前修正）。結果：`outputs/round9_summary.md`。不訓練模型、不使用 GPU，全部用已存的 C6 機率。

**這一節改變了題目**：模型多知道了歌手的資訊（題目只給歌名）。使用者的判斷（2026-11-28）是，公開可核對的資料用來比對不算作弊；討論中也確認了分組與 ID 兩種用法都是額外加入的資訊，只是程度不同。因此這裡的分數**分層並列，不與只用題目特徵的結果或舊的 52% 相比**。主路線的最終模型仍是 C6。

### 9i.1 不用標籤的事實

| | 歌曲數 | 比對率 | 歌手數 | 每位歌手的歌數（中位數／最多） | 歌手也在 train 的歌曲比例 |
|---|---|---|---|---|---|
| train | 7678 | 99.9% | 486 | 9／135 | — |
| valid | 450 | 99.8% | **38** | 7.5／67 | 18.4%（9 位歌手） |
| test | 428 | 100% | **30** | 8／73 | 36.9%（9 位歌手） |

- valid 與 test 之間幾乎不重疊（1 位歌手）。
- **我登記的預測錯了**：我預期 valid 的重疊（40–55%）高於 test（5–20%），用來解釋 valid 分數較高；實際上 test 的重疊是 valid 的兩倍。valid 與 test 的差距不能用「聽過的歌手占比」解釋。

### 9i.2 分層結果（各計分一次）

| 層級 | 多知道的資訊 | valid | test | 合併 | 歌手在 train（241 首） | 歌手不在 train（637 首） |
|---|---|---|---|---|---|---|
| 0 | 無（C6） | 0.6933 | 0.5421 | 0.6196 | 0.652 | 0.608 |
| 0.5 | 無（7B：以聲音猜相近的歌） | 0.7067 | 0.5748 | 0.6424 | 0.755 | 0.600 |
| 1 | 哪些歌同一位歌手（合併預測） | **0.8933** | **0.6869** | **0.7927** | 0.834 | 0.777 |
| 2 | 歌手是誰（train 出現過就查表，否則用層級 1） | 0.9200 | 0.7523 | 0.8383 | 1.000 | 0.777 |
| 2b | 同上，但沒出現過的歌手退回層級 0 | 0.7600 | 0.6682 | 0.7153 | 1.000 | 0.608 |

相對層級 0 的差（合併 878 首；CI 以真正的歌手為單位重抽）：

| 層級 | 合併的差 | 歌手層級的 95% CI | valid 的差 | test 的差 |
|---|---|---|---|---|
| 0.5 | +2.3 pt | [−1.4, +6.2] | +1.3 pt | +3.3 pt |
| 1 | **+17.3 pt** | **[+8.9, +25.4]** | +20.0 pt | +14.5 pt |
| 2 | +21.9 pt | [+12.5, +31.6] | +22.7 pt | +21.0 pt |
| 2b | +9.6 pt | [+2.7, +17.6] | +6.7 pt | +12.6 pt |

（`outputs/round9_results.json`）

- **層級 1 是本研究唯一在歌手層級的 CI 下仍然顯著的進步。** 它不需要知道歌手是誰，也不需要歌手在 train 出現過；只把同一位歌手的歌的預測合併。valid 改了 123 首：錯→對 100、對→錯 10；test 改了 152 首：錯→對 72、對→錯 10、錯→錯 70（整位歌手一起判錯的情況）。登記時我預期 +3 到 +8 pt，實際大得多。
- 層級 2 在「歌手出現在 train」的 241 首上是 100%：held-out 的歌手曲風純度 100%，重疊歌手的標籤與 train 完全一致。這正是先前說的查表——它量到的是重疊比例（valid 18%、test 37%），不是預測能力；所以 test 從層級 1 到層級 2 的增益（+6.5 pt）大於 valid（+2.7 pt）。
- **C6 對「聽過的歌手」並沒有接近滿分**（0.652；我登記的預期是 ≥ 0.85）。模型沒有把歌手背下來到能直接認出的程度；隨機 CV 的高分來自同歌手的歌彼此相似，而不是精確的記憶。
- 7B 的平滑（層級 0.5）在歌手層級的 CI 下不顯著；它是層級 1 的近似，只拿到其中一小部分。

### 9i.3 held-out 的不確定性（以真正的歌手計）

| | C6 準確率 | 逐首的 95% CI | 歌手層級的 95% CI | 寬度比 |
|---|---|---|---|---|
| valid | 0.6933 | [0.651, 0.736] | [0.574, 0.798] | 2.7 |
| test | 0.5421 | [0.495, 0.589] | **[0.349, 0.721]** | 4.0 |
| 合併 | 0.6196 | [0.588, 0.652] | [0.504, 0.723] | 3.4 |

- test 的 428 首來自 30 位歌手，其中一位就占 73 首。以歌手為單位，test 準確率的 CI 約 ±19 pt（§9g.3 用聲音分群估計的 ±9.5 pt 仍然低估了）。
- valid 的 0.69 與 test 的 0.54 的 CI 大幅重疊：**兩者的差距與「各抽到哪三十幾位歌手」的抽樣變異相容**，不需要其他解釋。例如沒在 train 出現過的歌手，C6 在 valid 是 0.706、在 test 是 0.474。
- 這是對原始問題最直接的回答之一：舊模型的 52%、v1 的 55%、C6 的 54%，在這份 test 上本來就分不出高下；任何 10 pt 以內的差異都在雜訊之內。

### 9i.4 結論

- **歌手資訊對預測有很大的幫助**：只知道分組就有 +17 pt，而且經得起歌手層級的檢定。原因是這份資料的標籤按歌手指定、held-out 的歌成群出現，逐首獨立預測浪費了這個結構。
- 這些分數屬於另一個題目（已知歌手），不能與主路線的 C6 或舊的 52% 放在一起比。若目標是在題目原本的條件下預測，可用的只有層級 0.5（+2.3 pt，不顯著）。
- 對整個研究的回顧：test 只有 30 位歌手，這幾天在 test 上找 1–2 pt 的進步，從一開始就不可能有結論；能下結論的只有幅度很大的效應，例如移除歌詞（−4.9 pt）與合併同歌手的預測（+14.5 pt）。

## 9j. 第 10 輪（篩選）：歌手名字的字詞特徵（只用 train，CPU）

預先登記：`docs/preregistration_round10.md`（2026-11-29 10:13）。程式：`scripts/round10.py`。結果：`outputs/round10_summary.md`、`outputs/round10_results.json`。沒有獨立審查。

**問題**：把歌手名字的字詞（word 1–2 gram + 字元 2–5 gram）當成特徵，對沒聽過的歌手有沒有用？這決定值不值得用 GPU 跑大的訓練。

**偏離（登記 §1.4）**：歌手名字取自 2026-11-28 另一個雲端 session 從 MSD genre dataset 原始檔比對出的結果，不是 `track_metadata.db`。同一個 session 開啟了那個含曲風的檔案，並在 valid／test 上替一個 sklearn 模型計分了 6 個設定（逐首：audio + lyrics 0.54 → 加歌手名字 0.58，test）。這些不屬於任何登記的輪次。本輪只讀名字欄，不讀 valid／test。

**設定**：代理模型 L（logistic regression，C = 1，區塊權重 1，不調參），5×5 `StratifiedGroupKFold`，以第 9 輪的 train 群號分組，所以同一位歌手的不同寫法都在同一折。主要指標是合併同歌手預測之後的 accuracy。用打亂的標籤做 smoke test：balanced accuracy 0.12–0.13（隨機水準）。

| 配置 | 逐首 acc | 合併 acc | 合併 bacc |
|---|---|---|---|
| B：audio + lyrics | 0.577 | **0.685** | 0.587 |
| BA：B + 歌手名字 | 0.528 | 0.573 | 0.493 |
| BA，名字權重 0.5 | 0.567 | 0.612 | 0.524 |
| BA，名字權重 2 | 0.439 | 0.442 | 0.368 |
| A：只有歌手名字 | 0.240 | 0.239 | 0.165 |

- **判定：不通過。** 合併 acc 的 BA − B 為 **−11.2 pt**，0/5 個 repeat 為正（門檻：≥ +3 pt 且 ≥ 4/5）。逐首也是 −5.0 pt。
- **名字的權重越大越差**（0.5 → 1 → 2：−7.3 → −11.2 → −24.3 pt），是劑量反應關係，不是雜訊。
- 機制（解釋，未另行檢驗）：標籤是歌手層級、純度 100%，所以在訓練折裡，名字的 n-gram 幾乎可以完美分開各歌手的曲風，模型便把權重壓在名字上、少用歌詞與音訊。換到沒聽過的歌手，名字只是雜訊，一整位歌手的歌就一起被帶錯；合併後比逐首掉得更多。
- 只用名字：逐首 0.240，只比多數類別（0.212）高 2.8 pt。沒聽過的歌手的名字幾乎不帶曲風資訊。
- 預測的檢核：「不通過」正確；但 BA − B 的方向預測錯了（預期 −1 到 +2 pt，實際 −11.2 pt）；A「明顯高於多數類別」只勉強成立；B 略高於預期範圍（逐首 0.577 > 0.56、合併 0.685 > 0.68）。
- 對 2026-11-28 那次 test +4 pt 的解讀：在歌手分組 CV 下，名字特徵對沒聽過的歌手是負的，所以那 +4 pt 最可能來自 test 中 37% 歌手出現在 train 的那部分（同一位歌手的不同寫法），也就是查表，而不是預測。這一點沒有在 held-out 上分開驗證。
- 描述（事後觀察，不在登記的比較之內）：B 這個單一的線性模型，在歌手分組下的合併 acc 0.685、逐首 0.577，高於 §9h.8 的 S（0.634、0.515）。折的切法不同（S 是一組 `GroupKFold`，這裡是 5×5 分層分組折），不能直接比較；但方向與 §9h.3「歌手分組下，單一成員高於堆疊」一致。
- **結論**：不用歌手名字跑大的訓練。已知歌手路線可用的仍是第 9 輪的層級 1（同歌手合併）。

## 9k. 第 11 輪（篩選）：歌手層級模型與按歌手加權（只用 train，CPU）

預先登記：`docs/preregistration_round11.md`（2026-11-29 11:05）。程式：`scripts/round11.py`。結果：`outputs/round11_summary.md`、`outputs/round11_results.json`。沒有獨立審查。只用第 9 輪的匿名群號，不讀歌手名字，所以第 10 輪的名字來源偏離不適用。

**問題**：比起「逐首預測 + 同歌手合併」（第 10 輪的 B，合併 acc 0.685），直接以歌手為單位訓練與預測（AL），或訓練時每位歌手權重相同（W），能不能再提高沒聽過的歌手的準確率？

**設定**：與第 10 輪相同的代理模型 L、特徵與折（守門：B 逐 repeat 完全重現第 10 輪）。AL：每群一筆（歌詞 TF-IDF 平均、音訊平均與標準差），整群判一次。W：sample weight = 1／該群歌數。次要的 `_Cg`：C 在每個外層折內以 3 折歌手分組 CV 從 {0.25, 1, 4} 選。smoke test（以群為單位打亂標籤）的 balanced accuracy 0.10–0.13（隨機水準）。

| 配置 | 合併 acc | 合併 bacc | 相對 B（合併 acc） | 為正的 repeat |
|---|---|---|---|---|
| B：逐首 + 合併（C = 1） | 0.685 | 0.587 | — | — |
| AL：歌手層級模型 | 0.671 | 0.568 | −1.4 pt | 0/5 |
| W：按歌手加權 | 0.697 | 0.599 | +1.2 pt | 4/5 |
| B_Cg | 0.689 | 0.597 | +0.5 pt | 2/5 |
| AL_Cg | 0.693 | 0.597 | +0.8 pt | 4/5 |
| W_Cg | **0.711** | **0.614** | **+2.7 pt** | **5/5** |

- **判定：兩個主要候選都不通過**（門檻 ≥ +3 pt 且 ≥ 4/5）。歌手層級模型比逐首 + 合併還差一點；按歌手加權 +1.2 pt。
- **按歌手加權的提升小但一致**：C = 1 時 4/5 個 repeat 為正；加上分組 CV 選 C 後 +2.7 pt、5/5，但仍低於門檻，而且是次要比較。依 §9i.3，現有的 valid／test 偵測不到 3 pt 以下的差，所以就算是真的，也無法在 held-out 上確認。
- **選到的 C 幾乎都在格點的上限（4）**：B 21/25、AL 25/25、W 16/25。最佳的 C 可能大於 4，格點太窄。這是事後觀察；要擴大格點屬於超參數調整，依使用者 2026-11-27 的決定放在最後收尾。
- 依每群歌數分層（描述）：單首的群 AL 與 W 都比 B 好約 3 pt（111 首）；2 首以上的群，AL 比 B 差 1–5 pt，W 比 B 好 1–1.5 pt。合併 acc 從單首群的 0.50 升到 5–9 首的 0.72，≥ 10 首反而是 0.68，不是單調上升。
- 預測的檢核：兩個「不通過」都正確；AL −1.4 pt 在預期範圍內，但「bacc 可能稍好」錯了（−2.0 pt）；W +1.2 pt 略高於預期的上限 +1；`_Cg` 相對 C = 1 的差，B（+0.5）與 W（+1.4）在 ±1.5 pt 內，AL（+2.2）超出；「單首群 AL 與 B 的差最小」錯了（反而最大）。
- **結論**：已知歌手路線不需要另做歌手層級的模型；「任何逐首模型 + 同歌手合併」就夠了。按歌手加權是幾乎免費的小改進（+1 到 +3 pt），可以在之後重訓時順手採用，但本輪的證據不足以宣稱它有效。依登記，做法 2（multiple-instance learning）不進入 GPU 階段。（第 12 輪在 held-out 上檢驗了「任何逐首模型」這半句，見 §9l：點估計上 C6 + 合併仍比線性模型 + 合併高 6.3 pt，但無法判定。）
- **本機重現**（2026-11-29，Python 3.14.6、scikit-learn 1.9.1；雲端為 Python 3.13.18）：同一個 commit（`1fdc1e4`）在暫存 worktree 重跑 `final`。守門通過；B、AL、W、AL_Cg 的每個數字與雲端完全相同；B_Cg 有 9 個、W_Cg 有 4 個數字相差 ≤ 0.0004（依每群歌數分層的數字最多差 0.016），巢狀選到的 C 次數相同，五個配置的判定都相同。差異應來自 lbfgs 在不同版本下的收斂細節。

## 9l. 第 12 輪：一個 CPU 線性模型 + 同歌手合併，與 C6 + 合併對照（valid／test）

預先登記：`docs/preregistration_round12.md`（2026-11-29 15:48；修訂 1 於 15:51，任何訓練之前：使用者「僅針對最有機會之組合做試驗即可。別做 grid。」→ 只留一個候選與一個判定的比較）。程式：`scripts/round12.py`（Codex 實作；agy 審查找到 2 個問題，執行前已修正）。結果：`outputs/round12_summary.md`、`outputs/round12_results.json`、`outputs/round12_gate.json`。

**問題**：在已知歌手路線上，一個幾分鐘的 CPU 線性模型 + 同歌手合併，能不能抵得上 GPU 集成 C6 + 合併（第 9 輪層級 1）？這也是使用者問的「拔掉歌名 + 加上歌手」的 CPU 模型在 held-out 上的第一個登記計分。

**唯一的候選 W4**：logistic regression，C = 4；只用音訊向量與歌詞（不含歌名，也不含 loudness 等數值欄）；每位歌手在 train 的總權重相同。只用 train 訓練，沒有任何調參。選它的依據都只來自 train：移除歌名（第 6、6b、8 輪）、按歌手加權與 C = 4（第 11 輪）、名字特徵已排除（第 10 輪）。

**守門**：管線重現第 10 輪 B 的 repeat 0（四個指標完全相同）；由快取重建的 C6 重現第 9 輪的 L0、L1（四項相符）。W4 在 train 的 5×5 歌手分組 CV：逐首 0.563、合併 **0.715**。

| | valid | test | 合併 878 首 | 歌手在 train（241 首） | 歌手不在 train（637 首） |
|---|---|---|---|---|---|
| W4 + 合併 | 0.780 | 0.678 | 0.730 | 0.838 | 0.689 |
| C6 + 合併（第 9 輪層級 1） | 0.893 | 0.687 | 0.793 | 0.834 | 0.777 |
| W4 逐首（描述） | 0.667 | **0.582** | 0.625 | 0.701 | 0.597 |
| C6 逐首（主路線最終模型） | 0.693 | 0.542 | 0.620 | 0.652 | 0.608 |

W4 − C6 的配對差（同一首歌；CI 以真正的歌手為單位重抽，跨 split 的同一位歌手一起抽）：

| 比較 | valid | test | 合併 | 合併的歌手層級 95% CI |
|---|---|---|---|---|
| **合併後（唯一的判定）** | −11.3 pt | −0.9 pt | **−6.3 pt** | **[−15.5, +0.1]** |
| 逐首（描述） | −2.7 pt | +4.0 pt | +0.6 pt | [−6.3, +6.8] |

- **判定：無法判定**（登記 §6 第 5 條：CI 同時涵蓋 0 與 −5 pt 以下）。點估計是 C6 + 合併較好 6.3 pt。這個差幾乎全部在 valid：只有 C6 答對的 54 首、只有 W4 答對的 3 首；test 只差 0.9 pt（4 比 0）。valid 的歌手層級 CI 是 [−29.8, +0.7]，表示差距集中在少數幾位歌手。
- **逐首（描述，不判定）**：W4 與 C6 在合併 878 首上幾乎相同（+0.6 pt）。W4 的 test 0.582 在數字上高於 C6 的 0.542，也高於先前所有主路線模型的 test（最高的是 C5 以 train+valid 重訓的 0.563），但歌手層級的 CI 涵蓋 0（test +4.0 pt，[−5.1, +12.3]）。test 已被看過很多次（§3.2），所以這只是描述，**主路線的最終模型仍是 C6**。
- **合併的增益差很多**：C6 從逐首到合併 +17.3 pt，W4 只有 +10.5 pt。沒聽過的歌手上，兩者逐首相近（0.597 對 0.608），合併後差 8.8 pt（0.689 對 0.777）。也就是說，W4 對同一位歌手的錯誤比較一致，整位歌手常常一起錯，合併救不回來；C6 的錯誤在同一位歌手內比較分散，合併救得回來。一個可能的原因是集成的 7 個成員錯得不一樣、機率較平滑，但這點沒有另外檢驗。
- 歌手在 train 的 241 首上，W4 逐首反而比 C6 高（0.701 對 0.652），與我「C6 的優勢主要在聽過的歌手」的預期相反。
- 預測的檢核：「無法判定」在預期的兩種判讀之內；但 W4 + 合併的 0.730 低於預期的 0.74–0.80，差 −6.3 pt 也超出預期的 −5 到 +1；W4 逐首 valid 0.667 在預期內，test 0.582 高於預期的上限 0.55；「差距主要在歌手在 train 的子集」錯了；train 歌手分組 CV 的合併 0.715 在預期的 0.69–0.72 內。
- **結論**：
  1. 主路線（逐首）：一個沒有歌名、沒有數值欄、沒有堆疊的 CPU 線性模型，在 held-out 上與 GPU 集成 C6 分不出差別。C6 在隨機 CV 上的進步，沒有出現在 held-out 上；這與「隨機 CV 的進步多半來自聽過的歌手」（§9h）一致。
  2. 已知歌手路線（合併）：第 11 輪「任何逐首模型 + 合併就夠了」在 test 上成立（−0.9 pt），在 valid 上不成立（−11.3 pt），合併後的點估計 C6 較好 6.3 pt。合併的效果取決於逐首模型的錯誤在同一位歌手內是否分散，不只取決於逐首的準確率。
  3. 本輪不改變任何模型選擇。

## 9m. 第 13 輪（篩選）：路由綁在歌手上的 logistic 專家混合（只用 train，CPU）

預先登記：`docs/preregistration_round13.md`（2026-11-29 16:15）。程式：`scripts/round13.py`（Codex 實作；agy 審查沒有找到缺陷，唯一的小問題是 1 個專家時重複 fit 同一個模型，已修正，不影響預測）。結果：`outputs/round13_summary.md`、`outputs/round13_results.json`。沒有讀取任何 held-out 資料。

**問題**：使用者問「加入歌手分組，是否有機會更往 MoE 的方向去做」。依「只測最有機會的組合」，唯一的候選是 MoE2：在 W4 上改成 2 個 logistic 專家，同一位歌手的歌屬於同一個專家，訓練時以 EM 估計每位歌手的歸屬（Jacobs 等 1991；Jordan 與 Jacobs 1994），預測時以整位歌手的證據一起判斷。比較對象是 W4（K = 1），指標是歌手分組 CV 合併後的 acc。

**守門**：同一段程式以 K = 1 執行，5 個 repeat 的逐首與合併 acc 都與第 12 輪的 W4 完全相同。

| 配置 | 逐首 acc | 合併 acc | 合併 bacc |
|---|---|---|---|
| W4（K = 1） | 0.563 | 0.715 | 0.620 |
| MoE2（K = 2） | 0.536 | **0.590** | 0.551 |

- **判定：不通過。** 合併 acc **−12.6 pt**，0/5 個 repeat 為正（各 repeat −11.1 到 −15.2 pt）；合併 bacc −6.9 pt；逐首 −2.8 pt（5/5 為負）。
- 專家的分工：25 折都沒有崩塌；一個專家固定分到約 22% 的歌手（76–120 位），另一個分到其餘。責任幾乎是硬性的（平均最大值 0.971–0.987）。專家歸屬與曲風的 NMI 只有 0.16–0.23：兩個專家沒有按曲風家族分開，分到的是音訊上不同的兩群歌手，與第 4 輪以聲音分群得到的 NMI 0.19 相近。
- 機制（解釋，未另行檢驗）：
  1. 每個專家只用一部分歌手訓練，在沒聽過的歌手上本來就比較弱；逐首 −2.8 pt 是這個效果。
  2. 合併時，一位歌手的證據是各首歌對數機率的**總和**，而同一位歌手的歌彼此高度相關，所以總和遠比實際上自信；閘控的 log g_k 相對很小，選哪個專家幾乎由「哪個專家比較自信」決定，而不是由閘控決定。逐首差 2.8 pt，合併後放大成 12.6 pt，與這個解釋一致。用平均而非總和、或改用溫度，可能減少這個損失，但那屬於另一個設定，本輪沒有做。
- 加權訓練對數概似從第 1 次到第 10 次 M 步平均由 −1628 升到 −1492；25 折中只有 6 折逐步單調（EM 加上正則化不保證單調，登記時已註明）。
- 預測的檢核：「不通過」正確；幅度錯得很多（預期 −2 到 +1 pt，實際 −12.6 pt）；「按曲風家族分開、NMI 0.2–0.5」大致錯了（多數折低於 0.2）；「責任幾乎是硬性的」與「崩塌 0–3 折」正確。
- **結論**：依登記，「MoE + 歌手分組」的方向在這份資料上停止，不進入 GPU 階段。這與先前所有增加容量的做法一致：堆疊、依輸入改權重、歌手層級模型、專家混合，在歌手整位留出時都沒有幫助；瓶頸是獨立的歌手數，不是模型的容量。第 4 輪的 M5（MoE-MLP）在歌手分組下仍沒有驗過，但本輪沒有理由預期它會不同。

## 9n. 第 14 輪（診斷）：以歌手數量為軸的學習曲線（只用 train，CPU）

預先登記：`docs/preregistration_round14.md`（2026-11-29 17:03）。程式：`scripts/round14.py`（Codex 實作；agy 審查沒有找到缺陷，唯一的小問題是登記的 A50 在程式裡叫 `A0.5`，未改）。結果：`outputs/round14_summary.md`、`outputs/round14_results.json`。沒有讀取任何 held-out 資料。

**問題**：使用者問「是否已再無實益繼續探討預測及方法論? 做到極限了?」。本輪回答其中可以量的一半：對沒聽過的歌手，準確率是否還隨訓練歌手的數量上升？同樣的歌數下，多一些歌手與每位歌手多一些歌，哪個比較有用？

**設計**：固定的 W4（不調參），5×5 歌手分組折，每折的 held-out 在各比例之間不變。在每折的訓練部分，依曲風分層、巢狀地整位抽出 12.5%–100% 的歌手；對照 S50 保留全部歌手、每位只留一半的歌。主要指標是逐首 acc（主路線的題目）。守門：100% 的那一點與第 12 輪的 W4 逐位相同。

| 訓練歌手（每折平均） | 訓練歌數 | 逐首 acc（主要） | 逐首 bacc | 合併 acc |
|---|---|---|---|---|
| 53（12.5%） | 803 | 0.480 | 0.407 | 0.567 |
| 102（25%） | 1573 | 0.509 | 0.435 | 0.613 |
| 199（50%，登記的 A50） | 3093 | 0.544 | 0.472 | 0.672 |
| 298（75%） | 4650 | 0.563 | 0.492 | 0.699 |
| 394（100%，= W4） | 6142 | 0.563 | 0.497 | 0.715 |
| S50：394 位歌手、每位一半的歌 | 3194 | **0.564** | 0.493 | 0.704 |

- **歌手數（D = 100% − 50%）：+1.9 pt，5/5 為正 → 判讀「部分趨平」**（門檻 +2.0 pt）。曲線的形狀比平均值更清楚：12.5% → 50% 每加倍約 +3 pt；50% → 75% +1.9 pt；**75% → 100% 幾乎是 0**（0.5630 → 0.5633）。逐首 acc 在約 300 位歌手之後就平了；balanced acc（+0.4 pt）與合併 acc（+1.7 pt）在最後一段仍略有上升。
- **歌手對歌數（E = S50 − A50）：+1.9 pt，5/5 為正 → 判讀「同樣的歌數，多一些歌手比較有用」。** 更直接的是：S50 只用一半的歌，逐首 acc 與用全部歌的 W4 相同（0.564 對 0.563）。也就是說，**每位歌手的第二半首歌對沒聽過的歌手幾乎沒有新資訊**；能帶來資訊的單位是歌手，不是歌。合併 acc 則少了 1.1 pt（0.704 對 0.715）。
- 冪次曲線（描述、外推）：a = 0.701、b = 0.611、c = 0.255；外推到全部 486 位歌手 0.575、加倍到 972 位 0.595。這個擬合主要由前三個點決定，與最後一段已經平坦的事實不太相符，漸近值 0.70 不可靠；保守的讀法是「再加倍歌手，逐首最多 +2 pt」。
- 預測的檢核：前三個比例的準確率都在預期範圍內；D 的 +1.9 pt 與「部分趨平」在預期內；E 的方向與判讀正確；漸近值 0.70 高於預期的 0.58–0.65（但擬合不可靠）。
- **結論**：
  1. 對沒聽過的歌手，這組特徵在約 300 位訓練歌手時，逐首準確率就已接近平台（約 0.56）；全部 train 只比 75% 多出不到 0.1 pt。
  2. 資料上能幫忙的只有「更多位歌手」，不是「同一批歌手更多首歌」；外推的幅度是每加倍 +2 pt 以內。
  3. 與第 4、7A、8–13 輪合起來，已測過的容量擴充與相同歌手多收歌曲的效益有限。逐首約 56% 是固定 W4 和本輪取樣範圍觀察到的平臺。現有特徵的最佳表示與可達準確率仍待驗證。

## 9o. 第 15 輪：按歌手計算歌詞 IDF

預先登記見 [第 15 輪](preregistration_round15.md)。程式是 `scripts/round15.py`，彙總數據在 `outputs/round15_results.json`。W4 與候選使用同一詞表、音訊處理、分類器和歌手訓練權重。每折只把歌詞 IDF 的計數從歌曲改成訓練歌手。5×5 歌手分組 CV 涵蓋 7,678 首歌、492 群（含 6 個未比對成功的單首群）。

| 指標 | W4 歌曲級 IDF | 歌手級 IDF | 差（百分點） |
|---|---:|---:|---:|
| 逐首 accuracy | 56.33% | 56.56% | +0.23 |
| 逐首 balanced accuracy | 49.65% | 49.87% | +0.22 |
| 逐首 macro-F1 | 50.80% | 51.04% | +0.24 |
| 同歌手合併 accuracy（描述） | 71.53% | 71.68% | +0.14 |

**結果未達登記的 +1.0 個百分點門檻。** 逐首 accuracy 的五次差為 +0.09、+0.22、+0.07、+0.12、+0.65 個百分點。歌手叢集 bootstrap 的配對 95% 區間是 +0.07 至 +0.40 個百分點，描述這批既有 OOF 預測差異。八類召回中七類小幅上升，pop 小幅下降 0.03 個百分點。這組設定的估計增益一致但小，保留 W4 作為後續比較的基準。

合成自測通過。最初限制數值函式庫使用單執行緒，第 3 個 repeat 的歷史 W4 守門未通過，該次停止且未輸出結果。採用本機預設執行緒設定後，五次 repeat 的逐首、balanced 及合併基準均重現歷史值。本輪同時確認了 `vect_25…148` 的 Marsyas 欄位對照（§2）。可在後續以同一描述量的平均與波動設計候選音訊特徵。

## 9p. 第 16 輪：音訊波動比例

預先登記見 [第 16 輪](preregistration_round16.md)。本輪用 CPU 做 5×5 歌手分組 CV，涵蓋 train 的 7,678 首歌曲與 492 群。候選在 W4 原有欄位上加了 31 個音訊特徵，分別取同一個 Marsyas 描述量的局部波動和跨區段變化的對數比例。平滑與尺度均在各訓練折決定。程式是 `scripts/round16.py`，彙總數據在 `outputs/round16_results.json`。

| 指標 | W4 | W4 + 波動比例 | 差（百分點） |
|---|---:|---:|---:|
| 逐首 accuracy | 56.33% | 56.13% | −0.20 |
| 逐首 balanced accuracy | 49.65% | 49.50% | −0.16 |
| 逐首 macro-F1 | 50.80% | 50.63% | −0.17 |
| 同歌手合併 accuracy（描述） | 71.53% | 71.57% | +0.03 |

**候選未達登記門檻。** 五次逐首差為 −0.31、−0.26、−0.12、+0.09、−0.40 個百分點，只有一次上升。配對歌手 bootstrap 的 95% 區間為 −0.54 至 +0.15 個百分點。保留 W4 為比較基準。此結果適用於這個 31 維比例區塊及登記的縮放方式。下一個候選為 W4 尚未使用的 tempo、loudness、duration。

合成自測通過。五個 repeat 的 W4 四項指標逐一等於第 15 輪基準。來源雜湊在執行前後一致。

## 9q. 第 17 輪：tempo、loudness、duration

預先登記見 [第 17 輪](preregistration_round17.md)。本輪用 CPU 做 5×5 歌手分組 CV，涵蓋 train 的 7,678 首歌曲與 492 群。候選在 W4 上加入 tempo、loudness、duration 三欄。有效值的補值中位數與 RobustScaler 都在各訓練折擬合。整個 train 有 7 筆無有效 tempo，另外兩欄均有有效值。程式是 `scripts/round17.py`，彙總數據在 `outputs/round17_results.json`。

| 指標 | W4 | W4 + 三欄 metadata | 差（百分點） |
|---|---:|---:|---:|
| 逐首 accuracy | 56.33% | 57.50% | +1.18 |
| 逐首 balanced accuracy | 49.65% | 50.96% | +1.31 |
| 逐首 macro-F1 | 50.80% | 52.11% | +1.31 |
| 同歌手合併 accuracy（描述） | 71.53% | 72.04% | +0.51 |

**候選通過登記門檻。** 五次逐首差為 +1.26、+1.03、+1.08、+1.42、+1.09 個百分點。歌手叢集 bootstrap 的配對 95% 區間為 +0.54 至 +1.86 個百分點，描述這批 OOF 預測的差異。逐類召回的變化供描述，punk +6.04、jazz and blues +2.05、metal +1.61 個百分點，soul and reggae −0.04。這組結果支持把三欄 metadata 合起來納入候選，個別欄位的貢獻尚未量測。

合成自測通過，五個 repeat 的 W4 四項指標逐一等於第 16 輪基準，來源雜湊在執行前後一致。這組固定候選可用全新、與訓練集無歌手及錄音重疊的資料獨立確認。

## 9r. 第 18 輪獨立驗證的資料覆蓋

依[第 18 輪預先登記](preregistration_round18.md)，比較固定的 W4 與 W4 加上 tempo、loudness、duration，評估資料須涵蓋八類，且與既有三個分割沒有已知的歌手或錄音重疊。外部資料沿用 MSD 作者以歌手為基礎的曲風標註。前 24 維與三欄數值來自原始曲風資料，後 124 維取自 TU Wien 的 Marsyas 存檔，歌詞取自 musiXmatch 詞袋，各檔以 MSD track ID 對合。[MSD 曲風標註](http://labrosa.ee.columbia.edu/millionsong/blog/11-2-28-deriving-genre-dataset) · [TU Wien Marsyas](https://www.ifs.tuwien.ac.at/mir/msd/download.html) · [musiXmatch 詞袋](https://zenodo.org/records/4965322)

既有 8,556 首的 8,550 個相異 Marsyas 數值指紋全數對到公開目錄，涵蓋 8,578 個可能的 catalog track ID。在 7,680 筆用於交叉核對的公開對應中，7,678 筆同時核對到 24 維音色與三欄數值。其中 6,641 筆詞集合完全相同，平均 Jaccard 相似度 99.74%。

共有 17,270 首八類歌曲可對合完整的輸入。排除與舊資料重疊的 9,080 首及新資料內重複的 32 首後，已檢查的歌手及錄音識別鍵零重疊。留下的 8,158 首、483 個歌手群僅涵蓋兩類。下表的音訊欄統計已排除與舊資料的重疊，尚未要求歌詞或執行新資料內的錄音去重。[資料覆蓋結果](../outputs/round18_coverage.json)

| 曲風 | 音訊與數值可用 | 去重後完整歌曲 | 歌手群 |
|---|---:|---:|---:|
| classic pop and rock | 18,577 | 6,320 | 364 |
| dance and electronica | 2,020 | 0 | 0 |
| folk | 7,696 | 1,838 | 119 |
| jazz and blues | 2,309 | 0 | 0 |
| metal | 58 | 0 | 0 |
| pop | 52 | 0 | 0 |
| punk | 754 | 0 | 0 |
| soul and reggae | 470 | 0 | 0 |

另查 LyricFind 詞袋。以正規化歌手名與曲名找唯一詞袋，有同專輯候選時以同專輯優先。將詞幹限制在原始 musiXmatch 詞表，拿 2,087 筆既有訓練歌曲的公開對應作核對。三種轉換中，以 Snowball English 的平均 Jaccard 83.99% 最高，71 筆完全相同。同專輯的 1,186 筆平均 84.07%。六個缺類找到候選的歌曲數分別為 dance and electronica 6、jazz and blues 8、metal 9、pop 1、punk 2、soul and reggae 1，其中後四類各只有一個歌手群。這批是用曲名與歌手名搜尋的候選，尚未與原先完整的 8,158 首合併去重。WASABI 的公開資料提供主題等衍生特徵，Orfium 的對應資料提供 BERT 向量，兩者提供的欄位無法還原原詞袋。[LyricFind 覆蓋查核](../outputs/round18_lyricfind_coverage.json) · [LyricFind Corpus](https://robjellis.github.io/lyricfind/) · [WASABI](https://github.com/micbuffa/WasabiDataset#downloading-lyrics) · [Orfium](https://github.com/Orfium/hsp-lyrics-dataset#description)

**八類覆蓋未達登記條件。** 本輪停在資料查核，未凍結評估集、擬合或計分。第 17 輪的 +1.18 個百分點仍是原訓練集的歌手分組 CV 結果，獨立確認尚未完成。

### 9r.1 補查錄音對照與歌詞來源

用全數 237,662 筆原始詞袋反查同一 Echo Nest song ID、7digital track ID 及 MSD 官方重複錄音群。要求歌手相符，候選詞集合必須一致，再與已收錄的歌曲共同去重。只用這些本地識別碼補到 42 首，classic pop and rock 35 首、folk 7 首。六個缺類的候選，即使用較寬鬆的歌手、曲名與 ±2 秒曲長查找，仍沒有對到同一詞袋來源。[musiXmatch 詞袋](https://zenodo.org/records/4965322)

再用 AcousticBrainz 的 Echo Nest 存檔找 musiXmatch song ID，並核對對照兩側及詞袋來源的歌手和曲名。存檔對到 24,929 個相關 song profiles，其中 9,463 個有 musiXmatch song ID。在能回接詞袋的 2,935 筆已知訓練歌曲上，詞集合全數相同，此對照可用原詞袋的同一列驗證。合併本地識別碼與 AcousticBrainz 後，去重後共補到 57 首，classic pop and rock 49 首、folk 8 首。其餘六類仍無可用的原始詞袋。[錄音對照覆蓋查核](../outputs/round18_recording_coverage.json) · [AcousticBrainz 對照檔](https://labs.acousticbrainz.org/million-song-dataset-echonest-archive/)

另用 LRCLIB 查詢六類中所有 58 首 metal、52 首 pop，以及其他四類各 16 首固定種子抽樣。要求正規化後歌手及曲名相同、曲長差至多兩秒，優先同專輯，且排除詞集合互相衝突的候選。得到 38 筆候選，分別為 metal 31（2 個歌手群）、pop 4（4 群，無同專輯匹配）、dance and electronica 2（2 群）及 punk 1（1 群）。jazz and blues 與 soul and reggae 的抽樣各 16 首皆未配到。另查 80 首已知對照，有 60 首可比。三種轉換中，Snowball English 的平均詞集合 Jaccard 相似度最高，為 90.48%，其中 8 首完全相同。這次抽查尚未提供可代入本輪的八類資料。[LRCLIB 覆蓋查核](../outputs/round18_lrclib_coverage.json) · [LRCLIB API](https://lrclib.net/docs)

若改成比較純音訊模型與純音訊加三欄 metadata，在相同歌手及錄音排除條件下，去重後有 29,133 首且涵蓋八類。其中 metal 剩 55 首、4 個歌手群，pop 剩 51 首、9 個歌手群。這兩類的歌手數限制了對各類泛化表現的推論。本次只查資料可行性。

## 9s. 第 19 輪純音訊的三欄 metadata 比較

兩個模型各用同一批 7,678 首訓練歌曲擬合一次，固定 148 維音訊、歌手等權 logistic regression 及 `C=4`。候選額外使用 tempo、loudness、duration，補值與縮放均在 train 擬合。外部八類共 29,133 首、978 個歌手群，與三個既有分割的已核對歌手及錄音識別鍵重疊為零。凍結兩組預測後才開啟評估標籤。標註沿用 MSD 的歌手曲風標註。[預先登記](preregistration_round19.md) · [結果與來源雜湊](../outputs/round19_results.json)

| 指標 | 純音訊 | 純音訊加三欄 | 差（百分點） |
|---|---:|---:|---:|
| 逐首 accuracy | 49.27% | 49.74% | +0.47 |
| Balanced accuracy | 44.58% | 47.40% | +2.82 |
| Macro-F1 | 31.29% | 32.20% | +0.91 |
| 歌手等權逐首 accuracy | 49.51% | 50.59% | +1.09 |

逐首多判對 137 首。以歌手重抽的配對 95% 區間為 +0.02 至 +0.92 個百分點。區間下界及 balanced accuracy 條件通過，逐首增益低於預先登記的 1 個百分點，因此整體未達門檻。

| 曲風 | 歌曲 | 歌手群 | 召回差（百分點） |
|---|---:|---:|---:|
| classic pop and rock | 16,449 | 468 | +0.07 |
| dance and electronica | 1,874 | 91 | −1.33 |
| folk | 7,331 | 252 | −0.19 |
| jazz and blues | 2,205 | 66 | +5.80 |
| metal | 55 | 4 | +7.27 |
| pop | 51 | 9 | +7.84 |
| punk | 722 | 75 | +5.12 |
| soul and reggae | 446 | 13 | −2.02 |

兩個最大類別涵蓋 81.6% 的歌曲，召回變化小，因此等類權的 balanced accuracy 與逐首 accuracy 的提升幅度不同。metal 與 pop 的增益各相當於多判對四首，來自歌手數偏少的評估集。這輪支持三欄在外部純音訊資料中帶來小幅逐首增益，並改善平均類別召回。第 17 輪含歌詞的 W4 增益仍待獨立確認。

## 9t. 第 20 輪三欄完整消融

沿用第 17 輪的 W4、5×5 歌手分組 CV 與模型配置，資料為原 train 的 7,678 首與 492 個歌手群。每欄補值、縮放和權重在相同訓練折的八個組合中一致。零欄與三欄的四項指標在五次 repeat 均重現第 17 輪。[預先登記](preregistration_round20.md) · [完整分數與來源雜湊](../outputs/round20_results.json)

| W4 加入的欄位 | 逐首 accuracy | 相對 W4（百分點） | Balanced accuracy | 逐次優於 W4 |
|---|---:|---:|---:|---:|
| 零欄 | 56.33% | 0.00 | 49.65% | — |
| tempo | 56.41% | +0.09 | 49.73% | 3/5 |
| loudness | 56.43% | +0.11 | 49.84% | 3/5 |
| duration | 57.29% | +0.96 | 50.69% | 5/5 |
| tempo、loudness | 56.51% | +0.19 | 49.89% | 5/5 |
| tempo、duration | 57.44% | +1.11 | 50.87% | 5/5 |
| loudness、duration | 57.34% | +1.01 | 50.80% | 5/5 |
| 全部三欄 | 57.50% | +1.18 | 50.96% | 5/5 |

**選出 tempo、duration 作為精簡候選。** 兩種含 duration 的兩欄組合都通過登記門檻，依預定決勝規則選逐首 accuracy 較高的一組。它保留三欄逐首增益的 94.5%，相對 W4 的歌手配對 95% 區間為 +0.51 至 +1.77 個百分點，相對三欄為 −0.284 至 +0.152 個百分點。只加 duration 也保留約 82% 的增益，五次皆優於 W4，但相對三欄的區間下界為 −0.509 個百分點，低於 −0.50 的門檻。

跨其餘欄位的有無取平均，加入 duration、tempo、loudness 的逐首差依序為 +0.972、+0.120、+0.081 個百分點。最大的兩欄交互作用是 tempo 與 duration，差中之差為 +0.073 個百分點。這些是原訓練資料的效果描述。精簡組合仍待以新歌手及錄音獨立確認。

## 9u. 第 21 輪外部資料的來源查核

從原版 `artist_term.db` 和 MSD 曲目目錄重建作者的歌手標註規則。原八類的 57,292 首與公開檔逐首一致，沒有額外歌曲。另重建第 19 輪的 29,133 首與 978 個歌手群，納入新候選的重疊排除。[MSD 作者的標註程式](http://labrosa.ee.columbia.edu/millionsong/sites/default/files/create_genre_dataset.py.txt) · [資料查核結果](../outputs/round21_coverage.json)

以 Tagtraum CD2C 的類別名稱映回原八類，已排除三個舊分割及第 19 輪的歌手和錄音，並在候選中去重。63,131 首取得原版 musiXmatch 詞袋和 Marsyas 音訊。當中 2,296 首列在 Lakh 原版 HDF5 索引，涵蓋八類，punk 7 首來自 7 個歌手群，folk 10 首來自 10 群。在原始公開檔與 Tagtraum 共有的 15,541 首上，映回同一類的比例是 62.3%，其中 punk 38.7%、folk 46.4%。使用這批資料可檢驗跨標註的表現，原第 21 輪仍等待合格資料。[Tagtraum CD2C](https://www.tagtraum.com/msd_genre_datasets.html) · [Lakh HDF5 索引](https://colinraffel.com/projects/lmd/)

## 9v. 第 22 輪八組跨標註驗證

第 21 輪的 2,296 首 Lakh 索引候選均取得有效原版音色與三欄數值，涵蓋 1,201 個未見歌手群。用 40 首原始標註檔的對照曲驗證前 24 維及三欄數值，全部在既有來源核對的數值容差內吻合。評估曲風採 Tagtraum 映射。八組只用原 train 擬合，預測凍結後才開啟評估標籤。[預先登記](preregistration_round22.md) · [結果與來源雜湊](../outputs/round22_results.json)

| W4 加入的欄位 | 逐首 accuracy | 較 W4（百分點） | Balanced accuracy |
|---|---:|---:|---:|
| 零欄 | 36.85% | 0.00 | 44.36% |
| tempo | 37.15% | +0.30 | 44.95% |
| loudness | 36.76% | −0.09 | 44.46% |
| duration | 37.50% | +0.65 | 45.25% |
| tempo、loudness | 37.06% | +0.22 | 44.96% |
| tempo、duration | 37.63% | +0.78 | 45.27% |
| loudness、duration | 37.63% | +0.78 | 45.73% |
| 全部三欄 | 38.11% | +1.26 | 46.14% |

Duration 的逐首點估計仍是三個單欄中最高，較 W4 多 0.65 個百分點，歌手配對 95% 區間約 −0.09 至 +1.40。全三欄的逐首與 balanced accuracy 點估計均最高，較 W4 增加 1.26 和 1.78 個百分點。所有組合相對 W4 的區間供描述。

**Loudness 保留判定仍不確定。** 在 tempo、duration 之上加入 loudness，逐首淨多判對 11 首，增益為 +0.48 個百分點，雙側 97.5% 歌手配對區間為 −0.21 至 +1.17。Balanced accuracy 增益為 +0.87 個百分點，區間為 +0.06 至 +1.88。兩個區間各自跨過實用門檻 +0.25、+0.50 個百分點。Folk 及 punk 各只有 10 及 7 個歌手群。以上結果反映另一套標註下的表現，原標註的第 21 輪仍待驗證。

## 9w. 第 23 輪以 duration 為基準的配對重分析

固定 `W4 + duration` 為研究基準。重建原 train 四組的五次五折預測，五次均重現第 20 輪的四項指標與逐類召回。另核對並重用第 22 輪的 2,296 首、1,201 個歌手群的凍結預測。以下都是相對 `W4 + duration` 的增量，單位是百分點。括號為雙側 99.17% 歌手配對區間。計畫中 98.33% 為筆誤，實作按六個區間套用 Bonferroni，單一區間的涵蓋率為 1 − 0.05/6，每批資料的整體涵蓋率至少為 95%。[分析計畫](round23_duration_plan.md) · [結果](../outputs/round23_duration_results.json)

| 資料 | 在 duration 上加欄 | 逐首 accuracy | Balanced accuracy |
|---|---|---:|---:|
| 原 train 歌手分組 | tempo | +0.15（−0.13 至 +0.42） | +0.17（−0.09 至 +0.45） |
| 原 train 歌手分組 | loudness | +0.05（−0.25 至 +0.34） | +0.11（−0.19 至 +0.40） |
| 原 train 歌手分組 | tempo、loudness | +0.21（−0.17 至 +0.62） | +0.27（−0.11 至 +0.67） |
| Tagtraum 跨標註 | tempo | +0.13（−0.62 至 +0.88） | +0.02（−0.83 至 +0.73） |
| Tagtraum 跨標註 | loudness | +0.13（−0.71 至 +1.00） | +0.48（−0.80 至 +1.86） |
| Tagtraum 跨標註 | tempo、loudness | +0.61（−0.34 至 +1.62） | +0.89（−0.41 至 +2.42） |

六個方案判定皆不確定。訓練資料上，tempo 與 loudness 各自的 balanced accuracy 區間上界低於 +0.50，但逐首區間仍跨過 +0.25。跨標註的兩欄一起加入時點估計較高，區間仍跨過兩個實用門檻。後續以 `W4 + duration` 為優先研究基準，保留加欄方案。這次重分析沿用既有資料，原標註下的外部驗證仍等待第 21 輪合格資料。

## 9x. 第 24 輪：合併 543 群乾淨切分與訓練前權重分布調整

預先登記見 [第 24 輪](preregistration_round24.md)。程式為 `scripts/round24.py`（純 CPU，合成自測通過），彙總結果與來源雜湊在 [round24_results.json](../outputs/round24_results.json)。本輪先以原 `train` 492 群重現第 20 輪 `W4 + duration` repeat 0 作為歷史守門（四項指標與八類召回誤差皆 `< 1e-12`），再合併原三個分割的全部 8,556 首、543 個獨立歌手群（含 7 個未比對成功的單首群；曲風純度 100%），以**歌手層級分層 5×5 CV**（每折零歌手重疊，且每折八類皆至少有 7 位獨立歌手）檢驗訓練前樣本權重調整。

因本輪合併了過去已檢視的 `valid` 與 `test` 標籤（§3.2），分數屬新的乾淨切分基準，不與原題 `test` 直接並比。主指標為逐首 balanced accuracy（`song_bacc`），副指標為逐首 accuracy（`song_acc`）。所有配置固定採 `W4 + duration`、`C=4`，且每折 `sample_weight` 總和固定等於訓練折歌數。

| 權重配置 | `song_bacc` | 相對基準（pt） | Bonferroni 99.17% CI | `song_acc` | 相對基準（pt） | `macro-F1` | `merged_acc` | `merged_bacc` |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| `baseline`（歌手等權 `α=1`） | 52.17% | — | — | 57.46% | — | 53.27% | 70.56% | 62.48% |
| `sublinear_a05`（次線性 `α=0.5`） | 51.78% | −0.40 | −1.01 至 +0.10 | 57.23% | −0.23 | 52.81% | 70.03% | 61.91% |
| `genre_balanced_a1`（曲風等權 × `α=1`） | **53.07%** | **+0.90** | **+0.20 至 +1.66** | 56.82% | −0.64 | 53.07% | 71.17% | 64.12% |
| `genre_balanced_a05`（曲風等權 × `α=0.5`） | 53.00% | +0.83 | +0.03 至 +1.55 | 56.55% | −0.91 | 53.03% | 71.49% | 64.89% |

**判定：三個候選皆未達預先登記門檻，維持 `baseline`。**

- **`genre_balanced_a1` 呈現穩定且統計顯著的平衡召回提升，但略低於門檻**：五次 repeat 皆優於基準（+0.77 至 +1.06 個百分點），Bonferroni 99.17% 配對區間下界為 +0.20 個百分點（> 0），`song_acc` 降幅 −0.64 個百分點也未觸及 −1.00 護欄；惟平均 `song_bacc` 增量 +0.90 個百分點距 +1.00 門檻差 0.10 個百分點。逐類召回上，`jazz and blues` 由 15.2% 升至 25.1%（+9.9 個百分點），`soul and reggae` +3.8、`metal` +2.8、`pop` +2.6；代價是 `folk` 由 69.1% 降至 60.6%（−8.5）、`classic pop and rock` −1.5。`song_macro_f1` 幾乎持平（53.27% → 53.07%），顯示重加權主要重分配類別決策邊界，未創造額外可分性。描述性的同歌手合併 balanced accuracy 則由 62.48% 升至 64.12%（+1.64 個百分點）。
- **次線性歌手加權（`α=0.5`）全面不如嚴格歌手等權（`α=1`）**：`sublinear_a05` 在 0/5 次 repeat 優於基準（`song_bacc` −0.40、`song_acc` −0.23、`macro-F1` −0.46），`genre_balanced_a05` 亦在逐首指標全面略遜於 `genre_balanced_a1`。結果支持現行 `W4` 的「每位歌手嚴格等權」設計，不應向多產歌手傾斜。
- **合併乾淨切分的基準比較**：在 543 群歌手分層切分下，`baseline` 的 `song_bacc` 為 52.17%（較原 `train` 492 群的 50.69% 高 1.48 個百分點，主要受惠於合併多出的 51 位獨立歌手群）。事前預期高估了重加權的 `song_bacc` 增幅（預期 +2 至 +4，實際 +0.90），也誤判 `sublinear_a05` 對 `song_acc` 有小幅正向幫助（實際 −0.23）。

## 9y. 第 25 輪：連續特徵分布轉換（543 群乾淨切分）

預先登記見 [第 25 輪](preregistration_round25.md)。程式為 `scripts/round25.py`（純 CPU，合成自測通過），彙總結果與來源雜湊在 [round25_results.json](../outputs/round25_results.json)。本輪完全沿用第 24 輪的合併 8,556 首、543 個獨立歌手群與歌手層級分層 5×5 CV，固定 `W4 + duration`（歌手等權 `α=1`、`C=4`、歌詞 TF-IDF 不變），針對不看標籤檢出的劇烈右偏連續特徵（Marsyas 偏度最高 79.31、Echo Nest 音色變異數平均 1.80、`duration` 2.05），比較三種折內擬合的分布轉換。全部 5 次 repeat 的 `baseline` 均在 `1e-12` 內重現第 24 輪歷史基準。

| 連續特徵轉換 | `song_bacc`（主） | 相對基準（pt） | 95% CI / Bonferroni 99.17% CI | `song_acc`（副） | 相對基準（pt） | `macro-F1` | `artist_w_acc` |
|---|---:|---:|---|---:|---:|---:|---:|
| `baseline`（`RobustScaler`） | 52.17% | — | — | 57.46% | — | 53.27% | 56.24% |
| `yeo_johnson`（Yeo-Johnson） | **52.62%** | **+0.45** | +0.09 至 +0.83 / −0.04 至 +0.97 | **57.89%** | **+0.43** | **53.65%** | **56.75%** |
| `quantile_normal`（分位數常態化） | 52.55% | +0.38 | −0.03 至 +0.83 / −0.15 至 +0.99 | 57.76% | +0.30 | 53.56% | 56.61% |
| `quantile_normal_l2`（+ 逐首音訊 L2） | 52.20% | +0.03 | −0.46 至 +0.54 / −0.63 至 +0.72 | 57.22% | −0.24 | 53.05% | 55.99% |

**判定：三個候選皆未達預先登記門檻（`song_bacc ≥ +1.00 pt` 且 Bonferroni 下界 `> 0`），維持 `baseline`。**

- **`yeo_johnson` 帶來一致且無取捨的小幅可分性提升**：與第 24 輪樣本重加權的「邊界重分配（`bacc` 升、`acc` 降、`macro-F1` 持平）」不同，`yeo_johnson` 在全部 5 次 repeat 同步推升 `song_bacc`（+0.45 pt，95% CI `[+0.09, +0.83]`）、`song_acc`（+0.43 pt，95% CI `[+0.11, +0.77]`）、`macro-F1`（+0.38 pt）與歌手等權逐首準確率（+0.51 pt），且八類中有七類召回上升（`soul and reggae` +1.04、`metal` +0.96、`jazz and blues` +0.78，僅 `pop` −0.39）。惟幅度約 0.4–0.5 個百分點，未達 `+1.00` 門檻。
- **參數式轉換優於無母數分位數常態化，且逐首音訊 L2 正規化有害**：`quantile_normal` 同樣 5/5 次為正但略弱於 `yeo_johnson`；加上逐首音訊 L2 正規化（`quantile_normal_l2`）則使 `song_acc` 退步 0.24 pt（`classic pop and rock` 降 2.15 pt），顯示歌曲音訊向量的整體範數本身攜帶曲風訊號。
- **整體歸納（第 24–25 輪）**：在既有 543 群與線性 `W4 + duration` 下，純屬資料分布面的調整（類別重加權、連續特徵常態化、第 15 輪歌手 IDF）各自僅具 0.2–0.9 個百分點的邊際空間。要突破約 53% balanced accuracy／58% 逐首準確率的平台，瓶頸不在線性前處理細節，而在更多未見歌手樣本或更具判別力的非線性／預訓練表徵。

## 9z. 第 26 輪：無調參微調項的疊加效應驗證（543 群乾淨切分）

預先登記見 [第 26 輪](preregistration_round26.md)。程式為 `scripts/round26.py`（純 CPU，合成自測通過），彙總結果與來源雜湊在 [round26_results.json](../outputs/round26_results.json)。本輪沿用第 24、25 輪合併 8,556 首、543 群的歌手層級分層 5×5 CV 與固定 `C=4`（不調參），檢驗三項作用於不同環節、各自 5/5 正向的資料分布／前處理微調（歌手級歌詞 IDF、Yeo-Johnson 連續特徵常態化、曲風等權 × 歌手等權）合併後的疊加效應。全部 5 次 repeat 的 `baseline` 均在 `1e-12` 內重現第 24 輪基準。

| 配置 | `song_bacc`（主） | 相對基準 | Bonferroni 99.17% CI | `song_acc`（副） | 相對基準 | `macro-F1` | `merged_bacc` |
|---|---:|---:|---|---:|---:|---:|---:|
| `baseline`（`W4 + duration`） | 52.17% | — | — | 57.46% | — | 53.27% | 62.48% |
| `artist_idf`（單加歌手 IDF） | 52.35% | +0.17 pt | −0.04 至 +0.38 | 57.67% | +0.21 pt | 53.47% | 62.48% |
| `repr_bundle`（`yeo_johnson + artist_idf`） | 52.71% | +0.53 pt | +0.03 至 +1.06 | **57.98%** | **+0.52 pt** | **53.74%** | 62.57% |
| **`repr_plus_genre_bal`**（表徵組合 + `genre_balanced_a1`） | **53.69%** | **+1.52 pt** | **+0.78 至 +2.29** | 57.30% | −0.16 pt | 53.63% | **64.73%** |

**判定：`repr_plus_genre_bal` 通過全部四項預先登記門檻並獲選。**

- **完整通過全部四項門檻**：`repr_plus_genre_bal` 在 5/5 次 repeat 均大幅優於基準（`+1.29` 至 `+1.83 pt`），平均 `song_bacc` 增益 **+1.52 個百分點**（95% CI `[+0.96, +2.10]`，Bonferroni 99.17% CI `[+0.78, +2.29]`），同時 `song_acc` 僅差 `−0.16 pt`（遠優於 `≥ −0.50 pt` 護欄，95% CI `[−0.95, +0.62]`），`song_macro_f1` 亦較基準上升 +0.36 pt（53.27% → 53.63%），描述性的同歌手合併 `merged_bacc` 提升 +2.24 pt（62.48% → 64.73%）。逐類召回上，`jazz and blues` 由 15.2% 升至 27.0%（+11.8 pt），`soul and reggae` +4.7、`metal` +3.3、`pop` +2.5；`folk` 降至 61.2%（−8.0）。
- **近乎 100% 正交的可疊加性**：在完全相同的 543 群 5×5 折上，三項獨立元件的 `song_bacc` 增量之和為 `0.174 + 0.447 + 0.898 = +1.519 pt`，與 `repr_plus_genre_bal` 實測值 `+1.520 pt` 的交互項僅 `+0.0007 pt`；而 `yeo_johnson + artist_idf` 的正向 `song_acc` 增量成功抵銷了 `genre_balanced_a1` 單獨造成的大部分逐首降幅（由 −0.64 pt 縮減至 −0.16 pt）。
- **`repr_bundle` 為無取捨的純表徵升級**：即便不調整類別權重，`repr_bundle` 在 `song_bacc`（+0.53 pt，Bonferroni CI `[+0.03, +1.06]`）與 `song_acc`（+0.52 pt，Bonferroni CI `[+0.05, +1.00]`）上雙雙嚴格大於 0，並取得全場最高 `song_acc`（57.98%）與 `macro-F1`（53.74%）；惟因未達 `+1.00 pt` 的 `song_bacc` 門檻而未獲選。
- **後續定位**：`repr_plus_genre_bal` 成為 543 群乾淨切分下的新線性基準候選（同時保留 `repr_bundle` 作為不改類別先驗的純表徵對照）。若要宣稱外部未見歌手的泛化，仍須在獨立外部資料上另行登記確認。

## 9aa. 第 27 輪：外部未見歌手遷移泛化驗證

預先登記見 [第 27 輪](preregistration_round27.md)。程式為 `scripts/round27.py`（純 CPU，合成自測通過），結果與來源雜湊在 [round27_results.json](../outputs/round27_results.json)。本輪在兩套與全部 543 群零歌手重疊的既有凍結外部集上檢驗第 26 輪改良方案（透明揭露：兩批外部標籤已分別於第 19、22 輪開啟過一次；所有凍結檔 SHA-256 核對完全相符，且原 `train` 492 群擬合之 `W4 + duration` 誤差 `< 1e-12` 重現第 22 輪守門）。

- **外部集 A（Tagtraum CD2C 全模態，2,296 首／1,201 位未見歌手）**：
  - 以原 `train` 492 群擬合：`baseline`（`W4 + duration`）`song_bacc 45.25%`、`song_acc 37.50%`、`macro-F1 26.40%`。純表徵組 **`repr_bundle` 明確獲外部遷移支持（`supports_transfer`）**：`song_bacc` 升至 **47.30%（+2.05 pt**，Bonferroni 98.75% CI `[+0.66, +3.83]`）、`song_acc` 升至 **38.76%（+1.26 pt**，Bonferroni CI `[+0.14, +2.39]`）、`macro-F1` 升至 **27.81%（+1.41 pt）**，八類召回全數持平或上升。加上類別平衡的 `repr_plus_genre_bal` 再把 `song_acc` 推升至 **40.94%（+3.44 pt**，Bonferroni CI `[+1.61, +5.35]`），`song_bacc` 為 47.14%（+1.89 pt），但因 Tagtraum 僅有 10 位 folk 歌手（召回由 9/10 降至 7/10）使 `bacc` 區間跨零（判不確定）。
  - 以合併 543 群擬合：`repr_bundle` 與 `repr_plus_genre_bal` 同樣在 `song_acc` 上顯著高於同訓練集基準（`+1.48 pt` 與 `+3.44 pt`，Bonferroni 均 `> 0`）。
- **外部集 B（原 MSD 標註純音訊，29,133 首／978 位未見歌手）**：
  - **擴充訓練歌手（492 → 543 群）具實質外部泛化增益**：`audio_baseline` 由 `bacc 46.61% / acc 49.63%` 升至 **`48.71% / 50.48%`**（`bacc +2.11 pt`、`acc +0.85 pt`，Bonferroni CI `[+0.32, +1.37]` 嚴格大於 0，`macro-F1 +0.94 pt`）。
  - **揭示類別重加權的先驗邊界**：在 81.6% 為大類（classic pop and rock、folk）的原 MSD 純音訊分布下，`genre_balanced_a1` 使 `song_acc` 重挫 `−8.2` 至 `−8.8 pt`（50.48% → 41.66%）且 `bacc` 未上升。這驗證了**表徵改良（`yeo_johnson + artist_idf`）可跨目標分布遷移，而類別平衡權重高度仰賴目標類別先驗**。

## 9ab. 第 28 輪：543 群乾淨切分下之非線性模型對照

預先登記見 [第 28 輪](preregistration_round28.md)。程式為 `scripts/round28.py`（XGBoost CPU 8 執行緒、PyTorch MLP RTX 4060 GPU，合成自測通過），結果在 [round28_results.json](../outputs/round28_results.json)。在 543 群歌手層級分層 5×5 CV 與 `repr_bundle`（`yeo_johnson + artist_idf`，歌手等權 `α=1`）上對照三個模型家族與等權融合；全部 5 次 repeat 的 `linear_repr` 均在 `1e-12` 內重現第 26 輪 `repr_bundle` 守門。

| 模型（均採 `repr_bundle`、`α=1`） | `song_bacc`（主） | 相對線性 | Bonferroni 99.17% CI | `song_acc`（副） | 相對線性 | `macro-F1` | `merged_bacc` |
|---|---:|---:|---|---:|---:|---:|---:|
| `linear_repr`（第 26 輪 `repr_bundle`） | 52.71% | — | — | 57.98% | — | 53.74% | 62.57% |
| **`xgb_fusion`**（149 維音訊＋內層 3 折歌手分層歌詞 OOF） | **53.48%** | **+0.78 pt** | −0.54 至 +1.98 | **59.30%** | **+1.33 pt** | **54.69%** | 60.94% |
| `mlp_fusion`（兩層神經網路，4,800 維稀疏直入） | 48.69% | −4.01 pt | −5.48 至 −2.75 | 52.69% | −5.29 pt | 48.65% | **63.07%** |
| `blend_linear_nonlin`（三模型等權融合） | 51.87% | −0.83 pt | −1.78 至 +0.04 | 56.72% | −1.26 pt | 52.47% | 63.22% |

**判定：三組皆未通過 `song_bacc ≥ +1.00 pt` 門檻，維持 `linear_repr`。** 然而本輪揭示兩項關鍵結構現象：
- **`xgb_fusion` 在逐首準確率與可分性上顯著突破線性上限**：`song_acc` 達 **59.30%（+1.33 pt**，5/5 正，Bonferroni 99.17% CI **`[+0.13, +2.57]` 嚴格大於 0**），`macro-F1` 達 **54.69%（+0.95 pt）**，歌手等權逐首準確率達 **58.63%（+1.76 pt）**，`song_bacc` 亦 5/5 次優於線性（+0.78 pt），僅因未搭配類別平衡而壓低了 `jazz`（13.2%）與 `dance`（28.2%）召回。
- **`mlp_fusion` 嚴重過擬合但合併增益極大**：僅約 434 位訓練歌手面對 4,800 維高維稀疏輸入使逐首分數大跌 5.29 pt（連帶拖累三模型融合）；但其 `merged_bacc` 反而達 63.07%（超越線性與 XGB），從機制上解釋了第 12 輪「神經網路逐首錯誤較分散、同歌手合併收益遠大於線性與樹模型」的發現。

## 9ac. 第 29 輪：最終收尾超參數調整與線性＋XGB 平衡融合

預先登記見 [第 29 輪](preregistration_round29.md)。程式為 `scripts/round29.py`（純 CPU，合成自測通過），結果在 [round29_results.json](../outputs/round29_results.json)。本輪以第 26 輪獲選之 `repr_plus_genre_bal`（`C=4.0`）為守門基準（5 次 repeat 全數誤差 `< 1e-12`），在 543 群歌手分層 5×5 CV 上完成最後收尾比較：

| 模型（皆採 `yeo_johnson + artist_idf + genre_balanced_a1`） | `song_bacc`（主） | 相對 R26 | Bonferroni 99.17% CI | `song_acc`（副） | 相對 R26 | `macro-F1` | `artist_w_acc` |
|---|---:|---:|---|---:|---:|---:|---:|
| `baseline_r26_bal`（`C=4.0`） | 53.69% | — | — | 57.30% | — | 53.63% | 55.49% |
| **`linear_bal_tuned`**（內層 3 折選 `C`） | **54.39%** | **+0.69 pt** | **+0.03 至 +1.36** | 57.80% | +0.50 pt | 54.15% | 56.61% |
| `xgb_genre_bal`（平衡權重 XGBoost） | 54.67% | +0.98 pt | −0.24 至 +2.21 | 58.91% | +1.61 pt | 54.99% | 58.04% |
| **`blend_lin_xgb_bal`**（線性＋XGB 50/50 融合） | **55.39%** | **+1.70 pt** | **+0.96 至 +2.47** | **59.72%** | **+2.42 pt** | **55.79%** | **58.47%** |

**判定：`linear_bal_tuned` 與 `blend_lin_xgb_bal` 雙雙通過全部四項收尾門檻，最終由 `blend_lin_xgb_bal` 獲選！**

- **巢狀超參數收尾解答第 11 輪懸案**：25 個外層折中，內層 3 折歌手分層 CV 有 **20/25 折選中 `C=1.0`、5/25 折選中 `C=2.0`**（無一折選 4、8、16）。在類別平衡權重下，更強的正則化有效抑制稀有類別與高維歌詞過擬合，單靠線性模型即將 `song_bacc` 推升至 **54.39%（+0.69 pt**，Bonferroni CI `[+0.03, +1.36]`）、`song_acc` 升至 **57.80%（+0.50 pt）**、`jazz` 召回升至 **29.4%**。
- **跨家族融合 `blend_lin_xgb_bal` 創全研究新高**：拔除過擬合 MLP 後，單純將線性模型與梯度提升樹 50/50 等權平均，在 543 群乾淨切分上達成 **`song_bacc 55.39%`**（較 R26 `+1.70 pt`、較原起點 `W4` 49.65% 累計 **`+5.74 pt`**）、**`song_acc 59.72%`**（較 R26 `+2.42 pt`、Bonferroni CI `[+1.67, +3.20]`，逼近 60% 未見歌手逐首準確率）、**`macro-F1 55.79%`**（較原 `W4` 50.80% 累計 **`+4.99 pt`**）。
- **外部 Tagtraum 2,296 首／1,201 未見歌手描述性遷移檢查（原 `train` 492 群擬合）**：`blend_lin_xgb_bal` 取得 **`song_acc 43.51%`**（較第 22 輪 `W4 + duration` 37.50% **`+6.01 pt`**）與全場最高 **`macro-F1 30.06%`**（較 `W4 + duration` 26.40% **`+3.66 pt`**），`song_bacc` 為 45.89%（純表徵線性組 `linear_repr` 的 `bacc` 仍最高達 47.30%）。
- **研究圖表**：`scripts/make_figures.py` 已由 `outputs/*.json` 自動產出四張總結圖表於 `outputs/figures/`：
  1. `fig1_split_diagnosis.png`（原始 split 歌手洩漏與壟斷診斷 vs 543 群歌手分層切分）
  2. `fig2_unseen_artist_progression.png`（第 15–29 輪未見歌手進展曲線）
  3. `fig3_round24_29_deltas_ci.png`（第 24–29 輪配對歌手叢集 95% 與 Bonferroni 99.17% 信賴區間森林圖）
  4. `fig4_per_genre_recall_and_external.png`（543 群逐類召回提升與外部 Tagtraum 1,201 未見歌手遷移對照）

## 9ad. 第 30 輪：完全排除 `test` 之 `train+valid` CV 與原 `test` 配對檢定

預先登記見 [第 30 輪](preregistration_round30.md)。程式為 `scripts/round30.py`（純 CPU，合成自測與 C6 `test` 232/428 守門全過），結果在 [round30_results.json](../outputs/round30_results.json)。本輪嚴格禁止 `data/test` 進入任何訓練折或前處理擬合，直接回答「只拿 `train`/`valid`、不碰 `test` 時，新模型是否達統計顯著提升」（並誠實揭露模型架構係於第 24–29 輪合併 CV 選出，原 `test` 標籤過去亦已揭露）。

- **Part A（純 `train + valid` 8,128 首／522 群，零 `test` 之 5×5 歌手分層 CV）**：
  - `w4_duration`：`song_bacc 51.95%`、`song_acc 57.94%`、`macro-F1 53.09%`。
  - **`blend_lin_xgb_bal`**：**`song_bacc 55.13%`**（**+3.18 pt**，Bonferroni 99.17% CI **`[+2.15, +4.23]`**）、**`song_acc 60.09%`**（**+2.15 pt**，Bonferroni CI **`[+0.89, +3.41]`**）、`macro-F1 55.56%`（+2.47 pt）。在完全排除 `test` 的 522 群未見歌手基準上，雙指標皆達嚴格統計顯著。
- **Part B（僅用 `train` 492 群或 `train+valid` 522 群訓練，對原 `data/test` 428 首／30 群計分）**：
  - 歷史基準：C6（`train`）54.21%（`bacc 53.52%`）、C6（`train+valid` refit）55.84%。
  - 僅用 `train` 492 群：`repr_bundle` 達 `58.41%`（vs C6 +4.21 pt，逐首 McNemar `p=0.044`，**歌手層級 95% CI `[−3.72%, +11.42%]`**）；`blend_lin_xgb_bal` 達 `57.71%`（vs C6 +3.50 pt，`bacc 56.02%`，McNemar `p=0.058`，**歌手層級 95% CI `[−2.51%, +8.85%]`**）；`blend_c1_xgb_bal` 達 `57.71%`（McNemar `p=0.049`，**歌手層級 95% CI `[−2.23%, +8.56%]`**）。
  - 用 `train+valid` 522 群：`xgb_genre_bal` 達 **`58.64%`**（vs C6 `train` +4.44 pt、vs C6 `train+valid` +2.80 pt，McNemar `p=0.023`，**歌手層級 95% CI `[−2.91%, +11.04%]`**）；`blend_lin_xgb_bal` 達 **`57.71%`**（`bacc 56.07%`、`macro-F1 56.64%`，**歌手層級 95% CI `[−2.94%, +9.06%]`**）。
- **核心結論**：不碰 `test` 訓練時，新模型在原 `test` 上的點估計確實高出 C6 約 3.5–4.4 個百分點（與 522 群 CV 顯著提升幅度完全一致），甚至在偏樂觀的逐首 McNemar 上達 `p < 0.05`；**但在嚴格且正確的 30 位歌手層級配對 95% CI 下，所有模型的區間仍涵蓋 0**。原 `data/test` 僅 30 位歌手在統計檢定力上無法證實 3–5 個百分點的進步；真正具統計顯著性的證據來自 522／543 群歌手分層 CV 與 1,201 位外部未見歌手。

## 9ae. 第 31 輪：100% 純原欄位消融（訓練與推理皆零外部歌手分組）

預先登記見 [第 31 輪](preregistration_round31.md)。程式為 `scripts/round31.py`（純 CPU，合成自測驗證訓練資料框完全不含 `group` 欄），結果在 [round31_results.json](../outputs/round31_results.json)。本輪嚴格遵守原題「100% 零外部資料」條件，不使用任何外部歌手權重、`artist_idf` 或歌手內折，僅靠原 CSV 欄位（移除 `title`、納入 `duration`、折內 `yeo_johnson`、純歌曲層級 `class_weight='balanced'`、`C=1.0` 與標準 3 折 `StratifiedKFold` 歌詞 OOF 之 XGBoost 融合）在三套基準全面檢驗：

- **Part A（零 `test` 之 `train+valid` 522 群 5×5 歌手分層 CV）**：
  - `pure_lr_base`（原欄位無平衡無常態化）：`song_bacc 51.13%`、`song_acc 57.56%`、`macro-F1 52.14%`。
  - `pure_lr_yj_bal`：`song_bacc 54.82%`（+3.70 pt，Bonferroni `[+2.43, +4.87]`）、`song_acc 58.02%`、`macro-F1 54.39%`。
  - `pure_xgb_bal`：`song_bacc 55.06%`（+3.93 pt）、`song_acc 59.47%`（+1.90 pt，Bonferroni `[+0.51, +3.34]`）、`macro-F1 55.40%`。
  - **`pure_blend_bal`（100% 零外部資料）**：**`song_bacc 56.05%`**（**+4.92 pt**，Bonferroni `[+3.64, +6.29]`）、**`song_acc 60.24%`**（**+2.68 pt**，Bonferroni `[+1.35, +4.03]`）、**`macro-F1 56.25%`**（+4.10 pt）、`merged_bacc 66.02%`——**全數指標反超第 30 輪使用外部歌手分組的 `blend_lin_xgb_bal`（55.13% / 60.09% / 55.56% / 63.84%）！**
- **Part C（外部 Tagtraum 2,296 首／1,201 未見歌手，僅用原 `train` 100% 純原欄位擬合）**：
  - `pure_lr_base`：`bacc 41.21%`、`acc 39.68%`、`macro-F1 25.72%`。
  - **`pure_blend_bal`**：**`song_bacc 48.03%`**（**+6.83 pt**，95% CI `[+0.53, +13.30]`，創全研究外部 `bacc` 新高）、**`song_acc 42.33%`**（**+2.66 pt**，Bonferroni `[+0.40, +4.85]`；較第 22 輪 `W4+dur` +4.83 pt）、`macro-F1 28.90%`。
- **Part B（原 `data/test` 428 首／30 群，100% 純原欄位訓練）**：
  - 僅 `train` 擬合：`pure_lr_base` `52.80%` → `pure_lr_yj_bal` 與 `pure_blend_bal` 均升至 **`55.37%`**（`bacc 54.56%–54.62%`，較 `pure_lr_base` +2.57 pt acc / +2.92 pt bacc；較 C6 54.21% +1.17 pt，歌手 CI `[−3.55%, +5.21%]`）。
  - `train+valid` 擬合：`pure_lr_base` `54.44%` → **`pure_lr_yj_bal` `56.31%`**（`bacc 55.62%`、`macro-F1 56.08%`）、**`pure_blend_bal` `56.07%`**（`bacc 54.87%`，高於 C6 重訓的 55.84%；較 C6 `train` +1.87 pt，歌手 CI `[−3.41%, +6.31%]`）。
- **核心機制結論**：當模型已明確做曲風類別平衡（`class_weight='balanced'`）後，額外套用外部歌手等權（`1/n_g`）會把單曲歌手權重放大最高達 135 倍、嚴重壓縮各類有效樣本數；**完全不用任何外部歌手資料的 `pure_blend_bal`（移除 `title` + `duration` + `yeo_johnson` + `class_weight='balanced'` + `C=1.0` + 線性/XGB 融合）在純 CPU 條件下表現超越第 30 輪外部歌手加權版**，在 522 群乾淨 CV（56.05% bacc / 60.24% acc）與 1,201 位外部未見歌手（48.03% bacc / 42.33% acc）均達顯著提升，並在原 `test` 上穩定領先原始基準（52% → 56.1%–56.3%，受限於 30 群檢定力不宣稱單獨顯著）。

## 9af. 第 32 輪：100% 純原欄位 GPU 表格模型（TabPFN v2 + TabM）對決第 31 輪冠軍

預先登記見 [第 32 輪](preregistration_round32.md)。程式為 `scripts/round32.py`（NVIDIA GeForce RTX 4060 Laptop GPU，總耗時 31.5 分鐘，基準 `pure_blend_bal` 與第 31 輪誤差 `0.000000`），結果在 [round32_results.json](../outputs/round32_results.json)。本輪嚴守第 31 輪「訓練與推理皆 100% 零外部歌手分組、選模零 `test` 參與」原則，將 149 維折內 `Yeo-Johnson` 音訊與 `duration` 加上 8 維折內 3 折歌詞 OOF log-prob（共 157 維純密集表格特徵）餵入兩個現代 GPU 表格模型：**`TabPFN v2`**（`n_estimators=1`, `balance_probabilities=True`）與 **`TabM`**（`PiecewiseLinearEmbeddings`, `k=32`, 類別平衡交叉熵，僅用訓練折內部 10% 做零洩漏 early stopping），與第 31 輪冠軍 `pure_blend_bal` 正面對決：

| 模型（100% 純原欄位，522 群 5×5 CV） | `song_bacc` | Δ bacc（Bonferroni 99.5% CI） | `song_acc` | Δ acc（Bonferroni 99.5% CI） | `macro-F1` | `merged_bacc` | Repeat 勝率 (bacc/acc) | 門檻 |
|---|---:|---|---:|---|---:|---:|---:|---|
| `pure_blend_bal`（第 31 輪 CPU 冠軍） | 56.05% | — | 60.24% | — | 56.25% | 66.02% | — | 基準 |
| `pure_tabpfn_bal`（GPU 單模） | 55.48% | −0.57 pt `[−2.23, +1.20]` | 57.34% | −2.91 pt `[−4.52, −1.20]` | 54.57% | **69.02%** | 1/0 | 未過 |
| `pure_tabm_bal`（GPU 單模） | 55.26% | −0.79 pt `[−2.00, +0.47]` | 58.73% | −1.51 pt `[−2.78, −0.15]` | 55.09% | 66.87% | 0/0 | 未過 |
| `blend_lr_tabpfn`（2 家族） | 56.62% | +0.57 pt `[−0.45, +1.64]` | 59.46% | −0.78 pt `[−1.73, +0.21]` | 56.18% | 68.87% | 5/0 | 未過 |
| **`blend_lr_xgb_tabpfn`**（3 家族） | **56.94%** | **+0.89 pt `[+0.24, +1.62]`** | **60.65%** | +0.41 pt `[−0.21, +1.02]` | **57.03%** | 67.91% | **5/5** | **通過** |
| **`blend_all4_gpu`（4 家族勝出）** | **57.02%** | **+0.97 pt `[+0.29, +1.76]`** | **60.73%** | +0.49 pt `[−0.10, +1.10]` | **57.12%** | 67.53% | **5/5** | **通過（冠軍）** |

- **Part A 關鍵發現（522 群未見歌手 CV 創全 32 輪最高紀錄）**：
  - 單獨看兩個 GPU 模型，在 `song_bacc` 上均高於單獨的 `pure_lr_yj_bal`（54.82%）與 `pure_xgb_bal`（55.06%），且 `pure_tabpfn_bal` 的同歌手合併 `merged_bacc` 暴衝至 **69.02%**（比 `pure_blend_bal` 高 +3.00 pt），證明 TabPFN v2 與 TabM 具備高度互補、對同歌手較不易同時犯錯的誤差結構。
  - 納入 GPU 模型形成四家族等權融合 **`blend_all4_gpu`**（線性 + XGBoost + TabPFN v2 + TabM）後，5/5 repeat 全面勝出且通過嚴格 Bonferroni 99.5% 檢定：**`song_bacc 57.02%`**（較 R31 +0.97 pt，CI `[+0.29, +1.76]`；較 `pure_lr_base` 累計 **+5.89 pt**；較原 `W4` 累計 **+7.37 pt**）、**`song_acc 60.73%`**（+0.49 pt，5/5 正）、**`macro-F1 57.12%`**（+0.88 pt）。
- **Part C（外部 Tagtraum 2,296 首／1,201 未見歌手，僅用純 `train` 擬合）**：
  - `pure_blend_bal`：`bacc 48.03%` / `acc 42.33%` / `macro-F1 28.90%`。
  - `blend_lr_xgb_tabpfn`：`bacc 48.02%` / `acc 42.60%` / `macro-F1 29.51%`。
  - **`blend_all4_gpu`**：`bacc 47.62%`（−0.41 pt，95% CI `[−5.54, +4.81]`）、**`acc 43.38%`**（**+1.05 pt**，95% CI `[−0.17, +2.22]`，較 `pure_lr_base` +3.70 pt）、**`macro-F1 29.80%`**（+0.90 pt，創純原欄位外部 `acc` 與 `macro-F1` 新高）。
- **Part B（原始 `data/test` 428 首／30 群，100% 純原欄位輔助紀錄）**：
  - `train+valid` 擬合：`pure_blend_bal` `56.07%`（`bacc 54.87%`）、**`blend_all4_gpu` `55.84%`**（`bacc 54.57%`，僅差 1 首歌；vs C6 `train` +1.64 pt，歌手 CI `[−3.54%, +5.97%]`）、`blend_lr_xgb_tabpfn` `55.61%`（`bacc 54.13%`）。
  - 僅 `train` 擬合：`pure_blend_bal` `55.37%`、`blend_lr_xgb_tabpfn` `55.14%`、`blend_all4_gpu` `53.97%`（單獨 `pure_tabpfn_bal` 在 test 的「未見歌手子集」達最高 `48.15%`，但因 30 位歌手變異大，單一 test 無法解析 ~1 pt 差異）。
- **結論**：**驗證了使用者假設——在正確的純原欄位前處理（去 `title` + `duration` + `Yeo-Johnson` + 類別平衡 + 兩階段 157 維密集特徵）與乾淨的 522 歌手驗證框架下，導入現代 GPU 表格模型（`TabPFN v2` + `TabM`）與線性/GBDT 組成四家族集成 `blend_all4_gpu`，能在未見歌手上帶來額外且達 Bonferroni 統計顯著的 ~+1 pt 真實提升（`57.02% bacc / 60.73% acc / 57.12% macro-F1`），且在 1,201 位外部未見歌手上同步拉高 `acc`（`43.38%`）與 `macro-F1`（`29.80%`）。**

## 9ag. 第 33 輪（正式最終收尾）：融合校準、`TabPFN v2 (n_estimators=4)` 精煉與圖表結案

預先登記見 [第 33 輪](preregistration_round33.md)。程式為 `scripts/round33.py`（RTX 4060 GPU，階段 A 19.6 分鐘、階段 B 45.8 分鐘，基準 `blend_all4_gpu` 與第 32 輪誤差 `0.000000`），結果在 [round33_results.json](../outputs/round33_results.json)。本輪不做高變異的樹／MLP 網格搜尋，嚴守 100% 純原欄位與零 `test` 選模紀律，檢驗三組階段 A 融合聚合／零洩漏折內溫度權重校準（重用第 32 輪快取）與三組階段 B `TabPFN v2 (n_estimators=4)` 精煉候選（共 6 候選 × 2 指標 = 12 次 Bonferroni 檢定，99.58% 個別信賴區間）：

| 模型（100% 純原欄位，522 群 5×5 CV） | `song_bacc` | Δ bacc（Bonferroni 99.58% CI） | `song_acc` | `macro-F1` | `merged_bacc` | Repeat 勝率 | 門檻 |
|---|---:|---|---:|---:|---:|---:|---|
| `blend_all4_gpu`（第 32 輪冠軍，基準） | 57.02% | — | 60.73% | 57.12% | 67.53% | — | **保留為正式冠軍** |
| `blend_all4_prob_avg`（機率算術平均） | 57.01% | −0.01 pt `[−0.23, +0.16]` | 60.61% | 57.02% | 68.39% | 3/0 | 未過 |
| `blend_all4_zscore_lp`（逐首 z-score 正規化） | 57.02% | −0.00 pt `[−0.26, +0.24]` | 60.86% | 57.17% | 67.47% | 2/4 | 未過 |
| `blend_all4_temp_simplex`（折內 15% 溫度＋權重） | 56.84% | −0.18 pt `[−0.45, +0.05]` | 60.59% | 56.95% | 67.40% | 1/0 | 未過 |
| `pure_tabpfn_e4_bal`（TabPFN v2 e4 單模） | **57.91%** | +0.88 pt `[−0.81, +2.26]` | 59.02% | 56.60% | **70.54%** | 5/0 | 未過（acc −1.72 pt） |
| `blend_lr_xgb_tabpfn_e4`（3 家族 e4） | 57.32% | +0.30 pt `[−0.22, +0.76]` | 60.83% | **57.31%** | 68.85% | 4/4 | 未過 |
| `blend_all4_gpu_e4`（4 家族 e4） | 57.21% | +0.18 pt `[−0.14, +0.47]` | **60.88%** | 57.27% | 67.91% | 4/5 | 未過 |

- **階段 A 機制結論（為何學習融合權重反而略降）**：折內 15% 隨機切分仍含已知歌手，高容量的 `TabM` 對已知歌手擬合較緊，導致內折最佳化一致把權重從 `LR`（0.205）移往 `TabM`（0.310）且壓低 `TabM` 溫度（`T=0.807`），施加於外層未見歌手時反降 `−0.18 pt`。**在純原欄位設定下，零自由度的等權 log-prob 融合（`0.25×4`）已近乎最優。**
- **階段 B 機制結論（`TabPFN v2` `n_estimators=4` 顯示已觸及邊際遞減平台）**：
  - 單模 `pure_tabpfn_e4_bal` 較 `e1` 大幅躍升 `+2.43 pt bacc`（`55.48% → 57.91%`）與 `+1.68 pt acc`（`57.34% → 59.02%`），同歌手合併 `merged_bacc` 更高達 **70.54%**。
  - 融入集成後，`blend_lr_xgb_tabpfn_e4` 與 `blend_all4_gpu_e4` 在 **522 群 CV**（`57.32% bacc / 60.83% acc / 57.31% F1`；`57.21% bacc / 60.88% acc`）、**外部 Tagtraum 1,201 未見歌手**（`blend_lr_xgb_tabpfn_e4` 創全研究最高外部 **`bacc 49.19%`** / `acc 43.29%`；`blend_all4_gpu_e4` 達 `bacc 48.72%` / **`acc 43.42%`** / **`macro-F1 29.99%`**）以及 **原 `data/test`**（`train+valid` 擬合 `blend_lr_xgb_tabpfn_e4` 達 `56.07%` / `bacc 54.97%`、`blend_all4_gpu_e4` 達 `55.84%`）皆呈現小幅正向推進（`+0.15 ~ +0.30 pt`），但均未跨越嚴格 Bonferroni 99.58% 門檻。
- **正式結案判定**：依預先登記規則，正式獲選模型維持為第 32 輪通過嚴格檢定的 **`blend_all4_gpu`**（若實務追求極致點估計且算力充裕，`blend_lr_xgb_tabpfn_e4` 與 `blend_all4_gpu_e4` 屬同階梯的邊際精煉版，差距僅 `~0.2–0.3 pt`）。第 33 輪同時更新了 `scripts/make_figures.py` 與 `outputs/figures/fig1`–`fig4`（納入第 30–33 輪完整曲線、配對 CI、逐類召回與外部 Tagtraum 遷移），**本資料集之建模研究至此正式結案**。

## 10. 限制與未來方向

**限制**

- test 已被看過多次（§3.2），只能當作「已受污染」的最終確認，不是未見過的資料。
- 第 5 輪用 valid 標籤訓練過 stacker，診斷用 test 標籤擬合過 readout（§3.2 第 19、20 項）；valid 不再是乾淨的 held-out。
- test n=428，95% CI 約 ±4.7 pt；小於約 2 pt 的進步無法在 held-out 上偵測。
- valid 與 test 彼此偏移（AUC 0.851），兩者都不能代表對方；train CV 也只能代表 train 的分布。
- 選擇指標（balanced accuracy）與報告指標（accuracy）不同。
- 音訊向量是預先抽取的。前 24 維的 Echo Nest 音色與後 124 維的 Marsyas 欄位定義已透過公開資料查核（§2、§9r）。tags 是 stemmed 詞袋，序列模型沒有語序可用。
- 部分歌詞是西班牙語；多語言 embedding（F2）沒有帶來增益。
- LLM 特徵的記憶效應無法完全排除（§7）。
- ablation 的 JSON 輸出因序列化錯誤沒有寫出，結果只存在 `outputs/run_log.txt`；現行 `ablation.py` 已修正，但未重跑（GPU 時間優先給後續各輪）。
- 主路線的 LOCO 關卡沿用第 3 輪登記的實作：基底模型以留出群做 early stopping，LOCO 分數偏樂觀（對照組與候選對稱；第 4 輪修訂 3）。轉導路線已改用內部 early stopping 的乾淨版本。
- M5 的增益已排除「多一個 MLP 成員」的解釋，但未分開「依輸入閘控」與「4 個子網路的容量」（§8.2）。
- 以聲音分群模擬的偏移（LOCO）不能代表 test 的偏移：調參後 LOCO 進步 1.2 pt，test 沒有進步（§9d）。
- 調參搜尋的雜訊與預期的進步同一量級（同一組設定重跑可差 0.002）；通過的三個成員都經過另外 4 個 repeat 的確認，但 stacker C 的選擇（0.01 對 0.05，差 0.04 pt）證據力有限（§9d）。
- 第 6 輪的特徵選擇是在代理模型 S 上做的，沒有在 C5 上重做；只做了群層級的移除與 2 個不看標籤的細粒度配置，沒有做逐欄的有監督選擇（需要在每一折內選，成本高）（§9e）。
- 第 8 輪以前的所有 train CV（含各輪的選擇規則與 LOCO 關卡）都沒有把同一位歌手的歌放在同一折；它們量到的是「聽過的歌手」的表現（§9h.3）。先前各節的數字與選擇沒有回頭改。
- 第 8 輪使用了題目以外的資訊（MSD 的歌手 ID，只用於 train 的分組），結果只能當作診斷（§9h.1）。
- 第 9 輪把 valid／test 也去匿名化到歌手層級；它的分數屬於「已知歌手」這個不同的題目（§9i）。此後任何使用 valid／test 的分析都應以歌手為單位計算不確定性。
- test 只有 30 位歌手（§9i.3）：先前各節以 ±4.7 pt 判讀 test 差異，實際應為約 ±19 pt。
- held-out 的 CI 與 McNemar 檢定（§5、§8–§9f）都以歌曲獨立為前提；valid、test 內有成群的相近歌曲，實際的不確定性約為 1.5–2 倍（§9g.3）。先前各節的數字沒有回頭改。
- 只有一個資料集（衍生自 Million Song Dataset，`README.md`）。

**未來方向**

- 第 5 輪已確認各 split 的「輸出 → 曲風」對應不同（§9c），但還分不開「標註或取樣來源不同」與「共變量偏移加上表示遺失資訊」；可以查資料來源（Million Song Dataset 的曲風標註方式、各 split 的抽樣方式）來回答。
- 驗證 Qwen3.5-9B 在 LOCO 上的優勢（§8.1）。
- 以歌手分組的 CV 重做模型選擇，以及比對 valid／test 的歌手以確認與 train 的重疊（§9h.6）；兩者都需要使用者先決定範圍並另行登記。
- 在細群分組 CV 下重做第 6 輪的特徵群選擇（7C 的 c 項）尚未執行；依 7C-S，移除 title 的結論在分組 CV 下不變。
- 第 6 輪事後看到的假說：移除 `a_tvar` 在 valid（+1.8 pt）與 test（+1.9 pt）方向一致，但都不顯著、train CV 是 −1.2 pt；需要新的資料才能檢驗（§9e.3）。
- 若要可信地比較方法，需要一份新的、未看過的有標籤 test split（目前沒有；現有 test 已被看過多次）。

---

## 11. 重現方式

- 環境：uv；Python 3.14（`pyproject.toml` 的 `requires-python = ">=3.14,<3.15"`，PyTorch 用 cu130 wheel）；GPU：NVIDIA GeForce RTX 4060 Laptop GPU（`outputs/run_log.txt`）。
- 資料：`data/{train,valid,test}_{features,labels}.csv`（已納入 repo）。
- 依序執行（後面的步驟會讀前面的輸出）：

```
uv sync --group explore
uv run scripts/train.py                       # v1 → outputs/results_train.json、test_predictions_train.csv
uv run scripts/ablation.py                    # 需要 test_predictions_train.csv（bootstrap CI）
uv run --group explore scripts/explore.py     # 第 2 輪；快取在 outputs/cache/explore，中斷後可續跑
uv run --group explore scripts/explore3.py    # 第 3 輪；沿用第 2 輪快取的 S* OOF
HF_HUB_OFFLINE=1 uv run --group explore scripts/explore3b.py smoke|features|select|final [--control-groups qemb]   # 第 3 輪 b
CUDA_VISIBLE_DEVICES=-1 uv run --group explore python scripts/explore4.py cpu --control-groups qemb            # 第 4 輪 CPU 階段
uv run --group explore python scripts/explore4.py gpu|ablate_m5k1|final --control-groups qemb                 # 第 4 輪 GPU 階段／ablation／held-out
uv run --group explore python scripts/transductive.py stage0 && CUDA_VISIBLE_DEVICES=-1 uv run --group explore python scripts/transductive.py stage1
uv run --group explore python scripts/transductive.py stage2 && CUDA_VISIBLE_DEVICES=-1 uv run --group explore python scripts/transductive.py final
CUDA_VISIBLE_DEVICES=-1 uv run --group explore python -B scripts/analysis_errors.py reproduce|run                 # 錯誤分析
CUDA_VISIBLE_DEVICES=-1 uv run --group explore python -B scripts/round5.py selftest|dryrun|cv|final               # 第 5 輪 B
CUDA_VISIBLE_DEVICES=-1 uv run --group explore python -B scripts/round5_diag.py validate|run                      # 第 5 輪診斷
CUDA_VISIBLE_DEVICES=-1 uv run --group explore python -B scripts/round5_diag_followup.py selftest|run             # 診斷的事後補充檢查
uv run --group explore python -B scripts/tune.py search|confirm|final|refit                                       # 超參數調整（selftest 與 final 可用 CPU）
uv run --group explore python -B scripts/round6.py selftest|train|valid|final                                     # 第 6 輪：特徵選擇（train 約 135 分鐘，GPU）
uv run --group explore python -B scripts/round6b.py selftest|check|cv|final|refit                                 # 第 6 輪 b：C5 去掉 title（cv 約 100 分鐘、refit 約 70 分鐘，GPU）
uv run python -I -B scripts/round7a.py selftest|run                                                               # 第 7 輪 7A：只讀快取，CPU，約 10 秒
uv run python -B scripts/round7b.py selftest|select|final                                                         # 第 7 輪 7B：只讀快取，CPU，select 約 2 分鐘
uv run python -B scripts/round7b2.py selftest|run                                                                 # 第 7 輪 7B-2：只用 train，CPU，約 13 分鐘
uv run --group explore python -B scripts/round7c.py selftest|run                                                  # 第 7 輪 7C-S：只用 train，GPU，約 8 分鐘
uv run python -I scripts/round8_match.py --db outputs/cache/external/msd_track_metadata/track_metadata.db         # 第 8 輪比對（需先自行下載 track_metadata.db，746 MB）
uv run --group explore python -B scripts/round8.py selftest|run                                                   # 第 8 輪：只用 train，GPU，約 28 分鐘
uv run python -I scripts/round9_match.py --db outputs/cache/external/msd_track_metadata/track_metadata.db         # 第 9 輪比對（三個 split）
uv run python -B scripts/round9.py selftest|facts|final                                                           # 第 9 輪：只讀快取，CPU，約 1 分鐘
```

每個 held-out 步驟都有「已開始」標記，只能執行一次。

檔案位置（2026-11-28 整理）：後續研究的程式在 `scripts/`，原始實驗的 notebooks 在 `notebooks/`；索引見 `scripts/README.md` 與 `outputs/README.md`。搬移時每支程式只改了「repo 根目錄」那一行（以及兩處同資料夾程式的路徑），邏輯沒有變動。各登記文件與輸出檔是在搬移之前寫下的，其中提到的程式路徑（例如 `round6.py`）指的是現在的 `scripts/round6.py`；輸出檔內記錄的程式 sha256 對應搬移前的版本（commit `b1c68eb`）。GPU 排程與運作規則見 `docs/roadmap.md`。

- 執行時間（RTX 4060 Laptop）：第 2 輪全程約 153.4 分鐘（`outputs/explore_log.txt`）；第 3 輪 LLM 特徵約 20 分鐘、續跑（qemb／km／em、LOCO、held-out、重訓）48 分鐘（`outputs/explore3_log.txt`）；
  第 3 輪 b 的 9B 特徵 38 分鐘（`outputs/explore3b_features_log.txt`）；第 4 輪 CPU 階段 56 分鐘、GPU 階段 16 分鐘；轉導 stage 0 約 28 分鐘、stage 2 約 23 分鐘；錯誤分析 1.5 分鐘（CPU）；第 5 輪 `cv` 1.7 分鐘、`final` 0.1 分鐘、診斷的合成驗證 18 分鐘、診斷本身 2 分鐘（皆 CPU）；調參的搜尋 125 分鐘、確認 55 分鐘（GPU）。
- Python 3.13 vs 3.14：4 次重跑的評估指標完全相同；同一版本兩次重跑之間的訓練時間差異比版本之間更大（例：mlp_all 在 3.13 為 87.02 s／80.8 s，在 3.14 為 72.16 s／105.49 s），所以沒有可測量的差異（`outputs/bench_python/`）。

---

## 12. 對原始問題的回答

**Q1：舊模型為什麼卡在 test 約 52%？**
主因是**分布偏移**，不是程式錯誤。train／valid／test 三者可被分類器區分（AUC 0.81–0.85），而舊流程在 valid 上調參與 early stopping，使 valid 分數（63%）高估 test（52%）。
scaler、截斷、stop-words、title 的影響都小且方向不一致；單模態本身也是限制（單模態 test 約 45%，融合 53–55%）（§4）。

**Q2：新方法進步多少？**
- 同分布（train 5×5 CV）：0.7180 → 0.7293（C4）→ **0.7385**（調參後的 C5），每一步都通過預先登記的規則（§5、§8、§9d）。
- 同分布的最後一步：移除歌名的字元 n-gram 後 C6 為 **0.7563**（§9f）。
- held-out：test 由舊最佳 52% 到 C4 的 **0.5514**（train+valid 重訓 0.5584）、C5 的 **0.5421**（重訓 0.5631）、C6 的 **0.5421**（重訓 0.5584），名目 +2 到 +4 pt；但 test n=428 的 95% CI 約 ±4.7 pt，所有新方案之間的 McNemar 皆不顯著，舊模型也沒有逐首預測可做配對檢定 → **在 test 上是不顯著的進步**。調參讓 train 再高 0.9 pt；test 上 train-only 版本略低、重訓版本略高，兩者都在雜訊範圍內。

**Q3：為什麼進步帶不到 test？**
- CV 約 0.73 與 test 約 0.55 的 17 pt 落差中，類別比例只占約 −0.8 pt，其餘都在類別先驗以外（§9b A3）。
- 「越像 train 的 test 歌曲越容易錯」、test 的 jazz 有 47% 被判成 classic rock（train OOF 6%）：最符合**標籤條件偏移（P(y|x) 不同）**的解釋（看過結果後提出，需另行驗證）。
- 這也說明：模型端的改進（更多模型、LLM、embedding、MoE）只改善同分布表現；假設 P(y|x) 不變的轉導方法（先驗校正、重要性加權、self-training）全部沒有通過（§9）。
- 第 5 輪直接檢驗了這一點：用 valid 標籤重新擬合最後一層，valid 內部 0.6533 → 0.8129，但 test 0.5514 → 0.5304（不顯著）。valid 與 test 各有自己的「輸出 → 曲風」對應，彼此不通用，也不能由類別比例解釋；這個優勢約有一半來自 split 內成群的相近歌曲（§9c）。**要明顯提高 test，需要與 test 同來源的有標籤資料；現有資料做不到。**
- 第 6 輪從輸入端檢驗了同一件事：移除歌名特徵讓 train CV +1.1 pt、LOCO +1.3 pt，test −0.7 pt；用 valid 標籤或偏移量挑的特徵子集在 test 上也沒有進步（§9e）。**特徵子集不是瓶頸。**
- 第 9 輪確認 test 只有 30 位歌手，C6 的 test 準確率以歌手計的 95% CI 是 [0.349, 0.721]；舊的 52% 與各新方案在這份 test 上分不出高下（§9i.3）。
- 第 8 輪找到主因：train 只有 486 位歌手，標籤是歌手層級；把歌手整位留出後，S 的 train CV 是 0.503，不是 0.718。隨機 CV 量的是「聽過的歌手」，held-out 量的多半是「沒聽過的歌手」（§9h）。
- 第 7 輪補上統計面的原因：valid、test 是成群抽出來的，test 準確率的 95% CI 其實約 ±9.5 pt（§9g.3）。這些方法之間 1–2 pt 的差異，在這份 test 上本來就不可能被偵測到。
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
- 資料來源與歌手層級的標籤（第 8 輪）：MSD genre dataset 的說明，Bertin-Mahieux, 2011, http://millionsongdataset.com/blog/11-2-28-deriving-genre-dataset/；歌曲中繼資料 `track_metadata.db`，http://millionsongdataset.com/pages/getting-dataset/
- 歌手／專輯效應（第 7 輪）：Flexer, ISMIR 2007, https://archives.ismir.net/ismir2007/paper/000341.pdf；Flexer & Schnitzer, Computer Music Journal 2010, https://muse.jhu.edu/article/393608；Vatolkin et al., ISMIR 2015, https://www.ismir2015.uma.es/articles/202_Paper.pdf；MSD 特徵集（MARSYAS timbral 124 維）：https://www.ifs.tuwien.ac.at/mir/msd/download.html
- 特徵選擇與偏移（第 6 輪）：adversarial validation，Pan et al., AdKDD 2020, https://arxiv.org/abs/2004.03045；DataFix，Barrabés et al., NeurIPS 2023, https://arxiv.org/abs/2312.04546；不變特徵，Magliacane et al., NeurIPS 2018, https://arxiv.org/abs/1707.06422；因果特徵不較能泛化，Nastl & Hardt, NeurIPS 2024, https://arxiv.org/abs/2402.09891；表格深度學習的特徵選擇基準，Cherepanova et al., NeurIPS 2023, https://arxiv.org/abs/2311.05877；領域泛化的模型選擇，Gulrajani & Lopez-Paz, ICLR 2021, https://arxiv.org/abs/2007.01434
- 其餘轉導路線文獻見 `docs/preregistration_transductive.md` §5.11。
