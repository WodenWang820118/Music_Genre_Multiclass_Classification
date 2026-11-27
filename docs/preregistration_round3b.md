# 預先登記：第三輪 b（Qwen3.5-9B zero-shot）

登記時間：2026-11-27 10:35 (+08:00)，在 Qwen3.5-9B 對任何一首歌做出真正的預測之前寫下。
修訂：2026-11-27 10:55，只補上 Windows commit charge 的實測與對應的開始條件、退路 0、讀檔方式（同樣未產生任何預測）。
寫下之前只做過 CPU 上的可行性檢查（見第 3 節）：讀 config 與 safetensors 標頭、tokenizer、meta device 上建模型、
隨機權重的單層剖析，以及在 CPU 上載入前 4 層的真實權重（bf16 一次、NF4 一次；這是唯一碰到真實權重的地方），
並用 bf16 的 4 層對 3 首 train 歌做一次前向傳遞以確認程式能跑；這 3 筆輸出只檢查形狀與是否有限，
**未看數值、未與標籤比較**（只有 4 層，輸出也不具意義）。

使用者要求（2026-11-26）：「我的意思是 qwen3.5 9b」。

## 1. 登記當下已看過的資訊

- 第一、二輪的所有 valid/test 結果（`outputs/results_train.json`、`outputs/explore_results.json`）。
- 第二輪結論：選中 S\* = text_lr + xgb_audio + mlp_F0 + xgb_stack_F0 + TabM + TabPFN（巢狀 CV 0.7248）。
- 第三輪**只看過 train 上的結果**（未看任何第三輪 held-out）：
  - `+llm`（Qwen3-4B-Instruct-2507，4-bit NF4）**未通過**：[0.7237, 0.7205, 0.7273, 0.7219, 0.7225]，平均 0.7232，
    只在 1/5 個 repeat 贏 S\*（[0.7235, 0.7214, 0.7324, 0.7221, 0.7249]，平均 0.7248）。
  - Qwen3-4B zero-shot（只給 tags）train acc 0.233 / bal-acc 0.224（隨機 0.125）；輸出偏向 pop/folk/soul。
  - 記憶檢查（`N_DIAG=2000` 子集）：tags-only 0.2435 → tags+title 0.2825（+3.9 pt）。
  - k-means loss 65.44 vs e-means 67.36。`+qemb`、`+km`、`+em` **尚未執行**，因此第三輪的選定結果 C3 尚未知。
  - 4B smoke：峰值 3.54 GiB，全部 10,556 個 prompt 約 19.6 分鐘（log 第 0.4–20.0 分）。
- 本文件第 3 節的 CPU 可行性數字（全部與準確率無關）。

## 2. 研究問題與對照組

- 問題：較大、較新的 LLM（9.65B、混合 linear attention）只看歌詞 tags 的 zero-shot 曲風判斷，
  是否能在 C3 之上提供額外資訊？（4B 在 S\* 之上沒有。）
- **對照組 C3 = 第三輪選定的模型**（`outputs/explore3_results.json` 的 `summary.selected`；第三輪沒有任何候選通過時 C3 = S\*）。
  因為 4B 的 `+llm` 未通過，C3 不會含 `llm`，所以 9B 對 **C3** 比較，而不是對 S\*+llm。
  C3 的 OOF 直接用第三輪的快取（同一組 fold）。
- 第三輪尚未結束時可以用 `--control-groups` 先跑「暫定」版本（結果檔標記 `control_confirmed: false`）；
  **只有 C3 由第三輪結果檔確認後的那次執行才算數**。若 C3 ≠ 暫定值，以正確的 C3 重跑。

## 3. CPU 可行性檢查結果（2026-11-27，不用 GPU、不載入完整權重）

證據來源：`config.json`、`model.safetensors.index.json`、4 個分片的 safetensors 標頭、transformers 5.24.1 與
bitsandbytes 0.50.2 的原始碼、`explore3b.py dryrun` 的輸出。

| 項目 | 結果 |
|---|---|
| 架構 | `Qwen3_5ForConditionalGeneration`；文字部分 hidden 4096、32 層、vocab 248,320、`tie_word_embeddings=false`、head_dim 256（16 q / 4 kv heads，attention output gate）。layer_types：24 層 Gated DeltaNet（linear attention，16 key / 32 value heads × 128，conv kernel 4）＋ 8 層 full attention（第 3, 7, …, 31 層）。另有 27 層 vision encoder 與 1 層 MTP head |
| 參數量（標頭） | 總計 9.6531 B = 語言模型各層 6.9196 B ＋ embed_tokens 1.0171 B ＋ lm_head 1.0171 B ＋ vision 0.4560 B ＋ MTP 0.2433 B；全部 BF16（僅 3,840 個 F32：A_log、linear_attn.norm） |
| 只載入文字部分 | 可以。transformers 的 `AutoModelForCausalLM` 把 `qwen3_5` 對應到 `Qwen3_5ForCausalLM`（原始碼註記 "VLM compatibility"），config 換成 `get_text_config()`，權重以 PrefixChange 把 `model.language_model.*` 改名為 `model.*`；`model.visual.*`、`mtp.*` 為 unexpected 而忽略。meta device 檢查：427 個 key 全部對上、缺 0 個 |
| 哪些被量化 | bnb 4-bit 只把 `nn.Linear` 換成 `Linear4bit`；預設 `modules_to_not_convert = ['lm_head']`（保持 bf16）；`nn.Embedding`、Conv1d、norm、A_log 不量化。NF4 blocksize 64、absmax 為 fp32（未開 double quant，與第三輪相同）→ 0.5625 byte/參數 |
| 各層 NF4 大小 | 6.9185 B 個 Linear 權重 → **3.62 GiB**（double quant 3.32 GiB）。CPU 實測：前 4 層 NF4 載入 31 個 `Linear4bit`、共 464 MiB → ×8 = 3.63 GiB |
| 權重放 GPU 的四種情境 | A 多模態類別＋完整 lm_head **7.66 GiB**；B 純文字＋完整 lm_head **7.42 GiB**；C 純文字＋lm_head 只留 8 列 **5.52 GiB**；D = C ＋ embedding 放 CPU **3.63 GiB** |
| activation（batch 8） | fp32 的 delta-rule 工作集：8×400 token 約 0.68 GiB、8×600 約 0.98 GiB、8×1063 約 1.7 GiB；MLP 中間值 8×400 約 0.22 GiB。以「每批 ≤ 4096 token」限制後約 1.0 GiB。對照：4B 權重 2.63 GiB、實測峰值 3.54 GiB → 約 0.9 GiB，量級一致 |
| 估計峰值 | D：約 4.7 GiB（allocated）＋ CUDA context 約 0.4 GiB；C：約 6.5 GiB ＋ context。顯示卡 8 GB（7.996 GiB）且另一個 session 有時也在用 → A、B 不可行，C 只有 GPU 閒置時可行，**採用 D** |
| lm_head 切片 | `explore3.llm_scores` 取 `logits[:, letter_ids]` 後只對這 8 個 logit 做 `log_softmax`，其他 248,312 列不影響特徵 → 只讀 lm_head 第 32–39 列（依檔頭 offset 直接讀）再 `F.linear(h, W8)`，數學上相同。dry run：與完整 lm_head 區塊在這 8 個 id 上的差 = 0 |
| tokenizer | `Qwen3_5Tokenizer`；A–H = token 32–39，皆為單一 token；prompt 後面接字母時 tokenization 恰為「prompt ids ＋ [字母 id]」；不加 BOS |
| chat template | 支援 `enable_thinking=False`（模型 README 的官方非思考模式），生成提示結尾為 `<|im_start|>assistant\n<think>\n\n</think>\n\n`，下一個 token 就是答案字母。（4B Instruct-2507 的結尾是 `<|im_start|>assistant\n`；chat 外框本來就依模型而異，使用者訊息內的 PROMPT 完全相同） |
| prompt 長度 | train 歌 0–2：167、248、228 token（4B：162、242、222）。train 全部：平均 264.7、p95 388、最大 1063；依字元長度排序、每批 8 首並套用 4096 token 上限 → 971 批（22 批被切小）、209 萬 padded token；記憶檢查 tags+title：平均 272.9、56.3 萬 padded token；9B/4B token 比 1.018 |
| linear attention | `fla`、`causal_conv1d` 不存在時，transformers 自動改用純 PyTorch 的 `torch_chunk_gated_delta_rule`（chunk 64、fp32、`solve_triangular`）與 `F.conv1d`，並印出警告。left padding：padding 位置的輸入被歸零 → 遞迴狀態在 padding 上保持 0，結果與不 padding 相同 |
| Windows commit charge（RAM ＋ page file） | 測試期間系統可用 commit 只有 8–12 GiB（上限約 55–59 GiB，被其他程式占用），一度降到 0.1 GiB，dry run 因此出現 segfault / os error 1455。實測：safetensors 預設 mmap 回傳整個分片的零複製 view（關閉後使用會崩潰），開啟時保留整個 5 GB 分片的 commit；`pread` 讀一列也要 0.64 s、峰值 6.4 GiB；transformers 在 Windows 上以 `pread` 開啟分片，開一個 5.3 GB 分片峰值 6.5 GiB、開著時保留 1.5 GiB。dry run（4 層）整個程序峰值 7.78 GiB（函式庫基線 2.4 GiB）。→ 自己讀的部分改為依 offset 直接讀 bytes；正式載入預估峰值約 8–9 GiB，常駐約 5 GiB（含 CPU embedding 1.9 GiB） |
| 速度估計 | CPU 剖析（隨機權重、8×400）：一層 linear attention 約 401 個 aten op、1.82 s；一層 full attention 190 個、1.40 s。4B：約 280 萬 padded token、19.6 分鐘。9B：矩陣乘法 6.92/3.63 = 1.90 倍 × token 1.03 倍，加上 delta-rule 的 fp32 記憶體流量（估每批 0.2–0.3 s）與 kernel 啟動 → **約 2.3–3 倍，45–60 分鐘**（悲觀 1.5–2 小時），另加載入 2–5 分鐘。實際以 smoke test 為準 |

## 4. 候選（只有一個）

| 代號 | 內容 | MLP 輸入 | XGB 輸入 |
|---|---|---|---|
| **G1b**（群組名 `llm9b`） | **Qwen3.5-9B zero-shot**，**只給 tags**，取 A–H 八個選項字母在答案位置的 logit，對這 8 個做 `log_softmax`（與第三輪 `llm` 完全相同的定義） | 標準化 8 維（只在 train 上 fit） | 原始 8 維 |

- 加到 C3 的 mlp 與 xgb_stack 輸入（C3 已有的群組保留）；TabM / TabPFN 不變。
- PROMPT 與第三輪逐字相同（`explore3.PROMPT`，`title_line` 為空字串），不含曲風答案、不含 title。
- 不做任何 prompt 調整、few-shot、思考模式、選項順序更動或其他變體。

### 推論設定（固定；每一項都不改變特徵的定義）

| 設定 | 理由 / 與第三輪的關係 |
|---|---|
| 只建文字 decoder（`Qwen3_5ForCausalLM` 的子類別，去掉 embed_tokens 與 lm_head；vision tower 與 MTP 不建） | 純文字輸入本來就不經過 vision encoder。transformers 對 library 外定義的類別不套用內建 key mapping，因此以 `register_checkpoint_conversion_mapping` 把 `qwen3_5_text` 的同一個 PrefixChange 註冊給這個類別（已驗證） |
| 量化設定與第三輪相同：NF4、compute dtype bf16、不開 double quant | 同第三輪 `load_llm` |
| embedding 查表在 CPU（bf16，1.9 GiB RAM） | 查表是逐列複製，結果完全相同 |
| lm_head 只留 8 個字母列 | 見第 3 節，8 個 logit 與完整 lm_head 相同 |
| `use_cache=False` | cache 只是儲存狀態，不影響輸出 |
| 依 prompt 字元長度排序、每批 8 首；若「8 × 該批最長 token 數」> 4096 則把該批切小 | 排序與批次大小同第三輪；切小只改變 padding，padding 對兩種 attention 都不影響結果（僅浮點捨入） |
| 位置編碼用預設（left padding 時整體平移） | 與第三輪相同；RoPE 只看相對位置，只差浮點捨入 |
| embedding 與 lm_head 的 8 列依 safetensors 檔頭的 offset 直接讀原始 bytes | 只影響讀檔方式，不影響數值（dry run：與 transformers 載入的權重逐位元相同）。不用 `safe_open` 的原因見第 3 節「Windows commit charge」 |

## 5. GPU smoke test（產生任何特徵之前；`explore3b.py smoke`，只用 train，不看標籤）

1. 開始前 GPU 可用記憶體必須 ≥ 6.5 GiB，**且** 系統可用 commit charge ≥ 8 GiB，否則等待（`--wait-hours`），不搶、不終止其他程序。
   smoke 與 features 都記錄程序的峰值 commit。
2. 載入（第 4 節設定）→ 記錄載入時間、載入後 allocated / reserved。
3. **峰值記憶體**：在 train 規劃好的批次中，取 padded token 最多的 2 批前向傳遞，記錄 `max_memory_reserved`。
4. **速度**：隨機（seed 0）抽 64 首 train 歌，照正式批次方式跑，得到每 padded token 秒數；
   預估總時間 = 該速度 × [train 全部 + 2000 首 tags+title + valid/test（以 train 平均長度估 878 首）]。
5. **輸出檢查**（同 64 首）：值全為有限；GPU 8 列 logit 與 CPU fp32 完整 lm_head 在字母 id 上的差 ≤ 0.25；
   另外**只記錄、不當門檻**：完整詞彙 softmax 下 8 個字母的機率總和（平均、最小）、完整詞彙 argmax 是字母的比例、
   8 個字母的 argmax 分布、8 類熵。smoke test 不計算任何準確率。
6. 結果寫入 `outputs/explore3b_smoke.json`，`go: true` 才可以執行 `features`。

## 6. 退路規則（只依可載入性、記憶體、執行時間決定，在看到任何準確率之前）

0. **RAM / commit 不足**（os error 1455、MemoryError，或載入中崩潰且當時可用 commit 很低）：屬資源問題，
   等其他程式釋放記憶體（或由使用者加大 page file）後重跑，不改任何設定。
1. **載入失敗**（非記憶體原因的例外）：視為實作問題，可修改載入程式（裝置配置、key 對應等不改變權重與 prompt 的部分）後重跑 smoke；
   **不換模型**（換模型須另寫預先登記）。無法修好 → 第三輪 b 結論為「本機不可行」。
2. **smoke 峰值 > 6.0 GiB（或 OOM）**：token 上限減半（4096 → 2048 → …）重測，直到 ≤ 6.0 GiB 或最長的 prompt 已是單首一批；
   仍超過 → 以 `--double-quant` 重跑 smoke（唯一會微幅改變權重數值的退路，absmax 改以 8-bit 儲存）；仍超過 → 「本機不可行」。
   不採用「embedding 放 GPU」或「完整 lm_head」。
3. **正式執行中 OOM**（例如另一個 session 開始用 GPU）：該批自動對半切（記錄次數）；單首仍 OOM → 停止，
   等 GPU 空出後從部分快取（每 50 批存一次）續跑，token 上限減半。
4. **預估時間 > 12 小時** → 「本機不可行」；≤ 12 小時 → 執行（可中斷、可續跑）。
5. **輸出檢查失敗**（非有限值或 logit 差 > 0.25）→ 視為程式錯誤，修正後重跑 smoke。
6. 所有退路的決定記錄在 `outputs/explore3b_smoke.json` 與特徵檔的 `run_info`。

## 7. 選擇規則（與第三輪相同）

1. **CV**：C3+llm9b 對 C3（5×5 repeated CV、LR stacker 巢狀 CV balanced accuracy）。
   通過條件：平均較高 **且** 5 個 repeat 中至少 4 個較高。
2. **LOCO 關卡**：k-means（k=10，音訊+meta）分群、GroupKFold(5) 以群切分，基底模型重新產生 OOF，stacker 也以群切分；
   C3+llm9b 的 LOCO balanced accuracy **不得低於** C3，否則不採用。
3. 只有一個候選，沒有組合步驟。兩項都通過 → 第三輪 b 選定 C3+llm9b；否則維持 C3。

## 8. 只做診斷、不參與選擇

- 9B zero-shot（只給 tags）在 train 的 acc / bal-acc，並列 4B（0.233 / 0.224）；9B 與 4B 在 train 上 argmax 的一致率；9B 的字母分布。
- **記憶檢查**：與第三輪**同一個** 2000 首子集（同一呼叫、同一 seed；程式會檢查索引與 `r3_llm.npz` 完全相同），
  比較 (a) 只給 tags、(b) tags + title 的 zero-shot acc / bal-acc；差距與 4B 的 0.2435 → 0.2825（+3.9 pt）並列。
  差距大代表記憶或 title 語意（兩者無法區分）；title 版本**永不**作為特徵；不影響選擇。
- C3 與 C3+llm9b 的 LOCO 一律計算並報告（關卡只在 CV 通過時有約束力）。
- 若 C3 ≠ S\*：另報 S\*+llm9b 對 S\*（與第三輪 `+llm` 同條件的比較）。

## 9. 最終報告（只跑一次；`explore3b.py final`）

- 前提：第三輪的 held-out 報告已經產生（`outputs/explore3_results.json` 有 `held_out`），且 `select` 已用確認過的 C3 執行。程式會拒絕重複執行。
- 報告 C3 與 C3+llm9b（只用 train 訓練）→ valid、test、test macro-F1、bootstrap 95% CI；
  McNemar：選定方案對 v1、C3+llm9b 對 C3。
- 若選定方案 ≠ C3，再以 train+valid 重訓（llm9b 的標準化在 train+valid 上重新 fit）→ test。

## 10. 執行順序與檔案

1. `CUDA_VISIBLE_DEVICES=-1 uv run --group explore explore3b.py dryrun`（CPU；2026-11-27 已通過；`--dry-layers 0` 不載入任何權重）
2. `uv run --group explore explore3b.py smoke [--wait-hours 6]` → `outputs/explore3b_smoke.json`
3. `uv run --group explore explore3b.py features [--wait-hours 6]` → `outputs/cache/explore/r3b_llm9b.npz`（部分快取 `r3b_llm9b_part_*.npz`）
4. 第三輪結束後：`uv run --group explore explore3b.py select` → `outputs/explore3b_results.json`
5. 第三輪 held-out 報告之後：`uv run --group explore explore3b.py final`

文獻：方法與第三輪 G1 相同（只換成較大的模型），本輪未另做文獻調查；模型架構與量化行為皆由本機原始碼與權重標頭查證。

## 修訂 1（2026-11-27 11:17 (+08:00)，任何 9B 輸出之前）

依獨立的靜態審查（未發現洩漏，也未發現與第三輪不同、會改變特徵的地方）修正程式；寫下時仍未產生任何 9B 預測，
也未看任何準確率。以下各項取代或補充前文；未提到的規則不變。

1. **快取的完整性**：部分快取每批先檢查值是否全為有限，非有限 → 停止且不寫入快取。快取鍵包含模型 id 與 snapshot、
   量化設定、double quant 與否、字母 token id、PROMPT 的 SHA-1、程式版本標記（`CODE_VERSION`）與 prompt 內容；
   部分快取檔名帶這把鍵的雜湊，因此不同設定的結果不可能混用（例如改用 double quant 時，所有特徵重算）。
   所有 npz 與 JSON 都以「暫存檔 → `os.replace`」原子寫入（含 `r3b_llm9b.npz`）。批次大小不在鍵內（只影響捨入）。
2. **OOM 處理**：先離開 `except` 區塊、釋放失敗批次的引用，再 `torch.cuda.empty_cache()`、記錄 `torch.cuda.mem_get_info()`，然後對半切。
3. **退路 3 可執行**：`features --max-batch-tokens N` 只能把 token 上限降到 ≤ smoke 的值，續跑時沿用已完成的部分快取；
   `run_info` 的 oom_splits、seconds、sessions 與用過的 token 上限跨 session 累計。
4. **`select` / `final` 的順序保護**：`explore3b_results.json` 已有 `held_out` 或 `final` 已開始時，`select` 拒絕執行。
   `final` 先以 exclusive-create 建立 `outputs/explore3b_final.started`，再計算 held-out，並在 train+valid 重訓**之前**存檔；
   重跑時只完成重訓，**永不**重新對 valid/test 計分 C3 / C3+llm9b；標記存在但沒有 held-out 結果 → 拒絕，需人工判斷。
   `final` 也重新比對 `rep["control_groups"]` 與當下 `outputs/explore3_results.json` 的 C3。
5. **標籤**：`features` 與 `select` 對 valid/test 只讀 `*_features.csv`（不讀 `*_labels.csv`）；只有 `final` 讀 held-out 標籤。
   label-free 讀檔在 train 上驗證過與 `train.load_split` 去掉 genre 欄完全相同。記憶檢查子集與 `r3_llm.npz` 的比對移到任何抽取之前。
6. **padding 檢查（新增，只記錄、不當門檻）**：smoke 把 64 首中的 8 首各自單獨（不 padding）再跑一次，
   記錄與批次結果的 max |Δ log-prob|（不用標籤）。
7. **OOM 記錄與 double quant 的條件**：所有批次大小 1 的記憶體失敗（smoke 放不下、features 單首 OOM）都記錄在
   `outputs/explore3b_memory_log.json`（含開始時的 GPU 可用記憶體）。退路 2（double quant，唯一會改變權重數值的退路）
   只有在失敗**重現**時才可啟用：至少 2 次未用 double quant 的失敗，且每次的 session 開始時 GPU 可用 ≥ 6.5 GiB
   （排除另一個 session 的瞬間占用）。程式強制此條件。
8. **TF32**：與第三輪 `main` 相同，`torch.backends.cuda.matmul.allow_tf32 = True`（會影響純 PyTorch delta rule 的 fp32 矩陣乘法，只差捨入）；記錄在 smoke 與特徵檔。
9. **分群特徵的一致性**：若 C3 含 km/em，重建的 train pool k-means loss 必須與第三輪 `diagnostics["kmeans_loss(km, em)"]`
   相對差 ≤ 1e-4，否則中止（同 explore4）；第三輪結果檔尚不存在時（暫定執行）以第三輪 log 的數值（65.43993377685547 / 67.35668182373047）比對。
10. **操作規則**：explore3 / explore4 的程序在執行時，**不得**執行 `select`（暫定或正式）或 `final`（共用快取名稱，最後寫入者為準）；程式會偵測並拒絕。

## 修訂 2（2026-11-27 12:37 (+08:00)，在完整資料上產生任何 9B 輸出之前）

背景：第三輪已完成，**C3 = S\*+qemb**（`outputs/explore3_results.json`）。第一次 smoke（協調者執行，`outputs/explore3b_smoke_log.txt`）
在載入權重時失敗：transformers 的 `safe_open(..., backend="pread")` 回報 os error 1455（page file 太小）。
當時 GPU 6.94/8 GiB 可用、系統可用 commit 約 10.5 GB。原因：transformers 在 Windows 上同時開啟全部 4 個 5 GB 分片，
每開一個都有分片大小等級的 commit 峰值（第 3 節的實測）。page file 屬系統設定，不更改。這次失敗發生在產生任何輸出之前。

1. **載入方式（只改讀取位元組的方式，不改數值）**：仍用 transformers 自己的 `from_pretrained`（同一個量化器、同一個
   `BitsAndBytesConfig`、同一個 dtype 轉換、同一個 key 改名），但以 `state_dict=` 傳入「惰性」張量：每個張量只在 transformers
   具體化它時（`tensor[...]`，即時量化時一次一個）才依檔頭 offset 以 seek/read 讀出位元組，不用 mmap、不開整個分片。
   vision tower、MTP、embed_tokens、lm_head 不在 state dict 內。
2. **等價驗證（GPU，前 4 層 = 3 層 linear attention + 1 層 full attention）**：標準路徑讀一個只含這 4 層的小型標準 safetensors 檔
   （從原分片依 offset 逐位元組複製，1.61 GiB），新路徑直接讀原分片。結果：`state_dict` 147/147 個項目**逐位元相同**
   （62 個 uint8 的 NF4 打包資料 / quant-state、31 個 absmax，以及 norm、conv1d、A_log 等）；3 首 train 歌的 8 類 log-prob 與
   最後隱藏狀態**完全相同**（max |Δ| = 0；標準路徑自身重跑也完全相同）。完整 32 層的標準路徑正是在本機無法開啟的那條路徑，
   所以只能在子集上比較；兩條路徑的程式只差「位元組從哪裡讀」，子集逐位元相同即表示全模型相同。
3. **embedding**：不再把 1.9 GiB 的表放在 RAM，而是每批依 token id 從分片讀需要的列（排序後讀取），值與完整表的
   `F.embedding` 完全相同（CPU 測試）。smoke 的完整詞彙檢查也改為一次讀 16,384 列。
4. **開始條件中的 commit 門檻**：由 ≥ 8 GiB 改為「本程序初始化 CUDA 之後，系統可用 commit ≥ 3 GiB」。實測本程序基線
   （torch + 相依套件 + CUDA context + bitsandbytes）約 2.6 GiB，新載入方式只再增加約 1 GiB（4 層測試）。
5. `CODE_VERSION` 改為 `explore3b-rev2`，快取鍵另含 `loader` 與 embedding 方式，因此不可能與舊設定的快取混用（目前也沒有任何 9B 快取）。
6. 對照組：第三輪已確認 C3 = S\*+qemb，`select` 將自動讀取；候選為 S\*+qemb+llm9b。qemb 不是分群特徵，第 9 項的 k-means 比對不適用。
7. **smoke 之後的更正（12:50，仍在任何 `features` 之前）**：smoke（新載入方式）通過，但程序峰值 commit 為 9.53 GiB、結束時系統只剩
   1.5 GiB。實測：在本機（WDDM）上 CUDA 的顯存配置也計入程序 commit（`cudaMalloc` 3 GiB → commit +3 GiB）。峰值 ≈ 基線 2.6
   ＋ GPU reserved 5.3 ＋ CPU 端約 1.5 GiB；載入本身的 CPU 端已不是問題，GPU 常駐是任何 GPU 工作都要付的成本。
   因此第 4 項的門檻改為：**本程序初始化 CUDA 後，系統可用 commit ≥ 8.5 GiB**（≤ 6.0 GiB 的 GPU 上限 ＋ 約 1.5 GiB CPU ＋ 1 GiB 餘裕），
   不足時等待。這只是資源規則，不影響數值。
