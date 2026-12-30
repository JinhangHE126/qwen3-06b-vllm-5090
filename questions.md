# Questions

用於背誦。範圍先收第 1 週 serving 相關概念，以及第 1 週實際做過的部署與壓測知識點。每題先記「口述稿」，再記「要點」。

---

## 1. Continuous batching 和 static batching 差在哪？它主要解決什麼問題？

### 口述稿

Static batching 是先湊齊一批請求，整批一起跑。這一批裡最長的那個請求沒結束，整批都不能散。短請求即使已經生成完，也要等；新請求也不能中途加入。結果是 GPU 容易空轉，用戶也更容易感覺卡住。

Continuous batching 是按 iteration，也就是每一個 decode step 來排程。每生成一步，就檢查誰已經完成。完成的請求立刻返回並釋放位置；空出來的位置可以立刻讓新請求進來。所以同一個 batch 裡的成員會變，不是固定一批人從頭跑到尾。

它主要解決的是 serving 時的排程問題：請求長短不一，如果按整批綁死，GPU 利用率和用戶等待都會變差。Continuous batching 讓 GPU 的計算槽位可以連續被使用。

### 要點

- Static batching：請求級 batching，一批人綁在一起，等最長的那個。
- Continuous batching：iteration 級 batching，每一步都可以重新決定誰留在 batch 裡。
- 短請求做完就返回，槽位立刻給新請求。
- 目標：提高 GPU 利用率，降低排隊和等待。
- vLLM 做多人 serving 時，預設就在用這種排程。

### 背的時候抓住這一句

Continuous batching 不是把請求一次塞進 GPU 就結束，而是每一步 decode 後都能讓完成的離開、讓新的進來。

---

## 2. PagedAttention 出現前，KV cache 常見浪費在哪？它用什麼辦法減少浪費？

### 口述稿

LLM 推理時，每個請求都會把已經算過的 Key 和 Value 存成 KV cache，後面每生成一個 token 都要讀它。請求長度事先不知道，而且會一邊生成一邊變長。

PagedAttention 出現前，常見做法是為每個請求預留一段連續的 KV cache，而且常常按最大長度預留。請求實際只用了很短一段，也可能先占住很長的位置。這會造成內部碎片；連續空間不夠時，還會有外部碎片。顯存被占住，卻沒真正用滿，同樣的 GPU 能同時服務的請求就變少。

PagedAttention 把 KV cache 切成固定大小的 block，也叫 page，做法類似作業系統的虛擬記憶體。請求用多少，再分配多少 page。邏輯上連續的 token，物理上可以不連續。浪費通常只剩最後一個沒填滿的 page。

這樣顯存利用率更高，同樣的 GPU 就能放下更大的 batch。PagedAttention 負責把 KV cache 存好、少浪費；continuous batching 負責把計算槽位排好、少空轉。兩者是配合關係。

### 要點

- KV cache：把歷史 token 的 Key / Value 存起來，避免每一步重算。
- 舊問題：按最大長度預留連續顯存，長度不一就容易浪費。
- PagedAttention：固定大小的 page，按需分配，邏輯連續、物理可不連續。
- 浪費通常只剩最後一個未填滿的 page。
- 顯存省下來後，同樣 GPU 能服務更多並發請求。
- 和 continuous batching 配合：一個管存儲，一個管排程。

### 背的時候抓住這一句

PagedAttention 用分頁方式管理 KV cache，按需分配固定大小的 block，減少按最大長度連續預留造成的顯存浪費。

---

## 3. 為什麼選 vLLM，而不是 Transformers generate、TGI、SGLang 或 TensorRT-LLM？如果 0.6B 這麼小，用什麼都能跑，你怎麼回答？

### 口述稿

我要驗證的是多人同時呼叫一個常駐服務，不是在 notebook 裡跑一次推理。所以需要 serving 引擎：它要能接並發請求、做 continuous batching、管理 KV cache，並提供可呼叫的 API。

這次選 vLLM，是因為它提供 OpenAI 相容 API、並發 serving 和 metrics，後面也方便接量化和 LoRA 部署，同一套方法可以做對照。Transformers generate 適合單次驗證，但排隊、連續 batch、並發指標都要自己做。TensorRT-LLM 更偏後期極致優化，編譯和版本綁定更重。TGI、SGLang 也能做 serving，但這次先固定一條棧，避免同時換引擎。

0.6B 用 Transformers 也能跑通單次請求。我選小模型，是為了把顯存壓力降下來，讓實驗集中看 serving 行為：並發、排隊、KV cache、TTFT 和 ITL。真正要驗證的是一個常駐服務能不能同時接大約 10 路請求，並且能量測。

### 要點

- 目標是可呼叫、可並發、可觀測的服務。
- 10 人同時用，關鍵是 continuous batching 和 KV cache，不是單次 forward 能不能跑。
- vLLM：OpenAI API、並發 serving、metrics，後續能量化和部署 LoRA。
- generate 適合單次驗證；TensorRT-LLM 偏後期優化；其他 serving 引擎這次先不並行比較。
- 小模型是實驗控制變量，用來降低顯存壓力，不是選型的全部理由。

### 背的時候抓住這一句

我選 vLLM，是因為要驗證多人 serving，不是因為 0.6B 只有它能跑。

---

## 4. TTFT、ITL、Tokens/s 分別在量什麼？

### 口述稿

TTFT 是 Time To First Token，從請求送出到第一個 token 出現的時間。用戶感覺「怎麼還沒開始出字」，主要看 TTFT。它可能包含排隊，以及模型處理 prompt 的 prefill 時間。

ITL 是 Inter-Token Latency，第一個 token 出來之後，後續 token 的平均間隔。用戶感覺出字順不順，主要看 ITL。

Tokens/s 是整個服務每秒總共產出多少輸出 token。它看的是整台服務的總產能，不是單個用戶每秒看到多少字。單個用戶的出字速度要看 ITL。我報告裡的 Tokens/s 用的是 output token throughput，也就是每秒輸出多少 token。並發 1 時這個值是 571.55；同一行還有 Total token throughput 857.33，那是把輸入 token 也算進去，面試時不要混用。

### 要點

- TTFT：等多久看到第一個字。
- ITL：後面多久出一個字。全稱是 Inter-Token Latency。
- Tokens/s：服務每秒總共吐出多少輸出 token。報告裡對應 output token throughput。
- TTFT、ITL 看單個請求快不快；Tokens/s 看整台服務忙起來能做多少活。
- 我的 BF16 基線：並發 1 時 TTFT 9.88 ms、ITL 1.68 ms、Tokens/s 571.55；並發 10 時 TTFT 16.48 ms、ITL 2.26 ms、Tokens/s 4205.20。

### 背的時候抓住這一句

TTFT 看第一個字等多久，ITL 看後面出字間隔，Tokens/s 看整台服務每秒總產出。

---

## 5. 為什麼並發從 1 到 10，Tokens/s 變多了，ITL 卻變慢了？

### 口述稿

並發 1 時，GPU 主要服務一個請求，算力沒用滿，所以單請求 ITL 較低，但總 Tokens/s 不高。我的基線裡，這時 ITL 是 1.68 ms，Tokens/s 是 571.55。

並發 10 時，vLLM 用 continuous batching 把多個請求一起計算，GPU 利用率上升，整台服務每秒能產出更多 token，所以 Tokens/s 升到 4205.20。同時每個請求要分享 GPU 算力，所以單請求出字稍微變慢，ITL 升到 2.26 ms。

PagedAttention 的作用主要是提高 KV cache 顯存利用率，讓更多請求能同時待在 GPU 上。它幫助提高並發容量，但不會直接把 ITL 變快。

### 要點

- Tokens/s 是總產能；ITL 是單請求出字間隔。
- 並發 1：GPU 有空閒，單請求較快，總產出較低。
- 並發 10：continuous batching 讓多請求一起算，總吞吐上升。
- 多請求分享 GPU，所以 ITL 略升。
- 這次 ITL 只從 1.68 ms 升到 2.26 ms，而且失敗數為 0，比較像服務變忙了，但還沒堵死。

### 背的時候抓住這一句

多人同時用時，GPU 總產出變多，但每個用戶要分享 GPU，所以單人出字會稍微變慢。

---

## 6. 這次基線能不能直接說「大約 10 個人同時用沒問題」？

### 口述稿

不能直接說 10 個人在任何情況下同時用都沒問題。我能證明的是：在輸入 64、輸出 128 的短請求下，BF16 的 `Qwen3-0.6B` 完成了並發 10 的壓測，100 個請求全部成功，延遲只小幅上升。

限制是：這次上下文很短，沒測 10 個人都把 4096 context 用滿。啟動日誌估計，滿 4096 時最大並發大約只有 10.38 路，長上下文會更緊。另外，手工驗證走聊天接口，壓測走 `/v1/completions`；GPU 當時還有既有服務，不是整卡獨佔；我也還沒在壓測過程中把排隊和 KV cache 使用率完整記下來。

所以目前結論只適用於這次短請求基線。

### 要點

- 能證明：短請求、並發 10、100 個請求全部成功、延遲小幅上升。
- 不能證明：長上下文、真實聊天流量、滿 4096 context 下的 10 人同時使用。
- 接口不一致：聊天驗證和 completions 壓測不是同一條路徑。
- GPU 非整卡獨佔，vLLM 使用了 `--gpu-memory-utilization 0.22`。
- 過程指標還不完整：缺少壓測中的排隊和 KV cache 記錄。

### 背的時候抓住這一句

這次只證明了短請求下 10 路並發可以跑完且穩定，還不能代表長上下文和真實聊天場景。

---

## 7. `--gpu-memory-utilization 0.22`、`42,496 tokens`、`10.38x` 分別是什麼意思？

### 口述稿

`--gpu-memory-utilization 0.22` 表示 vLLM 最多使用這張 GPU 總顯存的 22%。我當時卡上還有既有服務，大約占了 19.6 GB，所以不能讓 vLLM 按預設去拿很高比例的顯存。這個參數控制的是顯存上限，不是模型精度，也不是並發人數。

vLLM 的顯存主要分成兩塊：一塊放模型權重，一塊放 KV cache。權重載入後，剩下能做 KV cache 的空間，決定了服務能同時撐多少請求。

`GPU KV cache size: 42,496 tokens` 表示，以這次分到的顯存，KV cache 總共大約能存 42,496 個 token。這是所有請求加起來的總容量。單個請求的上限是 `--max-model-len 4096`。

`Maximum concurrency for 4,096 tokens per request: 10.38x` 是在估算：如果每個請求都用滿 4096，這 42,496 個 token 理論上大約能同時放 10.38 路。算法是 `42496 / 4096 ≈ 10.38`。這不是說當時正在跑 10.38 個人，而是說滿上下文假設下，容量大約只夠 10 路出頭。

### 要點

- `0.22`：vLLM 最多用整卡約 22% 顯存。
- 當時 GPU 非整卡獨佔，所以把比例壓低。
- `42,496`：KV cache 總容量，所有請求加總。
- 單請求上限是 4096，不是 42,496。
- `10.38x`：每個請求都用滿 4096 時，理論並發大約 10.38 路。
- 我的短請求壓測是輸入 64、輸出 128，遠沒用滿 4096，所以 10 路可以跑完，並不代表滿上下文也一樣寬鬆。

### 背的時候抓住這一句

`0.22` 是顯存上限，`42,496` 是 KV cache 總容量，`10.38x` 是滿 4096 時的理論並發。

---

## 8. 如果 10 個人都把 4096 context 用滿，上次「10 路並發可以跑」還成立嗎？

### 口述稿

不能直接說成立。容量上可以先算：`10 × 4096 = 40,960`，小於 KV cache 總量 `42,496`，所以理論上也許塞得下。但只剩大約 1,536 tokens，不到半個滿長度請求，餘量很小。`10.38x` 本身就表示已經卡在邊緣。

更重要的是，我上次證明的是短請求：輸入 64、輸出 128，並發 10，100 個請求全部成功，延遲只小幅上升。滿 4096 時，prefill 更長，每個請求占用的 KV cache 更多，TTFT 和排隊情況都可能明顯變差。我沒有實際跑過這組長上下文壓測。

所以比較準的結論是：從容量估算看，10 路滿 4096 也許剛好放得下，但餘量很小；上次短請求的結論不能直接搬到滿上下文場景。

### 要點

- `40,960 < 42,496`，容量上也許放得下。
- 剩餘大約 1,536 tokens，餘量很小。
- 塞得下，不等於延遲和排隊仍然可接受。
- 上次基線是短請求，沒有實測滿 4096。
- 面試時要分開講：容量估算，和實測結論。

### 背的時候抓住這一句

10 路滿 4096 也許剛好塞得下，但我沒測過，所以上次短請求的結論不能直接成立。

---

## 9. 請從頭講一遍第 1 週做了什麼。

### 口述稿

第 1 週的目標是把 `Qwen3-0.6B` 部署成可呼叫服務，並留下 BF16 基線。

我先用 `nvidia-smi` 確認 5090 可用。當時卡上還有既有服務，所以不是整卡獨佔。接著用 Docker 跑 vLLM 映像，啟動 BF16 服務：模型是 `Qwen3-0.6B`，上下文上限 4096，端口 8000，並把顯存比例限制為 `--gpu-memory-utilization 0.22`。

服務起來後，我先請求 `/v1/models`，確認返回的是 `Qwen/Qwen3-0.6B`。然後調通一次非流式聊天請求，再調通一次 Streaming，確認 token 能陸續返回。之後看了一眼 `/metrics`，確認服務有在記錄請求和 token 數。

最後用 `vllm bench serve` 分別壓測並發 1 和並發 10，記錄 TTFT、ITL、吞吐、顯存和失敗數，並把環境、啟動命令、基線表、觀察和限制寫進 `reports/baseline.md`。

### 要點

- 確認 GPU，並承認當時非整卡獨佔。
- 用 Docker 啟動 BF16 服務：`Qwen3-0.6B`、4096、端口 8000、顯存比例 0.22。
- 調通 `/v1/models`、非流式請求、Streaming。
- 看過 `/metrics`。
- 壓測並發 1 和 10。
- 寫下基線報告。

### 背的時候抓住這一句

第 1 週我把 BF16 服務跑通，調通 API 和 Streaming，完成並發 1 和 10 的壓測，並留下基線報告。

---

## 10. 為什麼壓測走 `/v1/completions`，手工驗證卻走聊天接口？random 64/128 測到了什麼？

### 口述稿

手工驗證走 `/v1/chat/completions`，是為了確認服務能不能按聊天格式呼叫，非流式能不能回完整答案，Streaming 能不能一段一段吐字。這比較接近真人使用。

壓測走 `/v1/completions`，是因為我當時直接用了 `vllm bench serve` 的這組參數。它比較適合做可控的性能測試：固定輸入長度、固定輸出長度，比較容易重複。

所以聊天接口驗證的是能不能像用戶一樣用；completions 壓測驗證的是服務在固定負載下快不快、穩不穩。限制是這兩條不是同一條路徑。聊天接口還會套 chat template，也可能受 thinking 影響。第 1 週的性能數字，不能直接說成聊天場景的最終數字。

`random 64/128` 的意思是：輸入不是真實業務問題，而是隨機 token；每個請求輸入大約 64 個 token，並要求輸出大約 128 個 token。它測到的是短請求下的 serving 性能，包括首字延遲、出字間隔、總吞吐，以及並發 1 和 10 的差異。它沒測到真實中文聊天品質、長上下文、開 thinking 的聊天延遲，以及 10 個人都用滿 4096 的情況。

### 要點

- 聊天接口：驗證能不能像用戶一樣用。
- `/v1/completions`：方便做固定長度的性能壓測。
- 兩條路徑不一致，結論要收窄。
- `random`：隨機 token，不是真實業務題。
- `64/128`：短輸入、短輸出。
- 測到的是短請求性能基線，不是業務驗收。

### 背的時候抓住這一句

聊天接口用來確認能用，completions 壓測用來量短請求性能；random 64/128 測的是短請求基線。

---

## 11. `/metrics` 裡的 `num_requests_running`、`num_requests_waiting`、`kv_cache_usage` 分別在看什麼？

### 口述稿

`num_requests_running` 看現在正在被 GPU 處理的請求有多少。並發壓測時，這個數字通常會接近正在跑的請求數。我手工請求結束後看到 0，表示當時沒有請求在跑。

`num_requests_waiting` 看已經進來、但還沒開始處理、正在排隊的請求有多少。如果 10 人同時用時這個數字長時間大於 0，就表示開始排隊了。我那次手工檢查時是 0，表示當時沒人在等。

`kv_cache_usage` 看 KV cache 用了多少比例。我這次 `/metrics` 裡實際名字是 `vllm:kv_cache_usage_perc`。越接近滿，表示上下文占用越滿，再來長請求就更容易排隊。我手工檢查時是 0，表示當時沒有請求占著 cache。

判斷 10 人開始排隊時，通常會一起看：`waiting` 上升、`kv_cache_usage` 很高、TTFT 明顯變長。第 1 週的不足是，這三個數只在手工請求後看過，沒有在壓測過程中持續記錄。

### 要點

- `running`：正在處理的請求數。
- `waiting`：正在排隊的請求數。
- `kv_cache_usage`：KV cache 使用比例。
- `waiting` 上升、cache 很高、TTFT 變長，通常表示開始排隊。
- 第 1 週只在手工請求後看過，沒有壓測過程中的持續記錄。

### 背的時候抓住這一句

`running` 看正在跑多少，`waiting` 看排隊多少，`kv_cache_usage` 看 KV cache 用了多滿。

---

## 12. P50 / P95 是什麼？你報告裡的數字怎麼講？

### 口述稿

P50 和 P95 本身不是一種延遲指標。它們是統計方法，要用在某個具體指標上。第 1 週報告裡，我把它們用在 TTFT 和 ITL 上，所以會看到 P50 TTFT、P95 TTFT、P95 ITL。

TTFT 是一個請求從送出到第一個 token 出現的等待時間。ITL 是第一個 token 之後，後續 token 的平均間隔。兩者都是延遲，但量的不是同一件事。另外還有一種更粗的說法叫端到端延遲，也就是整個請求從開始到全部生成完的總時間。第 1 週基線表主要看的是 TTFT 和 ITL，不是把 ITL 直接叫成請求延遲。

以並發 10 的 TTFT 為例：100 個請求各有一個 TTFT。把它們從小到大排，P50 是排在中間的那個，一半請求的首字等待比它短，一半比它長。P95 是排在 95% 位置的那個，95% 的請求首字等待不超過它，只剩最慢的 5% 更慢。ITL 也可以用同樣方法算 P50、P95。

我報告裡並發 10 的數字是：平均 TTFT 16.48 ms，P50 TTFT 15.64 ms，P95 TTFT 25.27 ms；平均 ITL 2.26 ms，P95 ITL 2.58 ms。意思是，一半請求的首字等待大約 15.64 ms；95% 的請求首字等待不超過 25.27 ms。出字間隔的 P95 是 2.58 ms。大多數請求仍然很快，尾部也沒有突然變得很慢。

要看 P95，是因為用戶抱怨的往往不是平均情況，而是少數比較慢的請求。平均值容易被少數特別快或特別慢的請求影響，P95 更能看出尾部穩不穩。並發 1 當時沒輸出 P95，只有中位數和 P99，所以兩組百分位還不完全對齊。

### 要點

- P50 / P95 是統計方法，不是一種新的延遲指標。
- 要先講清楚用在哪個指標上：TTFT、ITL，或端到端總時間。
- TTFT：等到第一個 token 的時間。ITL：後續 token 的平均間隔。
- P50：中位數，一半更快，一半更慢。
- P95：95% 的請求不比這個值慢。
- 並發 10：P50 TTFT 15.64 ms，P95 TTFT 25.27 ms，P95 ITL 2.58 ms。
- P95 用來看出尾部慢請求。
- 並發 1 沒有 P95，對照還不完整。

### 背的時候抓住這一句

P50 和 P95 要套在具體指標上講；並發 10 時，P95 TTFT 是 25.27 ms，P95 ITL 是 2.58 ms。

---

## 13. Streaming 和非流式差在哪？

### 口述稿

非流式是模型全部生成完，一次把完整答案返回。用戶要等到整段結束，才看到結果。

Streaming 是模型每生成一部分，就先返回一部分。用戶較早看到第一個字，後面的字陸續出現。最後通常有結束標記，我這次看到的是 `data: [DONE]`。

兩者最後都能拿到完整答案。差別在返回方式：非流式是等全部做完再給，Streaming 是邊做邊給。第 1 週驗證 Streaming，是為了確認服務支援這種邊生成邊返回的呼叫方式。這次沒有把回答品質當成指標。

Streaming 體驗和 TTFT、ITL 有關：TTFT 決定用戶多久看到第一個字，ITL 決定後面出字順不順。

### 要點

- 非流式：全部生成完再一次返回。
- Streaming：邊生成邊返回。
- 兩者都能拿到完整答案，差別是返回時機。
- 第 1 週只驗證流式輸出可用，不評估回答品質。
- TTFT 影響多久看到第一個字，ITL 影響後續出字是否順暢。

### 背的時候抓住這一句

非流式是等全部做完再返回，Streaming 是邊生成邊返回。

---

## 14. 你第 1 週實際是怎麼部署的？為什麼用 Docker，而不是直接在主機上 `vllm serve`？

### 口述稿

我第 1 週不是在主機 Python 環境裡直接跑 `vllm serve`，而是用 Docker 啟動官方 vLLM 映像。容器名是 `qwen3-06b-bf16`，掛上 GPU，把容器的 8000 映射到主機 8000，並把 Hugging Face 快取掛到主機目錄，避免每次重建容器都重新下載權重。

我用 Docker，是因為這台 5090 是共用機器，主機上已經有其他服務。把實驗放進容器，可以固定 vLLM、PyTorch、CUDA 版本，也不容易改到主機環境。啟動時我還加了 `--ipc=host`，因為 vLLM 需要較大的共享記憶體。映像我後來用 digest 固定，避免 `latest` 漂移。

容器裡真正占 GPU 的進程，在 `nvidia-smi` 裡叫 `VLLM::EngineCore`。這是 GPU 進程名，不是 Docker 容器名。容器名仍然是 `qwen3-06b-bf16`。

### 要點

- 實際部署路徑：Docker + `vllm/vllm-openai`，不是主機直接安裝。
- 關鍵參數：`--gpus all`、`-p 8000:8000`、HF cache volume、`--ipc=host`。
- 用 Docker 是為了隔離環境、固定版本，並避免改到共用主機。
- 映像用 digest 固定，報告裡可復現。
- `nvidia-smi` 看到的是 `VLLM::EngineCore`；`docker ps` 看到的是 `qwen3-06b-bf16`。

### 背的時候抓住這一句

第 1 週我是用 Docker 把 vLLM 服務跑起來，不是在主機上直接安裝。

---

## 15. 為什麼要先確認 GPU capability 是 `(12, 0)`？`no kernel image is available` 是什麼意思？

### 口述稿

5090 的 compute capability 是 12.0，也就是 `sm_120`。CUDA 程式能不能在這張卡上跑，不只看驅動裝好了沒有，還要看 PyTorch、vLLM 這些庫有沒有為 `sm_120` 編好 kernel。

所以我啟動服務前，先在容器裡檢查：

```text
torch.cuda.get_device_capability(0)
```

我當時看到的是 `(12, 0)`，同時印出 PyTorch `2.14.0+cu130`、容器 CUDA `13.0`、vLLM `0.35.0`。這表示這份映像看得到 5090，而且 capability 正確。

如果出現 `no kernel image is available for execution on the device`，意思是目前這份 CUDA kernel 不是為這張卡的架構編的。這時不該繼續下載模型或壓測，而要先換驅動、CUDA 或 vLLM / PyTorch 版本。主機驅動回報 CUDA 13.2，容器裡是 CUDA 13.0，這可以成立，因為驅動通常能向下相容；真正要對上的是 kernel 架構。

### 要點

- 5090 的 capability 是 `(12, 0)`，架構是 `sm_120`。
- 驅動正常，不代表容器裡的 PyTorch / vLLM 一定能跑。
- 先確認 capability，再啟動服務。
- `no kernel image is available`：kernel 和 GPU 架構不合。
- 我這次檢查通過後，才繼續部署。

### 背的時候抓住這一句

5090 要先確認 capability 是 `(12, 0)`；出現 `no kernel image` 就是 kernel 和這張卡不合。

---

## 16. BF16 是什麼？為什麼第 1 週要先做 BF16 基線？

### 口述稿

BF16 是 bfloat16，一種 16-bit 浮點格式。它的指數範圍比較接近 FP32，小數精度比 FP16 少一些。很多新模型訓練和推理都直接用 BF16，`Qwen3-0.6B` 這次第 1 週也是用 `--dtype bfloat16` 啟動。

第 1 週先做 BF16，是為了留下對照基準。後面如果做 INT4 量化，速度、顯存、回答品質都要拿來和這組 BF16 數字比。如果一開始就量化，就不知道變化是量化造成的，還是部署方式造成的。

BF16 不是最省顯存的格式。`Qwen3-0.6B` 的 checkpoint 大約 1.40 GiB，載入後權重大約 1.12 GiB。第 1 週模型很小，所以先求路徑跑通、數字可記錄，不先追求壓縮。

### 要點

- BF16：16-bit 浮點，指數範圍較大，精度低於 FP32。
- 第 1 週啟動參數是 `--dtype bfloat16`。
- BF16 基線是後面量化、微調對照的起點。
- 先固定 BF16，才能判斷後續改動有沒有帶來差異。
- 0.6B 用 BF16 也放得下，所以第 1 週先不量化。

### 背的時候抓住這一句

BF16 是第 1 週的對照基準；先把這組數字留下來，後面量化和微調才有得比。

---

## 17. Prefill 和 Decode 差在哪？它們和 TTFT、ITL 有什麼關係？

### 口述稿

一次生成通常分成兩段。Prefill 是先把整段輸入 prompt 算完，建立 KV cache。這一段計算比較重，而且要等它做完，才會吐出第一個 token。Decode 是之後一步一步生成：每次只新增一個 token，並讀取已有的 KV cache。

所以 TTFT 主要受 prefill 影響，也包含排隊時間。Prompt 越長，prefill 越久，第一個字通常越慢出來。ITL 主要看 decode：第一個字出來之後，後續每個 token 隔多久。

我第 1 週的短請求是輸入 64、輸出 128，prefill 很短，所以 TTFT 只有大約 10 到 16 ms。如果 10 個人都把 4096 context 用滿，prefill 會明顯變重，TTFT 和排隊都可能比這次基線差很多。

### 要點

- Prefill：處理完整段 prompt，建立 KV cache。
- Decode：之後逐 token 生成。
- TTFT 主要看排隊加 prefill。
- ITL 主要看 decode 每一步有多快。
- 短請求基線裡 prefill 很輕，不能直接代表長上下文。

### 背的時候抓住這一句

Prefill 決定第一個字多快出來，Decode 決定後面出字間隔。

---

## 18. 什麼叫 OpenAI 相容 API？第 1 週你實際打了哪些接口？

### 口述稿

OpenAI 相容 API 的意思是：服務對外提供和 OpenAI 相近的 HTTP 接口與 JSON 格式。客戶端只要改 `base_url`、模型名和請求內容，就能用常見的 OpenAI SDK 或 `curl` 來呼叫，不必為這個本地模型另寫一套協議。

第 1 週我實際確認了這些接口：

- `GET /v1/models`：確認服務活著，返回的模型是 `Qwen/Qwen3-0.6B`，`max_model_len` 是 4096。
- `POST /v1/chat/completions`：做一次非流式聊天，再做一次 `stream: true` 的 Streaming。
- `GET /metrics`：看請求數、排隊和 token 計數。
- 壓測時走的是 `POST /v1/completions`，由 `vllm bench serve` 發送。

聊天接口要傳 `messages`，completions 接口通常傳 `prompt`。兩者都算這個服務能提供的呼叫方式，但第 1 週的性能數字來自 completions 壓測，手工可用性驗證來自聊天接口。

### 要點

- OpenAI 相容：接口路徑和 JSON 格式接近 OpenAI，方便現成客戶端接入。
- `/v1/models` 用來確認服務和模型名。
- `/v1/chat/completions` 用來驗證聊天和 Streaming。
- `/v1/completions` 用來做固定長度壓測。
- `/metrics` 用來觀察 serving 狀態。

### 背的時候抓住這一句

OpenAI 相容就是用接近 OpenAI 的接口來呼叫本地模型；第 1 週我打通了 models、chat、completions 和 metrics。

---

## 19. 為什麼聊天請求要設 `enable_thinking: false`？這會怎樣影響第 1 週結果？

### 口述稿

`Qwen3` 系列預設可能先做一段 thinking，再給最終答案。Thinking 會多產出一些 token，也會讓延遲和輸出長度變長。如果有的請求開 thinking、有的關，後面比較速度就不公平。

所以我第 1 週手工聊天驗證時，加了：

```text
"chat_template_kwargs": {"enable_thinking": false}
```

非流式那次回覆裡 `reasoning` 是 `null`，表示這次沒有走出一段可見的 thinking 內容。這樣比較能確認：服務本身能回聊天結果，而且這次延遲不是被長 thinking 拉長。

限制是：壓測走的是 `/v1/completions`，沒有套同一套 chat template，也沒有設這個參數。所以手工聊天驗證和壓測數字，仍然不是完全同一種請求。

### 要點

- Qwen3 可能先 thinking，再給最終答案。
- Thinking 會增加輸出長度和延遲。
- 第 1 週手工請求關閉 thinking，是為了讓驗證更穩定。
- 非流式回覆裡 `reasoning: null`，和關閉 thinking 一致。
- 壓測路徑沒有同樣設置，結論要分開講。

### 背的時候抓住這一句

我關掉 Qwen3 thinking，是為了先驗證服務本身能不能穩定回覆，避免延遲被 thinking 干擾。

---

## 20. 壓測裡的 `--max-concurrency 10` 和 `request-rate: inf` 是什麼意思？

### 口述稿

`--max-concurrency 10` 表示客戶端最多同時保持 10 個未完成請求。有一個做完，才再補一個進去。這比較接近「大約 10 個人同時在用，每個人等自己的請求回來」。

`request-rate: inf` 是 `vllm bench serve` 當時印出的流量設定，意思是不限制每秒新請求數量，只要並發名額空出來，就立刻再發下一個請求。這是閉環壓測：壓力由並發上限決定，不是由「每秒固定來幾個請求」決定。

所以第 1 週的並發 10，測的是：在最多 10 路同時進行、請求尽快補滿的情況下，服務能不能跑完、延遲怎樣、吞吐多少。它不是在模擬真實上班時間裡，用戶每隔幾秒才問一句。

並發 1 用 40 個 prompt，並發 10 用 100 個 prompt。兩者都成功跑完，失敗數是 0。

### 要點

- `max-concurrency`：同時最多有多少個請求在飛。
- `request-rate: inf`：不限速，有空位就繼續發。
- 這是閉環壓測，壓力由並發上限控制。
- 並發 10 對應實驗裡「大約 10 人同時用」的近似。
- 它不等於真實用戶到達率模型。

### 背的時候抓住這一句

`max-concurrency 10` 是最多同時 10 路，`request-rate inf` 是有空位就立刻再發請求。

---

## 21. 為什麼第 1 週要看 `nvidia-smi`？顯存為什麼幾乎沒隨並發上升？

### 口述稿

第 1 週看 `nvidia-smi`，是為了同時確認三件事：GPU 還在、既有服務沒被擠掉、vLLM 實際占用多少顯存。啟動前整卡大約已用 19694 MiB，剩餘約 12415 MiB。啟動後，既有服務仍大約 19614 MiB，`VLLM::EngineCore` 大約 7142 到 7164 MiB，整卡大約 26841 到 26863 MiB。

並發從 1 到 10，vLLM 顯存只從大約 7144 MiB 升到 7164 MiB，幾乎沒變。原因是啟動時 vLLM 已經按 `--gpu-memory-utilization 0.22` 把權重和 KV cache 空間預留下來。後面多來幾個短請求，主要是使用已經留好的 KV cache，不會再按請求數重新向系統申請一大塊顯存。

所以這次第 1 週的顯存結論是：服務能和既有負載共存，vLLM 占用大約 7.1 GB；短請求並發 10 沒有讓顯存明顯上漲。它不能說明滿 4096 context 時 cache 還很空，因為這次每個請求都很短。

### 要點

- `nvidia-smi` 用來確認共存、vLLM 占用和整卡用量。
- 啟動後 vLLM 大約占用 7.1 GB。
- 顯存先被預留，短請求並發上升時不一定再明顯增加。
- 並發 10 時顯存幾乎不變，不代表 KV cache 壓力永遠很低。
- 這次短請求遠沒用滿 4096，所以 cache 壓力不大。

### 背的時候抓住這一句

`nvidia-smi` 用來確認共存和實際占用；短請求並發上升時，顯存幾乎不變，是因為空間啟動時已經預留好了。

---

## 22. TPOT 和 ITL 差在哪？你報告為什麼主記 ITL？

### 口述稿

ITL 是 Inter-Token Latency，看相鄰兩個輸出 token 之間的間隔。TPOT 是 Time Per Output Token，通常表示第一個 token 之後，平均每個輸出 token 花多少時間。

在很多 serving 報告裡，兩者會很接近，因為都在描述 decode 階段有多快。我這次壓測輸出裡，並發 1 的平均 TPOT 和平均 ITL 都是 1.68 ms；並發 10 的平均 TPOT 和平均 ITL 都是 2.26 ms。差別比較容易出現在百分位：並發 10 時 P95 TPOT 是 2.28 ms，P95 ITL 是 2.58 ms。

實驗計畫要求記錄 ITL，所以基線表主記 ITL。面試時可以補一句：這次平均 TPOT 和平均 ITL 幾乎一樣，都在描述出字速度；我按實驗要求以 ITL 為準。

### 要點

- ITL：相鄰輸出 token 的間隔。
- TPOT：第一個 token 之後，平均每個輸出 token 的時間。
- 兩者都主要反映 decode 速度。
- 這次平均數幾乎相同：並發 1 為 1.68 ms，並發 10 為 2.26 ms。
- 報告主記 ITL，是因為第 1 週產出要求記 ITL。

### 背的時候抓住這一句

TPOT 和 ITL 都在看出字快不快；我這次平均數幾乎一樣，報告按要求主記 ITL。
