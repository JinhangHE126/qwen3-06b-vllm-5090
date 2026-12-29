# 面試問題

用於背誦。範圍先收第 1 週 serving 相關概念。每題先記「口述稿」，再記「要點」。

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
