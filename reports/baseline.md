# BF16 基線報告

實驗日期：2026-12-28  
階段：第 1 週，BF16 部署與並發 1 / 10 壓測

這份報告只記錄個人實驗結果。服務當時跑在共用的 5090 伺服器上，報告本身保存在本地，不寫回伺服器。

---

## 1. 環境

| 項目 | 值 |
|---|---|
| GPU | NVIDIA GeForce RTX 5090，32607 MiB |
| Compute Capability | 12.0 |
| Driver | 595.91.07 |
| Host CUDA（驅動回報） | 13.2 |
| 容器 CUDA | 13.0 |
| PyTorch | 2.14.0+cu130 |
| vLLM | 0.35.0 |
| 映像 | `vllm/vllm-openai:latest` |
| 映像 digest | `sha256:d1fdd7c61c747b95f00d537e5209733025e207e32b6af81ab3028ccf424cbef0` |
| 映像建立時間 | 2026-12-08 |
| 模型 | `Qwen/Qwen3-0.6B` |
| 精度 | BF16 |
| 上下文 | `max-model-len 4096` |
| 服務埠 | 8000 |
| 容器名 | `qwen3-06b-bf16` |

GPU 檢查輸出：

```text
2.14.0+cu130 13.0 (12, 0) 0.35.0
```

---

## 2. 共存條件

實驗期間，同一張 5090 上還有既有推理服務在跑，因此沒有清空 GPU。

啟動前：

- 既有服務約占用 19614 MiB
- 整卡已用 19694 MiB
- 剩餘約 12415 MiB

因此 vLLM 沒有使用預設高顯存比例，而是限制為：

```text
--gpu-memory-utilization 0.22
```

啟動後觀察：

| 進程 | 顯存 |
|---|---|
| 既有服務 | 19614 MiB |
| `VLLM::EngineCore` | 約 7142–7164 MiB |
| 整卡 | 約 26841–26863 MiB |

`VLLM::EngineCore` 是 GPU 進程名，對應的 Docker 容器名是 `qwen3-06b-bf16`。

vLLM 啟動日誌中的容量估計：

```text
GPU KV cache size: 42,496 tokens
Maximum concurrency for 4,096 tokens per request: 10.38x
```

---

## 3. 啟動命令

```bash
docker run -d \
  --name qwen3-06b-bf16 \
  --gpus all \
  --ipc=host \
  -p 8000:8000 \
  -v ~/ra-exp/hf-cache:/root/.cache/huggingface \
  vllm/vllm-openai@sha256:d1fdd7c61c747b95f00d537e5209733025e207e32b6af81ab3028ccf424cbef0 \
  --model Qwen/Qwen3-0.6B \
  --dtype bfloat16 \
  --max-model-len 4096 \
  --gpu-memory-utilization 0.22 \
  --host 0.0.0.0 \
  --port 8000
```

補充：

- 第一次下載 `Qwen/Qwen3-0.6B` 約 147 秒，checkpoint 大小 1.40 GiB
- 權重載入約 1.12 GiB
- 可用 KV cache 約 4.97 GiB，其後擴成約 4.54 GiB
- 模型 `generation_config.json` 覆蓋了預設採樣參數：`temperature=0.6`、`top_k=20`、`top_p=0.95`

---

## 4. API 調通

服務地址：

```text
http://127.0.0.1:8000/v1
```

### `/v1/models`

已返回 `Qwen/Qwen3-0.6B`，`max_model_len` 為 4096。

### 非流式聊天

請求要點：`enable_thinking: false`，`max_tokens: 128`  
模型回覆：

```text
我是AI助手，致力于提供帮助和支持。
```

- `finish_reason`: `stop`
- `reasoning`: `null`
- prompt tokens: 17
- completion tokens: 10

### Streaming

請求要點：`stream: true`，題目為「從1數到10」  
結果：陸續返回 token，最後有 `data: [DONE]`。  
回答先重複題目，再列出 `1, 2, ..., 10`。這次只驗證流式輸出可用，不把回答品質當作第 1 週指標。

### `/metrics`（兩次手工請求之後）

| 指標 | 值 |
|---|---|
| `vllm:num_requests_running` | 0 |
| `vllm:num_requests_waiting` | 0 |
| `vllm:kv_cache_usage_perc` | 0 |
| `vllm:prompt_tokens_total` | 35 |
| `vllm:generation_tokens_total` | 49 |

---

## 5. 壓測方法

壓測客戶端同樣使用上述 vLLM 映像，但不掛 GPU，只向已啟動的服務發 HTTP 請求。

共同參數：

- `--backend vllm`
- `--endpoint /v1/completions`
- `--dataset-name random`
- `--random-input-len 64`
- `--random-output-len 128`

並發設定：

| 並發 | `--num-prompts` | `--max-concurrency` |
|---|---|---|
| 1 | 40 | 1 |
| 10 | 100 | 10 |

並發 10 額外加了 `--metric-percentiles 50,95,99`。並發 1 當時使用預設百分位，因此只有中位數和 P99。

伺服器上的原始結果檔：

```text
~/ra-exp/reports/bf16/vllm-infqps-concurrency1-Qwen3-0.6B-20261228-094039.json
~/ra-exp/reports/bf16/vllm-infqps-concurrency10-Qwen3-0.6B-20261228-094137.json
```

這兩個 JSON 目前仍在伺服器，尚未複製到本地。

---

## 6. BF16 基線表

| 並發 | TTFT | ITL | P50 | P95 | Tokens/s | 顯存 | 失敗數 |
|---|---|---|---|---|---|---|---|
| 1 | 9.88 ms | 1.68 ms | TTFT 9.77 ms；ITL 1.69 ms | 未輸出 P95；P99 TTFT 13.76 ms，P99 ITL 1.98 ms | 571.55 | vLLM 約 7144 MiB；整卡約 26843 MiB | 0 |
| 10 | 16.48 ms | 2.26 ms | TTFT 15.64 ms；ITL 2.26 ms | TTFT 25.27 ms；ITL 2.58 ms | 4205.20 | vLLM 約 7164 MiB；整卡約 26863 MiB | 0 |

補充數字：

| 並發 | 成功請求 | 總時間 | 請求吞吐 | 輸出 token 吞吐 | P99 TTFT | P99 ITL |
|---|---|---|---|---|---|---|
| 1 | 40 / 40 | 8.96 s | 4.47 req/s | 571.55 tok/s | 13.76 ms | 1.98 ms |
| 10 | 100 / 100 | 3.04 s | 32.85 req/s | 4205.20 tok/s | 26.24 ms | 3.02 ms |

顯存取自壓測前後的 `nvidia-smi`。並發 10 剛結束時 GPU-Util 為 41%、功耗 263 W，屬於剛跑完的餘量，不是服務卡住。

---

## 7. 觀察

1. 10 路並發時服務穩定：100 個請求全部成功，失敗數為 0。
2. 比 1 人使用時稍慢：平均 TTFT 從 9.88 ms 升到 16.48 ms，平均 ITL 從 1.68 ms 升到 2.26 ms。
3. 變慢主要是第一個字稍晚出現；後續出字仍然很快。輸出吞吐從 571.55 tok/s 升到 4205.20 tok/s，代表多人請求有被 batch 在一起處理。

以這次短請求結果看，BF16 的 `Qwen3-0.6B` 可以在保留既有服務的前提下，支撐大約 10 路同時呼叫。

---

## 8. 限制

- 這次壓測是輸入 64、輸出 128 的短請求，不代表 10 路都使用滿 4096 context。
- 啟動日誌估計，滿 4096 context 時最大並發約 10.38 路，長上下文會比這次更緊。
- 壓測走 `/v1/completions`，和手工驗證用的 `/v1/chat/completions` 不是同一條路徑。
- 聊天驗證時關閉了 thinking；壓測未額外設置 chat template。
- 並發 1 沒有輸出 P95。
- 壓測輸出中的 `Peak concurrent requests` 分別為 6 和 40，與設定的 max concurrency 不一致，先記錄，不作為結論依據。
- 服務與既有 GPU 負載共存，數字包含「非整卡獨佔」這個前提。

---

## 9. 第 1 週完成情況

- [x] 能自己啟動服務
- [x] 非流式和 Streaming 都調通
- [x] 並發 10 的壓測能跑完
- [x] 有 BF16 基線表
