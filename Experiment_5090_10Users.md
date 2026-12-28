# 5090 实验方案：小模型部署、量化、微调，并支持约 10 人同时使用


>
> 目标：在 5090 上把 `Qwen/Qwen3-0.6B` 部署成可调用服务，完成 BF16 基线、INT4 量化、LoRA 微调，并验证大约 10 人可以同时使用。
>
> 原则：先动手，卡住再查理论；一次只改一个变量；只用公开模型和公开数据。

## 一、实验目标

在一张 5090 上完成：

1. 用 vLLM 部署开源小模型。
2. 提供 OpenAI 兼容 API。
3. 验证大约 10 人可以同时调用。
4. 记录 1 人使用和 10 人同时使用时的速度、排队和显存。
5. 做一次 GPTQ W4A16 量化，并在 10 人并发下对比 BF16。
6. 做一次 LoRA 微调，并做固定评估。
7. 选出一个适合约 10 人同时使用的配置。

多人同时使用，靠的是 vLLM 服务一直开着并接待并发请求。量化的作用是让这 10 人用得更省显存、通常也更能扛。

---

## 二、全程固定配置

整段实验尽量不换机器、不换模型、不换测试方法。

| 用途 | 用什么 |
|---|---|
| 机器 | 5090 服务器 |
| 模型 | `Qwen/Qwen3-0.6B` |
| 精度基线 | BF16 |
| 上下文长度 | `max-model-len 4096` |
| 服务 | vLLM，端口 `8000` |
| 调用 | OpenAI 兼容接口 |
| 压测 | `vllm bench serve` |
| 量化 | `llm-compressor`，GPTQ，W4A16 |
| 微调 | Transformers + PEFT + TRL |
| 量化校准数据 | 公开数据，例如 WikiText，约 256 条 |
| 微调数据 | 公开小指令集或公开 Tool Calling 数据 |
| 记录 | `nvidia-smi`、压测输出、Markdown 报告 |

服务地址：

```text
http://服务器IP:8000/v1
```

大约 10 个人都请求这一个地址。

建议工作目录：

```text
~/ra-exp/
  serve/
  quantize/
  train/
  eval/
  reports/
```

数据约定：

- 只用公开模型和公开数据。
- 不使用公司客户数据、内部文档、内部 Prompt、内部代码。
- 实验使用独立 Python 环境，不改系统默认环境。
- 每次实验前确认 GPU 空闲；结束后释放进程。

---

## 三、第 1 周：部署，并验证 10 人能同时用

### 做什么

1. 确认 GPU 可用。
2. 安装 vLLM。
3. 启动 BF16 服务。
4. 调通一次普通请求和一次 Streaming。
5. 看一眼 `/metrics`。
6. 压测并发 1 和并发 10。

### 用什么

- `nvidia-smi`
- vLLM
- `curl` 或 OpenAI Python 客户端
- `vllm bench serve`
- 参考：`Fast & Efficient LLM Inference with vLLM/Labs/Lab6/L6.ipynb`

### 怎么做

先检查环境和安装：

```bash
nvidia-smi

uv venv ~/ra-env --python 3.12 --seed
source ~/ra-env/bin/activate
uv pip install vllm --torch-backend=auto
vllm download-kernels
python -c "import torch, vllm; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_capability(0), vllm.__version__)"
```

5090 的 GPU 能力应显示为 `(12, 0)`。如果出现 `no kernel image is available`，先解决驱动和 vLLM 版本，再继续。

启动服务：

```bash
source ~/ra-env/bin/activate
vllm serve Qwen/Qwen3-0.6B \
  --dtype bfloat16 \
  --max-model-len 4096 \
  --host 0.0.0.0 \
  --port 8000
```

另开一个终端，确认服务活着：

```bash
curl http://服务器IP:8000/v1/models
```

然后完成：

1. 一次非流式聊天请求。
2. 一次 `stream=True` 的流式请求。
3. 查看监控：

```bash
curl -s http://localhost:8000/metrics | grep -E "num_requests|cache_usage|tokens_total"
```

服务保持运行，开始压测：

```bash
# 1 人使用
vllm bench serve \
  --backend vllm \
  --model Qwen/Qwen3-0.6B \
  --endpoint /v1/completions \
  --dataset-name random \
  --random-input-len 64 \
  --random-output-len 128 \
  --num-prompts 40 \
  --max-concurrency 1 \
  --save-result \
  --result-dir ./reports/bf16

# 约 10 人同时使用
vllm bench serve \
  --backend vllm \
  --model Qwen/Qwen3-0.6B \
  --endpoint /v1/completions \
  --dataset-name random \
  --random-input-len 64 \
  --random-output-len 128 \
  --num-prompts 100 \
  --max-concurrency 10 \
  --save-result \
  --result-dir ./reports/bf16
```

压测时同时观察：

```bash
watch -n 1 nvidia-smi
curl -s http://localhost:8000/metrics | grep -E "num_requests_running|num_requests_waiting|cache_usage"
```

从压测结果中记录：TTFT、ITL、P50、P95、Tokens/s、失败数。显存用 `nvidia-smi` 记录。

### 本周产出

`reports/baseline.md`

内容包括：

- 驱动、CUDA、vLLM 版本、启动命令
- 下面这张表

| 并发 | TTFT | ITL | P50 | P95 | Tokens/s | 显存 | 失败数 |
|---|---|---|---|---|---|---|---|
| 1 | | | | | | | |
| 10 | | | | | | | |

- 三句观察：
  - 10 人同时用时，服务是否稳定
  - 比 1 人使用时慢了多少
  - 慢主要是在等第一个字，还是后面出字变慢

### 本周完成标准

- [ ] 能自己启动服务
- [ ] 非流式和 Streaming 都调通
- [ ] 并发 10 的压测能跑完
- [ ] 有 BF16 基线表

---

## 四、第 2 周：量化后，再测一次 10 人同时用

### 做什么

1. 把同一个模型做成 GPTQ W4A16。
2. 比较压缩前后的模型大小。
3. 用 vLLM 部署量化模型。
4. 仍然测并发 1 和并发 10。
5. 和 BF16 的 10 人结果对比。
6. 用 10 条固定问题，看回答有没有明显变差。

### 用什么

- `llm-compressor` 的 `oneshot`
- GPTQ，`scheme="W4A16"`
- 校准数据：WikiText，约 256 条
- 参考：`Fast & Efficient LLM Inference with vLLM/Labs/Lab4/L4.ipynb`
- 部署和压测：继续用 vLLM，命令尽量和第 1 周相同

### 怎么做

1. 按 Lab4 的流程跑 `oneshot`，输出到 `quantize/`。
2. 记录原始模型和量化模型的文件夹大小。
3. 停掉 BF16 服务，启动量化模型：

```bash
vllm serve ./quantize/Qwen3-0.6B-W4A16 \
  --max-model-len 4096 \
  --host 0.0.0.0 \
  --port 8000
```

4. 用第 1 周同一套 bench 命令，再测并发 1 和并发 10。
5. 准备 10 条固定问题，分别问 BF16 和 INT4，人工看回答差异。

本周只做 GPTQ W4A16，不同时学习 AWQ。

### 本周产出

`reports/quant_compare.md`

| 配置 | 并发 | 模型大小 | 显存 | TTFT | ITL | P95 | Tokens/s | 失败数 | 回答质量 |
|---|---|---|---|---|---|---|---|---|---|
| BF16 | 10 | | | | | | | | |
| INT4 | 10 | | | | | | | | |

结论只回答一件事：

> 给大约 10 个人同时用时，INT4 是否比 BF16 更合适？

### 本周完成标准

- [ ] 能量化、能加载、能部署
- [ ] 有 BF16 与 INT4 在 10 人并发下的对照表
- [ ] 能说明为什么选 GPTQ W4A16

---

## 五、第 3 周：LoRA 微调

### 做什么

1. 选一个公开小数据集。
2. 拆成训练集、验证集、测试集。
3. 对 `Qwen3-0.6B` 做一次 LoRA。
4. 保存 Adapter。
5. 重新加载，和原始模型答同一批测试题。

### 用什么

- Transformers
- PEFT
- TRL
- 公开指令数据或公开 Tool Calling 数据
- 记录训练 loss、验证 loss、训练时间、显存

### 怎么做

1. 先把数据字段统一成对话格式。
2. 测试集先封存，不拿来调参。
3. 用较小的 rank 先跑通，例如能完成一次完整训练即可。
4. 保存 Adapter 到 `train/`。
5. 用测试集比较 Base 和 LoRA。

这一周先不追求 10 人压测，先把微调跑通。

### 本周产出

- `train/` 里的训练配置和 Adapter
- `reports/lora_compare.md`：Base vs LoRA

### 本周完成标准

- [ ] 能说明数据如何拆分
- [ ] Adapter 能重新加载并完成推理
- [ ] 有 Base vs LoRA 的初步对比

---

## 六、第 4 周：固定评估，并测微调后能否给 10 人用

### 做什么

1. 写一个固定评估脚本。
2. 比较 Base 和 LoRA。
3. 有时间再做一次 QLoRA。
4. 把微调后的模型部署起来，再测一次并发 10。
5. 记下至少 1 个失败样例，并写可能原因。

### 用什么

- 自己写的 Python 评估脚本
- 指标先用简单的：答对没有、格式对不对、JSON 是否合法
- QLoRA：同一套数据，4-bit 加载后再训 LoRA
- 部署和压测：继续用 vLLM，并发测 10

### 怎么做

1. 评估脚本固定题目、固定模型路径、固定输出文件。
2. 同一脚本分别跑 Base、LoRA，以及可选的 QLoRA。
3. 把最终要给 10 人用的微调模型部署到 vLLM。
4. 再跑一次 `--max-concurrency 10`。

### 本周产出

- `eval/` 评估脚本
- `reports/finetune_compare.md`：Base / LoRA / QLoRA 对比表
- 微调模型在 10 人并发下的简表

### 本周完成标准

- [ ] 评估可重复运行
- [ ] 能指出至少一种失败样例
- [ ] 微调后的模型能部署，并完成 10 人并发测试

---

## 七、第 5 周：选出“10 人同时用”的最终配置

### 做什么

把已经跑通的配置，都在并发 10 下再测一遍：

- Base BF16
- Base INT4
- LoRA 后的模型
- LoRA 后再量化。如果这一步不通，就写明不通。

### 用什么

- vLLM
- `vllm bench serve`，`--max-concurrency 10`
- 第 4 周的固定评估脚本
- `nvidia-smi`

### 怎么做

1. 每个配置都用同一套压测参数。
2. 每个配置都跑同一套质量评估。
3. 把性能和质量放进同一张表。
4. 选定一个最适合 10 人同时使用的配置。

### 本周产出

`reports/final_compare.md`

| 配置 | 10 人并发是否稳定 | P95 | Tokens/s | 显存 | 任务质量 | 是否推荐给 10 人用 |
|---|---|---|---|---|---|---|
| Base BF16 | | | | | | |
| Base INT4 | | | | | | |
| LoRA | | | | | | |
| LoRA + INT4 | | | | | | |

再加一段结论：

- 什么情况下值得量化
- 什么情况下值得微调
- 最终给 10 人同时使用的是哪一个配置，为什么

### 本周完成标准

- [ ] 已跑通的配置都完成了 10 人并发测试
- [ ] 有质量与性能联合表
- [ ] 能解释最终为什么选这个配置

---

## 八、第 6 周：整理成可复现的小服务说明

### 做什么

把前 5 周的结果收成一份别人能按文档复现的说明。

### 用什么

- 前 5 周的报告和结果文件
- 启动命令、调用示例
- 环境和版本记录

### 怎么做

README 至少写清：

1. 这个服务解决什么问题。
2. 如何启动。
3. 如何调用。
4. 10 人同时使用时表现如何。
5. 为什么做量化，为什么做 LoRA。
6. 最终推荐哪个配置。
7. 已知限制和失败记录。

### 本周产出

- `README.md`
- 启动命令、调用示例
- 10 人并发结果表
- 失败记录和限制
- 3 分钟说明稿

### 本周完成标准

- [ ] 别人可以按 README 跑通主路径
- [ ] 能在 3 分钟内讲清最终方案
- [ ] 结果表、命令、限制都在仓库里

---

## 九、现在立刻做的第一件事

上 5090 后只做这 4 步：

1. 运行 `nvidia-smi`
2. 启动服务：

```bash
vllm serve Qwen/Qwen3-0.6B \
  --dtype bfloat16 \
  --max-model-len 4096 \
  --host 0.0.0.0 \
  --port 8000
```

3. 调通一次普通请求
4. 跑一次 `--max-concurrency 10` 的压测

这 4 步做完，就说明“大约 10 个人同时用”已经开始落地。

---

## 十、每周复盘

```text
本周目标：
实际完成：
10 人并发是否跑通：
表格 / 脚本 / 报告路径：
失败与原因：
下周只做的一件最重要的事：
```
