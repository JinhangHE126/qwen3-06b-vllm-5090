# RA 冲刺路线：Agent 工程 → 量化 / 微调 / 部署

> 适用场景：近期申请 Research Assistant / Research Engineer Intern，方向是模型量化、LoRA/QLoRA 微调、推理部署与评估。
>
> 与长期计划的关系：本文件是 **6～8 周临时主线**。15 个月计划（`StudyPlan_15_Months.md`）中的 Quant Developer 转型暂缓；Docker/Grafana 完整监控后移。冲刺结束后再回到长期路线。
>
> 当前进度锚点：15 个月计划第 1 个月第 2 周（vLLM 部署与性能基线）。不必等学完第 2 个月再做项目。

## 一、目标定位

### 优先投递

1. LLM Systems RA / Intern
2. Efficient LLM / Model Compression RA
3. Model Deployment / Inference Optimization Intern
4. Fine-tuning / Alignment Engineering RA
5. Research Engineer Intern（工程实现向）

### 暂不作为第一目标

- 提出新量化算法的算法研究型 RA
- 需要 CUDA kernel / 论文投稿闭环的深度研究岗
- Quant Developer 相关岗位（本冲刺期间暂停）

### 定位叙事

```text
过去：Agent / RAG 应用与工作流开发
现在：让 Agent 使用的小模型经过微调、压缩并高效部署
目标：LLM Systems / Model Optimization RA
```

申请材料中强调：私有化模型应用、数据清洗、评估与质量门禁、API 服务、可靠性意识。缺口写成可补齐项：训练实验、量化对比、质量与性能联合评估、可复现仓库。

---

## 二、时间投入

沿用原节奏，但主线切换：

- 每天：1.5 小时
- 每周：学习 6 天，休息或补进度 1 天
- 每周约 9 小时
- 冲刺合计约 54～72 小时

### 时间比例

- RA 项目与模型学习：80%
- 算法题 / 英语 / 论文阅读：20%
- Quant Developer：本冲刺期间暂停
- Docker / 完整 Grafana：主闭环完成后再补

### 每周固定节奏

- 周一：当前实验所需的最小理论
- 周二：文档 / 课程片段（只看卡住的部分）
- 周三、周四：代码实验
- 周五：评估、对照表、失败记录
- 周六：项目仓库、README、简历素材
- 周日：休息或补进度；可投 2～5 个定向岗位

### 执行原则

1. 课程只服务于当前实验；实验遇到什么再学什么。
2. 每个阶段必须留下可运行、可复现、可解释的结果。
3. 不以看完课程作为完成标准。
4. 不追求策略或准确率“刷到最好看”，优先保证评估集固定、对照公平、结论可复现。
5. 不使用公司机密数据、代码、Prompt 或内部文档。
6. 每完成一个对照实验，同步更新简历上的项目描述。

---

## 三、最小启动线：完成第 1 月第 2 周基线

达到下面四项后，立刻进入项目。预计再花 4～7 天。不必先做完所有并发组合，也不必先接 Grafana。

- [ ] `vllm serve` 启动开源小模型
- [ ] OpenAI-compatible API 与 Streaming 打通
- [ ] 跑通一次 Benchmark CLI 或等价压测脚本
- [ ] 得到 BF16 基线：显存、TTFT、TPOT/ITL、Tokens/s、P50/P95

### 基线固定配置（整段冲刺尽量不换）

| 项 | 建议 |
|---|---|
| 环境 | Linux + NVIDIA GPU（同一台机器贯穿） |
| 模型 | 0.5B～3B 开源模型，例如 Qwen 小尺寸 |
| 精度基线 | BF16 |
| 测试集 | 固定、可复现 |
| 记录 | 硬件、驱动、vLLM 版本、启动参数 |

### 本阶段退出标准

- [ ] 能独立启动服务并完成一次非流式 + 一次流式调用
- [ ] 有一张 BF16 基线表
- [ ] 能根据表格区分更像 TTFT 问题还是 decode/ITL 问题

---

## 四、6 周主路线

项目题目建议：

> 面向 Tool Calling / Structured Output 的小模型微调、量化与高效部署

主链路：

```text
公开 Tool Calling 数据
→ 清洗并拆分 Train / Validation / Test
→ 对小模型进行 LoRA / QLoRA
→ 测试工具选择和参数生成
→ AWQ 或 GPTQ 量化
→ vLLM 部署
→ 比较质量、显存、TTFT、ITL、吞吐
```

评估指标：

- Tool selection accuracy
- Argument exact match / JSON validity
- Format adherence rate
- 模型大小与显存
- TTFT、ITL、Tokens/s
- 并发下 P50/P95

### 第 1 周：BF16 基线与仓库骨架

对应长期计划：第 1 月第 2 周的收口。

#### 学习内容

- [ ] vLLM serving 与 OpenAI-compatible API
- [ ] TTFT、TPOT/ITL、P50/P95、Tokens/s、KV Cache 使用率
- [ ] 固定硬件与参数的对照实验方法

#### 实验

- [ ] 选定模型并跑通 serve
- [ ] 保存 BF16 基线
- [ ] 建立项目目录：`data/`、`train/`、`quantize/`、`serve/`、`eval/`、`reports/`
- [ ] 写一页 `baseline.md`：配置、表格、当前观察

#### 产出

- BF16 基线报告
- 可复现启动命令

#### 退出标准

- [ ] 同一套命令能再次跑出基线
- [ ] 报告写清环境与限制

---

### 第 2 周：一种 INT4 量化跑通

对应长期计划：第 2 个月量化部分，提前做。

本周只做通 **一种** INT4 方法，优先 AWQ 或 GPTQ 的 W4A16。

#### 学习内容

- [ ] BF16 / FP16 / INT8 / INT4
- [ ] Weight-only 与 Weight + Activation
- [ ] W8A16、W4A16、W8A8 的取舍
- [ ] PTQ 与 calibration
- [ ] GPTQ、AWQ 的基本区别

本周不学：所有量化算法并列实现、稀疏化、边缘端 llama.cpp、完整 QAT。

#### 实验

- [ ] 对同一个模型做 AWQ 或 GPTQ W4A16
- [ ] 比较 BF16 与 INT4：模型大小、显存、吞吐、TTFT/ITL、任务质量
- [ ] 记录校准数据来源与样本数

#### 产出

- 量化前后性能与质量对照表
- 半页结论：省了什么、掉了什么、什么情况下值得用

#### 退出标准

- [ ] 能量化、能加载、能在 vLLM 上对比 BF16
- [ ] 能解释为什么选 AWQ 或 GPTQ，而不是“因为它常见”

完成本周后：简历可写“进行中的模型压缩与 serving 项目”，并开始主要投递。

---

### 第 3 周：LoRA 微调

#### 学习内容

- [ ] SFT 数据格式与 Chat Template
- [ ] LoRA 的 rank、alpha、target modules
- [ ] PEFT、TRL 的最小训练流程
- [ ] Train / Validation / Test 拆分

本周不学：DPO/ORPO、DoRA、全参微调。

#### 实验

- [ ] 选定公开小数据集（优先 Tool Calling / 结构化输出相关）
- [ ] 清洗字段、统一对话格式
- [ ] 对 0.5B～3B 模型做一次 LoRA
- [ ] 记录训练 loss、validation loss、训练时间与显存
- [ ] 保存 Adapter，并与 Base 模型对比

#### 产出

- 训练配置文件
- Base vs LoRA 的初步质量对比

#### 退出标准

- [ ] 能说明数据如何拆分，以及为什么不能用测试集调参
- [ ] Adapter 能重新加载并完成推理

---

### 第 4 周：QLoRA 与固定评估

#### 学习内容

- [ ] QLoRA 与普通 LoRA 的差异
- [ ] 4-bit training
- [ ] 过拟合与数据泄漏
- [ ] 固定评估集的意义

#### 实验

- [ ] 在同一任务上跑一次 QLoRA（硬件不足则记录限制，改做更小模型或更短序列）
- [ ] 建立固定评估脚本
- [ ] 记录：训练显存、训练时间、任务成功率、格式遵循率
- [ ] 比较 Base、LoRA、QLoRA

质量变好、变差或过拟合都可以，但必须能解释。

#### 产出

- 固定评估集与评估脚本
- Base / LoRA / QLoRA 对比报告

#### 退出标准

- [ ] 评估可一键重跑
- [ ] 能指出至少一种失败样例及其可能原因

---

### 第 5 周：部署闭环与联合评估

#### 学习内容

- [ ] Adapter / 合并权重后的 vLLM 部署方式
- [ ] 量化模型在 serving 侧的兼容限制
- [ ] 质量指标与性能指标如何放在同一张表里读

#### 实验

目标链路：

```text
Base BF16
→ Fine-tuned / LoRA Adapter
→ Quantized model
→ 固定测试集
→ 性能与质量比较
```

核心结果表至少包含已跑通的组合：

| 配置 | 模型大小 | 显存 | TTFT | ITL | Tokens/s | P50/P95 | 任务质量 | 格式遵循 |
|---|---|---|---|---|---|---|---|---|
| Base BF16 | | | | | | | | |
| Base INT4 | | | | | | | | |
| Fine-tuned BF16 | | | | | | | | |
| Fine-tuned 后量化（若工具链支持） | | | | | | | | |

微调后再量化如果暂时不通，如实记录限制，不强行凑齐四组。

#### 产出

- 端到端部署说明
- 质量 + 性能联合对照表
- 一段瓶颈与取舍结论

#### 退出标准

- [ ] 能演示：加载模型 → 调 API → 跑评估 → 对照表格解释结果
- [ ] 能说明微调、量化、部署三者如何衔接

完成本周后：进入最强投递阶段。

---

### 第 6 周：项目求职化与面试准备

#### 完善仓库

- [ ] README：问题、方法、结果、复现步骤
- [ ] 架构图或链路图
- [ ] 环境与 GPU 信息
- [ ] 数据集说明与许可证
- [ ] 实验配置与随机种子
- [ ] 性能和质量表
- [ ] 失败实验
- [ ] 局限与下一步

招聘者应能快速回答：

1. 系统解决什么问题？
2. 为什么用 LoRA/QLoRA？
3. 为什么选 AWQ 或 GPTQ？
4. 量化节省了多少资源？质量下降多少？
5. 如何保证评估可复现？
6. 性能瓶颈在哪里？

#### 准备 3 分钟介绍

按上面 6 个问题各准备 2～4 句。能对着仓库现场演示更好。

#### 投递与面试

- [ ] 更新简历项目条目
- [ ] 准备量化、微调、KV Cache、TTFT/ITL 的口述
- [ ] 把 Agent 经历改写成“应用层 + 评估 + 正在补模型层”
- [ ] 每周定向投递，记录 JD 关键词与面试问题

#### 退出标准

- [ ] 仓库可被他人按 README 跑通主路径
- [ ] 能在 3 分钟内讲清项目取舍
- [ ] 已开始针对性投递并根据反馈迭代

---

## 五、可选第 7～8 周：补生产化，不阻塞投递

主闭环完成后，再补长期计划第 1 月第 3～4 周中对 RA 有帮助的部分：

### 第 7 周：故障与服务行为

- [ ] 高并发下 waiting/running 与延迟变化
- [ ] 长输入对 TTFT 的影响
- [ ] OOM / KV 耗尽的触发条件
- [ ] 超时、重试、限流的基本策略

产出：故障与恢复笔记（现象、指标、原因、缓解）。

### 第 8 周：Docker 与最小监控

- [ ] Docker 化 vLLM 服务
- [ ] 健康检查
- [ ] `/metrics` 接入 Prometheus
- [ ] Grafana 至少一个看板

产出：可复现的容器启动方式。未完成也不挡投递。

---

## 六、投递节奏

### 现在（基线尚未完成也可开始）

少量投匹配度高的岗位，用来测试简历反馈。描述保持诚实：

- 正在进行 efficient LLM serving 实验
- 已完成 vLLM 原理学习，正在做部署与性能基线
- 有 Agent / RAG 工程经验
- 计划完成 LoRA/QLoRA + INT4 Benchmark

### 完成第 2 周后

开始主要投递。此时应具备：

- vLLM 部署
- BF16 基线
- 一种 INT4 量化
- 性能 / 质量初步对比

### 完成第 5 周后

进入最强投递阶段。此时应具备完整闭环：

- 数据
- 微调
- 量化
- 评估
- 部署
- Benchmark

---

## 七、从原计划后移或暂停的内容

| 原计划内容 | 处理 |
|---|---|
| 第 1 月第 3 周故障实验 | 后移到可选第 7 周 |
| 第 1 月第 4 周 Docker + Grafana | 后移到可选第 8 周 |
| 第 2 个月量化 / 微调 / 评估 | 提前并入本冲刺第 2～5 周 |
| 第 3 个月 CS336 | 冲刺期间不作为主线 |
| 第 3 个月 RAG / Agent 生产化 | 用现有 Agent 经历支撑，不新开大项目 |
| 第 4 个月综合项目与开源 PR | 冲刺结束后再做；开源不作为 RA 投递门槛 |
| Quant 保留项 | 暂停 6～8 周 |
| 每周算法题 | 保留，每周 2 题即可，避免抢实验时间 |

---

## 八、冲刺验收

- [ ] 有一份 BF16 serving 基线
- [ ] 完成至少一种 INT4 量化及对照
- [ ] 完成一次 LoRA 微调，并尽量完成一次 QLoRA
- [ ] 有固定评估集，能比较 Base 与微调模型
- [ ] 能把模型或 Adapter 部署到 vLLM 并做性能测量
- [ ] 有质量与性能联合报告
- [ ] 仓库含 README、复现命令、失败记录与局限
- [ ] 简历与 3 分钟介绍已对齐该项目
- [ ] 已开始定向投递 RA / Intern 岗位

---

## 九、推荐材料（按需查阅）

只在当前实验需要时打开：

1. 部署与基线：`Fast & Efficient LLM Inference with vLLM/Labs/Lab6/L6.ipynb`
2. 量化概念：`Fast & Efficient LLM Inference with vLLM/4.LLM Optimization Fundamentals.md`
3. 量化工具：`Fast & Efficient LLM Inference with vLLM/5.Optimizing a Model with LLM Compressor.md`
4. Benchmark：[vLLM Benchmark CLI](https://docs.vllm.ai/en/latest/benchmarking/cli/)
5. 量化支持：[vLLM Quantization](https://docs.vllm.ai/en/latest/features/quantization/)
6. 课程范围可参考 15 个月计划第 2 个月列出的课程，但完成标准仍以本文件的实验与产出为准

---

## 十、每周复盘模板

```text
本周目标：
实际完成：
表格 / 脚本 / 报告路径：
失败与原因：
对简历可写的一句话：
下周只做的一件最重要的事：
是否投递：岗位与反馈
```
