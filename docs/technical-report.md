# VoxCPM-Unified-1B 技术报告

**一套权重，五种语音能力：统一语音理解与生成模型（300k Full-Task 版本）**

| 项 | 内容 |
|---|---|
| 版本 | v1.0 · 300k full-task |
| 报告日期 | 2026-11-30 |
| 状态 | 训练完成，离线全量评测完成 |
| 支持语言 | 中文、英文（音色设计另含少量日语等多语素材） |
| 主干规模 | VoxCPM-1b（28 层 / 2048 隐藏），外挂 Qwen3-Omni-30B-A3B audio tower（全量微调） |
| 训练规模 | 两阶段合计约 500k 步，16×H100 |
| 一句话结论 | 同一套权重同时打通 ASR / TTS / 描述 / 问答 / 音色设计：ASR 3.88%，Seed-TTS EN 2.089 / ZH 1.146；以约 0.2pp 的 TTS WER 为代价，换来 ASR 提升与 QA / Caption / VD 三项新增能力。 |

---

## 摘要

VoxCPM-Unified-1B 是一个中英双语的统一语音模型。与"为每个任务单独训练一个模型"的常见做法不同，它用同一套 checkpoint，通过数据侧的指令路由，同时覆盖**语音识别（ASR）、语音合成（TTS）、语音描述（Caption）、语音属性问答（QA）与音色设计／可控合成（VD）**五种能力。

模型主干沿用 VoxCPM-1b 的共享 GPT-style backbone；生成侧为 LocEnc + LocDiT 流匹配解码、FSQ 512/9 标量量化与 8 层残差语言模型（RSLM）；理解侧挂载 Qwen3-Omni-30B-A3B 的 audio encoder tower，并以较小学习率全量微调。训练采用两阶段课程：先在 Emilia 中英 ASR/TTS 双语数据上以 200k 步学稳生成与转写基座，再以 300k 步在 51 条、总权重 120 的五任务混合数据上做 weight-only 续训。

在离线全量评测上，模型取得 ASR 合并集 **3.88%**、Seed-TTS EN **2.089% WER / 0.599 SIM**、ZH **1.146% CER / 0.690 SIM**、属性问答 EN **39.9 / 64.7**、ZH **13.1 / 43.3**（exact / soft）、描述质量 layer C accurate EN **19.5** / ZH **12.5**、InstructTTSEval 宏平均 EN **69.5** / ZH **76.6**。

报告同时披露了评测口径中的关键限制：Caption 与 QA 属**同域 held-out**，ASR 训练使用了 LibriSpeech 的 train 划分，音色设计训练集包含 InstructTTSEval 分布上的蒸馏数据。因此上述部分指标应理解为"同分布上限"而非跨域泛化能力，这一点对下游使用者尤其重要。

> **Abstract (EN)** — VoxCPM-Unified-1B is a bilingual speech foundation model that serves ASR, TTS, speech captioning, attribute QA and voice design from a single set of weights, routed entirely by instruction tags in the data pipeline. The backbone pairs a 28-layer VoxCPM-1b transformer with FSQ 512/9 quantization, an 8-layer residual language model and a fully fine-tuned Qwen3-Omni audio tower. Trained in two stages (~500k steps on 16×H100), it reaches 3.88% combined ASR error, 2.089% / 1.146% Seed-TTS WER/CER for EN/ZH, and remains competitive with task-specific baselines. We explicitly disclose benchmark overlap that makes several numbers same-domain rather than cross-domain.

---

## 1. 模型定位

### 1.1 一个模型，五种能力

`VoxCPM-Unified-1B` 不是五个独立 checkpoint 的集合，而是一个**全任务统一模型**。五种能力通过数据侧的 `extra_info` 指令字段路由到同一套权重：

| 能力 | 训练路由 | 输入 → 输出 |
|---|---|---|
| ASR | `task=asr; lang=en/zh` | 音频 + 转写指令 → 文本 |
| Caption | `task=asr; instr=caption` | 音频 + 描述指令 → 声学／风格描述 |
| QA | `task=asr; instr=qa; qa_repeat=3` | 音频 + 问题 → 答案（闭集／开放词表） |
| TTS | `task=tts; instr=synthesize` | 文本 + 合成指令 → 音频 |
| Voice Design（VD） | `task=tts; instr=control` | 文本 + 音色／风格描述 → 音频 |

理解类任务共用同一条"音频 → tower → prenet → backbone → 文本"路径，生成类任务共用同一条"文本 → backbone → FSQ/RSLM → AudioVAE → 波形"路径。指令既是任务开关，也是同一路径内的行为约束。

### 1.2 为什么要统一，以及代价

统一模型的直接收益是**部署与维护成本**：一个 checkpoint、一套推理脚本、一次量化与加速工作即可覆盖五类需求。

代价则体现在纯合成质量上。本模型的基座——即两阶段课程第一阶段训得的 200k checkpoint——在 Seed-TTS 上达到 EN **1.864 / 0.617**、ZH **1.033 / 0.694**，均优于本模型的 EN 2.089 / ZH 1.146。也就是说，多任务统一让 EN TTS 付出了约 0.23pp WER、ZH 约 0.11pp CER 的代价，换来 ASR 从 4.51% 降到 3.88%，以及 QA、Caption、VD 三项从无到有的能力。

这是一个**显式的工程取舍**，而非能力上限：

- 若目标只有纯 TTS，应选择阶段一的基座模型；
- 若需要五项能力同时可用，本模型是当前最均衡的选择；
- 下游若对合成质量极度敏感，可将本模型与专用 TTS 模型并行部署，按场景路由。

---

## 2. 模型架构

### 2.1 总览

| 模块 | 配置 |
|---|---|
| Base LM | VoxCPM-1b：28 层，hidden 2048，FFN 6144，16 heads，GQA（2 query groups，kv_channels 128），RoPE，RMSNorm，vocab 73,448，tied embeddings，训练序列 4096（RoPE 最大 32k） |
| 音频生成 | LocEnc 12L + LocDiT 12L（flow matching）+ **FSQ 512/9**（`scalar_quantization_latent_dim=512`，`scale=9`）+ **RSLM 8L**（残差语言模型，无 RoPE） |
| 音频理解 | Qwen3-Omni-30B-A3B 的 audio tower，`qwen_audio_tune_mode=full`，tower 学习率 1e-5；Qwen audio prenet + 1 层双向 prenet LM |
| 音频编解码 | AudioVAE（非蒸馏版本，48 kHz 解码） |
| 特征维度 | `feat_dim=64` |
| 关键开关 | `use_scalar_quantization=True`、`residual_lm_mode=True`、`no_residual_lm=False`、`asr_qwen_audio_prenet=True`、`asr_qwen_audio_direct=False` |

### 2.2 理解路径（ASR / Caption / QA）

音频经 Qwen3-Omni audio tower 编码，通过 audio prenet 与 1 层双向 prenet LM 对齐到文本空间，再与文本指令拼接后送入 base LM，自回归输出文本。

> **部署注意**：必须开启 `--enable-asr-instruction`。该开关关闭时，`instr=caption` / `instr=qa` 会**静默退化为普通 ASR**——不报错，但输出变成转写结果。这是该架构最容易被误配置的一处。

### 2.3 生成路径（TTS / VD）

文本与指令进入 base LM，得到隐变量后经 LocDiT 流匹配解码，配合 FSQ 512/9 标量量化与 8 层 RSLM 做残差细化，最后由 AudioVAE 解码为 48 kHz 波形。`instr=synthesize` 为纯朗读合成，`instr=control` 依据文本中的音色／风格描述做可控合成。

### 2.4 与消融臂的架构差异

| 臂 | 音频生成 | Qwen tower | 说明 |
|---|---|---|---|
| **本模型** | FSQ 512/9 + RSLM 8L | 全量微调，lr 1e-5 | 主模型 |
| Abl-CE0 | 同上 | 全量微调 | 同数据、仅关闭 caption/QA CE 的消融 |
| Abl-CE01 | 同上 | 全量微调 | CE=0.1 + 旧版 VD 数据 |
| Abl-noFSQ-1/2 | **无 FSQ / 无 RSLM** | **冻结** | 旧 dense 基线 |
| Abl-FSQnorm | FSQ 512/9 + RSLM + **FSQ 输入归一化** | 全量微调 | 归一化验证臂 |

架构结论很明确：**FSQ + RSLM + tower 全量微调**是 ASR 能力从 7% 级进入 4% 级的关键，无 FSQ／冻结 tower 的两条基线 ASR 分别为 7.12% 与 7.76%。

---

## 3. 训练数据

### 3.1 组成与配比

训练集共 **51 条数据项、总权重 120**。配比按三层控制：

- **理解 : 生成 = 30 : 90 = 1 : 3**
- **理解内部 ASR : QA : Caption = 24 : 3 : 3 = 8 : 1 : 1**
- **生成内部 TTS : VD = 60 : 30 = 2 : 1**

| 任务组 | 权重 | 占比 | 主要组成 |
|---|---:|---:|---|
| 理解 ASR | **24.0** | 20.0% | EN 11.1004（Emilia EN 5.3986 + LibriSpeech 5.7018）；ZH 12.8996（Emilia ZH 8.1822 + AISHELL 3.7174 + WenetSpeech 1.0） |
| 理解 QA | **3.0** | 2.5% | EN 1.7277（ParaSpeechCaps）；ZH 1.2723（8 个中文集合，含表达性、播客、短视频、电台、ASMR 等品类） |
| 理解 Caption | **3.0** | 2.5% | EN 1.5（ParaSpeechCaps 1.25 + CapSpeech-PT 0.25）；ZH 1.5（表达性语音 0.70、上下文语音 0.55、游戏语音 0.10 等） |
| 生成 TTS | **60.0** | 50.0% | Emilia EN 29.0722 + Emilia ZH 30.9278 |
| 生成 VD | **30.0** | 25.0% | 27 个集合；音色池主集 19.56 + 其他可控语音 10.44 |
| **合计** | **120.0** | **100%** | 51 条；理解 30 + 生成 90 |

### 3.2 主要数据源

**公开数据集（可直接引用）**

- **Emilia 2024-11-04（EN / ZH）**：TTS 与 ASR 的主粮。同一份音频分别注册为 `instr=synthesize`（生成）与 `task=asr`（理解）两种视图，是"生成与理解共享声学分布"的核心设计。
- **LibriSpeech（sentence-case，clean-100/360 + other-500 合并）**：英文 bench ASR，约 281,241 行 / 966 小时，权重 5.7018，300k 步下约 2.5 个 epoch。
- **AISHELL（1 + 3 合并）**：中文 bench ASR，约 183,360 行 / 213 小时，权重 3.7174，约 2.5 个 epoch。
- **WenetSpeech**：中文 ASR 的域多样性补充，权重 1.0，约 2k 音频小时。
- **ParaSpeechCaps**：英文描述（1.25）、英文问答（1.7277）与 VD 双注册（0.88）三重复用，约 107 万行。
- **CapSpeech-PT**：英文描述的长句散文多样性（0.25）与 VD 双注册（0.406），约 814 万行。

**自有采集与清洗集合（按品类描述）**

- 中文 Caption／QA：表达性语音、有声书与播客上下文、游戏语音、电台、短视频、ASMR 等品类，其中上下文类集合约 105 万行。
- 中文 VD：以行级标注的音色池为主，其中最大单一集合约 158 万行；另有若干情绪、克隆与描述集合。VD 组共 27 个集合。

**污染披露**：VD 训练集中包含 4 个在 InstructTTSEval 分布上做蒸馏的集合，部分样本含评测原文。这批数据已确认纳入训练，因此 **ITE 指标应视为同分布／偏乐观结果**，不能当作完全无污染的泛化指标。

### 3.3 数据曝光

300k 步 × GBS 16 ≈ **480 万样本**；checkpoint 记账的 `audio_duration_consumed` 合计约 **3.94 万音频小时**（平均约 29.5 秒/样本）。

| 数据 | 约曝光（300k 累计） |
|---|---|
| Emilia TTS EN/ZH | ~0.25 epoch |
| Emilia ASR EN/ZH | ~0.06–0.08 epoch |
| WenetSpeech | ~0.01 epoch |
| AISHELL / LibriSpeech bench ASR | ~2.5 epoch（按实测 ~49.3 行/步校准） |
| QA | ~0.21 epoch |
| Caption | 0.004–0.27 epoch（各集合差异极大） |
| VD 音色池主集 | ~1.1 epoch |
| VD 其他集合 | 多数 0.8–1.2 epoch；描述类小池 0.56–0.86；CapSpeech-PT ~0.006 |

基座（阶段一）已消费 Emilia EN TTS 1.632 / ZH TTS 1.457 epoch，EN ASR 1.019 / ZH ASR 0.675 / WenetSpeech 0.857，合计 1.0318 亿行、加权 1.136。因此累计 TTS 曝光约 1.9 / 1.7 epoch。

**读法**：第二阶段的 300k 步并不是从零学 TTS，而是"保住生成、补上理解与音色设计"。这一点解释了为什么生成侧指标在 300k 期间基本稳定、而 ASR 大幅下降。

### 3.4 配比设计逻辑

- **理解 : 生成 = 1 : 3** — 生成仍是主体，避免多任务理解数据把 TTS 拉崩；同时以 30 份理解数据补足 ASR / QA / Caption。
- **ASR : QA : Caption = 8 : 1 : 1** — ASR 是理解侧主粮，QA 与 Caption 是小份"能力注入"。
- **TTS : VD = 2 : 1** — 相较早期 5 : 1 显著提高 VD 曝光，纯 TTS 仍占生成侧三分之二。
- **bench ASR ~2.5 epoch** — AISHELL / LibriSpeech 训练集高曝光，是 ASR 从 6–7% 降到 3.88% 的主要原因之一。
- **Caption / QA 低曝光 + 独立 CE=1.0** — 靠逐任务交叉熵而非高频重复维持行为，这也是关闭 CE 会直接丢失能力（见 §6.3）的原因。

---

## 4. 训练方法

### 4.1 两阶段课程

| 阶段 | 步数 | 数据 | 目标 |
|---|---:|---|---|
| 阶段一（基座） | 200k fresh | Emilia ASR/TTS 1:1 + WenetSpeech，5 条 / 总权重 160，lr 1e-4 | 学稳 TTS / ASR 基座；EN TTS 1.632 / ZH 1.457 epoch，ASR 4.51% |
| 阶段二（本模型） | 300k weight-only 续训 | fullmix 51 条 / 总权重 120，lr 5e-5 | 保住 TTS / ASR，补全五任务；ASR 3.88% |

阶段二通过 `--load <基座 checkpoint> --finetune` 只加载权重，重置迭代计数与学习率调度，**不是从头训练，也不是严格意义的 resume**。

这样安排的原因：直接从零混训五任务容易让 TTS / ASR 欠训；先用 200k 把生成基座学稳，再用 300k 做多任务扩展，收敛更稳定。同批次数据下的其他尝试也印证了这一点——CE=0.1 + 旧版 VD 的方案 ASR 5.54%、QA 38.0；CE=0 的方案则完全丢失 QA / Caption 能力。

### 4.2 超参数

| 项 | 值 |
|---|---|
| 优化器 | Megatron Adam（β1=0.9，β2=0.99，eps=1e-8），weight decay 0.01，梯度裁剪 1.0，distributed optimizer |
| 并行 | 16 × H100（2 节点 × 8 卡），DP16，GBS16，MBS1，GA1 |
| 序列 / 精度 | 序列长 4096，bf16 |
| 重计算 | full / uniform / 1 层 |
| Data workers | 2（避免宿主机 OOM） |
| 总步数 | 300,000 |
| 调度 | WSD：前 200k 恒定 + 后 100k 指数衰减 |
| 学习率 | 5e-5，min 1e-6，warmup 100 步 |
| Tower 学习率 | 1e-5（仅 Qwen audio tower 单列，其余模块用全局 5e-5） |
| 保存 | 每 50k 保存，retain 50k |
| 训练内 eval | ASR 每 2000 步、单样本、max 200 tokens；生成侧锁定 1/2000/200；最终以离线全量评测为准 |

### 4.3 Loss 与任务路由

| 项 | 设置 |
|---|---|
| ASR / Caption / QA CE | 均为 **1.0**（Caption、QA 走默认值，无覆盖 flag） |
| per-task normalize | 关闭（沿用 legacy denominator，与消融臂保持可比） |
| Instruction CE | 关闭 |
| 任务路由 | `--enable-asr-instruction` 开启；不使用 `--voxcpm-force-asr-task` |
| 生成 loss | TTS / VD 共用 flow-matching diff loss + stop CE，`tts_audio_loss_weight=1.0` |
| 数据路由 | `task=asr` + `instr=transcribe/caption/qa`；`task=tts` + `instr=synthesize/control` |

对开源复现者而言，**CE 设置是本配方最关键的开关**：把它调成 0 不会报错，也不会让训练发散，只会让模型安静地失去 QA 与 Caption 能力。

### 4.4 训练稳定性与吞吐

- 全程 **0 skipped step、0 NaN**，梯度范数稳定，无数据路由异常。
- 稳态约 **0.75 s/iter**；300k 步约 **64 小时**（16×H100）。
- 末步（300k）损失近似：`lm loss 0.93`、`diff 1.06`、`stop_ce 0.043`、`transcribe_ce 0.309`、`caption_ce 0.449`、`qa_ce 0.121`。
- 保存点：50k / 100k / 150k / 200k / 250k / 300k；主模型取 300k。

### 4.5 Checkpoint 选择依据

| step | ASR 合并 | Seed-TTS EN（WER/SIM） | Seed-TTS ZH（CER/SIM） | ITE EN/ZH |
|---:|---:|---:|---:|---:|
| 50k | 6.87% | 3.90 / 0.530 | 2.31 / 0.640 | 58.0 / 71.2 |
| 100k | 7.06% | 5.08 / 0.540 | 6.50 / 0.630 | 67.9 / 70.5 |
| 150k | 6.06% | 4.30 / 0.540 | 1.87 / 0.660 | 62.8 / 74.0 |
| 200k | 6.14% | 3.67 / 0.540 | 2.05 / 0.660 | 55.8 / 69.7 |
| 250k | 4.44% | 2.44 / 0.580 | 1.44 / 0.680 | 68.6 / 75.5 |
| **300k** | **3.88%** | **2.089 / 0.599** | **1.146 / 0.690** | **69.5 / 76.6** |

- ASR 在 200k→300k 的退火段降幅最大；
- TTS 在中段有明显噪声（100k EN 5.08、ZH 6.50），300k 回到最佳；
- ITE 非单调，300k 是综合最佳点。

因此选择 300k：不取 100k / 200k（TTS 中段不稳、ASR 仍偏高），不取 250k（300k 的 ASR / TTS 更好，ITE 亦处高位）。

---

## 5. 评测设置

### 5.1 基准与口径

| 能力 | Benchmark | 口径 | 样本量 |
|---|---|---|---:|
| ASR | LibriSpeech test-clean / test-other + AISHELL test | greedy，batch 32，无 LM／beam；WER / CER | 2,620 / 2,938 / 7,176（合并 12,734） |
| TTS | Seed-TTS EN / ZH | 10 steps，CFG 2.0，continuation，max 300 tokens；WER/CER + WavLM-large SIM | EN 1,088 / ZH 2,020 |
| TTS 鲁棒性 | CV3 EN / ZH + hard | 同 TTS 口径 | full |
| QA（域内） | 属性问答 EN / ZH | exact / soft | EN 3,000 / ZH 2,000 |
| QA（外部） | AIR-Bench speaker | overall / gender / emotion | 3,992 |
| Caption | layer A / B / C | 结构合规 + 声学断言支持 + LLM 判分 | 200 / 200 / 200 |
| VD | InstructTTSEval full | APS / DSD / RP 宏平均；judge 为 qwen3.8-omni-flash | 1,000 / 语言 |
| 生成鲁棒性 | MINT-Bench quick200 | WER / final / IF | EN 83 / ZH 79 |
| 自然度 | VOC arena200 | composite / gate / pairwise Bradley-Terry | 200 × 3 对 |

### 5.2 数据重叠与污染披露

本节是本报告最需要被下游读者认真阅读的部分。**多项指标是"同域 held-out"，而非跨域泛化。**

| 指标 | 重叠情况 | 建议读法 |
|---|---|---|
| Caption EN | 评测集与 ParaSpeechCaps 训练同源（仅排除尾部 held-out） | 视为同域上限，不能当作开放域描述能力 |
| Caption ZH | 与表达性语音、上下文语音训练集同源 | 同上；且 layer C 仅 n=200，置信区间较宽 |
| QA 域内 | 属性问答为同域 held-out | 与外部闭词表结果（AIR-Bench）分开解读 |
| ASR | 训练含 LibriSpeech sentence-case 训练集；test-clean / test-other 是标准 held-out 划分 | 属"同数据集不同划分"，非完全跨域 |
| VD / ITE | 训练含 InstructTTSEval 分布的蒸馏数据，部分含评测原文 | **明显偏乐观**，EN APS 尤其需谨慎 |

其他口径说明：

- **SIM** 是生成音频与 prompt 的 WavLM-large 说话人余弦相似度，不是人类 MOS，也不等同于自然度。
- **MINT / VOC** 为 quick200 级别，n ≈ 80–200，指标差异应按噪声量级处理。
- **VOC pairwise** 在三个比较对上全部为 tie，因此不能声称自然度优势。

我们选择完整披露而非回避，原因是：一个在开源发布中被误读的指标，比一个数值更低的诚实指标危害更大。

---

## 6. 实验结果

### 6.1 主结果（300k）

| 能力 | Benchmark | 指标 | 结果 |
|---|---|---|---:|
| ASR | LibriSpeech test-clean | WER | **3.26%**（n=2,620） |
| ASR | LibriSpeech test-other | WER | **7.05%**（n=2,938；含 1 例 runaway） |
| ASR | AISHELL test | CER | **2.61%**（n=7,176） |
| ASR | 合并 | WER/CER | **3.88%**；剔除 runaway 3.83%；句错误率 32.06%；n=12,734 |
| TTS | Seed-TTS EN | WER / SIM | **2.089% / 0.599**（n=1,088） |
| TTS | Seed-TTS ZH | CER / SIM | **1.146% / 0.690**（n=2,020） |
| QA | 属性问答 EN | exact / soft | **39.9% / 64.7%**（n=3,000） |
| QA | 属性问答 ZH | exact / soft | **13.1% / 43.3%**（n=2,000） |
| QA | AIR-Bench speaker | overall / gender / emotion | **49.27% / 90.66% / 8.05%**（n=3,992） |
| Caption | layer B | supported/sample；contradiction-free | **4.575（EN）/ 3.410（ZH）**；0.33 / 0.125 |
| Caption | layer C | accurate / minor / inaccurate | **19.5 / 16.5 / 52.5（EN）**；**12.5 / 10.5 / 73.5（ZH）**（n=200） |
| VD | InstructTTSEval | 宏平均 EN / ZH | **69.5 / 76.6**；EN APS 61.8 / DSD 82.9 / RP 63.7；ZH 76.5 / 89.1 / 64.2 |
| TTS 鲁棒性 | CV3 EN / ZH | WER·CER / SIM | **5.643% / 0.542**；**3.747% / 0.689** |
| TTS 鲁棒性 | CV3 hard EN / ZH | WER·CER / SIM | **8.819% / 0.522**；**13.958% / 0.651** |
| 生成鲁棒性 | MINT EN / ZH | WER | **2.43%（n=83）/ 0.795%（n=79）**；两语均值 **1.63%** |
| 生成鲁棒性 | MINT EN / ZH | final / IF | EN **2.03 / 1.90**；ZH **2.44 / 2.19**；均值 2.24 |
| 自然度 | VOC arena200 | composite / gate / 平均 WER | **0.4375 / 0.810 / 0.0686** |
| 自然度 | VOC pairwise | Bradley-Terry | **+0.073**（95% CI [−0.070, +0.219]），三对全 tie |

Caption layer A（n=200）：empty 0、template leak 0、repeated 0、generic duplicate 17.5%；平均 42.56 词 / 1.765 句。

### 6.2 消融：300k 五臂对照

**ASR / TTS**

| 臂 | 300k 策略 | ASR 合并 | TTS EN（WER/SIM） | TTS ZH（CER/SIM） | 备注 |
|---|---|---:|---:|---:|---|
| Abl-noFSQ-1 | 无 FSQ/RSLM，tower 冻结，44 条/120，TTS:VD=5:1 | 7.12% | 2.514 / 0.570 | 1.158 / 0.677 | 旧 dense 基线；ASR 明显弱 |
| Abl-noFSQ-2 | 无 FSQ/RSLM，tower 冻结，capmix，分模块 lr，TTS:VD=2:1 | 7.76% | 2.42 / 0.575 | **1.101** / 0.683 | Caption / 中文 QA 最强，但 ASR 与 runaway 差（35 例） |
| Abl-CE01 | FSQ+RSLM，CE=0.1，旧版 VD，TTS:VD=5:1 | 5.54% | **2.061** / 0.597 | 1.207 / 0.689 | TTS EN 最好；ASR / QA 较差 |
| Abl-CE0 | FSQ+RSLM，CE=0，fullmix，TTS:VD=2:1 | **3.83%** | 2.194 / 0.598 | 1.214 / 0.691 | ASR 最好、ITE EN 最高，但 QA / Caption 关闭 |
| **本模型** | **FSQ+RSLM，CE=1，fullmix，TTS:VD=2:1** | 3.88% | 2.089 / 0.599 | 1.146 / 0.690 | **最佳五任务平衡** |
| Abl-FSQnorm | FSQ+RSLM + FSQ 输入归一化，50k→300k 续训 | 4.18% | 2.134 / 0.597 | 1.210 / 0.688 | 300k 时无最终收益；QA/Caption/ITE 未评 |

**QA / Caption / VD**

| 臂 | QA EN exact/soft | QA ZH exact/soft | Caption EN layer C | Caption ZH layer C | ITE EN/ZH |
|---|---:|---:|---:|---:|---:|
| Abl-noFSQ-1 | 68.0 / 82.1 ① | 16.0 / 47.3 ① | 11 | 3 | 72.4 / 73.7 |
| Abl-noFSQ-2 | 69.0 / 84.6 ① | 22.1 / 52.7 | 28 | 22 | 66.0（quick EN） |
| Abl-CE01 | 38.0 / 62.5 | 11.9 / 42.1 | 19 | 9 | 71.4 / 75.5 |
| Abl-CE0 | ≈0 | ≈0 | 13 ② | 30 ② | 73.4 / 76.1 |
| **本模型** | 39.9 / 64.7 | 13.1 / 43.3 | 19.5 | 12.5 | 69.5 / **76.6** |
| Abl-FSQnorm | 未评 | 未评 | 未评 | 未评 | 未评 |

**注①**：两条 noFSQ 基线的英文 QA 仅在 n=200 子集上评测，不能与 n=3000 直接横比。

**注②**：Abl-CE0 的 layer C 数字看似不低，但其 layer B `supported/sample` 仅为 0.015 / 0.005——描述基本退化为转写或无有效断言，属 CE=0 的退化表现，不可作为正常指标使用。

**注③**：Caption layer C 的样本量在旧臂为 n=100、本模型为 n=200，跨臂差异应按噪声解读。

**注④**：本节只在少数确有意义的位置标注了列最优（如 ASR 3.83、TTS EN 2.061、TTS ZH 1.101）。逐列取最大值会选出退化臂或不同样本子集上的数字，不具可比性。"最优"应以 §6.3 的单变量对照和 §6.5 的综合判断为准。

### 6.3 关键单变量：CE=0 与 CE=1

Abl-CE0 与本模型共享基座、数据配置、数据世代、学习率、步数与保存策略，**唯一差异是 Caption / QA 的交叉熵 0.0 与 1.0**。这是全部实验中最干净的一组对照：

| 指标 | Abl-CE0 | 本模型（CE=1） | 读法 |
|---|---:|---:|---|
| ASR 合并 | 3.83% | 3.88% | +0.05pp，几乎免费 |
| TTS EN WER / SIM | 2.194 / 0.598 | **2.089 / 0.599** | CE=1 反而略好 |
| TTS ZH CER / SIM | 1.214 / 0.691 | **1.146 / 0.690** | CE=1 更好 |
| ITE EN | **73.4** | 69.5 | −3.9，判断为噪声量级 |
| ITE ZH | 76.1 | **76.6** | +0.5 |
| QA EN | ≈0 | **39.9 / 64.7** | CE=1 才有 QA |
| QA ZH | ≈0 | **13.1 / 43.3** | CE=1 才有 QA |
| Caption B supported/sample | 0.015 / 0.005 | **4.575 / 3.410** | CE=1 才有正常描述 |
| Caption C accurate | （退化，不可用） | **19.5 / 12.5** | — |

**结论**：Caption / QA 的 CE=1.0 对生成侧没有实质损害（TTS 甚至略好），对 ASR 几乎免费，但它是这两项能力存在的**必要条件**。唯一可复现的负信号是英文 APS（61.8 vs 73.0），可以后续单独修，不足以否定 CE=1。

### 6.4 与基座及参照线的关系

| 模型 | ASR | TTS EN | TTS ZH | QA EN | Caption C EN/ZH | ITE EN/ZH | 说明 |
|---|---:|---:|---:|---:|---:|---:|---|
| 基座 200k | 4.51% | **1.864 / 0.617** | **1.033 / 0.694** | — | — | — | 纯 TTS/ASR 基座，无 QA/Caption/VD |
| **本模型 300k** | **3.88%** | 2.089 / 0.599 | 1.146 / 0.690 | 39.9 / 64.7 | 19.5 / 12.5 | 69.5 / 76.6 | 五任务统一 |
| 参照线 R1 | 3.88% | 2.203 / 0.599 | 1.271 / 0.691 | 39.4 / 63.5 | 21.0 / 14.5 | 73.3 / 77.4 | ITE / Caption 略高，TTS 更差 |

- 基座的纯 TTS 更强（EN 1.864 / ZH 1.033），但没有 QA / Caption / VD。
- 参照线 R1 在 ITE 与 Caption 上略高、TTS 明显更差。本模型按"五任务平衡 + TTS/ASR"选取，而非按单一 ITE 指标选优。

### 6.5 结果解读

1. **300k 是 ASR 与 TTS 的共同最佳点。** ASR 6.87 → 3.88，TTS EN 2.089 / ZH 1.146；中段的 TTS 噪声不改变终点优势。
2. **理解能力来自 CE=1 + 高曝光 bench ASR。** QA 39.9/64.7、Caption 19.5/12.5 不是靠高频重复，而是靠逐任务 CE 回传梯度；bench ASR 约 2.5 epoch 把 ASR 从 6–7% 拉到 3.88%。
3. **VD 呈"中文强、英文 APS 弱"的不对称。** ZH ITE 76.6 在五个正式臂中最高；EN 69.5 的短板几乎全在 APS（61.8 vs CE=0 的 73.0），这是唯一可复现的负信号。
4. **无 FSQ / 冻结 tower 不是可行方案。** 两条基线 ASR 为 7.12 / 7.76；其中 Caption 28/22 虽高，但 ASR 7.76 加 35 例 runaway 不可接受。
5. **CE=0.1 + 旧版 VD 不是更优方案。** TTS EN 2.061 略好，但 ASR 5.54、QA 38.0；本模型在几乎不牺牲 TTS 的前提下全面更好。
6. **FSQ 输入归一化在 300k 未兑现收益。** ASR 4.18 vs 3.88，TTS 亦略差；且 QA/Caption/ITE 未评，不能作为主模型。

---

## 7. 使用说明

### 7.1 支持的输入输出

| 用途 | 输入 | 输出 | 关键参数 |
|---|---|---|---|
| ASR | 音频 | 文本转写 | `task=asr; lang=en/zh` |
| Caption | 音频 | 声学／风格／内容描述 | `instr=caption` |
| QA | 音频 + 问题文本 | 答案（闭集／开放词表） | `instr=qa` |
| TTS | 文本 | 音频（AudioVAE 解码，48 kHz） | `instr=synthesize` |
| 音色设计 | 文本 + 音色／风格描述 | 音频（AudioVAE 解码，48 kHz） | `instr=control` |

### 7.2 推理配置

- **加载形态必须匹配**：checkpoint 为 `FSQ 512/9 + RSLM 8L + Qwen tower full`。不能混用 `--no-residual-lm`、冻结 tower 或 noFSQ 的推理参数，否则输出会异常但不一定报错。
- **TTS / VD 主评测口径**：10 steps，CFG 2.0，continuation 模式，max 300 audio tokens。
- **ASR 主评测口径**：greedy，batch 32，无 LM、无 beam search。
- **指令开关**：`--enable-asr-instruction` 必须开启，否则 Caption / QA 会静默退化为 ASR。

### 7.3 已知失败模式

- **长音频 runaway**：LibriSpeech test-other 中出现 1 例重复生成未终止（占比 < 0.04%），建议部署侧设置最大 token 与重复惩罚兜底。
- **中文属性问答偏弱**：ZH exact 13.1%，在情绪、人物刻画、场景维度上尤其明显（见附录 B）。
- **英文音色设计 APS 偏弱**：APS 61.8，对"用自然语言精确指定音色属性"的场景需谨慎。
- **跨域描述能力未知**：Caption 仅在域内验证，开放域（噪声、远场、多说话人）表现未测。

### 7.4 安全、许可与合规

本模型具备 TTS、音色设计与音色克隆相关数据训练而来的能力，属于**双用途**技术。发布与使用应至少覆盖以下事项：

- **训练数据许可**：需对 Emilia、LibriSpeech、AISHELL、WenetSpeech、ParaSpeechCaps、CapSpeech 等逐项复核再分发与商用条款；Emilia 等数据集存在非商用限制的可能，若下游用于商业场景须单独确认。
- **音色克隆滥用**：不应提供或鼓励用于冒充真实人物的音色库；建议在服务侧加入授权声明、输出水印与审计日志。
- **模型许可**：以发布仓库中的 LICENSE 为准（本报告不构成许可声明）。
- **适用边界**：不适用于司法取证、身份认证、医疗诊断等高风险决策场景。

---

## 8. 局限

**评测层面**

- Caption 与 QA（域内）为同域 held-out，不是跨域泛化；Caption layer C 仅 n=200。
- ASR 训练包含 LibriSpeech train 划分，test-clean/other 属标准 held-out 但非完全跨域。
- ITE 训练数据含 ITE 分布蒸馏集，指标偏乐观；英文 APS 61.8 是明确短板。
- MINT / VOC 为 quick200，n ≈ 80–200；VOC pairwise 为 tie，不能声称自然度优势。
- 无人类 MOS；SIM 为 WavLM-large 说话人余弦相似度，不等同自然度。
- 参照线 R1 的 ITE / Caption 更高、TTS 更差；本模型按五任务平衡选取，不代表所有单指标最优。
- Abl-FSQnorm 的 QA / Caption / ITE 未评，相关结论只覆盖 ASR 与 TTS。
- 两条 noFSQ 基线的英文 QA 为 n=200 快速子集，不可与本模型 n=3000 直接横比。

**能力层面**

- 中文 QA exact 仅 13.1%，情绪、人物刻画、场景三类最弱。
- 英文 VD 的 APS 明显低于 DSD / RP，属性可控性尚不均衡。
- 单例 runaway 说明长音频解码仍需工程兜底。
- AudioVAE 为非蒸馏版本，推理速度未针对实时场景优化。

---

## 9. 后续工作

按优先级排序：

1. **修英文 APS** — 在不牺牲中文 ITE 与 TTS 的前提下，针对 APS 增加／调整 VD 数据或损失项。这是当前唯一明显的单任务短板。
2. **补跨域 Caption / QA 评测** — 避免同域数字高估真实能力；同时扩大 layer C 的样本量。
3. **人类评测** — 补 MOS、自然度与音色相似度的主观指标，覆盖 WavLM SIM 之外。
4. **FSQ 归一化收尾** — 若要保留该分支，补评 QA / Caption / ITE；否则作为负结果归档并在文档中标注。
5. **推理与部署优化** — 评估蒸馏版 VAE 对 TTS / VD 质量的影响，并给出实时性预算。
6. **数据消融** — 在本配方上单独调整 Caption / VD 权重，确认 Caption 19.5 是否仍有提升空间。

---

## 10. 复现与发布状态

| 项 | 内容 |
|---|---|
| 训练脚本 | `train.sh`，含 `--load <基座> --finetune` 与全部超参 |
| 数据配置 | 51 条 / 总权重 120 的 fullmix 数据 YAML |
| 存储配置 | `storage_setting.understand_text.yaml` |
| 权重 | 50k / 100k / 150k / 200k / 250k / 300k，主模型为 300k（约 41 GB） |
| 评测产物 | ASR / Seed-TTS / CV3 / ITE / QA / AIR-Bench / Caption / MINT / VOC 的原始分数 |

**发布状态**

| 发布项 | 状态 |
|---|---|
| 技术报告 / 模型卡 | 已发布（本仓库） |
| LICENSE | 已发布 |
| 训练脚本与数据配置 | 随代码仓库发布 |
| 推理脚本与样例输入输出 | 随权重发布 |
| 模型权重（300k） | 待发布 |
| 评测原始分数 | 待发布 |
| 正式引用信息 | 待补充 |

> 本仓库当前为**文档发布版本**；代码与权重按上表状态另行发布，发布后本表会同步更新。

---

## 附录 A：术语表

| 术语 | 含义 |
|---|---|
| FSQ | Finite Scalar Quantization，有限标量量化；此处为 512 维码本、9 级量化 |
| RSLM | Residual Speech Language Model，8 层残差语言模型，用于细化量化后的音频隐变量 |
| LocEnc / LocDiT | 局部音频编码器／扩散 Transformer，LocDiT 以 flow matching 方式做连续隐变量去噪 |
| CFG | Classifier-Free Guidance，本评测取 2.0 |
| AudioVAE | 音频变分自编码器，负责波形与隐变量互转；本模型使用非蒸馏版本，48 kHz 输出 |
| WSD | Warmup-Stable-Decay 学习率调度 |
| SIM | 说话人相似度，此处为 WavLM-large 嵌入的余弦相似度 |
| ITE | InstructTTSEval，指令化 TTS 评测集 |
| APS / DSD / RP | InstructTTSEval 的三个子维度：属性控制、描述遵循、角色扮演 |
| MINT | MINT-Bench，生成鲁棒性基准，含 WER、final、IF 三项 |
| VOC | VOC arena，自然度竞技场式评测 |
| runaway | 解码失控，即重复生成未正常终止 |
| held-out | 留出集；"同域 held-out"指留出集与训练集来自同一数据源分布 |

## 附录 B：QA 分维度结果（300k）

| 维度 | EN exact | ZH exact |
|---|---:|---:|
| gender | 98.6% | 59.7% |
| speed | 79.2% | 56.0% |
| accent | 73.8% | 87.1% |
| environment | 68.8% | — |
| pitch | 56.9% | — |
| timbre | 41.5% | 44.2% |
| emotion | 38.3% | 11.5% |
| volume | — | 44.3% |
| scene | — | 35.4% |
| persona | — | 31.9% |

- 英文强项：gender / speed / accent；弱项：emotion / timbre。
- 中文强项：accent / gender / speed；弱项：emotion / persona / scene。
- 各维度样本数不同，读趋势即可，不宜逐点比较绝对差。

## 附录 C：一句话版本

**VoxCPM-Unified-1B = VoxCPM-1b + FSQ 512/9 + RSLM 8L + Qwen3-Omni tower 全量微调；从 200k 基座续训 300k，fullmix 51 条 / 总权重 120，CE=1.0；ASR 3.88%、Seed-TTS EN 2.089/0.599、ZH 1.146/0.690、QA 39.9/64.7、Caption 19.5/12.5、ITE 69.5/76.6，是当前五任务最均衡的版本。关键结论只有一句：保留 CE=1.0，不要回退到 noFSQ/frozen tower 或 CE=0。**
