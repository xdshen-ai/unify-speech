# VoxCPM-Unify-3B

**一套权重，五种语音能力：语音识别 · 语音合成 · 语音描述 · 属性问答 · 音色设计**

> *One set of weights, five speech capabilities.* A bilingual (EN/ZH) speech foundation model that covers recognition, synthesis, captioning, attribute QA and voice design through a single instruction-routed checkpoint — no per-task models, no per-task serving stacks.

[技术报告](docs/technical-report.md) · [PDF 版](docs/VoxCPM-Unify-3B-技术报告.pdf) · [一页速览](docs/VoxCPM-Unify-3B-技术报告.pdf#page=4) · [模型卡片](MODEL_CARD.md) · [评测口径](#评测口径与已知偏差) · [已知限制](#已知限制)

---

## 这是什么

多任务语音模型常见的做法是"每个任务训一个模型"，代价是维护多套权重、多套推理代码、多套加速工作。本模型反其道而行：**同一套 checkpoint**，通过数据侧的指令（`task` + `instr`）路由到五条能力路径。

| 能力 | 输入 → 输出 |
|---|---|
| **ASR** 语音识别 | 音频 → 文本转写 |
| **TTS** 语音合成 | 文本 → 48 kHz 音频 |
| **Caption** 语音描述 | 音频 → 声学／风格／内容描述 |
| **QA** 属性问答 | 音频 + 问题 → 答案 |
| **VD** 音色设计／可控合成 | 文本 + 音色/风格描述 → 48 kHz 音频 |

## 结果速览

在离线全量评测上（300k checkpoint）：

| 任务 | 基准 | 结果 |
|---|---|---:|
| ASR | LibriSpeech test-clean / test-other / AISHELL test（合并） | **3.88%** |
| TTS | Seed-TTS EN | **2.089% WER / 0.599 SIM** |
| TTS | Seed-TTS ZH | **1.146% CER / 0.690 SIM** |
| QA | 属性问答 EN（exact / soft） | **39.9 / 64.7** |
| QA | 属性问答 ZH（exact / soft） | **13.1 / 43.3** |
| QA | AIR-Bench speaker（overall） | **49.27%** |
| Caption | layer C accurate（EN / ZH） | **19.5 / 12.5** |
| VD | InstructTTSEval 宏平均（EN / ZH） | **69.5 / 76.6** |

> 这些数字并非全部等价可比：Caption 与域内 QA 属**同域 held-out**，InstructTTSEval 训练数据含评测分布上的蒸馏样本。请务必先读[评测口径与已知偏差](#评测口径与已知偏差)。

## 为什么值得统一

统一的直接收益是部署成本：一个 checkpoint、一套推理脚本、一次量化与加速投入即可覆盖五类需求。

代价体现在纯合成质量上。本模型的阶段一基座（纯 TTS/ASR，200k）在 Seed-TTS 上达到 EN 1.864 / ZH 1.033，优于本模型的 2.089 / 1.146。也就是说：

- 多任务统一让英文 TTS 付出约 **0.23pp WER**、中文约 **0.11pp CER**；
- 换来 caption / QA / VD 三项从无到有的能力。
- ASR 从 4.51% 降到 **3.88%** 是独立的一条线：它来自阶段二新增的 bench ASR 数据，不是"统一"的收益。

这是一个刻意的工程取舍，而非能力上限。若只需要纯 TTS，请使用阶段一基座；若需要五项能力同时可用，本模型是当前最均衡的选择。

## 架构一览

![VoxCPM-Unify-3B 架构](assets/architecture.png)

两条路径共享同一个 TSLM 主干，由指令路由：**理解路径**（左）把音频送入 Qwen3-Omni audio tower 与 audio prenet，由新增的文本头直接输出转写／描述／答案；**生成路径**（右）经 FSQ 标量语义量化、残差声学语言模型（RALM / RSLM）与 LocDiT 流匹配解码，最后由 AudioVAE 输出 48 kHz 波形。橙色虚线框为相对 [VoxCPM2](https://github.com/OpenBMB/VoxCPM) 新增的模块。

可编辑源文件：[assets/architecture.svg](assets/architecture.svg)（由 [tools/build_arch.py](tools/build_arch.py) 生成）。

## 架构与训练概要

| 项 | 内容 |
|---|---|
| 主干 | VoxCPM-1b：28 层 / hidden 2048 / GQA / RoPE / vocab 73,448 |
| 音频生成 | LocEnc 12L + LocDiT 12L（flow matching）+ **FSQ 512/9** + **RSLM 8L** |
| 音频理解 | Qwen3-Omni-30B-A3B audio tower，全量微调（lr 1e-5） |
| 音频编解码 | AudioVAE（非蒸馏版，48 kHz 解码） |
| 训练课程 | 阶段一 200k（Emilia ASR/TTS 1:1）→ 阶段二 300k weight-only 续训（51 条 / 权重 120 的五任务 fullmix） |
| 硬件 | 16 × H100，DP16 / GBS16 / seq 4096 / bf16 |
| 关键配方 | Caption/QA 交叉熵 = **1.0**（不可关）、WSD 学习率 5e-5、bench ASR 约 2.5 epoch |

## 仓库内容

```text
.
├── README.md                     # 本文件
├── MODEL_CARD.md                 # 模型卡片（HF 风格）
├── assets/
│   ├── architecture.svg          # 架构图源文件（可编辑）
│   ├── architecture.png          # 架构图位图（README 用）
│   ├── architecture-overview.svg # 一页速览用的精简架构图
│   └── architecture-overview.png
├── docs/
│   ├── technical-report.md       # 技术报告：背景、相关工作、方法、消融、机制分析与评测
│   └── VoxCPM-Unify-3B-技术报告.pdf   # 同一报告的排版版本
├── tools/
│   ├── build_pdf.py              # Markdown → PDF 构建脚本（Chrome 无头 + pypdf）
│   ├── build_arch.py             # 架构图生成脚本（输出 SVG）
│   └── build_arch_overview.py    # 精简架构图生成脚本
├── CITATION.cff
├── CHANGELOG.md
├── NOTICE
└── LICENSE                       # Apache-2.0
```

**当前状态：文档发布版本。** 训练脚本、推理脚本、模型权重与评测原始分数按 [技术报告 §13](docs/technical-report.md#13-复现与发布状态) 的发布状态表另行发布，发布后本仓库同步更新。

## 评测口径与已知偏差

本仓库把这一节放在显眼位置，因为一个被误读的指标比一个更低的诚实指标危害更大。

| 指标 | 重叠情况 | 建议读法 |
|---|---|---|
| Caption EN | 与 ParaSpeechCaps 训练同源（仅排除尾部 held-out） | 同域上限，非开放域描述能力 |
| Caption ZH | 与自有中文描述训练集同源 | 同上；layer C 仅 n=200 |
| QA（域内） | 属性问答为同域 held-out | 与 AIR-Bench 外部结果分开解读 |
| ASR | 训练含 LibriSpeech train 划分 | 同数据集不同划分，非完全跨域 |
| VD / ITE | 训练含 InstructTTSEval 分布蒸馏数据 | 明显偏乐观，EN APS 尤需谨慎 |

其他需要知道的：

- **SIM** 是 WavLM-large 说话人余弦相似度，不是人类 MOS，也不等同自然度。
- **MINT / VOC** 为 quick200 级别（n ≈ 80–200），差异按噪声量级处理；VOC pairwise 三对全 tie，不能声称自然度优势。

## 已知限制

- 中文属性问答偏弱（exact 13.1%），情绪、人物刻画、场景三个维度最弱。
- 英文音色设计的属性可控性不均衡：APS 61.8，明显低于 DSD 82.9 / RP 63.7。
- 长音频存在极低频的解码失控（LibriSpeech test-other 中 1 例重复生成未终止），部署侧需设置最大 token 兜底。
- AudioVAE 为非蒸馏版本，推理速度未针对实时场景优化。
- 无人类 MOS 评测。

## 安全与合规

本模型因训练中包含音色设计与克隆相关数据，具备**双用途**能力。请勿用于冒充真实人物、伪造证据或任何未经同意的声音复制。训练数据许可（Emilia、LibriSpeech、AISHELL、WenetSpeech、ParaSpeechCaps、CapSpeech 等）需按各自条款使用，商业场景请自行确认。

模型的许可证见 [LICENSE](LICENSE)；上游组件（VoxCPM、Qwen3-Omni 等）遵循其各自许可，见 [NOTICE](NOTICE)。

## 引用

引用信息见 [CITATION.cff](CITATION.cff)。正式引用条目将随权重发布补充。

## 致谢

本模型的骨干架构、AudioVAE 与 LocDiT 来自 [VoxCPM](https://github.com/OpenBMB/VoxCPM)（OpenBMB）；音频理解塔来自 Qwen3-Omni；训练基于 Megatron-LM。
