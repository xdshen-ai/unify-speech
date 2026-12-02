# Model Card — VoxCPM-Unify-3B

| 字段 | 内容 |
|---|---|
| 模型名称 | VoxCPM-Unify-3B |
| 版本 | v1.0.0（300k full-task） |
| 发布日期 | 2026-11-30 |
| 架构类型 | 统一语音理解 / 生成模型（instruction-routed） |
| 规模 | 约 3B 参数（主干 VoxCPM-1b 28 层 / hidden 2048 + 音频模块） |
| 主干 | VoxCPM-1b（28 层 / hidden 2048），外挂 Qwen3-Omni-30B-A3B audio tower |
| 语言 | 中文、英文（音色设计含少量日语等多语素材） |
| 输入模态 | 音频、文本 |
| 输出模态 | 文本、48 kHz 音频 |
| 许可证 | Apache-2.0（见 LICENSE；上游组件另见 NOTICE） |
| 技术报告 | [docs/technical-report.md](docs/technical-report.md) |

---

## 1. 模型详情

### 1.1 概述

VoxCPM-Unify-3B 是一个中英双语的统一语音模型。它用同一套权重，通过数据侧的指令路由同时覆盖五项能力：

| 能力 | 路由 | 输入 → 输出 |
|---|---|---|
| ASR | `task=asr; lang=en/zh` | 音频 → 文本 |
| TTS | `task=tts; instr=synthesize` | 文本 → 音频 |
| Caption | `task=asr; instr=caption` | 音频 → 描述文本 |
| QA | `task=asr; instr=qa` | 音频 + 问题 → 答案 |
| Voice Design | `task=tts; instr=control` | 文本 + 音色描述 → 音频 |

主干为 VoxCPM-1b 共享 GPT-style backbone；生成侧由 LocEnc + LocDiT 流匹配、FSQ 512/9 标量量化与 8 层 RSLM 组成；理解侧挂载 Qwen3-Omni-30B-A3B 的 audio tower 并做全量微调。音频编解码使用 AudioVAE（非蒸馏版，48 kHz）。

### 1.2 训练

两阶段课程，合计约 500k 步、16 × H100：

1. **阶段一（200k）**：Emilia 中英 ASR/TTS 1:1 + WenetSpeech，学习率 1e-4，学稳生成与转写基座。
2. **阶段二（300k）**：weight-only 续训，51 条、总权重 120 的五任务 fullmix，学习率 5e-5，WSD（200k 恒定 + 100k 衰减）。

第二阶段的关键配方是给 Caption 与 QA 分别施加独立的交叉熵（CE=1.0）。关闭它们不会让训练失败，只会让模型安静地失去这两项能力。

### 1.3 相关文档

- 完整方法、背景与相关工作、数据配比、消融与评测：[技术报告](docs/technical-report.md)（[PDF](docs/VoxCPM-Unify-3B-技术报告.pdf)）
- 变更记录：[CHANGELOG.md](CHANGELOG.md)

---

## 2. 用途

### 2.1 直接使用

- 中英双语的语音转写（含长音频，建议分片）；
- 中英双语的文本转语音，以及基于文本描述的音色/风格控制；
- 语音内容的声学与风格描述；
- 基于音频的封闭属性问答。

### 2.2 下游使用

适合作为统一语音接口的基座：一个服务端进程、一套权重即可覆盖识别、合成与音频理解三类请求。建议在服务层加入路由、限流与输出审计。

### 2.3 超出范围的使用

- 冒充真实人物、伪造录音或任何未经同意的音色复制；
- 司法取证、身份认证、医疗诊断等高风险决策；
- 需要人类级自然度保证的商用配音（无 MOS 验证）；
- 未经验证的跨域场景（远场、强噪声、多说话人重叠）。

---

## 3. 因素

- **语言**：中文、英文覆盖充分；其他语言（除音色设计的少量素材）未训练。
- **口音与领域**：ASR 以 Emilia / LibriSpeech / AISHELL / WenetSpeech 分布为主，专业领域（医疗、法律、方言）表现未验证。
- **音频条件**：评测以近场、清晰语音为主；噪声、混响、远场条件下的表现未系统验证。
- **文本长度**：TTS 评测以单句为主（max 300 audio tokens），长文本需分段拼接。

---

## 4. 指标

| 能力 | 基准 | 指标 | 结果 |
|---|---|---|---:|
| ASR | LibriSpeech test-clean | WER | 3.26%（n=2,620） |
| ASR | LibriSpeech test-other | WER | 7.05%（n=2,938） |
| ASR | AISHELL test | CER | 2.61%（n=7,176） |
| ASR | 合并 | WER/CER | 3.88%（n=12,734） |
| TTS | Seed-TTS EN | WER / SIM | 2.089% / 0.599 |
| TTS | Seed-TTS ZH | CER / SIM | 1.146% / 0.690 |
| TTS 鲁棒性 | CV3 EN / ZH | WER·CER / SIM | 5.643% / 0.542；3.747% / 0.689 |
| QA | 属性问答 EN | exact / soft | 39.9 / 64.7 |
| QA | 属性问答 ZH | exact / soft | 13.1 / 43.3 |
| QA | AIR-Bench speaker | overall | 49.27% |
| Caption | layer C accurate | EN / ZH | 19.5 / 12.5 |
| VD | InstructTTSEval | 宏平均 EN / ZH | 69.5 / 76.6 |
| 自然度 | VOC arena200 | pairwise BT | +0.073（95% CI 跨 0） |

完整的逐 checkpoint 曲线、五臂对照与单变量消融见[技术报告 §8](docs/technical-report.md#8-实验结果)。

---

## 5. 评测数据

| 基准 | 许可 / 性质 | 规模 |
|---|---|---|
| LibriSpeech test-clean / test-other | 公开 | 2,620 / 2,938 |
| AISHELL test | 公开 | 7,176 |
| Seed-TTS EN / ZH | 公开评测集 | 1,088 / 2,020 |
| CV3 EN / ZH | 公开 | full |
| AIR-Bench speaker | 公开 | 3,992 |
| InstructTTSEval | 公开 | 1,000 / 语言 |
| 属性问答（域内） | 自有标注 | 3,000 / 2,000 |
| Caption layer A/B/C | 自有标注 | 各 200 |
| MINT-Bench quick200 | 公开（quick 子集） | 83 / 79 |
| VOC arena200 | 自有 | 200 |

---

## 6. 训练数据

51 条数据项、总权重 120，三层配比：

- 理解 : 生成 = **30 : 90**（1 : 3）
- 理解内部 ASR : QA : Caption = **24 : 3 : 3**（8 : 1 : 1）
- 生成内部 TTS : VD = **60 : 30**（2 : 1）

主要来源：Emilia 2024-11-04（中英，TTS/ASR 主粮）、LibriSpeech、AISHELL、WenetSpeech、ParaSpeechCaps、CapSpeech-PT，以及自有采集的中文描述/QA/音色设计数据。累计消费约 3.94 万音频小时。

**数据披露**：音色设计训练集中包含 4 个在 InstructTTSEval 分布上蒸馏的集合，部分样本含评测原文。因此 ITE 指标偏乐观。详见[技术报告 §7.2](docs/technical-report.md#72-数据重叠与污染披露)。

---

## 7. 伦理考量

- **双用途风险**：模型具备音色设计与克隆能力，可被用于伪造语音。发布与部署应包含使用条款、输出水印与滥用追溯机制。
- **数据许可**：公开数据集条款各异，商业使用前需逐项确认（部分数据集可能限制商用）。
- **合成内容标识**：建议在输出中嵌入可检测标记，并向终端用户披露"AI 合成"。
- **偏差**：中文属性问答显著弱于英文，情绪维度最弱；若用于内容审核或情感分析类场景，需先评估方向性偏差。

---

## 8. 注意事项

- 不要把 Caption / 域内 QA 的分数当作开放域能力；它们是同域 held-out。
- 不要把 SIM 当作自然度；它衡量的是与 prompt 的说话人相似度。
- 推理时必须按 `FSQ 512/9 + RSLM 8L + tower full` 形态加载，不能混用 `--no-residual-lm` 或冻结 tower 的参数。
- 必须开启 `--enable-asr-instruction`，否则 Caption / QA 会静默退化为普通 ASR。
- 该模型没有人类主观评测支撑，不应用于对自然度有硬性要求的场景。
