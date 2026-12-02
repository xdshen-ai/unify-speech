# VoxCPM-Unify-3B 技术报告

**一套权重，五种语音能力：统一语音理解与生成模型（300k Full-Task 版本）**

| 项 | 内容 |
|---|---|
| 版本 | v1.0.0 · 300k full-task |
| 报告日期 | 2026-12-01 |
| 状态 | 训练完成，离线全量评测完成 |
| 支持语言 | 中文、英文（音色设计另含少量日语等多语素材） |
| 模型规模 | VoxCPM-Unify-3B（约 3B 参数）：主干 VoxCPM-1b（28 层 / 2048 隐藏）+ 音频生成模块；外挂 Qwen3-Omni-30B-A3B audio tower（全量微调） |
| 训练规模 | 两阶段合计约 500k 步，16×H100 |
| 一句话结论 | 同一套权重同时打通 ASR / TTS / 描述 / 问答 / 音色设计：ASR 3.88%，Seed-TTS EN 2.089 / ZH 1.146。相对纯合成基座，TTS 让出约 0.23pp WER / 0.11pp CER，换来 caption / QA / VD 三项从无到有的能力；ASR 的提升来自阶段二新增的 bench ASR 数据，不是统一的代价。 |

---

## 摘要

VoxCPM-Unify-3B 是一个中英双语的统一语音模型。与"为每个任务单独训练一个模型"的常见做法不同，它用同一套 checkpoint，通过数据侧的指令路由，同时覆盖**语音识别（ASR）、语音合成（TTS）、语音描述（Caption）、语音属性问答（QA）与音色设计／可控合成（VD）**五种能力。

模型主干沿用 VoxCPM-1b 的共享 GPT-style backbone；生成侧为 LocEnc + LocDiT 流匹配解码、FSQ 512/9 标量量化与 8 层残差语言模型（RSLM）；理解侧挂载 Qwen3-Omni-30B-A3B 的 audio encoder tower，并以较小学习率全量微调。训练采用两阶段课程：先在 Emilia 中英 ASR/TTS 双语数据上以 200k 步学稳生成与转写基座，再以 300k 步在 51 条、总权重 120 的五任务混合数据上做 weight-only 续训。

在离线全量评测上，模型取得 ASR 合并集 **3.88%**、Seed-TTS EN **2.089% WER / 0.599 SIM**、ZH **1.146% CER / 0.690 SIM**、属性问答 EN **39.9 / 64.7**、ZH **13.1 / 43.3**（exact / soft）、描述质量 layer C accurate EN **19.5** / ZH **12.5**、InstructTTSEval 宏平均 EN **69.5** / ZH **76.6**。

与以对话为中心的音频大模型不同，本文不追求实时全双工交互，而是在 3B 级模型上把五个可量化的单轮语音任务做到可用，并把代价显式标注出来。我们还用逐任务梯度分解量化了多任务代价的来源：方向性冲突只占更新的 1%–10%，真正的约束是每个任务的有效步长（CE=0.1 的探针臂上理解侧约 75× 赤字；把 CE 提到 1.0 后，英文实测已降到 0.6–0.8，中文仍有 4–17× 缺口），而新增任务的伤害主要通过稀释锚点任务、导致共享权重无向漂移来实现（§9）。

报告同时披露了评测口径中的关键限制：Caption 与 QA 属**同域 held-out**，ASR 训练使用了 LibriSpeech 的 train 划分，音色设计训练集包含 InstructTTSEval 分布上的蒸馏数据。因此上述部分指标应理解为"同分布上限"而非跨域泛化能力，这一点对下游使用者尤其重要。

> **Abstract (EN)** — VoxCPM-Unify-3B is a bilingual speech foundation model that serves ASR, TTS, speech captioning, attribute QA and voice design from a single set of weights, routed entirely by instruction tags in the data pipeline. The backbone pairs a 28-layer VoxCPM-1b transformer with FSQ 512/9 quantization, an 8-layer residual language model and a fully fine-tuned Qwen3-Omni audio tower. Trained in two stages (~500k steps on 16×H100), it reaches 3.88% combined ASR error, 2.089% / 1.146% Seed-TTS WER/CER for EN/ZH, and remains competitive with task-specific baselines. We explicitly disclose benchmark overlap that makes several numbers same-domain rather than cross-domain.

---

## 汇报速览

这一节是给评审看的浓缩版：一张架构图、一张关键数字表、六条从实验里得到的结论。论证细节在正文对应章节。

![图 1　VoxCPM-Unify-3B 架构速览。三段式：左侧三路输入（参考音频、待理解音频、文本+指令）分别由 AudioVAE+LocEnc、Qwen3-Omni tower+prenet、BPE 编码，汇入同一个 TSLM 主干；右侧分叉为两条输出路径——理解路径由文本头直接出文本，生成路径经 FSQ → RSLM → LocDiT → AudioVAE 出波形。橙色虚线框为相对 VoxCPM2 新增的模块。](../assets/architecture-overview.svg)

一句话：**一套权重、两条解码路径、任务由指令切换**。理解走文本头，生成走 FSQ/RSLM/LocDiT/VAE，切换成本是一次 token 前缀，而不是一次模型加载。

### 关键数字

| 维度 | 指标 | 本模型 | 对照 |
|---|---|---:|---|
| 识别 | ASR 合并（LibriSpeech clean/other + AISHELL） | **3.88%** | 基座 4.51%；无 FSQ/冻结 tower 基线 7.12–7.76% |
| 合成 | Seed-TTS EN · WER / SIM | **2.089% / 0.599** | 纯 TTS 基座 1.864 / 0.617 |
| 合成 | Seed-TTS ZH · CER / SIM | **1.146% / 0.690** | 纯 TTS 基座 1.033 / 0.694 |
| 理解 | 属性问答 EN / ZH · exact | **39.9 / 13.1** | CE=0 对照臂 ≈ 0 |
| 理解 | Caption layer C accurate · EN / ZH | **19.5 / 12.5** | CE=0 对照臂退化为转写 |
| 控制 | InstructTTSEval 宏平均 · EN / ZH | **69.5 / 76.6** | 参照线 73.3 / 77.4（TTS 更差） |

> 口径提醒：Caption 与域内 QA 是同域 held-out；ITE 训练数据含评测分布上的蒸馏样本，数值偏乐观；ASR 训练含 LibriSpeech 训练划分。完整披露见 §7.2，读数字前请先看那一节。

### 六条结论

**1. 统一是可行的，但代价不只是"收敛变慢"，上限也下降。** 五个任务挤进一套权重，合成让出约 0.23pp WER / 0.11pp CER；而且同等步数下 5 任务模型的 TTS 曲线整体上移、尾部更平，**可达精度本身被压低了**——不像是"每一步学得少一点、多训一会儿就能追平"。同一时期 TTS 的数据反而是变多的（1.63 → 1.9 epoch），所以这不是"资源不够"，而是"同一组权重被要求多摊一份"。

**2. 架构选择比配方微调更值钱。** 无 FSQ / 无 RSLM + 冻结 tower 的两条基线 ASR 为 7.12% 与 7.76%，而 FSQ+RSLM+tower 全量微调是 3.88%。三个百分点以上的差距不是调参能追回来的——这是本文最大的一次结构性收益。

**3. 理解任务的 CE 是开关，不是旋钮。** 把 caption/QA 的交叉熵从 1.0 降到 0，ASR 只差 0.05pp（3.83 vs 3.88），但 QA 从 39.9 掉到 ≈ 0、Caption 退化为转写。小任务的曝光可以低到 2.5%，梯度必须存在——这是"有没有"和"多不多"的区别。

**4. 多任务的瓶颈是"有效步长"，不是"梯度打架"。** 实测方向冲突只抵消 1%–10% 的更新量；理解侧被压制约 75 倍（在 CE=0.1 的探针臂上测得），拆开是三件事相乘：数据配比 3× × CE 权重 10× × token 计数 2.5×。剥掉这三项后，双方的内在量级是 0.5–0.75，理解侧反而略大。**把 CE 提到 1.0 后，英文臂的同一比值实测降到 0.6–0.8（赤字基本消失），中文臂仍有 4–17×（详见 §9.3）——这正是主模型取 CE=1.0 的理由。杠杆在逐任务步长，不在冲突消解。**

**5. 主要失败形态是"任务混淆"，不是"听不清"。** 在 CE 被压到 0.0005 的臂上，中文 ASR 错误率从 13.44% 飙到 519.73%，其中转写正确率 0.0%、90.4% 的输出是 caption 式描述。模型听懂了，但答错了题——说明它主要在学"走哪条分支"。

**6. 任务越多越难，难在锚点被稀释而不是被推反。** 加入 VD+QA 后，stop 头的梯度塌了 50×（EN 182.2 → 3.5），共享权重以约 9% / 100k 的速度漂移，且与四个任务梯度的平均 \|cos\| 仅 0.012——是无向随机游走，不是定向干扰。

### 为什么必须先训 ASR+TTS，再扩到五个任务

这是本工作最重要的一条工程经验，也是两阶段课程的唯一理由。

我们试过从零混训五个任务：**模型学不动**——收敛极慢，生成侧在早期就失稳，最终到不了可用水平。一次具体表现是，一条从零训练、在 ASR/TTS 之外加入可控（VD）数据的臂，在 60k 时 Seed-TTS EN 的 WER 就冲到 147.9%、SIM 0.083（同 step 的纯 ASR+TTS 臂是 4.84% / 0.496）。

机制上说得通：冷启动时主干还没有形成稳定的声学—文本映射，五个任务同时争抢梯度，而锚点任务（TTS）此时还没有"已收敛的信号"可以稳住共享权重——任何一处配比偏差都会被放大成崩溃。两阶段把这个过程拆开：

| 阶段 | 训练内容 | 作用 |
|---|---|---|
| 一阶段（200k） | 只训 ASR + TTS | 让主干先学会"听"和"说"，形成稳定的共享表征 |
| 二阶段（300k） | 叠加 caption / QA / VD | 新任务在已有能力上生长，而不是从零争抢 |

代价是总步数翻倍（约 500k），但这是目前唯一走得通的路径。

### 一句话总结

> 五个任务共享一套权重是可行的，前提是**先让 ASR+TTS 收敛、再扩任务**；代价约 0.2pp 的合成质量，且不只是收敛变慢——上限也会下降。真正的工程杠杆不在"消除任务冲突"，而在给每个任务足够的**有效步长**与**数据**：前者决定它能学多快，后者决定它能达到多高。

## 1. 引言：背景与动机

### 1.1 一个碎片化的语音技术栈

语音交互要解决三类问题：把声音换成文本（语音识别），把文本换成声音（语音合成），以及"关于声音本身"的问题——这是什么音色、什么情绪、说了什么内容。第三类在过去被拆成若干小任务：说话人识别、情感识别、音频描述、音频问答，每个都有自己的模型、标签体系和标注规范。

这种碎片化在工程上代价很高。同一条音频要在三条流水线里被编码三次；每个任务各自拥有权重、推理脚本、加速方案和回归测试；一个能力上的改进——比如更好的声学表征——很难迁移到另一个能力上；端侧部署时，模型数量直接决定内存占用与冷启动时间。

大语言模型的经验提示了另一条路：如果文本领域的翻译、摘要、问答可以由一个模型承担，那么语音领域的识别、合成与理解，是否也能收敛到一个模型？

### 1.2 统一模型的两条路线

现有工作大致分成两条路线。

**路线一：音频大模型。** 把音频离散化为 token，与文本 token 一起送入自回归模型，靠大模型的世界知识与指令遵循能力统一处理。AudioLM [1] 证明了音频可以被语言模型化；SpeechGPT [2]、AudioPaLM [3] 把语音对话纳入 LLM；Moshi [4] 进一步做到低延迟全双工；Qwen2-Audio [5]、Qwen2.5-Omni [6]、Qwen3-Omni [7] 则把强音频编码器接到大模型上。这条路线的优势是架构统一、语义先验强，代价有两个：音频 token 的码率与音质之间存在硬约束；模型规模通常在十亿到百亿参数以上，用一个大模型去合成一句话，推理成本远高于专用 TTS。

**路线二：多任务专用结构。** 共享部分 backbone，但每个任务保留专用的输入输出模块。这种方案灵活，参数总量却更大，任务间的表征依然割裂，没有真正解决重复建模的问题。

本文走的是中间路线：**共享同一个 backbone，用指令路由任务，用两条解码路径分别承担"出文本"与"出音频"**。任务差异交给指令与数据配比，而不是交给网络结构。这样既能让一个 checkpoint 覆盖五项能力，又不必强迫生成路径迁就语言模型的 token 化方式。

### 1.3 四个具体难点

把五个任务塞进一套权重，会遇到四个互相纠缠的问题。

1. **表示的目标冲突。** 理解任务希望表征对噪声、口音、录音条件鲁棒，倾向于抹平细节；生成任务希望表征保留音色、韵律与气息，恰恰需要细节。同一套隐变量很难同时服务两个目标。本文的分工办法是：理解侧交给 Qwen3-Omni audio tower（在大规模音频上预训练，天然偏语义），生成侧交给 FSQ 隐变量加残差语言模型（保留声学细节）。
2. **优化的相互干扰。** 多任务混训时梯度方向不一致，最先退化的通常是生成质量——TTS 的词错率上升、音色漂移。本文用两阶段课程缓解：先在纯 ASR/TTS 数据上把生成基座学稳，再引入其余任务。
3. **数据量的巨大落差。** TTS 与 ASR 语料是百万小时量级，描述与属性问答只有几十万行。若按样本数平均，小任务的梯度会被完全淹没；若靠重复采样，又容易过拟合到少量样本。本文用逐任务交叉熵（CE=1.0）保证小任务梯度真实回传，再用显式配比控制曝光。
4. **评测的可比性。** 同一个"Seed-TTS WER"，是否使用语言模型、是否 beam search、prompt 如何选取，都会带来数个百分点差异。跨论文直接比较数字几乎必然失真。本文因此单列口径表，并明确披露哪些指标属于同域 held-out。

### 1.4 任务定义

记 `x` 为音频、`y` 为文本、`q` 为问题、`a` 为答案、`d` 为音色／风格描述。本文涉及的五个任务可统一写成条件生成：

| 任务 | 条件生成形式 | 训练路由 | 说明 |
|---|---|---|---|
| ASR | p(y ∣ x) | `task=asr` | 转写，不涉及风格 |
| Caption | p(c ∣ x) | `instr=caption` | 输出自然语言描述，而非转写 |
| QA | p(a ∣ x, q) | `instr=qa` | 答案可以是闭集标签或短语 |
| TTS | p(x ∣ y) | `instr=synthesize` | 不指定音色，由文本内容决定 |
| VD | p(x ∣ y, d) | `instr=control` | 音色与风格由描述决定 |

**VD 与音色克隆的区别**值得单独说明，这是外部读者最容易混淆的一点。零样本克隆以参考音频 `r` 为条件，即 p(x ∣ y, r)：给定谁的录音，就模仿谁。音色设计以文本描述为条件，即 p(x ∣ y, d)：没有任何参考音频，音色由"低沉、沙哑、三十岁男性、播客语气"这样的文字决定。本文的正式评测面向后者；但训练混合中确实包含带参考音频的克隆类样本（见 §7.2），因此模型也具备一定克隆能力，这一点在使用边界中必须显式约束（见 §10、§11）。

### 1.5 本文贡献

1. **一个五任务统一的 3B 级语音模型**与完整配方：数据配比（51 条 / 权重 120）、两阶段课程（200k + 300k）、逐任务交叉熵路由。
2. **一组干净的单变量对照**：在完全相同的基座、数据、学习率与步数下比较 CE=0 与 CE=1，量化"理解侧损失对生成侧的代价"——结论是 ASR 仅 +0.05pp、TTS 反而略好。
3. **架构对照**：FSQ+RSLM+全量 tower 与 noFSQ/frozen tower 的两条基线相差 3 个百分点以上的 ASR。
4. **一份显式的评测口径与污染披露**：说明哪些数字是同域上限、哪些受蒸馏数据影响，避免下游误读。

---

## 2. 相关工作

### 2.1 音频语言模型与统一语音-文本建模

把音频当作语言模型的一等公民，是过去三年最活跃的方向。AudioLM [1] 把音频拆成语义 token 与声学 token 两路，先建模语义再补声学细节，验证了"音频可以被语言模型化"这一命题。SpeechGPT [2] 把离散语音 token 接入 LLM，使同一个模型能进行跨模态对话。AudioPaLM [3] 进一步把文本 token 与音频 token 统一到同一词表。Moshi [4] 采用文本流与音频流并行的双流结构，把"听"与"说"放在同一时间轴上推进，做到低延迟全双工对话。Qwen 系列 [5][6][7] 则把强音频编码器接到大语言模型上，强调理解与生成的一体化。

这条路线的主战场是**对话与理解**：合成质量通常不是首要优化目标，音频 token 的音质上限也受编解码器约束；同时模型规模大，端到端部署成本高。本文与之的最大差异是**定位**——不做实时对话，只做五个单轮语音任务；以及**生成路径**——不用 codec 语言模型直接出 token，而用 FSQ 隐变量加流匹配解码。

### 2.2 神经音频编解码与离散表示

生成式音频建模的底座是神经编解码器。SoundStream [8] 与 EnCodec [9] 用残差向量量化（RVQ）把波形压成低码率离散序列，配以对抗损失与多尺度重建损失，成为音频语言模型的基础设施。DAC [10] 改进了 RVQ 的损失与判别器设计，进一步逼近高保真重建。

量化方案本身也在演进。FSQ [11] 用有界标量量化替代码本学习，把每个隐维度直接舍入到固定级别数，从而规避码本塌缩、承诺损失与辅助正则——码本规模由维度与级别数隐式决定。本文采用 512 维、9 级的 FSQ 配置。

另一条路线是**语义 token**：CosyVoice [12] 使用 ASR 监督得到的语义单元作为中间表示，牺牲一部分声学细节换取稳定性与可控性。本文的选择介于两者之间：用 FSQ 承担声学量化，再叠加 8 层残差语言模型（RSLM）做残差细化，试图同时获得离散表示的稳定性与连续信号的细节。

### 2.3 生成式 TTS：从编解码语言模型到流匹配

VALL-E [13] 把 TTS 形式化为条件编解码语言模型：先自回归生成第一层码本的 token，再用非自回归模型补齐其余层，使零样本克隆成为范式。CosyVoice [12] 转向"语义 token + 流匹配"的两段式结构，在稳定性与可控性上更进一步。Seed-TTS [14] 则以一组变体（自回归与扩散）系统性地推进零样本合成，并把评测标准化为 WER 与说话人相似度并重——本文直接沿用其基准与口径。

在声学生成端，流匹配 [16] 因训练目标简单、采样路径可控，逐渐取代传统扩散成为主流选择。F5-TTS [15] 用 flow matching 配合 DiT 结构，去掉了时长预测器与音素对齐，简化了流水线。VoxCPM [17] 则提出分层语义—声学建模，以 tokenizer-free 的方式直接建模连续语音表示，本文的 backbone、AudioVAE 与 LocDiT 解码器即来源于此。

本文在这一脉络上的改动是：在 VoxCPM 的连续隐变量与流匹配解码之上叠加 FSQ 与 RSLM，并把生成路径与理解路径放进同一个 backbone，由指令切换。

### 2.4 描述与指令化语音控制

用自然语言控制合成，是近两年 TTS 的主要演进方向。InstructTTS [18] 较早用自然语言风格提示替代固定风格标签，验证了"描述即控制"的可行性。数据侧，ParaSpeechCaps [19] 用自动标注把富风格描述扩展到大规模，CapSpeech [20] 则同时提供风格描述数据与下游应用基准。评测侧，InstructTTSEval [21] 用复杂自然语言指令衡量指令遵循能力，把评测拆成属性控制（APS）、描述遵循（DSD）与角色扮演（RP）三个维度——本文的 VD 评测即采用这一框架。

本文的一个结构性设计是把两个方向接成闭环：**Caption 是"从音频到描述"的理解任务，VD 是"从描述到音频"的生成任务**。二者共享同一套描述语汇，理论上可以互相增强；本文只做到分别可用，尚未验证闭环收益，这一点在 §12 中列为后续工作。

### 2.5 语音识别基座

ASR 的技术路线经历了从混合模型到端到端、再到自监督预训练的迁移。wav2vec 2.0 [22] 用对比学习在无标注音频上预训练，大幅降低了对标注数据的依赖；Whisper [23] 用大规模弱监督把多语种识别推到可用水平；Conformer [24] 把卷积的局部性与注意力的全局性结合，长期是声学建模的默认结构。

本文并不从头训练声学前端，而是复用 Qwen3-Omni [7] 的 audio tower 并做全量微调：声学建模交给一个已在大规模音频上训练过的编码器，backbone 专注"声学表征 → 文本"的映射以及与其他任务的共享。代价是 tower 参数量大（30B-A3B），必须以较小的学习率（1e-5）单独控制，否则容易破坏其预训练表征。

### 2.6 数据与评测生态

训练侧，Emilia [25] 提供了中英双语、大规模、带丰富标注的语音语料，是本文 TTS 与 ASR 的主粮。识别评测采用 LibriSpeech [28] 与 AISHELL-1 [27] 的标准 held-out 划分；合成评测采用 Seed-TTS [14]；外部音频理解采用 AIR-Bench [26]；指令合成采用 InstructTTSEval [21]。

需要强调的是，**这些基准的口径并不统一**：ASR 是否外接语言模型、TTS 的 prompt 如何选取、描述类指标由谁打分，都会显著改变绝对数值。本文在 §7 给出完整口径表，并在 §7.2 披露同域重叠，目的正是让读者能判断哪些比较是成立的。

### 2.7 本文的定位

| 工作 | 覆盖任务 | 生成路径 | 理解前端 | 与本文的关系 |
|---|---|---|---|---|
| VALL-E [13] | 零样本 TTS | 编解码语言模型（AR + NAR） | 无 | 生成式 TTS 的范式起点 |
| CosyVoice [12] | TTS / 克隆 / 指令 | 监督语义 token + 流匹配 | 无 | 语义 token 路线代表 |
| Seed-TTS [14] | TTS / 克隆 | 自回归与扩散变体 | 无 | 评测基准来源 |
| VoxCPM [17] | TTS / 克隆 | 连续隐变量 + LocDiT | 无 | 骨干与 AudioVAE 来源 |
| Moshi [4] | 实时语音对话 | 双流编解码语言模型 | 大模型 | 交互路线代表 |
| Qwen3-Omni [7] | 音频理解 / 语音对话 | LLM 解码 | 大模型 tower | 理解塔来源 |
| **本文** | **ASR / TTS / Caption / QA / VD** | **FSQ + LocDiT + RSLM** | **Qwen3-Omni tower（全量微调）** | **五任务单 checkpoint** |

与表中最接近的两类工作相比，本文的差异可以概括为两点。相对 VoxCPM、CosyVoice 这类合成专用模型，本文增加了理解路径与三个理解任务，代价是生成质量的小幅下降（0.2pp 量级）。相对 Moshi、Qwen3-Omni 这类音频大模型，本文不追求实时交互与通用对话，而是以 3B 级规模换取更低的部署成本，并把评测集中在五个可量化的语音任务上。

---

## 3. 模型定位

### 3.1 一个模型，五种能力

`VoxCPM-Unify-3B` 不是五个独立 checkpoint 的集合，而是一个**全任务统一模型**。五种能力通过数据侧的 `extra_info` 指令字段路由到同一套权重：

| 能力 | 训练路由 | 输入 → 输出 |
|---|---|---|
| ASR | `task=asr; lang=en/zh` | 音频 + 转写指令 → 文本 |
| Caption | `task=asr; instr=caption` | 音频 + 描述指令 → 声学／风格描述 |
| QA | `task=asr; instr=qa; qa_repeat=3` | 音频 + 问题 → 答案（闭集／开放词表） |
| TTS | `task=tts; instr=synthesize` | 文本 + 合成指令 → 音频 |
| Voice Design（VD） | `task=tts; instr=control` | 文本 + 音色／风格描述 → 音频 |

理解类任务共用同一条"音频 → tower → prenet → backbone → 文本"路径，生成类任务共用同一条"文本 → backbone → FSQ/RSLM → AudioVAE → 波形"路径。指令既是任务开关，也是同一路径内的行为约束。

### 3.2 为什么要统一，以及代价

统一模型的直接收益是**部署与维护成本**：一个 checkpoint、一套推理脚本、一次量化与加速工作即可覆盖五类需求。

代价则体现在纯合成质量上。本模型的基座——即两阶段课程第一阶段训得的 200k checkpoint——在 Seed-TTS 上达到 EN **1.864 / 0.617**、ZH **1.033 / 0.694**，均优于本模型的 EN 2.089 / ZH 1.146。也就是说，多任务统一让 EN TTS 付出了约 0.23pp WER、ZH 约 0.11pp CER 的代价，换来 caption、QA、VD 三项此前不存在的能力。ASR 从 4.51% 降到 3.88% 则是另一回事——它来自阶段二新增的 bench ASR 数据（见 §9.4），不能记在"统一"的收益上。

这是一个**显式的工程取舍**，而非能力上限：

- 若目标只有纯 TTS，应选择阶段一的基座模型；
- 若需要五项能力同时可用，本模型是当前最均衡的选择；
- 下游若对合成质量极度敏感，可将本模型与专用 TTS 模型并行部署，按场景路由。

---

## 4. 模型架构

### 4.1 总览

全模型的总体结构见图 2。理解与生成两条路径共享同一个 TSLM 主干，任务差异由指令与数据配比承担，而不是由网络结构承担；橙色虚线框为相对 VoxCPM2 新增的模块，即理解侧的 Qwen3-Omni audio tower 与生成/理解共用主干之后的文本头。

![图 2　VoxCPM-Unify-3B 总体架构。同一套 TSLM 权重经指令路由到两条路径：理解路径（左）将音频送入 Qwen3-Omni audio tower 与 audio prenet，由文本头直接输出转写、描述或答案；生成路径（右）依次经过 FSQ 标量语义量化、残差声学语言模型（RALM / RSLM）与 LocDiT 流匹配解码，最终由 AudioVAE 解码为 48 kHz 波形。⊕ 表示标量语义隐变量与声学嵌入的融合，E 为其旁路。橙色虚线框为相对 VoxCPM2 新增的模块。](../assets/architecture.svg)

| 模块 | 配置 |
|---|---|
| Base LM | VoxCPM-1b：28 层，hidden 2048，FFN 6144，16 heads，GQA（2 query groups，kv_channels 128），RoPE，RMSNorm，vocab 73,448，tied embeddings，训练序列 4096（RoPE 最大 32k） |
| 音频生成 | LocEnc 12L + LocDiT 12L（flow matching）+ **FSQ 512/9**（`scalar_quantization_latent_dim=512`，`scale=9`）+ **RSLM 8L**（残差语言模型，无 RoPE） |
| 音频理解 | Qwen3-Omni-30B-A3B 的 audio tower，`qwen_audio_tune_mode=full`，tower 学习率 1e-5；Qwen audio prenet + 1 层双向 prenet LM |
| 音频编解码 | AudioVAE（非蒸馏版本，48 kHz 解码） |
| 特征维度 | `feat_dim=64` |
| 关键开关 | `use_scalar_quantization=True`、`residual_lm_mode=True`、`no_residual_lm=False`、`asr_qwen_audio_prenet=True`、`asr_qwen_audio_direct=False` |

### 4.2 理解路径（ASR / Caption / QA）

音频经 Qwen3-Omni audio tower 编码，通过 audio prenet 与 1 层双向 prenet LM 对齐到文本空间，再与文本指令拼接后送入 base LM，自回归输出文本。

> **部署注意**：必须开启 `--enable-asr-instruction`。该开关关闭时，`instr=caption` / `instr=qa` 会**静默退化为普通 ASR**——不报错，但输出变成转写结果。这是该架构最容易被误配置的一处。

### 4.3 生成路径（TTS / VD）

文本与指令进入 base LM，得到隐变量后经 LocDiT 流匹配解码，配合 FSQ 512/9 标量量化与 8 层 RSLM 做残差细化，最后由 AudioVAE 解码为 48 kHz 波形。`instr=synthesize` 为纯朗读合成，`instr=control` 依据文本中的音色／风格描述做可控合成。

### 4.4 与消融臂的架构差异

| 臂 | 音频生成 | Qwen tower | 说明 |
|---|---|---|---|
| **本模型** | FSQ 512/9 + RSLM 8L | 全量微调，lr 1e-5 | 主模型 |
| Abl-CE0 | 同上 | 全量微调 | 同数据、仅关闭 caption/QA CE 的消融 |
| Abl-CE01 | 同上 | 全量微调 | CE=0.1 + 旧版 VD 数据 |
| Abl-noFSQ-1/2 | **无 FSQ / 无 RSLM** | **冻结** | 旧 dense 基线 |
| Abl-FSQnorm | FSQ 512/9 + RSLM + **FSQ 输入归一化** | 全量微调 | 归一化验证臂 |

架构结论很明确：**FSQ + RSLM + tower 全量微调**是 ASR 能力从 7% 级进入 4% 级的关键，无 FSQ／冻结 tower 的两条基线 ASR 分别为 7.12% 与 7.76%。

---

## 5. 训练数据

### 5.1 组成与配比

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

### 5.2 主要数据源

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

### 5.3 数据曝光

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

### 5.4 配比设计逻辑

- **理解 : 生成 = 1 : 3** — 生成仍是主体，避免多任务理解数据把 TTS 拉崩；同时以 30 份理解数据补足 ASR / QA / Caption。
- **ASR : QA : Caption = 8 : 1 : 1** — ASR 是理解侧主粮，QA 与 Caption 是小份"能力注入"。
- **TTS : VD = 2 : 1** — 相较早期 5 : 1 显著提高 VD 曝光，纯 TTS 仍占生成侧三分之二。
- **bench ASR ~2.5 epoch** — AISHELL / LibriSpeech 训练集高曝光，是 ASR 从 6–7% 降到 3.88% 的主要原因之一。
- **Caption / QA 低曝光 + 独立 CE=1.0** — 靠逐任务交叉熵而非高频重复维持行为，这也是关闭 CE 会直接丢失能力（见 §8.3）的原因。

---

## 6. 训练方法

### 6.1 两阶段课程

| 阶段 | 步数 | 数据 | 目标 |
|---|---:|---|---|
| 阶段一（基座） | 200k fresh | Emilia ASR/TTS 1:1 + WenetSpeech，5 条 / 总权重 160，lr 1e-4 | 学稳 TTS / ASR 基座；EN TTS 1.632 / ZH 1.457 epoch，ASR 4.51% |
| 阶段二（本模型） | 300k weight-only 续训 | fullmix 51 条 / 总权重 120，lr 5e-5 | 保住 TTS / ASR，补全五任务；ASR 3.88% |

阶段二通过 `--load <基座 checkpoint> --finetune` 只加载权重，重置迭代计数与学习率调度，**不是从头训练，也不是严格意义的 resume**。

**为什么不直接从零混训五个任务。** 这是我们试过并被放弃的路线：一阶段就同时训五个任务时，模型学不动——收敛极慢，生成侧在早期就失稳，最终到不了可用水平。一次具体表现是：一条从零训练、在 ASR/TTS 之外再加入可控（VD）数据的臂，在 60k 时 Seed-TTS EN 的 WER 已达 147.9%、SIM 0.083（同 step 的纯 ASR+TTS 臂为 4.84% / 0.496），无法继续。

这与 §9 的测量是一致的：冷启动时主干尚未形成稳定的声学—文本映射，五个任务同时争抢梯度，锚点任务还没有"已收敛的信号"可以稳住共享权重，任何一处配比偏差都会被放大成崩溃。两阶段把这个过程拆开：

- **阶段一**只训 ASR + TTS，让主干先学会"听"和"说"，形成稳定的共享表征（代价 200k 步）；
- **阶段二**在这套表征上叠加 caption / QA / VD，新增任务是"在已有能力上生长"，而不是"从零争抢"。

代价是总步数翻倍（约 500k），但这是目前唯一走得通的路径。同批次数据下的其他尝试也印证了这一点——CE=0.1 + 旧版 VD 的方案 ASR 5.54%、QA 38.0；CE=0 的方案则完全丢失 QA / Caption 能力。

### 6.2 超参数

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

### 6.3 Loss 与任务路由

| 项 | 设置 |
|---|---|
| ASR / Caption / QA CE | 均为 **1.0**（Caption、QA 走默认值，无覆盖 flag） |
| per-task normalize | 关闭（沿用 legacy denominator，与消融臂保持可比） |
| Instruction CE | 关闭 |
| 任务路由 | `--enable-asr-instruction` 开启；不使用 `--voxcpm-force-asr-task` |
| 生成 loss | TTS / VD 共用 flow-matching diff loss + stop CE，`tts_audio_loss_weight=1.0` |
| 数据路由 | `task=asr` + `instr=transcribe/caption/qa`；`task=tts` + `instr=synthesize/control` |

对开源复现者而言，**CE 设置是本配方最关键的开关**：把它调成 0 不会报错，也不会让训练发散，只会让模型安静地失去 QA 与 Caption 能力。

### 6.4 训练稳定性与吞吐

- 全程 **0 skipped step、0 NaN**，梯度范数稳定，无数据路由异常。
- 稳态约 **0.75 s/iter**；300k 步约 **64 小时**（16×H100）。
- 末步（300k）损失近似：`lm loss 0.93`、`diff 1.06`、`stop_ce 0.043`、`transcribe_ce 0.309`、`caption_ce 0.449`、`qa_ce 0.121`。
- 保存点：50k / 100k / 150k / 200k / 250k / 300k；主模型取 300k。

### 6.5 Checkpoint 选择依据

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

## 7. 评测设置

### 7.1 基准与口径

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

### 7.2 数据重叠与污染披露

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

## 8. 实验结果

### 8.1 主结果（300k）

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

### 8.2 消融：300k 五臂对照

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

**注④**：本节只在少数确有意义的位置标注了列最优（如 ASR 3.83、TTS EN 2.061、TTS ZH 1.101）。逐列取最大值会选出退化臂或不同样本子集上的数字，不具可比性。"最优"应以 §8.3 的单变量对照和 §8.5 的综合判断为准。

### 8.3 关键单变量：CE=0 与 CE=1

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

### 8.4 与基座及参照线的关系

| 模型 | ASR | TTS EN | TTS ZH | QA EN | Caption C EN/ZH | ITE EN/ZH | 说明 |
|---|---:|---:|---:|---:|---:|---:|---|
| 基座 200k | 4.51% | **1.864 / 0.617** | **1.033 / 0.694** | — | — | — | 纯 TTS/ASR 基座，无 QA/Caption/VD |
| **本模型 300k** | **3.88%** | 2.089 / 0.599 | 1.146 / 0.690 | 39.9 / 64.7 | 19.5 / 12.5 | 69.5 / 76.6 | 五任务统一 |
| 参照线 R1 | 3.88% | 2.203 / 0.599 | 1.271 / 0.691 | 39.4 / 63.5 | 21.0 / 14.5 | 73.3 / 77.4 | ITE / Caption 略高，TTS 更差 |

- 基座的纯 TTS 更强（EN 1.864 / ZH 1.033），但没有 QA / Caption / VD。
- 参照线 R1 在 ITE 与 Caption 上略高、TTS 明显更差。本模型按"五任务平衡 + TTS/ASR"选取，而非按单一 ITE 指标选优。

### 8.5 结果解读

1. **300k 是 ASR 与 TTS 的共同最佳点。** ASR 6.87 → 3.88，TTS EN 2.089 / ZH 1.146；中段的 TTS 噪声不改变终点优势。
2. **理解能力来自 CE=1 + 高曝光 bench ASR。** QA 39.9/64.7、Caption 19.5/12.5 不是靠高频重复，而是靠逐任务 CE 回传梯度；bench ASR 约 2.5 epoch 把 ASR 从 6–7% 拉到 3.88%。
3. **VD 呈"中文强、英文 APS 弱"的不对称。** ZH ITE 76.6 在五个正式臂中最高；EN 69.5 的短板几乎全在 APS（61.8 vs CE=0 的 73.0），这是唯一可复现的负信号。
4. **无 FSQ / 冻结 tower 不是可行方案。** 两条基线 ASR 为 7.12 / 7.76；其中 Caption 28/22 虽高，但 ASR 7.76 加 35 例 runaway 不可接受。
5. **CE=0.1 + 旧版 VD 不是更优方案。** TTS EN 2.061 略好，但 ASR 5.54、QA 38.0；本模型在几乎不牺牲 TTS 的前提下全面更好。
6. **FSQ 输入归一化在 300k 未兑现收益。** ASR 4.18 vs 3.88，TTS 亦略差；且 QA/Caption/ITE 未评，不能作为主模型。

---

## 9. 任务区分与多任务难度的机制分析

前面几章回答"结果是多少"，这一章回答"为什么会这样"。我们要论证两个判断：

1. **模型主要在学习"任务区分"，而不是在学习五项彼此独立的能力**——五项能力共享同一套表征，困难在于判断"当前该走哪条分支"；
2. **任务越多越难学**——在总权重预算固定的前提下，多一个任务就要在共享主干上多摊一份，每个任务分到的有效步长被稀释，锚点任务最先受损；难点不是任务之间互相拆台。

多任务统一模型最常见的解释是"任务之间互相干扰"。我们用逐任务梯度分解测量后发现，这个解释在数量上站不住：**方向冲突只能解释 1%–10% 的更新量，真正的自变量是有效步长**。

### 9.1 测量方法

分析在一个外置的测量层中完成，探针在训练仓库自身的进程内以 `torchrun` 运行，forward 图与训练逐字节一致，因此测得的梯度就是训练实际用的梯度。口径如下：

| 项 | 设定 |
|---|---|
| 参数域 | 仅 `base_lm`（共享主干全部可训练参数，170 个张量） |
| 分量 | 按 `loss_func` 逐项还原，已含配方权重：理解侧 `asr_transcribe / asr_caption / asr_qa / text_ce`，生成侧 `tts_diff / tts_stop` |
| 求导方式 | 每个分量独立一次 forward + backward（TransformerEngine 不允许同一图二次反传），逐次重设固定 seed |
| 精度 | bf16 前向 + fp32 梯度，CPU 展平后计算范数与余弦 |
| 步长标定 | 参数扰动 `rel_step ≈ 1e-5`（损失面极陡，步长过大会翻转结论） |
| 数据 | 固定探针集，每任务 16 个 batch；报告区分 full / robust（时长 ≥ 4 s） |

以下结论在早期臂上测得（CE=0.1 的含 RSLM 基线与去 RSLM 对照、以及一对 ASR+TTS → VD+QA 续训臂），**不是本模型 300k checkpoint 的直接测量**，引用时应视为机制证据而非该 checkpoint 的实测值。

### 9.2 观察一：任务之间没有显著的方向性对抗

若"多任务互相干扰"成立，最直接的证据应该是两个任务的梯度方向相反。测量结果相反——真实混合步里，被方向分歧抵消掉的更新量只有 **1%–10%**：

| 臂 | 浅层注意力 L00–03 | 中层注意力 L10–17 | MLP（各深度） |
|---|---:|---:|---:|
| CE=0.1 含 RSLM · 60k | 4.8% | 3.5% | 4.3–6.8% |
| CE=0.1 含 RSLM · 120k | **1.7%** | 3.1% | 2.4–4.3% |
| CE=0.1 去 RSLM · 60k | 9.5% | 6.2% | 6.0–9.8% |
| CE=0.1 去 RSLM · 120k | **1.0%** | 2.7% | 1.8–9.7% |

三项旁证：

- **理解任务之间几乎同向。** `cos(g_qa, g_transcribe) = +0.988 ~ +0.993`，中英两种语言、两个 checkpoint 都成立。QA 只是在同一主干上的第二个交叉熵，方向上与 ASR 不可区分。
- **中文数据上测不到冲突。** 中英分开测量时，中文侧 ASR × TTS 的余弦在 0 附近波动，EN 才有小幅负值（见 9.4）。
- **梯度手术收效有限。** 试过 PCGrad 与 GradNorm，PCGrad 基本无效，GradNorm 有改善但受限于 1%–10% 的抵消上限。

**读法**：既然方向性冲突最多只能解释十分之一的更新量，那么任何"解决任务冲突"的方法，天花板都在 10% 以内。它解释不了几 pp 的指标差异。

### 9.3 观察二：真正的自变量是"有效步长"，差距可达 75 倍

把观测到的理解侧梯度压制（浅层注意力 277 倍、其余层 40–55 倍）逐项归一化，可以完整拆成三个配方旋钮：

| 归一化阶段 | L00–03 | L04–09 | L10–17 | L18–27 |
|---|---:|---:|---:|---:|
| 实测（含全部配方） | 277.6 | 39.6 | 55.4 | 37–52 |
| ÷ 数据配比（0.75 / 0.25） | 92.5 | 13.2 | 18.5 | 12–17 |
| ÷ CE 权重（1.0 / 0.1） | 9.25 | 1.32 | 1.85 | 1.3–1.7 |
| **÷ token 数比（43.3 / 17.3）** | **3.71** | **0.53** | **0.74** | **0.5–0.7** |

- 数据配比贡献约 **3×**，`asr_ce_loss_weight=0.1` 贡献约 **10×**，token-sum 目标（每个 task 的损失按其 token 数累加）贡献约 **2.5×**；
- 三者相乘约 **75×**，正好对上实测的 40–55×（L00 除外）；
- **剥掉这三项之后，内在的每参数梯度尺度比是 0.5–0.75——理解侧反而略大。**

**口径**：这一分解是在 `asr_ce_loss_weight=0.1` 的探针臂上完成的。**本模型的 ASR / Caption / QA CE 均为 1.0**（§6.3），相当于把表中的 10× 一项补回。按分解推算，赤字应降到 3× × 2.5× ≈ 7.5×。这个推算可以直接用另一条探针臂检验——同为 Emilia ASR:TTS 1:3、同属 noFSQ/noRSLM 形态，只把 CE 换成 1.0，逐层重测同一条比值：

| 探针臂（注意力层，中位数） | CE | L00–03 | L04–09 | L10–17 | L18–27 |
|---|---:|---:|---:|---:|---:|
| 英文 · 120k | 0.1 | 3.09 | 2.54 | 4.67 | 3.70 |
| 英文 · 100k | **1.0** | 3.06 | **0.78** | **0.75** | **0.61** |
| 中文 · 120k | 0.1 | 128.0 | 33.7 | 36.0 | 32.4 |
| 中文 · 100k | **1.0** | 17.3 | 10.4 | 8.4 | 4.4 |

三条读法：

1. **英文上，CE=1.0 基本补平了赤字。** 中间层从 2.5–4.7 降到 0.6–0.8，理解侧已不比合成侧弱；与推算的"÷10 → 约 7.5"同量级（实测约 6 倍），说明这个三项分解是可信的。
2. **中文上并没有补平。** CE=1.0 把比值从 32–128 压到 4–17，仍明显偏向合成侧——中文理解侧的有效步长赤字在 CE=1.0 下依然存在。该比值未对中英 token 数差异另行归一，其中可能含 token 计数的影响，因此这里只记录为一个待解释的现象，不单独下因果结论。
3. **L00 是唯一在英文上也残留的结构性偏置**（3.06×，各深度几乎不衰减）——L00 在浅层承受了不成比例的更新压力。

**读法**：理解任务在共享主干上被压住，**不是因为它更难学，而是因为它在配方里分到的步长偏小**（CE=0.1 臂为 1/75；CE=1.0 的英文臂已不再被压制，比值 0.6–0.8；中文臂仍为 1/4–1/17）。可调的杠杆是逐任务步长缩放，而不是冲突消解。同一结论的另一面是：LayerNorm 上出现了极端的更新压力（比同层注意力高 13 倍、比深层 MLP 高 2000 倍），而分歧率仅 0.002——那里缺的是"增益"，不是"方向"。

### 9.4 观察三：任务数增加时，代价先出现在锚点任务上

一对干净的谱系对照：ASR+TTS 父臂（100k，CE=1.0）→ 续训加 VD + QA 的子臂（100k，lr 2e-5，CE=0.1）。加入新任务后发生了什么：

| 现象 | 父臂 → 子臂 | 读法 |
|---|---|---|
| ASR × TTS 余弦 | −0.019 → **−0.132@20k → −0.066@100k** | 有短暂分离，随后回拢；中文侧始终 ≈0 |
| stop 梯度范数 | EN 182.2 → **3.5**（50×↓）；ZH 207.1 → **12.0**（14×↓） | stop 损失已收敛（2.12 → 0.05），不再提供步长 |
| 共享权重漂移 | attn 9.22% / mlp 9.15%（每 100k） | 与四个任务梯度的平均 \|cos\| 仅 **0.012** |
| 指标轨迹 | ASR 7.96 → 7.78 → 7.34；TTS EN 4.545 → 3.723 → 3.535（60/80/100k） | 仍在恢复，但锚点一直偏弱 |

**读法**：一个 −0.07 的夹角承载不了 ~2.5pp 的退化；9% 的漂移与所有任务方向都近乎正交，是**无向随机游走**而非定向干扰。合起来是一句话：**新任务的代价，是稀释了锚点任务的步长份额，使共享表征在弱约束下漂移**，而不是把锚点任务"推反"。

这一点在我们自己的臂上也能看到，但要读得小心（同为 16×H100、GBS16、lr 5e-5）：

| 模型 | 任务数 | 相对基座的变化 | Seed-TTS EN | Seed-TTS ZH | ASR 合并 |
|---|---:|---|---:|---:|---:|
| 阶段一基座 | 2 | 基线（Emilia ASR/TTS 1:1 + WenetSpeech） | **1.864 / 0.617** | **1.033 / 0.694** | 4.51% |
| 本模型 300k | 5 | 新增 bench ASR；TTS 累计曝光 1.63→1.9 ep；主干多担三个目标 | 2.089 / 0.599 | 1.146 / 0.690 | **3.88%** |

这一组对比同时改了三件事（任务数、ASR 数据、TTS 曝光），因此不能做单一归因，必须拆开读：

- **ASR 的 4.51% → 3.88% 来自数据，不来自任务数。** 阶段二新增了 AISHELL 与 LibriSpeech 两个 bench ASR 训练集（各约 2.5 个 epoch），这是唯一能解释这一降幅的变量；把任务数从 2 改成 5 本身并不提供任何 ASR 相关的学习信号。
- **TTS 的约 0.23pp WER / 0.11pp CER 才是"多任务"的代价。** 阶段二的 TTS 累计曝光约 1.9 / 1.7 epoch，比阶段一的 1.632 / 1.457 更多——数据没有变少，共享主干却要同时承担另外三个目标，成绩因此下滑。

需要强调的是，多任务的代价**不只是收敛变慢，也压低了可达上限**——TTS 上最明显。2 任务的基座在 Seed-TTS 上到 EN 1.864 / ZH 1.033；5 任务模型在其之上再训 300k，只到 2.089 / 1.146，且尾部（250k → 300k）的下降斜率已经明显放缓。若只是"每一步学得少一点"，延长时间应当能追平；但曲线整体上移、尾部变平，提示可达精度本身被共享容量限制住了。严格确认这一点需要把 5 任务臂训到完全收敛，本文没有做到，此处按观测规律记录。

换句话说：**数据决定一项能力能达到的高度，任务数决定这些能力要在同一组权重上分摊多少余量**。两条判断在本章里是并列的，不能互相借用——把它读成"加了任务所以 ASR 变好"就正好反了。

### 9.5 观察四：失败形态是"任务混淆"，而不是"听不清"

如果容量不足是主要瓶颈，错误应该表现为声学识别错误；但实际观察到的典型失败是**任务身份丢失**：

- 在 CE 权重被压到 0.0005 的早期臂上，中文 ASR 的合并错误率从 13.44% 暴涨到 **519.73%**，其中**转写正确率 0.0%，90.4% 的输出是 caption 式的描述文本**——模型仍然能听懂，但它回答了另一个任务；
- 把任务身份从自然语言指令换成专属特殊 token 的实验没有改善混淆（中文出现 9.1% 的中→英 caption 混淆、runaway 9.7%），反而让 TTS 退化（EN WER +0.52pp、ZH CER +0.42pp）；
- 关闭 caption/QA 的 CE 后，模型不是"不会说话"，而是 caption 退化为转写、QA 输出约等于 0——它保留了能力，丢失的是"什么时候该用哪项能力"。

配合 9.2 的 +0.99 余弦，可以得到一个一致的解释：**五项能力共享同一套表征，模型需要额外学的是"当前该走哪条分支"**。任务的困难主要不在声学或生成，而在路由——而路由完全由数据（task / instr 标记、配比、CE 权重）塑造。

### 9.6 综合：任务数如何转化为难度

把上面四条并起来，任务数 N 增加对训练的伤害可以分解为三项，前三项是乘性的，最后一项是加性的：

| 机制 | 形式 | 证据 |
|---|---|---|
| ① 每任务有效步长被稀释 | 乘性，~N⁻¹ 量级；CE=0.1 臂 75×，CE=1.0 臂英文 0.6–0.8、中文 4–17× | 9.3 |
| ② 锚点任务份额下降，共享权重无向漂移 | 加性代价；stop 梯度 50×↓、漂移 9%/100k | 9.4 |
| ③ 任务混淆概率上升 | 路由错误压过能力缺失 | 9.5 |

由此得到三条设计原则，也正是本报告配方选择的依据：

1. **优先调步长，不要先做梯度手术。** 冲突只占 1%–10%，逐任务步长缩放（CE 权重、配比、token 计数方式）才是主旋钮。
2. **给每个任务一个"存在性"梯度。** 小任务的曝光可以很低（caption/QA 各 2.5%），但 CE 必须为 1.0，否则它连"存在"都学不到——这正是 CE=1.0 与 CE=0 之间的悬崖（§8.3）。
3. **扩任务时要显式保住锚点。** 增加任务时，若不同时保住生成侧的份额，TTS 会被拖走；本模型把 TTS : VD 定在 2 : 1、理解 : 生成 定在 1 : 3，就是在"理解要够"和"锚点不能弱"之间取平衡。

### 9.7 小结

对评审可以只用三句话：

1. **模型主要在做任务区分，而不是在学习五项独立能力**——五项能力共享同一表征（QA 与 ASR 的梯度余弦 +0.99），失败形态是任务混淆而非能力缺失，任务间的差异由数据与路由决定；方向性对抗只占 1%–10%，不构成主要矛盾。
2. **多任务的真实成本是"有效学习率"**——理解侧被压制约 75 倍（CE=0.1 臂），其中 3× 来自配比、10× 来自 CE 权重、2.5× 来自 token 计数；把 CE 提到 1.0 后英文实测降到 0.6–0.8，中文仍留 4–17× 缺口。
3. **任务越多越难，难在共享主干的相对步长被摊薄、锚点变弱，而不是任务之间互相对抗**——新任务挤占后，stop 信号塌陷（50×↓）、共享权重以 9%/100k 的速度无向漂移，TTS 指标随之下滑；而单项能力的提升仍要回到数据本身（ASR 4.51% → 3.88% 来自新增的 bench ASR 数据）。恢复的办法是补步长份额与数据，不是消除冲突。

## 10. 使用说明

### 9.1 支持的输入输出

| 用途 | 输入 | 输出 | 关键参数 |
|---|---|---|---|
| ASR | 音频 | 文本转写 | `task=asr; lang=en/zh` |
| Caption | 音频 | 声学／风格／内容描述 | `instr=caption` |
| QA | 音频 + 问题文本 | 答案（闭集／开放词表） | `instr=qa` |
| TTS | 文本 | 音频（AudioVAE 解码，48 kHz） | `instr=synthesize` |
| 音色设计 | 文本 + 音色／风格描述 | 音频（AudioVAE 解码，48 kHz） | `instr=control` |

### 9.2 推理配置

- **加载形态必须匹配**：checkpoint 为 `FSQ 512/9 + RSLM 8L + Qwen tower full`。不能混用 `--no-residual-lm`、冻结 tower 或 noFSQ 的推理参数，否则输出会异常但不一定报错。
- **TTS / VD 主评测口径**：10 steps，CFG 2.0，continuation 模式，max 300 audio tokens。
- **ASR 主评测口径**：greedy，batch 32，无 LM、无 beam search。
- **指令开关**：`--enable-asr-instruction` 必须开启，否则 Caption / QA 会静默退化为 ASR。

### 9.3 已知失败模式

- **长音频 runaway**：LibriSpeech test-other 中出现 1 例重复生成未终止（占比 < 0.04%），建议部署侧设置最大 token 与重复惩罚兜底。
- **中文属性问答偏弱**：ZH exact 13.1%，在情绪、人物刻画、场景维度上尤其明显（见附录 B）。
- **英文音色设计 APS 偏弱**：APS 61.8，对"用自然语言精确指定音色属性"的场景需谨慎。
- **跨域描述能力未知**：Caption 仅在域内验证，开放域（噪声、远场、多说话人）表现未测。

### 9.4 安全、许可与合规

本模型具备 TTS、音色设计与音色克隆相关数据训练而来的能力，属于**双用途**技术。发布与使用应至少覆盖以下事项：

- **训练数据许可**：需对 Emilia、LibriSpeech、AISHELL、WenetSpeech、ParaSpeechCaps、CapSpeech 等逐项复核再分发与商用条款；Emilia 等数据集存在非商用限制的可能，若下游用于商业场景须单独确认。
- **音色克隆滥用**：不应提供或鼓励用于冒充真实人物的音色库；建议在服务侧加入授权声明、输出水印与审计日志。
- **模型许可**：以发布仓库中的 LICENSE 为准（本报告不构成许可声明）。
- **适用边界**：不适用于司法取证、身份认证、医疗诊断等高风险决策场景。

---

## 11. 局限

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

## 12. 后续工作

按优先级排序：

1. **修英文 APS** — 在不牺牲中文 ITE 与 TTS 的前提下，针对 APS 增加／调整 VD 数据或损失项。这是当前唯一明显的单任务短板。
2. **补跨域 Caption / QA 评测** — 避免同域数字高估真实能力；同时扩大 layer C 的样本量。
3. **人类评测** — 补 MOS、自然度与音色相似度的主观指标，覆盖 WavLM SIM 之外。
4. **FSQ 归一化收尾** — 若要保留该分支，补评 QA / Caption / ITE；否则作为负结果归档并在文档中标注。
5. **推理与部署优化** — 评估蒸馏版 VAE 对 TTS / VD 质量的影响，并给出实时性预算。
6. **数据消融** — 在本配方上单独调整 Caption / VD 权重，确认 Caption 19.5 是否仍有提升空间。

---

## 13. 复现与发布状态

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

## 参考文献

[1] Borsos et al. AudioLM: a Language Modeling Approach to Audio Generation. arXiv:2209.03143, 2022.

[2] Zhang et al. SpeechGPT: Empowering Large Language Models with Intrinsic Cross-Modal Conversational Abilities. arXiv:2305.11000, 2023.

[3] Rubenstein et al. AudioPaLM: A Large Language Model That Can Speak and Listen. arXiv:2306.12925, 2023.

[4] Défossez et al. Moshi: a Speech-Text Foundation Model for Real-Time Dialogue. arXiv:2410.00037, 2024.

[5] Chu et al. Qwen2-Audio Technical Report. arXiv:2407.10759, 2024.

[6] Xu et al. Qwen2.5-Omni Technical Report. arXiv:2503.20215, 2025.

[7] Xu et al. Qwen3-Omni Technical Report. arXiv:2509.17765, 2025.

[8] Zeghidour et al. SoundStream: An End-to-End Neural Audio Codec. arXiv:2107.03312, 2021.

[9] Défossez et al. High Fidelity Neural Audio Compression. arXiv:2210.13438, 2022.

[10] Kumar et al. High-Fidelity Audio Compression with Improved RVQGAN. arXiv:2306.06546, 2023.

[11] Mentzer et al. Finite Scalar Quantization: VQ-VAE Made Simple. arXiv:2309.15505, 2023.

[12] Du et al. CosyVoice: A Scalable Multilingual Zero-shot Text-to-Speech Synthesizer based on Supervised Semantic Tokens. arXiv:2407.05407, 2024.

[13] Wang et al. Neural Codec Language Models are Zero-Shot Text to Speech Synthesizers. arXiv:2301.02111, 2023.

[14] Anastassiou et al. Seed-TTS: A Family of High-Quality Versatile Speech Generation Models. arXiv:2406.02430, 2024.

[15] Chen et al. F5-TTS: A Fairytaler that Fakes Fluent and Faithful Speech with Flow Matching. arXiv:2410.06885, 2024.

[16] Lipman et al. Flow Matching for Generative Modeling. arXiv:2210.02747, 2022.

[17] Zhou et al. VoxCPM: Tokenizer-Free TTS for Context-Aware Speech Generation and True-to-Life Voice Cloning. arXiv:2509.24650, 2025.

[18] Yang et al. InstructTTS: Modelling Expressive TTS in Discrete Latent Space with Natural Language Style Prompt. arXiv:2301.13662, 2023.

[19] Diwan et al. Scaling Rich Style-Prompted Text-to-Speech Datasets (ParaSpeechCaps). arXiv:2503.04713, 2025.

[20] Wang et al. CapSpeech: Enabling Downstream Applications in Style-Captioned Text-to-Speech. arXiv:2506.02863, 2025.

[21] Huang et al. InstructTTSEval: Benchmarking Complex Natural-Language Instruction Following in Text-to-Speech Systems. arXiv:2506.16381, 2025.

[22] Baevski et al. wav2vec 2.0: A Framework for Self-Supervised Learning of Speech Representations. arXiv:2006.11477, 2020.

[23] Radford et al. Robust Speech Recognition via Large-Scale Weak Supervision. arXiv:2212.04356, 2022.

[24] Gulati et al. Conformer: Convolution-augmented Transformer for Speech Recognition. arXiv:2005.08100, 2020.

[25] He et al. Emilia: An Extensive, Multilingual, and Diverse Speech Dataset for Large-Scale Speech Generation. arXiv:2407.05361, 2024.

[26] Yang et al. AIR-Bench: Benchmarking Large Audio-Language Models via Generative Comprehension. arXiv:2402.07729, 2024.

[27] Bu et al. AISHELL-1: An Open-Source Mandarin Speech Corpus and a Speech Recognition Baseline. arXiv:1709.05522, 2017.

[28] Panayotov et al. LibriSpeech: An ASR Corpus Based on Public Domain Audio Books. ICASSP, 2015.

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

**VoxCPM-Unify-3B = VoxCPM-1b + FSQ 512/9 + RSLM 8L + Qwen3-Omni tower 全量微调；从 200k 基座续训 300k，fullmix 51 条 / 总权重 120，CE=1.0；ASR 3.88%、Seed-TTS EN 2.089/0.599、ZH 1.146/0.690、QA 39.9/64.7、Caption 19.5/12.5、ITE 69.5/76.6，是当前五任务最均衡的版本。关键结论只有一句：保留 CE=1.0，不要回退到 noFSQ/frozen tower 或 CE=0。**
