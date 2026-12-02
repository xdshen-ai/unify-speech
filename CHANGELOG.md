# Changelog

本项目的所有重要变更记录于此。格式参考 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/)，版本号遵循 [语义化版本](https://semver.org/lang/zh-CN/)。

## [1.0.0] — 2026-12-01

首个公开发布版本（文档）。

### 新增

- 技术报告：`docs/technical-report.md`，包含研究背景与动机、相关工作（28 篇参考文献）、模型架构、数据配比、两阶段训练课程、六检查点选择曲线、五臂消融、CE=0/1 单变量对照与评测口径披露。
- 汇报速览（给评审的浓缩版）：一张精简架构图、关键数字表、六条结论与一句话总结，两页可读完。
- 机制分析章节（§9）：补充 CE=1.0 与 CE=0.1 两条探针臂的逐层梯度比值对照（英文赤字在 CE=1.0 下基本消失，中文仍留 4–17× 缺口）。
- 机制分析章节（§9）：基于逐任务梯度分解的量化结论——方向冲突仅占更新的 1–10%、理解侧有效步长赤字约 75×、新增任务通过稀释锚点造成无向漂移。
- PDF 版本：`docs/technical-report.pdf`，由 `tools/build_pdf.py` 从 Markdown 构建（无头 Chrome 排版 + 页码叠加）。
- 模型卡片：`MODEL_CARD.md`，含用途边界、评测数据、训练数据构成与伦理考量。
- `README.md`：能力总览、结果速览、架构概要、评测偏差说明与已知限制。
- 架构图：`assets/architecture.svg` / `.png`，以 VoxCPM2 架构图为底、叠加理解路径（Qwen3-Omni audio tower + 文本头），由 `tools/build_arch.py` 生成。

### 模型

- `VoxCPM-Unified-1B` v1.0.0：300k full-task checkpoint。
- 五项能力（ASR / TTS / Caption / 属性问答 / 音色设计）由单一权重经指令路由提供。
- 评测结果：ASR 合并 3.88%；Seed-TTS EN 2.089% / 0.599，ZH 1.146% / 0.690；属性问答 EN 39.9 / 64.7，ZH 13.1 / 43.3；Caption layer C 19.5 / 12.5；InstructTTSEval 69.5 / 76.6。

### 未包含（后续发布）

- 训练脚本与数据配置。
- 推理脚本与样例输入输出。
- 模型权重（约 41 GB）与评测原始分数。
- 正式引用条目与英文版 README。

### 已知问题

- 中文属性问答在情绪、人物刻画、场景三个维度明显偏弱。
- 英文音色设计的 APS（61.8）低于 DSD / RP。
- 长音频存在极低频的解码失控，需在部署侧兜底。
