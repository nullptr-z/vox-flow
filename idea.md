实施计划：本地 STT → 人工润色 → 克隆 TTS
目标
搭建一条完全本地、无环节付费的语音处理管线：语音转文本 → 用户在软件内手动确认/润色 → 文本转语音（支持声音克隆）。

技术选型（推荐组合）
环节 选型 理由
STT faster-whisper（直接集成）或 Locivox（CLI 验证） 你已验证 Whisper Medium 效果不错；faster-whisper 是 whisper.cpp 的高效 Python 封装，MIT 许可，CPU/GPU 均可
中间加工 你自己的软件逻辑 不依赖任何付费服务，完全可控
TTS + 克隆 Mizuoto（HTTP API 聚合）或 loudkit（SDK 嵌入） 两者均 Apache-2.0，无使用费；Mizuoto 聚合 Qwen3-TTS/CosyVoice 等克隆引擎，loudkit 更轻量
阶段一：验证管线（1–2 天）
安装 faster-whisper，加载 medium 模型，用一段中英混合录音测试转写，确认输出为中文原文而非翻译英文（显式设 language="zh"）。

部署 Mizuoto（Docker 或本地 Python），用一段参考音频测试 Qwen3-TTS 或 CosyVoice 的零样本克隆，确认中文合成质量。

手动把 STT 输出粘到 TTS 输入，跑通“语音 → 文本 → 克隆语音”的端到端流程。

阶段二：集成到你的软件（3–5 天）
在你的软件中封装 STT 调用：输入音频文件/流，返回文本，展示在可编辑文本框中。

用户编辑确认后，调用 Mizuoto 的 /v1/audio/speech（或 loudkit SDK），传入文本 + 参考音频/声音 profile，拿回合成音频并播放/保存。

阶段三：优化与备选（按需）
若 Mizuoto 部署偏重，换 loudkit 做轻量嵌入（注意确认中文支持）。

若 STT 延迟敏感，考虑 Sherpa-ONNX 或 Silero 做低延迟替代。

若想参考完整工作流，研究 Pandrator 的“转写 → 审核 →TTS”界面组织方式，但不必直接采用其有声书导向的交互。

风险与注意
许可：Qwen3-TTS、CosyVoice、loudkit、Mizuoto 均为 Apache-2.0，商用友好；F5-TTS 权重为非商用，避免用于商业分发。

项目成熟度：Mizuoto、loudkit 相对年轻，锁定版本并保留切换引擎的接口抽象。

交付物
一个可运行的本地 STT 模块（faster-whisper + medium）。

一个可调用的本地 TTS 克隆服务或 SDK 集成。

中间的可编辑文本确认界面（你软件的一部分）。
