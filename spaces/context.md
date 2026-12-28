# VoxFlow 项目上下文索引

这里只保留入口和当前共识；详细历史、实现记录与验证结果按主题放在 `spaces/context/`。

## 当前工程约束

- 评测数据可以包含魔兽名词，但正式代码不能针对某个词特判；热词、补充词库等数据不硬编码进 Rust/Python 业务代码，按可下载数据处理。
- `spaces/eval/wow_extra.tsv` 目前是评测数据，不直接作为正式下载地址；发布前需要用户确认外部发布。
- 纠错目标不是总体准确率 100%，而是错误类型可控：C 档尽量全部拦住，A 档漏修可接受，净退化必须为 0。
- 当前自动评测只覆盖文本后处理，不覆盖 Whisper/SenseVoice 的语音识别准确率。

## 评测与发布门禁

- [评测标准与发布门禁](context/eval-standard.md)
- [评测脚本](eval/run_eval.py)，数据为 [eval.jsonl](eval/eval.jsonl)
- 当前结果与历史问题见 [评测扩容、热词保护与模型纠错现状](context/2026-12-28-eval-correction.md)
- 当前进度：代码、67 项测试、最终 800 条门禁和 16 组合矩阵均已完成；正在做提交前收尾。`release.sh` 会推送并触发公开 GitHub Release，运行前需单独确认；本地打包为 `cd desktop && npm run build`。

## 主题记录

- [2026-12-24 基础环境、桌面端与语音克隆](context/2026-12-24-foundation.md)
- [2026-12-25 Windows 排查与 ZipVoice](context/2026-12-25-windows-zipvoice.md)
- [2026-12-25 Qwen3-TTS 评估与接入](context/2026-12-25-qwen3-tts.md)
- [2026-12-25 热词策略与 Whisper 模型选择](context/2026-12-25-hotwords-whisper.md)
- [2026-12-28 手机麦克风与 SenseVoice](context/2026-12-28-mobile-sensevoice.md)
- [2026-12-28 句子级同音纠错](context/2026-12-28-zh-lm.md)
- [2026-12-28 评测扩容、热词保护与模型纠错现状](context/2026-12-28-eval-correction.md)
- [2026-12-28 补充词库下载分发设计](context/2026-12-28-hotword-distribution.md)

## 相关设计文档

- [场景自适应 ASR 方向](scene-adaptive-asr-direction.md)
- [STT 管线 DAG](stt-pipeline-dag.md)
- [整句级同音纠错设计](整句级.md)
