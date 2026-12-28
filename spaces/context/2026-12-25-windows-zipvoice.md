# 2026-12-25 Windows 排查与 ZipVoice

## 2026-12-25 Windows 按住说话性能与崩溃排查（进行中）

现象（Windows 9800X3D 16 线程 + RX 7900 XT）：

- v0.1.3 按住说话 CPU 60%+ 且软件崩溃
- 之后版本不崩了，但 2s 音频转写固定 ~92–95s（与音频时长无关）

诊断与改动（v0.1.4 → v0.1.10，均已提交推送、标签触发 CI）：

- `src/diag.rs`：日志写 `%APPDATA%\com.voxflow.desktop\voxflow.log`（panic hook + 录音/加载/转写/结果 token 数），靠用户贴日志排查
- v0.1.4：BeamSearch(5) → Greedy(best_of=1)；线程 clamp 2..4；CI 构建 whisper.cpp 固定 AVX2 基线（env `GGML_NATIVE=OFF GGML_AVX2=ON GGML_AVX512* = OFF`，且每次删 `target/.../build/whisper-rs-sys*` 强制重建）。崩溃消失
- v0.1.5：日志打印 whisper 版本 + `print_system_info()` + 模型加载耗时。实测 `AVX2=1 FMA=1 F16C=1 BMI2=1`，model load 0.56s，95s 全在 `state.full()`，`segments=1 tokens=8 chars=8` → 输出正常，瓶颈在 encoder（whisper 固定编码 30s 窗口，与音频长度无关）
- v0.1.6：Windows whisper-rs 启用 `openmp` feature（ggml 非 OpenMP 线程池在 MSVC 下 `ggml_thread_cpu_relax()` 因 `__x86_64__` 不匹配 `_M_X64` 为空实现，自旋争用）；实测 `OPENMP=1` 但仍 92s，非主因
- v0.1.7：`stt.rs` 按音频时长裁剪 `audio_ctx`（`((ceil(duration*50)+64)` clamp 64..1500，向上取 32 倍数，等同 whisper.cpp `--audio-context`）；线程改为 `(logical/2).clamp(2,8)`（8 线程）
- v0.1.8：Windows whisper-rs 启用 `vulkan` feature（RX 7900 XT 走 Vulkan，无 GPU 自动回退 CPU）。CI 失败：runner 无 Vulkan SDK
- v0.1.9：CI 增加 Chocolatey 安装 `vulkan-sdk`（已成功定位 SDK）；构建 whisper-rs-sys 失败：伪造 `vulkan-shaders-gen` ExternalProject 的 `try_compile` 报 `cl.exe fatal error C1083: Cannot open compiler generated file: ''` → 诊断为 260 字符 MAX_PATH（嵌套构建目录路径过长）
- v0.1.10（当前 HEAD，`26c4a1c`）：CI job 级 `CARGO_TARGET_DIR: D:\t` 缩短路径，同步更新缓存清理、artifact 上传与 release 上传路径。**CI 构建状态：进行中（2026-12-24T18:51Z 开始），未验证**

其他改动（v0.1.3 之后的 UI）：

- 主界面新增可见「发送」按钮（强制输出到所选麦克风设备），底部新增 `#outputInfo` 显示输出麦克风名；发送 = 强制输出到所选设备，朗读 = 受「输出到麦克风」开关控制
- CI workflow 已改为只在 `v*` 标签和 `workflow_dispatch` 触发（推送 main 不再跑）

待验证/下一步：

1. 等 v0.1.10 CI 结果；若仍失败看 Build 步骤末尾 MSVC/CMake 报错（路径长度可能仍逼近 260，或 Vulkan 编译/sdk 版本问题）
2. 安装成功后看日志 `whisper ... | ... OPENMP = 1 ...` 是否出现 `GPU` 相关项，以及 `transcribe start ... threads=8/16 audio_ctx=...` 的 `transcribe done` 耗时
3. 若 Vulkan 选中了 9800X3D 核显（`gpu_device` 默认 0）需考虑设备选择；若 Vulkan 路线不稳定可退回纯 CPU 的 v0.1.7 方案，或提供 small/base 模型降低计算量
4. 本机是 Linux 开发机：不下载模型、不跑构建，一切靠 GitHub Actions（Windows）+ 用户机器实测日志
## 2026-12-25 ZipVoice 零样本克隆接入 + 调优修复

### 已完成（工作区改动尚未提交）

- 克隆从 OpenVoice（系统 TTS + 音色转换）改为 **ZipVoice ONNX 零样本 TTS**（纯 Rust + ort）：
  - 新增 `src/zipvoice.rs`：中英词典分词、参考音频 24kHz log-mel（knf/librosa 风格）、文本编码器、4 步 flow-matching 解码、Vocos 声码器 + ISTFT；与 sherpa-onnx 参考实现逐帧对比验证
  - 模型文件：`encoder.int8.onnx` / `decoder.int8.onnx` / `vocos_24khz.onnx` / `tokens.txt` / `lexicon.txt` / `lexicon-en-us.txt`，下载约 170MB（`models.rs` 移除 OpenVoice，增加 ZipVoice 打包下载 + SHA256 + tar 解压）
  - 音色档案 `voices/<id>.json` + `voices/<id>.wav`（24kHz 参考音频 + Whisper 识别参考文本）；旧 OpenVoice 档案显示「旧版·需重新录入」
  - `audio_cmds.rs` 中 `clone:<id>` 直接由 ZipVoice 合成 24kHz 语音
  - 数字读法归一化已移除（保留原文数字和英文）；词典无阿拉伯数字词条，改为分词时逐位映射到 `零…九` / `zero…nine`（全角数字也支持）
  - 语速：`zipvoice_speed` 设置（滑块 0.80–1.10，默认 0.92）。注意 encoder 输出总帧数 = `prompt_frames * (prompt_tokens + target_tokens) / prompt_tokens / encoder_speed`，再丢弃 prompt 帧直接传 speed 会被非线性拉长（0.8 → 约 3 倍），已加 `compensated_speed()` 做补偿，使目标帧数按 `base_frames / speed` 线性缩放
  - 克隆相似度：`zipvoice_guidance`（CFG，滑块 1.00–2.00，默认 1.0），传给 decoder `guidance_scale`
  - 录入流程：单文件/语料合并录入前先 `preview_reference_text` 识别参考文本并弹窗（`refTextModal`）校对再录入；已录入音色在「我的音色管理」可「编辑文本」；`clone::trim_silence()` 自动裁掉首尾静音（20ms RMS、3% 峰值阈值、80ms buffer），保存裁剪后的 WAV
  - README、index.html、core.js、settings.js、app.js、settings.css 文案/控件同步更新
- 已知现有档案问题（测试机上）：`v1798170285940` 的 Whisper 参考文本把「什么/怎么」识别成「什幺/怎幺」，且 13.6s 较长；`v1798169624186` 参考文本错字多（规节/托笔/清台），都会影响克隆相似度，建议修正文本或重新录 5–8s 干净片段
- 打包：`cd desktop && npx tauri build` 成功，产物 `desktop/src-tauri/target/release/bundle/macos/vox-flow.app`（59.5MiB）、`.../bundle/dmg/vox-flow_0.1.12_aarch64.dmg`（20.3MiB）
- Git 状态：本地 `main` 已快进到 `origin/main`（`733de40`，合并了另一台电脑 25 个提交：Windows WASAPI 收录、Vulkan whisper、下载停滞检测、diag 日志等），ZipVoice 全套改动在工作区未提交；冲突已解决（README/Cargo.lock/index.html）；测试 `cargo check --tests` 通过，`cargo test zipvoice_synthesize_local` 端到端通过

### 质量现状与结论

- 当前 ZipVoice `distill-int8` 模型音质/克隆相似度不如 Piper 预置声音（Piper 是干净数据训练的完整 TTS，ZipVoice 是蒸馏 int8 零样本克隆），用户反馈「感觉不如 piper voices」
- 已确认解码/声码器实现与 sherpa-onnx 一致（Python onnxruntime 参考实现逐阶段对比：mel 最大误差 4e-4、帧数一致），剩余差距主要来自模型本身 + 参考音频/文本质量
- 系统输出收录在 macOS 用 CoreAudio Process Tap，Windows 用 WASAPI loopback

### 下一步计划：评估 / 接入 Qwen3-TTS（目标 Windows 为主）

背景：用户考虑放弃 Piper，改用 Qwen3-TTS；开发机 macOS/Linux，**最终软件主要在 Windows 使用**（测试机有 RX 7900 XT，但普通用户可能只有核显/CPU）。

选型建议：

- 后端选 **Qwen3-TTS GGUF（llama.cpp / qwen3-tts.cpp 系）+ Vulkan**：Windows（AMD/NVIDIA/Intel）与 Linux 通用，和 whisper 已有的 Windows Vulkan 方案一致；macOS 开发机用 Metal/CPU 回退；参考音频编码/speaker encoder 小模型用现有 `ort` CPU 跑一次即可
- 避免绑定 CUDA/ROCm 或仅 macOS 的 Candle/crane；ONNX+DirectML 自回归小算子开销大，不是首选
- 模型：Qwen3-TTS 0.6B / 1.7B（Apache-2.0，24kHz，12Hz AR Talker + Code Predictor + RVQ codec）。**只有 Base 模型支持零样本克隆**（参考音频+参考文本 ICL；仅 speaker embedding 效果偏「音色相似但韵律不像」）；CustomVoice 是预置音色+风格指令（可考虑替代 Piper 预置语音）
- 性能参考：1.7B GGUF 量化 + Vulkan/ROCm 在 7900 XT 上预计 RTF 0.1–0.3（参考 RTX 2080 Ti RTF≈0.21）；CPU 上 RTF≈1.0–1.3，普通办公本会卡
- 产品策略：**先保留 Piper 作为轻量默认/兜底**（几十 MB、纯 CPU 实时），Qwen3-TTS 作为可选高音质/克隆模型按需下载（1–2.5GB），Windows 检测到可用 Vulkan 设备时推荐下载；验证后再决定是否彻底移除 Piper

待执行步骤：

1. 对比 `HaujetZhao/Qwen3-TTS-GGUF`、`qwen3-tts.cpp`、`crane` 等实现，确认 **Base 模型的参考音频+参考文本克隆**是否真正可用、是否支持 Vulkan；注意 sherpa-onnx 官方尚无 Qwen3-TTS 支持（有第三方 fork 未接完 Generate）
2. 在 macOS 上搭独立原型（Metal/CPU）：加载 1.7B Base（或先 0.6B），录入参考音频，验证克隆效果
3. 用现有 Windows CI/测试机（7900 XT Vulkan）测 RTF、显存、首包延迟
4. 效果/速度达标后再接入 Tauri：新增模型下载项（SHA256）、`synthesize` 增加 `qwen3:*` 路径、克隆切换到 Qwen3-TTS Base，Piper 保留为可选轻量语音

其他待办：

- 提交当前 ZipVoice 改动前检查工作区 diff；现有两个旧参考档案建议更新参考文本/重新录入
- 可考虑在 `spaces/context.md` 之外把音频试听主观评估记录补上（当前只有 Whisper 回环验证）
