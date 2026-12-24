记录这个项目的阶段性总结

## 2026-12-24 环境准备

机器：Apple M1 / 8GB / macOS 14.4，磁盘清理后约 70GB 可用。

已完成：

- Python 环境：`.venv`（uv，Python 3.11.7），依赖见 `pyproject.toml`
- STT：faster-whisper 1.2.1，medium 模型已下载到 `models/faster-whisper-medium`（SHA256 已校验）
  - 加载方式：`WhisperModel("models/faster-whisper-medium", device="cpu", compute_type="int8")`
  - CTranslate2 提示有实验性 `device="mps"` 后端，可选，默认先用 cpu int8
  - 验证：模型 2.6s 加载完成，转写可运行（真实中文录音效果待测）
- TTS：mizuoto 0.2.39（torch 2.16.0 MPS），`mizuoto doctor` 通过
  - 可用引擎：CosyVoice / Qwen3-TTS / VoxCPM / GPT-SoVITS / OmniVoice / F5-TTS
  - TTS 模型权重暂未下载（用户决定之后再说）；webui：`mizuoto webui`（127.0.0.1:7869）
- 音频工具：ffmpeg 9.0（imageio-ffmpeg 自带静态二进制，已软链到 `.venv/bin/ffmpeg` 和 `~/.local/bin/ffmpeg`；brew 源码编译太慢已放弃）

网络注意：

- huggingface.co 直连不通；本地 socks5 代理 `127.0.0.1:7890` 可用（curl 用 `--proxy socks5h://127.0.0.1:7890`）
- hf-mirror.com / modelscope.cn 可直连但单连接慢，大文件可分段并行下载
- huggingface_hub 走 hf-mirror 曾触发限流，最终模型是从 hf-mirror + modelscope 分段拼的

与 idea.md 不一致之处：

- Mizuoto 本体许可证是 GPL-3.0-only，不是 Apache-2.0（其内部引擎如 Qwen3-TTS/CosyVoice 才是 Apache-2.0）。商用分发前需重新评估。

环境踩坑：

- 用户 shell 中 `sleep` 被覆盖（实际执行的是 `pmset displaysleepnow`），脚本里需要等待请用 `/bin/sleep`
- macOS `say` 在无头环境会挂起，不能用来生成测试音频

## 2026-12-24 最小管线跑通（先用系统 TTS，克隆后置）

- STT 验证：用 `say -v Tingting` 生成中英混合样本 `samples/test_mixed.wav`，faster-whisper medium（`language="zh"`）输出中文原文 + 英文片段，未被翻译；6.5s 音频耗时 4.5s
- 代码：`vox_flow/` 包（`stt.py` / `tts.py` / `pipeline.py` / `cli.py`），入口 `vox-flow`（已 `uv sync` 安装为 editable）
  - 流程：转写 → `$VISUAL/$EDITOR`（默认 nano）编辑确认 → `say` 合成 → ffmpeg 转 22.05kHz 单声道 wav → `afplay` 播放
  - 用法：`.venv/bin/vox-flow samples/test_mixed.wav -o output/test_tts.wav`（`--no-edit` / `--no-play` 可选）
  - TTS 抽象：`TTSEngine.synthesize(text, output_path, language=...)`，当前实现 `SystemTTS`，之后克隆引擎实现同一接口即可替换
- 回环验证：输出 wav 再转写，内容一致；`afplay` 播放正常；`say` 无头环境正常（之前误判是 `sleep` 被覆盖导致）
- 简繁体修复：Whisper 中文输出会漂移（如 TTS 回环音频输出 `哇,這什麼玩意兒`）。已加 `initial_prompt="以下是一段中文普通话语音。"` + `zhconv` 强制转 zh-cn（只加"使用简体中文"提示词会劣化识别，如 转→拽，所以用中性提示词 + 后处理）

待办：

- 用真实录音验证 STT
- 用户决定：克隆 TTS 后续再说（Qwen3-TTS 0.6B Base 2.4GB 或 CosyVoice2 0.5B 2.9GB）
- 后续接入克隆引擎实现 `TTSEngine`
- 后续把 Rust 后端的 STT 从 Python 子进程换成 whisper.cpp（产品化目标：不要 Python/ffmpeg）

## 2026-12-24 Rust + Tauri 2 桌面 UI

- 环境：已装 Xcode CLT 15.3（用户操作）；Rust 1.86 → 1.100.1（rustup 需用官方源，rsproxy 504；移除了已废弃的 rls 组件）；npm `@tauri-apps/cli` 2.13.1
- 位置：`desktop/`（`ui/` 静态前端 + `src-tauri/` Rust 后端），`tauri.conf.json` 用 `frontendDist: ../ui`、`withGlobalTauri: true`、`bundle.active: false`
- Rust 命令（`src-tauri/src/main.rs`）：`pick_audio`(rfd)、`transcribe`(spawn `.venv/bin/vox-flow --stt-only --json`，临时方案)、`synthesize`(say + ffmpeg → output/ui\_<ts>.wav → afplay)、`play_audio`、`stop_audio`、`reveal_output`、`list_voices`
- UI：三步卡片（选音频/拖拽 → 编辑文本 → 选声音合成播放），Python CLI 加了 `--json`
- 运行：`cd desktop && npm run dev`（或 `npx tauri dev`）；已编译通过并成功启动
- 注意：不要用全局 `cargo tauri`（是旧版 1.2.3，会 panic），用 `npx tauri`

## 2026-12-24 全面改为 Rust（去掉 Python），新增录音快捷键与极简后台 UI

- 已删除 Python 部分（`vox_flow/`、`pyproject.toml`、`.venv`、faster-whisper 模型），应用零 Python、零 ffmpeg
- STT：`whisper-rs` 0.16（macOS 启用 Metal，Windows CPU）+ symphonia 0.6 解码任意音频 + character_converter 繁转简；模型 `models/whisper-cpp/ggml-medium-q5_0.bin`（514MB，SHA 已校验；首次 8 线程从 hf-mirror 下载）
  - 测试：test_mixed.wav 4.1s → "今天我们来测试一下本地语音转文字管线。 It should work properly, 对吗?"（与 faster-whisper 一致）；my_voice.wav 短句 q5 略弱于 faster-whisper（"什幺玩意儿?"）
  - 已调用 `whisper_rs::install_logging_hooks` 关闭 whisper.cpp 刷屏日志
- 录音：`cpal` 0.18（默认输入设备，回调采集后降混单声道，直接传 f32 给 whisper）
- TTS：macOS `say --file-format=WAVE --data-format=LEI16@22050`（不再需要 ffmpeg）；Windows PowerShell System.Speech（stdin 传 UTF-8 文本，env 传 voice/out），播放/停止用子进程句柄管理
- 剪贴板：`arboard` 3
- 全局快捷键：`tauri-plugin-global-shortcut` 2.4，`CommandOrControl+Shift+Space` 切换录音（toggle），事件 `toggle-recording` 发给前端
- 托盘：Tauri `tray-icon` feature，菜单（显示窗口 / 开始停止录音 / 退出）；关闭窗口拦截为 hide
- UI：430x392 紧凑窗口，无大框；录音按钮 + 快捷键提示 + 文本框 + 自动复制/自动播放开关（localStorage 持久化）
- CI：`.github/workflows/build-windows.yml`（windows-latest，npm ci，rust stable，下载模型，`npx tauri build --bundles nsis`，上传 artifact）；`WHISPER_DONT_GENERATE_BINDINGS=1` 避免 Windows 缺 libclang；bundle 通过 resources 内嵌模型
- 环境：cmake 4.5.1 从 PyPI wheel 解包到 `~/.local/share/cmake`（当时 .venv 已删，binary 保留在 ~/.local/bin/cmake）；Rust 1.100.1
- 尚未验证：真实麦克风录音流程、Windows CI 实跑（需要把项目推到 GitHub，目前还不是 git 仓库）

## 2026-12-24 音色克隆：enrollment 一次提取 + 轻量推理

方案（用户选择“enrollment 时保存产出，不再安装克隆大模型”）：

- 模型：OpenVoice V2 tone-color converter 的 ONNX fp16 导出（`moonbox-dev/OpenVoiceV2-ONNX`，MIT，converter.onnx 64.3MB + ref_encoder.onnx 1.6MB，共约 66MB）
- 推理：不装 Qwen3-TTS / CosyVoice 等 0.5B–1.7B 克隆大模型；基础语音用现有系统 TTS（macOS `say` / Windows SAPI，均输出 22.05kHz 单声道），再用 converter 做音色转换
- Enrollment（一次性）：选 3–30s 清晰参考音频 → 重采样 22.05kHz → `ref_encoder.onnx` 提取 256 维音色 embedding → 存 `app_config_dir/voices/<id>.json`（约 3–4KB）；之后任意文本合成只读该档案
- Inference：文本 → 系统 TTS 生成基础 wav → 解码 22.05kHz → STFT（reflect pad 384、periodic Hann 1024、hop 256、sqrt(re²+im²+1e-6)）→ `ref_encoder` 取源 embedding + 固定种子高斯噪声 → `converter.onnx`（spec [1,513,T], noise [1,192,T], src_se/tgt_se [1,256,1]）→ wav 22.05kHz → 写入输出目录并播放
- Rust 实现：`desktop/src-tauri/src/clone.rs`（ort 2.0.0-rc.15 静态链接 ONNX Runtime、realfft 3.5、自写 Blackman-sinc 重采样，与 soxr HQ 的 embedding 余弦 ~0.9998）；主窗口右上角「录入我的声音」按钮；声音下拉框「我的音色」分组（值 `clone:<id>`）；Tauri 命令 `enroll_voice` / `list_clone_voices` / `delete_clone_voice`
- 性能（M1 CPU）：引擎加载 0.7s（缓存），enrollment 0.03s，6.5s 音频转换 1.5s（实时率 ~0.23）；fp16 比 int8 更快且更接近原模型
- Windows SAPI 输出格式改为显式 22.05kHz 16-bit mono；CI 下载并校验两个 onnx 的 SHA256，内嵌进 NSIS 安装包（+66MB）
- 许可：OpenVoice V2 / ONNX 导出均 MIT；避开了 Mizuoto 的 GPL-3.0 问题

待验证：

- 真实录音用自己声音做 enrollment 的主观听感（当前用 `samples/my_voice.wav` 验证了 embedding 数值与转换输出非静音）
- Windows CI 实际构建 & SAPI 22.05kHz 输出格式

## 2026-12-24 悬浮窗 + 按住说话 + 持续监听 + 自定义快捷键

- 设置持久化：`src-tauri/src/settings.rs`（app_config_dir/settings.json），字段 hotkey / mode(hold|continuous) / auto_copy / auto_play / output_to_mic / output_device / floating
- 全局快捷键默认改为 `Ctrl+Space`，后端区分 hotkey-down / hotkey-up 事件；前端按住说话（PTT）按下开始录音、松开停止转写；支持界面内捕获新快捷键组合（`save_settings` 重新注册，失败回滚）
- 悬浮窗：`tauri.conf.json` 新增透明无边框置顶窗口 `floating`（`ui/floating.html`），监听 `app-state` 事件显示 静默 / 录音中 / 转写中 / 播放中；可拖动、右侧按钮打开主窗口；`macOSPrivateApi: true` + tauri `macos-private-api` feature
- 播放改为 `src-tauri/src/player.rs`（cpal 输出流），可选择输出设备；「输出到麦克风」开启后转写结果自动合成并播放到所选设备（BlackHole / VB-Cable 等虚拟麦克风），可关闭
- 持续监听：`src-tauri/src/continuous.rs`，cpal 常开麦克风 + 能量 VAD（30ms 帧、120ms 起说、~840ms 静音切句、12s 上限），分句送后台线程用缓存的 WhisperContext 转写，事件 `continuous-result` 追加到主窗口并复用自动复制/播放逻辑
- 已验证：`cargo build` 通过，`cargo test stt::tests::transcribe_samples_local` 通过；真实麦克风 PTT、虚拟麦克风输出、持续监听效果尚未实测

## 2026-12-24 发送键 + 单键快捷键

- 新增设置字段 `send_hotkey`（默认为空表示未设置）；按下发送键触发 `send-hotkey` 事件，前端合成当前文本框内容并强制输出到所选麦克风设备（`synthesize` 新增 `to_mic` 参数；未选择设备时提示先在设置中选择）
- 录制键与发送键均允许无修饰键的单个按键（界面捕获移除了“需包含 Ctrl/Alt/Shift/⌘”限制，Escape 仍用于取消捕获）
- 互斥：前端捕获时与另一键比较（规范化后），后端 `save_settings` / `register_shortcuts` 用解析后的 `Shortcut` 比较，冲突时拒绝并回滚注册；两键用 `Shortcut` 缓存区分全局事件归属
- UI 设置区新增「发送键」行（更改 / ↺ 清除）

## 2026-12-24 设置界面 + 模型按需下载 + 克隆语源收录 + 代码拆分

- 设置界面：主窗口右上角齿轮打开设置弹窗（`ui/core.js` + `ui/settings.js` + `ui/app.js`，样式拆到 `style.css` / `settings.css`）；快捷键、悬浮窗、输出到麦克风/设备、模型下载、Piper 管理、克隆语源收录都移入设置；主窗口高度缩到 460，仅保留语言/声音/录音/文本/自动复制/自动播放/朗读
- 模型按需下载：
  - 新增 `src/models.rs`：统一查找运行时目录 `app_data_dir/models`、资源目录、可执行文件旁、仓库 `models/`；`list_model_files` / `download_model_files`（逐项下载、hf 与 hf-mirror 回退、`model-download` 进度事件、SHA256 校验）
  - 必需项（默认勾选）：`whisper`（ggml-medium-q5_0，约 514MB）、`openvoice`（converter+ref_encoder，约 66MB）；`piper:*` 为可选、默认不勾选，未安装时默认系统 TTS（macOS `say` / Windows SAPI）
  - `tauri.conf.json` 不再内嵌 whisper/openvoice 模型资源（仅保留 espeak-ng-data）；Windows CI 移除了模型下载步骤
  - 缺少模型时主界面提示「请先在设置中下载模型文件」，设置齿轮带红点
- 克隆语源收录：
  - 新增 `src/capture.rs`：macOS 14.2+ CoreAudio Process Tap（`CATapDescription` 全局 mono mixdown + 私有聚合设备 + IOProc），可收录当前输出设备（含耳机）播放的系统声音；通过 `dlsym` 解析 14.2 新符号，旧系统返回明确错误；非 macOS 返回不支持
  - 新增 `src/corpus.rs`：语料保存到 `app_data_dir/clone-corpus/corpus_<ms>.wav`，列出/删除/解析 WAV 时长；设置里可开始/停止收录、试听、勾选多段「合并录入所选为音色」（`clone::enroll_paths`，0.15s 静音间隔，总长 1–120s）
  - Info.plist 增加 `NSAudioCaptureUsageDescription`；所有零信号（未授权/未播放）时停止会提示权限与播放提示，不保存空文件
  - 注意：本机自动化测试中 tap 能创建并收到 48kHz 音频回调，但回调数据全 0（Swift 独立最小复现同样为 0，疑似测试进程未获 `kTCCServiceAudioCapture` 系统音频录制权限或无声输出环境），真实桌面应用首次使用时需确认系统授权弹窗
- 代码拆分（单文件尽量 <500 行）：
  - `main.rs` 1158 → ~200 行，拆出 `state.rs` / `audio_cmds.rs` / `ui_cmds.rs` / `model_cmds.rs`
  - `piper.rs` 拆成 `piper.rs`（引擎）+ `piper_store.rs`（配置/存储/下载）；测试移到 `piper_tests.rs`、`clone_tests.rs`；`resample_sinc` 移到 `resample.rs`
  - 前端拆为 `core.js` / `settings.js` / `app.js`，CSS 拆为 `style.css` / `settings.css`，均 <500 行
- ONNX 稳定性：其他 session 在 `clone.rs` / `piper.rs` 加入 `AutoDevicePolicy::PreferCPU`；压力测试 Piper 英文/CJK 合成、OpenVoice enrollment+转换均通过（重复 ONNX 推理 5 次正常），已删除调试用的 `phonemize_english_repeated` / `phonemize_then_onnx` / `onnx_only_english` 测试

## 2026-12-24 设置页改版 + 下载速率显示 + 代理端口

- 设置页改为全屏式布局（左侧分类导航「通用 / 模型与语音 / 克隆音源」+ 右侧内容区）。打开设置时主窗口从 440×460 临时放大为 900×760 并居中，关闭时恢复原尺寸与位置（由 Rust 命令 `set_settings_window` 处理，原几何信息存在 Rust 静态状态里；Esc 关闭设置；页面重载时也会自动恢复小窗）
- 下载进度：`model-download` 事件新增 `speed_bps`（250ms 采样 + 指数平滑，每 500ms 推送一次），前端显示 `百分比 · 3.2 MB/s`；Whisper/OpenVoice/Piper 预设下载均接入流式进度与速率
- 代理：设置新增 `proxy_port`（默认 `7890`，留空=直连），保存在 `settings.json`；所有 curl 下载通过 `--proxy socks5h://127.0.0.1:<port>`；后端校验端口 1–65535，前端即时提示。配置位置：设置 → 模型与语音 → 下载网络

## 2026-12-24 合成音质修复（“AI 感/电音”问题排查）

- 现象：克隆音色（我的音色）合成结果 AI 感重、像电音
- 诊断：
  - 实现与 OpenVoice V2 ONNX 官方 pipeline 一致（embedding 余弦 0.999+，输出频谱分布一致），不是数值 bug
  - OpenVoice V2 对系统 TTS（`say` Tingting）输入会明显压暗 1–6 kHz（实测 1–3 kHz 能量占比 0.8% vs 目标音色 3.8%），加上 22.05kHz HiFi-GAN 声码器重合成，产生闷/电音感
  - 播放器原来用线性插值把 22.05k 重采样到 48k，高频衰减 + 镜像失真
  - 顺带发现 Piper 中文 espeak-ng 提示 `Full dictionary is not installed for 'cmn'`，转写回环有错字（“测试以下本”）
- 已改：
  - `resample.rs` 新增 `resample_sinc_fast`（32 瓣 Blackman-sinc 查表，与 128 瓣参考误差 <0.2%），`player.rs` 播放改用该函数
  - `clone.rs`：VoiceProfile 增加 `spectrum`（参考音频 4 频段能量占比，serde default 兼容旧档案）；`finish_output` 按目标频谱用 4 段 peaking EQ 补偿（-6~+9 dB）并按 RMS 0.13 归一化（峰值 ≤0.95）
  - 旧音色档案没有 spectrum，需重新录入一次才启用频谱补偿
- 待办/可选：当前基础音色仍是系统 TTS，根本自然度受限于 OpenVoice 音色转换；要彻底去电音需换真正的神经零样本 TTS/克隆模型（CosyVoice2-0.5B / Qwen3-TTS-0.6B / sherpa-onnx ZipVoice 等）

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
