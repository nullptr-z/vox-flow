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

## 2026-12-25 Qwen3-TTS 评估 + macOS 原型跑通

### 选型结论

- 选用 **`ServeurpersoCom/qwentts.cpp`**（MIT，commit `f7e9ad5` 2026-12-14；ggml fork `9b044a1d`）
  - C++17 + GGML，支持 CPU / Metal / Vulkan（Windows 有 `buildvulkan.cmd`），Base 零样本克隆两种模式：
    - x-vector only（`--ref-spk` / `ref_spk_emb`）：只需 2048 维 speaker embedding
    - ICL（`--ref-spk` + `--ref-rvq` + `--ref-text`）：加 16 码本 RVQ codes + 参考文本
  - 提供 C ABI（`src/qwen.h`，`qt_init` / `qt_extract_voice_ref` / `qt_synthesize`，支持流式回调、取消、seed）和 `-DQWEN_SHARED=ON` 共享库；CLI 工具 `qwen-tts` / `qwen-codec` / `tts-server`
  - 预编码（`qt_extract_voice_ref` / `qwen-codec --talker`）与 `--ref-wav` 路径输出**逐字节一致**，且跳过 lazy load speaker/codec encoder（省 ~250ms，RSS 更低）
- 其他候选未选：
  - `nyosegawa/speech.cpp`（882★，预编译 + Vulkan，但 Qwen3-TTS 仅 CustomVoice，不支持克隆/VoiceDesign）
  - `predict-woo/qwen3-tts.cpp`（Metal/CUDA，模型转换需 Python，无 Vulkan）
  - `second-state/qwen3_tts_rs`（libtorch / MLX，无 Vulkan）
  - `lucasjinreal/Crane`（Candle，CUDA/Metal，无 Vulkan）
  - `HaujetZhao/Qwen3-TTS-GGUF`（Python + llama.cpp，只导出 LLM 部分，9 月后未更新）
- 模型：HF `Serveurperso/Qwen3-TTS-GGUF`（Apache-2.0，基于 Qwen3-TTS 12Hz Base）
  - `qwen-talker-1.7b-base-Q4_K_M.gguf` 1219MB sha256 `ea393ebaf2167ea23ce9fc18b093822851358a950d7075cd47ab4f6ce23e887d`
  - `qwen-tokenizer-12hz-Q8_0.gguf` 291MB sha256 `1883beeed99348fc35e23dd225e9082f93f6f8c109330a33d935baa8acdbfd94`
  - `qwen-talker-0.6b-base-Q8_0.gguf` 993MB sha256 `d54dbaf10591421fa764ed630d764efa717ae40cd959bd48c66d4eb1af226426`（对比用，0.6B 质量明显不如 1.7B）
  - 本机下载：hf-mirror 多连接分段并行（40 连接 ~1–1.5MB/s）；HF 代理仅 ~0.16MB/s；镜像单连接 0.2–0.5MB/s

### macOS M1 8GB 原型（Metal）

- 原型目录 `/tmp/qwen3_proto/`：`qwentts.cpp/build`（CLI）、`build-shared`（libqwen.dylib）、`models/`、`refs/`、`out/`、`dl.py`（分段下载+SHA256）、`sim.c`（用 ECAPA 算说话人 embedding 余弦）
- 试听样本已复制到 `output/qwen3_proto/`（`qwen17_*` = 1.7B，`qwen06_*` = 0.6B，`*_runaway/stutter` = 失败样例）
- 参考音频：`refs/corpus2_24k.wav`（13.6s 电话录音，用户本人语音，已校正参考文本）；`refs/my_voice_24k.wav`（2.74s，过短）
- 性能（Metal，预编码 ref）：
  - **1.7B Q4_K_M**：RTF 0.63–0.89（~40ms/帧），14.6s 音频合成 ~9.2s，含加载进程 ~12.8s；RSS 2.4–2.9GB；TTFA 0.2–0.5s
  - 0.6B Q8_0：RTF 0.70–1.01（~44ms/帧），RSS 1.85–2.35GB
  - 0.6B 纯 CPU（M1 8 线程）：RTF 1.79（codec decode 6.2s / 9.7s 是大头）
  - 首次 Metal 运行会编译 shader（+~25s）；同 seed 输出逐字节确定
- 录入特征大小：`.spk` 1.7B = 8192 字节（2048 f32）/ 0.6B = 4096 字节（1024 f32）；`.rvq` 16 码本 11bit 打包，2.7s = 748 字节，13.6s = 3740 字节
- 质量验证（Whisper 回环 + ECAPA 余弦）：
  - 1.7B 明显优于 0.6B：1.7B 对中英混合里的 `C++` / `GGML` / `Qwen3-TTS` 识别正确，0.6B 读糊
  - 说话人余弦（corpus2 自身参考→输出）：ICL 0.968–0.977，x-vector only 0.952–0.970；跨说话人 0.86–0.91（ECAPA 判别力有限，仅作粗指标）
  - x-vector only 的 zh 长句/短句/en/`谢谢。` 和 ICL 的 zh 长句/en 回环都正确
- **稳定性（重要）**：
  - 1.7B ICL + 过短参考（2.7s `my_voice`，参考文本仅 5 字）→ 跑飞重复「什幺什幺…」、不 EOS，跑到 2048 帧（163.8s）；同参考 x-vector only 正常
  - 1.7B ICL + 短目标文本（「你好，欢迎使用 Vox Flow。」）：seed 42 跑飞成乱语；`--temp 0.7` 口吃重复；`--greedy` 输出糊；seed 7/1 正常
  - 1.7B **x-vector only 在 seed 42/7/1 全部稳定**，极短文本「谢谢。」也正常
  - 结论：产品化默认用 x-vector only（还不需要参考文本 → 录入更简单），或 ICL 仅长文本 + 限制 max_new_tokens + 取消/回退
- Windows 测试包：新增 `.github/workflows/build-qwen3tts-test.yml`（`workflow_dispatch`，固定 qwentts/ggml commit，MSVC + Ninja + Vulkan，产出 artifact `qwen3tts-windows-vulkan`，含 `qwen-tts.exe` / `qwen-codec.exe` / dll / `qwen3tts-bench.ps1` / README）。**尚未实际跑过**；workflow 需提交并推到 `main` 才能在 Actions 触发
  - `qwen3tts-bench.ps1` 会从 hf-mirror 下载模型并校验 SHA256，用 `-RefWav` + 可选 `-RefText`（省略 = x-vector only）跑 3 条基准，输出 RESULT 行（RTF）和 `out\*.wav`

### 下一步

1. 用户试听 `output/qwen3_proto/`（重点对比 `qwen17_xvec_corpus2_*` vs `qwen17_corpus2_*`）；提交推送后在 Actions 手动运行 `Build Qwen3-TTS Windows test kit`，在 7900 XT 上测 Vulkan 设备/RTF/显存/主观听感
2. 达标后接入 Tauri：
   - 引入 qwentts.cpp + ggml fork（submodule 或 third_party；src 692KB，ggml 38MB）；用共享库（`QWEN_SHARED=ON` / DLL）避免与 whisper-rs 静态 ggml 的符号冲突；Rust 侧 `libloading` 或绑定 `qwen.h` C ABI
   - 模型下载新增 1.7B base Q4_K_M + tokenizer Q8_0（~1.5GB，SHA256）
   - 音色档案存 `.spk`（+ 可选 `.rvq`/参考文本）；`synthesize` 新增 `qwen3:<id>`；限制 max_new_tokens、支持取消；Piper 保留兜底，ZipVoice 去留待定
3. 当前工作区仍未提交：之前 ZipVoice speed/guidance/trim/refText 改动 + 本次 workflow/scripts/context（`output/` 已 gitignore）

## 2026-12-25 Qwen3-TTS 接入应用（克隆引擎切换）

- 新增克隆引擎切换：设置 → 模型与语音 → 克隆引擎，按钮组 `Qwen3-TTS`（默认）/ `ZipVoice`，保存为 `settings.clone_engine`（`"qwen3"` | `"zipvoice"`，旧设置文件缺省 = qwen3）
- Qwen3-TTS 后端：
  - `desktop/src-tauri/third_party/qwentts` 子模块（qwentts.cpp `f7e9ad5` + 嵌套 ggml `9b044a1d`）；`build.rs` 用 cmake crate 以 `QWEN_SHARED=ON` 构建共享库：macOS Metal（`GGML_METAL_EMBED_LIBRARY=ON`，`CMAKE_BUILD_RPATH=@loader_path`），Windows Vulkan（检测 `VULKAN_SDK`，无则 CPU）+ AVX2 基线；产物复制到 `target/<profile>/qwen3tts-lib` 与 `models/qwen3tts-lib`，后者作为 Tauri 资源打包（`tauri.conf.json` resources 增加 `qwen3tts-lib`）
  - `src/qwen3tts.rs`：`libloading` 动态加载 `libqwen.dylib` / `qwen.dll`（Windows 用 `LOAD_WITH_ALTERED_SEARCH_PATH` 找同目录 ggml dll），手写 `#[repr(C)]` ABI 6 绑定；`Engine::load` / `extract_voice_ref` / `synthesize`；**x-vector only 模式**（只传 `ref_spk_emb`，不传 ref_text / RVQ）；`max_new_tokens` 按文本长度裁剪（24 + 非ASCII字×6 + ASCII字母数字×2，clamp 48..1024）防跑飞；语言 `zh→chinese` / `en→english`
  - `src/clone.rs`：`qwen3_speaker_embedding()` 懒提取并缓存 `voices/<id>.spk`（2048 f32 = 8192 字节，读取时校验维度/有限性），删除音色时一并删 `.spk`/`.rvq`；已有 ZipVoice 音色档案无需重新录入即可被 Qwen3 使用
  - `src/audio_cmds.rs`：`clone:<id>` 按 `clone_engine` 分支（qwen3 → `with_qwen3_engine`；zipvoice → 原路径）；合成缓存 key 增加引擎；`state.rs` 增加 `qwen3_engine` 缓存与 `with_qwen3_engine`
  - `src/models.rs`：新增 `qwen3tts` 模型项（1.7B base Q4_K_M 1219MB + tokenizer Q8_0 291MB，SHA256 校验，hf-mirror 优先、HF 回退，下载到 `app_data_dir/models/qwen3tts`，开发可用 `models/qwen3tts` 或 `VOX_FLOW_QWEN3TTS_DIR`）；`required` 随克隆引擎变化（选 qwen3 时 zipvoice 不再 required，反之亦然），UI 切换引擎后重置模型勾选并重载列表
  - UI：index.html/settings.css/core.js/app.js/settings.js 增加引擎按钮、ZipVoice 滑杆文案注明仅 ZipVoice 使用、音色提示/管理文案按当前引擎显示；enroll 流程仍保留参考文本（ZipVoice 需要，Qwen3 不使用）
- 验证：
  - `cargo test` 22 项全过（含新增 `qwen3tts::tests::qwen3_synthesize_local`：加载 1.7B Metal 合成 3.28s 音频 / RTF 0.705）
  - 真机 App 端到端：临时启动钩子调用 `audio_cmds::synthesize`（profile `v1798176799099`，已有 ZipVoice 档案）→ 懒生成 8192 字节 `.spk`，合成 6.16s / 24kHz wav，`TEST_SYNTH OK`，RTF 0.72（钩子已移除）
  - UI 截图确认设置页显示克隆引擎按钮（Qwen3-TTS 高亮），主窗口/设置窗口切换正常
- 未验证 / 注意：
  - Windows CI（Vulkan 构建 + 资源打包 + 运行时加载 `qwen.dll`/ggml dll）需提交推送后实测
  - macOS `npx tauri build` 打包后 dylib 从 Resources 加载（签名/验证）未实测
  - Qwen3 模型 1.5GB 下载仍为单连接 curl（多镜像回退），国内镜像单连接可能较慢
  - 子模块提交：`.gitmodules`、`third_party/qwentts` gitlink、`Cargo.toml/Cargo.lock`（新增 `cmake` build 依赖与 `libloading`）需一起提交；CI `build-windows.yml` checkout 已加 `submodules: recursive`
  - 工作区仍含之前 ZipVoice 改动；本次新增/修改见 `git status`

## 2026-12-25 热词策略修正 + 3 字近音纠错（拍卖行 → 排面行）

### 问题一：开启热词后断句/标点崩坏

- 根因（日志确认）：`hotwords::resolve` 把词库前 60 字拼进 Whisper `initial_prompt`，实际内容是「魔兽世界、魔兽、正式服、怀旧服、经典旧世……」（全是资料片名），同时 `stt.rs` 开启 `carry_initial_prompt`。Whisper 的 prompt 是续写/风格提示而非热词列表，列表风格 + 每 30s 窗口覆盖前文条件，导致输出变成列表、标点/断句劣化。
- 修改：
  - **热词包只做转写后纠错**，不再注入 `initial_prompt`；
  - 仅**自定义热词**进入 prompt，预算 32 字，改为自然句式「以下是普通话语音，可能会提到 A、B 等词语。」，仍不写指令；
  - 移除 `carry_initial_prompt`，长音频恢复 whisper.cpp 默认的前文条件；短音频只影响首窗口；
  - 同步 README、index.html、settings.rs 文案和 hotwords 单测（`pack_lexicon_feeds_glossary_but_not_prompt`）。
- 这部分已提交（`7776380 热词策略优化`，随后 `4303726 Release v0.1.17`）。

### 问题二：3 字近音误听（拍卖行 → 排面行）

- 原因：`卖 mai4` 被听成 `面 mian4`，现有匹配要求去调拼音完全一致，且 `MIN_GLOSSARY_CHARS = 4` 排除了 3 字词。
- 新增通用近音规则（不硬编码词条）：
  - 词库中 **jieba 收录且词频 ≥ 10 的常见 3 字词**自动进入 relaxed 索引（如「拍卖行」freq 72）；
  - 匹配条件：len 相同，仅 1 个音节无声调拼音不同，该音节要求**声母相同 + 声调相同 + 拼音编辑距离 ≤ 2**（`mai` vs `mian` 满足），其余音节拼音相同，且**至少 1 个字完全相同**；
  - relaxed 匹配跳过本身已是 jieba 词典词的片段；包词条**不启用纯同音 3 字匹配**（防止「实验时 / 使用时 → 实验室」），只启用近音错；
  - **自定义热词**：3 字及以上支持近音匹配，3 字额外允许 1 个同音错字（如「乌妖王 → 巫妖王」），2 字仍不处理；
  - 4 字以上包词条维持原严格规则（同拼音、最多 2 字不同）。
- 代码：`correct.rs` 增加 `Glossary::new_mixed(pack_terms, custom_terms)`、`near_syllable` / `relaxed_match`、`is_common_three_char_term`（jieba `has_word` + `suggest_freq >= 10`）；`hotwords::build_set` 改用 `new_mixed`。
- 测试：`correct::tests` 9 项、`hotwords::tests` 7 项通过，覆盖 排面行→拍卖行、乌妖王→巫妖王、实验时/使用时不被误改、已知词不改写；另用 jieba 词典 + 仓库中文语料做过碰撞估算，词频 ≥10 门槛下样本误报为 0。
- 局限：只处理单音节近音（同声母同声调、编辑距离 ≤2）；多音节错、声母/声调不同、生僻 3 字专名（德鲁伊/巫妖王等不在 jieba 常见词）在词库模式下不自动纠正，需自定义热词；2 字不处理；拼音使用 pinyin crate 主读音（多音字如「行」在词条与窗口间取值一致时才匹配）。
- 状态：本次 3 字近音改动在工作区未提交（`correct.rs`、`hotwords.rs`，连同本地其他 UI/版本未提交改动）。

## 2026-12-25 Whisper 模型多选（Medium / Large v3 Turbo）

- 可选模型（`models.rs::WHISPER_MODELS`，均来自 `ggerganov/whisper.cpp`，SHA256/大小取自 HF API）：
  - `medium`：`ggml-medium-q5_0.bin` 539,212,467 字节（默认，保持原有行为）
  - `large-v3-turbo`：`ggml-large-v3-turbo-q5_0.bin` 574,041,195 字节，sha256 `394221709cd5ad1f40c46e6031ca61bce88931e6e088c188294c6d5a55ffa7e2`（可选，用户确认只加这一档，不加完整 Large v3）
- 推理层零改动：`stt.rs` 只接收模型路径，whisper-rs/whisper.cpp 对三个 ggml 通用；`state.rs` 模型缓存按路径失效（切换后首次转写自动重载）
- 改动：`settings.rs` 新增 `whisper_model`（默认 `medium`，未知值归一化为 medium）+ `settings::whisper_model(app)`；`models.rs` 列表项 id 改为 `whisper:<key>`（`download()` 仍兼容旧 `"whisper"` = medium），`find_whisper` 按所选模型查找，未安装时回退到其他已安装的 Whisper 模型（旧用户只装 medium 不受影响）；`ModelFileInfo` 增加 `active` 字段
- UI：设置 → 模型与语音 → 模型文件，两个 Whisper 模型并列（Medium 必选默认 / Large v3 Turbo 可选）；已安装非当前项显示「使用」按钮，点击写入 `whisper_model` 并刷新；当前项显示「使用中」；`required` 跟随当前所选模型（缺当前模型时设置齿轮红点 + 自动勾选）
- 验证：`cargo check --tests` 通过、`node --check` 通过；未做真机下载/切换实测（大模型实际速度待测，尤其 Windows 纯 CPU）

## 2026-12-25 Windows 录制音色/试听声音偏小

- 现象：Windows 上设置里收录系统声音创建音色（WASAPI loopback）录制结果很小，试听该录音同样很小。
- 原因：WASAPI loopback 采集的是当前渲染音量的信号（受系统音量/音量合成器里应用音量影响），低音量播放微信语音等会录出很轻的文件；试听又原样播放这个安静文件。macOS Process Tap 采到的是未衰减的流，所以只在 Windows 明显。
- 修复：新增 `src/loudness.rs::boost_quiet`（峰值低于 0.9 且非静音时线性增益到 0.9，上限约 +30 dB；已够响或静音保持不变）：
  - `model_cmds::stop_corpus_recording` 保存前增益，并写 diag 日志 `corpus capture: samples=… rate=… peak=… gain=…`；
  - `player::play_file` 解码后增益，旧的安静语料试听也变得正常响亮（`play_stream` 流式朗读不改）；
  - `clone::load_reference_clip` 裁剪静音后增益，录入的参考音频统一到正常电平，有利于克隆。
- 未在本机编译/实测（Linux 仅改代码）；已加 `loudness` 单测 3 项，待 Windows CI 构建 & 真机确认。

## 2026-12-25 设置持久化排查与加固（引擎参数微调）

- 审计：`Settings` 共 25 个字段（含 qwen3_temperature/repetition_penalty/subtalker_temperature/icl、zipvoice_speed/guidance、clone_engine、各设备/热词/开关）均在 `settings.rs` 定义并序列化到 `app_config_dir/settings.json`；前端 `renderSettings` / `patchSettings` 读写的键名与后端完全对应，无遗漏字段。
- 发现的隐患 & 修复：
  - 保存失败被吞：`save_settings` 原先只 `eprintln!`（Windows release 是 GUI 子系统，看不到）且仍返回 Ok，界面以为保存成功、实际只在内存生效，重启即丢。改为 `settings::save` 失败时写 diag 日志并返回错误，前端回滚并显示错误；快捷键注册失败时回滚磁盘设置。
  - 非原子写：`std::fs::write` 直接覆盖，写一半崩溃会留下损坏的 JSON，下次启动解析失败会静默回退全默认。改为写 `settings.json.tmp` 再 `rename` 原子替换；加载解析失败时记日志并把原文件备份为 `settings.json.corrupt`。
  - 前端保存乱序：`patchSettings` 每次发整份快照且并发 invoke 可能后发先至（旧快照覆盖新值）。改为 Promise 队列串行保存 + 版本号防止旧响应回写；`renderSettings` 异常不再阻断保存。
  - 滑杆只在 `change`（松手）时保存；改为拖动时 `input` 300ms 防抖保存 + 松手 `change` 立即保存。自定义热词 textarea 也加 500ms 防抖 `input` 保存（原先只在失焦 change 保存，直接关窗会丢）。
  - 新增 diag 日志：启动 `settings loaded: clone_engine=… qwen3=(…) zipvoice=(…)`，每次保存 `settings saved: …`，便于下次从 `voxflow.log` 直接确认。
- 状态：`settings.rs` / `ui_cmds.rs` / `core.js` / `app.js` 改动在工作区未提交（v0.1.20 已打 tag 推送，不含本次修复）；`node --check` 通过，Rust 未在本机编译。
