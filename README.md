# Vox Flow

本地语音处理小工具（Rust + Tauri 2），全程离线，无 Python、无 ffmpeg 依赖：

```
全局快捷键录音 → whisper.cpp 转写 → 可选自动复制到剪贴板 → 可选自动朗读播放
```

## 功能

- **按住说话**：按住快捷键（默认 `Ctrl+Space`）录音，松开后自动转写；可在「录制键」处自定义快捷键；转写过程中再次点击按钮或再按一次快捷键可取消转写；底部「收听」开关开启后改为收录电脑正在播放的声音（macOS 14.2+ / Windows，首次需允许系统音频录制权限）
- **手机麦克风**：在「设置 → 通用 → 手机麦克风」开启后，电脑会在局域网启动一个小服务（HTTPS `8765` + 证书下载 `8766`）；手机（同一 Wi-Fi）浏览器打开链接点击开始即可收音，停顿自动分句上传到电脑端转写（使用当前转写引擎），文字同时回显在手机页面并同步到电脑主窗口文本框；如果开启了「自动复制」，同步后也会写入电脑剪贴板；页面里还有「电脑监听」按钮，开启后手机采集的声音会同步从电脑的输出设备播放，方便确认收音已传到电脑。首次使用一般无需装证书（浏览器提示证书不受信任时点「继续访问」即可；若浏览器因此拦截麦克风，可在设置里打开证书地址安装并信任根证书，只需一次）。受浏览器限制，收音时需保持手机亮屏
- **发送键**：设置一个全局快捷键（支持单个按键），按下后把当前文本框内容合成并发送到所选麦克风设备；录制键与发送键都可设为单个按键，但不能相同
- **持续监听**：开启后麦克风常开，自动检测说话停顿并分段转写（按快捷键开始 / 停止）
- **悬浮窗**：桌面置顶状态条，实时显示 `录音中 / 转写中 / 播放中`（空闲时不显示文字；朗读时加宽并滚动显示正在朗读的文字），点击状态条开始 / 停止录音，拖动可移动，点击右侧箭头打开主窗口
- **输出到麦克风设备**：转写完成自动合成语音并输出到所选输出设备（如虚拟麦克风 BlackHole / VB-Cable），可用于通话中变声输出；可随时关闭
- **录音转写**：可在「设置 → 模型与语音 → 转写引擎」选择引擎：
  - **Whisper**（默认）：whisper.cpp，默认 medium（q5_0 量化，约 514MB）
  - **SenseVoice**（中文专用）：SenseVoice-Small ONNX（int8，约 228MB，纯 CPU 推理，中英粤日韩，中文识别更准、速度更快）；同样复用简体转换、中文纠错与热词纠错
  - **Paraformer-zh**（中文专用）：Paraformer ONNX（int8，约 217MB，纯 CPU 推理，支持普通话与多种方言，识别速度快）；下载时自动附带中文标点恢复模型（约 72MB），转写后自动补逗号、句号、问号，并把清晰的数字表达转成阿拉伯数字（如「十二到二十五级」→「12到25级」）；复用简体转换、中文纠错与热词纠错
  - **Qwen3-ASR**（多语言）：Qwen3-ASR 0.6B ONNX（int8，约 838MB，纯 CPU 推理，支持多语言、中文方言与中英混合）；原生输出标点，自定义热词会作为识别提示，中文数字沿用保守的规范化规则；复用简体转换、中文纠错与热词纠错
  - 中文强制简体、中英混合保留英文
- **导入音频**：点击右上角上传图标或直接把音频文件拖进窗口（wav/mp3/m4a/aiff/flac/ogg…）
- **可编辑文本**：转写结果可手动修改后再朗读
- **中文纠错与热词**：中文转写后先做确定性的同音错别字与术语修正（如「因该」→「应该」、「什幺」→「什么」），不改写整句，可在设置中关闭；还可在「模型文件」下载可选的「中文句子纠错模型」（chinese-roberta-wwm-ext int8，约 99MB，纯本地 CPU 推理），结合整句上下文修正同音字（如「公圆」→「公园」、「视屏会议」→「视频会议」、「发给经里」→「发给经理」），只做同音替换并要求词典成词与明显更高置信度，不会改写原意；可选开启「魔兽世界」或「网络梗词」热词场景：首次开启自动下载对应词包（魔兽世界约 1.6MB，来自 MIT 许可的 WoW-MS-Lexicon；网络梗词约 2.4MB，来自 `chinese-meme-dict`，作者 sky、楠，CC BY 4.0），也可在「模型文件」中按需下载。热词包只用于转写后按拼音约束生成候选，不再注入 `initial_prompt`，避免破坏断句和标点；普通网络词汇只生成严格同音候选，是否应用仍由整句上下文模型判断；自定义热词中少量词条在 Whisper 引擎下仍会以自然句式写入 `initial_prompt` 引导识别；热词场景为可多选的勾选列表，也支持填写自定义热词（每行一个或逗号分隔，最多 200 个）；实验性的「最近专名记忆」默认关闭，开启后只在本次运行内记住精确命中启用词库的专名，按最近顺序参与候选排序，不收录任意 ASR 名词，切换词库或关闭时自动清空
- **纠错流水线**：点击主窗口「纠错流水线」，可在修正后全文中直接看到每处自动修改（绿色）和待确认项（黄色），并查看原文位置、上下文、候选词来源、匹配方式和评分；点击「定位到正文」会选中主文本框里的对应字词，待确认项仍可点选候选后替换
- **我的音色（零样本语音克隆）**：点右上角「录入我的声音」选一段 3–15 秒清晰参考音频（自动裁掉首尾静音，录入前可校对参考文本；已录入的音色也可在设置里编辑参考文本）（或在设置里把多段收录的语料合并录入，建议总长 3–10 秒），**只做一次**：自动用当前转写引擎识别参考文本，并与参考音频（24kHz WAV）一起保存为音色档案（`voices/<id>.json` + `voices/<id>.wav`）；之后在声音下拉框「我的音色」里直接选用，任意文字都用该参考音色直接合成，无需再次克隆
  - 克隆引擎可在「设置 → 模型与语音 → 克隆引擎」切换：
    - **Qwen3-TTS（默认，高音质）**：1.7B Base Q4_K_M（GGML，约 1.5GB，Windows 走 Vulkan、macOS 走 Metal、无 GPU 自动回退 CPU）。使用 x-vector only 模式：录入时从参考音频提取 2048 维说话人向量缓存为 `voices/<id>.spk`，合成时不依赖参考文本，短参考/短句更稳定
    - **ZipVoice（轻量）**：ONNX（encoder + decoder + Vocos 声码器 + 中英词典，约 170MB，纯 CPU），直接把目标文字合成为参考音色的语音
  - 旧版 OpenVoice 音色档案不含参考音频，无法迁移，会标注「旧版·需重新录入」，重新录入一次即可
- **开关**：`自动复制`、`自动播放`、`输出到麦克风`、`悬浮窗`，设置持久化到应用配置目录
- **设置界面**（右上角齿轮）：快捷键、悬浮窗、输出到麦克风、模型文件下载、可选 Piper 语音模型、克隆音源收录统一收纳在设置中，主界面保持简洁
- **模型按需下载**：安装包不再内置模型文件。首次使用请在「设置 → 模型文件」中一键下载，默认勾选必需项（当前转写引擎模型：Whisper 或 SenseVoice，+ 当前克隆引擎对应的模型：Qwen3-TTS 约 1.5GB 或 ZipVoice 约 170MB）；Piper TTS 为可选项，不安装时默认使用系统语音（macOS `say` / Windows SAPI）
- **克隆音源收录**：从当前输出设备（包括耳机）收录系统正在播放的声音（macOS 14.2+，首次需允许「录制系统音频」权限；Windows 使用 WASAPI loopback 无需额外授权），用于保存微信语音等无法导出的语音作为音色克隆语料；可试听、删除、勾选多段并合并录入为一个音色
- **后台常驻**：关闭窗口只隐藏到托盘，托盘菜单可显示窗口 / 触发录音 / 退出

> 使用「输出到麦克风设备」前需先安装虚拟音频设备（macOS：BlackHole；Windows：VB-Cable），并在设置里选择该设备；否则会从系统默认扬声器播放。

## 目录

```
desktop/
├── ui/                    # 静态前端（HTML/CSS/JS，无构建步骤）
│   ├── index.html / core.js / settings.js / app.js      # 主窗口与设置界面
│   ├── style.css / settings.css                          # 样式
│   └── floating.html / floating.js / floating.css        # 悬浮状态条
└── src-tauri/
    ├── src/main.rs        # 应用入口、托盘、全局快捷键分发
    ├── src/state.rs       # AppState、模型/引擎缓存、状态事件
    ├── src/audio_cmds.rs  # 录音、持续监听、转写、合成、播放命令
    ├── src/ui_cmds.rs     # 窗口、设置、剪贴板、音色档案命令
    ├── src/model_cmds.rs  # 模型下载、Piper 管理、克隆语源收录命令
    ├── src/models.rs      # 模型路径发现与按需下载（镜像回退、进度、SHA256 校验）
    ├── src/capture.rs     # 系统输出收录（macOS 14.2+ CoreAudio Process Tap / Windows WASAPI loopback）
    ├── src/corpus.rs      # 克隆语料 WAV 列表/保存/删除
    ├── src/stt.rs         # symphonia 解码 + whisper-rs 转写 + 简繁转换
    ├── src/sensevoice.rs    # SenseVoice-Small ONNX 推理
    ├── src/paraformer.rs    # Paraformer-zh ONNX 推理与自动标点、数字规范化
    ├── src/qwen3_asr.rs     # Qwen3-ASR 推理（sherpa-onnx Rust API）
    ├── src/qwen3_asr_store.rs # Qwen3-ASR 模型包下载、校验与解压
    ├── src/recorder.rs    # cpal 麦克风录音
    ├── src/continuous.rs  # 持续监听 + 能量 VAD 分句
    ├── src/player.rs      # cpal 播放（可路由到虚拟麦克风输出设备）
    ├── src/settings.rs    # 设置持久化（快捷键 / 模式 / 输出设备等）
    ├── src/tts.rs         # macOS say / Windows SAPI 系统语音合成（默认）
    ├── src/piper.rs       # 可选 Piper ONNX 推理引擎
    ├── src/piper_store.rs # Piper 模型存储与预设下载
    ├── src/clone.rs       # 音色录入（自动识别参考文本，含多文件合并）
    ├── src/zipvoice.rs    # ZipVoice 零样本 TTS 推理（词法词典、梅尔特征、flow matching、Vocos 声码器）
    ├── src/qwen3tts.rs    # Qwen3-TTS Base 零样本克隆（动态加载 qwentts.cpp 共享库，x-vector only）
    ├── third_party/qwentts/  # qwentts.cpp + ggml 子模块（build.rs 用 CMake 构建共享库）
    ├── src/resample.rs    # 音色克隆重采样
    └── ...
models/                    # 本地开发模型目录（不入库，运行时可自动下载到应用数据目录；qwen3tts-lib 由 build.rs 生成）
.github/workflows/build-installers.yml     # 构建 Windows NSIS 安装包并发布 Release
.github/workflows/build-qwen3tts-test.yml  # 手动触发：构建 Qwen3-TTS Windows 测试包（Vulkan CLI）
release.sh                 # 全自动发布脚本（提交改动、升级版本、打 tag、推送）
```

## 本地开发（macOS）

需要 Xcode Command Line Tools、Rust（≥1.90）、cmake、Node.js。

```bash
git submodule update --init --recursive   # 拉取 third_party/qwentts 及其 ggml 子模块
cd desktop
npm install
npm run dev        # 或 npx tauri dev
```

首次运行后在右上角「设置 → 模型文件」中下载模型（默认勾选 Whisper + Qwen3-TTS，合计约 2GB；切换到 ZipVoice 引擎则 Whisper + ZipVoice 约 690MB）；
模型存放在应用数据目录（也可以在仓库 `models/` 下放置同名文件供开发使用，Qwen3-TTS 放在 `models/qwen3tts/`，SenseVoice 放在 `models/sensevoice/`）。
`build.rs` 会用 CMake 构建 `third_party/qwentts` 共享库并复制到 `target/<profile>/qwen3tts-lib` 与 `models/qwen3tts-lib`（打包为 Tauri 资源）。

发布流程只构建 Windows NSIS 安装包；macOS 仅用于本地开发，不再生成 DMG。

## 发版与安装包构建（GitHub Actions）

推荐直接用发布脚本，一条命令完成提交、升级版本号、打 tag、推送：

```bash
./release.sh              # patch 版本 +1（如 0.1.13 -> 0.1.14）
./release.sh 0.2.0        # 指定版本号
./release.sh -m "改动说明" # 工作区有未提交改动时自动提交并带上说明
```

脚本会自动检查 `node --check` 和 `cargo check --tests`（可用 `--skip-checks` 跳过），推送 `v*` tag 后 GitHub Actions 自动：

- **Windows**：`windows-latest` 构建 NSIS 安装包（artifact `vox-flow-windows`，不含模型文件；首次使用在设置中下载）
- 构建成功后，由 `publish-release` 任务创建/更新 GitHub Release 并上传安装包

也可以在 Actions 里手动运行 **Build release installers**（`workflow_dispatch`）只构建并下载 artifact，不创建 Release。

注意：

- 目标机器是 Windows 10/11：WebView2 缺失时安装包会自动引导安装；中文语音使用系统自带 SAPI 语音（如 Microsoft Huihui），英文使用 David/Zira 等；未做代码签名时 SmartScreen 可能提示未知发布者，需要“更多信息 → 仍要运行”
- `models/` 在 `.gitignore` 中，不需要提交模型

## 模型与许可

- whisper.cpp：MIT；Whisper 模型权重：MIT；`ggml-medium-q5_0` 来自 `ggerganov/whisper.cpp`
- SenseVoice-Small：模型权重遵循 FunASR 模型开源许可协议（SenseVoiceSmall 允许商用，需保留模型名称并注明来源与作者）；ONNX int8 导出（`model.int8.onnx` + `tokens.txt`）来自 `csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17`；推理参考 sherpa-onnx 实现
- Paraformer-zh：模型权重来自 ModelScope `iic/speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8358-tensorflow1`；ONNX int8 导出（`model.int8.onnx` + `tokens.txt`）来自 `csukuangfj/sherpa-onnx-paraformer-zh-2024-03-09`；推理参考 sherpa-onnx 实现
- Paraformer-zh 自动标点：CT-Transformer 中文/英文标点模型（int8，`model.int8.onnx` 内嵌词表）来自 `ranger810/sherpa-onnx-punct-ct-transformer-zh-en-vocab272727-2024-04-12-int8`，随 Paraformer-zh 一起下载；数字规范化在本地按保守规则执行，避免改动「一些、一起、十分满意、个人认为」等固定表达
- Qwen3-ASR：模型权重 Apache-2.0；官方 ONNX int8 模型包 `sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25` 来自 `k2-fsa/sherpa-onnx` 的 `asr-models` 发布，推理使用 `sherpa-onnx` Rust API（Apache-2.0）
- Qwen3-TTS：模型权重 Apache-2.0（`Serveurperso/Qwen3-TTS-GGUF`：`qwen-talker-1.7b-base-Q4_K_M.gguf` + `qwen-tokenizer-12hz-Q8_0.gguf`）；推理库 `ServeurpersoCom/qwentts.cpp` 与 `ggml` fork 为 MIT（固定 commit `f7e9ad5` / `9b044a1d`，见 `desktop/src-tauri/third_party/qwentts`）
- ZipVoice：Apache-2.0；ONNX 导出（int8，`encoder.int8.onnx` + `decoder.int8.onnx`）来自 `k2-fsa/sherpa-onnx` 的 `sherpa-onnx-zipvoice-distill-int8-zh-en-emilia` 发布包
- Vocos 声码器 `vocos_24khz.onnx`（MIT）与英文词典 `lexicon-en-us.txt` 来自 `k2-fsa/sherpa-onnx`
- 默认语音仍可使用系统自带语音（macOS `say` / Windows SAPI），Piper ONNX 为可选模型
- 系统输出收录在 macOS 14.2+ 使用 CoreAudio Process Tap（需要用户授权「录制系统音频」），在 Windows 使用 WASAPI loopback（无需额外授权）；其他系统暂不支持直接收录输出设备
