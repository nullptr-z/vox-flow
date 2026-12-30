# 2026-12-28 手机麦克风与 SenseVoice

## 2026-12-28 手机麦克风（Web 原型）

- 需求：电脑麦克风收音差，用手机当声音输入；所有转写仍在电脑端（复用现有 Whisper/热词/纠错），文字回显到手机。输入侧先做 Web（目标手机为 HarmonyOS NEXT，后续可能做鸿蒙 App）
- 方案：`src-tauri/src/mobile.rs` 在 Tauri 进程内启动 axum + axum-server HTTPS 服务（rustls + ring）：
  - HTTPS `0.0.0.0:8765`：`/` 收音页（内嵌 `ui/mobile.html`）、`/ca.crt`、`POST /api/transcribe?rate=<采样率>`（原始 s16le 单声道 PCM，`x-vox-token` 校验），转写在 `spawn_blocking` 中调用 `transcribe_cached` 并串行化
  - 纯 HTTP `0.0.0.0:8766`：仅 `/ca.crt`（手机首次未信任证书时下载）和安装说明页
  - 证书：HTTPS 用自签根证书；多数浏览器点「继续访问」即可正常用麦克风，根证书安装为可选兜底。首次在 `app_data_dir/mobile/` 生成并持久化自签根证书（`ca.pem` / `ca.key`，ECDSA P-256，10 年）；每次启动按当前局域网 IP 用根 CA 签发 1 年期服务器证书（SAN 含 IP / 127.0.0.1 / localhost）
  - 访问码：每次启动随机 16 字节 hex，拼在收音页 URL `?t=` 里；服务地址写入 `voxflow.log`
  - 设置：`settings.mobile_mic`（默认 false）；`setup` 时若开启自动启动；`save_settings` 切换时启停（启动失败返回错误并回滚）；命令 `mobile_status` 返回 `{running,url,ca_url,origin,ca_origin}`
- 前端 `ui/mobile.html`：单文件页面；大按钮开始/停止；AudioWorklet（失败回退 ScriptProcessor）采集 Float32 → JS 能量 VAD（参数与 `continuous.rs` 一致：30ms 帧、120ms 起说、~840ms 静音切句、12s 上限）→ Int16 PCM POST → 显示文字/复制/清空；请求屏幕常亮（Screen Wake Lock，不支持时提示调长自动锁屏）；锁屏/切后台导致麦克风中断时提示重新点击
- 电脑实时监听：手机页面新增「电脑监听」按钮（开启后可随时切换；开始收音时自动启动流）；前端把采集到的原始 PCM 按约 80ms 分块 `POST /api/monitor/audio`，`POST /api/monitor/start?rate=...` 用 `player::play_stream` 在设置里的「输出设备」（空则系统默认）实时播放，确认声音传到电脑；`POST /api/monitor/stop` 停止；停止收音/页面隐藏时自动停止
- 设置页：通用 → 新增「手机麦克风」开关、① 收音链接 ② 首装根证书地址及复制按钮；主窗口顶栏新增二维码按钮（服务开启时显示），点击弹出浮层展示单个 132px 收音页二维码（`mobile_qr` 命令用 `qrcode` crate 生成 SVG），支持点空白/Esc 关闭
- 验证（macOS 本机）：debug 构建启动服务后 `curl --cacert ca.pem` 访问 127.0.0.1 和局域网 IP 均 200（证书校验通过），`/ca.crt`（HTTP）、401 访问码校验、`samples/test_mixed.wav` 16k 与上采样 48k 原始 PCM POST 转写结果正确（约 3.0s / 1.7s）
- 未验证/注意：
  - 未在 HarmonyOS NEXT 实机测试：浏览器对局域网 HTTPS + 用户根证书安装/信任、AudioWorklet、Screen Wake Lock 的支持需实机确认（页面已做非安全上下文提示与 ScriptProcessor 回退）
  - 锁屏/息屏录音浏览器做不到（iOS/Android/鸿蒙浏览器均会停麦克风）；要息屏需后续用鸿蒙 ArkTS 原生 App（AudioCapturer + 后台任务权限 KEEP_BACKGROUND_RUNNING）复用同一 `/api/transcribe` 接口
  - Windows 构建未实测（新增 axum/axum-server/rustls/ring/rcgen 依赖）
  - 手机转写结果最初只回显在手机页面；2026-12-30 起通过 `mobile-transcription` Tauri 事件同步到电脑主窗口文本框，并复用自动复制/播放等设置
## 2026-12-28 SenseVoice 中文 ASR 接入

### 背景与选型

- 用户反馈当前 Whisper Medium（`ggml-medium-q5_0`，greedy 解码）音转文凭肉眼约 70–80% 准确率；日志 `voxflow.log` 里典型错误：马斯克→马斯特、自己→自起、英文音译（Hersher）等；速度很快（手机短句 0.5–12s 音频约 0.8–2.2s 一轮），用户认为电脑足以支持更大的模型
- 先评估「加 full Large v3」：试加过 `ggml-large-v3-q5_0.bin` 下载与模型项，用户指出已有 Large v3 Turbo 可选、再加 Large 意义不大，遂全部回退（`models.rs`/`README`/`index.html`/`stt.rs` 临时改动已 `git checkout` 还原，`models/whisper-cpp/` 仅保留 Medium，下载脚本与 `.part` 已删）
- 结论：Whisper 再往上换模型收益有限，改用中文专用 ASR **SenseVoice-Small**（FunASR / 阿里达摩院，234M 参数，中英粤日韩，带标点与 ITN，CPU 实时）

### 模型下载（本机，已完成）

- 目录 `models/sensevoice/`（`models/` 在 `.gitignore`，不进仓库；`.gitignore` 忽略，应用运行时也从这里发现开发模型）
- 文件与校验：
  - `model.int8.onnx`：239,233,841 字节，SHA256 `c71f0ce00bec95b07744e116345e33d8cbbe08cef896382cf907bf4b51a2cd51`
  - `tokens.txt`：315,894 字节，SHA256 `f449eb28dc567533d7fa59be34e2abca8784f771850c78a47fb731a31429a1dc`
  - `LICENSE`（71 字节，指向 FunASR LICENSE）、`README.md`（104 字节，指向 FunAudioLLM/SenseVoice）
- 来源仓库 HF `csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17`（原模型 `iic/SenseVoiceSmall` / FunAudioLLM SenseVoiceSmall）
  - 另有 `model.onnx` fp32（937,617,178 字节）未下载，用 int8 导出版（`export-onnx.py` 中 `quantize_dynamic` MatMul QUInt8 v2）
  - 下载方式：`https://hf-mirror.com/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/resolve/main/`，32 线程 Range 并行分段（脚本用后即删，模型 260.8s 下完），`tokens.txt`/`LICENSE`/`README.md` 单连接直下，全部完成 SHA256 校验
  - GitHub release 的 tar.bz2（`sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17.tar.bz2`）约 1.05GB 未采用（含多余文件）
- 许可：SenseVoiceSmall 允许商用（FunASR README：需保留模型名称并注明来源与作者）；sherpa-onnx 导出/代码为 Apache-2.0；README「模型与许可」已补充说明

### 参考实现调研（为纯 Rust 复刻）

- 拉取查看的源码（临时目录 `/tmp/sv_ref/`，非仓库）：
  - sherpa-onnx：`offline-sense-voice-model.cc`（读取 ONNX 元数据：`lfr_window_size`/`lfr_window_shift`/`normalize_samples`/`blank_id` 默认 0/`lang_*`/`with_itn`/`without_itn`/`neg_mean`/`inv_stddev`）、`offline-recognizer-sense-voice-impl.h`（特征流程、语言/文本规范化 token、CTC 解码与 `ConvertSenseVoiceResult` 跳过前 4 个 token、ApplyLfr/ApplyCMVN）、`lfr.cc`、`offline-stream.cc`（`normalize_samples=false` 时样本 ×32768；knf 参数）、`features.h`（默认 `low_freq=20`、`high_freq` 被 SenseVoice 内部改 0 即 Nyquist 8000、`dither=0`、`remove_dc_offset=true`、`preemph_coeff=0.97`、`window_type="hamming"`、`snip_edges=true`、`round_to_power_of_two=true`、`feature_dim=80`、`frame_length_ms=25`、`frame_shift_ms=10`）、`offline-ctc-greedy-search-decoder.cc`（blank=0、`y != blank && y != prev`、每帧更新 `prev`）
  - kaldi-native-fbank：`feature-window.cc`（Hamming 0.54−0.46cos(2πi/(n−1))，去直流，预加重从后往前 `d[i]-=0.97*d[i-1]` 且 `d[0]-=0.97*d[0]`）、`feature-fbank.cc`（功率谱 re²+im²、`log(max(mel, FLT_EPSILON))`，eps 默认 FLT_EPSILON，`use_log_floor=true`）、`mel-computations.cc`（Kaldi mel `1127*ln(1+f/700)`、fft 仅取前 `padded/2=256` 个 bin、三角滤波权重）
  - `export-onnx.py`：确认输入名 `x`/`x_length`/`language`/`text_norm`（dtype 分别为 f32、int32、int32、int32——**1-D 输入全部 int32**），输出 `logits`；输出帧数为 LFR 帧数 + 4（4 个查询 token）
  - `tokens.txt` 格式是「`token id`」空格分隔（不是 tab），共 25055 行；文件里 `▁` 表示空格；特殊 token `<|zh|>`、`<|withitn|>`、`<|woitn|>`、`<|HAPPY|>` 等在 24884+ 行
  - sherpa-onnx 的 `ApplyInverseTextNormalization` 仅在配置了 FST 规则时生效；本项目不配额外 ITN，直接靠模型 `with_itn` token 输出数字/日期规范化文本

### 新模块 `desktop/src-tauri/src/sensevoice.rs`

- 常量：`MODEL_FILE="model.int8.onnx"`、`TOKENS_FILE="tokens.txt"`、`MODEL_FILES`；`TARGET_RATE=16000`、`FRAME_LENGTH_MS=25.0`、`FRAME_SHIFT_MS=10.0`、`NUM_MELS=80`、`LOW_FREQ=20.0`、`HIGH_FREQ=8000.0`、`PREEMPH=0.97`、`MAX_CHUNK_SECS=28.0`
- `Engine` 字段：`_env: ort::environment::Environment`（持有单一 ort 环境）、`session: Session`、`tokens: Vec<String>`（id→token，按最大 id 分配）、`blank_id`、`window_size`、`window_shift`、`neg_mean`、`inv_stddev`、`normalize_samples`、`lang_auto/lang_zh/lang_en`、`with_itn`、`mel_bank: Vec<Vec<(usize, f32)>>`、`window: Vec<f32>`
- `Engine::load(dir)`：
  - 检查两文件存在；`Session::builder(&crate::onnx::env()?)` + `with_auto_device(AutoDevicePolicy::PreferCPU)` + `with_intra_threads(available_parallelism.clamp(2,8))` + `commit_from_file(model.int8.onnx)`；不启用 GPU（ONNX CPU 已足够快）
  - 读取 `session.metadata()?`（ort rc.15 返回 `Option<String>`）并解析全部元数据；元数据解析包在独立 block 中释放对 session 的借用（否则 move `session` 进 Engine 编译报 E0505）
  - 校验 `neg_mean.len() == inv_stddev.len() == 80*window_size`（实际 560）
  - `read_tokens`：逐行 `rsplit_once(' ')` 或 `rsplit_once('\t')` 解析，空/坏行跳过，空文件报错
  - 加载时写 `diag` 日志 `sensevoice model loaded: {:.2}s {dir}`
- 特征提取 `compute_features(samples_16k) -> (frames, Vec<f32>)`：
  1. `normalize_samples` 元数据为 `0` → 样本 ×32768（输入 f32 [-1,1] 转为模型训练尺度）
  2. `compute_fbank`：帧长 400、帧移 160、snip_edges 帧数 `1+(N-400)/160`（N<400 返回空）、每帧去均值 → 预加重 → 乘 25ms Hamming（对 399 归一化）→ 补零到 512 → `realfft` 512 点 R2C → 257 bin 功率谱 → 80 个 Kaldi mel 三角滤波器（FFT bin 0..255、20Hz–8000Hz、每帧 `delta=(mel_high-mel_low)/81`）→ `ln(max(energy, f32::EPSILON))`
  3. `apply_lfr_cmvn`：输出帧数 `1+(T-1)/6`，`left_context=(7-1)/2=3`，中心帧 `i*6`，越界时首/尾帧重复（与 `lfr.cc` 一致）；拼接 7 帧得到 560 维后逐维 `(x + neg_mean[k]) * inv_stddev[k]`
- ONNX 推理（`Engine::transcribe_chunk`）：
  - 输入张量：`x` f32 shape `[1, T_lfr, 560]`（`Tensor::from_array`）；`x_length` `[1]` **i32** `T_lfr`；`language` `[1]` i32（按设置：`zh`→`lang_zh`、`en`→`lang_en`、其他→`lang_auto`，实际值取自元数据）；`text_norm` `[1]` i32 = `with_itn`
    - 踩坑：初版 `x_length` 用 i64 报 `SenseVoice 推理失败: Unexpected input data type. Actual: (tensor(int64)) , expected: (tensor(int32))`，改为 i32 后正常
  - 输出 `out["logits"]` f32 `[1, frames, 25055]`；`frames = T_lfr + 4`
  - CTC greedy：逐帧 argmax，`if id != blank_id && id != prev { push(id) }`，`prev` 每帧更新（含 blank 帧）；`blank_id` 元数据缺省 0
  - 文本转换：`start = if ids.len() >= 4 { 4 } else { 0 }`（前 4 个非空白 token 是语言/情感/事件/ITN 标记，同 sherpa `ConvertSenseVoiceResult`）；跳过 `<|...|>` 形式特殊 token 和 `<unk>`/`<s>`/`</s>`/`<pad>`；token 内 `▁` 替换为空格
  - `clean_text`：合并空白；CJK 之间、全角标点旁、全角标点后、英文标点与 CJK 相邻时去空格；英文词间保留单空格；首尾 trim
- 长音频分块 `chunk_ranges`：≤28s 整段；超过时每段最多 28s，在截止点前 2s（且不早于起点后 0.5s）以 10ms 步长、20ms 窗能量和找最安静位置切开（避免音节中间截断）；各块文本空格拼接后统一 `clean_text`
- 取消：`cancel: Option<Arc<AtomicBool>>` 在每个 chunk 推理前后检查，命中返回 `"已取消转写"`；ort `session.run` 执行期间无法中断（与 Whisper 的 abort callback 不同）
- 对外接口：
  - `Engine::transcribe(&mut self, samples_16k, language, cancel: Option<&AtomicBool>) -> Result<String, String>` 返回未纠错的模型原文
  - `transcribe_samples(engine, mono, sample_rate, language, duration, correct_zh, hotwords, cancel)`：非 16k 用 `stt::resample_linear` 重采样；日志 `sensevoice start: lang=.. duration=.. samples=..`、`sensevoice done: {:.2}s`、`sensevoice result: chars=..`；后处理 `post_correct`：zh 时 `traditional_to_simplified` → `correct::correct_zh(..., Some(&hotwords.glossary))`（有变化写 `zh correction` 日志）；返回 `Transcription { text, language, duration, segments: 单段 [0, duration] 或空 }`
  - `transcribe_file(engine, audio_path, ...)`：用 `stt::decode_mono` 解码任意格式（pub(crate) 复用 symphonia decode），duration 按原始采样率算，再走 `transcribe_samples`
  - 音频过短（<400 样本 ≈25ms）时无帧，返回空文本/空 segments
- 单元测试（`sensevoice::tests`，5 项）：`hamming_window_matches_25ms`、`lfr_cmvn_shapes_and_edge_padding`、`clean_text_spacing`、`chunk_ranges_short_audio_single_chunk`、`transcribe_samples_local`（需本地模型，缺失则 skip；对 `test_mixed.wav`、`my_voice.wav` 断言非空并打印耗时/文本）
  - 实测输出：
    - `test_mixed.wav` 0.87–0.95s → `今天我们来测试一下本地语音拽文字管线，it should work properly，对吗？`
    - `my_voice.wav` 0.10s → `妈的，什么玩意儿？`
  - 参考对照：临时 venv `/tmp/sv_pyenv` 安装 `sherpa-onnx 2.0.4` + numpy，用 `OfflineRecognizer.from_sense_voice(model, tokens, num_threads=4, use_itn=True, language="zh")` 跑同两个文件，输出逐字一致（`拽文字` 是该 TTS 样本上模型自身结果，不是特征 bug）；Python 参考耗时 0.10s / 0.05s（release），Rust debug 测试 0.87s / 0.10s
- 未做：词级时间戳（只有整段）、情感/事件/语言输出消费（前 4 token 直接丢弃）、热词/initial_prompt 注入（SenseVoice 无 prompt 接口，自定义热词仅走后处理 glossary）

### 设置、模型管理与状态路由

- `settings.rs`：新增 `pub stt_engine: String`（默认 `"whisper"`），`normalize()` 中非 `"sensevoice"` 一律归一为 `"whisper"`；新增 `settings::stt_engine(app)`（优先读内存 `AppState.settings`，否则读盘）；旧 `settings.json` 缺该字段由 `#[serde(default)]` 取默认 whisper
- `models.rs`：
  - 常量：`SENSEVOICE_MODEL_SIZE/SHA256`、`SENSEVOICE_TOKENS_SIZE/SHA256`、`SENSEVOICE_URLS`（hf-mirror 优先，huggingface.co 回退）、`SENSEVOICE_TOTAL_DOWNLOAD`
  - `find_sensevoice(app) -> Option<PathBuf>` 返回含两文件的目录；顺序：环境变量 `VOX_FLOW_SENSEVOICE_DIR` → `<app_data_dir>/models/sensevoice` → 资源目录 `models/sensevoice`、`sensevoice` → 可执行文件旁 `models/sensevoice`、`sensevoice` → 仓库 `models/sensevoice`（`repo_root` 可由 `VOX_FLOW_ROOT` 覆盖）
  - `list(app)`：读取 `settings::stt_engine(app)`，`sensevoice_selected = engine=="sensevoice"`；Whisper 项 `required: !sensevoice_selected && key==selected_whisper`、`active: !sensevoice_selected && key==selected_whisper`；新增 `ModelFileInfo { id:"sensevoice", label:"SenseVoice 中文语音识别（SenseVoice-Small）", note:"model.int8.onnx + tokens.txt · 约 228MB · 中文识别更准、速度更快（转写引擎选 SenseVoice 时必需）", group:"语音转写", required: sensevoice_selected, installed: find_sensevoice(app).is_some(), active: sensevoice_selected }`
  - `download_sensevoice(app)`：目录 `models_dir/sensevoice`，按顺序下载 `model.int8.onnx`（进度 0–99%）→ `tokens.txt`（99–100%），每步 `.part` + `download_from_mirrors`（逐镜像重试）+ `verify_file(size+sha256)` 后 rename；事件 id `"sensevoice"`，开始文案「正在下载 SenseVoice 中文识别模型（约 228MB）…」，完成「SenseVoice 模型已安装」；`download()` 新增 `id == "sensevoice"` 分支
- `state.rs`：
  - `AppState` 新增 `sensevoice_engine: Mutex<Option<(PathBuf, crate::sensevoice::Engine)>>`；按目录路径失效重载
  - `with_sensevoice_engine(app, state, f)`：解析目录（缺失报「找不到 SenseVoice 语音识别模型，请在「设置 → 模型与语音 → 模型文件」中下载」），持锁懒加载并在持锁期间执行推理（`Engine` 为 `&mut self` 推理，且移动端已串行）
  - `transcribe_cached` 签名改为 `(app, state, mono, sample_rate, language, duration)`（去掉 `model_path: &Path` 参数）：一次锁 settings 取 `stt_engine`/`zh_correct`/`hotword_packs`/`custom_hotwords` → `hotwords::resolve` → 若 sensevoice 走 `with_sensevoice_engine`+`sensevoice::transcribe_samples`；否则 `find_model` 取 Whisper 路径、沿用原 `CachedModel` 按路径缓存 `WhisperContext`（Arc 克隆后释放锁）+ `stt::transcribe_with_ctx`
  - 新增 `transcribe_audio_file(app, state, audio_path, language)`：清 `transcribe_cancel`，按 `stt_engine` 分派到 `stt::transcribe_file`（Whisper）或 `sensevoice::transcribe_file`（SenseVoice）
  - 新增 `ensure_stt_model(app)`：供持续监听启动前预检当前引擎模型是否存在
- 调用点同步（全部改为当前引擎生效）：
  - `audio_cmds.rs`：`stop_recording` 去掉 `find_model` 直接 `transcribe_cached`；`start_continuous` 用 `ensure_stt_model` 替换预先取 model path，后台线程去掉 `model_worker`；`transcribe` 命令简化为 `transcribe_audio_file`（导入文件/拖拽入口）
  - `mobile.rs`：`transcribe_handler` 去掉 `find_model`，直接 `transcribe_cached`（手机麦克风、持续分句同样跟随引擎）
  - `clone.rs::transcribe_reference`：去掉 `find_model`，直接 `transcribe_cached`（录入音色时参考文本识别/`preview_reference_text` 也跟随当前引擎）
  - 未改动的：`stt.rs` 测试、`zipvoice_tests.rs`、`piper_tests.rs` 里直接调 `stt::transcribe_file` 做 TTS 回环验证（固定 Whisper）
- 前端：
  - `core.js`：`state.settings` 默认值加 `stt_engine: "whisper"`；`renderSettings()` 同步 `.stt-engine-btn` 的 `active`/`aria-selected` 与 `data-stt-engine` 值（`sensevoice` 否则 `whisper`）
  - `index.html`：设置 → 模型与语音顶部新增「转写引擎」行（`.engine-toggle` 容器 + `.stt-engine-btn[data-stt-engine=whisper|sensevoice]`，说明「SenseVoice 中文识别更准、速度更快（约 228MB，需下载模型）；Whisper 可在下方选择 Medium / Large v3 Turbo 模型」）；「模型文件」说明改为按当前转写/克隆引擎勾选必需项并列出 SenseVoice；自定义热词/手机麦克风说明改「电脑端转写/Whisper 引擎下」
  - `app.js`：新增 `.stt-engine-btn` 点击处理：同值忽略 → `patchSettings({ stt_engine })` → 重置 `state.modelSelectionInitialized = false` → `loadModelFiles()` 重新计算必选项与勾选 → 状态栏提示「转写引擎已切换为 SenseVoice / Whisper」
  - `settings.js::renderModelFiles`：新增 `isSenseVoice = f.id === "sensevoice"`；已安装且非 active 时显示「使用」按钮：Whisper 模型 patch `{ whisper_model: key, stt_engine: "whisper" }`，SenseVoice patch `{ stt_engine: "sensevoice" }`；切换后重置必选初始化并刷新列表；徽标「使用中」对 Whisper/SenseVoice 均按 `f.active` 判定
  - `settings.css`：`.engine-btn` 相关样式选择器扩展为 `.engine-btn, .stt-engine-btn`（含 hover/active），注释改「Clone / STT engine toggles」；复用 `.engine-toggle` 容器样式（未复用 `data-engine`/`.engine-btn` 类名避免与克隆引擎事件冲突）
  - `mobile.html`：文案「Whisper 转写」改「电脑端转写」
- 文档：`README.md` 更新录音转写（双引擎）、手机麦克风、参考文本识别、模型按需下载（SenseVoice 放 `models/sensevoice/`）、热词说明、许可（SenseVoice-Small / FunASR 模型许可注意事项 + ONNX 导出源）

### 验证与状态

- `cargo check --tests` 通过；`cargo test` **48 项全部通过**（含 `sensevoice::tests` 5 项；跑一遍约 35s，因为含 Qwen3-TTS Metal 端到端测试）；`node --check settings.js/app.js/core.js` 通过
- 未验证/注意：
  - 本机 App 真机 UI 切换（需要重启/重新 `npm run dev` 后到设置里点 SenseVoice）未实操；手机实机/鸿蒙浏览器未复测
  - Windows 构建与运行未实测（纯 ort CPU + 现有依赖，无新增系统库；模型下载走 curl 单连接 hf-mirror/HF，国内容易慢，可在设置填代理端口）
  - 本机 `settings.json` 目前仍是旧的（无 `stt_engine` 字段 → 默认 whisper）；模型已在仓库 `models/sensevoice`，设置页会显示「已安装」，点「使用」或转写引擎按钮即可切换
  - 变更状态：上述 SenseVoice 改动为工作区未提交改动（`sensevoice.rs` 为新文件 untracked），与之前已暂存的手机麦克风等改动叠在一起；`models/` 在 `.gitignore` 中不提交模型
- 可能的后续：
  - 用真实手机/麦克风录音实测 SenseVoice 与 Whisper 的准确率/速度对比，再决定是否把 SenseVoice 设为默认引擎
  - 对比后若效果好，可把默认 `stt_engine` 改为 `"sensevoice"`（并同步 `core.js` 默认值、首次安装必需模型）；目前保持 Whisper 默认以兼容旧用户与英文场景
  - 可评估是否利用 SenseVoice 输出的语言/情感/事件 token，或为 SenseVoice 接入 AGC/降噪等前端处理
