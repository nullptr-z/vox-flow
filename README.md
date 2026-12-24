# Vox Flow

本地语音处理小工具（Rust + Tauri 2），全程离线，无 Python、无 ffmpeg 依赖：

```
全局快捷键录音 → whisper.cpp 转写 → 可选自动复制到剪贴板 → 可选自动朗读播放
```

## 功能

- **全局快捷键**：`⌘⇧Space`（macOS）/ `Ctrl+Shift+Space`（Windows）开始 / 停止录音
- **录音转写**：whisper.cpp medium（q5_0 量化，约 514MB），中文强制简体、中英混合保留英文
- **导入音频**：点击右上角上传图标或直接把音频文件拖进窗口（wav/mp3/m4a/aiff/flac/ogg…）
- **可编辑文本**：转写结果可手动修改后再朗读
- **开关**：`自动复制`（写入剪贴板）、`自动播放`（转写后自动用系统语音朗读），设置本地持久化
- **后台常驻**：关闭窗口只隐藏到托盘，托盘菜单可显示窗口 / 触发录音 / 退出

## 目录

```
desktop/
├── ui/                    # 静态前端（HTML/CSS/JS，无构建步骤）
└── src-tauri/
    ├── src/main.rs        # Tauri 命令、托盘、全局快捷键
    ├── src/stt.rs         # symphonia 解码 + whisper-rs 转写 + 简繁转换
    ├── src/recorder.rs    # cpal 麦克风录音
    ├── src/tts.rs         # macOS say / Windows SAPI 语音合成与播放
    ├── Info.plist         # macOS 麦克风权限说明
    └── Entitlements.plist # macOS 麦克风 entitlement
models/whisper-cpp/ggml-medium-q5_0.bin   # 模型（不入库，CI 构建时下载）
.github/workflows/build-windows.yml        # Windows NSIS 安装包构建
```

## 本地开发（macOS）

需要 Xcode Command Line Tools、Rust（≥1.90）、cmake、Node.js。

```bash
# 下载模型（约 514MB）
mkdir -p models/whisper-cpp
curl -L -o models/whisper-cpp/ggml-medium-q5_0.bin \
  https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-medium-q5_0.bin

cd desktop
npm install
npm run dev        # 或 npx tauri dev
```

打包 macOS 应用：`npx tauri build`。

## Windows 打包（GitHub Actions）

Tauri 不支持从 macOS 交叉编译 Windows，需要推送到 GitHub 后用 `windows-latest` 构建：

1. 把仓库推到 GitHub（`models/` 在 `.gitignore` 中，不需要提交模型）
2. Actions 里手动运行 **Build Windows installer**（`workflow_dispatch`），或推 `v*` tag 触发
3. 构建完成后下载 artifact `vox-flow-windows`，里面是 NSIS 安装包（已内嵌模型，约 500MB+）
4. 目标机器是 Windows 10/11：WebView2 缺失时安装包会自动引导安装；中文语音使用系统自带 SAPI 语音（如 Microsoft Huihui），英文使用 David/Zira 等

未做代码签名时，SmartScreen 可能提示未知发布者，需要“更多信息 → 仍要运行”或后续配置证书签名。

## 模型与许可

- whisper.cpp：MIT；Whisper 模型权重：MIT；ggml-medium-q5_0 来自 `ggerganov/whisper.cpp`
- 使用系统自带语音（macOS `say` / Windows SAPI），无需额外 TTS 模型
