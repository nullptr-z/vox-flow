Qwen3-TTS 1.7B Base Windows 测试包（qwentts.cpp + GGML Vulkan）
================================================================

内容：
  qwen-tts.exe        命令行合成（Base 零样本克隆）
  qwen-codec.exe      录入参考音频，提取 .spk / .rvq 音色特征
  *.dll               运行库（ggml / Vulkan / CPU 后端）
  qwen3tts-bench.ps1  自动下载模型、录入并跑 3 条基准合成
  models\             首次运行 -Download 后生成的模型目录（约 1.5GB）
  out\                试听 WAV 与特征文件

qwentts.cpp 版本：f7e9ad5 (2026-12-14)，ggml：9b044a1d。
模型：Serveurperso/Qwen3-TTS-GGUF（Apache-2.0，基于 Qwen/Qwen3-TTS-12Hz-1.7B-Base）
  qwen-talker-1.7b-base-Q4_K_M.gguf   1219 MB
  qwen-tokenizer-12hz-Q8_0.gguf        291 MB

用法（PowerShell）：
  1) 准备一段 3–15 秒清晰人声 WAV（任意采样率，建议 5–10 秒），例如从
     %APPDATA%\com.voxflow.desktop\voices\ 里已有的音色参考音频选一个，
     或自己录一段。参考文本尽量与音频逐字一致（可用 Vox Flow 转写后校对）。

  2) 首次运行，自动从 hf-mirror 下载模型并校验 SHA256：
       powershell -ExecutionPolicy Bypass -File .\qwen3tts-bench.ps1 `
         -RefWav C:\path\ref.wav -RefText "参考文本内容" -Download

     之后每次只跑基准：
       powershell -ExecutionPolicy Bypass -File .\qwen3tts-bench.ps1 `
         -RefWav C:\path\ref.wav -RefText "参考文本内容"

     -RefText 可省略：此时进入 x-vector only 模式（只做音色相似，不要求参考文本），
     参考音频较短（< 4 秒）时建议省略，否则 1.7B 在 ICL 模式下可能退化重复。

  3) 看输出：
     - 日志里应出现实际使用的设备（有独立显卡时优先 Vulkan，即 Vulkan0）。
     - RESULT 行给出每条音频时长、总耗时（含加载）和 RTF（<1 越快于实时）。
       首次运行会编译 Vulkan 着色器，耗时明显偏长；第二次起为稳定值。
     - out\qwen17_zh_long.wav / zh_short.wav / en.wav 直接试听，重点听：
       音色像不像参考、自然度、中英混合、有没有重复/乱读。
     - 显存占用可在任务管理器或 AMD 软件里查看（预计 2–3GB 级）。

手动运行示例（模型已下载后）：
  .\qwen-codec.exe --model models\qwen-tokenizer-12hz-Q8_0.gguf `
    --talker models\qwen-talker-1.7b-base-Q4_K_M.gguf -i ref.wav
  "你好，欢迎使用 Vox Flow。" | .\qwen-tts.exe `
    --model models\qwen-talker-1.7b-base-Q4_K_M.gguf `
    --codec models\qwen-tokenizer-12hz-Q8_0.gguf `
    --ref-spk ref.spk --ref-rvq ref.rvq --ref-text ref.txt `
    --lang chinese --seed 42 -o out.wav

可选参数：--device Vulkan0 / CPU 强制指定后端，--greedy 贪心解码，--seed N 固定种子。
