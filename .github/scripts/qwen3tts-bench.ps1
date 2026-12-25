param(
  [string]$ModelsDir = (Join-Path $PSScriptRoot "models"),
  [string]$RefWav,
  [string]$RefText = "",
  [switch]$Download
)

# Windows test kit for Qwen3-TTS 1.7B Base (qwentts.cpp, GGML + Vulkan).
# ASCII-only on purpose so Windows PowerShell 5.1 parses this file on any
# code page; the bench prompts are stored as base64 UTF-8.

$ErrorActionPreference = "Stop"

$models = @(
  @{ Name = "qwen-talker-1.7b-base-Q4_K_M.gguf"; Size = 1219245248; Sha = "ea393ebaf2167ea23ce9fc18b093822851358a950d7075cd47ab4f6ce23e887d" },
  @{ Name = "qwen-tokenizer-12hz-Q8_0.gguf"; Size = 291150624; Sha = "1883beeed99348fc35e23dd225e9082f93f6f8c109330a33d935baa8acdbfd94" }
)
$urls = @(
  "https://hf-mirror.com/Serveurperso/Qwen3-TTS-GGUF/resolve/main/",
  "https://huggingface.co/Serveurperso/Qwen3-TTS-GGUF/resolve/main/"
)

function Test-Sha([string]$Path, [string]$Sha) {
  if (-not (Test-Path $Path)) { return $false }
  if ((Get-Item $Path).Length -ne 0 -and $Sha.Length -eq 0) { return $true }
  return ((Get-FileHash -Algorithm SHA256 $Path).Hash.ToLower() -eq $Sha)
}

if ($Download) {
  New-Item -ItemType Directory -Force -Path $ModelsDir | Out-Null
  foreach ($m in $models) {
    $dest = Join-Path $ModelsDir $m.Name
    if ((Test-Path $dest) -and (Test-Sha $dest $m.Sha)) {
      Write-Host "[ok] $($m.Name) already present"
      continue
    }
    $ok = $false
    foreach ($base in $urls) {
      $url = $base + $m.Name
      Write-Host "[download] $url"
      & curl.exe -L --fail --retry 5 --retry-delay 3 -C - -o $dest $url
      if ($LASTEXITCODE -eq 0 -and (Test-Sha $dest $m.Sha)) { $ok = $true; break }
      Write-Host "[warn] download or SHA256 failed from $base, trying next source..."
    }
    if (-not $ok) { throw "failed to download $($m.Name)" }
  }
}

$talker = Join-Path $ModelsDir "qwen-talker-1.7b-base-Q4_K_M.gguf"
$tokenizer = Join-Path $ModelsDir "qwen-tokenizer-12hz-Q8_0.gguf"
foreach ($m in $models) {
  $p = Join-Path $ModelsDir $m.Name
  if (-not (Test-Sha $p $m.Sha)) {
    throw "missing or corrupted model file: $p (re-run with -Download)"
  }
}

$qwenTts = Join-Path $PSScriptRoot "qwen-tts.exe"
$qwenCodec = Join-Path $PSScriptRoot "qwen-codec.exe"
if (-not (Test-Path $qwenTts) -or -not (Test-Path $qwenCodec)) {
  throw "qwen-tts.exe / qwen-codec.exe not found next to this script"
}
if (-not $RefWav -or -not (Test-Path $RefWav)) {
  throw "usage: .\qwen3tts-bench.ps1 -RefWav <3-15s wav> [-RefText <transcript>] [-Download]"
}

$utf8 = New-Object System.Text.UTF8Encoding($false)
$outDir = Join-Path $PSScriptRoot "out"
New-Item -ItemType Directory -Force -Path $outDir | Out-Null

$refBase = Join-Path $outDir ([System.IO.Path]::GetFileNameWithoutExtension($RefWav))
$refCopy = "$refBase.wav"
Copy-Item -Force $RefWav $refCopy

Write-Host ""
Write-Host "=== 1. Extract voice latents (enrollment, one-off) ==="
& $qwenCodec --model $tokenizer --talker $talker -i $refCopy
if ($LASTEXITCODE -ne 0) { throw "qwen-codec failed" }

$baseArgs = @("--model", $talker, "--codec", $tokenizer, "--ref-spk", "$refBase.spk")
if ($RefText -and $RefText.Trim().Length -gt 0) {
  $refTxt = "$refBase.txt"
  [System.IO.File]::WriteAllText($refTxt, $RefText.Trim(), $utf8)
  $baseArgs += @("--ref-rvq", "$refBase.rvq", "--ref-text", $refTxt)
  Write-Host "mode: ICL (speaker embedding + reference codes + reference text)"
} else {
  Write-Host "mode: x-vector only (no -RefText supplied)"
}

$cases = @(
  @{ Name = "zh_long"; Lang = "chinese"; Text = [System.Text.Encoding]::UTF8.GetString([Convert]::FromBase64String("5aSn5a625aW977yM5LuK5aSp5oiR5Lus5p2l5rWL6K+V5LiA5LiLIFF3ZW4zLVRUUyDnmoTpm7bmoLfmnKzor63pn7PlhYvpmobmlYjmnpzjgILov5nmmK/kuIDmrrXnlKjnuq8gQysrIOWSjCBHR01MIOWcqOacrOWcsOWQiOaIkOeahOivremfs++8jOS4jemcgOimgeiBlOe9keOAgg==") },
  @{ Name = "zh_short"; Lang = "chinese"; Text = [System.Text.Encoding]::UTF8.GetString([Convert]::FromBase64String("5L2g5aW977yM5qyi6L+O5L2/55SoIFZveCBGbG9344CC5LuK5aSp5aSp5rCU5LiN6ZSZ77yM5oiR5Lus5Ye65Y676LWw6LWw5ZCn44CC")) },
  @{ Name = "en"; Lang = "english"; Text = [System.Text.Encoding]::UTF8.GetString([Convert]::FromBase64String("SGVsbG8sIHRoaXMgaXMgYSB6ZXJvLXNob3Qgdm9pY2UgY2xvbmluZyB0ZXN0IHJ1bm5pbmcgbG9jYWxseSB3aXRoIFF3ZW4zIFRUUy4=")) }
)

Write-Host ""
Write-Host "=== 2. Synthesis benchmarks ==="
foreach ($c in $cases) {
  $outWav = Join-Path $outDir ("qwen17_{0}.wav" -f $c.Name)
  $cmdArgs = $baseArgs + @("--lang", $c.Lang, "--seed", "42", "-o", $outWav)

  $psi = New-Object System.Diagnostics.ProcessStartInfo
  $psi.FileName = $qwenTts
  $psi.Arguments = (($cmdArgs | ForEach-Object { if ($_ -match '\s') { '"' + $_ + '"' } else { $_ } }) -join ' ')
  $psi.UseShellExecute = $false
  $psi.RedirectStandardInput = $true
  $psi.RedirectStandardOutput = $true
  $psi.RedirectStandardError = $true
  $psi.StandardOutputEncoding = $utf8
  $psi.StandardErrorEncoding = $utf8
  $psi.CreateNoWindow = $true

  $sw = [System.Diagnostics.Stopwatch]::StartNew()
  $p = [System.Diagnostics.Process]::Start($psi)
  $errTask = $p.StandardError.ReadToEndAsync()
  $outTask = $p.StandardOutput.ReadToEndAsync()
  $p.StandardInput.Write($c.Text)
  $p.StandardInput.Close()
  $p.WaitForExit()
  $sw.Stop()
  $stderr = $errTask.Result
  $stdout = $outTask.Result
  if ($stdout) { Write-Host $stdout }
  ($stderr -split "`r?`n") |
    Where-Object { $_ -match '\[Perf\]|\[Pipeline\]|Vulkan|ggml_vulkan|device|Device|EOS|ERROR' } |
    Select-Object -First 40 |
    ForEach-Object { Write-Host $_ }

  if ($p.ExitCode -ne 0 -or -not (Test-Path $outWav)) {
    Write-Host ("RESULT {0}: FAILED (exit {1})" -f $c.Name, $p.ExitCode)
    continue
  }
  $samples = ((Get-Item $outWav).Length - 44) / 2.0
  $dur = $samples / 24000.0
  $elapsed = $sw.Elapsed.TotalSeconds
  Write-Host ("RESULT {0}: audio {1:F2}s, elapsed {2:F2}s, RTF {3:F2}, file {4}" -f $c.Name, $dur, $elapsed, ($elapsed / $dur), $outWav)
}

Write-Host ""
Write-Host "Done. WAV files are in: $outDir"
