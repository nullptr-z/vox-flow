//! Text-to-speech using platform voices: macOS `say`, Windows SAPI (System.Speech).

use std::path::Path;

use serde::Serialize;

#[derive(Debug, Serialize, Clone)]
pub struct Voice {
    pub name: String,
    pub locale: String,
}

fn sort_voices(voices: &mut [Voice]) {
    voices.sort_by(|a, b| {
        let rank = |l: &str| if l.starts_with("zh") { 0 } else { 1 };
        rank(&a.locale)
            .cmp(&rank(&b.locale))
            .then_with(|| a.name.cmp(&b.name))
    });
}

#[cfg(target_os = "macos")]
mod imp {
    use super::{sort_voices, Voice};
    use std::path::Path;
    use std::process::Command;

    pub fn list_voices() -> Vec<Voice> {
        let mut voices: Vec<Voice> = Vec::new();
        if let Ok(output) = Command::new("say").args(["-v", "?"]).output() {
            let text = String::from_utf8_lossy(&output.stdout);
            for line in text.lines() {
                let Some((left, _)) = line.split_once('#') else {
                    continue;
                };
                let tokens: Vec<&str> = left.split_whitespace().collect();
                if tokens.len() < 2 {
                    continue;
                }
                let locale = tokens[tokens.len() - 1].to_string();
                if !(locale.starts_with("zh") || locale.starts_with("en")) {
                    continue;
                }
                let name = tokens[..tokens.len() - 1].join(" ");
                if !voices.iter().any(|v| v.name == name) {
                    voices.push(Voice { name, locale });
                }
            }
        }
        sort_voices(&mut voices);
        voices
    }

    pub fn synthesize(
        text: &str,
        voice: Option<&str>,
        language: &str,
        out_path: &Path,
    ) -> Result<(), String> {
        let voice = voice
            .map(str::to_string)
            .unwrap_or_else(|| default_voice(language));
        let status = Command::new("say")
            .arg("-v")
            .arg(&voice)
            .args([
                "--file-format=WAVE",
                "--data-format=LEI16@22050",
                "-o",
            ])
            .arg(out_path)
            .arg("--")
            .arg(text)
            .status()
            .map_err(|e| format!("启动 say 失败: {e}"))?;
        if !status.success() {
            return Err(format!("say 合成失败（voice={voice}）"));
        }
        if !out_path.is_file() {
            return Err("say 未生成音频文件".to_string());
        }
        Ok(())
    }

    fn default_voice(language: &str) -> String {
        if language.starts_with("zh") {
            "Tingting".to_string()
        } else {
            "Samantha".to_string()
        }
    }

    pub fn reveal(path: &str) {
        let _ = Command::new("open").args(["-R", path]).status();
    }
}

#[cfg(target_os = "windows")]
mod imp {
    use super::{sort_voices, Voice};
    use std::io::Write;
    use std::os::windows::process::CommandExt;
    use std::path::Path;
    use std::process::{Command, Stdio};

    const CREATE_NO_WINDOW: u32 = 0x08000000;

    fn powershell(script: &str) -> Command {
        let mut cmd = Command::new("powershell.exe");
        cmd.args([
            "-NoProfile",
            "-NonInteractive",
            "-ExecutionPolicy",
            "Bypass",
            "-Command",
            script,
        ]);
        cmd.creation_flags(CREATE_NO_WINDOW);
        cmd
    }

    pub fn list_voices() -> Vec<Voice> {
        let script = "[Console]::OutputEncoding=[Text.Encoding]::UTF8; Add-Type -AssemblyName System.Speech; $s=New-Object System.Speech.Synthesis.SpeechSynthesizer; $s.GetInstalledVoices() | ForEach-Object { $i=$_.VoiceInfo; Write-Output ($i.Name + '|' + $i.Culture.Name) }; $s.Dispose()";
        let out = match powershell(script)
            .stdin(Stdio::null())
            .output()
        {
            Ok(o) => o,
            Err(_) => return Vec::new(),
        };
        let text = String::from_utf8_lossy(&out.stdout);
        let mut voices: Vec<Voice> = Vec::new();
        for line in text.lines() {
            let line = line.trim();
            let Some((name, locale)) = line.split_once('|') else {
                continue;
            };
            let name = name.trim();
            let locale = locale.trim();
            if name.is_empty() || !(locale.starts_with("zh") || locale.starts_with("en")) {
                continue;
            }
            if !voices.iter().any(|v| v.name == name) {
                voices.push(Voice {
                    name: name.to_string(),
                    locale: locale.to_string(),
                });
            }
        }
        sort_voices(&mut voices);
        voices
    }

    pub fn synthesize(
        text: &str,
        voice: Option<&str>,
        language: &str,
        out_path: &Path,
    ) -> Result<(), String> {
        let script = "[Console]::InputEncoding=[Text.Encoding]::UTF8; Add-Type -AssemblyName System.Speech; $s=New-Object System.Speech.Synthesis.SpeechSynthesizer; if($env:VOX_VOICE){ try { $s.SelectVoice($env:VOX_VOICE) } catch { } } elseif($env:VOX_LANG -like 'zh*'){ $v=$s.GetInstalledVoices() | Where-Object { $_.VoiceInfo.Culture.Name -like 'zh*' } | Select-Object -First 1; if($v){ $s.SelectVoice($v.VoiceInfo.Name) } }; $fmt=New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(22050,[System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen,[System.Speech.AudioFormat.AudioChannel]::Mono); $s.SetOutputToWaveFile($env:VOX_OUT,$fmt); $t=[Console]::In.ReadToEnd(); $s.Speak($t); $s.Dispose()";
        let mut cmd = powershell(script);
        cmd.env("VOX_OUT", out_path)
            .env("VOX_VOICE", voice.unwrap_or(""))
            .env("VOX_LANG", language)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped());
        let mut child = cmd
            .spawn()
            .map_err(|e| format!("启动系统语音合成失败: {e}"))?;
        if let Some(mut stdin) = child.stdin.take() {
            stdin
                .write_all(text.as_bytes())
                .map_err(|e| format!("写入合成文本失败: {e}"))?;
        }
        let output = child
            .wait_with_output()
            .map_err(|e| format!("等待语音合成失败: {e}"))?;
        if !output.status.success() {
            return Err(format!(
                "系统语音合成失败: {}",
                String::from_utf8_lossy(&output.stderr).trim()
            ));
        }
        if !out_path.is_file() {
            return Err("系统语音合成未生成音频文件".to_string());
        }
        Ok(())
    }

    pub fn reveal(path: &str) {
        let _ = Command::new("explorer.exe")
            .arg(format!("/select,{path}"))
            .spawn();
    }
}

pub fn list_voices() -> Vec<Voice> {
    imp::list_voices()
}

pub fn synthesize(
    text: &str,
    voice: Option<&str>,
    language: &str,
    out_path: &Path,
) -> Result<(), String> {
    imp::synthesize(text, voice, language, out_path)
}

pub fn reveal(path: &str) {
    imp::reveal(path);
}
