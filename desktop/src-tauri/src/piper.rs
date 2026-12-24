//! Optional Piper ONNX TTS engine (phonemization + VITS inference).
//!
//! The engine is optional; system TTS (`say` / SAPI) remains the default.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Mutex;

use espeak_rs::text_to_phonemes;
use ort::session::builder::AutoDevicePolicy;
use ort::session::Session;
use ort::value::Tensor;

pub use crate::piper_store::{
    configure_espeak_data, delete_model, download_preset, install_model_file, list_models,
    list_presets, model_files, PiperModelSummary, PiperPresetInfo,
};
use crate::piper_store::{read_config, ModelConfig};

const BOS: &str = "^";
const EOS: &str = "$";
const PAD: &str = "_";

pub struct Engine {
    _env: ort::environment::Environment,
    session: Session,
    config: ModelConfig,
}

impl Engine {
    pub fn load(onnx_path: &Path, config_path: &Path) -> Result<Self, String> {
        let config = read_config(config_path)?;
        let threads = std::thread::available_parallelism()
            .map(|n| n.get().clamp(2, 8))
            .unwrap_or(4);
        let env = crate::onnx::env()?;
        let session = Session::builder(&env)
            .map_err(|e| format!("创建 ONNX 会话失败: {e}"))?
            .with_auto_device(AutoDevicePolicy::PreferCPU)
            .map_err(|e| format!("设置 CPU 执行设备失败: {e}"))?
            .with_intra_threads(threads)
            .map_err(|e| format!("设置 ONNX 线程失败: {e}"))?
            .commit_from_file(onnx_path)
            .map_err(|e| format!("加载 Piper 模型失败: {e}"))?;
        Ok(Self {
            _env: env,
            session,
            config,
        })
    }

    /// Synthesize speech; returns mono f32 PCM and its sample rate.
    pub fn synthesize(&mut self, text: &str) -> Result<(Vec<f32>, u32), String> {
        let sentences = phonemize(text, &self.config.espeak.voice)?;
        let phonemes = sentences.join(" ");
        if phonemes.trim().is_empty() {
            return Err("文本无法转换为音素".to_string());
        }
        let ids = phonemes_to_ids(&self.config, &phonemes);
        self.run_ids(ids)
    }

    fn run_ids(&mut self, ids: Vec<i64>) -> Result<(Vec<f32>, u32), String> {
        let len = ids.len();
        if len == 0 {
            return Err("音素为空".to_string());
        }

        let input_t = Tensor::from_array((vec![1i64, len as i64], ids))
            .map_err(|e| format!("构造输入张量失败: {e}"))?;
        let lengths_t = Tensor::from_array((vec![1i64], vec![len as i64]))
            .map_err(|e| format!("构造长度张量失败: {e}"))?;
        let inf = &self.config.inference;
        let scales_t = Tensor::from_array((
            vec![3i64],
            vec![inf.noise_scale, inf.length_scale, inf.noise_w],
        ))
        .map_err(|e| format!("构造参数张量失败: {e}"))?;

        let outputs = if self.config.num_speakers.max(1) > 1 {
            let sid_t = Tensor::from_array((vec![1i64], vec![0i64]))
                .map_err(|e| format!("构造说话人张量失败: {e}"))?;
            self.session.run(ort::inputs![
                "input" => input_t,
                "input_lengths" => lengths_t,
                "scales" => scales_t,
                "sid" => sid_t,
            ])
        } else {
            self.session.run(ort::inputs![
                "input" => input_t,
                "input_lengths" => lengths_t,
                "scales" => scales_t,
            ])
        }
        .map_err(|e| format!("Piper 推理失败: {e}"))?;

        let output = &outputs["output"];
        let (_, audio) = output
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("读取合成音频失败: {e}"))?;
        if audio.is_empty() {
            return Err("Piper 未生成音频".to_string());
        }
        Ok((audio.to_vec(), self.config.audio.sample_rate))
    }
}

/// eSpeak-ng keeps global state and is not thread-safe; serialize phonemization.
fn phonemize(text: &str, voice: &str) -> Result<Vec<String>, String> {
    static LOCK: Mutex<()> = Mutex::new(());
    let _guard = LOCK.lock().map_err(|_| "音素转换状态异常".to_string())?;
    text_to_phonemes(text, voice, None).map_err(|e| format!("音素转换失败: {e}"))
}

fn first_id(map: &HashMap<String, Vec<i64>>, key: &str) -> Option<i64> {
    map.get(key).and_then(|v| v.first().copied())
}

fn phonemes_to_ids(config: &ModelConfig, phonemes: &str) -> Vec<i64> {
    let map = &config.phoneme_id_map;
    let pad_id = first_id(map, PAD).unwrap_or(0);
    let bos_id = first_id(map, BOS).unwrap_or(0);
    let eos_id = first_id(map, EOS).unwrap_or(0);

    // Some Piper voices use multi-codepoint phoneme keys (e.g. "aɪ", "eɪ");
    // match the longest key first at each position.
    let mut keys: Vec<(&str, i64)> = map
        .iter()
        .filter_map(|(k, v)| v.first().map(|id| (k.as_str(), *id)))
        .collect();
    keys.sort_by(|a, b| b.0.chars().count().cmp(&a.0.chars().count()));

    let mut ids = Vec::with_capacity((phonemes.chars().count() + 1) * 2);
    ids.push(bos_id);
    let mut pos = 0;
    while pos < phonemes.len() {
        let rest = &phonemes[pos..];
        let mut matched: Option<(usize, i64)> = None;
        for (key, id) in &keys {
            if rest.starts_with(key) {
                matched = Some((key.len(), *id));
                break;
            }
        }
        if let Some((len, id)) = matched {
            ids.push(id);
            ids.push(pad_id);
            pos += len;
        } else {
            // Skip an unmapped character (e.g. unsupported symbol).
            let ch = rest.chars().next().unwrap();
            pos += ch.len_utf8();
        }
    }
    ids.push(eos_id);
    ids
}

#[cfg(test)]
#[path = "piper_tests.rs"]
mod tests;
