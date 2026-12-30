//! Qwen3-TTS Base zero-shot voice cloning (qwentts.cpp C ABI).
//!
//! The native library (`libqwen.dylib` / `qwen.dll`) is built from
//! `third_party/qwentts` by build.rs and loaded dynamically to avoid clashing
//! with whisper.cpp's own ggml copy linked into the binary.
//!
//! Enrollment extracts an ECAPA speaker embedding from the reference clip once
//! (`extract_voice_ref`), and synthesis conditions the model on that embedding
//! (x-vector clone). Optionally it can also pass the reference RVQ codes and
//! transcript (ICL mode) so the output follows the reference clip's rhythm and
//! intonation; x-vector mode remains the fallback when ICL is disabled or the
//! codes are unavailable.

use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;

use libloading::Library;
use tauri::{AppHandle, Manager};

pub const SR: u32 = 24000;
pub const TALKER_FILE: &str = "qwen-talker-1.7b-base-Q4_K_M.gguf";
pub const TOKENIZER_FILE: &str = "qwen-tokenizer-12hz-Q8_0.gguf";
pub const MODEL_FILES: [&str; 2] = [TALKER_FILE, TOKENIZER_FILE];
/// Speaker embedding length of the 1.7B Base talker (talker hidden size).
pub const SPK_DIM: usize = 2048;

const QT_ABI_VERSION: i32 = 6;
const QT_STATUS_CANCELLED: i32 = -5;

/// Expressive-parameter ranges exposed in settings.
pub const DEFAULT_TEMPERATURE: f32 = 0.9;
pub const MIN_TEMPERATURE: f32 = 0.5;
pub const MAX_TEMPERATURE: f32 = 1.2;
pub const DEFAULT_REPETITION_PENALTY: f32 = 1.05;
pub const MIN_REPETITION_PENALTY: f32 = 0.90;
pub const MAX_REPETITION_PENALTY: f32 = 1.20;
pub const DEFAULT_SUBTALKER_TEMPERATURE: f32 = 0.9;
pub const MIN_SUBTALKER_TEMPERATURE: f32 = 0.5;
pub const MAX_SUBTALKER_TEMPERATURE: f32 = 1.3;

#[cfg(target_os = "windows")]
const LIB_FILE: &str = "qwen.dll";
#[cfg(target_os = "macos")]
const LIB_FILE: &str = "libqwen.dylib";
#[cfg(not(any(target_os = "windows", target_os = "macos")))]
const LIB_FILE: &str = "libqwen.so";

#[repr(C)]
struct QtInitParams {
    abi_version: i32,
    talker_path: *const c_char,
    codec_path: *const c_char,
    use_fa: bool,
    clamp_fp16: bool,
    max_batch: i32,
    codec_chunk_sec: f32,
    device: *const c_char,
}

#[repr(C)]
struct QtAudio {
    samples: *mut f32,
    n_samples: c_int,
    sample_rate: c_int,
    channels: c_int,
}

#[repr(C)]
struct QtVoiceRef {
    ref_spk_emb: *mut f32,
    ref_spk_dim: c_int,
    ref_codes: *mut i32,
    ref_t: c_int,
    num_codebooks: c_int,
}

type QtCancelCb = Option<unsafe extern "C" fn(*mut c_void) -> bool>;
type QtAudioChunkCb = Option<unsafe extern "C" fn(*const f32, c_int, *mut c_void) -> bool>;

#[repr(C)]
struct QtTtsParams {
    abi_version: i32,
    text: *const c_char,
    lang: *const c_char,
    instruct: *const c_char,
    speaker: *const c_char,
    ref_audio_24k: *const f32,
    ref_n_samples: c_int,
    ref_text: *const c_char,
    seed: i64,
    max_new_tokens: c_int,
    temperature: f32,
    top_k: c_int,
    top_p: f32,
    repetition_penalty: f32,
    subtalker_temperature: f32,
    subtalker_top_k: c_int,
    subtalker_top_p: f32,
    dump_dir: *const c_char,
    cancel: QtCancelCb,
    cancel_user_data: *mut c_void,
    on_chunk: QtAudioChunkCb,
    on_chunk_user_data: *mut c_void,
    ref_spk_emb: *const f32,
    ref_spk_dim: c_int,
    ref_codes: *const i32,
    ref_t: c_int,
}

#[repr(C)]
struct QtContext {
    _private: [u8; 0],
}

struct Api {
    _lib: Library,
    qt_init_default_params: unsafe extern "C" fn(*mut QtInitParams),
    qt_init: unsafe extern "C" fn(*const QtInitParams) -> *mut QtContext,
    qt_free: unsafe extern "C" fn(*mut QtContext),
    qt_last_error: unsafe extern "C" fn() -> *const c_char,
    qt_extract_voice_ref:
        unsafe extern "C" fn(*mut QtContext, *const f32, c_int, *mut QtVoiceRef) -> c_int,
    qt_voice_ref_free: unsafe extern "C" fn(*mut QtVoiceRef),
    qt_tts_default_params: unsafe extern "C" fn(*mut QtTtsParams),
    qt_synthesize: unsafe extern "C" fn(*mut QtContext, *const QtTtsParams, *mut QtAudio) -> c_int,
    // Only the buffered (test-only) synthesize path allocates a QtAudio.
    #[allow(dead_code)]
    qt_audio_free: unsafe extern "C" fn(*mut QtAudio),
}

static API: OnceLock<Api> = OnceLock::new();

unsafe fn symbol<T: Copy>(lib: &Library, name: &[u8]) -> Result<T, String> {
    let sym = lib.get::<T>(name).map_err(|e| {
        format!(
            "加载 Qwen3-TTS 运行库符号失败（{}）: {e}",
            String::from_utf8_lossy(name)
        )
    })?;
    Ok(*sym)
}

fn load_library(path: &Path) -> Result<Library, String> {
    #[cfg(target_os = "windows")]
    {
        use libloading::os::windows::{Library as WinLibrary, LOAD_WITH_ALTERED_SEARCH_PATH};
        let lib = unsafe { WinLibrary::load_with_flags(path, LOAD_WITH_ALTERED_SEARCH_PATH) }
            .map_err(|e| format!("加载 Qwen3-TTS 运行库失败: {e}"))?;
        Ok(lib.into())
    }
    #[cfg(not(target_os = "windows"))]
    unsafe {
        Library::new(path).map_err(|e| format!("加载 Qwen3-TTS 运行库失败: {e}"))
    }
}

impl Api {
    fn load(app: Option<&AppHandle>) -> Result<Self, String> {
        let path = find_library(app).ok_or_else(|| {
            "找不到 Qwen3-TTS 运行库（qwen3tts-lib），请重新安装或重新构建应用".to_string()
        })?;
        let lib = load_library(&path)?;
        unsafe {
            Ok(Self {
                qt_init_default_params: symbol(&lib, b"qt_init_default_params\0")?,
                qt_init: symbol(&lib, b"qt_init\0")?,
                qt_free: symbol(&lib, b"qt_free\0")?,
                qt_last_error: symbol(&lib, b"qt_last_error\0")?,
                qt_extract_voice_ref: symbol(&lib, b"qt_extract_voice_ref\0")?,
                qt_voice_ref_free: symbol(&lib, b"qt_voice_ref_free\0")?,
                qt_tts_default_params: symbol(&lib, b"qt_tts_default_params\0")?,
                qt_synthesize: symbol(&lib, b"qt_synthesize\0")?,
                qt_audio_free: symbol(&lib, b"qt_audio_free\0")?,
                _lib: lib,
            })
        }
    }
}

fn api(app: Option<&AppHandle>) -> Result<&'static Api, String> {
    if let Some(api) = API.get() {
        return Ok(api);
    }
    let loaded = Api::load(app)?;
    let _ = API.set(loaded);
    API.get()
        .ok_or_else(|| "Qwen3-TTS 运行库加载失败".to_string())
}

fn find_library(app: Option<&AppHandle>) -> Option<PathBuf> {
    let mut dirs: Vec<PathBuf> = Vec::new();
    if let Ok(dir) = std::env::var("VOX_FLOW_QWEN3TTS_LIB_DIR") {
        dirs.push(PathBuf::from(dir));
    }
    if let Some(dir) = app.and_then(|a| a.path().resource_dir().ok()) {
        dirs.push(dir.join("qwen3tts-lib"));
        dirs.push(dir);
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            dirs.push(dir.join("qwen3tts-lib"));
            dirs.push(dir.to_path_buf());
            dirs.push(dir.join("../Resources/qwen3tts-lib"));
        }
    }
    dirs.push(crate::state::repo_root().join("models/qwen3tts-lib"));
    dirs.into_iter()
        .map(|d| d.join(LIB_FILE))
        .find(|p| p.is_file())
}

pub struct Engine {
    api: &'static Api,
    ctx: *mut QtContext,
    _talker: CString,
    _codec: CString,
}

// qt_synthesize is thread safe and takes &mut through our AppState mutex.
unsafe impl Send for Engine {}

impl Drop for Engine {
    fn drop(&mut self) {
        if !self.ctx.is_null() {
            unsafe { (self.api.qt_free)(self.ctx) };
        }
    }
}

impl Engine {
    pub fn load(app: Option<&AppHandle>, dir: &Path) -> Result<Self, String> {
        let api = api(app)?;
        let talker = path_to_cstring(&dir.join(TALKER_FILE))?;
        let codec = path_to_cstring(&dir.join(TOKENIZER_FILE))?;
        let mut params: QtInitParams = unsafe { std::mem::zeroed() };
        unsafe { (api.qt_init_default_params)(&mut params) };
        params.abi_version = QT_ABI_VERSION;
        params.talker_path = talker.as_ptr();
        params.codec_path = codec.as_ptr();
        let ctx = unsafe { (api.qt_init)(&params) };
        if ctx.is_null() {
            return Err(last_error(api, "加载 Qwen3-TTS 模型失败"));
        }
        Ok(Self {
            api,
            ctx,
            _talker: talker,
            _codec: codec,
        })
    }

    /// Extract the 2048-dim ECAPA speaker embedding from 24 kHz mono PCM.
    #[cfg(test)]
    pub fn extract_voice_ref(&mut self, pcm: &[f32]) -> Result<Vec<f32>, String> {
        Ok(self.extract_voice_ref_full(pcm)?.spk_emb)
    }

    /// Extract both the speaker embedding and the reference RVQ codes (for
    /// ICL mode) from 24 kHz mono PCM.
    pub fn extract_voice_ref_full(&mut self, pcm: &[f32]) -> Result<VoiceRef, String> {
        if pcm.is_empty() {
            return Err("参考音频为空".to_string());
        }
        let mut out: QtVoiceRef = unsafe { std::mem::zeroed() };
        let rc = unsafe {
            (self.api.qt_extract_voice_ref)(self.ctx, pcm.as_ptr(), pcm.len() as c_int, &mut out)
        };
        if rc != 0 {
            return Err(last_error(self.api, "提取参考音色失败"));
        }
        let dim = out.ref_spk_dim.max(0) as usize;
        let spk_emb = if out.ref_spk_emb.is_null() || dim == 0 {
            Vec::new()
        } else {
            unsafe { std::slice::from_raw_parts(out.ref_spk_emb, dim) }.to_vec()
        };
        let num_codebooks = out.num_codebooks.max(0);
        let ref_t = out.ref_t.max(0);
        let code_len = num_codebooks as usize * ref_t as usize;
        let codes = if out.ref_codes.is_null() || code_len == 0 {
            Vec::new()
        } else {
            unsafe { std::slice::from_raw_parts(out.ref_codes, code_len) }.to_vec()
        };
        unsafe { (self.api.qt_voice_ref_free)(&mut out) };
        if spk_emb.is_empty() {
            return Err("提取参考音色失败：音色向量为空".to_string());
        }
        Ok(VoiceRef {
            spk_emb,
            codes,
            ref_t,
            num_codebooks,
        })
    }

    #[cfg(test)]
    /// Zero-shot synthesis in x-vector only mode. Returns 24 kHz mono PCM.
    pub fn synthesize(
        &mut self,
        text: &str,
        language: &str,
        spk_emb: &[f32],
    ) -> Result<Vec<f32>, String> {
        if spk_emb.is_empty() {
            return Err("音色向量为空，请重新录入音色".to_string());
        }
        let text_c = CString::new(text).map_err(|_| "待合成文本包含非法字符".to_string())?;
        let lang = lang_name(language);
        let lang_c = CString::new(lang).map_err(|_| "语言参数非法".to_string())?;
        let mut params: QtTtsParams = unsafe { std::mem::zeroed() };
        unsafe { (self.api.qt_tts_default_params)(&mut params) };
        params.abi_version = QT_ABI_VERSION;
        params.text = text_c.as_ptr();
        params.lang = lang_c.as_ptr();
        params.ref_spk_emb = spk_emb.as_ptr();
        params.ref_spk_dim = spk_emb.len() as c_int;
        params.seed = -1;
        params.max_new_tokens = max_new_tokens(text);
        let mut out: QtAudio = unsafe { std::mem::zeroed() };
        let rc = unsafe { (self.api.qt_synthesize)(self.ctx, &params, &mut out) };
        if rc != 0 {
            return Err(last_error(self.api, "Qwen3-TTS 合成失败"));
        }
        let n = out.n_samples.max(0) as usize;
        let samples = if out.samples.is_null() || n == 0 {
            Vec::new()
        } else {
            unsafe { std::slice::from_raw_parts(out.samples, n) }.to_vec()
        };
        if out.sample_rate > 0 && out.sample_rate as u32 != SR {
            unsafe { (self.api.qt_audio_free)(&mut out) };
            return Err(format!("Qwen3-TTS 输出采样率异常: {}Hz", out.sample_rate));
        }
        unsafe { (self.api.qt_audio_free)(&mut out) };
        if samples.is_empty() {
            return Err("Qwen3-TTS 合成结果为空".to_string());
        }
        Ok(samples)
    }

    /// Zero-shot synthesis in x-vector only mode, streaming audio to
    /// `on_chunk` as the model generates it (one codec frame, ~80 ms of 24 kHz
    /// mono PCM, per call). `on_chunk` runs on the library's compute worker
    /// thread: it must not call back into the qwen API and should not block.
    /// Returns `Ok(true)` when the whole text was synthesized, `Ok(false)`
    /// when synthesis was aborted (`on_chunk` returned `false` or `stopped`
    /// was set).
    pub fn synthesize_stream<F>(
        &mut self,
        text: &str,
        language: &str,
        spk_emb: &[f32],
        sampling: &Sampling,
        icl: Option<IclRef<'_>>,
        stopped: &AtomicBool,
        on_chunk: F,
    ) -> Result<bool, String>
    where
        F: FnMut(&[f32]) -> bool,
    {
        if spk_emb.is_empty() {
            return Err("音色向量为空，请重新录入音色".to_string());
        }
        let text_c = CString::new(text).map_err(|_| "待合成文本包含非法字符".to_string())?;
        let lang = lang_name(language);
        let lang_c = CString::new(lang).map_err(|_| "语言参数非法".to_string())?;
        let icl_text_c = match &icl {
            Some(icl) => {
                Some(CString::new(icl.ref_text).map_err(|_| "参考文本包含非法字符".to_string())?)
            }
            None => None,
        };
        let mut params: QtTtsParams = unsafe { std::mem::zeroed() };
        unsafe { (self.api.qt_tts_default_params)(&mut params) };
        params.abi_version = QT_ABI_VERSION;
        params.text = text_c.as_ptr();
        params.lang = lang_c.as_ptr();
        params.ref_spk_emb = spk_emb.as_ptr();
        params.ref_spk_dim = spk_emb.len() as c_int;
        params.seed = -1;
        params.max_new_tokens = max_new_tokens(text);
        sampling.apply(&mut params);
        if let (Some(icl), Some(ref_text_c)) = (&icl, &icl_text_c) {
            if !icl.codes.is_empty() && icl.ref_t > 0 {
                params.ref_codes = icl.codes.as_ptr();
                params.ref_t = icl.ref_t;
                params.ref_text = ref_text_c.as_ptr();
            }
        }
        let mut on_chunk = on_chunk;
        params.cancel = Some(cancel_trampoline);
        params.cancel_user_data = stopped as *const AtomicBool as *mut c_void;
        params.on_chunk = Some(chunk_trampoline::<F>);
        params.on_chunk_user_data = &mut on_chunk as *mut F as *mut c_void;
        let mut out: QtAudio = unsafe { std::mem::zeroed() };
        let rc = unsafe { (self.api.qt_synthesize)(self.ctx, &params, &mut out) };
        if rc == QT_STATUS_CANCELLED {
            return Ok(false);
        }
        if rc != 0 {
            return Err(last_error(self.api, "Qwen3-TTS 合成失败"));
        }
        Ok(!stopped.load(Ordering::Relaxed))
    }
}

unsafe extern "C" fn cancel_trampoline(user_data: *mut c_void) -> bool {
    if user_data.is_null() {
        return false;
    }
    let stopped = &*(user_data as *const AtomicBool);
    stopped.load(Ordering::Relaxed)
}

unsafe extern "C" fn chunk_trampoline<F: FnMut(&[f32]) -> bool>(
    samples: *const f32,
    n_samples: c_int,
    user_data: *mut c_void,
) -> bool {
    if user_data.is_null() || samples.is_null() || n_samples <= 0 {
        return true;
    }
    let cb = &mut *(user_data as *mut F);
    let slice = std::slice::from_raw_parts(samples, n_samples as usize);
    cb(slice)
}

fn path_to_cstring(path: &Path) -> Result<CString, String> {
    CString::new(path.to_string_lossy().as_bytes().to_vec())
        .map_err(|_| "模型路径包含非法字符".to_string())
}

fn last_error(api: &Api, fallback: &str) -> String {
    let ptr = unsafe { (api.qt_last_error)() };
    if ptr.is_null() {
        return fallback.to_string();
    }
    let msg = unsafe { CStr::from_ptr(ptr) }
        .to_string_lossy()
        .trim()
        .to_string();
    if msg.is_empty() {
        fallback.to_string()
    } else {
        msg
    }
}

fn lang_name(language: &str) -> &'static str {
    let l = language.to_ascii_lowercase();
    if l.starts_with("zh") {
        "chinese"
    } else if l.starts_with("en") {
        "english"
    } else {
        "auto"
    }
}

/// Sampling configuration for Qwen3-TTS. Defaults match the upstream reference
/// (`third_party/qwentts/src/sampling-defaults.h`). The talker stack samples
/// the semantic codes; the sub-talker samples the acoustic codes that carry
/// much of the pitch / energy variation, so its settings have the largest
/// effect on how lively the prosody sounds.
#[derive(Debug, Clone, Copy)]
pub struct Sampling {
    pub temperature: f32,
    pub top_k: i32,
    pub top_p: f32,
    pub repetition_penalty: f32,
    pub subtalker_temperature: f32,
    pub subtalker_top_k: i32,
    pub subtalker_top_p: f32,
}

impl Default for Sampling {
    fn default() -> Self {
        Self {
            temperature: DEFAULT_TEMPERATURE,
            top_k: 50,
            top_p: 1.0,
            repetition_penalty: DEFAULT_REPETITION_PENALTY,
            subtalker_temperature: DEFAULT_SUBTALKER_TEMPERATURE,
            subtalker_top_k: 50,
            subtalker_top_p: 1.0,
        }
    }
}

impl Sampling {
    fn apply(&self, params: &mut QtTtsParams) {
        let or = |v: f32, default: f32| if v.is_finite() { v } else { default };
        params.temperature = or(self.temperature, 0.9).clamp(0.0, 2.0);
        params.top_k = self.top_k.max(1);
        params.top_p = or(self.top_p, 1.0).clamp(0.0, 1.0);
        params.repetition_penalty = or(self.repetition_penalty, 1.05).clamp(0.8, 1.5);
        params.subtalker_temperature = or(self.subtalker_temperature, 0.9).clamp(0.0, 2.0);
        params.subtalker_top_k = self.subtalker_top_k.max(1);
        params.subtalker_top_p = or(self.subtalker_top_p, 1.0).clamp(0.0, 1.0);
    }
}

/// Voice-clone conditioning extracted from a reference clip: the speaker
/// embedding always; the reference RVQ codes are used for ICL mode.
pub struct VoiceRef {
    pub spk_emb: Vec<f32>,
    pub codes: Vec<i32>,
    pub ref_t: i32,
    pub num_codebooks: i32,
}

/// Optional in-context-learning reference: the transcript plus the RVQ codes
/// from [`Engine::extract_voice_ref_full`]. Passing these lets the model follow
/// the reference clip's rhythm and intonation instead of only its timbre.
pub struct IclRef<'a> {
    pub codes: &'a [i32],
    pub ref_t: i32,
    pub ref_text: &'a str,
}

/// Cap the autoregressive decode so a degenerate sample cannot run away to
/// the CLI's 2048-frame (164 s) limit.
fn max_new_tokens(text: &str) -> c_int {
    let zh = text.chars().filter(|c| !c.is_ascii()).count();
    let en = text.chars().filter(|c| c.is_ascii_alphanumeric()).count();
    let frames = 24 + zh * 6 + en * 2;
    frames.clamp(48, 1024) as c_int
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn language_mapping() {
        assert_eq!(lang_name("zh"), "chinese");
        assert_eq!(lang_name("zh-CN"), "chinese");
        assert_eq!(lang_name("en"), "english");
        assert_eq!(lang_name("fr"), "auto");
    }

    #[test]
    fn token_cap_bounds() {
        assert_eq!(max_new_tokens("谢谢。"), 48);
        assert!(max_new_tokens("你好，欢迎使用 Vox Flow。今天天气不错，我们出去走走吧。") > 100);
        assert_eq!(max_new_tokens(&"字".repeat(500)), 1024);
    }

    #[test]
    fn qwen3_synthesize_local() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let dir = root.join("models/qwen3tts");
        if !qwen3tts_dir_has_models(&dir) {
            eprintln!("skip: qwen3tts models missing");
            return;
        }
        let ref_path = root.join("samples/my_voice.wav");
        if !ref_path.is_file() {
            eprintln!("skip: reference audio missing");
            return;
        }
        let (mono, rate) = crate::stt::decode_mono(&ref_path).expect("decode ref");
        let pcm = if rate == SR {
            mono
        } else {
            crate::resample::resample_sinc(&mono, rate, SR)
        };
        let mut engine = Engine::load(None, &dir).expect("load qwen3 engine");
        let emb = engine.extract_voice_ref(&pcm).expect("extract spk");
        assert_eq!(emb.len(), SPK_DIM);
        let t0 = std::time::Instant::now();
        let wav = engine
            .synthesize("你好，欢迎使用 Vox Flow。", "zh", &emb)
            .expect("synthesize");
        let dur = wav.len() as f32 / SR as f32;
        println!(
            "qwen3 synth: {dur:.2}s audio in {:.2}s ({} samples)",
            t0.elapsed().as_secs_f32(),
            wav.len()
        );
        assert!(dur > 0.5, "audio too short: {dur}s");
        assert!(wav.iter().all(|v| v.is_finite()));
        assert!(wav.iter().any(|v| v.abs() > 0.01), "audio is silent");
    }

    #[test]
    fn qwen3_synthesize_stream_local() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let dir = root.join("models/qwen3tts");
        if !qwen3tts_dir_has_models(&dir) {
            eprintln!("skip: qwen3tts models missing");
            return;
        }
        let ref_path = root.join("samples/my_voice.wav");
        if !ref_path.is_file() {
            eprintln!("skip: reference audio missing");
            return;
        }
        let (mono, rate) = crate::stt::decode_mono(&ref_path).expect("decode ref");
        let pcm = if rate == SR {
            mono
        } else {
            crate::resample::resample_sinc(&mono, rate, SR)
        };
        let mut engine = Engine::load(None, &dir).expect("load qwen3 engine");
        let emb = engine.extract_voice_ref(&pcm).expect("extract spk");

        let stopped = AtomicBool::new(false);
        let t0 = std::time::Instant::now();
        let mut chunks: Vec<Vec<f32>> = Vec::new();
        let mut first_chunk_at: Option<std::time::Duration> = None;
        let completed = engine
            .synthesize_stream(
                "你好，欢迎使用 Vox Flow。",
                "zh",
                &emb,
                &Sampling::default(),
                None,
                &stopped,
                |c| {
                    if first_chunk_at.is_none() {
                        first_chunk_at = Some(t0.elapsed());
                    }
                    chunks.push(c.to_vec());
                    true
                },
            )
            .expect("stream synthesize");
        let total_elapsed = t0.elapsed();
        assert!(completed, "stream should complete");
        let total: usize = chunks.iter().map(|c| c.len()).sum();
        let dur = total as f32 / SR as f32;
        println!(
            "qwen3 stream: {dur:.2}s audio in {} chunks, first chunk at {:.2}s, total {:.2}s",
            chunks.len(),
            first_chunk_at.unwrap_or_default().as_secs_f32(),
            total_elapsed.as_secs_f32()
        );
        assert!(chunks.len() > 1, "expected multiple streamed chunks");
        assert!(dur > 0.5, "audio too short: {dur}s");
        assert!(chunks.iter().flatten().all(|v| v.is_finite()));

        // Aborting after the first chunk cancels synthesis.
        let stopped = AtomicBool::new(false);
        let mut got = 0usize;
        let completed = engine
            .synthesize_stream(
                "你好，欢迎使用 Vox Flow。",
                "zh",
                &emb,
                &Sampling::default(),
                None,
                &stopped,
                |_| {
                    got += 1;
                    false
                },
            )
            .expect("stream synthesize abort");
        assert!(!completed, "abort should report incomplete");
        assert_eq!(got, 1, "abort should stop after the first chunk");
    }

    fn qwen3tts_dir_has_models(dir: &Path) -> bool {
        MODEL_FILES.iter().all(|f| dir.join(f).is_file())
    }
}
