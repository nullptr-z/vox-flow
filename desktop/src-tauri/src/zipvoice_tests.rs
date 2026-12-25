use super::*;
use std::path::PathBuf;
use std::time::Instant;

fn project_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn model_dir() -> Option<PathBuf> {
    if let Ok(dir) = std::env::var("VOX_FLOW_ZIPVOICE_DIR") {
        let p = PathBuf::from(dir);
        if MODEL_FILES.iter().all(|f| p.join(f).is_file()) {
            return Some(p);
        }
    }
    let p = project_root().join("models/zipvoice");
    if MODEL_FILES.iter().all(|f| p.join(f).is_file()) {
        return Some(p);
    }
    None
}

#[test]
fn number_normalization_zh() {
    assert_eq!(normalize_digits("1987年", true), "一九八七年");
    assert_eq!(normalize_digits("36年前", true), "三十六年前");
    assert_eq!(normalize_digits("1001", true), "一千零一");
    assert_eq!(normalize_digits("100000001", true), "一亿零一");
    assert_eq!(normalize_digits("3.14", true), "三点一四");
    assert_eq!(normalize_digits("50%", true), "百分之五十");
    assert_eq!(normalize_digits("2025年1月2日", true), "二零二五年一月二日");
    assert_eq!(normalize_digits("2025-01", true), "二千零二十五-零一");
}

#[test]
fn number_normalization_en() {
    assert_eq!(normalize_digits("36", false), "thirty six");
    assert_eq!(normalize_digits("1987", false), "one thousand nine hundred eighty seven");
    assert_eq!(normalize_digits("3.5", false), "three point five");
}

#[test]
fn text_chunking() {
    let chunks = chunk_text("你好，世界。今天天气很好，我们出去走走吧！", true);
    assert!(!chunks.is_empty());
    assert!(chunks.iter().all(|c| !c.is_empty()));
}

#[test]
fn zipvoice_synthesize_local() {
    let Some(dir) = model_dir() else {
        eprintln!("skip: ZipVoice model missing");
        return;
    };
    let ref_wav = dir.join("test_wavs/leijun-1.wav");
    if !ref_wav.is_file() {
        eprintln!("skip: ZipVoice test wav missing");
        return;
    }
    let ref_text = "那还是三十六年前, 一九八七年. 我呢考上了武汉大学的计算机系.";
    let (mono, rate) = crate::stt::decode_mono(&ref_wav).expect("decode reference");
    let pcm = if rate == SR {
        mono
    } else {
        crate::resample::resample_sinc(&mono, rate, SR)
    };
    let t0 = Instant::now();
    let mut engine = Engine::load(&dir).expect("load zipvoice");
    println!("load: {:.2}s", t0.elapsed().as_secs_f32());
    let prompt_tokens = engine.tokenize_text(ref_text, true);
    println!("prompt tokens: {}", prompt_tokens.len());
    assert!(!prompt_tokens.is_empty());

    let text = "小米的价值观是真诚, 热爱. 真诚，就是不欺人也不自欺. 热爱, 就是全心投入并享受其中.";
    let t1 = Instant::now();
    let wav = engine.synthesize(text, ref_text, &pcm, "zh").expect("synth");
    let dur = wav.len() as f32 / SR as f32;
    println!(
        "synth {:.2}s audio in {:.2}s",
        dur,
        t1.elapsed().as_secs_f32()
    );
    assert!(dur > 1.0);
    assert!(wav.iter().all(|v| v.is_finite()));
    let rms = (wav.iter().map(|v| v * v).sum::<f32>() / wav.len() as f32).sqrt();
    println!("rms: {rms:.3}");
    assert!(rms > 0.01);

    let out_path = std::env::temp_dir().join("voxflow_zipvoice_test.wav");
    crate::clone::write_wav(&out_path, &wav, SR).expect("write wav");
    let whisper = project_root().join("models/whisper-cpp/ggml-medium-q5_0.bin");
    if whisper.is_file() {
        let tr = crate::stt::transcribe_file(&whisper, &out_path, "zh").expect("transcribe");
        println!("roundtrip: {}", tr.text);
        assert!(tr.text.contains("小米"), "unexpected roundtrip: {}", tr.text);
    }
}

#[test]
fn zipvoice_synthesize_english_local() {
    let Some(dir) = model_dir() else {
        eprintln!("skip: ZipVoice model missing");
        return;
    };
    let ref_wav = dir.join("test_wavs/leijun-1.wav");
    if !ref_wav.is_file() {
        eprintln!("skip: ZipVoice test wav missing");
        return;
    }
    let ref_text = "那还是三十六年前, 一九八七年. 我呢考上了武汉大学的计算机系.";
    let (mono, rate) = crate::stt::decode_mono(&ref_wav).expect("decode reference");
    let pcm = if rate == SR {
        mono
    } else {
        crate::resample::resample_sinc(&mono, rate, SR)
    };
    let mut engine = Engine::load(&dir).expect("load zipvoice");
    let text = "Hello, this is a local voice cloning test. It should work properly.";
    let wav = engine.synthesize(text, ref_text, &pcm, "en").expect("synth en");
    let dur = wav.len() as f32 / SR as f32;
    println!("en synth: {dur:.2}s");
    assert!(dur > 1.0);
    let rms = (wav.iter().map(|v| v * v).sum::<f32>() / wav.len() as f32).sqrt();
    assert!(rms > 0.01);
    let out_path = std::env::temp_dir().join("voxflow_zipvoice_test_en.wav");
    crate::clone::write_wav(&out_path, &wav, SR).expect("write wav");
    let whisper = project_root().join("models/whisper-cpp/ggml-medium-q5_0.bin");
    if whisper.is_file() {
        let tr = crate::stt::transcribe_file(&whisper, &out_path, "en").expect("transcribe");
        println!("en roundtrip: {}", tr.text);
        let lower = tr.text.to_lowercase();
        assert!(
            lower.contains("local") || lower.contains("cloning") || lower.contains("properly"),
            "unexpected en roundtrip: {}",
            tr.text
        );
    }
}
