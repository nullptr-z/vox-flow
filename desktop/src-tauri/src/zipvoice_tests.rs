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
fn digits_and_english_preserved() {
    assert_eq!(
        normalize_tts_text("1987年 3.14 50%，Hello World！"),
        "1987年 3.14 50%,Hello World!"
    );
}

#[test]
fn digits_are_read_from_lexicon() {
    let mut lex = HashMap::new();
    for (i, key) in ["零", "一", "二", "三", "四", "五", "六", "七", "八", "九"]
        .iter()
        .enumerate()
    {
        lex.insert(key.to_string(), vec![i as i64]);
    }
    for (i, key) in [
        "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    ]
    .iter()
    .enumerate()
    {
        lex.insert(key.to_string(), vec![100 + i as i64]);
    }
    let mut ids = Vec::new();
    push_digit_phones("2025年", true, &lex, &mut ids);
    assert_eq!(ids, vec![2, 0, 2, 5]);
    ids.clear();
    push_digit_phones("1987", false, &lex, &mut ids);
    assert_eq!(ids, vec![101, 109, 108, 107]);
    ids.clear();
    push_digit_phones("３６", true, &lex, &mut ids);
    assert_eq!(ids, vec![3, 6]);
}

#[test]
fn speed_compensation_scales_target_frames() {
    // Same numbers as the 13.6s reference profile (1278 frames / 123 tokens).
    let base = compensated_speed(1278, 123, 18, 1.0);
    assert!((base - 1.0).abs() < 0.01, "base = {base}");
    let slow = compensated_speed(1278, 123, 18, 0.8);
    assert!(slow < 1.0, "slow = {slow}");
    let fast = compensated_speed(1278, 123, 18, 1.1);
    assert!(fast > 1.0, "fast = {fast}");
    // Desired target frames: 188 / 0.8 = 235 at speed 0.8.
    let a = (1278.0 / 123.0) * (123.0 + 18.0);
    let total = (a / slow).ceil() as usize;
    assert_eq!(total - 1278, 235);
}

#[test]
fn text_chunking() {
    let chunks = chunk_text("你好，世界。今天天气很好，我们出去走走吧！");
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
    let wav = engine
        .synthesize(text, ref_text, &pcm, "zh", DEFAULT_SPEED, DEFAULT_GUIDANCE)
        .expect("synth");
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
        let tr = crate::stt::transcribe_file(
            &whisper,
            &out_path,
            "zh",
            &crate::hotwords::HotwordSet::empty(),
            None,
        )
        .expect("transcribe");
        println!("roundtrip: {}", tr.text);
        assert!(
            tr.text.contains("小米"),
            "unexpected roundtrip: {}",
            tr.text
        );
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
    let wav = engine
        .synthesize(text, ref_text, &pcm, "en", DEFAULT_SPEED, DEFAULT_GUIDANCE)
        .expect("synth en");
    let dur = wav.len() as f32 / SR as f32;
    println!("en synth: {dur:.2}s");
    assert!(dur > 1.0);
    let rms = (wav.iter().map(|v| v * v).sum::<f32>() / wav.len() as f32).sqrt();
    assert!(rms > 0.01);
    let out_path = std::env::temp_dir().join("voxflow_zipvoice_test_en.wav");
    crate::clone::write_wav(&out_path, &wav, SR).expect("write wav");
    let whisper = project_root().join("models/whisper-cpp/ggml-medium-q5_0.bin");
    if whisper.is_file() {
        let tr = crate::stt::transcribe_file(
            &whisper,
            &out_path,
            "en",
            &crate::hotwords::HotwordSet::empty(),
            None,
        )
        .expect("transcribe");
        println!("en roundtrip: {}", tr.text);
        let lower = tr.text.to_lowercase();
        assert!(
            lower.contains("local") || lower.contains("cloning") || lower.contains("properly"),
            "unexpected en roundtrip: {}",
            tr.text
        );
    }
}
