    use super::*;
    use std::path::PathBuf;

    fn project_root() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
    }

    fn init_espeak() {
        let root = project_root();
        let data_parent = root.join("models");
        if data_parent.join("espeak-ng-data").is_dir() {
            std::env::set_var("PIPER_ESPEAKNG_DATA_DIRECTORY", &data_parent);
        }
    }

    #[test]
    fn phonemize_english() {
        init_espeak();
        let sentences = phonemize("Hello world, my voice.", "en-us").expect("phonemize");
        println!("phonemes(en): {sentences:?}");
        assert!(!sentences.is_empty());
    }

    #[test]
    fn phonemize_chinese() {
        init_espeak();
        let sentences = phonemize("你好，世界。", "cmn").expect("phonemize");
        println!("phonemes: {sentences:?}");
        assert!(!sentences.is_empty());
    }

    #[test]
    fn synthesize_local_model() {
        init_espeak();
        let root = project_root();
        let dir = root.join("models/piper-voices");
        let onnx = dir.join("zh_CN-huayan-medium.onnx");
        let config = dir.join("zh_CN-huayan-medium.onnx.json");
        if !onnx.is_file() || !config.is_file() {
            eprintln!("skip: Piper model missing at {}", dir.display());
            return;
        }
        let t0 = std::time::Instant::now();
        let mut engine = Engine::load(&onnx, &config).expect("load piper");
        println!("load: {:.2}s", t0.elapsed().as_secs_f32());
        let t1 = std::time::Instant::now();
        let (samples, rate) = engine
            .synthesize("今天我们来测试一下本地语音管线。")
            .expect("synthesize");
        println!(
            "synth {:.2}s audio in {:.2}s (rate {rate})",
            samples.len() as f32 / rate as f32,
            t1.elapsed().as_secs_f32()
        );
        assert!(samples.len() > rate as usize / 2, "audio too short");
        let rms = (samples.iter().map(|v| v * v).sum::<f32>() / samples.len() as f32).sqrt();
        assert!(rms > 0.01, "audio is silent (rms={rms})");

        let out_path = std::env::temp_dir().join("voxflow_piper_test.wav");
        crate::clone::write_wav(&out_path, &samples, rate).expect("write wav");
        let whisper = root.join("models/whisper-cpp/ggml-medium-q5_0.bin");
        if whisper.is_file() {
            let text = crate::stt::transcribe_file(&whisper, &out_path, "zh", true, &crate::hotwords::HotwordSet::empty(), &[], None)
                .expect("transcribe piper audio");
            println!("roundtrip: {}", text.text);
        }
    }




    #[test]
    fn synthesize_local_english_model() {
        init_espeak();
        let root = project_root();
        let dir = root.join("models/piper-voices");
        let onnx = dir.join("en_US-amy-medium.onnx");
        let config = dir.join("en_US-amy-medium.onnx.json");
        if !onnx.is_file() || !config.is_file() {
            eprintln!("skip: English Piper model missing");
            return;
        }
        let mut engine = Engine::load(&onnx, &config).expect("load piper");
        let (samples, rate) = engine
            .synthesize("Hello! This is a local text to speech model test. It should work properly, right?")
            .expect("synthesize");
        assert!(samples.len() > rate as usize / 2, "audio too short");
        let out_path = std::env::temp_dir().join("voxflow_piper_en_test.wav");
        crate::clone::write_wav(&out_path, &samples, rate).expect("write wav");
        let whisper = root.join("models/whisper-cpp/ggml-medium-q5_0.bin");
        if whisper.is_file() {
            let text = crate::stt::transcribe_file(&whisper, &out_path, "en", true, &crate::hotwords::HotwordSet::empty(), &[], None)
                .expect("transcribe piper audio");
            println!("roundtrip(en): {}", text.text);
        }
    }
