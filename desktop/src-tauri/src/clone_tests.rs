    use super::*;
    use std::time::Instant;

    fn project_root() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
    }

    #[test]
    fn spectrogram_shape_sanity() {
        let pcm = vec![0.1f32; SR as usize];
        let (mags, frames) = spectrogram(&pcm).unwrap();
        assert_eq!(mags.len(), frames * BINS);
        assert_eq!(frames, 1 + (pcm.len() - (N_FFT - 2 * PAD)) / HOP);
        assert!(mags.iter().all(|v| v.is_finite() && *v > 0.0));
    }

    #[test]
    fn enroll_and_convert_local() {
        let root = project_root();
        let model_dir = root.join("models/openvoice-v2");
        if !model_dir_valid(&model_dir) {
            eprintln!("skip: OpenVoice models missing");
            return;
        }
        let voice = root.join("samples/my_voice.wav");
        let source = root.join("samples/test_mixed.wav");
        if !voice.is_file() || !source.is_file() {
            eprintln!("skip: sample audio missing");
            return;
        }

        let t0 = Instant::now();
        let mut engine = Engine::load(&model_dir).expect("load engine");
        println!("load: {:.2}s", t0.elapsed().as_secs_f32());

        let (ref_mono, ref_rate) = stt::decode_mono(&voice).unwrap();
        let ref_pcm = if ref_rate == SR {
            ref_mono
        } else {
            resample_sinc(&ref_mono, ref_rate, SR)
        };
        let t1 = Instant::now();
        let tgt_se = engine.embed_pcm(&ref_pcm).expect("embed");
        assert_eq!(tgt_se.len(), EMBED_DIM);
        println!("enroll embedding: {:.2}s", t1.elapsed().as_secs_f32());

        let (src_mono, src_rate) = stt::decode_mono(&source).unwrap();
        let src_pcm = if src_rate == SR {
            src_mono
        } else {
            resample_sinc(&src_mono, src_rate, SR)
        };
        let t2 = Instant::now();
        let tgt_spectrum = spectral_balance(&ref_pcm).expect("target spectrum");
        let wav = engine
            .convert(&src_pcm, &tgt_se, Some(&tgt_spectrum))
            .expect("convert");
        println!(
            "convert {:.2}s audio in {:.2}s",
            src_pcm.len() as f32 / SR as f32,
            t2.elapsed().as_secs_f32()
        );
        assert!(!wav.is_empty());
        assert!(wav.iter().all(|v| v.is_finite()));
        let rms = (wav.iter().map(|v| v * v).sum::<f32>() / wav.len() as f32).sqrt();
        assert!(rms > 0.01, "converted audio is silent (rms={rms})");
        println!("converted rms: {rms:.3}");

        let out_path = std::env::temp_dir().join("voxflow_clone_test.wav");
        write_wav(&out_path, &wav, SR).expect("write wav");
        let whisper = root.join("models/whisper-cpp/ggml-medium-q5_0.bin");
        if whisper.is_file() {
            let text = stt::transcribe_file(&whisper, &out_path, "zh")
                .expect("transcribe converted audio");
            println!("roundtrip: {}", text.text);
        }
    }
