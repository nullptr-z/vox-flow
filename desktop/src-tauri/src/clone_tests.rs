use super::*;

#[test]
fn legacy_profile_detection() {
    let legacy = VoiceProfile {
        id: "v1".to_string(),
        name: "old".to_string(),
        created_at: 1,
        reference_text: String::new(),
        reference_audio: String::new(),
        language: String::new(),
        embedding: vec![0.0; 256],
        spectrum: vec![],
    };
    let summary = VoiceProfileSummary::from(&legacy);
    assert!(summary.legacy);
    assert!(!legacy.has_reference());
}

#[test]
fn new_profile_detection() {
    let p = VoiceProfile {
        id: "v2".to_string(),
        name: "new".to_string(),
        created_at: 2,
        reference_text: "你好".to_string(),
        reference_audio: "v2.wav".to_string(),
        language: "zh".to_string(),
        embedding: vec![],
        spectrum: vec![],
    };
    let summary = VoiceProfileSummary::from(&p);
    assert!(!summary.legacy);
    assert!(p.has_reference());
}

#[test]
fn safe_audio_names() {
    assert!(is_safe_audio_name("v123.wav"));
    assert!(!is_safe_audio_name("../v123.wav"));
    assert!(!is_safe_audio_name("v123.mp3"));
    assert!(!is_safe_audio_name(""));
}

#[test]
fn write_wav_roundtrip() {
    let path = std::env::temp_dir().join("voxflow_clone_write_test.wav");
    let samples: Vec<f32> = (0..2400)
        .map(|i| (i as f32 / 24000.0 * 440.0 * 2.0 * std::f32::consts::PI).sin() * 0.5)
        .collect();
    write_wav(&path, &samples, 24000).expect("write wav");
    let (decoded, rate) = stt::decode_mono(&path).expect("decode wav");
    assert_eq!(rate, 24000);
    assert_eq!(decoded.len(), samples.len());
    let _ = std::fs::remove_file(&path);
}

#[test]
fn trim_silence_keeps_speech_with_padding() {
    let sr = SR as usize;
    let mut pcm = vec![0f32; sr];
    pcm.extend(vec![0.2f32; sr]);
    pcm.extend(vec![0f32; sr]);
    let out = trim_silence(&pcm);
    assert!(out.len() < pcm.len());
    let secs = out.len() as f32 / SR as f32;
    assert!((secs - 1.16).abs() < 0.05, "secs = {secs}");
    // All-silence input is left untouched.
    assert_eq!(trim_silence(&vec![0f32; sr]), vec![0f32; sr]);
}

#[test]
fn settings_clamp_clone_controls() {
    let mut s = crate::settings::Settings::default();
    s.zipvoice_speed = 0.2;
    s.zipvoice_guidance = 9.0;
    s.normalize();
    assert_eq!(s.zipvoice_speed, crate::zipvoice::MIN_SPEED);
    assert_eq!(s.zipvoice_guidance, crate::zipvoice::MAX_GUIDANCE);
}
