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
