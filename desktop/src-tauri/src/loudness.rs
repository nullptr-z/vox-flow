//! Loudness helpers shared by capture, enrollment and playback.

/// Peak-normalize quiet speech to a comfortable listening level.
///
/// Windows WASAPI loopback captures the system output at the current render
/// volume (including the per-app volume mixer), so recording a chat voice
/// message while the system or app volume is low produces a very quiet file,
/// and previewing that file sounds equally quiet. Boosting quiet audio here
/// keeps the stored corpus recording, its preview and the voice-clone reference
/// at a normal loudness. Audio that is already loud — or silent — is left
/// untouched.
///
/// Returns the gain applied (1.0 when the samples were not changed).
pub fn boost_quiet(samples: &mut [f32]) -> f32 {
    const TARGET_PEAK: f32 = 0.9;
    const MAX_GAIN: f32 = 31.6; // ~+30 dB
    let peak = samples.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    if !peak.is_finite() || peak < 1e-4 || peak >= TARGET_PEAK {
        return 1.0;
    }
    let gain = (TARGET_PEAK / peak).min(MAX_GAIN);
    for s in samples.iter_mut() {
        *s *= gain;
    }
    gain
}

#[cfg(test)]
mod tests {
    use super::*;

    fn peak(samples: &[f32]) -> f32 {
        samples.iter().fold(0.0f32, |m, v| m.max(v.abs()))
    }

    #[test]
    fn boosts_quiet_audio_to_target_peak() {
        let mut samples = vec![0.1f32, -0.05, 0.02];
        let gain = boost_quiet(&mut samples);
        assert!((gain - 9.0).abs() < 1e-4, "gain = {gain}");
        assert!((peak(&samples) - 0.9).abs() < 1e-4);
    }

    #[test]
    fn caps_very_quiet_gain() {
        let mut samples = vec![0.01f32, -0.01];
        let gain = boost_quiet(&mut samples);
        assert!((gain - 31.6).abs() < 1e-4, "gain = {gain}");
        assert!(peak(&samples) < 0.35);
    }

    #[test]
    fn leaves_loud_and_silent_audio_unchanged() {
        let mut loud = vec![0.95f32, -0.8];
        let before = loud.clone();
        assert_eq!(boost_quiet(&mut loud), 1.0);
        assert_eq!(loud, before);

        let mut silent = vec![0.0f32; 100];
        assert_eq!(boost_quiet(&mut silent), 1.0);
        assert!(silent.iter().all(|&v| v == 0.0));
    }
}
