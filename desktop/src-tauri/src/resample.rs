//! High-quality resampling helpers used by voice cloning.

/// Blackman-windowed sinc resampler (128-lobe) for mono f32 audio.
/// Keeps the reference encoder's speaker embedding consistent across source rates
/// (16 kHz / 44.1 kHz / 48 kHz) — close to soxr's HQ output used to train/export.
pub fn resample_sinc(input: &[f32], from: u32, to: u32) -> Vec<f32> {
    if input.is_empty() || from == to {
        return input.to_vec();
    }
    let ratio = to as f64 / from as f64;
    let out_len = ((input.len() as f64) * ratio).round() as usize;
    // Low-pass below the output Nyquist when downsampling; the 0.96 factor keeps
    // the transition band well-behaved (matches the encoder's tolerance).
    let cutoff = ratio.min(1.0) * 0.96;
    let radius = 128.0f64;
    let half_width = radius / cutoff;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let pos = i as f64 / ratio;
        let k0 = (pos - half_width).ceil() as i64;
        let k1 = (pos + half_width).floor() as i64;
        let mut sum = 0.0f64;
        let mut wsum = 0.0f64;
        for k in k0..=k1 {
            let t = (pos - k as f64) * cutoff;
            if t.abs() >= radius {
                continue;
            }
            let sinc = if t.abs() < 1e-9 {
                1.0
            } else {
                let pt = std::f64::consts::PI * t;
                pt.sin() / pt
            };
            let x = std::f64::consts::PI * t / radius;
            let window = 0.42 + 0.5 * x.cos() + 0.08 * (2.0 * x).cos();
            let coeff = sinc * window;
            if k >= 0 && (k as usize) < input.len() {
                sum += input[k as usize] as f64 * coeff;
            }
            wsum += coeff;
        }
        out.push(if wsum.abs() > 1e-12 {
            (sum / wsum) as f32
        } else {
            0.0
        });
    }
    out
}
