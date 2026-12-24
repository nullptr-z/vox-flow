//! High-quality resampling helpers used by voice cloning and playback.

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

/// Table-driven Blackman-windowed sinc resampler (32-lobe) for playback.
/// Same response as [`resample_sinc`] but fast enough to run before playback starts;
/// linear interpolation (used previously) rolled off highs and left audible imaging.
pub fn resample_sinc_fast(input: &[f32], from: u32, to: u32) -> Vec<f32> {
    if input.is_empty() || from == to {
        return input.to_vec();
    }
    let ratio = to as f64 / from as f64;
    let out_len = ((input.len() as f64) * ratio).round() as usize;
    let cutoff = ratio.min(1.0) * 0.96;
    let radius = 32.0f64;
    let half_width = radius / cutoff;

    // Precompute the windowed-sinc kernel h(t) on a fine grid and interpolate linearly.
    const STEPS_PER_SAMPLE: f64 = 512.0;
    let table_len = (2.0 * radius * STEPS_PER_SAMPLE) as usize + 2;
    let mut table = vec![0f32; table_len];
    for (j, slot) in table.iter_mut().enumerate() {
        let t = j as f64 / STEPS_PER_SAMPLE - radius;
        let coeff = if t.abs() >= radius {
            0.0
        } else if t.abs() < 1e-9 {
            1.0
        } else {
            let pt = std::f64::consts::PI * t;
            let sinc = pt.sin() / pt;
            let x = std::f64::consts::PI * t / radius;
            let window = 0.42 + 0.5 * x.cos() + 0.08 * (2.0 * x).cos();
            sinc * window
        };
        *slot = coeff as f32;
    }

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
            let u = (t + radius) * STEPS_PER_SAMPLE;
            let j = u as usize;
            let frac = (u - j as f64) as f32;
            let coeff = (table[j] + (table[j + 1] - table[j]) * frac) as f64;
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_resampler_matches_reference() {
        let from = 22050u32;
        let to = 48000u32;
        let x: Vec<f32> = (0..from as usize)
            .map(|i| {
                let t = i as f32 / from as f32;
                (2.0 * std::f32::consts::PI * 1000.0 * t).sin() * 0.5
                    + (2.0 * std::f32::consts::PI * 7000.0 * t).sin() * 0.25
            })
            .collect();
        let reference = resample_sinc(&x, from, to);
        let fast = resample_sinc_fast(&x, from, to);
        assert_eq!(reference.len(), fast.len());
        let rms = |v: &[f32]| (v.iter().map(|s| s * s).sum::<f32>() / v.len() as f32).sqrt();
        // Skip the filter transition at both ends.
        let margin = 256;
        let err: Vec<f32> = reference[margin..reference.len() - margin]
            .iter()
            .zip(&fast[margin..fast.len() - margin])
            .map(|(a, b)| a - b)
            .collect();
        assert!(
            rms(&err) < 0.002 * rms(&reference),
            "fast resampler differs: err_rms={}",
            rms(&err)
        );
    }
}
