//! High-quality resampling helpers used by voice cloning and playback.

/// Blackman-windowed sinc resampler (128-lobe) for mono f32 audio.
/// Keeps the reference clip and speaker features consistent across source rates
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

/// Stateful variant of [`resample_sinc_fast`] for streaming playback: feed
/// chunks with [`push`](Self::push) and flush the tail with
/// [`finish`](Self::finish). Output is sample-identical to resampling the
/// concatenated stream in one call.
pub struct StreamingResampler {
    from: u32,
    to: u32,
    ratio: f64,
    cutoff: f64,
    radius: f64,
    half_width: f64,
    table: Vec<f32>,
    /// Input samples starting at absolute index `base`.
    buf: Vec<f32>,
    base: i64,
    /// Absolute index of the next output sample.
    next_out: i64,
}

const STREAM_STEPS_PER_SAMPLE: f64 = 512.0;

impl StreamingResampler {
    pub fn new(from: u32, to: u32) -> Self {
        let ratio = if from == 0 || to == 0 {
            1.0
        } else {
            to as f64 / from as f64
        };
        let cutoff = ratio.min(1.0) * 0.96;
        let radius = 32.0f64;
        let half_width = radius / cutoff;
        let table_len = (2.0 * radius * STREAM_STEPS_PER_SAMPLE) as usize + 2;
        let mut table = vec![0f32; table_len];
        for (j, slot) in table.iter_mut().enumerate() {
            let t = j as f64 / STREAM_STEPS_PER_SAMPLE - radius;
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
        Self {
            from,
            to,
            ratio,
            cutoff,
            radius,
            half_width,
            table,
            buf: Vec::new(),
            base: 0,
            next_out: 0,
        }
    }

    /// Feed source samples, returning whichever output samples are ready.
    pub fn push(&mut self, input: &[f32]) -> Vec<f32> {
        if self.from == self.to {
            return input.to_vec();
        }
        self.buf.extend_from_slice(input);
        self.produce(false)
    }

    /// Signal end of input and return the remaining output samples.
    pub fn finish(&mut self) -> Vec<f32> {
        if self.from == self.to {
            return Vec::new();
        }
        let out = self.produce(true);
        self.buf.clear();
        out
    }

    fn produce(&mut self, flush: bool) -> Vec<f32> {
        let total_in = self.base + self.buf.len() as i64;
        let out_len = if flush {
            (total_in as f64 * self.ratio).round() as i64
        } else {
            i64::MAX
        };
        let mut out: Vec<f32> = Vec::new();
        while self.next_out < out_len {
            let pos = self.next_out as f64 / self.ratio;
            let k0 = (pos - self.half_width).ceil() as i64;
            let k1 = (pos + self.half_width).floor() as i64;
            if !flush && k1 > total_in - 1 {
                break;
            }
            let mut sum = 0.0f64;
            let mut wsum = 0.0f64;
            for k in k0..=k1 {
                let t = (pos - k as f64) * self.cutoff;
                if t.abs() >= self.radius {
                    continue;
                }
                let u = (t + self.radius) * STREAM_STEPS_PER_SAMPLE;
                let j = u as usize;
                let frac = (u - j as f64) as f32;
                let coeff = (self.table[j] + (self.table[j + 1] - self.table[j]) * frac) as f64;
                if k >= self.base {
                    let idx = (k - self.base) as usize;
                    if idx < self.buf.len() {
                        sum += self.buf[idx] as f64 * coeff;
                    }
                }
                wsum += coeff;
            }
            out.push(if wsum.abs() > 1e-12 {
                (sum / wsum) as f32
            } else {
                0.0
            });
            self.next_out += 1;
        }
        if !self.buf.is_empty() {
            // Drop samples no future output can reach.
            let next_pos = self.next_out as f64 / self.ratio;
            let keep_from = (next_pos - self.half_width).ceil() as i64;
            let drop_n = (keep_from - self.base).clamp(0, self.buf.len() as i64) as usize;
            if drop_n > 0 {
                self.buf.drain(..drop_n);
                self.base += drop_n as i64;
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn streaming_resampler_matches_fast_resampler() {
        let from = 24000u32;
        let to = 48000u32;
        let x: Vec<f32> = (0..from as usize)
            .map(|i| {
                let t = i as f32 / from as f32;
                (2.0 * std::f32::consts::PI * 440.0 * t).sin() * 0.5
                    + (2.0 * std::f32::consts::PI * 6000.0 * t).sin() * 0.25
            })
            .collect();
        let reference = resample_sinc_fast(&x, from, to);
        let mut sr = StreamingResampler::new(from, to);
        let mut streamed = Vec::new();
        for chunk in x.chunks(1920) {
            streamed.extend(sr.push(chunk));
        }
        streamed.extend(sr.finish());
        assert_eq!(reference.len(), streamed.len());
        let max_diff = reference
            .iter()
            .zip(&streamed)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(max_diff < 1e-3, "streaming resampler differs: {max_diff}");
    }

    #[test]
    fn streaming_resampler_passthrough() {
        let mut sr = StreamingResampler::new(24000, 24000);
        assert_eq!(sr.push(&[0.25, -0.5]), vec![0.25, -0.5]);
        assert!(sr.finish().is_empty());
    }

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
