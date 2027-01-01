//! Livelier long texts, and breaths with the grain of real noise.
use crate::acoustic::{MELS, PROS};
use crate::rng::Rng;
use crate::vocoder::{Vocoder, HOP, N_FFT, SR};

const VOWELS: &str = "aeiouyæøœɐɑɒɔəɚɛɜɝɤɨɪʉʊʌʏᵻ";

/// The melody of one sentence in a few numbers.
#[derive(Clone)]
struct Tune {
    open: [f64; 8],
    close: [f64; 8],
    tune: [f64; 16],
    height: f64,
    range: f64,
    loud: f64,
    pace: f64,
}

/// A sentence's rhythm and melody are sampled, so they can be drawn several times for little work. Of the draws of a sentence the one that
/// is least like the sentences before it is spoken, unless it joins the last sentence in a way recordings hardly ever do.
pub struct Teller {
    vowel: Vec<bool>,
    letter: Vec<bool>,
    semitones: f64,
    decibels: f64,
    said: Vec<Tune>,
}

fn lerp(t: &[f64], p: &[f64], x: f64) -> f64 {
    let i = t.partition_point(|a| *a <= x);
    if i == 0 {
        p[0]
    } else if i == t.len() {
        p[i - 1]
    } else {
        p[i - 1] + (p[i] - p[i - 1]) * (x - t[i - 1]) / (t[i] - t[i - 1])
    }
}

fn percentile(sorted: &[f64], q: f64) -> f64 {
    let x = q * (sorted.len() - 1) as f64;
    let (i, f) = (x.floor() as usize, x.fract());
    sorted[i] + f * (sorted[(i + 1).min(sorted.len() - 1)] - sorted[i])
}

impl Teller {
    pub fn new(symbols: &[String], f0_sd: f32, energy_sd: f32) -> Self {
        Self {
            vowel: symbols.iter().map(|s| !s.starts_with('<') && s.chars().any(|c| VOWELS.contains(c))).collect(),
            letter: symbols.iter().map(|s| !s.is_empty() && s.chars().all(char::is_alphabetic)).collect(),
            semitones: f0_sd as f64 * 12.0 / 2f64.ln(),
            decibels: energy_sd as f64 * 20.0 / 10f64.ln(),
            said: vec![],
        }
    }

    /// How many draws the next sentence needs: the first one has nothing to be compared with.
    pub fn draws(&self, asked: usize) -> usize {
        if self.said.is_empty() { 1 } else { asked }
    }

    fn describe(&self, ph: &[u32], p: &[f32], dur: &[u32]) -> Option<Tune> {
        let (mut t, mut pitch, mut energy, mut w, mut end) = (vec![], vec![], vec![], vec![], 0.0);
        let (mut letters, mut frames) = (0.0, 0.0);
        for (i, h) in ph.iter().enumerate() {
            let d = dur[i] as f64;
            end += d;
            if self.letter[*h as usize] {
                letters += 1.0;
                frames += d;
            }
            if self.vowel[*h as usize] && d > 0.0 {
                t.push((end - d / 2.0) * HOP as f64 / SR as f64);
                pitch.push(p[i * PROS + 1] as f64 * self.semitones);
                energy.push(p[i * PROS + 2] as f64 * self.decibels);
                w.push(d);
            }
        }
        if t.len() < 4 {
            return None;
        }
        let (a, b, total) = (t[0], t[t.len() - 1], w.iter().sum::<f64>());
        let mean = |x: &[f64]| x.iter().zip(&w).map(|(x, w)| x * w).sum::<f64>() / total;
        fn at<const N: usize>(t: &[f64], p: &[f64], a: f64, b: f64, less: f64) -> [f64; N] {
            std::array::from_fn(|i| lerp(t, p, a + (b - a) * i as f64 / (N - 1) as f64) - less)
        }
        let mut sorted = pitch.clone();
        sorted.sort_by(f64::total_cmp);
        Some(Tune {
            open: at(&t, &pitch, a, (a + 0.5).min(b), 0.0),
            close: at(&t, &pitch, (b - 0.5).max(a), b, 0.0),
            tune: at(&t, &pitch, a, b, mean(&pitch)),
            height: percentile(&sorted, 0.5),
            range: percentile(&sorted, 0.9) - percentile(&sorted, 0.1),
            loud: mean(&energy),
            pace: (letters / f64::max(frames, 1.0)).ln(),
        })
    }

    /// How different a draw is from what was said, the last sentence counted twice.
    fn far(&self, d: &Tune) -> f64 {
        let rms = |a: &[f64], b: &[f64]| (a.iter().zip(b).map(|(a, b)| (a - b) * (a - b)).sum::<f64>() / a.len() as f64).sqrt();
        type Of = fn(&Tune) -> &[f64];
        let parts: [(Of, f64); 7] = [
            (|t| &t.open, 3.0),
            (|t| &t.close, 3.0),
            (|t| &t.tune, 2.5),
            (|t| std::slice::from_ref(&t.height), 2.5),
            (|t| std::slice::from_ref(&t.range), 3.0),
            (|t| std::slice::from_ref(&t.loud), 2.0),
            (|t| std::slice::from_ref(&t.pace), 0.15),
        ];
        let n = self.said.len();
        parts
            .iter()
            .map(|(of, unit)| {
                let x: f64 = self.said.iter().enumerate().map(|(i, o)| rms(of(d), of(o)) * if i + 1 == n { 2.0 } else { 1.0 }).sum();
                (f64::max(x / (n + 1) as f64, 1e-3) / unit).ln()
            })
            .sum()
    }

    /// Semitones from the end of a sentence to the start of the next, and its pace over the last one's, as 90% of recordings have them.
    fn joins(&self, d: &Tune) -> bool {
        let o = self.said.last().expect("asked only after a sentence was said");
        let mean = |x: &[f64]| x.iter().sum::<f64>() / x.len() as f64;
        (-7.7..=13.5).contains(&(mean(&d.open[..3]) - mean(&o.close[5..]))) && (0.64..=1.56).contains(&(d.pace - o.pace).exp())
    }

    /// Which of the draws (prosody, durations) to speak.
    pub fn choose(&mut self, ph: &[u32], draws: &[(Vec<f32>, Vec<u32>)]) -> usize {
        let mut d: Vec<_> = draws.iter().map(|(p, dur)| self.describe(ph, p, dur)).collect();
        let mut k = 0;
        if !self.said.is_empty() && d.iter().all(Option::is_some) {
            let mut best = f64::NEG_INFINITY;
            for (i, x) in d.iter().flatten().enumerate() {
                if self.joins(x) && self.far(x) > best {
                    (best, k) = (self.far(x), i);
                }
            }
        }
        if let Some(t) = d.swap_remove(k) {
            self.said.push(t);
            if self.said.len() > 6 {
                self.said.remove(0);
            }
        }
        k
    }
}

/// The symbols of a sigh, a gasp and the like.
pub fn is_breath(symbol: &str) -> bool {
    symbol.starts_with('<') && ["sigh", "breath", "gasp", "yawn", "exhal", "pant", "inhal"].iter().any(|x| symbol.contains(x))
}

/// Log-mel spectrogram `[frames, 100]` of a signal, a frame for every 256 samples from which 1,024 follow.
pub fn log_mel(wav: &[f32], v: &Vocoder) -> Vec<f32> {
    let top = 2595.0 * (1.0 + SR / 2.0 / 700.0).log10();
    let edge: Vec<f32> = (0..MELS + 2).map(|i| 700.0 * (10f32.powf(top * i as f32 / (MELS + 1) as f32 / 2595.0) - 1.0)).collect();
    let (mut buf, mut spec, mut out) = (v.forward.make_input_vec(), v.forward.make_output_vec(), vec![]);
    for frame in wav.windows(N_FFT).step_by(HOP) {
        buf.iter_mut().zip(frame).zip(&v.window).for_each(|((b, x), w)| *b = x * w);
        v.forward.process(&mut buf, &mut spec).expect("buffer sizes are fixed");
        for e in edge.windows(3) {
            let (lo, mid, hi) = (e[0], e[1], e[2]);
            let bin = SR / N_FFT as f32;
            let bins = (lo / bin).ceil() as usize..=((hi / bin) as usize).min(N_FFT / 2);
            let sum: f32 = bins.map(|k| (k as f32 * bin, spec[k].norm())).map(|(f, a)| a * ((f - lo) / (mid - lo)).min((hi - f) / (hi - mid)).max(0.0)).sum();
            out.push(sum.max(1e-7).ln());
        }
    }
    out
}

/// The decoder gives a breath its average spectrum, a smooth hiss. Real noise flickers: the flicker of white noise is added to the log-mel
/// of a breath's frames that have no pitch. `breath[i]`: phoneme `i` belongs to a breath.
pub fn grain(breath: &[bool], dur: &[u32], f0: &[f32], rng: &mut Rng, v: &Vocoder) -> Option<Vec<f32>> {
    let mut w: Vec<f32> = breath.iter().zip(dur).flat_map(|(b, d)| std::iter::repeat_n(*b as u8 as f32, *d as usize)).collect();
    w.iter_mut().zip(f0).for_each(|(w, f)| *w *= (*f <= 1.0) as u8 as f32);
    if w.iter().all(|w| *w == 0.0) {
        return None;
    }
    let n = w.len();
    let smooth: Vec<f32> = (0..n).map(|i| {
        let near = &w[i.saturating_sub(1)..(i + 2).min(n)];
        w[i] * near.iter().sum::<f32>() / near.len() as f32
    }).collect();
    // log-mel of white noise over its own median, band by band
    let t = n.max(256);
    let m = log_mel(&rng.normals((t + 4) * HOP), v);
    let mut out = vec![0.0; n * MELS];
    for b in 0..MELS {
        let mut s: Vec<f32> = (0..t).map(|i| m[i * MELS + b]).collect();
        s.sort_by(f32::total_cmp);
        for i in 0..n {
            out[i * MELS + b] = smooth[i] * (m[i * MELS + b] - s[(t - 1) / 2]);
        }
    }
    Some(out)
}
