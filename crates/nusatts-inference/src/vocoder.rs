//! The vocoder: a harmonic source that follows the pitch curve, shaped by a ConvNeXt network, and an inverse STFT.
use crate::acoustic::MELS;
use crate::layers::{Block, BlockStream, Norm, Scratch, Window};
use anyhow::Result;
use nusatts_core::{Container, Linear};
use realfft::num_complex::Complex32;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};
use std::sync::Arc;

pub const SR: f32 = 24000.0;
pub const N_FFT: usize = 1024;
const BINS: usize = N_FFT / 2 + 1;
/// Samples a mel frame stands for.
pub const HOP: usize = 256;
/// Samples between spectra: four of them per mel frame.
pub const FINE_HOP: usize = 64;
const N_GAIN: usize = 100;

struct Up {
    d: usize,
    even: Linear,
    odd: Linear,
    norm: Norm,
}

enum Stage {
    Block(Block, Norm),
    Up(Up),
}

pub struct Vocoder {
    embed: Linear,
    norm0: Norm,
    stages: Vec<Stage>,
    norm: Norm,
    head: Linear,
    gain: Vec<(u8, f32)>,
    pub window: Vec<f32>,
    pub forward: Arc<dyn RealToComplex<f32>>,
    inverse: Arc<dyn ComplexToReal<f32>>,
}

impl Vocoder {
    pub fn load(c: &Container) -> Result<Self> {
        let mut stages = vec![];
        for (tag, n, d, up) in [("a", 3, 512, None), ("b", 4, 384, Some("voc.up")), ("c", 3, 256, Some("voc.up2"))] {
            if let Some(u) = up {
                let i = if d == 384 { 512 } else { 384 };
                stages.push(Stage::Up(Up { d: i, even: Linear::load(c, &format!("{u}.even"), d, 2 * i)?, odd: Linear::load(c, &format!("{u}.odd"), d, 2 * i)?, norm: Norm::load(c, &format!("{u}.norm"), d)? }));
            }
            for i in 0..n {
                let n = format!("voc.{tag}{i}");
                stages.push(Stage::Block(Block::load(c, &n, d, 7, 1)?, Norm::load(c, &n, d)?));
            }
        }
        // the source's gain is given at mel-spaced points, with straight lines between them
        let mel = |f: f32| 2595.0 * (1.0 + f / 700.0).log10();
        let step = mel(SR / 2.0) / (N_GAIN - 1) as f32;
        let gain = (0..BINS)
            .map(|k| {
                let p = mel(k as f32 * SR / N_FFT as f32) / step;
                let lo = p.floor().min((N_GAIN - 2) as f32);
                (lo as u8, (p - lo).clamp(0.0, 1.0))
            })
            .collect();
        let mut plan = RealFftPlanner::new();
        Ok(Self {
            embed: Linear::load(c, "voc.embed", 512, 7 * (MELS + 2))?,
            norm0: Norm::load(c, "voc.norm0", 512)?,
            stages,
            norm: Norm::load(c, "voc.norm", 256)?,
            head: Linear::load(c, "voc.head", 2 * N_GAIN + 2 * BINS, 256)?,
            gain,
            window: hann(),
            forward: plan.plan_fft_forward(N_FFT),
            inverse: plan.plan_fft_inverse(N_FFT),
        })
    }

    /// Mel frames that must be read past a moment before its audio is final, those of `dec` blocks before the vocoder included.
    pub fn delay(&self, dec: &[Block]) -> usize {
        let (mut n, mut rate) = (dec.iter().map(|b| b.dw.reach()).sum::<usize>() as f32 + 3.0, 1.0);
        for s in &self.stages {
            match s {
                Stage::Block(b, _) => n += b.dw.reach() as f32 / rate,
                Stage::Up(_) => {
                    n += 1.0 / rate;
                    rate *= 2.0;
                }
            }
        }
        (n + (N_FFT / 2) as f32 / HOP as f32).ceil() as usize
    }
}

fn hann() -> Vec<f32> {
    (0..N_FFT).map(|i| (0.5 - 0.5 * (std::f64::consts::TAU * i as f64 / N_FFT as f64).cos()) as f32).collect()
}

/// Pitch curve in Hz (0: unvoiced) -> a band-limited pulse train of `(frames - 1) * 256` samples: every harmonic below half the sample
/// rate at the same amplitude, silent where unvoiced.
pub fn harmonic_source(f0: &[f32]) -> Vec<f32> {
    let t = f0.len();
    if t < 2 {
        return vec![];
    }
    // unvoiced frames take the pitch of the last voiced one, or of the first
    let mut held = Vec::with_capacity(t);
    let mut last = f0.iter().copied().find(|f| *f > 1.0).unwrap_or(f0[t - 1]);
    for f in f0 {
        if *f > 1.0 {
            last = *f;
        }
        held.push(last);
    }
    let tau = std::f64::consts::TAU;
    let (mut out, mut phase) = (Vec::with_capacity((t - 1) * HOP), 0f64);
    for i in 0..t - 1 {
        let (g0, g1) = ((f0[i] > 1.0) as u8 as f32, (f0[i + 1] > 1.0) as u8 as f32);
        for j in 0..HOP {
            let w = j as f32 / HOP as f32;
            let hz = held[i] + (held[i + 1] - held[i]) * w;
            phase = (phase + tau * hz as f64 / SR as f64) % tau;
            let gate = g0 + (g1 - g0) * w;
            if gate == 0.0 {
                out.push(0.0);
                continue;
            }
            let k = ((0.5 * SR / hz.max(20.0)).ceil() - 1.0).max(1.0) as f64;
            let den = (phase / 2.0).sin();
            let pulse = if den.abs() < 1e-4 { k } else { ((k + 0.5) * phase).sin() / (2.0 * den).max(1e-8) - 0.5 };
            out.push((pulse * gate as f64 / 256.0) as f32);
        }
    }
    out
}

/// Inverse STFT, a few spectra at a time.
struct Istft {
    sum: Vec<f32>,
    env: Vec<f32>,
    skip: usize,
}

impl Istft {
    fn emit(&mut self, n: usize, out: &mut Vec<f32>) {
        let s = self.skip.min(n);
        self.skip -= s;
        out.extend(self.sum[s..n].iter().zip(&self.env[s..n]).map(|(a, e)| a / e));
        for v in [&mut self.sum, &mut self.env] {
            v.copy_within(n.., 0);
            let len = v.len();
            v[len - n..].fill(0.0);
        }
    }
}

/// One sentence going through the vocoder.
pub struct VocoderStream {
    embed: Window,
    stages: Vec<Result<BlockStream, Window>>,
    /// The source with its ends mirrored, as a centred STFT reads it.
    source: Vec<f32>,
    done: usize,
    istft: Istft,
    fft: (Vec<f32>, Vec<Complex32>, Vec<Complex32>, Vec<Complex32>),
    input: Vec<f32>,
}

impl VocoderStream {
    /// `f0` must have at least 4 frames.
    pub fn new(v: &Vocoder, f0: &[f32]) -> Self {
        let s = harmonic_source(f0);
        let p = N_FFT / 2;
        let mut source = Vec::with_capacity(s.len() + N_FFT);
        source.extend(s[1..=p].iter().rev());
        source.extend_from_slice(&s);
        source.extend(s[s.len() - 1 - p..s.len() - 1].iter().rev());
        let zero = Complex32::default();
        Self {
            embed: Window::new(3, MELS + 2),
            stages: v.stages.iter().map(|s| match s {
                Stage::Block(b, _) => Ok(BlockStream::new(b)),
                Stage::Up(u) => Err(Window::new(1, u.d)),
            }).collect(),
            source,
            done: 0,
            istft: Istft { sum: vec![0.0; N_FFT], env: vec![0.0; N_FFT], skip: N_FFT / 2 },
            fft: (vec![0.0; N_FFT], vec![zero; BINS], vec![zero; BINS], vec![zero; v.forward.get_scratch_len().max(v.inverse.get_scratch_len())]),
            input: vec![],
        }
    }

    /// Log-mel frames and their pitch in Hz -> the samples that are ready, added to `out`.
    pub fn push(&mut self, v: &Vocoder, mel: &[f32], f0: &[f32], last: bool, out: &mut Vec<f32>, s: &mut Scratch) {
        const W: usize = MELS + 2;
        self.input.clear();
        for (m, f) in mel.chunks_exact(MELS).zip(f0) {
            self.input.extend_from_slice(m);
            self.input.extend(if *f > 1.0 { [(f.max(50.0) / 200.0).ln(), 1.0] } else { [0.0, 0.0] });
        }
        let ready = self.embed.push(&self.input, last);
        let mut x = vec![];
        if ready > 0 {
            s.b.clear();
            for t in 0..ready {
                s.b.extend_from_slice(&self.embed.frames()[t * W..(t + 7) * W]);
            }
            v.embed.run(&s.b, &mut x, &mut s.unpack);
            v.norm0.run(&mut x);
            self.embed.done(ready);
        }
        for (st, state) in v.stages.iter().zip(&mut self.stages) {
            match (st, state) {
                (Stage::Block(b, n), Ok(state)) => state.push(b, &mut x, last, n.shape(), s),
                (Stage::Up(u), Err(w)) => {
                    let n = w.push(&x, last);
                    x.clear();
                    if n == 0 {
                        continue;
                    }
                    s.c.clear();
                    for t in 0..=n {
                        s.c.extend_from_slice(&w.frames()[t * u.d..(t + 2) * u.d]);
                    }
                    u.even.run(&s.c[..n * 2 * u.d], &mut s.a, &mut s.unpack);
                    u.odd.run(&s.c[2 * u.d..], &mut s.b, &mut s.unpack);
                    let d = u.even.outputs;
                    for t in 0..n {
                        x.extend_from_slice(&s.a[t * d..][..d]);
                        x.extend_from_slice(&s.b[t * d..][..d]);
                    }
                    if last {
                        x.truncate((2 * n - 1) * d);
                    }
                    u.norm.run(&mut x);
                    w.done(n);
                }
                _ => unreachable!("stage and state are built from the same list"),
            }
        }
        if x.is_empty() {
            return;
        }
        v.norm.run(&mut x);
        v.head.run(&x, &mut s.a, &mut s.unpack);
        for h in s.a.chunks_exact(2 * N_GAIN + 2 * BINS) {
            self.spectrum(v, h, out);
        }
        if last {
            self.istft.emit(N_FFT / 2 - FINE_HOP, out);
        }
    }

    fn spectrum(&mut self, v: &Vocoder, h: &[f32], out: &mut Vec<f32>) {
        let (time, src, spec, scratch) = &mut self.fft;
        let at = self.done * FINE_HOP;
        self.done += 1;
        let frame = &self.source[at..at + N_FFT];
        let silent = frame.iter().all(|x| *x == 0.0);
        if !silent {
            for ((t, x), w) in time.iter_mut().zip(frame).zip(&v.window) {
                *t = x * w;
            }
            v.forward.process_with_scratch(time, src, scratch).expect("buffer sizes are fixed");
        }
        let polar = |m: f32, p: f32| Complex32::from_polar(m.exp().min(1e2), p);
        let (gm, gp, mag, ph) = (&h[..N_GAIN], &h[N_GAIN..2 * N_GAIN], &h[2 * N_GAIN..][..BINS], &h[2 * N_GAIN + BINS..]);
        let mut g = [Complex32::default(); N_GAIN];
        if !silent {
            for (g, (m, p)) in g.iter_mut().zip(gm.iter().zip(gp)) {
                *g = polar(*m, *p);
            }
        }
        for k in 0..BINS {
            spec[k] = polar(mag[k], ph[k]);
            if !silent {
                let (lo, w) = v.gain[k];
                spec[k] += (g[lo as usize] * (1.0 - w) + g[lo as usize + 1] * w) * src[k];
            }
        }
        spec[0].im = 0.0;
        spec[BINS - 1].im = 0.0;
        v.inverse.process_with_scratch(spec, time, scratch).expect("buffer sizes are fixed");
        for (((s, e), t), w) in self.istft.sum.iter_mut().zip(&mut self.istft.env).zip(time.iter()).zip(&v.window) {
            *s += t * w / N_FFT as f32;
            *e += w * w;
        }
        self.istft.emit(FINE_HOP, out);
    }
}
