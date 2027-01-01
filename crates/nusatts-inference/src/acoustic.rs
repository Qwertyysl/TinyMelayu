//! The acoustic model: phonemes -> states, rhythm and melody -> pitch curve -> log-mel.
use crate::layers::{whole, Block, Depthwise, Norm, Scratch, Shape};
use crate::rng::Rng;
use anyhow::{ensure, Context, Result};
use nusatts_core::kernels::{self, NR};
use nusatts_core::{Container, Linear};

const D: usize = 384;
const HEADS: usize = 4;
pub const MELS: usize = 100;
/// Numbers a phoneme gets from the prosody model: length, pitch, energy.
pub const PROS: usize = 3;
// where the adaptive norms of each network start in a condition vector
const AT_PROS: usize = 12 * 2 * D;
const AT_DEC: usize = AT_PROS + 6 * 512;
const AT_CURVE: usize = AT_DEC + 10 * 1024;
pub const COND: usize = AT_CURVE + 3 * 384;

struct TextBlock {
    qkv: Linear,
    out: Linear,
    dw: Depthwise,
    ff1: Linear,
    ff2: Linear,
}

pub struct Acoustic {
    voice: Vec<f32>,
    lang: Vec<f32>,
    style: Vec<f32>,
    time: Vec<f32>,
    emb: Vec<f32>,
    enc: Vec<TextBlock>,
    enc_norm: Norm,
    pros_in: Linear,
    pros: Vec<Block>,
    pros_out: Linear,
    pitch: Linear,
    energy: Linear,
    dec_in: Linear,
    dec_pos: Linear,
    dec_f0: Linear,
    pub dec: Vec<Block>,
    dec_norm: Norm,
    dec_out: Linear,
    curve_in: Linear,
    curve_pos: Linear,
    curve: Vec<Block>,
    curve_norm: Norm,
    curve_out: Linear,
    mel_mean: f32,
    mel_std: f32,
}

/// Every adaptive norm of one utterance (voice + language + style), scales and shifts ready to use.
pub struct Cond(Vec<f32>);

impl Cond {
    fn pair(&self, at: usize, d: usize) -> Shape<'_> {
        Shape { scale: &self.0[at..at + d], shift: &self.0[at + d..at + 2 * d] }
    }
    pub fn dec(&self, i: usize) -> Shape<'_> {
        self.pair(AT_DEC + i * 1024, 512)
    }
}

/// A sentence spoken plainly, which an acting prompt is pushed away from.
pub struct Plain<'a> {
    pub states: &'a [f32],
    pub cond: &'a Cond,
    /// How far, for each phoneme (1: not at all).
    pub guide: &'a [f32],
}

/// What the decoder and the vocoder read, a frame at a time.
pub struct Frames {
    /// Phoneme states as the decoder takes them in, `[phonemes, 512]`.
    states: Vec<f32>,
    /// The phoneme of every frame.
    phoneme: Vec<u32>,
    /// Where the frame is inside its phoneme, `[frames, 3]`.
    pos: Vec<f32>,
    /// Standardised log pitch (0: unvoiced) and voicing, `[frames, 2]`.
    pub feat: Vec<f32>,
    /// Hz, 0 where unvoiced.
    pub f0: Vec<f32>,
}

impl Frames {
    pub fn len(&self) -> usize {
        self.phoneme.len()
    }
    pub fn is_empty(&self) -> bool {
        self.phoneme.is_empty()
    }
}

#[derive(Clone, Copy)]
pub struct Melody {
    pub f0_mu: f32,
    pub f0_sd: f32,
    /// In units of the voice's own spread of pitch.
    pub shift: f32,
    pub scale: f32,
    /// Spoken without a pitch.
    pub hush: bool,
}

impl Acoustic {
    pub fn load(c: &Container) -> Result<Self> {
        let table = |n: &str, w: usize| -> Result<Vec<f32>> {
            let (s, v) = c.floats(n)?;
            ensure!(s.len() == 2 && s[1] == w, "tensor {n} has shape {s:?}, expected [_, {w}]");
            Ok(v)
        };
        let blocks = |p: &str, n: usize, d: usize, k: usize| (0..n).map(|i| Block::load(c, &format!("{p}.{i}"), d, k, [1, 2, 4][i % 3])).collect::<Result<Vec<_>>>();
        let lin = |n: &str, o: usize, i: usize| Linear::load(c, n, o, i);
        let num = |k: &str| c.meta[k].as_f64().map(|x| x as f32).with_context(|| format!("no {k} in the model's header"));
        Ok(Self {
            voice: table("cond.voice", COND)?,
            lang: table("cond.lang", COND)?,
            style: table("cond.style", COND)?,
            time: c.floats("cond.time").and_then(|(s, v)| if s == [8, 6 * 512] { Ok(v) } else { anyhow::bail!("bad cond.time") })?,
            emb: table("enc.emb", D)?,
            enc: (0..6)
                .map(|i| {
                    let n = format!("enc.{i}");
                    Ok(TextBlock { qkv: lin(&format!("{n}.qkv"), 3 * D, D)?, out: lin(&format!("{n}.out"), D, D)?, dw: Depthwise::load(c, &n, D, 5, 1)?, ff1: lin(&format!("{n}.ff1"), 1152, D)?, ff2: lin(&format!("{n}.ff2"), D, 1152)? })
                })
                .collect::<Result<_>>()?,
            enc_norm: Norm::load(c, "enc.norm", D)?,
            pros_in: lin("pros.inp", 256, D + PROS)?,
            pros: blocks("pros", 6, 256, 5)?,
            pros_out: lin("pros.out", PROS, 256)?,
            pitch: lin("dec.pitch", D, 3)?,
            energy: lin("dec.energy", D, 3)?,
            dec_in: lin("dec.inp", 512, D)?,
            dec_pos: lin("dec.pos", 512, 3)?,
            dec_f0: lin("dec.f0", 512, 2)?,
            dec: blocks("dec", 10, 512, 7)?,
            dec_norm: Norm::load(c, "dec.norm", 512)?,
            dec_out: lin("dec.out", MELS, 512)?,
            curve_in: lin("curve.inp", 192, D)?,
            curve_pos: lin("curve.pos", 192, 3)?,
            curve: blocks("curve", 3, 192, 7)?,
            curve_norm: Norm::load(c, "curve.norm", 192)?,
            curve_out: lin("curve.out", 2, 192)?,
            mel_mean: num("mel_mean")?,
            mel_std: num("mel_std")?,
        })
    }

    pub fn symbols(&self) -> usize {
        self.emb.len() / D
    }

    pub fn rows(&self) -> (usize, usize, usize) {
        (self.voice.len() / COND, self.lang.len() / COND, self.style.len() / COND)
    }

    pub fn cond(&self, voice: usize, lang: usize, style: usize) -> Cond {
        let row = |t: &[f32], i: usize| t[i * COND..][..COND].to_vec();
        let mut v = row(&self.voice, voice);
        for (v, (a, b)) in v.iter_mut().zip(row(&self.lang, lang).iter().zip(row(&self.style, style))) {
            *v += a + b;
        }
        // the networks use 1 + scale
        for (at, n, d) in [(0, 12, D), (AT_PROS, 6, 256), (AT_DEC, 10, 512), (AT_CURVE, 3, 192)] {
            for i in 0..n {
                v[at + 2 * d * i..][..d].iter_mut().for_each(|x| *x += 1.0);
            }
        }
        Cond(v)
    }

    /// Text encoder: `[phonemes, 384]`.
    pub fn encode(&self, ph: &[u32], c: &Cond, s: &mut Scratch) -> Vec<f32> {
        let n = ph.len();
        let k = (D as f32).sqrt() * 0.1;
        let mut x = Vec::with_capacity(n * D);
        for (t, p) in ph.iter().enumerate() {
            let e = &self.emb[*p as usize * D..][..D];
            x.extend(e.iter().enumerate().map(|(i, e)| {
                let a = t as f32 * ((i / 2 * 2) as f32 * (-(10000f32.ln()) / D as f32)).exp();
                e * k + if i % 2 == 0 { a.sin() } else { a.cos() }
            }));
        }
        let (mut h, mut y) = (vec![], vec![]);
        for (i, b) in self.enc.iter().enumerate() {
            let (n1, n2) = (c.pair(4 * D * i, D), c.pair(4 * D * i + 2 * D, D));
            h.clone_from(&x);
            kernels::norm(&mut h, D, n1.scale, n1.shift);
            b.qkv.run(&h, &mut s.a, &mut s.unpack);
            attention(&s.a, n, &mut h);
            b.out.run(&h, &mut y, &mut s.unpack);
            x.iter_mut().zip(&y).for_each(|(x, y)| *x += y);
            let pad = b.dw.reach() * D;
            h.clear();
            h.resize(pad, 0.0);
            h.extend_from_slice(&x);
            h.resize(h.len() + pad, 0.0);
            b.dw.run(&h, &mut y);
            kernels::norm(&mut y, D, n2.scale, n2.shift);
            b.ff1.run(&y, &mut s.a, &mut s.unpack);
            kernels::gelu(&mut s.a);
            b.ff2.run(&s.a, &mut y, &mut s.unpack);
            x.iter_mut().zip(&y).for_each(|(x, y)| *x += y);
        }
        self.enc_norm.run(&mut x);
        x
    }

    fn velocity(&self, h: &[f32], c: &Cond, x: &[f32], time: usize, s: &mut Scratch) -> Vec<f32> {
        let mut v = Vec::with_capacity(h.len() / D * (D + PROS));
        for (h, x) in h.chunks_exact(D).zip(x.chunks_exact(PROS)) {
            v.extend_from_slice(h);
            v.extend_from_slice(x);
        }
        let mut y = vec![];
        self.pros_in.run(&v, &mut y, &mut s.unpack);
        for (i, b) in self.pros.iter().enumerate() {
            let n: Vec<f32> = c.0[AT_PROS + i * 512..][..512].iter().zip(&self.time[(time * 6 + i) * 512..]).map(|(a, b)| a + b).collect();
            whole(b, &mut y, Shape { scale: &n[..256], shift: &n[256..] }, s);
        }
        self.pros_out.run(&y, &mut v, &mut s.unpack);
        v
    }

    /// Rhythm and melody by flow matching, from `noise` (already times the temperature) in `steps` (1, 2, 4 or 8) Euler steps.
    pub fn prosody(&self, h: &[f32], c: &Cond, mut x: Vec<f32>, steps: usize, plain: Option<&Plain>, s: &mut Scratch) -> Vec<f32> {
        for i in 0..steps {
            let mut v = self.velocity(h, c, &x, i * 8 / steps, s);
            if let Some(p) = plain {
                let w = self.velocity(p.states, p.cond, &x, i * 8 / steps, s);
                for ((v, w), g) in v.chunks_exact_mut(PROS).zip(w.chunks_exact(PROS)).zip(p.guide) {
                    v.iter_mut().zip(w).for_each(|(v, w)| *v += (g - 1.0) * (*v - w));
                }
            }
            x.iter_mut().zip(&v).for_each(|(x, v)| *x += v / steps as f32);
        }
        x
    }

    /// Frames of every phoneme.
    pub fn durations(p: &[f32], speed: f32) -> Vec<u32> {
        p.chunks_exact(PROS).map(|p| (((p[0] * 0.8 + 1.8).exp() - 1.0) / speed).round_ties_even().clamp(0.0, 2000.0) as u32).collect()
    }

    /// Everything the decoder reads, and the pitch curve.
    pub fn frames(&self, h: &[f32], p: &[f32], dur: &[u32], c: &Cond, m: Melody, s: &mut Scratch) -> Frames {
        let n = dur.len();
        // the convolutions of pitch and energy over neighbouring phonemes
        let around = |k: usize, f: &dyn Fn(f32) -> f32| -> Vec<f32> { (0..n).flat_map(|i| (0..3).map(move |j| (i + j).wrapping_sub(1))).map(|i| if i < n { f(p[i * PROS + k]) } else { 0.0 }).collect() };
        let mut x = h.to_vec();
        for (l, v) in [(&self.pitch, around(1, &|v| v * m.scale + m.shift)), (&self.energy, around(2, &|v| v))] {
            l.run(&v, &mut s.b, &mut s.unpack);
            x.iter_mut().zip(&s.b).for_each(|(x, y)| *x += y);
        }
        // the states are repeated over frames only after the input layers, which are linear
        let (mut states, mut low) = (vec![], vec![]);
        self.dec_in.run(&x, &mut states, &mut s.unpack);
        self.curve_in.run(&x, &mut low, &mut s.unpack);
        let (mut phoneme, mut pos) = (vec![], vec![]);
        for (i, d) in dur.iter().enumerate() {
            for a in 0..*d {
                phoneme.push(i as u32);
                pos.extend([a as f32 / *d as f32, a.min(50) as f32 / 50.0, (d - 1 - a).min(50) as f32 / 50.0]);
            }
        }
        let mut y = vec![];
        self.curve_pos.run(&pos, &mut y, &mut s.unpack);
        for (y, i) in y.chunks_exact_mut(192).zip(&phoneme) {
            y.iter_mut().zip(&low[*i as usize * 192..]).for_each(|(y, x)| *y += x);
        }
        for (i, b) in self.curve.iter().enumerate() {
            whole(b, &mut y, c.pair(AT_CURVE + i * 384, 192), s);
        }
        self.curve_norm.run(&mut y);
        let mut feat = vec![];
        self.curve_out.run(&y, &mut feat, &mut s.unpack);
        let mut f0 = Vec::with_capacity(phoneme.len());
        for f in feat.chunks_exact_mut(2) {
            let voiced = f[1] > 0.0 && !m.hush;
            f0.push(if voiced { (f[0] * m.f0_sd + m.f0_mu).exp() } else { 0.0 });
            f.copy_from_slice(&if voiced { [f[0], 1.0] } else { [0.0, 0.0] });
        }
        Frames { states, phoneme, pos, feat, f0 }
    }

    /// The decoder's input for frames `a..b`.
    pub fn decoder_input(&self, f: &Frames, a: usize, b: usize, x: &mut Vec<f32>, s: &mut Scratch) {
        self.dec_pos.run(&f.pos[a * 3..b * 3], x, &mut s.unpack);
        self.dec_f0.run(&f.feat[a * 2..b * 2], &mut s.b, &mut s.unpack);
        for ((x, y), i) in x.chunks_exact_mut(512).zip(s.b.chunks_exact(512)).zip(&f.phoneme[a..b]) {
            let h = &f.states[*i as usize * 512..][..512];
            for k in 0..512 {
                x[k] += y[k] + h[k];
            }
        }
    }

    /// The decoder's output layer: states `[n, 512]` -> log-mel `[n, 100]`.
    pub fn mel(&self, x: &mut [f32], mel: &mut Vec<f32>, s: &mut Scratch) {
        self.dec_norm.run(x);
        self.dec_out.run(x, mel, &mut s.unpack);
        mel.iter_mut().for_each(|m| *m = *m * self.mel_std + self.mel_mean);
    }

    pub fn noise(n: usize, temperature: f32, rng: &mut Rng) -> Vec<f32> {
        let mut x = rng.normals(n * PROS);
        x.iter_mut().for_each(|x| *x *= temperature);
        x
    }
}

/// Self-attention over the whole sequence. `qkv`: `[n, 3 * 384]`, `y`: `[n, 384]`.
fn attention(qkv: &[f32], n: usize, y: &mut [f32]) {
    const H: usize = D / HEADS;
    let (mut q, mut kp, mut vp) = (vec![0.0; n * H], vec![0.0; n.div_ceil(NR) * H * NR], vec![0.0; H.div_ceil(NR) * n * NR]);
    let (mut a, mut o) = (vec![0.0; n * n], vec![0.0; n * H]);
    for h in 0..HEADS {
        for t in 0..n {
            let r = &qkv[t * 3 * D..][..3 * D];
            q[t * H..][..H].copy_from_slice(&r[h * H..][..H]);
            for i in 0..H {
                kp[t / NR * H * NR + i * NR + t % NR] = r[D + h * H + i];
                vp[i / NR * n * NR + t * NR + i % NR] = r[2 * D + h * H + i];
            }
        }
        for p in 0..n.div_ceil(NR) {
            kernels::panel_mul(&q, H, &kp[p * H * NR..][..H * NR], &mut a, n, p * NR);
        }
        for r in a.chunks_exact_mut(n) {
            let m = r.iter().fold(f32::MIN, |m, x| m.max(*x));
            let g = 1.0 / (H as f32).sqrt();
            r.iter_mut().for_each(|x| *x = ((*x - m) * g).exp());
            let s = 1.0 / r.iter().sum::<f32>();
            r.iter_mut().for_each(|x| *x *= s);
        }
        for p in 0..H.div_ceil(NR) {
            kernels::panel_mul(&a, n, &vp[p * n * NR..][..n * NR], &mut o, H, p * NR);
        }
        for t in 0..n {
            y[t * D + h * H..][..H].copy_from_slice(&o[t * H..][..H]);
        }
    }
}
