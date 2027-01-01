//! Sound to 80 log-mel numbers each 10 ms, as Kaldi computes them (no dither, frames may hang over the edges).
use std::f64::consts::PI;

const WINDOW: usize = 400;
const SHIFT: usize = 160;
const FFT: usize = 512;
pub const BINS: usize = 80;

pub struct Mel {
    window: Vec<f32>,
    /// First bin of the spectrum and the weights from there on.
    banks: Vec<(usize, Vec<f32>)>,
    turn: Vec<(f32, f32)>,
}

impl Mel {
    pub fn new() -> Self {
        let mel = |f: f64| 1127.0 * (1.0 + f / 700.0).ln();
        let (low, high) = (mel(20.0), mel(7600.0));
        let step = (high - low) / (BINS + 1) as f64;
        let banks = (0..BINS).map(|b| {
            let (left, centre, right) = (low + b as f64 * step, low + (b + 1) as f64 * step, low + (b + 2) as f64 * step);
            let mut first = 0;
            let mut w = vec![];
            for i in 0..FFT / 2 {
                let m = mel(i as f64 * 16000.0 / FFT as f64);
                if m > left && m < right {
                    if w.is_empty() {
                        first = i;
                    }
                    w.push(if m <= centre { (m - left) / (centre - left) } else { (right - m) / (right - centre) } as f32);
                }
            }
            (first, w)
        });
        Self {
            window: (0..WINDOW).map(|i| (0.5 - 0.5 * (2.0 * PI * i as f64 / (WINDOW - 1) as f64).cos()).powf(0.85) as f32).collect(),
            banks: banks.collect(),
            turn: (0..FFT / 2).map(|k| (-2.0 * PI * k as f64 / FFT as f64).sin_cos()).map(|(s, c)| (c as f32, s as f32)).collect(),
        }
    }

    /// `[frames, BINS]`
    pub fn run(&self, x: &[f32]) -> Vec<f32> {
        let n = x.len() as isize;
        let frames = if x.is_empty() { 0 } else { (x.len() + SHIFT / 2) / SHIFT };
        let mut out = Vec::with_capacity(frames * BINS);
        for f in 0..frames {
            let from = (f * SHIFT + SHIFT / 2) as isize - (WINDOW / 2) as isize;
            let mut w = [0f32; WINDOW];
            for (k, w) in w.iter_mut().enumerate() {
                let mut i = from + k as isize;
                while i < 0 || i >= n {
                    i = if i < 0 { -i - 1 } else { 2 * n - 1 - i };
                }
                *w = x[i as usize];
            }
            let mean = w.iter().sum::<f32>() / WINDOW as f32;
            w.iter_mut().for_each(|x| *x -= mean);
            for k in (1..WINDOW).rev() {
                w[k] -= 0.97 * w[k - 1];
            }
            w[0] -= 0.97 * w[0];
            let mut z = [(0f32, 0f32); FFT];
            for ((z, w), v) in z.iter_mut().zip(&w).zip(&self.window) {
                z.0 = w * v;
            }
            self.fft(&mut z);
            for (first, w) in &self.banks {
                let e: f32 = w.iter().zip(&z[*first..]).map(|(w, z)| w * (z.0 * z.0 + z.1 * z.1)).sum();
                out.push(e.max(f32::EPSILON).ln());
            }
        }
        out
    }

    fn fft(&self, z: &mut [(f32, f32); FFT]) {
        for i in 0..FFT {
            let j = i.reverse_bits() >> (usize::BITS - FFT.trailing_zeros());
            if i < j {
                z.swap(i, j);
            }
        }
        let mut half = 1;
        while half < FFT {
            for s in (0..FFT).step_by(2 * half) {
                for k in 0..half {
                    let (c, d) = self.turn[k * (FFT / 2 / half)];
                    let (a, b) = (z[s + k], z[s + k + half]);
                    let t = (b.0 * c - b.1 * d, b.0 * d + b.1 * c);
                    z[s + k] = (a.0 + t.0, a.1 + t.1);
                    z[s + k + half] = (a.0 - t.0, a.1 - t.1);
                }
            }
            half *= 2;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_spectrum_is_right() {
        let m = Mel::new();
        let x: Vec<f32> = (0..FFT).map(|i| ((i * i * 7 + 3 * i) % 101) as f32 / 50.0 - 1.0).collect();
        let mut z: [(f32, f32); FFT] = std::array::from_fn(|i| (x[i], 0.0));
        m.fft(&mut z);
        for k in [0, 1, 37, 200, 256] {
            let at = |i: usize| 2.0 * PI * (k * i % FFT) as f64 / FFT as f64;
            let re: f64 = (0..FFT).map(|i| x[i] as f64 * at(i).cos()).sum();
            let im: f64 = (0..FFT).map(|i| -x[i] as f64 * at(i).sin()).sum();
            assert!((z[k].0 as f64 - re).abs() < 1e-3 && (z[k].1 as f64 - im).abs() < 1e-3, "{k}");
        }
    }

    #[test]
    fn a_tone_is_loudest_where_it_belongs() {
        let x: Vec<f32> = (0..8000).map(|i| (2.0 * PI * 1000.0 * i as f64 / 16000.0).sin() as f32 * 0.1).collect();
        let y = Mel::new().run(&x);
        assert_eq!(y.len(), 50 * BINS);
        // 1000 Hz is 1000 mel; the banks stand (2788 - 32) / 81 mel apart from 32 on
        let middle = &y[25 * BINS..][..BINS];
        let best = (0..BINS).fold(0, |a, b| if middle[b] > middle[a] { b } else { a });
        assert!((27..=28).contains(&best), "{best}");
        assert!(Mel::new().run(&[]).is_empty());
    }
}
