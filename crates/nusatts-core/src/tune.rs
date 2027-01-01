//! 4-bit weights fitted to a layer's real inputs (the method of GPTQ, Frantar et al. 2022): weights are rounded input by input, and what the
//! rounding of one changes in the layer's output is made good, as far as it can be, by the weights still to come.
use crate::container::{f16_to_f32, f32_to_f16};
use crate::kernels::{panel_mul, NR};
use crate::linear::{best_scale, code, GROUP};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

/// `sum x x^T` over the input frames a layer has seen.
pub struct Products {
    pub frames: usize,
    /// `[inputs, inputs]`.
    pub sum: Vec<f32>,
}

/// The products of every layer, by the layer's name.
pub type Seen = Arc<Mutex<HashMap<String, Products>>>;

pub(crate) struct Watch {
    all: Seen,
    name: String,
    inputs: usize,
}

impl Watch {
    pub(crate) fn new(all: &Seen, name: &str, inputs: usize) -> Self {
        Self { all: all.clone(), name: name.into(), inputs }
    }

    pub(crate) fn see(&self, x: &[f32]) {
        let n = self.inputs;
        let mut all = self.all.lock().unwrap_or_else(|p| p.into_inner());
        let p = all.entry(self.name.clone()).or_insert_with(|| Products { frames: 0, sum: vec![0.0; n * n] });
        for x in x.chunks(512 * n) {
            let t = x.len() / n;
            p.frames += t;
            let across: Vec<f32> = (0..n * t).map(|k| x[k % t * n + k / t]).collect();
            let (mut panel, mut y) = (vec![0.0; t * NR], vec![0.0; n * n]);
            for at in (0..n).step_by(NR) {
                panel.fill(0.0);
                let m = NR.min(n - at);
                for (p, x) in panel.chunks_exact_mut(NR).zip(x.chunks_exact(n)) {
                    p[..m].copy_from_slice(&x[at..at + m]);
                }
                panel_mul(&across, t, &panel, &mut y, n, at);
            }
            p.sum.iter_mut().zip(&y).for_each(|(s, y)| *s += y);
        }
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    let mut s = [0.0; 8];
    let (x, y) = (a.chunks_exact(8), b.chunks_exact(8));
    let rest: f64 = x.remainder().iter().zip(y.remainder()).map(|(a, b)| a * b).sum();
    for (x, y) in x.zip(y) {
        for i in 0..8 {
            s[i] += x[i] * y[i];
        }
    }
    s.iter().sum::<f64>() + rest
}

/// The upper triangular U with `U^T U = H^-1`, rows one after another; None when H is not positive definite.
fn inverse_root(h: &[f64], n: usize) -> Option<Vec<f64>> {
    // H with both axes reversed is L L^T; then U is the inverse of L, reversed again
    let mut l = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            let (a, b) = l.split_at(i * n);
            let s = h[(n - 1 - i) * n + n - 1 - j] - if j < i { dot(&a[j * n..][..j], &b[..j]) } else { dot(&b[..i], &b[..i]) };
            l[i * n + j] = if j < i {
                s / l[j * n + j]
            } else if s > 0.0 {
                s.sqrt()
            } else {
                return None;
            };
        }
    }
    let mut inv = vec![0.0; n * n];
    for i in 0..n {
        let (done, row) = inv.split_at_mut(i * n);
        let row = &mut row[..n];
        for k in 0..i {
            let f = l[i * n + k];
            row[..=k].iter_mut().zip(&done[k * n..][..=k]).for_each(|(r, d)| *r -= f * d);
        }
        row[i] = 1.0;
        let g = 1.0 / l[i * n + i];
        row[..=i].iter_mut().for_each(|r| *r *= g);
    }
    inv.reverse();
    Some(inv)
}

/// Row-major weights `[outputs, inputs]` -> scales (f16 bits) `[outputs, groups]` and codes `[outputs, inputs]`.
pub(crate) fn fit(w: &[f32], outputs: usize, inputs: usize, p: &Products, low: f32) -> (Vec<u16>, Vec<i8>) {
    let (n, groups) = (inputs, inputs.div_ceil(GROUP));
    let mut h: Vec<f64> = p.sum.iter().map(|x| *x as f64 / p.frames.max(1) as f64).collect();
    let mean = (0..n).map(|i| h[i * n + i]).sum::<f64>() / n as f64;
    let mut damp = 0.01 * mean.max(1e-9);
    let u = loop {
        (0..n).for_each(|i| h[i * n + i] += damp);
        if let Some(u) = inverse_root(&h, n) {
            break u;
        }
        damp *= 10.0;
    };
    // an input at a time, for all outputs
    let mut x: Vec<f32> = (0..n * outputs).map(|k| w[k % outputs * n + k / outputs]).collect();
    let (mut scale, mut codes) = (vec![0u16; outputs * groups], vec![0i8; outputs * n]);
    let mut error = vec![0f32; outputs];
    for i in 0..n {
        let g = i / GROUP;
        if i % GROUP == 0 {
            for o in 0..outputs {
                let row: Vec<f32> = (i..(i + GROUP).min(n)).map(|i| x[i * outputs + o]).collect();
                scale[o * groups + g] = f32_to_f16(best_scale(&row, low));
            }
        }
        let d = u[i * n + i];
        for o in 0..outputs {
            let s = f16_to_f32(scale[o * groups + g]);
            let c = code(x[i * outputs + o], s, low);
            codes[o * n + i] = c;
            error[o] = ((x[i * outputs + o] - c as f32 * s) as f64 / d) as f32;
        }
        for j in i + 1..n {
            let f = u[i * n + j] as f32;
            x[j * outputs..][..outputs].iter_mut().zip(&error).for_each(|(x, e)| *x -= f * e);
        }
    }
    (scale, codes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Linear, Precision};

    #[test]
    fn root_and_gain() {
        let n = 70;
        let mut s = 1u32;
        let mut r = || {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            (s >> 8) as f32 / (1 << 23) as f32 - 1.0
        };
        // inputs that move together, as real ones do
        let mix: Vec<f32> = (0..8 * n).map(|_| r()).collect();
        let x: Vec<f32> = (0..400).flat_map(|_| {
            let z: Vec<f32> = (0..8).map(|_| r()).collect();
            (0..n).map(|i| (0..8).map(|k| z[k] * mix[k * n + i]).sum::<f32>() + 0.1 * r()).collect::<Vec<_>>()
        }).collect();
        let all = Seen::default();
        Watch::new(&all, "l", n).see(&x);
        let all = all.lock().unwrap();
        let p = &all["l"];
        let h: Vec<f64> = p.sum.iter().map(|x| *x as f64).collect();
        let want: f32 = (0..400).map(|t| x[t * n + 3] * x[t * n + 65]).sum();
        assert!((p.sum[3 * n + 65] - want).abs() < 1e-2);
        let u = inverse_root(&h, n).unwrap();
        // U H U^T = 1
        for (i, j) in [(0, 0), (5, 5), (5, 60), (69, 69), (0, 69)] {
            let v: f64 = (0..n).map(|a| u[i * n + a] * (0..n).map(|b| h[a * n + b] * u[j * n + b]).sum::<f64>()).sum();
            assert!((v - (i == j) as u8 as f64).abs() < 1e-6, "{i} {j} {v}");
        }
        let w: Vec<f32> = (0..20 * n).map(|_| r()).collect();
        let run = |l: Linear| {
            let mut y = vec![];
            l.run(&x, &mut y, &mut vec![]);
            y
        };
        let exact = run(Linear::new(&w, None, 20, n, Precision::F32));
        let far = |y: Vec<f32>| y.iter().zip(&exact).map(|(a, b)| (a - b).powi(2)).sum::<f32>();
        for bits in [Precision::Q4, Precision::Q3] {
            let (plain, tuned) = (far(run(Linear::new(&w, None, 20, n, bits))), far(run(Linear::tuned(&w, None, 20, n, p, bits))));
            assert!(tuned < 0.3 * plain, "{bits:?} {tuned} {plain}");
        }
    }
}
