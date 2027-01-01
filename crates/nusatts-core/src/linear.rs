//! `y = x W^T + b` over many frames, the operation nearly all of the model's work is made of.
//!
//! Weights are stored in panels of [`NR`] outputs: for each input, [`NR`] numbers that lie side by side. Packed weights stay packed in
//! memory; one panel at a time is unpacked to f32 in a scratch buffer and used for all frames of the call, so 8, 4 or 3 bits cost memory for
//! one panel and no activation is ever quantised.
//!
//! * `q8`: per output, a scale (f32); weights are i8.
//! * `q4`: per output and group of [`GROUP`] inputs, a scale (f16); weights are 4 bits in -8..=7.
//! * `q3`: the same in a file with 3 bits in -4..=3; in memory it is a `q4`.
use crate::container::{f16_to_f32, f32_to_f16, Container, Writer};
use crate::kernels::{self, NR};
use crate::tune::{self, Watch};
use anyhow::{bail, ensure, Result};

pub const GROUP: usize = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Precision {
    F32,
    Q8,
    Q4,
    Q3,
}

impl Precision {
    /// For weights with a scale for each group of inputs, the lowest code is minus this.
    pub(crate) fn lowest(self) -> Option<f32> {
        match self {
            Self::Q4 => Some(8.0),
            Self::Q3 => Some(4.0),
            _ => None,
        }
    }
}

impl std::str::FromStr for Precision {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> Result<Self> {
        Ok(match s {
            "f32" => Self::F32,
            "q8" => Self::Q8,
            "q4" => Self::Q4,
            "q3" => Self::Q3,
            _ => bail!("unknown precision {s:?}: f32, q8, q4 or q3"),
        })
    }
}

enum Weight {
    F32(Vec<f32>),
    Q8 { scale: Vec<f32>, w: Vec<i8> },
    /// `three`: no code is outside -4..=3, and 3 bits are enough in a file.
    Q4 { scale: Vec<u16>, w: Vec<u8>, three: bool },
}

pub struct Linear {
    pub inputs: usize,
    pub outputs: usize,
    bias: Option<Vec<f32>>,
    weight: Weight,
    /// Collects statistics of the inputs, when weights are about to be quantised with them (see [`crate::tune`]).
    watch: Option<Watch>,
}

/// Row-major `[outputs, inputs]` -> panels `[panel][input][NR]`, zero-padded.
fn to_panels(w: &[f32], outputs: usize, inputs: usize) -> Vec<f32> {
    let mut p = vec![0.0; outputs.div_ceil(NR) * inputs * NR];
    for o in 0..outputs {
        for i in 0..inputs {
            p[(o / NR) * inputs * NR + i * NR + o % NR] = w[o * inputs + i];
        }
    }
    p
}

impl Linear {
    /// From a row-major `[outputs, inputs]` matrix.
    pub fn new(w: &[f32], bias: Option<Vec<f32>>, outputs: usize, inputs: usize, precision: Precision) -> Self {
        assert_eq!(w.len(), outputs * inputs);
        let weight = match precision {
            Precision::F32 => Weight::F32(to_panels(w, outputs, inputs)),
            Precision::Q8 => {
                let mut scale = vec![0.0; outputs.next_multiple_of(NR)];
                for (s, r) in scale.iter_mut().zip(w.chunks_exact(inputs)) {
                    *s = r.iter().fold(0f32, |a, x| a.max(x.abs())) / 127.0;
                }
                let p = to_panels(w, outputs, inputs);
                let q = p.iter().enumerate().map(|(k, x)| {
                    let s = scale[k / (inputs * NR) * NR + k % NR];
                    if s > 0.0 { (x / s).round().clamp(-127.0, 127.0) as i8 } else { 0 }
                });
                Weight::Q8 { w: q.collect(), scale }
            }
            Precision::Q4 | Precision::Q3 => {
                let low = precision.lowest().expect("has codes");
                let groups = inputs.div_ceil(GROUP);
                let (mut scale, mut codes) = (vec![0u16; outputs * groups], vec![0i8; outputs * inputs]);
                for o in 0..outputs {
                    for g in 0..groups {
                        let at = o * inputs + g * GROUP..o * inputs + ((g + 1) * GROUP).min(inputs);
                        let s = f32_to_f16(best_scale(&w[at.clone()], low));
                        scale[o * groups + g] = s;
                        for (c, x) in codes[at.clone()].iter_mut().zip(&w[at]) {
                            *c = code(*x, f16_to_f32(s), low);
                        }
                    }
                }
                pack_q4(&scale, &codes, outputs, inputs, precision)
            }
        };
        Self { inputs, outputs, bias, weight, watch: None }
    }

    /// 4- or 3-bit weights chosen so that the layer's output on inputs like those of `h` changes least.
    pub fn tuned(w: &[f32], bias: Option<Vec<f32>>, outputs: usize, inputs: usize, h: &tune::Products, precision: Precision) -> Self {
        let (scale, codes) = tune::fit(w, outputs, inputs, h, precision.lowest().expect("4 or 3 bits"));
        Self { inputs, outputs, bias, weight: pack_q4(&scale, &codes, outputs, inputs, precision), watch: None }
    }

    /// The row-major matrix of an f32 layer, and its bias.
    pub fn plain(&self) -> Option<(Vec<f32>, Option<Vec<f32>>)> {
        let Weight::F32(p) = &self.weight else { return None };
        let (n, m) = (self.outputs, self.inputs);
        Some(((0..n * m).map(|k| p[(k / m / NR) * m * NR + k % m * NR + k / m % NR]).collect(), self.bias.clone()))
    }

    pub fn save(&self, w: &mut Writer, name: &str) {
        let shape = [self.outputs, self.inputs];
        match &self.weight {
            Weight::F32(p) => w.raw(name, "panel32", &shape, &p.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>()),
            Weight::Q8 { scale, w: q } => {
                let b: Vec<u8> = scale.iter().flat_map(|x| x.to_le_bytes()).chain(q.iter().map(|x| *x as u8)).collect();
                w.raw(name, "q8", &shape, &b)
            }
            Weight::Q4 { scale, w: q, three } => {
                let mut b: Vec<u8> = scale.iter().flat_map(|x| x.to_le_bytes()).collect();
                if *three {
                    b.extend(q.chunks_exact(4).flat_map(to_three));
                } else {
                    b.extend(q);
                }
                w.raw(name, if *three { "q3" } else { "q4" }, &shape, &b)
            }
        }
        if let Some(b) = &self.bias {
            w.f32(&format!("{name}.bias"), &[self.outputs], b);
        }
    }

    pub fn load(c: &Container, name: &str, outputs: usize, inputs: usize) -> Result<Self> {
        let e = c.entry(name)?.clone();
        ensure!(e.shape == [outputs, inputs], "layer {name} has shape {:?}, expected [{outputs}, {inputs}]", e.shape);
        let (panels, padded) = (outputs.div_ceil(NR), outputs.next_multiple_of(NR));
        let n = panels * inputs * NR;
        let b = c.bytes(name)?;
        let need = match e.dtype.as_str() {
            "panel32" => 4 * n,
            "q8" => 4 * padded + n,
            "q4" => 2 * panels * inputs.div_ceil(GROUP) * NR + n / 2,
            "q3" => 2 * panels * inputs.div_ceil(GROUP) * NR + n / 8 * 3,
            d => bail!("layer {name}: unknown weight type {d}"),
        };
        ensure!(b.len() == need, "layer {name}: wrong size");
        let f32s = |b: &[u8]| b.chunks_exact(4).map(|x| f32::from_le_bytes([x[0], x[1], x[2], x[3]])).collect::<Vec<f32>>();
        let weight = match e.dtype.as_str() {
            "panel32" => Weight::F32(f32s(&b)),
            "q8" => Weight::Q8 { scale: f32s(&b[..4 * padded]), w: b[4 * padded..].iter().map(|x| *x as i8).collect() },
            _ => {
                let three = e.dtype == "q3";
                let (scale, w) = b.split_at(2 * panels * inputs.div_ceil(GROUP) * NR);
                let scale = scale.chunks_exact(2).map(|x| u16::from_le_bytes([x[0], x[1]])).collect();
                let w = if three { w.chunks_exact(3).flat_map(from_three).collect() } else { w.to_vec() };
                Weight::Q4 { scale, w, three }
            }
        };
        let b = format!("{name}.bias");
        let bias = if c.tensors.contains_key(&b) { Some(c.vec(&b, &[outputs])?) } else { None };
        Ok(Self { inputs, outputs, bias, weight, watch: c.watch.as_ref().map(|all| Watch::new(all, name, inputs)) })
    }

    /// `x`: `[frames, inputs]`; `y`: `[frames, outputs]`, overwritten.
    pub fn run(&self, x: &[f32], y: &mut Vec<f32>, scratch: &mut Vec<f32>) {
        let t = x.len() / self.inputs;
        debug_assert_eq!(x.len(), t * self.inputs);
        y.clear();
        y.resize(t * self.outputs, 0.0);
        if t == 0 {
            return;
        }
        if let Some(w) = &self.watch {
            w.see(x);
        }
        let size = self.inputs * NR;
        if !matches!(self.weight, Weight::F32(_)) {
            scratch.resize(scratch.len().max(size), 0.0);
        }
        for p in 0..self.outputs.div_ceil(NR) {
            let panel: &[f32] = match &self.weight {
                Weight::F32(w) => &w[p * size..][..size],
                Weight::Q8 { scale, w } => {
                    kernels::unpack_q8(&w[p * size..][..size], scale[p * NR..][..NR].try_into().unwrap(), &mut scratch[..size]);
                    &scratch[..size]
                }
                Weight::Q4 { scale, w, .. } => {
                    let groups = self.inputs.div_ceil(GROUP);
                    for g in 0..groups {
                        let (a, b) = (g * GROUP * NR, ((g + 1) * GROUP).min(self.inputs) * NR);
                        let mut s = [0.0; NR];
                        for (s, h) in s.iter_mut().zip(&scale[(p * groups + g) * NR..]) {
                            *s = f16_to_f32(*h);
                        }
                        kernels::unpack_q4(&w[(p * size + a) / 2..(p * size + b) / 2], &s, &mut scratch[a..b]);
                    }
                    &scratch[..size]
                }
            };
            kernels::panel_mul(x, self.inputs, panel, y, self.outputs, p * NR);
        }
        if let Some(b) = &self.bias {
            for r in y.chunks_exact_mut(self.outputs) {
                for (r, b) in r.iter_mut().zip(b) {
                    *r += b;
                }
            }
        }
    }
}

pub(crate) fn code(x: f32, scale: f32, low: f32) -> i8 {
    if scale != 0.0 {
        (x / scale).round().clamp(-low, low - 1.0) as i8
    } else {
        0
    }
}

/// Row-major codes `[outputs, inputs]` and scales `[outputs, groups]` -> panels.
fn pack_q4(scales: &[u16], codes: &[i8], outputs: usize, inputs: usize, precision: Precision) -> Weight {
    let (panels, groups) = (outputs.div_ceil(NR), inputs.div_ceil(GROUP));
    let mut scale = vec![0u16; panels * groups * NR];
    let mut w = vec![0u8; panels * inputs * NR / 2];
    for o in 0..outputs {
        for g in 0..groups {
            scale[((o / NR) * groups + g) * NR + o % NR] = scales[o * groups + g];
        }
        for i in 0..inputs {
            let k = (o / NR) * inputs * NR + i * NR + o % NR;
            w[k / 2] |= ((codes[o * inputs + i] + 8) as u8) << (4 * (k % 2));
        }
    }
    Weight::Q4 { scale, w, three: precision == Precision::Q3 }
}

/// Eight codes of 4 bits, all in 4..=11 (-4..=3 and 8 more), as eight of 3 bits; and back. Padding, which is 0 and counts for nothing, comes
/// back as the lowest code.
fn to_three(b: &[u8]) -> [u8; 3] {
    let x = (0..8).fold(0u32, |x, k| x | ((b[k / 2] >> (4 * (k % 2)) & 15).saturating_sub(4) as u32) << (3 * k));
    [x as u8, (x >> 8) as u8, (x >> 16) as u8]
}

fn from_three(b: &[u8]) -> [u8; 4] {
    let x = u32::from_le_bytes([b[0], b[1], b[2], 0]);
    std::array::from_fn(|k| (((x >> (6 * k) & 7) + 4) | (((x >> (6 * k + 3) & 7) + 4) << 4)) as u8)
}

/// The scale with the least squared error for one group of weights: the extreme value gets the lowest code, or a little less is clipped.
pub(crate) fn best_scale(row: &[f32], low: f32) -> f32 {
    let m = row.iter().fold(0f32, |a, x| if x.abs() > a.abs() { *x } else { a });
    if m == 0.0 {
        return 0.0;
    }
    let mut best = (f32::INFINITY, 0.0);
    for k in 0..24 {
        let mut s = m / -((5.8 + 0.13 * k as f32) * low / 8.0);
        // the least-squares scale for the rounding this scale gives
        for _ in 0..2 {
            let (mut xq, mut qq) = (0.0, 0.0);
            for x in row {
                let q = (x / s).round().clamp(-low, low - 1.0);
                xq += x * q;
                qq += q * q;
            }
            if qq > 0.0 && xq != 0.0 {
                s = xq / qq;
            }
        }
        let e = row.iter().map(|x| (x - s * (x / s).round().clamp(-low, low - 1.0)).powi(2)).sum::<f32>();
        if e < best.0 {
            best = (e, s);
        }
    }
    best.1
}

#[cfg(test)]
mod tests {
    use super::*;

    fn random(n: usize, mut s: u32) -> Vec<f32> {
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                (s >> 8) as f32 / (1 << 23) as f32 - 1.0
            })
            .collect()
    }

    #[test]
    fn matches_the_definition() {
        for (t, o, i) in [(1, 1, 1), (7, 17, 33), (13, 48, 100), (6, 3, 5)] {
            let (w, x, b) = (random(o * i, 1), random(t * i, 2), random(o, 3));
            let want: Vec<f32> = (0..t * o).map(|k| b[k % o] + (0..i).map(|j| x[k / o * i + j] * w[k % o * i + j]).sum::<f32>()).collect();
            for (p, tol) in [(Precision::F32, 1e-4), (Precision::Q8, 0.1), (Precision::Q4, 1.2), (Precision::Q3, 2.5)] {
                let l = Linear::new(&w, Some(b.clone()), o, i, p);
                let path = std::env::temp_dir().join(format!("nusatts-l-{}-{t}-{p:?}.ntts", std::process::id()));
                let mut wr = Writer::default();
                l.save(&mut wr, "l");
                wr.save(&path, serde_json::Value::Null).unwrap();
                let l2 = Linear::load(&Container::open(&path).unwrap(), "l", o, i).unwrap();
                std::fs::remove_file(path).unwrap();
                let (mut y, mut y2, mut s) = (vec![], vec![], vec![]);
                l.run(&x, &mut y, &mut s);
                l2.run(&x, &mut y2, &mut s);
                assert_eq!(y, y2);
                for (a, b) in y.iter().zip(&want) {
                    assert!((a - b).abs() < tol, "{p:?} {a} {b}");
                }
            }
        }
    }
}
