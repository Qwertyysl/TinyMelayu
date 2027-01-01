//! Matrices laid out for the kernels.
use crate::gguf::{Gguf, Tensor, F16, Q4_0, Q6_K};
use crate::kernels::{self, Input, GROUP, ROWS, WORDS};
use crate::team::{Parts, Team};
use anyhow::{bail, ensure, Result};
use nusatts_core::container::{f16_to_f32, f32_to_f16};
use memmap2::MmapMut;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

/// Where all matrices of a model lie, one after the other, in large pages where the system has them: so the processor spends less time looking up
/// where memory is.
pub struct Store {
    // only `bytes` reaches the memory
    _map: MmapMut,
    bytes: Parts<u8>,
    used: AtomicUsize,
}

impl Store {
    /// Room for the matrices that `f` has under the names for which `wanted`.
    pub fn new(f: &Gguf, wanted: impl Fn(&str) -> bool) -> Result<Arc<Self>> {
        let n = f.tensors.iter().filter(|(k, t)| wanted(k) && t.shape.len() == 2).map(|(_, t)| Ok(layout(t)?.1 * t.shape[1].div_ceil(ROWS))).sum::<Result<usize>>()?;
        let mut map = MmapMut::map_anon(n.max(1))?;
        #[cfg(target_os = "linux")]
        let _ = map.advise(memmap2::Advice::HugePage);
        Ok(Arc::new(Self { bytes: Parts::new(&mut map), _map: map, used: AtomicUsize::new(0) }))
    }
}

/// How a tensor is laid out, and the bytes of a panel.
fn layout(t: &Tensor) -> Result<(Kind, usize)> {
    let inputs = t.shape[0];
    Ok(match t.kind {
        Q4_0 => (Kind::Narrow, inputs / 32 * GROUP),
        Q6_K => (Kind::Wide, inputs / 16 * GROUP),
        F16 => (Kind::Half, inputs * 2 * ROWS),
        _ => bail!("a matrix is not of a kind that is read here"),
    })
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Narrow,
    Wide,
    Half,
}

pub struct Matrix {
    pub inputs: usize,
    pub outputs: usize,
    kind: Kind,
    store: Arc<Store>,
    from: usize,
    size: usize,
}

const Q6_ROW: usize = 210;

/// The weights of a block of 256 (6 bits each, plus 32) and the scales of its 16 groups.
fn q6_block(b: &[u8], w: &mut [u8; 256], scale: &mut [f32; 16]) {
    let (low, rest) = b.split_at(128);
    let (high, sc) = rest.split_at(64);
    let d = f16_to_f32(u16::from_le_bytes([sc[16], sc[17]]));
    for (s, c) in scale.iter_mut().zip(sc) {
        *s = d * *c as i8 as f32;
    }
    for half in 0..2 {
        for l in 0..32 {
            let (a, b, h) = (low[64 * half + l], low[64 * half + 32 + l], high[32 * half + l]);
            let w = &mut w[128 * half..];
            w[l] = a & 15 | (h & 3) << 4;
            w[32 + l] = b & 15 | (h >> 2 & 3) << 4;
            w[64 + l] = a >> 4 | (h >> 4 & 3) << 4;
            w[96 + l] = b >> 4 | (h >> 6) << 4;
        }
    }
}

/// A row of a table in Q4_0, Q6_K or F16, times `by`.
pub fn row(kind: u32, b: &[u8], by: f32, out: &mut [f32]) {
    match kind {
        Q4_0 => {
            for (b, out) in b.chunks_exact(18).zip(out.chunks_exact_mut(32)) {
                let d = f16_to_f32(u16::from_le_bytes([b[0], b[1]])) * by;
                for (i, w) in b[2..].iter().enumerate() {
                    out[i] = ((w & 15) as i32 - 8) as f32 * d;
                    out[16 + i] = ((w >> 4) as i32 - 8) as f32 * d;
                }
            }
        }
        F16 => b.chunks_exact(2).zip(out).for_each(|(b, o)| *o = f16_to_f32(u16::from_le_bytes([b[0], b[1]])) * by),
        _ => q6_row(b, by, out),
    }
}

fn q6_row(b: &[u8], by: f32, out: &mut [f32]) {
    for (b, out) in b.chunks_exact(Q6_ROW).zip(out.chunks_exact_mut(256)) {
        let (mut w, mut scale) = ([0u8; 256], [0f32; 16]);
        q6_block(b, &mut w, &mut scale);
        for ((o, w), s) in out.chunks_exact_mut(16).zip(w.chunks_exact(16)).zip(scale) {
            for (o, w) in o.iter_mut().zip(w) {
                *o = (*w as i32 - 32) as f32 * (s * by);
            }
        }
    }
}

impl Matrix {
    pub fn load(store: &Arc<Store>, f: &Gguf, name: &str, inputs: usize, outputs: usize, team: &mut Team) -> Result<Self> {
        let t = f.tensor(name)?;
        ensure!(t.shape == [inputs, outputs], "tensor {name} is {:?}, expected [{inputs}, {outputs}]", t.shape);
        let src = f.bytes(t);
        let (kind, size) = layout(t)?;
        let count = outputs.div_ceil(ROWS);
        let start = store.used.fetch_add(count * size, Ordering::Relaxed);
        // SAFETY: nobody else gets this part, and nobody reads it before this function returns
        let parts = Parts::new(unsafe { store.bytes.part(start, count * size) });
        let row = src.len() / outputs;
        team.each(count, |p| {
            // SAFETY: each panel is written once
            let to = unsafe { parts.part(p * size, size) };
            for r in 0..ROWS.min(outputs - p * ROWS) {
                let from = &src[(p * ROWS + r) * row..][..row];
                match kind {
                    Kind::Narrow => {
                        for (b, to) in from.chunks_exact(18).zip(to.chunks_exact_mut(GROUP)) {
                            to[2 * r..2 * r + 2].copy_from_slice(&b[..2]);
                            for l in 0..4 {
                                to[2 * ROWS + 64 * l + 4 * r..][..4].copy_from_slice(&b[2 + 4 * l..][..4]);
                            }
                        }
                    }
                    Kind::Wide => {
                        for (b, to) in from.chunks_exact(Q6_ROW).zip(to.chunks_exact_mut(16 * GROUP)) {
                            let (mut w, mut scale) = ([0u8; 256], [0f32; 16]);
                            q6_block(b, &mut w, &mut scale);
                            for ((w, s), to) in w.chunks_exact(16).zip(scale).zip(to.chunks_exact_mut(GROUP)) {
                                to[2 * r..2 * r + 2].copy_from_slice(&f32_to_f16(s).to_le_bytes());
                                for l in 0..4 {
                                    to[2 * ROWS + 64 * l + 4 * r..][..4].copy_from_slice(&w[4 * l..][..4]);
                                }
                            }
                        }
                    }
                    Kind::Half => {
                        for (b, to) in from.chunks_exact(2).zip(to.chunks_exact_mut(2 * ROWS)) {
                            to[2 * r..2 * r + 2].copy_from_slice(b);
                        }
                    }
                }
            }
        });
        f.forget(t);
        Ok(Self { inputs, outputs, kind, store: store.clone(), from: start, size })
    }

    fn panel(&self, p: usize) -> &[u8] {
        // SAFETY: after `load` the part is only read
        unsafe { self.store.bytes.part(self.from + p * self.size, self.size) }
    }
}

/// Numbers as Q4_0: for each 32 the scale with the least squared error near the usual one, where the extreme number gets -8.
pub fn to_q4(x: &[f32], out: &mut Vec<u8>) {
    for x in x.chunks_exact(32) {
        let code = |x: f32, d: f32| if d == 0.0 { 0.0 } else { (x / d + 0.5).floor().clamp(-8.0, 7.0) };
        let mut d = x.iter().fold(0f32, |a, x| if x.abs() > a.abs() { *x } else { a }) / -8.0;
        for _ in 0..4 {
            let (xq, qq) = x.iter().map(|x| (*x, code(*x, d))).fold((0.0, 0.0), |a, (x, q)| (a.0 + x * q, a.1 + q * q));
            d = f16_to_f32(f32_to_f16(if qq > 0.0 { xq / qq } else { 0.0 }));
        }
        out.extend(f32_to_f16(d).to_le_bytes());
        out.extend((0..16).map(|i| (code(x[i], d) + 8.0) as u8 | ((code(x[16 + i], d) + 8.0) as u8) << 4));
    }
}

/// Rows times matrices, several at once. `out` gets a row of `outputs` numbers for each row.
pub fn multiply(team: &mut Team, x: &Input, jobs: &mut [(&Matrix, &mut Vec<f32>)]) {
    let rows = x.rows();
    // pieces of some 16 panels, or so many that each thread gets a few
    let whole: usize = jobs.iter().map(|j| j.0.outputs.div_ceil(ROWS)).sum();
    let step = (whole / (4 * team.size())).clamp(1, 16);
    let mut pieces = vec![];
    let mut outs = vec![];
    for (j, (m, out)) in jobs.iter_mut().enumerate() {
        assert!(m.inputs == x.width && m.kind != Kind::Half);
        out.resize(rows * m.outputs, 0.0);
        outs.push((*m, Parts::new(&mut out[..])));
        pieces.extend((0..m.outputs.div_ceil(ROWS)).step_by(step).map(|p| (j, p)));
    }
    team.each(pieces.len(), |i| {
        let (j, first) = pieces[i];
        let (m, out) = &outs[j];
        for p in first..(first + step).min(m.outputs.div_ceil(ROWS)) {
            let n = ROWS.min(m.outputs - p * ROWS);
            for from in (0..rows).step_by(WORDS) {
                let mut y = [[0f32; ROWS]; WORDS];
                let y = &mut y[..WORDS.min(rows - from)];
                match m.kind {
                    Kind::Wide => kernels::panel::<true>(m.panel(p), x, from, y),
                    _ => kernels::panel::<false>(m.panel(p), x, from, y),
                }
                for (k, y) in y.iter().enumerate() {
                    // SAFETY: each panel writes other columns
                    unsafe { out.part((from + k) * m.outputs + p * ROWS, n) }.copy_from_slice(&y[..n]);
                }
            }
        }
    });
}

/// The same for one matrix of any kind, also of 16-bit floats.
pub fn multiply_any(team: &mut Team, x: &[f32], input: &mut Input, m: &Matrix, out: &mut Vec<f32>) {
    if m.kind != Kind::Half {
        input.set(x, m.inputs);
        return multiply(team, input, &mut [(m, out)]);
    }
    let rows = x.len() / m.inputs;
    out.resize(rows * m.outputs, 0.0);
    let parts = Parts::new(&mut out[..]);
    team.each(m.outputs.div_ceil(ROWS), |p| {
        let n = ROWS.min(m.outputs - p * ROWS);
        for r in 0..rows {
            let mut y = [0f32; ROWS];
            kernels::panel_half(m.panel(p), &x[r * m.inputs..][..m.inputs], &mut y);
            // SAFETY: each panel writes other columns
            unsafe { parts.part(r * m.outputs + p * ROWS, n) }.copy_from_slice(&y[..n]);
        }
    });
}
