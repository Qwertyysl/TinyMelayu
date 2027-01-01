//! Inner loops, chosen at run time for the CPU at hand.
//!
//! A panel is 16 outputs. For each group of inputs it holds 16 scales (f16) and four lines of 64 bytes, in which four neighbouring inputs of
//! one output lie together, since that is what the processors' 8-bit products take:
//!
//! * narrow, 4 bits, 32 inputs: each byte holds a weight of the first 16 inputs in its low half and one of the last 16 in its high half, plus 8;
//! * wide, 6 bits in a byte, 16 inputs: plus 32.
use nusatts_core::container::f16_to_f32;

pub const ROWS: usize = 16;
/// Bytes of a group in a panel.
pub const GROUP: usize = 2 * ROWS + 256;
/// Inputs (of several words) multiplied at a time.
pub const WORDS: usize = 6;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Isa {
    Plain,
    #[cfg(target_arch = "x86_64")]
    Avx2,
    #[cfg(target_arch = "x86_64")]
    Avx512,
}

pub fn isa() -> Isa {
    static ISA: std::sync::OnceLock<Isa> = std::sync::OnceLock::new();
    *ISA.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            let want = std::env::var("NUSATTS_ISA").unwrap_or_default();
            if want != "plain" && is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") && is_x86_feature_detected!("f16c") {
                let big = is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw") && is_x86_feature_detected!("avx512vnni");
                return if big && want != "avx2" { Isa::Avx512 } else { Isa::Avx2 };
            }
        }
        Isa::Plain
    })
}

/// Inputs in 8 bits: a scale for each 32, and the sum of each 16.
#[derive(Default)]
pub struct Input {
    pub width: usize,
    pub q: Vec<i8>,
    pub scale: Vec<f32>,
    pub sum: Vec<i32>,
}

/// Defines `$name`, which runs the body compiled for the CPU at hand.
macro_rules! dispatch {
    ($(#[$m:meta])* pub fn $name:ident($($a:ident: $t:ty),* $(,)?) $(-> $r:ty)? = $body:ident) => {
        $(#[$m])*
        pub fn $name($($a: $t),*) $(-> $r)? {
            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(enable = "avx2,fma")]
                unsafe fn avx2($($a: $t),*) $(-> $r)? { $body::<true>($($a),*) }
                #[target_feature(enable = "avx512f,avx512bw,avx2,fma")]
                unsafe fn avx512($($a: $t),*) $(-> $r)? { $body::<true>($($a),*) }
                // SAFETY: isa() returned the set only after checking that the CPU has it.
                match isa() {
                    Isa::Avx512 => return unsafe { avx512($($a),*) },
                    Isa::Avx2 => return unsafe { avx2($($a),*) },
                    Isa::Plain => {}
                }
            }
            $body::<{ cfg!(target_arch = "aarch64") }>($($a),*)
        }
    };
}

#[inline(always)]
fn fma<const F: bool>(a: f32, b: f32, c: f32) -> f32 {
    if F { a.mul_add(b, c) } else { a * b + c }
}

#[inline(always)]
fn quantise_body<const F: bool>(x: &[f32], out: &mut Input) {
    for g in x.chunks_exact(32) {
        let mut top = [0f32; 16];
        for c in g.chunks_exact(16) {
            for j in 0..16 {
                top[j] = if c[j].abs() > top[j] { c[j].abs() } else { top[j] };
            }
        }
        let scale = top.iter().fold(0f32, |a, x| a.max(*x)) / 127.0;
        let back = if scale > 0.0 { 1.0 / scale } else { 0.0 };
        let mut q = [0i8; 32];
        for j in 0..32 {
            let v = g[j] * back;
            // rounds half away from zero, as the usual implementations do
            q[j] = unsafe { (v + 0.5f32.copysign(v)).to_int_unchecked::<i32>() } as i8;
        }
        out.scale.push(scale);
        for c in q.chunks_exact(16) {
            out.sum.push(c.iter().map(|x| *x as i32).sum());
        }
        out.q.extend_from_slice(&q);
    }
}
dispatch! { pub fn quantise_into(x: &[f32], out: &mut Input) = quantise_body }

impl Input {
    /// `x`: any number of rows of `width` finite numbers; `width` is a multiple of 32.
    pub fn set(&mut self, x: &[f32], width: usize) {
        self.width = width;
        self.q.clear();
        self.scale.clear();
        self.sum.clear();
        quantise_into(x, self);
    }
    pub fn rows(&self) -> usize {
        self.q.len() / self.width
    }
    fn row(&self, r: usize) -> Row<'_> {
        let (w, g) = (self.width, self.width / 32);
        Row { q: &self.q[r * w..][..w], scale: &self.scale[r * g..][..g], sum: &self.sum[2 * r * g..][..2 * g] }
    }
}

#[derive(Clone, Copy)]
struct Row<'a> {
    q: &'a [i8],
    scale: &'a [f32],
    sum: &'a [i32],
}

fn plain<const WIDE: bool>(panel: &[u8], x: Row, out: &mut [f32; ROWS]) {
    let n = if WIDE { 16 } else { 32 };
    for (g, b) in panel.chunks_exact(GROUP).enumerate() {
        let (scale, w) = b.split_at(2 * ROWS);
        let q = &x.q[g * n..][..n];
        for r in 0..ROWS {
            let mut s = 0i32;
            for l in 0..4 {
                for k in 0..4 {
                    let b = w[64 * l + 4 * r + k];
                    if WIDE {
                        s += (b as i32 - 32) * q[4 * l + k] as i32;
                    } else {
                        s += ((b & 15) as i32 - 8) * q[4 * l + k] as i32 + ((b >> 4) as i32 - 8) * q[16 + 4 * l + k] as i32;
                    }
                }
            }
            out[r] += s as f32 * (x.scale[g * n / 32] * f16_to_f32(u16::from_le_bytes([scale[2 * r], scale[2 * r + 1]])));
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::{Row, GROUP, ROWS};
    use std::arch::x86_64::*;

    /// Asks for what is needed some groups later. The processor's own guesses stop at every 4 KB; this made one thread 1.4 times as fast.
    #[inline(always)]
    unsafe fn fetch(p: *const u8) {
        for line in 0..GROUP.div_ceil(64) {
            _mm_prefetch::<_MM_HINT_T0>(p.wrapping_add(16 * GROUP + 64 * line).cast());
        }
    }

    /// # Safety
    /// The CPU has AVX-512F, BW and VNNI, the panel has as many groups as the rows, and the rows are as wide as they say.
    #[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
    pub unsafe fn panel512<const WIDE: bool, const M: usize>(panel: &[u8], x: &[Row; M], out: &mut [[f32; ROWS]; M]) {
        let n = if WIDE { 16 } else { 32 };
        let mut total = [_mm512_setzero_ps(); M];
        let low = _mm512_set1_epi8(15);
        for g in 0..panel.len() / GROUP {
            let p = panel.as_ptr().add(g * GROUP);
            fetch(p);
            let scale = _mm512_cvtph_ps(_mm256_loadu_si256(p.cast()));
            let mut sum = [_mm512_setzero_si512(); M];
            for m in 0..M {
                sum[m] = _mm512_set1_epi32(if WIDE { -32 * *x[m].sum.get_unchecked(g) } else { -8 * (*x[m].sum.get_unchecked(2 * g) + *x[m].sum.get_unchecked(2 * g + 1)) });
            }
            for l in 0..4 {
                let w = _mm512_loadu_si512(p.add(2 * ROWS + 64 * l).cast());
                let (a, b) = if WIDE { (w, w) } else { (_mm512_and_si512(w, low), _mm512_and_si512(_mm512_srli_epi16::<4>(w), low)) };
                for m in 0..M {
                    let q = x[m].q.as_ptr().add(g * n + 4 * l);
                    sum[m] = _mm512_dpbusd_epi32(sum[m], a, _mm512_set1_epi32(q.cast::<i32>().read_unaligned()));
                    if !WIDE {
                        sum[m] = _mm512_dpbusd_epi32(sum[m], b, _mm512_set1_epi32(q.add(16).cast::<i32>().read_unaligned()));
                    }
                }
            }
            for m in 0..M {
                let s = _mm512_mul_ps(scale, _mm512_set1_ps(*x[m].scale.get_unchecked(g * n / 32)));
                total[m] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(sum[m]), s, total[m]);
            }
        }
        for m in 0..M {
            _mm512_storeu_ps(out[m].as_mut_ptr(), total[m]);
        }
    }

    /// # Safety
    /// The CPU has AVX2, FMA and F16C; the rest as above.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn panel256<const WIDE: bool, const M: usize>(panel: &[u8], x: &[Row; M], out: &mut [[f32; ROWS]; M]) {
        let n = if WIDE { 16 } else { 32 };
        let (low, one) = (_mm256_set1_epi8(15), _mm256_set1_epi16(1));
        for half in 0..2 {
            let mut total = [_mm256_setzero_ps(); M];
            for g in 0..panel.len() / GROUP {
                let p = panel.as_ptr().add(g * GROUP);
                fetch(p);
                let scale = _mm256_cvtph_ps(_mm_loadu_si128(p.add(16 * half).cast()));
                // pairs fit 16 bits: 8 x 2 x 15 x 127, or for the wide ones 2 x 2 x 63 x 127
                let (mut sum, mut more) = ([_mm256_setzero_si256(); M], [_mm256_setzero_si256(); M]);
                for l in 0..4 {
                    let w = _mm256_loadu_si256(p.add(2 * ROWS + 64 * l + 32 * half).cast());
                    let (a, b) = if WIDE { (w, w) } else { (_mm256_and_si256(w, low), _mm256_and_si256(_mm256_srli_epi16::<4>(w), low)) };
                    for m in 0..M {
                        let q = x[m].q.as_ptr().add(g * n + 4 * l);
                        let s = _mm256_maddubs_epi16(a, _mm256_set1_epi32(q.cast::<i32>().read_unaligned()));
                        if WIDE && l >= 2 {
                            more[m] = _mm256_add_epi16(more[m], s);
                        } else {
                            sum[m] = _mm256_add_epi16(sum[m], s);
                        }
                        if !WIDE {
                            sum[m] = _mm256_add_epi16(sum[m], _mm256_maddubs_epi16(b, _mm256_set1_epi32(q.add(16).cast::<i32>().read_unaligned())));
                        }
                    }
                }
                for m in 0..M {
                    let mut s = _mm256_madd_epi16(sum[m], one);
                    let off = if WIDE {
                        s = _mm256_add_epi32(s, _mm256_madd_epi16(more[m], one));
                        32 * *x[m].sum.get_unchecked(g)
                    } else {
                        8 * (*x[m].sum.get_unchecked(2 * g) + *x[m].sum.get_unchecked(2 * g + 1))
                    };
                    let s = _mm256_cvtepi32_ps(_mm256_sub_epi32(s, _mm256_set1_epi32(off)));
                    total[m] = _mm256_fmadd_ps(s, _mm256_mul_ps(scale, _mm256_set1_ps(*x[m].scale.get_unchecked(g * n / 32))), total[m]);
                }
            }
            for m in 0..M {
                _mm256_storeu_ps(out[m].as_mut_ptr().add(8 * half), total[m]);
            }
        }
    }

    /// # Safety
    /// The CPU has AVX2, FMA and F16C. `panel` holds 16 numbers of 16 bits for each number of a row of `x`.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn half256(panel: &[u8], x: &[f32], out: &mut [f32; ROWS]) {
        let (mut a, mut b) = (_mm256_setzero_ps(), _mm256_setzero_ps());
        for (k, v) in x.iter().enumerate() {
            let p = panel.as_ptr().add(32 * k);
            let v = _mm256_set1_ps(*v);
            a = _mm256_fmadd_ps(v, _mm256_cvtph_ps(_mm_loadu_si128(p.cast())), a);
            b = _mm256_fmadd_ps(v, _mm256_cvtph_ps(_mm_loadu_si128(p.add(16).cast())), b);
        }
        _mm256_storeu_ps(out.as_mut_ptr(), a);
        _mm256_storeu_ps(out.as_mut_ptr().add(8), b);
    }
}

/// Rows `first..` (as many as `out` has, at most [`WORDS`]) of `x` times a panel.
pub fn panel<const WIDE: bool>(p: &[u8], x: &Input, first: usize, out: &mut [[f32; ROWS]]) {
    let groups = x.width / if WIDE { 16 } else { 32 };
    assert_eq!(p.len(), groups * GROUP);
    macro_rules! go {
        ($f:path) => {{
            macro_rules! m {
                ($m:literal) => {{
                    let rows: [Row; $m] = std::array::from_fn(|m| x.row(first + m));
                    // SAFETY: isa() checked the CPU; the sizes were checked above and in `row`.
                    unsafe { $f(p, &rows, out.try_into().unwrap()) }
                }};
            }
            match out.len() {
                1 => m!(1),
                2 => m!(2),
                3 => m!(3),
                4 => m!(4),
                5 => m!(5),
                6 => m!(6),
                n => unreachable!("{n} rows at a time"),
            }
        }};
    }
    match isa() {
        #[cfg(target_arch = "x86_64")]
        Isa::Avx512 => go!(x86::panel512::<WIDE, _>),
        #[cfg(target_arch = "x86_64")]
        Isa::Avx2 => go!(x86::panel256::<WIDE, _>),
        Isa::Plain => {
            for (m, o) in out.iter_mut().enumerate() {
                *o = [0.0; ROWS];
                plain::<WIDE>(p, x.row(first + m), o);
            }
        }
    }
}

/// A row times a panel of weights of 16 bits, 16 outputs for each input.
pub fn panel_half(p: &[u8], x: &[f32], out: &mut [f32; ROWS]) {
    assert_eq!(p.len(), 32 * x.len());
    #[cfg(target_arch = "x86_64")]
    if isa() != Isa::Plain {
        // SAFETY: isa() checked the CPU, and the size was checked above.
        return unsafe { x86::half256(p, x, out) };
    }
    *out = [0.0; ROWS];
    for (v, w) in x.iter().zip(p.chunks_exact(32)) {
        for r in 0..ROWS {
            out[r] += v * f16_to_f32(u16::from_le_bytes([w[2 * r], w[2 * r + 1]]));
        }
    }
}

#[inline(always)]
fn dot_body<const F: bool>(a: &[f32], b: &[f32]) -> f32 {
    let mut s = [0f32; 64];
    let n = a.len().min(b.len());
    let (a, b) = (&a[..n], &b[..n]);
    for (a, b) in a.chunks_exact(64).zip(b.chunks_exact(64)) {
        for j in 0..64 {
            s[j] = fma::<F>(a[j], b[j], s[j]);
        }
    }
    let whole = n / 64 * 64;
    s.iter().sum::<f32>() + a[whole..].iter().zip(&b[whole..]).map(|(a, b)| a * b).sum::<f32>()
}
dispatch! { pub fn dot(a: &[f32], b: &[f32]) -> f32 = dot_body }

#[inline(always)]
fn add_times_body<const F: bool>(y: &mut [f32], x: &[f32], by: f32) {
    for (y, x) in y.iter_mut().zip(x) {
        *y = fma::<F>(*x, by, *y);
    }
}
dispatch! {
    /// `y += x * by`
    pub fn add_times(y: &mut [f32], x: &[f32], by: f32) = add_times_body
}

/// e^x; 0 below -87.
#[inline(always)]
fn exp<const F: bool>(x: f32) -> f32 {
    let x = if x < 88.0 { x } else { 88.0 };
    let y = if x > -87.0 { x } else { -87.0 };
    let n = (y * std::f32::consts::LOG2_E + 12582912.0) - 12582912.0; // to the nearest whole number
    let r = fma::<F>(n, -0.693_145_75, y);
    let r = fma::<F>(n, -1.428_606_8e-6, r);
    let p = fma::<F>(1.0 / 720.0, r, 1.0 / 120.0);
    let p = fma::<F>(p, r, 1.0 / 24.0);
    let p = fma::<F>(p, r, 1.0 / 6.0);
    let p = fma::<F>(p, r, 0.5);
    let p = fma::<F>(p, r, 1.0);
    let p = fma::<F>(p, r, 1.0);
    // SAFETY: n is between -126 and 127
    let two = f32::from_bits(((unsafe { n.to_int_unchecked::<i32>() } + 127) << 23) as u32);
    if x > -87.0 { p * two } else { 0.0 }
}

#[inline(always)]
fn softmax_body<const F: bool>(x: &mut [f32]) {
    let top = x.iter().fold(f32::MIN, |a, b| if *b > a { *b } else { a });
    for v in x.iter_mut() {
        *v = exp::<F>(*v - top);
    }
    let s = 1.0 / x.iter().sum::<f32>();
    for v in x.iter_mut() {
        *v *= s;
    }
}
dispatch! { pub fn softmax(x: &mut [f32]) = softmax_body }

#[inline(always)]
fn gate_body<const F: bool>(x: &mut [f32], by: &[f32]) {
    for (v, by) in x.iter_mut().zip(by) {
        // 0.5 (1 + tanh t) = 1 / (1 + e^-2t)
        let t = 0.797_884_6 * *v * fma::<F>(0.044715 * *v, *v, 1.0);
        *v = *v / (1.0 + exp::<F>(-2.0 * t)) * by;
    }
}
dispatch! {
    /// `x = gelu(x) * by`, with the GELU that is made of a tanh.
    pub fn gate(x: &mut [f32], by: &[f32]) = gate_body
}

#[inline(always)]
fn norm_body<const F: bool>(x: &mut [f32], eps: f32, scale: Option<&[f32]>) {
    let g = 1.0 / (dot_body::<F>(x, x) / x.len() as f32 + eps).sqrt();
    match scale {
        Some(s) => x.iter_mut().zip(s).for_each(|(x, s)| *x *= g * s),
        None => x.iter_mut().for_each(|x| *x *= g),
    }
}
dispatch! {
    /// Root-mean-square norm of one row.
    pub fn norm(x: &mut [f32], eps: f32, scale: Option<&[f32]>) = norm_body
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn panels_are_what_plain_code_makes() {
        let mut n = 7u32;
        let mut next = || {
            n = n.wrapping_mul(1664525).wrapping_add(1013904223);
            n >> 16
        };
        let x: Vec<f32> = (0..WORDS * 64).map(|_| next() as f32 / 9000.0 - 3.6).collect();
        let mut input = Input::default();
        input.set(&x, 64);
        for wide in [false, true] {
            let groups = if wide { 4 } else { 2 };
            let mut p = vec![];
            for _ in 0..groups {
                p.extend((0..ROWS).flat_map(|_| nusatts_core::container::f32_to_f16(0.01 + next() as f32 / 1e6).to_le_bytes()));
                p.extend((0..256).map(|_| next() as u8 & if wide { 63 } else { 255 }));
            }
            for rows in 1..=WORDS {
                let mut got = vec![[1f32; ROWS]; rows];
                if wide { panel::<true>(&p, &input, 0, &mut got) } else { panel::<false>(&p, &input, 0, &mut got) };
                for (m, got) in got.iter().enumerate() {
                    let mut want = [0f32; ROWS];
                    if wide { plain::<true>(&p, input.row(m), &mut want) } else { plain::<false>(&p, input.row(m), &mut want) };
                    assert!(got.iter().zip(want).all(|(a, b)| (a - b).abs() < 1e-3), "{got:?} {want:?}");
                }
            }
        }
    }

    #[test]
    fn functions() {
        for i in -400..400 {
            let x = i as f32 / 10.0;
            assert!((exp::<false>(x) - x.exp()).abs() <= 3e-6 * x.exp(), "{x}");
            let mut g = [x];
            gate(&mut g, &[1.0]);
            let want = 0.5 * x as f64 * (1.0 + ((2.0 / std::f64::consts::PI).sqrt() * (x as f64 + 0.044715 * (x as f64).powi(3))).tanh());
            assert!((g[0] as f64 - want).abs() < 1e-5, "{x} {} {want}", g[0]);
        }
        let mut s = [1.0, 2.0, 3.0, -200.0];
        softmax(&mut s);
        assert!((s[2] - 0.66524094).abs() < 1e-5 && s[3] == 0.0);
    }
}
