//! Inner loops. Each is written once in plain Rust and compiled for several instruction sets; the best one the CPU has is chosen at run time,
//! so one binary runs on any x86-64 (or ARM64, where NEON is always there).
use std::sync::OnceLock;

/// Outputs in a panel of weights.
pub const NR: usize = 16;
/// Frames multiplied at a time: as many as leave registers for the weights.
const MR: usize = 6;
#[cfg(target_arch = "x86_64")]
const MR_512: usize = 14;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Isa {
    Plain,
    #[cfg(target_arch = "x86_64")]
    Avx2,
    #[cfg(target_arch = "x86_64")]
    Avx512,
}

/// The instruction set in use. `NUSATTS_ISA=plain|avx2` picks a lower one, for tests and benchmarks.
pub fn isa() -> Isa {
    static ISA: OnceLock<Isa> = OnceLock::new();
    *ISA.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            let want = std::env::var("NUSATTS_ISA").unwrap_or_default();
            let avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
            if want == "plain" {
                return Isa::Plain;
            }
            if avx2 && want != "avx2" && is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw") && is_x86_feature_detected!("avx512vl") {
                return Isa::Avx512;
            }
            if avx2 {
                return Isa::Avx2;
            }
        }
        Isa::Plain
    })
}

/// Fused only where the hardware fuses: in software it would be a slow library call.
#[inline(always)]
fn fma<const F: bool>(a: f32, b: f32, c: f32) -> f32 {
    if F {
        a.mul_add(b, c)
    } else {
        a * b + c
    }
}

const PLAIN_FMA: bool = cfg!(target_arch = "aarch64");

/// Defines `$name`, which runs the body compiled for the CPU at hand.
macro_rules! dispatch {
    ($(#[$m:meta])* pub fn $name:ident($($a:ident: $t:ty),* $(,)?) = $body:ident) => {
        $(#[$m])*
        #[allow(clippy::too_many_arguments)]
        pub fn $name($($a: $t),*) {
            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(enable = "avx2,fma")]
                #[allow(clippy::too_many_arguments)]
                unsafe fn avx2($($a: $t),*) { $body::<true>($($a),*) }
                #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx2,fma")]
                #[allow(clippy::too_many_arguments)]
                unsafe fn avx512($($a: $t),*) { $body::<true>($($a),*) }
                // SAFETY: isa() returned the set only after checking that the CPU has it.
                match isa() {
                    Isa::Avx512 => return unsafe { avx512($($a),*) },
                    Isa::Avx2 => return unsafe { avx2($($a),*) },
                    Isa::Plain => {}
                }
            }
            $body::<PLAIN_FMA>($($a),*)
        }
    };
}

/// `M` frames times one panel. `x` holds `M * inputs` numbers, `panel` `inputs * NR`, and `M * NR` are written to `out`.
#[inline(always)]
#[cfg_attr(any(target_arch = "aarch64", target_arch = "wasm32"), allow(dead_code))]
fn block<const M: usize>(x: &[f32], inputs: usize, panel: &[f32], out: &mut [[f32; NR]]) {
    let mut acc = [[0f32; NR]; M];
    let rows: [&[f32]; M] = std::array::from_fn(|m| &x[m * inputs..][..inputs]);
    for (k, w) in panel.chunks_exact(NR).take(inputs).enumerate() {
        let w: &[f32; NR] = w.try_into().unwrap();
        for m in 0..M {
            let v = rows[m][k];
            for j in 0..NR {
                acc[m][j] = fma::<PLAIN_FMA>(v, w[j], acc[m][j]);
            }
        }
    }
    out[..M].copy_from_slice(&acc);
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::NR;
    use std::arch::x86_64::*;

    /// # Safety
    /// The CPU has AVX-512F.
    #[target_feature(enable = "avx512f")]
    pub unsafe fn block512<const M: usize>(x: &[f32], inputs: usize, panel: &[f32], out: &mut [[f32; NR]]) {
        assert!(x.len() >= M * inputs && panel.len() >= inputs * NR && out.len() >= M);
        let (x, w) = (x.as_ptr(), panel.as_ptr());
        let mut acc = [_mm512_setzero_ps(); M];
        for k in 0..inputs {
            // SAFETY: k < inputs and m < M, within the lengths checked above; the same holds for every access below.
            let v = _mm512_loadu_ps(w.add(k * NR));
            let mut m = 0;
            while m < M {
                acc[m] = _mm512_fmadd_ps(_mm512_set1_ps(*x.add(m * inputs + k)), v, acc[m]);
                m += 1;
            }
        }
        let mut m = 0;
        while m < M {
            _mm512_storeu_ps(out.as_mut_ptr().add(m).cast(), acc[m]);
            m += 1;
        }
    }

    /// # Safety
    /// The CPU has AVX2 and FMA.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn block256<const M: usize>(x: &[f32], inputs: usize, panel: &[f32], out: &mut [[f32; NR]]) {
        assert!(x.len() >= M * inputs && panel.len() >= inputs * NR && out.len() >= M);
        let (x, w) = (x.as_ptr(), panel.as_ptr());
        let (mut lo, mut hi) = ([_mm256_setzero_ps(); M], [_mm256_setzero_ps(); M]);
        for k in 0..inputs {
            // SAFETY: as above.
            let (a, b) = (_mm256_loadu_ps(w.add(k * NR)), _mm256_loadu_ps(w.add(k * NR + 8)));
            let mut m = 0;
            while m < M {
                let v = _mm256_broadcast_ss(&*x.add(m * inputs + k));
                lo[m] = _mm256_fmadd_ps(v, a, lo[m]);
                hi[m] = _mm256_fmadd_ps(v, b, hi[m]);
                m += 1;
            }
        }
        let mut m = 0;
        while m < M {
            let p: *mut f32 = out.as_mut_ptr().add(m).cast();
            _mm256_storeu_ps(p, lo[m]);
            _mm256_storeu_ps(p.add(8), hi[m]);
            m += 1;
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod arm {
    use super::NR;
    use std::arch::aarch64::*;

    /// # Safety
    /// None beyond the lengths, which are checked: every ARM64 CPU has NEON.
    pub unsafe fn block_neon<const M: usize>(x: &[f32], inputs: usize, panel: &[f32], out: &mut [[f32; NR]]) {
        assert!(x.len() >= M * inputs && panel.len() >= inputs * NR && out.len() >= M);
        let (x, w) = (x.as_ptr(), panel.as_ptr());
        let mut acc = [[vdupq_n_f32(0.0); 4]; M];
        for k in 0..inputs {
            // SAFETY: k < inputs and m < M, within the lengths checked above.
            let v = [vld1q_f32(w.add(k * NR)), vld1q_f32(w.add(k * NR + 4)), vld1q_f32(w.add(k * NR + 8)), vld1q_f32(w.add(k * NR + 12))];
            let mut m = 0;
            while m < M {
                let b = vdupq_n_f32(*x.add(m * inputs + k));
                acc[m][0] = vfmaq_f32(acc[m][0], v[0], b);
                acc[m][1] = vfmaq_f32(acc[m][1], v[1], b);
                acc[m][2] = vfmaq_f32(acc[m][2], v[2], b);
                acc[m][3] = vfmaq_f32(acc[m][3], v[3], b);
                m += 1;
            }
        }
        for m in 0..M {
            for j in 0..4 {
                vst1q_f32(out[m].as_mut_ptr().add(4 * j), acc[m][j]);
            }
        }
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod wasm {
    use super::NR;
    use std::arch::wasm32::*;

    #[cfg(target_feature = "relaxed-simd")]
    #[inline(always)]
    fn madd(a: v128, b: v128, c: v128) -> v128 {
        f32x4_relaxed_madd(a, b, c)
    }
    #[cfg(not(target_feature = "relaxed-simd"))]
    #[inline(always)]
    fn madd(a: v128, b: v128, c: v128) -> v128 {
        f32x4_add(f32x4_mul(a, b), c)
    }

    /// The panel is taken in two halves, so that sums and weights fit into the 16 registers of an x86 CPU.
    pub fn block128<const M: usize>(x: &[f32], inputs: usize, panel: &[f32], out: &mut [[f32; NR]]) {
        assert!(x.len() >= M * inputs && panel.len() >= inputs * NR && out.len() >= M);
        let (x, w) = (x.as_ptr(), panel.as_ptr());
        for half in [0, 8] {
            let mut acc = [[f32x4_splat(0.0); 2]; M];
            for k in 0..inputs {
                // SAFETY: k < inputs, m < M and half + 8 <= NR, within the lengths checked above; the same holds for the writes below.
                let v = unsafe { [v128_load(w.add(k * NR + half).cast()), v128_load(w.add(k * NR + half + 4).cast())] };
                let mut m = 0;
                while m < M {
                    let b = unsafe { v128_load32_splat(x.add(m * inputs + k).cast()) };
                    acc[m][0] = madd(v[0], b, acc[m][0]);
                    acc[m][1] = madd(v[1], b, acc[m][1]);
                    m += 1;
                }
            }
            for (o, a) in out.iter_mut().zip(&acc) {
                unsafe {
                    v128_store(o.as_mut_ptr().add(half).cast(), a[0]);
                    v128_store(o.as_mut_ptr().add(half + 4).cast(), a[1]);
                }
            }
        }
    }
}

/// Calls `$f` with the const number of frames that equals `$m`.
macro_rules! with_frames {
    (all $m:expr, [$($n:literal)*], $f:tt, $x:expr, $i:expr, $p:expr, $o:expr) => {
        match $m { $($n => with_frames!(arm $n, $f, $x, $i, $p, $o),)* _ => unreachable!() }
    };
    (arm $n:literal, [$($f:ident)::+], $x:expr, $i:expr, $p:expr, $o:expr) => { $($f)::+::<$n>($x, $i, $p, $o) };
    ($m:expr, [$($n:literal)*], $($f:ident)::+, $x:expr, $i:expr, $p:expr, $o:expr) => {
        with_frames!(all $m, [$($n)*], [$($f)::+], $x, $i, $p, $o)
    };
}

/// One panel: `y[t][at..at + NR] = sum_k x[t][k] * panel[k]` for every frame `t`.
pub fn panel_mul(x: &[f32], inputs: usize, panel: &[f32], y: &mut [f32], outputs: usize, at: usize) {
    let n = (outputs - at).min(NR);
    let mut out = [[0f32; NR]; 16];
    #[cfg(target_arch = "x86_64")]
    let most = if isa() == Isa::Avx512 { MR_512 } else { MR };
    #[cfg(not(target_arch = "x86_64"))]
    let most = MR;
    for (x, y) in x.chunks(most * inputs).zip(y.chunks_mut(most * outputs)) {
        let m = x.len() / inputs;
        match isa() {
            // SAFETY: isa() returned the set only after checking that the CPU has it.
            #[cfg(target_arch = "x86_64")]
            Isa::Avx512 => unsafe { with_frames!(m, [1 2 3 4 5 6 7 8 9 10 11 12 13 14], x86::block512, x, inputs, panel, &mut out) },
            #[cfg(target_arch = "x86_64")]
            Isa::Avx2 => unsafe { with_frames!(m, [1 2 3 4 5 6], x86::block256, x, inputs, panel, &mut out) },
            // SAFETY: NEON is part of ARM64.
            #[cfg(target_arch = "aarch64")]
            Isa::Plain => unsafe { with_frames!(m, [1 2 3 4 5 6], arm::block_neon, x, inputs, panel, &mut out) },
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            Isa::Plain => with_frames!(m, [1 2 3 4 5 6], wasm::block128, x, inputs, panel, &mut out),
            #[cfg(not(any(target_arch = "aarch64", all(target_arch = "wasm32", target_feature = "simd128"))))]
            Isa::Plain => with_frames!(m, [1 2 3 4 5 6], block, x, inputs, panel, &mut out),
        }
        for (y, o) in y.chunks_exact_mut(outputs).zip(&out) {
            y[at..at + n].copy_from_slice(&o[..n]);
        }
    }
}

#[inline(always)]
fn unpack_q8_body<const F: bool>(w: &[i8], scale: &[f32; NR], out: &mut [f32]) {
    for (w, o) in w.chunks_exact(NR).zip(out.chunks_exact_mut(NR)) {
        for j in 0..NR {
            o[j] = w[j] as f32 * scale[j];
        }
    }
}
dispatch! { pub fn unpack_q8(w: &[i8], scale: &[f32; NR], out: &mut [f32]) = unpack_q8_body }

#[inline(always)]
fn unpack_q4_body<const F: bool>(w: &[u8], scale: &[f32; NR], out: &mut [f32]) {
    for (w, o) in w.chunks_exact(NR / 2).zip(out.chunks_exact_mut(NR)) {
        let mut v = [0u8; NR];
        for j in 0..NR / 2 {
            v[2 * j] = w[j] & 15;
            v[2 * j + 1] = w[j] >> 4;
        }
        for j in 0..NR {
            o[j] = (v[j] as i32 - 8) as f32 * scale[j];
        }
    }
}
dispatch! { pub fn unpack_q4(w: &[u8], scale: &[f32; NR], out: &mut [f32]) = unpack_q4_body }

#[inline(always)]
fn depthwise_body<const F: bool>(x: &[f32], w: &[f32], bias: &[f32], d: usize, dilation: usize, y: &mut [f32]) {
    let kernel = w.len() / d;
    for (t, y) in y.chunks_exact_mut(d).enumerate() {
        y.copy_from_slice(bias);
        for k in 0..kernel {
            let (x, w) = (&x[(t + k * dilation) * d..][..d], &w[k * d..][..d]);
            for i in 0..d {
                y[i] = fma::<F>(x[i], w[i], y[i]);
            }
        }
    }
}
dispatch! {
    /// Depthwise convolution without padding. `x`: `[n + (kernel - 1) * dilation, d]`, `w`: `[kernel, d]`, `y`: `[n, d]`.
    pub fn depthwise(x: &[f32], w: &[f32], bias: &[f32], d: usize, dilation: usize, y: &mut [f32]) = depthwise_body
}

#[inline(always)]
fn gelu_body<const F: bool>(x: &mut [f32]) {
    // 0.5 x (1 + erf(x / sqrt 2)), erf by Abramowitz & Stegun 7.1.28 (|error| < 3e-7): no exponential, so it vectorises
    for v in x {
        let z = (*v * std::f32::consts::FRAC_1_SQRT_2).abs();
        let p = fma::<F>(0.0000430638, z, 0.0002765672);
        let p = fma::<F>(p, z, 0.0001520143);
        let p = fma::<F>(p, z, 0.0092705272);
        let p = fma::<F>(p, z, 0.0422820123);
        let p = fma::<F>(p, z, 0.0705230784);
        let p = fma::<F>(p, z, 1.0);
        let p = p * p;
        let p = p * p;
        let p = p * p;
        let e = 1.0 - 1.0 / (p * p);
        *v = 0.5 * (*v + v.abs() * e);
    }
}
dispatch! {
    /// Exact (erf) GELU, in place.
    pub fn gelu(x: &mut [f32]) = gelu_body
}

#[inline(always)]
fn norm_body<const F: bool>(x: &mut [f32], d: usize, scale: &[f32], shift: &[f32]) {
    for r in x.chunks_exact_mut(d) {
        let (mut s, mut q) = ([0f32; NR], [0f32; NR]);
        let whole = d / NR * NR;
        for c in r[..whole].chunks_exact(NR) {
            for j in 0..NR {
                s[j] += c[j];
            }
        }
        let mean = (s.iter().sum::<f32>() + r[whole..].iter().sum::<f32>()) / d as f32;
        for c in r[..whole].chunks_exact(NR) {
            for j in 0..NR {
                let v = c[j] - mean;
                q[j] = fma::<F>(v, v, q[j]);
            }
        }
        let var = (q.iter().sum::<f32>() + r[whole..].iter().map(|v| (v - mean) * (v - mean)).sum::<f32>()) / d as f32;
        let g = 1.0 / (var + 1e-5).sqrt();
        for i in 0..d {
            r[i] = fma::<F>((r[i] - mean) * g, scale[i], shift[i]);
        }
    }
}
dispatch! {
    /// Layer norm of every frame, then `* scale + shift`, in place.
    pub fn norm(x: &mut [f32], d: usize, scale: &[f32], shift: &[f32]) = norm_body
}

#[inline(always)]
fn residual_body<const F: bool>(x: &[f32], gamma: &[f32], y: &mut [f32]) {
    let d = gamma.len();
    for (x, y) in x.chunks_exact(d).zip(y.chunks_exact_mut(d)) {
        for i in 0..d {
            y[i] = fma::<F>(y[i], gamma[i], x[i]);
        }
    }
}
dispatch! {
    /// `y = x + y * gamma` for every frame.
    pub fn residual(x: &[f32], gamma: &[f32], y: &mut [f32]) = residual_body
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gelu_is_the_exact_one() {
        // torch.nn.functional.gelu
        let mut x = [-3.0, -1.0, -0.1, 0.0, 0.5, 2.0, 30.0, -30.0];
        gelu(&mut x);
        let want = [-0.00404951, -0.15865525, -0.046017, 0.0, 0.34573123, 1.9544997, 30.0, 0.0];
        for (a, b) in x.iter().zip(want) {
            assert!((a - b).abs() < 1e-6, "{a} {b}");
        }
    }
}
