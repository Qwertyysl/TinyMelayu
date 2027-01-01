//! Inner loops. Each is written once in plain Rust and compiled for several instruction sets; the best one the CPU has is chosen at run time,
//! so one binary runs on any x86-64 (or ARM64, where NEON is always there).
use std::sync::OnceLock;

/// Outputs in a panel of weights.
pub const NR: usize = 16;
/// Frames multiplied at a time.
const MR: usize = 6;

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

#[inline(always)]
fn block<const F: bool, const M: usize>(x: &[f32], inputs: usize, panel: &[f32]) -> [[f32; NR]; M] {
    let mut acc = [[0f32; NR]; M];
    let rows: [&[f32]; M] = std::array::from_fn(|m| &x[m * inputs..][..inputs]);
    for (k, w) in panel.chunks_exact(NR).take(inputs).enumerate() {
        let w: &[f32; NR] = w.try_into().unwrap();
        for m in 0..M {
            let v = rows[m][k];
            for j in 0..NR {
                acc[m][j] = fma::<F>(v, w[j], acc[m][j]);
            }
        }
    }
    acc
}

#[inline(always)]
fn panel_mul_body<const F: bool>(x: &[f32], inputs: usize, panel: &[f32], y: &mut [f32], outputs: usize, at: usize) {
    let t = x.len() / inputs;
    let n = (outputs - at).min(NR);
    let mut r = 0;
    while r + MR <= t {
        let a = block::<F, MR>(&x[r * inputs..], inputs, panel);
        for (m, a) in a.iter().enumerate() {
            y[(r + m) * outputs + at..][..n].copy_from_slice(&a[..n]);
        }
        r += MR;
    }
    while r < t {
        let a = block::<F, 1>(&x[r * inputs..], inputs, panel);
        y[r * outputs + at..][..n].copy_from_slice(&a[0][..n]);
        r += 1;
    }
}
dispatch! {
    /// One panel: `y[t][at..at + NR] = sum_k x[t][k] * panel[k]` for every frame `t`.
    pub fn panel_mul(x: &[f32], inputs: usize, panel: &[f32], y: &mut [f32], outputs: usize, at: usize) = panel_mul_body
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
