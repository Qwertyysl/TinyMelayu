//! The layers the networks are made of. Frames lie one after another: `[frames, width]`.
use anyhow::Result;
use nusatts_core::{kernels, Container, Linear};

/// Buffers reused from call to call.
#[derive(Default)]
pub struct Scratch {
    pub unpack: Vec<f32>,
    pub a: Vec<f32>,
    pub b: Vec<f32>,
    pub c: Vec<f32>,
}

/// Scale and shift of a layer norm.
#[derive(Clone, Copy)]
pub struct Shape<'a> {
    pub scale: &'a [f32],
    pub shift: &'a [f32],
}

pub struct Norm {
    scale: Vec<f32>,
    shift: Vec<f32>,
}

impl Norm {
    pub fn load(c: &Container, name: &str, d: usize) -> Result<Self> {
        Ok(Self { scale: c.vec(&format!("{name}.scale"), &[d])?, shift: c.vec(&format!("{name}.shift"), &[d])? })
    }
    pub fn shape(&self) -> Shape<'_> {
        Shape { scale: &self.scale, shift: &self.shift }
    }
    pub fn run(&self, x: &mut [f32]) {
        kernels::norm(x, self.scale.len(), &self.scale, &self.shift);
    }
}

/// Depthwise convolution.
pub struct Depthwise {
    pub d: usize,
    pub dilation: usize,
    kernel: usize,
    w: Vec<f32>,
    bias: Vec<f32>,
}

impl Depthwise {
    pub fn load(c: &Container, name: &str, d: usize, kernel: usize, dilation: usize) -> Result<Self> {
        Ok(Self { d, dilation, kernel, w: c.vec(&format!("{name}.dw"), &[kernel, d])?, bias: c.vec(&format!("{name}.dw.bias"), &[d])? })
    }
    /// Frames needed on each side of a frame.
    pub fn reach(&self) -> usize {
        self.dilation * (self.kernel / 2)
    }
    /// `x` holds `reach()` more frames on each side than `y` gets.
    pub fn run(&self, x: &[f32], y: &mut Vec<f32>) {
        y.clear();
        y.resize(x.len() - 2 * self.reach() * self.d, 0.0);
        kernels::depthwise(x, &self.w, &self.bias, self.d, self.dilation, y);
    }
}

/// ConvNeXt block: depthwise convolution, norm, two linear layers, layer scale. The norm is given from outside, as it may depend on the
/// utterance.
pub struct Block {
    pub dw: Depthwise,
    pw1: Linear,
    pw2: Linear,
    gamma: Vec<f32>,
}

impl Block {
    pub fn load(c: &Container, name: &str, d: usize, kernel: usize, dilation: usize) -> Result<Self> {
        Ok(Self {
            dw: Depthwise::load(c, name, d, kernel, dilation)?,
            pw1: Linear::load(c, &format!("{name}.pw1"), 3 * d, d)?,
            pw2: Linear::load(c, &format!("{name}.pw2"), d, 3 * d)?,
            gamma: c.vec(&format!("{name}.gamma"), &[d])?,
        })
    }
}

/// Frames in, the same frames with `reach` more on each side out; zeros stand before the first frame and after the last, as in a padded
/// convolution. The last `reach` frames given wait for the ones after them.
pub struct Window {
    reach: usize,
    d: usize,
    buf: Vec<f32>,
}

impl Window {
    pub fn new(reach: usize, d: usize) -> Self {
        Self { reach, d, buf: vec![0.0; reach * d] }
    }
    /// Returns how many frames are ready; `frames()` then holds `ready + 2 * reach` of them.
    pub fn push(&mut self, x: &[f32], last: bool) -> usize {
        self.buf.extend_from_slice(x);
        if last {
            self.buf.resize(self.buf.len() + self.reach * self.d, 0.0);
        }
        (self.buf.len() / self.d).saturating_sub(2 * self.reach)
    }
    pub fn frames(&self) -> &[f32] {
        &self.buf
    }
    pub fn done(&mut self, n: usize) {
        self.buf.drain(..n * self.d);
    }
}

/// A block that is fed piece by piece. It gives every frame as soon as the frames it depends on are in, computes none twice, and the
/// pieces joined are the output for the whole.
pub struct BlockStream {
    w: Window,
}

impl BlockStream {
    pub fn new(b: &Block) -> Self {
        Self { w: Window::new(b.dw.reach(), b.dw.d) }
    }
    /// `x` is replaced by the output.
    pub fn push(&mut self, b: &Block, x: &mut Vec<f32>, last: bool, n: Shape, s: &mut Scratch) {
        let ready = self.w.push(x, last);
        if ready == 0 {
            return x.clear();
        }
        let d = b.dw.d;
        b.dw.run(self.w.frames(), x);
        kernels::norm(x, d, n.scale, n.shift);
        b.pw1.run(x, &mut s.a, &mut s.unpack);
        kernels::gelu(&mut s.a);
        b.pw2.run(&s.a, x, &mut s.unpack);
        kernels::residual(&self.w.frames()[self.w.reach * d..][..ready * d], &b.gamma, x);
        self.w.done(ready);
    }
}

/// A block over a whole sequence.
pub fn whole(b: &Block, x: &mut Vec<f32>, n: Shape, s: &mut Scratch) {
    BlockStream::new(b).push(b, x, true, n, s);
}
