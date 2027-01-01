//! Reads PyTorch checkpoints (`torch.save`: a zip with one pickle and raw tensor data) without Python or PyTorch.
//! Only data is understood: a pickle that asks for any other object is refused, so a checkpoint can run nothing.
use anyhow::{bail, ensure, Context, Result};
use std::collections::HashMap;
use std::path::Path;

#[derive(Clone, Debug)]
pub enum Value {
    None,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    List(Vec<usize>),
    Tuple(Vec<usize>),
    Dict(Vec<(usize, usize)>),
    Global(String),
    Storage { dtype: String, key: String },
    Tensor { dtype: String, key: String, offset: usize, shape: Vec<usize>, stride: Vec<usize> },
    Mark,
}

pub struct Checkpoint {
    data: Vec<u8>,
    files: HashMap<String, (usize, usize)>,
    nodes: Vec<Value>,
    root: usize,
}

fn le(b: &[u8], at: usize, n: usize) -> Result<u64> {
    let s = b.get(at..at + n).context("truncated file")?;
    Ok(s.iter().rev().fold(0, |a, x| a << 8 | *x as u64))
}

/// name -> (start, size) of every stored file of a zip archive.
fn zip_files(b: &[u8]) -> Result<HashMap<String, (usize, usize)>> {
    let from = b.len().saturating_sub(65_557);
    let end = (from..b.len().saturating_sub(21)).rev().find(|i| b[*i..].starts_with(b"PK\x05\x06")).context("not a zip archive")?;
    let (mut count, mut at) = (le(b, end + 10, 2)?, le(b, end + 16, 4)?);
    if (count == 0xffff || at == 0xffff_ffff) && end >= 20 && b[end - 20..].starts_with(b"PK\x06\x07") {
        let e = le(b, end - 12, 8)? as usize;
        (count, at) = (le(b, e + 32, 8)?, le(b, e + 48, 8)?);
    }
    let (mut at, mut out) = (at as usize, HashMap::new());
    for _ in 0..count {
        ensure!(b.get(at..at + 4) == Some(b"PK\x01\x02"), "damaged zip directory");
        let (method, mut size, mut local) = (le(b, at + 10, 2)?, le(b, at + 24, 4)?, le(b, at + 42, 4)?);
        let (n, x, c) = (le(b, at + 28, 2)? as usize, le(b, at + 30, 2)? as usize, le(b, at + 32, 2)? as usize);
        let name = String::from_utf8_lossy(b.get(at + 46..at + 46 + n).context("truncated file")?).into_owned();
        let (mut e, stop) = (at + 46 + n, at + 46 + n + x);
        while e + 4 <= stop {
            let (id, len) = (le(b, e, 2)?, le(b, e + 2, 2)? as usize);
            if id == 1 {
                let mut p = e + 4;
                if size == 0xffff_ffff {
                    size = le(b, p, 8)?;
                    p += if le(b, at + 20, 4)? == 0xffff_ffff { 16 } else { 8 };
                }
                if local == 0xffff_ffff {
                    local = le(b, p, 8)?;
                }
            }
            e += 4 + len;
        }
        ensure!(method == 0, "{name} is compressed: torch.save stores its files as they are");
        let l = local as usize;
        let start = l + 30 + le(b, l + 26, 2)? as usize + le(b, l + 28, 2)? as usize;
        ensure!(start.checked_add(size as usize).is_some_and(|e| e <= b.len()), "truncated file");
        out.insert(name, (start, size as usize));
        at = stop + c;
    }
    Ok(out)
}

struct Unpickler<'a> {
    b: &'a [u8],
    at: usize,
    nodes: Vec<Value>,
    stack: Vec<usize>,
    memo: HashMap<u64, usize>,
}

impl Unpickler<'_> {
    fn take(&mut self, n: usize) -> Result<&[u8]> {
        let s = self.b.get(self.at..self.at + n).context("truncated pickle")?;
        self.at += n;
        Ok(s)
    }
    fn int(&mut self, n: usize) -> Result<u64> {
        let v = le(self.b, self.at, n)?;
        self.at += n;
        Ok(v)
    }
    fn line(&mut self) -> Result<String> {
        let n = self.b[self.at..].iter().position(|c| *c == b'\n').context("truncated pickle")?;
        let s = String::from_utf8(self.take(n)?.to_vec())?;
        self.at += 1;
        Ok(s)
    }
    fn push(&mut self, v: Value) {
        self.nodes.push(v);
        self.stack.push(self.nodes.len() - 1);
    }
    fn pop(&mut self) -> Result<usize> {
        self.stack.pop().context("damaged pickle")
    }
    fn to_mark(&mut self) -> Result<Vec<usize>> {
        let k = self.stack.iter().rposition(|i| matches!(self.nodes[*i], Value::Mark)).context("damaged pickle")?;
        let v = self.stack.split_off(k + 1);
        self.stack.pop();
        Ok(v)
    }
    fn top(&mut self) -> Result<&mut Value> {
        let i = *self.stack.last().context("damaged pickle")?;
        Ok(&mut self.nodes[i])
    }
    fn set(&mut self, items: Vec<usize>) -> Result<()> {
        ensure!(items.len() % 2 == 0, "damaged pickle");
        match self.top()? {
            Value::Dict(d) => d.extend(items.chunks_exact(2).map(|p| (p[0], p[1]))),
            v => bail!("cannot set items of {v:?}"),
        }
        Ok(())
    }
    fn append(&mut self, items: Vec<usize>) -> Result<()> {
        match self.top()? {
            Value::List(l) => l.extend(items),
            v => bail!("cannot append to {v:?}"),
        }
        Ok(())
    }
    fn tuple(&self, i: usize) -> Result<&[usize]> {
        match &self.nodes[i] {
            Value::Tuple(t) => Ok(t),
            v => bail!("expected a tuple, found {v:?}"),
        }
    }
    fn str(&self, i: usize) -> Result<String> {
        match &self.nodes[i] {
            Value::Str(s) | Value::Global(s) => Ok(s.clone()),
            v => bail!("expected a string, found {v:?}"),
        }
    }
    fn sizes(&self, i: usize) -> Result<Vec<usize>> {
        self.tuple(i)?
            .iter()
            .map(|i| match self.nodes[*i] {
                Value::Int(n) if n >= 0 => Ok(n as usize),
                _ => bail!("damaged tensor"),
            })
            .collect()
    }

    fn run(mut self) -> Result<(Vec<Value>, usize)> {
        loop {
            match self.take(1)?[0] {
                0x80 => drop(self.take(1)?),
                0x95 => drop(self.take(8)?),
                b'}' => self.push(Value::Dict(vec![])),
                b']' => self.push(Value::List(vec![])),
                b')' => self.push(Value::Tuple(vec![])),
                b'(' => self.push(Value::Mark),
                b'N' => self.push(Value::None),
                0x88 => self.push(Value::Bool(true)),
                0x89 => self.push(Value::Bool(false)),
                b'K' => {
                    let v = self.int(1)?;
                    self.push(Value::Int(v as i64))
                }
                b'M' => {
                    let v = self.int(2)?;
                    self.push(Value::Int(v as i64))
                }
                b'J' => {
                    let v = self.int(4)?;
                    self.push(Value::Int(v as u32 as i32 as i64))
                }
                0x8a => {
                    let n = self.int(1)? as usize;
                    ensure!(n <= 8, "integer too large");
                    let v = self.int(n)?;
                    let sh = 64 - 8 * n as u32;
                    self.push(Value::Int(if n == 0 { 0 } else { ((v << sh) as i64) >> sh }))
                }
                b'G' => {
                    let v = f64::from_be_bytes(self.take(8)?.try_into()?);
                    self.push(Value::Float(v))
                }
                c @ (b'X' | 0x8c) => {
                    let n = self.int(if c == b'X' { 4 } else { 1 })? as usize;
                    let s = String::from_utf8(self.take(n)?.to_vec())?;
                    self.push(Value::Str(s))
                }
                b'c' => {
                    let g = format!("{}.{}", self.line()?, self.line()?);
                    self.push(Value::Global(g))
                }
                0x93 => {
                    let (n, m) = (self.pop()?, self.pop()?);
                    let g = format!("{}.{}", self.str(m)?, self.str(n)?);
                    self.push(Value::Global(g))
                }
                c @ (b'q' | b'r' | 0x94) => {
                    let k = if c == 0x94 { self.memo.len() as u64 } else { self.int(if c == b'q' { 1 } else { 4 })? };
                    let v = *self.stack.last().context("damaged pickle")?;
                    self.memo.insert(k, v);
                }
                c @ (b'h' | b'j') => {
                    let k = self.int(if c == b'h' { 1 } else { 4 })?;
                    self.stack.push(*self.memo.get(&k).context("damaged pickle")?)
                }
                b't' => {
                    let v = self.to_mark()?;
                    self.push(Value::Tuple(v))
                }
                c @ 0x85..=0x87 => {
                    let n = self.stack.len().checked_sub(c as usize - 0x84).context("damaged pickle")?;
                    let v = self.stack.split_off(n);
                    self.push(Value::Tuple(v))
                }
                b'Q' => {
                    // ("storage", type, key, device, size)
                    let t = self.pop()?;
                    let t = self.tuple(t)?.to_vec();
                    ensure!(t.len() >= 3, "damaged storage");
                    let v = Value::Storage { dtype: self.str(t[1])?, key: self.str(t[2])? };
                    self.push(v)
                }
                b'R' => {
                    let (a, f) = (self.pop()?, self.pop()?);
                    let (a, f) = (self.tuple(a)?.to_vec(), self.str(f)?);
                    let v = match f.as_str() {
                        "collections.OrderedDict" => Value::Dict(vec![]),
                        "torch._utils._rebuild_tensor_v2" if a.len() >= 4 => match (&self.nodes[a[0]], &self.nodes[a[1]]) {
                            (Value::Storage { dtype, key }, Value::Int(o)) => {
                                Value::Tensor { dtype: dtype.clone(), key: key.clone(), offset: *o as usize, shape: self.sizes(a[2])?, stride: self.sizes(a[3])? }
                            }
                            _ => bail!("damaged tensor"),
                        },
                        _ => bail!("the checkpoint asks for {f}, which is not plain data"),
                    };
                    self.push(v)
                }
                b's' => {
                    let (v, k) = (self.pop()?, self.pop()?);
                    self.set(vec![k, v])?
                }
                b'u' => {
                    let v = self.to_mark()?;
                    self.set(v)?
                }
                b'a' => {
                    let v = self.pop()?;
                    self.append(vec![v])?
                }
                b'e' => {
                    let v = self.to_mark()?;
                    self.append(v)?
                }
                // attributes of an OrderedDict (the "_metadata" of a state dict) carry no weights
                b'b' => drop(self.pop()?),
                b'.' => {
                    let r = self.pop()?;
                    return Ok((self.nodes, r));
                }
                c => bail!("unsupported pickle instruction {c:#x}"),
            }
        }
    }
}

impl Checkpoint {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let p = path.as_ref();
        Self::parse(std::fs::read(p).with_context(|| format!("cannot read {}", p.display()))?).with_context(|| format!("reading {}", p.display()))
    }

    pub fn parse(data: Vec<u8>) -> Result<Self> {
        // names are "<archive>/data.pkl", "<archive>/data/0", ...
        let files: HashMap<_, _> = zip_files(&data)?.into_iter().map(|(k, v)| (k.split_once('/').map_or(k.clone(), |x| x.1.into()), v)).collect();
        let (a, n) = *files.get("data.pkl").context("no data.pkl: not a torch.save file")?;
        let u = Unpickler { b: &data[a..a + n], at: 0, nodes: vec![], stack: vec![], memo: HashMap::new() };
        let (nodes, root) = u.run()?;
        Ok(Self { data, files, nodes, root })
    }

    pub fn bytes(&self) -> &[u8] {
        &self.data
    }

    /// The value under a path of dictionary keys.
    pub fn get(&self, path: &[&str]) -> Option<&Value> {
        let mut i = self.root;
        for p in path {
            let Value::Dict(d) = &self.nodes[i] else { return None };
            i = d.iter().rev().find(|(k, _)| matches!(&self.nodes[*k], Value::Str(s) if s == p))?.1;
        }
        Some(&self.nodes[i])
    }

    pub fn number(&self, path: &[&str]) -> Result<f64> {
        match self.get(path) {
            Some(Value::Int(v)) => Ok(*v as f64),
            Some(Value::Float(v)) => Ok(*v),
            v => bail!("{path:?} is not a number: {v:?}"),
        }
    }

    /// A tensor, its shape checked.
    pub fn tensor(&self, path: &[&str], want: &[usize]) -> Result<Vec<f32>> {
        let Some(Value::Tensor { dtype, key, offset, shape, stride }) = self.get(path) else { bail!("no tensor {path:?}") };
        ensure!(shape == want, "{path:?} has shape {shape:?}, expected {want:?}");
        ensure!(dtype.contains("FloatStorage"), "{path:?} is {dtype}, expected 32-bit floats");
        let n: usize = shape.iter().product();
        let mut dense = 1;
        for (s, t) in shape.iter().zip(stride).rev() {
            ensure!(*s == 1 || *t == dense, "{path:?} is not stored contiguously");
            dense *= s;
        }
        let (a, len) = *self.files.get(&format!("data/{key}")).with_context(|| format!("no data for {path:?}"))?;
        ensure!((offset + n) * 4 <= len, "{path:?} lies outside its storage");
        Ok(self.data[a + offset * 4..][..n * 4].chunks_exact(4).map(|x| f32::from_le_bytes([x[0], x[1], x[2], x[3]])).collect())
    }
}
