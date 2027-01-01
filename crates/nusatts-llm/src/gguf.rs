//! The GGUF file format, as far as it is needed here. Nothing is copied: the file is mapped.
use anyhow::{bail, ensure, Context, Result};
use memmap2::Mmap;
use std::collections::HashMap;
use std::ops::Range;
use std::path::Path;

pub enum Value {
    Number(f64),
    Text(Range<usize>),
    Numbers(Vec<f64>),
    Texts(Vec<Range<usize>>),
}

#[derive(Clone, Debug)]
pub struct Tensor {
    /// The width of a row comes first.
    pub shape: Vec<usize>,
    pub kind: u32,
    pub bytes: Range<usize>,
}

pub const F32: u32 = 0;
pub const F16: u32 = 1;
pub const Q4_0: u32 = 2;
pub const Q6_K: u32 = 14;

pub struct Gguf {
    file: Mmap,
    pub values: HashMap<String, Value>,
    pub tensors: HashMap<String, Tensor>,
    /// The names of `values` in the order of the file, each with its kind and where its bytes lie.
    pub order: Vec<(String, u32, Range<usize>)>,
}

type Contents = (HashMap<String, Value>, HashMap<String, Tensor>, Vec<(String, u32, Range<usize>)>);

struct Reader<'a> {
    b: &'a [u8],
    at: usize,
}

impl Reader<'_> {
    fn take<const N: usize>(&mut self) -> Result<[u8; N]> {
        let end = self.at.checked_add(N).context("too long")?;
        let x = self.b.get(self.at..end).context("the file ends too early")?;
        self.at = end;
        Ok(x.try_into()?)
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take()?))
    }
    fn len(&mut self) -> Result<usize> {
        let n = u64::from_le_bytes(self.take()?);
        ensure!(n <= self.b.len() as u64, "a damaged length");
        Ok(n as usize)
    }
    fn text(&mut self) -> Result<Range<usize>> {
        let n = self.len()?;
        let r = self.at..self.at + n;
        std::str::from_utf8(self.b.get(r.clone()).context("the file ends too early")?)?;
        self.at = r.end;
        Ok(r)
    }
    fn number(&mut self, kind: u32) -> Result<f64> {
        Ok(match kind {
            0 | 7 => self.take::<1>()?[0] as f64,
            1 => self.take::<1>()?[0] as i8 as f64,
            2 => u16::from_le_bytes(self.take()?) as f64,
            3 => i16::from_le_bytes(self.take()?) as f64,
            4 => self.u32()? as f64,
            5 => self.u32()? as i32 as f64,
            6 => f32::from_le_bytes(self.take()?) as f64,
            10 => u64::from_le_bytes(self.take()?) as f64,
            11 => i64::from_le_bytes(self.take()?) as f64,
            12 => f64::from_le_bytes(self.take()?),
            k => bail!("unknown kind of value {k}"),
        })
    }
    fn value(&mut self, kind: u32) -> Result<Value> {
        Ok(match kind {
            8 => Value::Text(self.text()?),
            9 => {
                let kind = self.u32()?;
                let n = self.len()?;
                if kind == 8 {
                    Value::Texts((0..n).map(|_| self.text()).collect::<Result<_>>()?)
                } else {
                    Value::Numbers((0..n).map(|_| self.number(kind)).collect::<Result<_>>()?)
                }
            }
            kind => Value::Number(self.number(kind)?),
        })
    }
}

impl Gguf {
    pub fn open(path: &Path) -> Result<Self> {
        let file = std::fs::File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
        // SAFETY: as with every mapped file, nobody may shorten it while it is in use.
        let file = unsafe { Mmap::map(&file)? };
        let (values, tensors, order) = Self::read(&file).with_context(|| format!("reading {}", path.display()))?;
        Ok(Self { file, values, tensors, order })
    }

    fn read(b: &[u8]) -> Result<Contents> {
        let mut r = Reader { b, at: 0 };
        ensure!(&r.take::<4>()? == b"GGUF" && r.u32()? == 3, "not a GGUF file of version 3");
        let (tensors, pairs) = (r.len()?, r.len()?);
        let name = |r: &mut Reader| -> Result<String> { Ok(std::str::from_utf8(&b[r.text()?])?.to_owned()) };
        let (mut values, mut order) = (HashMap::new(), vec![]);
        for _ in 0..pairs {
            let k = name(&mut r)?;
            let (kind, from) = (r.u32()?, r.at);
            values.insert(k.clone(), r.value(kind)?);
            order.push((k, kind, from..r.at));
        }
        let mut list = vec![];
        for _ in 0..tensors {
            let k = name(&mut r)?;
            let n = r.u32()? as usize;
            ensure!(n <= 4, "tensor {k} has too many dimensions");
            let shape = (0..n).map(|_| r.len()).collect::<Result<Vec<_>>>()?;
            list.push((k, shape, r.u32()?, r.len()?));
        }
        let unit = match values.get("general.alignment") {
            Some(Value::Number(n)) if *n >= 1.0 => *n as usize,
            _ => 32,
        };
        let base = r.at.next_multiple_of(unit);
        let mut all = HashMap::new();
        for (k, shape, kind, from) in list {
            let (block, size) = match kind {
                F32 => (1, 4),
                F16 => (1, 2),
                Q4_0 => (32, 18),
                Q6_K => (256, 210),
                _ => bail!("tensor {k} is of a kind ({kind}) that is not read here: only F32, F16, Q4_0 and Q6_K"),
            };
            ensure!(shape.first().is_some_and(|w| w % block == 0), "tensor {k} has an odd width");
            let count = shape.iter().try_fold(1usize, |a, x| a.checked_mul(*x)).context("a damaged shape")?;
            let from = base + from;
            let bytes = from..from.checked_add(count / block * size).context("a damaged shape")?;
            ensure!(bytes.end <= b.len(), "tensor {k} lies outside the file (truncated download?)");
            all.insert(k, Tensor { shape, kind, bytes });
        }
        Ok((values, all, order))
    }

    pub fn number(&self, name: &str) -> Result<f64> {
        match self.values.get(name) {
            Some(Value::Number(n)) => Ok(*n),
            _ => bail!("no number {name} in the file"),
        }
    }

    pub fn numbers(&self, name: &str) -> Result<&[f64]> {
        match self.values.get(name) {
            Some(Value::Numbers(n)) => Ok(n),
            _ => bail!("no list {name} in the file"),
        }
    }

    pub fn text(&self, name: &str) -> Result<&str> {
        match self.values.get(name) {
            Some(Value::Text(r)) => Ok(std::str::from_utf8(&self.file[r.clone()])?),
            _ => bail!("no text {name} in the file"),
        }
    }

    pub fn texts(&self, name: &str) -> Result<impl Iterator<Item = &str>> {
        match self.values.get(name) {
            Some(Value::Texts(l)) => Ok(l.iter().map(|r| std::str::from_utf8(&self.file[r.clone()]).unwrap_or_default())),
            _ => bail!("no list of texts {name} in the file"),
        }
    }

    pub fn tensor(&self, name: &str) -> Result<&Tensor> {
        self.tensors.get(name).with_context(|| format!("no tensor {name} in the file"))
    }

    pub fn bytes(&self, t: &Tensor) -> &[u8] {
        &self.file[t.bytes.clone()]
    }

    pub fn at(&self, r: Range<usize>) -> &[u8] {
        &self.file[r]
    }

    pub fn floats(&self, name: &str, n: usize) -> Result<Vec<f32>> {
        let t = self.tensor(name)?;
        ensure!(t.kind == F32 && t.bytes.len() == 4 * n, "tensor {name} is not {n} numbers of 32 bits");
        Ok(self.bytes(t).chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect())
    }

    /// Gives back the memory of a tensor that was read; it is read again when needed.
    pub fn forget(&self, t: &Tensor) {
        #[cfg(unix)]
        // SAFETY: the pages are clean and the file stays as it is, so they come back the same.
        unsafe {
            let _ = self.file.unchecked_advise_range(memmap2::UncheckedAdvice::DontNeed, t.bytes.start, t.bytes.len());
        }
    }

    /// The same for the whole file.
    pub fn forget_all(&self) {
        #[cfg(unix)]
        // SAFETY: as above
        unsafe {
            let _ = self.file.unchecked_advise(memmap2::UncheckedAdvice::DontNeed);
        }
    }

    /// Rows are read here and there, so the kernel should not read ahead.
    pub fn here_and_there(&self) {
        #[cfg(unix)]
        let _ = self.file.advise(memmap2::Advice::Random);
    }
}
