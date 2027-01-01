//! The `.ntts` file: `"NTTS"`, version (u32), header length (u64), a JSON header, then tensors aligned to 64 bytes.
use anyhow::{bail, ensure, Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Cursor, Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::Mutex;

pub const VERSION: u32 = 1;
const MAX_HEADER: u64 = 64 << 20;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Entry {
    /// `f32`, `f16`, or a packed weight: `q8`, `q4` (see [`crate::linear`]).
    pub dtype: String,
    pub shape: Vec<usize>,
    pub offset: u64,
    pub size: u64,
}

#[derive(Serialize, Deserialize)]
struct Header {
    meta: serde_json::Value,
    tensors: BTreeMap<String, Entry>,
}

trait Source: Read + Seek + Send {}
impl<T: Read + Seek + Send> Source for T {}

/// An open weight file. Tensors are read one at a time, so loading needs little more memory than the weights themselves.
pub struct Container {
    pub meta: serde_json::Value,
    pub tensors: BTreeMap<String, Entry>,
    source: Mutex<Box<dyn Source>>,
    base: u64,
    /// Given: layers loaded from here collect statistics of their inputs in it.
    pub watch: Option<crate::tune::Seen>,
}

impl Container {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let file = File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
        let len = file.metadata()?.len();
        Self::read(Box::new(file), len).with_context(|| format!("reading {}", path.display()))
    }

    /// A file that is in memory already, for a place without files such as a web page.
    pub fn from_bytes(b: Vec<u8>) -> Result<Self> {
        let len = b.len() as u64;
        Self::read(Box::new(Cursor::new(b)), len)
    }

    fn read(mut file: Box<dyn Source>, len: u64) -> Result<Self> {
        let mut h = [0u8; 16];
        file.read_exact(&mut h).context("not an .ntts file: too short")?;
        ensure!(&h[..4] == b"NTTS", "not an .ntts file");
        let version = u32::from_le_bytes(h[4..8].try_into()?);
        ensure!(version == VERSION, "unsupported .ntts version {version}");
        let n = u64::from_le_bytes(h[8..16].try_into()?);
        ensure!(n <= MAX_HEADER && 16 + n <= len, "damaged .ntts header");
        let mut j = vec![0u8; n as usize];
        file.read_exact(&mut j)?;
        let header: Header = serde_json::from_slice(&j).context("damaged .ntts header")?;
        let base = 16 + n;
        for (k, e) in &header.tensors {
            let end = e.offset.checked_add(e.size).and_then(|x| x.checked_add(base));
            ensure!(end.is_some_and(|x| x <= len), "tensor {k} lies outside the file (truncated download?)");
        }
        Ok(Self { meta: header.meta, tensors: header.tensors, source: Mutex::new(file), base, watch: None })
    }

    pub fn entry(&self, name: &str) -> Result<&Entry> {
        self.tensors.get(name).with_context(|| format!("no tensor {name}"))
    }

    pub fn bytes(&self, name: &str) -> Result<Vec<u8>> {
        let e = self.entry(name)?;
        let mut out = vec![0u8; e.size as usize];
        let mut f = self.source.lock().unwrap_or_else(|p| p.into_inner());
        f.seek(SeekFrom::Start(self.base + e.offset))?;
        f.read_exact(&mut out)?;
        Ok(out)
    }

    /// A plain tensor as f32, with its shape.
    pub fn floats(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
        let e = self.entry(name)?.clone();
        let n: usize = e.shape.iter().product();
        let b = self.bytes(name)?;
        let v: Vec<f32> = match e.dtype.as_str() {
            "f32" => b.chunks_exact(4).map(|x| f32::from_le_bytes([x[0], x[1], x[2], x[3]])).collect(),
            "f16" => b.chunks_exact(2).map(|x| f16_to_f32(u16::from_le_bytes([x[0], x[1]]))).collect(),
            d => bail!("tensor {name} is {d}, not a plain one"),
        };
        ensure!(v.len() == n, "tensor {name}: size does not match its shape");
        Ok((e.shape, v))
    }

    /// A plain tensor whose shape must be `shape`.
    pub fn vec(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
        let (s, v) = self.floats(name)?;
        ensure!(s == shape, "tensor {name} has shape {s:?}, expected {shape:?}");
        Ok(v)
    }
}

/// Collects tensors and writes the container.
#[derive(Default)]
pub struct Writer {
    tensors: BTreeMap<String, Entry>,
    blob: Vec<u8>,
}

impl Writer {
    pub fn raw(&mut self, name: &str, dtype: &str, shape: &[usize], data: &[u8]) {
        self.blob.resize(self.blob.len().next_multiple_of(64), 0);
        let e = Entry { dtype: dtype.into(), shape: shape.into(), offset: self.blob.len() as u64, size: data.len() as u64 };
        self.tensors.insert(name.into(), e);
        self.blob.extend_from_slice(data);
    }

    pub fn f32(&mut self, name: &str, shape: &[usize], data: &[f32]) {
        assert_eq!(shape.iter().product::<usize>(), data.len());
        self.raw(name, "f32", shape, &data.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>());
    }

    pub fn f16(&mut self, name: &str, shape: &[usize], data: &[f32]) {
        assert_eq!(shape.iter().product::<usize>(), data.len());
        self.raw(name, "f16", shape, &data.iter().flat_map(|x| f32_to_f16(*x).to_le_bytes()).collect::<Vec<_>>());
    }

    pub fn save(self, path: impl AsRef<Path>, meta: serde_json::Value) -> Result<()> {
        let mut j = serde_json::to_vec(&Header { meta, tensors: self.tensors })?;
        j.resize((16 + j.len()).next_multiple_of(64) - 16, b' ');
        let mut f = File::create(path)?;
        f.write_all(b"NTTS")?;
        f.write_all(&VERSION.to_le_bytes())?;
        f.write_all(&(j.len() as u64).to_le_bytes())?;
        f.write_all(&j)?;
        f.write_all(&self.blob)?;
        Ok(())
    }
}

pub fn f16_to_f32(h: u16) -> f32 {
    let s = ((h as u32) & 0x8000) << 16;
    let e = (h >> 10) & 31;
    let m = (h & 1023) as u32;
    match e {
        0 => f32::from_bits(s | (m as f32 * 2f32.powi(-24)).to_bits()),
        31 => f32::from_bits(s | 0x7f80_0000 | (m << 13)),
        _ => f32::from_bits(s | ((e as u32 + 112) << 23) | (m << 13)),
    }
}

/// Rounds to nearest (ties to even), with subnormals; out of range becomes infinity.
pub fn f32_to_f16(x: f32) -> u16 {
    let b = x.to_bits();
    let s = ((b >> 16) & 0x8000) as u16;
    let a = f32::from_bits(b & 0x7fff_ffff);
    if a.is_nan() {
        return s | 0x7e00;
    }
    if a >= 65520.0 {
        return s | 0x7c00;
    }
    if a < 2f32.powi(-14) {
        return s | (a * 2f32.powi(24)).round_ties_even() as u16;
    }
    let bits = a.to_bits();
    let (q, r) = ((bits >> 13) - (112 << 10), bits & 0x1fff);
    s | (q + (r > 0x1000 || (r == 0x1000 && q & 1 == 1)) as u32) as u16
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn halves_round_trip() {
        for h in 0..=u16::MAX {
            let x = f16_to_f32(h);
            if !x.is_nan() {
                assert_eq!(f32_to_f16(x), h, "{x}");
            }
        }
        assert_eq!(f32_to_f16(1.0 + 2f32.powi(-11)), 0x3c00);
        assert_eq!(f32_to_f16(1e9), 0x7c00);
    }

    #[test]
    fn container_round_trip_and_truncation() {
        let p = std::env::temp_dir().join(format!("nusatts-{}.ntts", std::process::id()));
        let mut w = Writer::default();
        w.f32("a", &[2, 2], &[1.0, 2.0, 3.0, 4.0]);
        w.f16("b", &[1], &[0.5]);
        w.save(&p, serde_json::json!({"k": 1})).unwrap();
        let c = Container::open(&p).unwrap();
        assert_eq!(c.vec("a", &[2, 2]).unwrap(), [1.0, 2.0, 3.0, 4.0]);
        assert_eq!(c.vec("b", &[1]).unwrap(), [0.5]);
        assert!(c.vec("a", &[4]).is_err());
        let b = std::fs::read(&p).unwrap();
        assert_eq!(Container::from_bytes(b.clone()).unwrap().vec("b", &[1]).unwrap(), [0.5]);
        assert!(Container::from_bytes(b[..b.len() - 1].to_vec()).is_err());
        std::fs::write(&p, &b[..b.len() - 1]).unwrap();
        assert!(Container::open(&p).is_err());
        std::fs::remove_file(p).unwrap();
    }
}
