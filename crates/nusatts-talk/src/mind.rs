//! Gemma, which leaves the memory while nobody talks.
use crate::{Line, Mind};
use anyhow::{Context, Result};
use nusatts_llm::{Llm, Options};
use std::path::PathBuf;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

pub struct Gemma {
    path: PathBuf,
    threads: usize,
    /// Word pieces that a conversation may have.
    room: usize,
    idle: Option<Duration>,
    llm: Option<Llm>,
    used: Instant,
}

impl Gemma {
    /// `idle`: after so long without a question its memory is given back; the next one waits until the model is read again, which takes half a
    /// second when the file is still in the system's cache.
    pub fn open(path: PathBuf, threads: usize, room: usize, idle: Option<Duration>) -> Result<Self> {
        let llm = Some(Llm::open(&path, threads, room)?);
        Ok(Self { path, threads, room, idle, llm, used: Instant::now() })
    }

    fn get(&mut self) -> Result<&mut Llm> {
        self.used = Instant::now();
        if self.llm.is_none() {
            self.llm = Some(Llm::open(&self.path, self.threads, self.room)?);
        }
        self.llm.as_mut().context("just opened")
    }
}

impl Mind for Gemma {
    fn answer(&mut self, messages: &[Line], heard: &mut dyn FnMut(&str) -> bool) -> Result<()> {
        let seed = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64);
        self.get()?.answer(messages, &Options { seed, ..Options::default() }, heard)?;
        self.used = Instant::now();
        Ok(())
    }

    fn wake(&mut self) {
        if let Err(e) = self.get() {
            eprintln!("the language model: {e:#}");
        }
    }

    fn rest(&mut self) -> Option<Duration> {
        let idle = self.idle.filter(|_| self.llm.is_some())?;
        let left = idle.saturating_sub(self.used.elapsed());
        if left.is_zero() {
            self.llm = None;
            return None;
        }
        Some(left)
    }
}
