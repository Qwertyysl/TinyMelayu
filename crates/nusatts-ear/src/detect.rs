//! Where speech starts and stops.
use crate::write::{open, run};
use crate::RATE;
use anyhow::Result;
use rten::{Model, ThreadPool};
use rten_tensor::prelude::*;
use rten_tensor::NdTensor;
use std::path::Path;
use std::sync::Arc;

const WINDOW: usize = 512;
const LIKELY: f32 = 0.5;
/// Speech shorter than this is a noise; a silence shorter than this is a pause for breath.
const SPEECH: usize = RATE / 5;
const SILENCE: usize = RATE / 2;
/// Someone who goes on longer than this is cut at the next short silence.
const LONGEST: usize = 20 * RATE;
/// The detector opens a little late: the first sound is taken from what came before.
const BEFORE: usize = 3 * RATE / 10;
const KEPT: usize = 24 * RATE;

pub enum Event {
    /// Someone starts or stops speaking.
    Speech(bool),
    /// What was said between, 16 kHz.
    Said(Vec<f32>),
}

/// The network; one for all microphones.
pub struct Detector {
    model: Model,
    pool: Arc<ThreadPool>,
}

/// One microphone.
pub struct Listening {
    net: Arc<Detector>,
    h: NdTensor<f32, 3>,
    c: NdTensor<f32, 3>,
    rest: Vec<f32>,
    /// The last seconds of sound, round and round.
    past: Vec<f32>,
    heard: usize,
    speaking: bool,
    loud_from: usize,
    quiet_from: usize,
    start: Option<usize>,
    ended: usize,
}

impl Detector {
    pub fn open(dir: &Path) -> Result<Self> {
        Ok(Self { model: open(&dir.join("silero_vad.onnx"))?, pool: Arc::new(ThreadPool::with_num_threads(1)) })
    }

    pub fn listen(self: &Arc<Self>) -> Listening {
        let zero = NdTensor::zeros([2, 1, 64]);
        Listening {
            net: self.clone(),
            h: zero.clone(),
            c: zero,
            rest: Vec::with_capacity(WINDOW),
            past: vec![0.0; KEPT],
            heard: 0,
            speaking: false,
            loud_from: 0,
            quiet_from: 0,
            start: None,
            ended: 0,
        }
    }
}

impl Listening {
    /// Takes sound in pieces of any length.
    pub fn hear(&mut self, samples: impl IntoIterator<Item = f32>) -> Result<Vec<Event>> {
        let mut events = vec![];
        for s in samples {
            self.rest.push(s);
            if self.rest.len() == WINDOW {
                let x = std::mem::replace(&mut self.rest, Vec::with_capacity(WINDOW));
                self.window(x, &mut events)?;
            }
        }
        Ok(events)
    }

    fn window(&mut self, x: Vec<f32>, events: &mut Vec<Event>) -> Result<()> {
        for s in &x {
            self.past[self.heard % KEPT] = *s;
            self.heard += 1;
        }
        let x = NdTensor::from_data([1, WINDOW], x);
        let [p, h, c] = run(&self.net.model, &self.net.pool, vec![x.view().into(), self.h.view().into(), self.c.view().into()])?;
        (self.h, self.c) = (h.try_into()?, c.try_into()?);
        let p: NdTensor<f32, 2> = p.try_into()?;
        let long = self.start.is_some_and(|s| self.heard - s > LONGEST);
        let was = self.speaking;
        self.step(p[[0, 0]], if long { 0.9 } else { LIKELY }, if long { RATE / 10 } else { SILENCE });
        if self.speaking && !was {
            self.start = Some(self.heard.saturating_sub(2 * WINDOW + SPEECH).max(self.ended));
            events.push(Event::Speech(true));
        } else if was && !self.speaking {
            events.push(Event::Speech(false));
            let silence = if long { RATE / 10 } else { SILENCE };
            let (start, end) = (self.start.take().unwrap_or(self.heard), self.heard - silence);
            let from = start.saturating_sub(BEFORE).max(self.ended).max(self.heard.saturating_sub(KEPT));
            if end > from {
                events.push(Event::Said((from..end).map(|i| self.past[i % KEPT]).collect()));
                self.ended = end;
            }
        }
        Ok(())
    }

    fn step(&mut self, p: f32, likely: f32, silence: usize) {
        if p > likely {
            self.quiet_from = 0;
            if self.loud_from == 0 {
                self.loud_from = self.heard;
            } else if self.heard - self.loud_from >= SPEECH {
                self.speaking = true;
            }
        } else if !self.speaking {
            self.loud_from = 0;
        } else if p < likely - 0.15 {
            if self.quiet_from == 0 {
                self.quiet_from = self.heard;
            }
            if self.heard - self.quiet_from >= silence {
                (self.loud_from, self.quiet_from, self.speaking) = (0, 0, false);
            }
        }
    }
}
