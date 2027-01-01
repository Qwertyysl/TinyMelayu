//! A conversation with the model.
use crate::model::{Model, BATCH};
use crate::words::Words;
use anyhow::{bail, ensure, Result};
use std::path::Path;

pub struct Message {
    /// `system`, `user` or `assistant`.
    pub role: String,
    pub content: String,
}

pub struct Options {
    /// Word pieces at most.
    pub most: usize,
    /// 0: always the likeliest word.
    pub temperature: f32,
    pub top_p: f32,
    pub seed: u64,
}

impl Default for Options {
    fn default() -> Self {
        Self { most: 200, temperature: 0.7, top_p: 0.9, seed: 0 }
    }
}

/// Words weighed at most when one is drawn.
const LIKELIEST: usize = 40;

pub struct Llm {
    model: Model,
    words: Words,
    start: u32,
    turn: u32,
    end: u32,
    stops: Vec<u32>,
    /// What the model has in memory.
    seen: Vec<u32>,
}

/// An answer's bytes up to the last whole character; the rest waits for more.
fn whole(b: &mut Vec<u8>) -> String {
    let mut s = String::new();
    loop {
        match std::str::from_utf8(b) {
            Ok(t) => {
                s.push_str(t);
                b.clear();
                return s;
            }
            Err(e) => {
                let good = e.valid_up_to();
                s.push_str(&String::from_utf8_lossy(&b[..good]));
                match e.error_len() {
                    Some(n) => {
                        s.push('\u{fffd}');
                        b.drain(..good + n);
                    }
                    None => {
                        b.drain(..good);
                        return s;
                    }
                }
            }
        }
    }
}

/// What a model said, without what it thought.
fn said(text: &str) -> String {
    let mut out = String::new();
    for part in text.split("<channel|>") {
        out.push_str(part.split("<|channel>").next().unwrap_or_default());
    }
    out.trim().to_owned()
}

impl Llm {
    /// `room`: word pieces that a conversation may have, question and answer together.
    pub fn open(path: &Path, threads: usize, room: usize) -> Result<Self> {
        let model = Model::open(path, threads, room)?;
        let words = Words::read(&model.file)?;
        ensure!(words.len() == model.vocabulary, "the list and the table of words differ in length");
        model.file.forget_all();
        let stops = ["<turn|>", "<eos>", "<|tool_response>"].iter().filter_map(|w| words.id(w).ok()).collect();
        Ok(Self { start: words.id("<bos>")?, turn: words.id("<|turn>")?, end: words.id("<turn|>")?, stops, words, model, seen: vec![] })
    }

    /// The word pieces of a conversation, as the model was taught to read it.
    pub fn pieces(&self, messages: &[Message]) -> Result<Vec<u32>> {
        let mut out = vec![self.start];
        for (i, m) in messages.iter().enumerate() {
            let (role, text) = match m.role.as_str() {
                "system" if i == 0 => ("system", m.content.trim().to_owned()),
                "user" => ("user", m.content.trim().to_owned()),
                "assistant" => ("model", said(&m.content)),
                r => bail!("a message of {r} cannot stand here"),
            };
            out.push(self.turn);
            self.words.split(&format!("{role}\n{text}"), &mut out);
            out.push(self.end);
            self.words.split("\n", &mut out);
        }
        out.push(self.turn);
        self.words.split("model\n", &mut out);
        Ok(out)
    }

    /// Answers. `heard` gets the text piece by piece and returns whether to go on. Returns the number of word pieces read anew and written.
    pub fn answer(&mut self, messages: &[Message], o: &Options, heard: impl FnMut(&str) -> bool) -> Result<(usize, usize)> {
        self.model.team.wake();
        let r = self.go(messages, o, heard);
        self.model.team.rest();
        if r.is_err() {
            self.seen.clear();
        }
        r
    }

    /// For comparing models and engines: at each place of `pieces` from `after` on, the piece that the model would have written, and the logarithm
    /// of how likely it held the one that stands there.
    pub fn judge(&mut self, pieces: &[u32], after: usize) -> Result<Vec<(u32, f32)>> {
        ensure!(after > 0 && after <= pieces.len(), "nothing before the first place");
        self.model.team.wake();
        self.seen.clear();
        let (cap, mut out, mut at) = (self.model.cap, vec![], 0);
        let parts = pieces[..after].chunks(BATCH).chain(pieces[after..].chunks(1));
        for part in parts {
            at += part.len();
            if at == pieces.len() {
                break;
            }
            if let Some(l) = self.model.read(part, at - part.len(), at >= after)? {
                let l: Vec<f32> = l.iter().map(|x| cap * (x / cap).tanh()).collect();
                let best = (0..l.len()).fold(0, |a, b| if l[b] > l[a] { b } else { a });
                let sum: f32 = l.iter().map(|x| (x - l[best]).exp()).sum();
                out.push((best as u32, l[pieces[at] as usize] - l[best] - sum.ln()));
            }
        }
        self.model.team.rest();
        Ok(out)
    }

    fn go(&mut self, messages: &[Message], o: &Options, mut heard: impl FnMut(&str) -> bool) -> Result<(usize, usize)> {
        let ask = self.pieces(messages)?;
        ensure!(ask.len() < self.model.room, "the conversation is too long");
        // the beginning that is still in memory needs no reading; the last piece does, for what comes after it
        let same = ask.iter().zip(&self.seen).take_while(|(a, b)| a == b).count().min(ask.len() - 1);
        self.seen.truncate(same);
        let (mut dice, cap) = (o.seed, self.model.cap);
        let mut next = None;
        let count = ask[same..].chunks(BATCH).count();
        for (i, part) in ask[same..].chunks(BATCH).enumerate() {
            let last = i + 1 == count;
            if let Some(l) = self.model.read(part, self.seen.len(), last)? {
                next = Some(draw(l, cap, o, &mut dice));
            }
            self.seen.extend_from_slice(part);
            if !last && !heard("") {
                return Ok((self.seen.len() - same, 0));
            }
        }
        let mut next = next.expect("the last part gives an answer");
        let (mut wait, mut made) = (vec![], 0);
        while !self.stops.contains(&next) {
            made += 1;
            wait.extend(self.words.bytes(next));
            if !heard(&whole(&mut wait)) || made >= o.most || self.seen.len() >= self.model.room {
                break;
            }
            let Some(l) = self.model.read(&[next], self.seen.len(), true)? else { unreachable!("asked for an answer") };
            self.seen.push(next);
            next = draw(l, cap, o, &mut dice);
        }
        Ok((ask.len() - same, made))
    }
}

/// Draws the next word.
fn draw(logits: &[f32], cap: f32, o: &Options, dice: &mut u64) -> u32 {
    if o.temperature <= 0.0 {
        return (0..logits.len()).fold(0, |a, b| if logits[b] > logits[a] { b } else { a }) as u32;
    }
    let mut all: Vec<(f32, u32)> = logits.iter().zip(0..).map(|(l, i)| (*l, i)).collect();
    if all.len() > LIKELIEST {
        all.select_nth_unstable_by(LIKELIEST, |a, b| b.0.total_cmp(&a.0));
        all.truncate(LIKELIEST);
    }
    all.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
    all.iter_mut().for_each(|a| a.0 = cap * (a.0 / cap).tanh());
    let top = all[0].0;
    let weigh = |all: &mut [(f32, u32)], f: &dyn Fn(f32) -> f32| {
        all.iter_mut().for_each(|a| a.0 = f(a.0));
        all.iter().map(|a| a.0).sum::<f32>()
    };
    let sum = weigh(&mut all, &|l| (l - top).exp());
    let (mut so_far, mut keep) = (0.0, all.len());
    for (i, a) in all.iter().enumerate() {
        so_far += a.0 / sum;
        if so_far >= o.top_p {
            keep = i + 1;
            break;
        }
    }
    all.truncate(keep);
    all.retain(|a| a.0 >= 0.05); // the likeliest is 1
    let sum = weigh(&mut all, &|p| p.powf(1.0 / o.temperature));
    // splitmix64
    *dice = dice.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let z = (*dice ^ (*dice >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    let z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    let mut at = ((z ^ (z >> 31)) >> 40) as f32 / (1u64 << 24) as f32 * sum;
    for a in &all {
        at -= a.0;
        if at < 0.0 {
            return a.1;
        }
    }
    all[0].1
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_characters_whole() {
        let mut b = "a é".as_bytes()[..3].to_vec();
        assert_eq!(whole(&mut b), "a ");
        b.push(0xa9);
        assert_eq!(whole(&mut b), "é");
        b.extend([0xff, b'x']);
        assert_eq!(whole(&mut b), "\u{fffd}x");
    }

    #[test]
    fn leaves_thoughts_out() {
        assert_eq!(said("<|channel>thought\nhm<channel|> Ya. "), "Ya.");
        assert_eq!(said("Ya"), "Ya");
    }

    #[test]
    fn draws() {
        let l = [0.0, 5.0, 4.5, -3.0];
        let mut dice = 1;
        assert_eq!(draw(&l, 1e3, &Options { temperature: 0.0, ..Options::default() }, &mut dice), 1);
        let mut n = [0; 4];
        for _ in 0..4000 {
            n[draw(&l, 1e3, &Options::default(), &mut dice) as usize] += 1;
        }
        // e^(0.5 / 0.7) = 2.04 times as often; the others are too unlikely
        assert!(n[0] == 0 && n[3] == 0 && (1.8..2.3).contains(&(n[1] as f32 / n[2] as f32)), "{n:?}");
    }
}
