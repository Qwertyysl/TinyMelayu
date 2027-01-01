//! Text to word pieces and back.
use crate::gguf::Gguf;
use anyhow::{ensure, Context, Result};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

pub struct Words {
    list: Vec<Box<str>>,
    ids: HashMap<Box<str>, u32>,
    /// Two neighbours that become one, the earlier the better: rank and result.
    pairs: HashMap<(u32, u32), (u32, u32)>,
    bytes: [u32; 256],
    /// Marks such as the end of a turn, which are not text.
    marks: Vec<bool>,
}

impl Words {
    pub fn read(f: &Gguf) -> Result<Self> {
        let list: Vec<Box<str>> = f.texts("tokenizer.ggml.tokens")?.map(Into::into).collect();
        let ids: HashMap<Box<str>, u32> = list.iter().enumerate().map(|(i, w)| (w.clone(), i as u32)).collect();
        let mut pairs = HashMap::new();
        for (rank, m) in f.texts("tokenizer.ggml.merges")?.enumerate() {
            // the first piece can itself start with a space
            let cut = m.char_indices().skip(1).find(|(_, c)| *c == ' ').context("a damaged merge")?.0;
            let (a, b) = (&m[..cut], &m[cut + 1..]);
            if let (Some(x), Some(y), Some(z)) = (ids.get(a), ids.get(b), ids.get(format!("{a}{b}").as_str())) {
                pairs.entry((*x, *y)).or_insert((rank as u32, *z));
            }
        }
        let mut bytes = [0; 256];
        for (b, id) in bytes.iter_mut().enumerate() {
            *id = *ids.get(format!("<0x{b:02X}>").as_str()).context("a byte is missing among the word pieces")?;
        }
        ensure!(!pairs.is_empty(), "no merges in the file");
        let marks: Vec<bool> = f.numbers("tokenizer.ggml.token_type")?.iter().map(|k| [2.0, 3.0].contains(k)).collect();
        ensure!(marks.len() == list.len(), "the kinds of the word pieces are incomplete");
        Ok(Self { marks, list, ids, pairs, bytes })
    }

    pub fn id(&self, word: &str) -> Result<u32> {
        self.ids.get(word).copied().with_context(|| format!("no {word} among the word pieces"))
    }

    pub fn len(&self) -> usize {
        self.list.len()
    }

    /// Plain text: names of special pieces in it are text like any other.
    pub fn split(&self, text: &str, out: &mut Vec<u32>) {
        let text = text.replace(' ', "▁");
        let mut rest = &text[..];
        while let Some(c) = rest.chars().next() {
            let end = rest.find(|d| (d == '\n') != (c == '\n')).unwrap_or(rest.len());
            let (run, after) = rest.split_at(end);
            rest = after;
            match self.ids.get(run) {
                Some(id) if c == '\n' => out.push(*id),
                _ => self.join(run, out),
            }
        }
    }

    fn join(&self, run: &str, out: &mut Vec<u32>) {
        const NONE: u32 = u32::MAX;
        // a character that is not a piece stays as it is: nothing joins it
        let mut at: Vec<(u32, usize, usize)> = run.char_indices().map(|(i, c)| (self.ids.get(&run[i..i + c.len_utf8()]).copied().unwrap_or(NONE), i, i + c.len_utf8())).collect();
        let n = at.len();
        let mut next: Vec<usize> = (1..=n).collect();
        let mut before: Vec<usize> = (0..n).map(|i| i.wrapping_sub(1)).collect();
        let mut heap = BinaryHeap::new();
        let look = |at: &[(u32, usize, usize)], a: usize, b: usize, heap: &mut BinaryHeap<_>| {
            if let Some((rank, to)) = self.pairs.get(&(at[a].0, at[b].0)) {
                heap.push(Reverse((*rank, a, b, at[a].0, at[b].0, *to)));
            }
        };
        for i in 1..n {
            look(&at, i - 1, i, &mut heap);
        }
        while let Some(Reverse((_, a, b, x, y, to))) = heap.pop() {
            if at[a].0 != x || at[b].0 != y || next[a] != b {
                continue; // one of them has changed meanwhile
            }
            at[a] = (to, at[a].1, at[b].2);
            at[b].0 = NONE;
            next[a] = next[b];
            if next[a] < n {
                before[next[a]] = a;
                look(&at, a, next[a], &mut heap);
            }
            if before[a] < n {
                look(&at, before[a], a, &mut heap);
            }
        }
        let mut i = 0;
        while i < n {
            match at[i].0 {
                NONE => out.extend(run.as_bytes()[at[i].1..at[i].2].iter().map(|b| self.bytes[*b as usize])),
                id => out.push(id),
            }
            i = next[i];
        }
    }

    /// The bytes that a piece stands for; a mark stands for nothing.
    pub fn bytes(&self, id: u32) -> Vec<u8> {
        if self.marks[id as usize] {
            return vec![];
        }
        let w = &self.list[id as usize];
        if let Some(b) = w.strip_prefix("<0x").and_then(|w| w.strip_suffix('>')).filter(|w| w.len() == 2).and_then(|w| u8::from_str_radix(w, 16).ok()) {
            return vec![b];
        }
        w.replace('▁', " ").into_bytes()
    }
}
