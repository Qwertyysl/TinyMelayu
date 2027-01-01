//! The network of Gemma 4 E2B. Names follow the GGUF file.
//!
//! 35 layers; the first 15 keep what attention looks back at (keys and values), the others look at what the last two of those kept. Four of five
//! layers see 512 words back, the fifth all of them. Each layer also gets a small vector for each word from a table of its own.
use crate::gguf::{Gguf, Q4_0, Q6_K};
use crate::kernels::{self, Input};
use crate::matrix::{multiply, multiply_any, row, Matrix, Store};
use crate::team::{Parts, Team};
use anyhow::{ensure, Context, Result};
use std::path::Path;

/// Words read at a time while a question is taken in.
pub const BATCH: usize = 64;

struct Layer {
    /// Numbers in a key.
    head: usize,
    /// How many words back it sees.
    reach: usize,
    /// Whose keys and values it looks at.
    source: usize,
    attn_norm: Vec<f32>,
    q: Matrix,
    q_norm: Vec<f32>,
    /// Key, its norm, and value.
    kv: Option<(Matrix, Vec<f32>, Matrix)>,
    out: Matrix,
    post_attn: Vec<f32>,
    ffn_norm: Vec<f32>,
    gate: Matrix,
    up: Matrix,
    down: Matrix,
    post_ffn: Vec<f32>,
    own_gate: Matrix,
    own_proj: Matrix,
    own_norm: Vec<f32>,
    scale: f32,
}

#[derive(Default)]
struct Memory {
    keys: Vec<f32>,
    values: Vec<f32>,
}

#[derive(Default)]
struct Scratch {
    input: Input,
    x: Vec<f32>,
    y: Vec<f32>,
    own: Vec<f32>,
    row: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    a: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    logits: Vec<f32>,
}

pub struct Model {
    pub file: Gguf,
    pub team: Team,
    pub vocabulary: usize,
    /// Words that fit.
    pub room: usize,
    width: usize,
    heads: usize,
    own: usize,
    eps: f32,
    /// Logits are held below this: `cap tanh(x / cap)`.
    pub cap: f32,
    layers: Vec<Layer>,
    words: Matrix,
    own_proj: Matrix,
    own_proj_norm: Vec<f32>,
    norm: Vec<f32>,
    /// Cosine and sine for each place, for near and far layers.
    turns: [Turns; 2],
    memory: Vec<Memory>,
    s: Scratch,
}

struct Turns {
    /// Speed of each pair of numbers.
    speed: Vec<f32>,
}

impl Turns {
    fn at(&self, place: usize) -> Vec<(f32, f32)> {
        self.speed.iter().map(|s| (place as f32 * s).sin_cos()).map(|(s, c)| (c, s)).collect()
    }
}

fn turn(x: &mut [f32], t: &[(f32, f32)]) {
    let (a, b) = x.split_at_mut(t.len());
    for ((a, b), (c, s)) in a.iter_mut().zip(b).zip(t) {
        (*a, *b) = (*a * c - *b * s, *a * s + *b * c);
    }
}

impl Model {
    pub fn open(path: &Path, threads: usize, room: usize) -> Result<Self> {
        let f = Gguf::open(path)?;
        ensure!(f.text("general.architecture")? == "gemma4", "only Gemma 4 is known here");
        let n = |k: &str| -> Result<usize> { Ok(f.number(&format!("gemma4.{k}"))? as usize) };
        let (count, width, heads) = (n("block_count")?, n("embedding_length")?, n("attention.head_count")?);
        let own = n("embedding_length_per_layer_input").context("this is not one of the small Gemma 4 models")?;
        ensure!(n("attention.head_count_kv")? == 1, "only models with one key for all heads are known here");
        let keep = count.checked_sub(n("attention.shared_kv_layers")?).filter(|k| *k >= 2).context("a damaged number of layers")?;
        let (near, far, reach) = (n("attention.key_length_swa")?, n("attention.key_length")?, n("attention.sliding_window")?);
        let near_layers: Vec<bool> = f.numbers("gemma4.attention.sliding_window_pattern")?.iter().map(|x| *x != 0.0).collect();
        let wide: Vec<usize> = f.numbers("gemma4.feed_forward_length")?.iter().map(|x| *x as usize).collect();
        ensure!(near_layers.len() == count && wide.len() == count, "a damaged list of layers");
        let table = f.tensor("token_embd.weight")?;
        let vocabulary = *table.shape.get(1).context("a damaged table of words")?;
        let own_table = f.tensor("per_layer_token_embd.weight")?;
        ensure!([Q4_0, Q6_K].contains(&table.kind) && [Q4_0, Q6_K].contains(&own_table.kind) && own_table.shape == [own * count, vocabulary], "the tables of words are not as expected");

        let mut team = Team::new(threads);
        team.wake();
        let store = Store::new(&f, |name| name != "per_layer_token_embd.weight")?;
        let mut layers = vec![];
        for i in 0..count {
            let name = |s: &str| format!("blk.{i}.{s}.weight");
            let head = if near_layers[i] { near } else { far };
            let mut m = |s: &str, a: usize, b: usize| Matrix::load(&store, &f, &name(s), a, b, &mut team);
            let v = |s: &str, n: usize| f.floats(&name(s), n);
            layers.push(Layer {
                head,
                reach: if near_layers[i] { reach } else { usize::MAX },
                source: if i < keep { i } else { keep - if near_layers[i] { 2 } else { 1 } },
                attn_norm: v("attn_norm", width)?,
                q: m("attn_q", width, head * heads)?,
                q_norm: v("attn_q_norm", head)?,
                kv: if i < keep { Some((m("attn_k", width, head)?, v("attn_k_norm", head)?, m("attn_v", width, head)?)) } else { None },
                out: m("attn_output", head * heads, width)?,
                post_attn: v("post_attention_norm", width)?,
                ffn_norm: v("ffn_norm", width)?,
                gate: m("ffn_gate", width, wide[i])?,
                up: m("ffn_up", width, wide[i])?,
                down: m("ffn_down", wide[i], width)?,
                post_ffn: v("post_ffw_norm", width)?,
                own_gate: m("inp_gate", width, own)?,
                own_proj: m("proj", own, width)?,
                own_norm: v("post_norm", width)?,
                scale: v("layer_output_scale", 1)?[0],
            });
            ensure!(layers[layers[i].source].head == head, "layer {i} looks at a layer of another size");
        }
        let speeds = |base: f64, d: usize| (0..d / 2).map(move |i| base.powf(-2.0 * i as f64 / d as f64) as f32);
        let slower = f.floats("rope_freqs.weight", far / 2)?;
        let turns = [
            Turns { speed: speeds(f.number("gemma4.rope.freq_base_swa")?, near).collect() },
            Turns { speed: speeds(f.number("gemma4.rope.freq_base")?, far).zip(slower).map(|(a, b)| a / b).collect() },
        ];
        let words = Matrix::load(&store, &f, "token_embd.weight", width, vocabulary, &mut team)?;
        let own_proj = Matrix::load(&store, &f, "per_layer_model_proj.weight", width, own * count, &mut team)?;
        team.rest();
        let memory = layers.iter().filter(|l| l.kv.is_some()).map(|l| Memory { keys: vec![0.0; room * l.head], values: vec![0.0; room * l.head] }).collect();
        let m = Self {
            vocabulary,
            room,
            width,
            heads,
            own,
            eps: f.number("gemma4.attention.layer_norm_rms_epsilon")? as f32,
            cap: f.number("gemma4.final_logit_softcapping")? as f32,
            words,
            own_proj,
            own_proj_norm: f.floats("per_layer_proj_norm.weight", own)?.iter().map(|x| x * std::f32::consts::FRAC_1_SQRT_2).collect(),
            norm: f.floats("output_norm.weight", width)?,
            turns,
            layers,
            memory,
            team,
            s: Scratch::default(),
            file: f,
        };
        m.file.forget_all();
        m.file.here_and_there();
        Ok(m)
    }

    /// Takes in words (at most [`BATCH`]) that stand at the places `from..`. When `answer` is set, returns how likely each word is to come next,
    /// as logits; [`Model::cap`] is still to be applied.
    pub fn read(&mut self, words: &[u32], from: usize, answer: bool) -> Result<Option<&[f32]>> {
        let (d, own, count) = (self.width, self.own, self.layers.len());
        ensure!(!words.is_empty() && words.len() <= BATCH && from + words.len() <= self.room, "too long");
        ensure!(words.iter().all(|w| (*w as usize) < self.vocabulary), "an unknown word");
        let Self { file, team, layers, s, eps, memory, .. } = self;
        let eps = *eps;
        let mut rows = words.len();

        let (table, own_table) = (file.tensor("token_embd.weight")?, file.tensor("per_layer_token_embd.weight")?);
        let line = |t: &crate::gguf::Tensor, w: u32| {
            let n = t.bytes.len() / self.vocabulary;
            t.bytes.start + n * w as usize..t.bytes.start + n * (w as usize + 1)
        };
        s.x.resize(rows * d, 0.0);
        s.row.resize(own * count, 0.0);
        for (w, x) in words.iter().zip(s.x.chunks_exact_mut(d)) {
            row(table.kind, file.at(line(table, *w)), (d as f32).sqrt(), x);
        }
        multiply_any(team, &s.x, &mut s.input, &self.own_proj, &mut s.own);
        for (w, all) in words.iter().zip(s.own.chunks_exact_mut(own * count)) {
            row(own_table.kind, file.at(line(own_table, *w)), (own as f32 / 2.0).sqrt(), &mut s.row);
            for (o, r) in all.chunks_exact_mut(own).zip(s.row.chunks_exact(own)) {
                kernels::norm(o, eps * d as f32, Some(&self.own_proj_norm));
                kernels::add_times(o, r, 1.0);
            }
        }
        let places: [Vec<Vec<(f32, f32)>>; 2] = std::array::from_fn(|k| (from..from + rows).map(|p| self.turns[k].at(p)).collect());
        let mut first = 0; // rows before this one are done with

        for (i, l) in layers.iter().enumerate() {
            if l.kv.is_none() && first + rows == words.len() && (rows > 1 || !answer) {
                // from here on nothing is kept, so only the last word matters, and only for an answer
                if !answer {
                    return Ok(None);
                }
                s.x.copy_within((rows - 1) * d.., 0);
                s.x.truncate(d);
                (first, rows) = (words.len() - 1, 1);
            }
            let (head, heads) = (l.head, self.heads);
            let places = &places[(l.reach == usize::MAX) as usize];

            s.y.clone_from(&s.x);
            s.y.chunks_exact_mut(d).for_each(|y| kernels::norm(y, eps, Some(&l.attn_norm)));
            s.input.set(&s.y, d);
            match &l.kv {
                Some((k, _, v)) => multiply(team, &s.input, &mut [(&l.q, &mut s.q), (k, &mut s.k), (v, &mut s.v)]),
                None => multiply(team, &s.input, &mut [(&l.q, &mut s.q)]),
            }
            if let Some((_, k_norm, _)) = &l.kv {
                for r in 0..rows {
                    let (k, v) = (&mut s.k[r * head..][..head], &mut s.v[r * head..][..head]);
                    kernels::norm(k, eps, Some(k_norm));
                    turn(k, &places[r]);
                    kernels::norm(v, eps, None);
                    memory[i].keys[(from + r) * head..][..head].copy_from_slice(k);
                    memory[i].values[(from + r) * head..][..head].copy_from_slice(v);
                }
            }
            s.a.clear();
            s.a.resize(rows * head * heads, 0.0);
            let (q, a, kept) = (Parts::new(&mut s.q), Parts::new(&mut s.a), &memory[l.source]);
            team.each(rows * heads, |j| {
                // SAFETY: each head of each word has its own part
                let (q, a) = unsafe { (q.part(j * head, head), a.part(j * head, head)) };
                let r = first + j / heads;
                kernels::norm(q, eps, Some(&l.q_norm));
                turn(q, &places[r]);
                let end = from + r + 1;
                let start = end.saturating_sub(l.reach);
                let mut w: Vec<f32> = kept.keys[start * head..end * head].chunks_exact(head).map(|k| kernels::dot(q, k)).collect();
                kernels::softmax(&mut w);
                for (w, v) in w.iter().zip(kept.values[start * head..].chunks_exact(head)) {
                    if *w > 0.0 {
                        kernels::add_times(a, v, *w);
                    }
                }
            });
            s.input.set(&s.a, head * heads);
            multiply(team, &s.input, &mut [(&l.out, &mut s.y)]);
            for (y, x) in s.y.chunks_exact_mut(d).zip(s.x.chunks_exact_mut(d)) {
                kernels::norm(y, eps, Some(&l.post_attn));
                kernels::add_times(x, y, 1.0);
                y.copy_from_slice(x);
                kernels::norm(y, eps, Some(&l.ffn_norm));
            }
            s.input.set(&s.y, d);
            multiply(team, &s.input, &mut [(&l.gate, &mut s.gate), (&l.up, &mut s.up)]);
            kernels::gate(&mut s.gate, &s.up);
            s.input.set(&s.gate, l.down.inputs);
            multiply(team, &s.input, &mut [(&l.down, &mut s.y)]);
            for (y, x) in s.y.chunks_exact_mut(d).zip(s.x.chunks_exact_mut(d)) {
                kernels::norm(y, eps, Some(&l.post_ffn));
                kernels::add_times(x, y, 1.0);
            }
            s.input.set(&s.x, d);
            multiply(team, &s.input, &mut [(&l.own_gate, &mut s.gate)]);
            for (r, g) in s.gate.chunks_exact_mut(own).enumerate() {
                kernels::gate(g, &s.own[((first + r) * count + i) * own..][..own]);
            }
            s.input.set(&s.gate, own);
            multiply(team, &s.input, &mut [(&l.own_proj, &mut s.y)]);
            for (y, x) in s.y.chunks_exact_mut(d).zip(s.x.chunks_exact_mut(d)) {
                kernels::norm(y, eps, Some(&l.own_norm));
                kernels::add_times(x, y, 1.0);
                x.iter_mut().for_each(|x| *x *= l.scale);
            }
        }
        if !answer {
            return Ok(None);
        }
        let last = s.x.len() - d;
        s.y.clear();
        s.y.extend_from_slice(&s.x[last..]);
        kernels::norm(&mut s.y, eps, Some(&self.norm));
        s.input.set(&s.y, d);
        multiply(team, &s.input, &mut [(&self.words, &mut s.logits)]);
        Ok(Some(&s.logits))
    }
}
