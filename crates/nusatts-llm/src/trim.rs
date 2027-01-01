//! Cuts a Gemma 4 file down to some of its words.
//!
//! Two thirds of Gemma 4 E2B is two tables with one row for each of 262,144 word pieces in about 140 languages. Only the rows of the pieces to keep are
//! copied. The larger table, and the small matrix that goes with it, are also written in 4 bits like the layers. The layers stay as they are, byte
//! for byte. The method is the one published with huggingface.co/mk141121/be-robot-gemma4-e2b-vien-gguf (Vietnamese + English).
use crate::gguf::{Gguf, Tensor, Value, Q4_0};
use crate::matrix::{row, to_q4};
use anyhow::{ensure, Context, Result};
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufWriter, Seek, Write};
use std::path::Path;

const TABLES: [&str; 2] = ["token_embd.weight", "per_layer_token_embd.weight"];
const IN_FOUR_BITS: [&str; 2] = ["per_layer_token_embd.weight", "per_layer_model_proj.weight"];
const WORDS: &str = "tokenizer.ggml.";

fn text(out: &mut Vec<u8>, s: &str) {
    out.extend((s.len() as u64).to_le_bytes());
    out.extend(s.as_bytes());
}

fn texts<'a>(list: impl ExactSizeIterator<Item = &'a str>) -> Vec<u8> {
    let mut out = [8u32.to_le_bytes().as_slice(), &(list.len() as u64).to_le_bytes()].concat();
    list.for_each(|s| text(&mut out, s));
    out
}

/// Writes rows of a tensor in Q4_0.
fn four_bits(f: &Gguf, t: &Tensor, rows: &[usize], to: &mut impl Write) -> Result<()> {
    let (b, n) = (f.bytes(t), t.bytes.len() / t.shape[1]);
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    for part in rows.chunks(256 * threads) {
        let done: Vec<Vec<u8>> = std::thread::scope(|s| {
            let all: Vec<_> = part
                .chunks(256)
                .map(|rows| {
                    s.spawn(move || {
                        let (mut x, mut out) = (vec![0.0; t.shape[0]], vec![]);
                        for r in rows {
                            row(t.kind, &b[r * n..][..n], 1.0, &mut x);
                            to_q4(&x, &mut out);
                        }
                        out
                    })
                })
                .collect();
            all.into_iter().map(|t| t.join().expect("a thread failed")).collect()
        });
        for d in done {
            to.write_all(&d)?;
        }
    }
    Ok(())
}

/// `keep`: one bit for each word piece, in the order of the model. Pieces that are not plain text (turn marks, single bytes) always stay. Returns how
/// many stay.
pub fn trim(source: &Path, keep: &[u8], target: &Path) -> Result<usize> {
    let f = Gguf::open(source)?;
    let tokens: Vec<&str> = f.texts(&format!("{WORDS}tokens"))?.collect();
    let count = tokens.len();
    ensure!(keep.len() * 8 == count, "the list is for {} word pieces, the model has {count}", keep.len() * 8);
    let kinds = f.numbers(&format!("{WORDS}token_type"))?;
    ensure!(kinds.len() == count, "the kinds of the word pieces are incomplete");
    let kept: Vec<usize> = (0..count).filter(|i| keep[i >> 3] >> (i & 7) & 1 == 1 || kinds[*i] != 1.0).collect();
    let new: HashMap<usize, u32> = kept.iter().zip(0..).map(|(old, i)| (*old, i)).collect();
    let words: HashSet<&str> = kept.iter().map(|i| tokens[*i]).collect();

    let mut list: Vec<(&String, &Tensor)> = f.tensors.iter().collect();
    list.sort_by_key(|(_, t)| t.bytes.start);
    let mut head = [b"GGUF".as_slice(), &3u32.to_le_bytes(), &(list.len() as u64).to_le_bytes(), &(f.order.len() as u64).to_le_bytes()].concat();
    for (name, kind, at) in &f.order {
        text(&mut head, name);
        head.extend(kind.to_le_bytes());
        let old = f.at(at.clone());
        match name.strip_prefix(WORDS) {
            Some("tokens") => head.extend(texts(kept.iter().map(|i| tokens[*i]))),
            Some("merges") => {
                let stays = |m: &&str| m.split_once(' ').is_some_and(|(a, b)| words.contains(a) && words.contains(b) && words.contains(format!("{a}{b}").as_str()));
                let merges: Vec<&str> = f.texts(name)?.filter(stays).collect();
                head.extend(texts(merges.into_iter()));
            }
            Some("scores" | "token_type") => {
                ensure!(old.len() == 12 + 4 * count, "{name} is not as expected");
                head.extend(&old[..4]);
                head.extend((kept.len() as u64).to_le_bytes());
                kept.iter().for_each(|i| head.extend(&old[12 + 4 * i..][..4]));
            }
            Some(n) if n.ends_with("_token_id") => {
                let Some(Value::Number(id)) = f.values.get(name) else { anyhow::bail!("{name} is not a number") };
                head.extend(new.get(&(*id as usize)).with_context(|| format!("{name} would be cut"))?.to_le_bytes());
            }
            _ if name == "general.name" => text(&mut head, "Gemma 4 E2B, Malay + English words only (NUSATTS)"),
            _ => head.extend(old),
        }
    }
    let mut at = 0u64;
    for (name, t) in &list {
        let rows = if TABLES.contains(&name.as_str()) { kept.len() } else { t.shape.get(1).copied().unwrap_or(1) };
        let four = IN_FOUR_BITS.contains(&name.as_str());
        ensure!(!four || t.shape[0] % 32 == 0, "{name} has an odd width");
        let size = if four { rows * t.shape[0] / 32 * 18 } else { t.bytes.len() / t.shape.get(1).copied().unwrap_or(1) * rows };
        text(&mut head, name);
        head.extend((t.shape.len() as u32).to_le_bytes());
        t.shape.iter().enumerate().for_each(|(i, n)| head.extend((if i == 1 { rows } else { *n } as u64).to_le_bytes()));
        head.extend(if four { Q4_0 } else { t.kind }.to_le_bytes());
        head.extend(at.to_le_bytes());
        at = (at + size as u64).next_multiple_of(32);
    }
    ensure!(f.number("general.alignment").map_or(true, |a| a == 32.0), "an unusual alignment");

    let part = target.with_extension("part");
    let mut o = BufWriter::new(File::create(&part).with_context(|| format!("cannot write {}", part.display()))?);
    o.write_all(&head)?;
    for (name, t) in &list {
        let b = f.bytes(t);
        let here = o.stream_position()?;
        o.write_all(&vec![0; (here.next_multiple_of(32) - here) as usize])?;
        let table = TABLES.contains(&name.as_str());
        ensure!(!table || t.shape[1] == count, "{name} has not a row for each word piece");
        if IN_FOUR_BITS.contains(&name.as_str()) {
            let rows = if table { kept.clone() } else { (0..t.shape[1]).collect() };
            four_bits(&f, t, &rows, &mut o)?;
        } else if table {
            let n = b.len() / count;
            kept.iter().try_for_each(|i| o.write_all(&b[i * n..][..n]))?;
        } else {
            o.write_all(b)?;
        }
    }
    let here = o.stream_position()?;
    o.write_all(&vec![0; (here.next_multiple_of(32) - here) as usize])?;
    o.into_inner()?.sync_all()?;
    std::fs::rename(&part, target)?;
    Ok(kept.len())
}
