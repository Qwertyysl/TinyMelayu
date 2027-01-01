//! An f32 `.ntts` file -> the same with 8, 4 or 3 bits a weight. For 4 and 3 bits the full model first speaks the calibration sentences
//! (data/calibration.tsv, none of them in the evaluation set), and every layer's weights are fitted to the inputs seen.
use anyhow::{Context, Result};
use nusatts_core::tune::Seen;
use nusatts_core::{Container, Linear, Precision, Writer};
use nusatts_inference::{Engine, Request, Scratch};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Which network a layer belongs to decides its precision.
fn precision(name: &str, shape: &[usize], text: Precision, decoder: Precision, vocoder: Precision) -> Precision {
    let p = match name.split('.').next() {
        Some("dec") => decoder,
        Some("voc") => vocoder,
        _ => text,
    };
    match p {
        _ if shape.iter().any(|n| *n <= 3) => Precision::F32, // a few numbers
        Precision::Q4 | Precision::Q3 if matches!(name, "dec.out" | "voc.head") => Precision::Q8, // small, and heard directly
        p => p,
    }
}

fn watch(input: &Path) -> Result<Seen> {
    let (mut c, seen) = (Container::open(input)?, Seen::default());
    c.watch = Some(seen.clone());
    let (engine, mut s) = (Engine::from_container(c)?, Scratch::default());
    let voices: Vec<&str> = engine.voices().collect();
    for (i, l) in include_str!("../data/calibration.tsv").lines().enumerate() {
        let (lang, text) = l.split_once('\t').context("calibration.tsv: a line without a tab")?;
        let voice = voices[i % voices.len()];
        // every third sentence in one of the voice's styles
        let styles = engine.styles(voice);
        let style = (i % 3 == 2).then(|| styles[i / 3 % styles.len()].to_string());
        let r = Request { text: text.into(), lang: lang.parse().map_err(anyhow::Error::msg)?, voice: voice.into(), style, seed: i as u64, ..Request::default() };
        engine.synthesize(&r, &mut s).map_err(anyhow::Error::msg)?;
    }
    Ok(seen)
}

pub fn quantise(input: &Path, output: &Path, text: Precision, decoder: Precision, vocoder: Precision) -> Result<()> {
    let c = Container::open(input)?;
    let seen = if [text, decoder, vocoder].iter().any(|p| matches!(p, Precision::Q4 | Precision::Q3)) { watch(input)? } else { Seen::default() };
    let seen = seen.lock().unwrap_or_else(|p| p.into_inner());
    let layers: Vec<(&String, Vec<usize>)> = c.tensors.iter().filter(|(_, e)| e.dtype == "panel32").map(|(n, e)| (n, e.shape.clone())).collect();
    let next = AtomicUsize::new(0);
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let work = || -> Result<Vec<(String, Linear)>> {
        let mut out = vec![];
        while let Some((name, shape)) = layers.get(next.fetch_add(1, Ordering::Relaxed)) {
            let (w, b) = Linear::load(&c, name, shape[0], shape[1])?.plain().context("expected f32 weights")?;
            let l = match (precision(name, shape, text, decoder, vocoder), seen.get(*name)) {
                (p @ (Precision::Q4 | Precision::Q3), Some(h)) => Linear::tuned(&w, b, shape[0], shape[1], h, p),
                (p, _) => Linear::new(&w, b, shape[0], shape[1], p),
            };
            out.push((name.to_string(), l));
        }
        Ok(out)
    };
    let parts: Vec<Result<Vec<(String, Linear)>>> = std::thread::scope(|s| {
        let all: Vec<_> = (0..threads).map(|_| s.spawn(work)).collect();
        all.into_iter().map(|t| t.join().expect("a quantiser thread failed")).collect()
    });
    let mut done: Vec<(String, Linear)> = parts.into_iter().collect::<Result<Vec<_>>>()?.into_iter().flatten().collect();
    done.sort_by(|a, b| a.0.cmp(&b.0)); // the same file whatever the number of threads
    let mut w = Writer::default();
    for (name, l) in &done {
        l.save(&mut w, name);
    }
    for (name, e) in c.tensors.iter().filter(|(n, e)| e.dtype != "panel32" && !layers.iter().any(|(l, _)| n.strip_suffix(".bias") == Some(l))) {
        let (shape, v) = c.floats(name)?;
        debug_assert_eq!(shape, e.shape);
        if name.starts_with("cond.") || name == "enc.emb" {
            w.f16(name, &shape, &v)
        } else {
            w.f32(name, &shape, &v)
        }
    }
    let mut meta = c.meta.clone();
    for (k, p) in [("text", text), ("decoder", decoder), ("vocoder", vocoder)] {
        meta["precision"][k] = format!("{p:?}").to_lowercase().into();
    }
    w.save(output, meta).with_context(|| format!("cannot write {}", output.display()))
}
