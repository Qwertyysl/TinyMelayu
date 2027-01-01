//! Measures the engine on this machine: start, latency, speed, memory, CPU.
use anyhow::{Context, Result};
use nusatts_audio::SAMPLE_RATE;
use nusatts_inference::compare::Difference;
use nusatts_inference::{Engine, Request, Scratch};
use serde_json::json;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

const SENTENCES: &str = include_str!("../../../tools/eval_sentences.tsv");

/// MB of memory in use and at its peak, from /proc (Linux).
fn memory() -> Option<(f64, f64)> {
    let s = std::fs::read_to_string("/proc/self/status").ok()?;
    let get = |k: &str| s.lines().find_map(|l| l.strip_prefix(k)?.trim().strip_suffix("kB")?.trim().parse::<f64>().ok()).map(|k| k / 1000.0 * 1.024);
    Some((get("VmRSS:")?, get("VmHWM:")?))
}

/// CPU seconds used by this process (Linux; 100 ticks a second).
fn cpu() -> f64 {
    let s = std::fs::read_to_string("/proc/self/stat").unwrap_or_default();
    let f: Vec<&str> = s.rsplit(')').next().unwrap_or("").split_whitespace().collect();
    [11, 12].iter().filter_map(|i| f.get(*i)?.parse::<f64>().ok()).sum::<f64>() / 100.0
}

fn middle(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    v.get(v.len() / 2).copied().unwrap_or(0.0)
}

fn requests(sentences: Option<&Path>, like: &Request) -> Result<Vec<Request>> {
    let text = match sentences {
        Some(p) => std::fs::read_to_string(p).with_context(|| format!("reading {}", p.display()))?,
        None => SENTENCES.into(),
    };
    let list: Vec<Request> = text.lines().filter_map(|l| l.split_once('\t')).map(|(l, t)| Ok(Request { lang: l.parse().map_err(anyhow::Error::msg)?, text: t.into(), ..like.clone() })).collect::<Result<_>>()?;
    anyhow::ensure!(!list.is_empty(), "no sentences: a line each, with the language, a tab and the text");
    Ok(list)
}

fn round(x: f64, d: i32) -> f64 {
    (x * 10f64.powi(d)).round() / 10f64.powi(d)
}

/// What a smaller precision does to the numbers, on every sentence in every voice.
pub fn compare(engine: &Engine, reference: &Engine, sentences: Option<&Path>) -> Result<()> {
    let (mut sum, mut s) = (Difference::default(), Scratch::default());
    for voice in reference.voices() {
        for r in requests(sentences, &Request { voice: voice.into(), ..Request::default() })? {
            sum.add(reference, engine, &r, &mut s).map_err(anyhow::Error::msg)?;
        }
    }
    let report: serde_json::Map<String, serde_json::Value> = sum.report().into_iter().map(|(k, v)| (k.into(), round(v, 3).into())).collect();
    println!("{}", serde_json::to_string_pretty(&json!({"precision": engine.about["precision"], "reference": reference.about["precision"], "difference": report}))?);
    Ok(())
}

pub fn run(model: &Path, sentences: Option<&Path>, threads: usize, like: &Request) -> Result<()> {
    let t = Instant::now();
    let engine = Engine::load(model).with_context(|| format!("loading {}", model.display()))?;
    let load = t.elapsed().as_secs_f64();
    let loaded = memory();
    let requests = requests(sentences, like)?;
    // the first one of a fresh process also parses the word lists
    let t = Instant::now();
    let mut first = None;
    engine.prepare(&requests[0]).map_err(anyhow::Error::msg)?.stream(0.16, 0.32, &mut Scratch::default(), |_| {
        first.get_or_insert(t.elapsed().as_secs_f64());
        true
    });
    let (next, start, before) = (AtomicUsize::new(0), Instant::now(), cpu());
    let rows: Vec<[f64; 3]> = std::thread::scope(|scope| {
        let all: Vec<_> = (0..threads)
            .map(|_| {
                scope.spawn(|| {
                    let (mut s, mut rows) = (Scratch::default(), vec![]);
                    while let Some(r) = requests.get(next.fetch_add(1, Ordering::Relaxed)) {
                        let (t, mut first, mut n) = (Instant::now(), None, 0);
                        if let Ok(p) = engine.prepare(r) {
                            p.stream(0.16, 0.32, &mut s, |w| {
                                first.get_or_insert(t.elapsed().as_secs_f64());
                                n += w.len();
                                true
                            });
                        }
                        rows.push([first.unwrap_or(0.0), t.elapsed().as_secs_f64(), n as f64 / SAMPLE_RATE as f64]);
                    }
                    rows
                })
            })
            .collect();
        all.into_iter().flat_map(|t| t.join().expect("a synthesis thread failed")).collect()
    });
    let (wall, used) = (start.elapsed().as_secs_f64(), cpu() - before);
    let audio: f64 = rows.iter().map(|r| r[2]).sum();
    let work: f64 = rows.iter().map(|r| r[1]).sum();
    let report = json!({
        "model_mb": round(std::fs::metadata(model)?.len() as f64 / 1e6, 2),
        "binary_mb": round(std::fs::metadata(std::env::current_exe()?)?.len() as f64 / 1e6, 2),
        "precision": engine.about["precision"],
        "instructions": format!("{:?}", nusatts_core::kernels::isa()),
        "load_ms": round(load * 1e3, 1),
        "first_request_first_audio_ms": round(first.unwrap_or(0.0) * 1e3, 1),
        "first_audio_ms_median": round(middle(&mut rows.iter().map(|r| r[0]).collect::<Vec<_>>()) * 1e3, 1),
        "first_audio_ms_worst": round(rows.iter().map(|r| r[0]).fold(0.0, f64::max) * 1e3, 1),
        "total_ms_median": round(middle(&mut rows.iter().map(|r| r[1]).collect::<Vec<_>>()) * 1e3, 1),
        "sentences": rows.len(),
        "threads": threads,
        "audio_s": round(audio, 2),
        "rtf_per_request": round(work / audio, 4),
        "audio_s_per_wall_s": round(audio / wall, 2),
        "cpu_cores_used": round(used / wall, 2),
        "rss_after_load_mb": loaded.map(|m| round(m.0, 1)),
        "rss_mb": memory().map(|m| round(m.0, 1)),
        "peak_rss_mb": memory().map(|m| round(m.1, 1)),
    });
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}
