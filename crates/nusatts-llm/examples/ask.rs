//! `cargo run --release -p nusatts-llm --example ask -- gemma.gguf 4 system.txt "question" "question"...`
//! Asks each question anew with the likeliest words, and prints speed and memory.
use nusatts_llm::{Llm, Message, Options};
use std::io::Write;
use std::time::Instant;

fn memory() -> String {
    let s = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    s.lines().filter(|l| ["VmHWM", "VmRSS", "RssAnon", "RssFile"].iter().any(|k| l.starts_with(k))).map(|l| l.split_whitespace().collect::<Vec<_>>().join(" ")).collect::<Vec<_>>().join(", ")
}

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let t = Instant::now();
    let mut llm = Llm::open(a[0].as_ref(), a[1].parse()?, 4096)?;
    eprintln!("open {:.2} s; {}", t.elapsed().as_secs_f32(), memory());
    let system = std::fs::read_to_string(&a[2])?;
    for q in &a[3..] {
        let m = |r: &str, c: &str| Message { role: r.into(), content: c.into() };
        let ask = [m("system", &system), m("user", q)];
        let (t, mut first) = (Instant::now(), None);
        let (read, made) = llm.answer(&ask, &Options { temperature: 0.0, most: 80, ..Options::default() }, |s| {
            if !s.is_empty() {
                first.get_or_insert(t.elapsed().as_secs_f32());
            }
            print!("{s}");
            std::io::stdout().flush().is_ok()
        })?;
        println!("\n---");
        let first = first.unwrap_or(0.0);
        eprintln!("read {read} in {first:.3} s ({:.0}/s), wrote {made} at {:.1}/s; {}", read as f32 / first, (made.max(1) - 1) as f32 / (t.elapsed().as_secs_f32() - first), memory());
    }
    Ok(())
}
