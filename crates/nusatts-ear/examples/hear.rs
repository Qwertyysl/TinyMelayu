//! hear FOLDER THREADS FILE...: raw 16-bit sound at 16 kHz, as it would come from a microphone.
use nusatts_ear::{Detector, Event, Writer};
use std::{path::Path, sync::Arc, time::Instant};
fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let t = Instant::now();
    let (w, d) = (Writer::open(Path::new(&a[0]), a[1].parse()?)?, Arc::new(Detector::open(Path::new(&a[0]))?));
    println!("loaded in {:?}", t.elapsed());
    for f in &a[2..] {
        let (mut l, mut fed, t) = (d.listen(), 0, Instant::now());
        let mut writing = 0.0;
        for b in std::fs::read(f)?.chunks(3200) {
            fed += b.len() / 2;
            for e in l.hear(b.chunks_exact(2).map(|b| i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.0))? {
                match e {
                    Event::Speech(s) => println!("{f} speech {s} at {:.2}", fed as f32 / 16000.0),
                    Event::Said(x) => {
                        let t = Instant::now();
                        let text = w.write(&x)?;
                        writing = t.elapsed().as_secs_f32();
                        println!("{f} {text:?} {:.3} s in {:.0} ms", x.len() as f32 / 16000.0, 1e3 * writing);
                    }
                }
            }
        }
        println!("  detector: {:.1} ms for each second", 1e3 * (t.elapsed().as_secs_f32() - writing) / (fed as f32 / 16000.0));
    }
    let s = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    s.lines().filter(|l| l.starts_with("VmHWM") || l.starts_with("VmRSS")).for_each(|l| println!("{l}"));
    Ok(())
}
