//! Every stage against the PyTorch reference, each fed the reference's own input, and the blocks of a stream against one pass.
//!
//! Needs files that are too large for the repository (see docs/development.md): `NUSATTS_MODEL` (an f32 conversion with all styles) and
//! `NUSATTS_GOLD` (the folder written by tools/export_goldens.py). Skipped without them.
use nusatts_core::Container;
use nusatts_inference::acoustic::{Acoustic, Melody, Plain};
use nusatts_inference::layers::Scratch;
use nusatts_inference::stream::Sentence;
use nusatts_inference::vocoder::{harmonic_source, Vocoder};

fn worst(name: &str, a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "{name}");
    let d = a.iter().zip(b).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    println!("  {name:<10} {d:.2e}");
    d
}

#[test]
fn stages_match_the_reference() {
    let (Ok(model), Ok(gold)) = (std::env::var("NUSATTS_MODEL"), std::env::var("NUSATTS_GOLD")) else {
        return eprintln!("skipped: NUSATTS_MODEL and NUSATTS_GOLD are not set");
    };
    let m = Container::open(model).unwrap();
    let (am, voc, mut s) = (Acoustic::load(&m).unwrap(), Vocoder::load(&m).unwrap(), Scratch::default());
    let mut cases = 0;
    for f in std::fs::read_dir(gold).unwrap() {
        let g = Container::open(f.unwrap().path()).unwrap();
        let get = |n: &str| g.floats(n).unwrap().1;
        let text = |k: &str| g.meta[k].as_str().unwrap_or("plain").to_string();
        println!("{}", text("text"));
        let voice = &m.meta["voices"][text("voice")];
        let row = |v: &serde_json::Value| v.as_u64().unwrap() as usize;
        let lang = if text("lang") == "ms" { 0 } else { 1 };
        let style = &voice["styles"][text("style")];
        let guide = g.meta["guide"].as_f64().unwrap() as f32;
        let c = am.cond(row(&voice["row"]), lang, row(&style["row"]));
        let ph: Vec<u32> = get("ph").iter().map(|x| *x as u32).collect();

        let h = am.encode(&ph, &c, &mut s);
        assert!(worst("encoder", &h, &get("h")) < 5e-5);

        let c0 = am.cond(row(&voice["row"]), lang, row(&m.meta["zero_style"]));
        let (h0, burst) = (am.encode(&ph, &c0, &mut s), m.meta["symbols"].as_array().unwrap().iter().position(|x| x == "<burst>").unwrap() as u32);
        let w: Vec<f32> = (0..ph.len()).map(|i| if ph[i] == burst || (i > 0 && ph[i - 1] == burst) { 1.0 } else { guide }).collect();
        let plain = Plain { states: &h0, cond: &c0, guide: &w };
        let noise: Vec<f32> = get("noise").iter().map(|x| x * 0.667).collect();
        let p = am.prosody(&get("h"), &c, noise, 4, (guide != 1.0).then_some(&plain), &mut s);
        assert!(worst("prosody", &p, &get("p")) < 1e-4);
        let dur = Acoustic::durations(&get("p"), 1.0);
        assert_eq!(dur.iter().map(|d| *d as f32).collect::<Vec<_>>(), get("dur"));

        let mel = Melody { f0_mu: voice["f0_mu"].as_f64().unwrap() as f32, f0_sd: voice["f0_sd"].as_f64().unwrap() as f32, shift: 0.0, scale: 1.0, hush: false };
        let mut fr = am.frames(&get("h"), &get("p"), &dur, &c, mel, &mut s);
        assert!(worst("pitch (Hz)", &fr.f0, &get("f0")) < 2e-2);
        assert!(worst("source", &harmonic_source(&get("f0")), &get("src")) < 1e-4);

        fr.f0 = get("f0");
        fr.feat = get("feat");
        let sentence = Sentence { am: &am, voc: &voc, cond: &c, frames: &fr, grain: None };
        let mut whole = vec![];
        sentence.run(1e3, 1e3, &mut s, &mut |w| {
            whole.append(w);
            true
        });
        assert!(worst("waveform", &whole, &get("wav")) < 2e-3);
        for (first, block) in [(0.01, 0.01), (0.16, 0.32), (0.5, 0.05)] {
            let (mut joined, mut n) = (vec![], 0);
            sentence.run(first, block, &mut s, &mut |w| {
                joined.append(w);
                n += 1;
                true
            });
            assert!(n > 1);
            assert!(worst(&format!("{n} blocks"), &joined, &whole) < 1e-4);
        }
        cases += 1;
    }
    assert!(cases > 0);
}
