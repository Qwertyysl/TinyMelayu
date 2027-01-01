//! Tiny-TTS (PyTorch checkpoints, meta.json, styles.json) -> one `.ntts` file, in pure Rust.
//!
//! What gets smaller, in this order:
//! 1. The aligner is left out: it exists for training only.
//! 2. **Baked conditions.** Every adaptive layer norm computes `A c + b` from the utterance vector `c = voice + language + style`, whose
//!    values come from a short list. `A c` is a sum of one vector per voice, language, style and sampling time, so these vectors are
//!    stored and the matrices (9.1 M of 48 M parameters) are not. This loses nothing but rounding.
//! 3. The remaining weight matrices go to 8 or 4 bits.
pub mod pt;

use anyhow::{bail, ensure, Context, Result};
use nusatts_core::{Linear, Precision, Writer};
use pt::Checkpoint;
use serde_json::{json, Map, Value as Json};
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};

pub const SOURCE: &str = "https://huggingface.co/Scicom-intl/Tiny-TTS";
pub const REVISION: &str = "9ead9b0c1d67386d8ba3f388bac7ce143866509b";
pub const AM_SHA256: &str = "a1202d2d39e31df8e9f1d2e58ddbdecf7672d48e21034c4ebbe95489b14ab011";
pub const VOC_SHA256: &str = "4edaee8c4387f343bb5c3b39bdf3a1667811a23bd0559d066428c2bac721be84";
const VOICES: [&str; 2] = ["malay_female", "malay_male"];
const LANGS: [&str; 2] = ["ms", "en-my"];
/// Styles asked for by an emotion name, not an acting prompt: (name here, name in styles.json).
const EMOTIONS: [(&str, &str); 3] = [("sad", "sorrow"), ("afraid", "fear"), ("surprised", "surprise")];
/// The styles a compact file holds.
pub const FEW_STYLES: [&str; 8] = ["happy", "excited", "angry", "sad", "afraid", "surprised", "whisper", "chuckling softly, amused"];

pub struct Options {
    /// The folder that holds am.pt, voc.pt, meta.json and styles.json.
    pub input: PathBuf,
    pub output: PathBuf,
    pub acoustic: Precision,
    pub vocoder: Precision,
    /// Styles to keep besides plain speech: `all`, `few`, `none`, or a list separated by `;`.
    pub styles: String,
    /// The revision the files were downloaded from, for newer ones than [`REVISION`]; whoever downloads them checks that they are whole.
    /// None: the files must be those of [`REVISION`], and are checked here.
    pub revision: Option<String>,
}

struct Am<'a>(&'a Checkpoint);

impl Am<'_> {
    fn t(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
        self.0.tensor(&["ema", name], shape)
    }
}

/// y = A x + b, row-major A.
fn affine(a: &[f32], x: &[f32], b: Option<&[f32]>) -> Vec<f32> {
    a.chunks_exact(x.len()).enumerate().map(|(i, r)| (r.iter().zip(x).map(|(a, x)| *a as f64 * *x as f64).sum::<f64>() + b.map_or(0.0, |b| b[i] as f64)) as f32).collect()
}

fn silu(x: &mut [f32]) {
    x.iter_mut().for_each(|x| *x /= 1.0 + (-*x).exp());
}

/// `[rows, columns]` -> `[columns, rows]`.
fn transpose(x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    (0..rows * cols).map(|k| x[(k % rows) * cols + k / rows]).collect()
}

struct Out {
    w: Writer,
    half: bool,
    parameters: usize,
}

impl Out {
    fn linear(&mut self, name: &str, w: &[f32], b: Option<Vec<f32>>, outputs: usize, inputs: usize, p: Precision) {
        self.parameters += w.len() + b.as_ref().map_or(0, Vec::len);
        Linear::new(w, b, outputs, inputs, p).save(&mut self.w, name);
    }
    fn plain(&mut self, name: &str, shape: &[usize], x: &[f32]) {
        self.parameters += x.len();
        self.w.f32(name, shape, x);
    }
    /// A table: half precision unless the file is the f32 reference.
    fn table(&mut self, name: &str, shape: &[usize], x: &[f32]) {
        self.parameters += x.len();
        if self.half {
            self.w.f16(name, shape, x)
        } else {
            self.w.f32(name, shape, x)
        }
    }
}

type Get<'a> = &'a dyn Fn(&str, &[usize]) -> Result<Vec<f32>>;

/// A ConvNeXt block without its norm.
fn convnext(o: &mut Out, get: Get, from: &str, to: &str, d: usize, mult: usize, kernel: usize, p: Precision) -> Result<()> {
    o.plain(&format!("{to}.dw"), &[kernel, d], &transpose(&get(&format!("{from}.dw.weight"), &[d, 1, kernel])?, d, kernel));
    o.plain(&format!("{to}.dw.bias"), &[d], &get(&format!("{from}.dw.bias"), &[d])?);
    o.plain(&format!("{to}.gamma"), &[d], &get(&format!("{from}.gamma"), &[d])?);
    lin(o, get, &format!("{from}.pw1"), &format!("{to}.pw1"), d * mult, d, p)?;
    lin(o, get, &format!("{from}.pw2"), &format!("{to}.pw2"), d, d * mult, p)
}

fn lin(o: &mut Out, get: Get, from: &str, to: &str, outputs: usize, inputs: usize, p: Precision) -> Result<()> {
    let (w, b) = (get(&format!("{from}.weight"), &[outputs, inputs])?, get(&format!("{from}.bias"), &[outputs])?);
    o.linear(to, &w, Some(b), outputs, inputs, p);
    Ok(())
}

fn norm(o: &mut Out, get: Get, from: &str, to: &str, d: usize) -> Result<()> {
    o.plain(&format!("{to}.scale"), &[d], &get(&format!("{from}.weight"), &[d])?);
    o.plain(&format!("{to}.shift"), &[d], &get(&format!("{from}.bias"), &[d])?);
    Ok(())
}

fn sha256(b: &[u8]) -> String {
    Sha256::digest(b).iter().map(|x| format!("{x:02x}")).collect()
}

fn read_json(p: &Path) -> Result<Json> {
    serde_json::from_slice(&std::fs::read(p).with_context(|| format!("cannot read {}", p.display()))?).with_context(|| format!("reading {}", p.display()))
}

fn floats(v: &Json) -> Result<Vec<f32>> {
    v.as_array().context("expected a list of numbers")?.iter().map(|x| x.as_f64().map(|x| x as f32).context("expected a number")).collect()
}

pub fn convert(opt: &Options) -> Result<()> {
    let am_file = Checkpoint::open(opt.input.join("am.pt"))?;
    let voc_file = Checkpoint::open(opt.input.join("voc.pt"))?;
    let (am_sha, voc_sha) = (sha256(am_file.bytes()), sha256(voc_file.bytes()));
    if opt.revision.is_none() {
        ensure!(am_sha == AM_SHA256 && voc_sha == VOC_SHA256, "these checkpoints are not those of revision {REVISION} of {SOURCE}: name theirs with --revision");
    }
    let (meta, styles) = (read_json(&opt.input.join("meta.json"))?, read_json(&opt.input.join("styles.json"))?);
    for (k, v) in [("d_text", 384.0), ("text_layers", 6.0), ("text_heads", 4.0), ("text_ff", 1152.0), ("d_pros", 256.0), ("pros_layers", 6.0), ("pros_steps", 4.0), ("d_dec", 512.0), ("dec_layers", 10.0), ("d_f0", 192.0),
        ("f0_layers", 3.0), ("latent", 0.0), ("dec_mult", 3.0), ("n_mels", 100.0), ("frame_f0", 1.0), ("ms_corpus", 2.0), ("ms_learned", 0.0), ("style_dim", 123.0)]
    {
        ensure!(am_file.number(&["config", k])? == v, "acoustic model: {k} is not {v}; this architecture variant is not supported");
    }
    for (k, v) in [("d_voc", 512.0), ("voc_layers", 3.0), ("voc_source", 2.0), ("voc_up", 4.0), ("d_up", 384.0), ("up_layers", 4.0), ("d_up2", 256.0), ("up2_layers", 3.0), ("n_fft", 1024.0), ("hop", 256.0), ("sr", 24000.0), ("post_ch", 0.0), ("voc_in", 0.0)] {
        ensure!(voc_file.number(&["config", k])? == v, "vocoder: {k} is not {v}; this architecture variant is not supported");
    }
    let am = Am(&am_file);
    let (pa, pv) = (opt.acoustic, opt.vocoder);
    let mut o = Out { w: Writer::default(), half: pa != Precision::F32, parameters: 0 };

    // ---- conditions
    let strings = |k: &str| -> Result<Vec<String>> { meta[k].as_array().with_context(|| format!("meta.json: no {k}"))?.iter().map(|x| Ok(x.as_str().context("expected a string")?.to_string())).collect() };
    let (symbols, speakers, langs, style_names) = (strings("symbols")?, strings("speakers")?, strings("langs")?, strings("style_names")?);
    let find = |l: &[String], x: &str| l.iter().position(|y| y == x).with_context(|| format!("meta.json does not list {x}"));
    let (human, heard_whisper) = (find(&style_names, "human")?, find(&style_names, "heard_whisper")?);
    let c = 384;
    let (spk, lang) = (am.t("spk.weight", &[64, c])?, am.t("lang.weight", &[10, c])?);
    let (s0, s0b, s2, s2b) = (am.t("style.0.weight", &[c, 123])?, am.t("style.0.bias", &[c])?, am.t("style.2.weight", &[c, c])?, am.t("style.2.bias", &[c])?);
    let style_vec = |v: &[f32]| {
        let mut h = affine(&s0, v, Some(&s0b));
        silu(&mut h);
        affine(&s2, &h, Some(&s2b))
    };
    // every adaptive norm, in the order the engine lays them out
    let mut ada: Vec<(Vec<f32>, Vec<f32>)> = vec![];
    for (pat, n, d) in [("encoder.blocks.#.n1.ada", 6, 384), ("prosody.blocks.#.norm.ada", 6, 256), ("decoder.blocks.#.norm.ada", 10, 512), ("pitch_curve.blocks.#.norm.ada", 3, 192)] {
        for i in 0..n {
            for name in if pat.starts_with("encoder") { vec![pat.to_string(), pat.replace("n1", "n2")] } else { vec![pat.to_string()] } {
                let name = name.replace('#', &i.to_string());
                ada.push((am.t(&format!("{name}.weight"), &[2 * d, c])?, am.t(&format!("{name}.bias"), &[2 * d])?));
            }
        }
    }
    let project = |v: &[f32], bias: bool| -> Vec<f32> { ada.iter().flat_map(|(a, b)| affine(a, v, bias.then_some(b))).collect() };
    let width = project(&vec![0.0; c], false).len();

    let mut voices = Map::new();
    let (mut rows, f0_mu, f0_sd) = (vec![], am.t("f0_mu", &[64])?, am.t("f0_sd", &[64])?);
    for v in VOICES {
        let i = find(&speakers, v)?;
        rows.extend(project(&spk[i * c..][..c], true));
        voices.insert(v.into(), json!({"row": voices.len(), "f0_mu": f0_mu[i], "f0_sd": f0_sd[i], "styles": {}}));
    }
    o.table("cond.voice", &[VOICES.len(), width], &rows);
    let rows: Vec<f32> = LANGS.iter().map(|l| Ok(project(&lang[find(&langs, l)? * c..][..c], false))).collect::<Result<Vec<_>>>()?.concat();
    o.table("cond.lang", &[LANGS.len(), width], &rows);

    let mut rows: Vec<f32> = vec![];
    let mut count = 0usize;
    let mut add = |v: &[f32]| {
        rows.extend(project(&style_vec(v), false));
        count += 1;
        count - 1
    };
    let zero = add(&[0.0; 123]); // what an acting prompt is pushed away from
    let keep: Option<Vec<String>> = match opt.styles.as_str() {
        "all" => None,
        "none" => Some(vec![]),
        "few" => Some(FEW_STYLES.map(String::from).into()),
        l => Some(l.split(';').map(|s| s.trim().to_lowercase()).filter(|s| !s.is_empty()).collect()),
    };
    let wanted = |n: &str| keep.as_ref().is_none_or(|k| k.iter().any(|x| x == n));
    let mut seen = vec![];
    for v in VOICES {
        let level = styles["human"][v].as_f64().unwrap_or(0.0) as f32;
        let full = |mut x: Vec<f32>, hush: bool| {
            x.resize(123, 0.0);
            if x[human] == 0.0 {
                x[human] = level;
            }
            if hush {
                x[heard_whisper] = 1.0;
            }
            x
        };
        let mut list = Map::new();
        // hush: the setting of the sentences that follow a whispered one
        list.insert("plain".into(), json!({"row": add(&full(vec![], false)), "hush": add(&full(vec![], true)), "guide": 1.0, "opens": []}));
        let prompts = styles["prompts"][v].as_object().with_context(|| format!("styles.json: no prompts of {v}"))?;
        for (name, p) in prompts.iter().filter(|(n, _)| wanted(n)) {
            let x = floats(&p["style"])?;
            let row = add(&full(x.clone(), false));
            let whispers = p["opens"].as_array().is_some_and(|l| l.iter().any(|s| s == "hushed_whisper"));
            let hush = if whispers { add(&full(x, true)) } else { row };
            let long = styles["manner"][v]["long"][name].as_f64().unwrap_or(1.0);
            list.insert(name.clone(), json!({"row": row, "hush": hush, "guide": p["guide"].as_f64().unwrap_or(1.0), "opens": p["opens"], "long_guide": long}));
            seen.push(name.clone());
        }
        for (name, emotion) in EMOTIONS.iter().filter(|(n, _)| wanted(n)) {
            let own = &styles["voices"][v][emotion];
            let x = floats(if own.is_array() { own } else { &styles["styles"][emotion] }).with_context(|| format!("emotion {emotion}"))?;
            let scaled = |k: f32| x.iter().enumerate().map(|(i, x)| if i < 59 { x * k } else if i < 65 { (*x >= 0.3) as u8 as f32 } else { *x }).collect::<Vec<_>>();
            let row = add(&full(scaled(1.0), false));
            let long = styles["manner"][v]["long"][name].as_f64().unwrap_or(1.0) as f32;
            let long = if long == 1.0 { row } else { add(&full(scaled(long), false)) };
            list.insert((*name).into(), json!({"row": row, "hush": row, "long": long, "guide": 1.0, "opens": []}));
            seen.push((*name).into());
        }
        voices[v]["styles"] = Json::Object(list);
    }
    if let Some(s) = keep.iter().flatten().find(|s| !seen.contains(s)) {
        bail!("no voice has a style named {s:?}");
    }
    o.table("cond.style", &[count, width], &rows);

    // the prosody model's sampling time: t = k / 8 covers 1, 2, 4 and 8 steps
    let (t0, t0b, t2, t2b) = (am.t("prosody.t_emb.0.weight", &[c, 64])?, am.t("prosody.t_emb.0.bias", &[c])?, am.t("prosody.t_emb.2.weight", &[c, c])?, am.t("prosody.t_emb.2.bias", &[c])?);
    let mut rows = vec![];
    for k in 0..8 {
        let a: Vec<f64> = (0..32).map(|i| k as f64 / 8.0 * 1000.0 * (-(1000f64.ln()) * i as f64 / 32.0).exp()).collect();
        let x: Vec<f32> = a.iter().map(|a| a.sin() as f32).chain(a.iter().map(|a| a.cos() as f32)).collect();
        let mut h = affine(&t0, &x, Some(&t0b));
        silu(&mut h);
        let e = affine(&t2, &h, Some(&t2b));
        rows.extend(ada[12..18].iter().flat_map(|(a, _)| affine(a, &e, None)));
    }
    o.table("cond.time", &[8, 6 * 512], &rows);

    // ---- acoustic model
    let get: Get = &|n, s| am.t(n, s);
    o.table("enc.emb", &[384, c], &get("encoder.emb.weight", &[384, c])?);
    for i in 0..6 {
        let (f, t) = (format!("encoder.blocks.{i}"), format!("enc.{i}"));
        lin(&mut o, get, &format!("{f}.att.qkv"), &format!("{t}.qkv"), 3 * c, c, pa)?;
        lin(&mut o, get, &format!("{f}.att.out"), &format!("{t}.out"), c, c, pa)?;
        o.plain(&format!("{t}.dw"), &[5, c], &transpose(&get(&format!("{f}.dw.weight"), &[c, 1, 5])?, c, 5));
        o.plain(&format!("{t}.dw.bias"), &[c], &get(&format!("{f}.dw.bias"), &[c])?);
        lin(&mut o, get, &format!("{f}.ff1"), &format!("{t}.ff1"), 1152, c, pa)?;
        lin(&mut o, get, &format!("{f}.ff2"), &format!("{t}.ff2"), c, 1152, pa)?;
    }
    norm(&mut o, get, "encoder.norm", "enc.norm", c)?;
    let f32p = Precision::F32; // layers of a few numbers
    lin(&mut o, get, "prosody.inp", "pros.inp", 256, 387, pa)?;
    for i in 0..6 {
        convnext(&mut o, get, &format!("prosody.blocks.{i}"), &format!("pros.{i}"), 256, 3, 5, pa)?;
    }
    lin(&mut o, get, "prosody.out", "pros.out", 3, 256, f32p)?;
    for n in ["pitch", "energy"] {
        o.linear(&format!("dec.{n}"), &get(&format!("decoder.{n}.weight"), &[c, 1, 3])?, Some(get(&format!("decoder.{n}.bias"), &[c])?), c, 3, f32p);
    }
    lin(&mut o, get, "decoder.inp", "dec.inp", 512, c, pa)?;
    lin(&mut o, get, "decoder.pos", "dec.pos", 512, 3, f32p)?;
    lin(&mut o, get, "decoder.f0_in", "dec.f0", 512, 2, f32p)?;
    for i in 0..10 {
        convnext(&mut o, get, &format!("decoder.blocks.{i}"), &format!("dec.{i}"), 512, 3, 7, pa)?;
    }
    norm(&mut o, get, "decoder.norm", "dec.norm", 512)?;
    lin(&mut o, get, "decoder.out", "dec.out", 100, 512, if pa == f32p { pa } else { Precision::Q8 })?;
    lin(&mut o, get, "pitch_curve.inp", "curve.inp", 192, c, pa)?;
    lin(&mut o, get, "pitch_curve.pos", "curve.pos", 192, 3, f32p)?;
    for i in 0..3 {
        convnext(&mut o, get, &format!("pitch_curve.blocks.{i}"), &format!("curve.{i}"), 192, 3, 7, pa)?;
    }
    norm(&mut o, get, "pitch_curve.norm", "curve.norm", 192)?;
    lin(&mut o, get, "pitch_curve.out", "curve.out", 2, 192, f32p)?;

    // ---- vocoder
    let get: Get = &|n, s| voc_file.tensor(&["G", n], s);
    // a convolution over 7 frames of 102 numbers is a matrix on the 714 numbers as they lie in memory, frame after frame
    let (w, mut flat) = (get("embed.weight", &[512, 102, 7])?, vec![0.0; 512 * 714]);
    for (k, x) in w.iter().enumerate() {
        let (out, m, t) = (k / 714, k % 714 / 7, k % 7);
        flat[out * 714 + t * 102 + m] = *x;
    }
    o.linear("voc.embed", &flat, Some(get("embed.bias", &[512])?), 512, 714, pv);
    norm(&mut o, get, "norm0", "voc.norm0", 512)?;
    for (from, to, n, d) in [("blocks", "a", 3, 512), ("up_blocks", "b", 4, 384), ("up2_blocks", "c", 3, 256)] {
        for i in 0..n {
            convnext(&mut o, get, &format!("{from}.{i}"), &format!("voc.{to}{i}"), d, 3, 7, pv)?;
            norm(&mut o, get, &format!("{from}.{i}.norm"), &format!("voc.{to}{i}"), d)?;
        }
    }
    for (from, to, i, d) in [("up", "voc.up", 512, 384), ("up2", "voc.up2", 384, 256)] {
        // transposed convolution, kernel 4, stride 2: an even frame is W3 x[t-1] + W1 x[t], an odd one W2 x[t] + W0 x[t+1]
        let (w, b) = (get(&format!("{from}.weight"), &[i, d, 4])?, get(&format!("{from}.bias"), &[d])?);
        for (name, k0, k1) in [("even", 3, 1), ("odd", 2, 0)] {
            let m: Vec<f32> = (0..d * 2 * i).map(|k| w[(k % i) * d * 4 + k / (2 * i) * 4 + if k % (2 * i) < i { k0 } else { k1 }]).collect();
            o.linear(&format!("{to}.{name}"), &m, Some(b.clone()), d, 2 * i, pv);
        }
        norm(&mut o, get, &format!("{from}_norm"), &format!("{to}.norm"), d)?;
    }
    norm(&mut o, get, "norm", "voc.norm", 256)?;
    lin(&mut o, get, "head", "voc.head", 1226, 256, if pv == f32p { pv } else { Precision::Q8 })?;

    let name = |p| format!("{p:?}").to_lowercase();
    let meta = json!({
        "architecture": "tiny-tts-baked", "sample_rate": 24000, "symbols": symbols, "langs": LANGS, "voices": voices, "zero_style": zero,
        "mel_mean": am_file.number(&["config", "mel_mean"])?, "mel_std": am_file.number(&["config", "mel_std"])?, "energy_sd": meta["en_sd"],
        "lead": am_file.number(&["config", "lead"])? as u64, "whisper": am_file.number(&["config", "whisper"])? as u64,
        "parameters": o.parameters, "precision": {"acoustic": name(pa), "vocoder": name(pv)},
        "source": {"model": SOURCE, "license": "Apache-2.0", "revision": opt.revision.as_deref().unwrap_or(REVISION), "am_sha256": am_sha, "voc_sha256": voc_sha},
    });
    o.w.save(&opt.output, meta).with_context(|| format!("cannot write {}", opt.output.display()))
}
