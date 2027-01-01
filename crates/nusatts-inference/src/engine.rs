//! Text to speech: one [`Engine`] holds the weights and is shared by all threads; each thread brings its own [`Scratch`].
use crate::acoustic::{Acoustic, Cond, Melody, Plain};
use crate::layers::Scratch;
use crate::rng::Rng;
use crate::stream::Sentence;
use crate::variety::{grain, is_breath, Teller};
use crate::vocoder::{Vocoder, SR};
use anyhow::{ensure, Context, Result};
use nusatts_audio::{level, Gain};
use nusatts_core::Container;
use nusatts_phonemizer::{first_sentence, pieces, spoken_in, symbols, user_marks, Lang};
use serde::Deserialize;
use std::collections::{BTreeMap, HashMap};
use std::path::Path;

/// Words in a sentence before it is cut at a comma or between words.
const LONGEST: usize = 40;
/// Symbols the networks get at a time: the attention's memory grows with the square of it.
const MOST_SYMBOLS: usize = 600;
/// Silence (s) between sentences at `pause` 1, as in the recordings: after a comma, and after anything else.
const PAUSES: (f32, f32) = (0.033, 0.066);
/// Other names of styles.
const ALIASES: [(&str, &str); 19] = [
    ("happiness", "happy"), ("gembira", "happy"), ("anger", "angry"), ("marah", "angry"), ("excitement", "excited"), ("teruja", "excited"), ("sorrow", "sad"), ("sedih", "sad"), ("fear", "afraid"), ("scared", "afraid"),
    ("fearful", "afraid"), ("takut", "afraid"), ("surprise", "surprised"), ("terkejut", "surprised"), ("whispering", "whisper"), ("whispers", "whisper"), ("berbisik", "whisper"), ("annoyed", "slightly annoyed, sighing"), ("tired", "exhausted, weak voice"),
];

#[derive(Deserialize)]
pub(crate) struct Style {
    /// Row of the table of conditions.
    pub row: usize,
    /// The row for what follows a whispered sentence.
    hush: usize,
    /// The row in a text of several sentences.
    long: Option<usize>,
    /// How far the melody is pushed away from plain speech.
    guide: f32,
    /// By what the push is multiplied in a text of several sentences.
    #[serde(default = "one")]
    long_guide: f32,
    /// Sounds the voice opens with in this style.
    opens: Vec<String>,
}

fn one() -> f32 {
    1.0
}

#[derive(Deserialize)]
pub(crate) struct Voice {
    pub row: usize,
    pub f0_mu: f32,
    pub f0_sd: f32,
    pub styles: BTreeMap<String, Style>,
}

#[derive(Deserialize)]
pub(crate) struct Meta {
    architecture: String,
    symbols: Vec<String>,
    langs: Vec<String>,
    voices: BTreeMap<String, Voice>,
    zero_style: usize,
    energy_sd: f32,
    lead: u32,
    whisper: u32,
}

pub struct Engine {
    pub(crate) am: Acoustic,
    pub(crate) voc: Vocoder,
    pub(crate) meta: Meta,
    ids: HashMap<String, u32>,
    burst: u32,
    breath: Vec<bool>,
    /// What the converter wrote about the model: source, revision, precision, number of parameters.
    pub about: serde_json::Value,
}

/// What to say and how.
#[derive(Clone, Debug)]
pub struct Request {
    pub text: String,
    pub lang: Lang,
    pub voice: String,
    /// None: plain speech.
    pub style: Option<String>,
    /// 0.5 to 2.
    pub speed: f32,
    /// Semitones, -6 to 6.
    pub pitch: f32,
    /// The silence between sentences, times that of the recordings. 0 to 20.
    pub pause: f32,
    /// The rhythm and melody are sampled: the same seed gives the same audio.
    pub seed: u64,
}

impl Default for Request {
    fn default() -> Self {
        Self { text: String::new(), lang: Lang::Ms, voice: "malay_female".into(), style: None, speed: 1.0, pitch: 0.0, pause: 1.0, seed: 7 }
    }
}

pub(crate) struct Part {
    pub symbols: Vec<u32>,
    /// Samples of silence after it.
    pause: usize,
    /// It follows a whispered sentence of the text, so it is whispered too.
    hush: bool,
    /// The model's row of its language: an English sentence in a Malay text is spoken as Malaysian English.
    pub lang: usize,
}

/// What one sentence hands on to the next in a text that is spoken while it is still being written.
#[derive(Default)]
pub struct Turn {
    /// Sentences spoken.
    said: usize,
    hush: bool,
    teller: Option<Teller>,
    gain: Gain,
    /// Samples of silence before the next sentence.
    gap: usize,
    /// More sentences are known to follow the first.
    more: bool,
}

impl Turn {
    /// A turn of several sentences that are all known already: spoken one by one, they sound as the whole text would.
    pub fn of_many() -> Self {
        Self { more: true, ..Self::default() }
    }
}

/// A request that was checked and turned into symbols, ready to be spoken.
pub struct Spoken<'a> {
    engine: &'a Engine,
    pub(crate) voice: &'a Voice,
    pub(crate) style: &'a Style,
    pub(crate) parts: Vec<Part>,
    /// The silence after the last part, if more should follow.
    gap: usize,
    request: Request,
}

impl Engine {
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        Self::from_container(Container::open(path)?)
    }

    pub fn from_container(c: Container) -> Result<Self> {
        let meta: Meta = serde_json::from_value(c.meta.clone()).context("the model's header lacks something this version needs: convert the model again")?;
        ensure!(meta.architecture == "tiny-tts-baked", "unsupported architecture {:?}", meta.architecture);
        let (am, voc) = (Acoustic::load(&c)?, Vocoder::load(&c)?);
        let (voices, langs, styles) = am.rows();
        let fits = |s: &Style| s.row.max(s.hush).max(s.long.unwrap_or(0)) < styles;
        ensure!(
            meta.symbols.len() <= am.symbols() && meta.langs.len() == langs && meta.zero_style < styles && (meta.lead.max(meta.whisper) as usize) < am.symbols()
                && meta.voices.values().all(|v| v.row < voices && v.styles.contains_key("plain") && v.styles.values().all(fits)),
            "the model's header does not fit its tensors"
        );
        let ids: HashMap<String, u32> = meta.symbols.iter().enumerate().map(|(i, s)| (s.clone(), i as u32)).collect();
        let mut about = c.meta;
        for k in ["symbols", "voices", "langs", "zero_style", "lead", "whisper", "energy_sd", "mel_mean", "mel_std"] {
            about.as_object_mut().context("bad header")?.remove(k);
        }
        Ok(Self { am, voc, burst: *ids.get("<burst>").context("no <burst> symbol")?, breath: meta.symbols.iter().map(|s| is_breath(s)).collect(), ids, meta, about })
    }

    pub fn voices(&self) -> impl Iterator<Item = &str> {
        self.meta.voices.keys().map(String::as_str)
    }

    pub fn languages(&self) -> &[String] {
        &self.meta.langs
    }

    pub fn styles(&self, voice: &str) -> Vec<&str> {
        self.meta.voices.get(voice).map_or(vec![], |v| v.styles.keys().map(String::as_str).collect())
    }

    /// The vocal sounds that can be written in a text, as `[laugh]`.
    pub fn sounds(&self) -> Vec<&str> {
        self.meta.symbols.iter().filter_map(|s| s.strip_prefix('<')?.strip_suffix('>')).filter(|s| !matches!(*s, "burst" | "em" | "pad")).collect()
    }

    /// Checks a request and prepares it. The error is a sentence for whoever asked.
    pub fn prepare(&self, r: &Request) -> Result<Spoken<'_>, String> {
        self.prepare_next(r, &Turn::default())
    }

    /// The same for the next sentence or sentences of a turn.
    pub fn prepare_next(&self, r: &Request, turn: &Turn) -> Result<Spoken<'_>, String> {
        let voice = self.meta.voices.get(&r.voice).ok_or_else(|| format!("unknown voice {:?}: {}", r.voice, self.voices().collect::<Vec<_>>().join(", ")))?;
        let row = |lang: Lang| self.meta.langs.iter().position(|l| l == lang.name()).ok_or_else(|| format!("this model does not speak {}", lang.name()));
        row(r.lang)?;
        let name = r.style.as_deref().unwrap_or("plain").split_whitespace().collect::<Vec<_>>().join(" ").to_lowercase();
        let name = ALIASES.iter().find(|(a, _)| *a == name).map_or(name.as_str(), |(_, b)| b);
        let name = if matches!(name, "" | "neutral" | "calm" | "normal" | "biasa") { "plain" } else { name };
        let style = voice.styles.get(name).ok_or_else(|| format!("{} has no style {name:?} in this model file: {}", r.voice, self.styles(&r.voice).join("; ")))?;
        for (what, x, lo, hi) in [("speed", r.speed, 0.5, 2.0), ("pitch", r.pitch, -6.0, 6.0), ("pause", r.pause, 0.0, 20.0)] {
            if !(lo..=hi).contains(&x) {
                return Err(format!("{what} must lie between {lo} and {hi}"));
            }
        }
        let mut text = user_marks(&r.text);
        // the sounds the voice opens this style with, unless one is written in the text
        let has: Vec<&str> = text.split(['<', '>']).skip(1).step_by(2).filter(|m| !matches!(*m, "em" | "hushed_whisper")).collect();
        let open: String = style.opens.iter().filter(|m| if *m == "hushed_whisper" { !text.contains("<hushed_whisper>") } else { has.is_empty() }).map(|m| format!("<{m}> ")).collect();
        if turn.said == 0 {
            text.insert_str(0, &open);
        }
        let marked = pieces(&text, LONGEST);
        let (mut parts, mut hush) = (vec![], turn.hush);
        for p in &marked {
            let lang = spoken_in(p, r.lang);
            let ids: Vec<u32> = symbols(p, lang, |m| self.ids.contains_key(m)).iter().filter_map(|s| self.ids.get(s).copied()).collect();
            let lang = row(lang)?;
            let mut rest = &ids[..];
            let pause = if p.ends_with(',') { PAUSES.0 } else { PAUSES.1 };
            while !rest.is_empty() {
                // the lead is the space between words: a cut between two words loses nothing
                let cut = if rest.len() > MOST_SYMBOLS { rest[1..MOST_SYMBOLS].iter().rposition(|s| *s == self.meta.lead).map_or(MOST_SYMBOLS, |i| i + 1) } else { rest.len() };
                let mut symbols = vec![self.meta.lead];
                symbols.extend_from_slice(&rest[..cut]);
                rest = &rest[cut..];
                parts.push(Part { symbols, pause: (pause * r.pause * SR) as usize, hush, lang });
            }
            hush |= ids.contains(&self.meta.whisper);
        }
        if !parts.iter().flat_map(|p| &p.symbols).any(|s| *s == self.burst || self.meta.symbols[*s as usize].chars().all(char::is_alphabetic)) {
            return Err("the text has nothing that can be spoken".into());
        }
        let gap = parts.last_mut().map_or(0, |p| std::mem::take(&mut p.pause));
        Ok(Spoken { engine: self, voice, style, parts, gap, request: r.clone() })
    }

    /// Where the first sentence of a text that is still being written ends; None while that is not certain.
    pub fn first_sentence(text: &str) -> Option<usize> {
        first_sentence(text, LONGEST)
    }

    /// The whole waveform, turned down where it would go over full scale.
    pub fn synthesize(&self, r: &Request, s: &mut Scratch) -> Result<Vec<f32>, String> {
        Ok(self.prepare(r)?.whole(s, || true).unwrap_or_default())
    }
}

impl Spoken<'_> {
    /// The whole waveform. None: `go_on` said no between two blocks.
    pub fn whole(&self, s: &mut Scratch, go_on: impl Fn() -> bool) -> Option<Vec<f32>> {
        let mut out = vec![];
        self.run(1.0, 1.0, &mut Turn::default(), s, &mut |w| {
            out.append(w);
            go_on()
        })
        .then(|| {
            level(&mut out);
            out
        })
    }

    /// The same audio block by block, each as soon as it is ready. `first`, `block`: seconds in the first block and in later ones. `sink`
    /// returns whether to go on.
    pub fn stream(&self, first: f32, block: f32, s: &mut Scratch, sink: impl FnMut(&[f32]) -> bool) -> bool {
        self.stream_next(first, block, &mut Turn::default(), s, sink)
    }

    /// The same for what [`Engine::prepare_next`] made with this `turn`. A turn that was broken off is of no further use.
    pub fn stream_next(&self, first: f32, block: f32, turn: &mut Turn, s: &mut Scratch, mut sink: impl FnMut(&[f32]) -> bool) -> bool {
        let gap = std::mem::replace(&mut turn.gap, self.gap);
        if gap > 0 && !sink(&vec![0.0; gap]) {
            return false;
        }
        let mut gain = std::mem::take(&mut turn.gain);
        let all = self.run(first, block, turn, s, &mut |w| {
            gain.apply(w);
            sink(w)
        });
        turn.gain = gain;
        all
    }

    fn run(&self, first: f32, block: f32, turn: &mut Turn, s: &mut Scratch, sink: &mut dyn FnMut(&mut Vec<f32>) -> bool) -> bool {
        let (e, v, r) = (self.engine, self.voice, &self.request);
        // the first sentence of a turn counts as alone, unless it is known that more will follow
        let alone = self.parts.len() < 2 && turn.said == 0 && !turn.more;
        // a sentence alone is sampled close to the mean; sentences of a longer text are sampled freely, and told apart by the Teller
        let (steps, temperature, draws) = if alone { (4, 0.667, 1) } else { (8, 1.0, 4) };
        let guide = self.style.guide * if alone { 1.0 } else { self.style.long_guide };
        let row = if alone { self.style.row } else { self.style.long.unwrap_or(self.style.row) };
        // for each language that the sentences are in
        let conds: Vec<_> = (0..e.meta.langs.len())
            .map(|lang| {
                let of = |row| e.am.cond(v.row, lang, row);
                self.parts.iter().any(|p| p.lang == lang).then(|| ([row, self.style.hush].map(of), (guide != 1.0).then(|| of(e.meta.zero_style))))
            })
            .collect();
        let mut teller = turn.teller.take().unwrap_or_else(|| Teller::new(&e.meta.symbols, v.f0_sd, e.meta.energy_sd));
        for (k, part) in self.parts.iter().enumerate() {
            let mut rng = Rng::new(r.seed.wrapping_add((turn.said + k) as u64));
            let (c, zero) = conds[part.lang].as_ref().expect("made for every sentence's language");
            let (ph, c) = (&part.symbols, &c[part.hush as usize]);
            let melody = Melody { f0_mu: v.f0_mu, f0_sd: v.f0_sd, shift: r.pitch * std::f32::consts::LN_2 / 12.0 / v.f0_sd, scale: 1.0, hush: part.hush || ph.contains(&e.meta.whisper) };
            let (h, p, dur) = self.rhythm(ph, c, zero.as_ref(), guide, steps, temperature, teller.draws(draws), &mut teller, &mut rng, s);
            let frames = e.am.frames(&h, &p, &dur, c, melody, s);
            let breath: Vec<bool> = ph.iter().map(|i| e.breath.get(*i as usize).copied().unwrap_or(false)).collect();
            let grain = breath.contains(&true).then(|| grain(&breath, &dur, &frames.f0, &mut rng, &e.voc)).flatten();
            let sentence = Sentence { am: &e.am, voc: &e.voc, cond: c, frames: &frames, grain };
            if !sentence.run(if k == 0 { first } else { block }, block, s, sink) || (part.pause > 0 && !sink(&mut vec![0.0; part.pause])) {
                return false;
            }
            turn.hush |= ph.contains(&e.meta.whisper);
        }
        turn.said += self.parts.len();
        turn.teller = Some(teller);
        true
    }

    /// Phoneme states, prosody and durations of a sentence.
    #[allow(clippy::too_many_arguments)]
    fn rhythm(&self, ph: &[u32], c: &Cond, zero: Option<&Cond>, guide: f32, steps: usize, temperature: f32, draws: usize, teller: &mut Teller, rng: &mut Rng, s: &mut Scratch) -> (Vec<f32>, Vec<f32>, Vec<u32>) {
        let e = self.engine;
        let h = e.am.encode(ph, c, s);
        // a vocal sound keeps its own melody: no push at its two symbols
        let sound = |i: usize| ph[i] == e.burst || (i > 0 && ph[i - 1] == e.burst);
        let w: Vec<f32> = (0..ph.len()).map(|i| if sound(i) { 1.0 } else { guide }).collect();
        let plain = zero.map(|c0| (e.am.encode(ph, c0, s), c0));
        let plain = plain.as_ref().map(|(h0, c0)| Plain { states: h0, cond: c0, guide: &w });
        let mut all: Vec<(Vec<f32>, Vec<u32>)> = (0..draws)
            .map(|_| {
                let p = e.am.prosody(&h, c, Acoustic::noise(ph.len(), temperature, rng), steps, plain.as_ref(), s);
                let dur = Acoustic::durations(&p, self.request.speed);
                (p, dur)
            })
            .collect();
        let k = teller.choose(ph, &all);
        let (p, dur) = all.swap_remove(k);
        (h, p, dur)
    }
}
