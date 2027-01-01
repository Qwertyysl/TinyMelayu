//! What quantisation does to the networks' outputs. Two conversions of one model say the same sentences from the same noise; each network
//! of the tested one is given the reference's own input for what would make the two fall out of step (durations, prosody, pitch), so that
//! frames can be compared one by one. These are distances between numbers, not a judgement of how the speech sounds.
use crate::acoustic::{Acoustic, Melody, MELS, PROS};
use crate::engine::{Engine, Request};
use crate::layers::Scratch;
use crate::rng::Rng;
use crate::stream::Sentence;
use crate::variety::log_mel;

/// dB in one natural logarithm of an amplitude.
const DB: f64 = 8.685889638065037;

#[derive(Default)]
pub struct Difference {
    sentences: usize,
    /// Sum and count.
    phonemes_same: (f64, f64),
    phoneme_ms: (f64, f64),
    length: (f64, f64),
    pitch: (f64, f64),
    voicing: (f64, f64),
    mel: (f64, f64),
    wave: (f64, f64),
    vocoder: (f64, f64),
}

fn add(x: &mut (f64, f64), v: impl Iterator<Item = f64>) {
    for v in v {
        x.0 += v;
        x.1 += 1.0;
    }
}

impl Difference {
    pub fn add(&mut self, a: &Engine, b: &Engine, r: &Request, s: &mut Scratch) -> Result<(), String> {
        let (x, y) = (a.prepare(r)?, b.prepare(r)?);
        for (k, part) in x.parts.iter().enumerate() {
            let ph = &part.symbols;
            let noise = Acoustic::noise(ph.len(), 0.667, &mut Rng::new(r.seed + k as u64));
            let melody = Melody { f0_mu: x.voice.f0_mu, f0_sd: x.voice.f0_sd, shift: 0.0, scale: 1.0, hush: false };
            let mut side = |e: &Engine, row: (usize, usize)| {
                let c = e.am.cond(row.0, part.lang, row.1);
                let h = e.am.encode(ph, &c, s);
                let p = e.am.prosody(&h, &c, noise.clone(), 4, None, s);
                (c, h, p)
            };
            let (ca, ha, pa) = side(a, (x.voice.row, x.style.row));
            let (cb, hb, pb) = side(b, (y.voice.row, y.style.row));
            let (da, db) = (Acoustic::durations(&pa, 1.0), Acoustic::durations(&pb, 1.0));
            let ms = 256.0 / 24.0;
            add(&mut self.phonemes_same, da.iter().zip(&db).map(|(a, b)| (a == b) as u8 as f64));
            add(&mut self.phoneme_ms, da.iter().zip(&db).map(|(a, b)| a.abs_diff(*b) as f64 * ms));
            let total = |d: &[u32]| d.iter().sum::<u32>() as f64;
            add(&mut self.length, std::iter::once((total(&db) / total(&da) - 1.0).abs()));
            debug_assert_eq!(pa.len(), ph.len() * PROS);

            let fa = a.am.frames(&ha, &pa, &da, &ca, melody, s);
            let mut fb = b.am.frames(&hb, &pa, &da, &cb, melody, s);
            let pairs = || fa.f0.iter().zip(&fb.f0);
            add(&mut self.voicing, pairs().map(|(a, b)| ((*a > 1.0) != (*b > 1.0)) as u8 as f64));
            add(&mut self.pitch, pairs().filter(|(a, b)| **a > 1.0 && **b > 1.0).map(|(a, b)| (12.0 * (*b as f64 / *a as f64).log2()).powi(2)));

            fb.f0.clone_from(&fa.f0);
            fb.feat.clone_from(&fa.feat);
            let mut decode = |e: &Engine, c, f| {
                let mut x = vec![];
                e.am.decoder_input(f, 0, fa.len(), &mut x, s);
                for (i, d) in e.am.dec.iter().enumerate() {
                    crate::layers::whole(d, &mut x, crate::acoustic::Cond::dec(c, i), s);
                }
                let mut mel = vec![];
                e.am.mel(&mut x, &mut mel, s);
                mel
            };
            let (ma, mb) = (decode(a, &ca, &fa), decode(b, &cb, &fb));
            add(&mut self.mel, ma.iter().zip(&mb).map(|(a, b)| ((a - b) as f64 * DB).powi(2)));

            let mut speak = |am: &Engine, voc: &Engine, c, f| {
                let mut w = vec![];
                Sentence { am: &am.am, voc: &voc.voc, cond: c, frames: f, grain: None }.run(1e3, 1e3, s, &mut |x| {
                    w.append(x);
                    true
                });
                // a floor 60 dB under full scale: below it nobody hears a difference
                let mut m = log_mel(&w, &a.voc);
                m.iter_mut().for_each(|x| *x = x.max(0.1f32.ln()));
                m
            };
            let (wa, wv, wb) = (speak(a, a, &ca, &fa), speak(a, b, &ca, &fa), speak(b, b, &cb, &fb));
            for (sum, w) in [(&mut self.vocoder, &wv), (&mut self.wave, &wb)] {
                add(sum, wa.iter().zip(w).map(|(a, b)| ((a - b) as f64 * DB).powi(2)));
            }
            debug_assert_eq!(wa.len() % MELS, 0);
        }
        self.sentences += 1;
        Ok(())
    }

    pub fn report(&self) -> Vec<(&'static str, f64)> {
        let mean = |x: (f64, f64)| x.0 / x.1.max(1.0);
        vec![
            ("sentences", self.sentences as f64),
            ("phonemes_of_the_same_length_percent", 100.0 * mean(self.phonemes_same)),
            ("phoneme_length_mean_error_ms", mean(self.phoneme_ms)),
            ("sentence_length_mean_error_percent", 100.0 * mean(self.length)),
            ("pitch_rms_error_semitones", mean(self.pitch).sqrt()),
            ("frames_with_other_voicing_percent", 100.0 * mean(self.voicing)),
            ("decoder_log_mel_rms_error_db", mean(self.mel).sqrt()),
            ("vocoder_log_mel_rms_error_db", mean(self.vocoder).sqrt()),
            ("waveform_log_mel_rms_error_db", mean(self.wave).sqrt()),
        ]
    }
}
