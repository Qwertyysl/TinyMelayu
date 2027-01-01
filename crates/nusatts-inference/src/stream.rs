//! One sentence, from what the acoustic model decided to sound, in blocks. The mel decoder and the vocoder are convolutions and most of the
//! work; each keeps the last frames it has read, so the blocks joined are the waveform of a single pass, bit for bit close.
use crate::acoustic::{Acoustic, Cond, Frames, MELS};
use crate::layers::{BlockStream, Scratch};
use crate::vocoder::{Vocoder, VocoderStream, HOP, SR};

pub struct Sentence<'a> {
    pub am: &'a Acoustic,
    pub voc: &'a Vocoder,
    pub cond: &'a Cond,
    pub frames: &'a Frames,
    /// Added to the log-mel, `[frames, 100]` (the grain of a breath).
    pub grain: Option<Vec<f32>>,
}

impl Sentence<'_> {
    /// Speaks the sentence. `first`, `block`: seconds of audio in the first block and in later ones. `sink` gets each block and returns
    /// whether to go on. Returns false when it was told to stop.
    pub fn run(&self, first: f32, block: f32, s: &mut Scratch, sink: &mut dyn FnMut(&mut Vec<f32>) -> bool) -> bool {
        let total = self.frames.len();
        if total < 4 {
            return true; // under 40 ms: nothing a listener would hear
        }
        let size = |sec: f32| ((sec * SR / HOP as f32).ceil() as usize).max(1);
        let mut dec: Vec<BlockStream> = self.am.dec.iter().map(BlockStream::new).collect();
        let mut voc = VocoderStream::new(self.voc, &self.frames.f0);
        let (mut x, mut mel, mut wav) = (vec![], vec![], vec![]);
        let (mut a, mut n, mut mels) = (0, self.voc.delay(&self.am.dec) + size(first), 0);
        while a < total {
            let b = total.min(a + n);
            let last = b == total;
            self.am.decoder_input(self.frames, a, b, &mut x, s);
            for (i, (d, st)) in self.am.dec.iter().zip(&mut dec).enumerate() {
                st.push(d, &mut x, last, self.cond.dec(i), s);
            }
            self.am.mel(&mut x, &mut mel, s);
            let m = mel.len() / MELS;
            if let Some(g) = &self.grain {
                mel.iter_mut().zip(&g[mels * MELS..]).for_each(|(m, g)| *m += g);
            }
            wav.clear();
            voc.push(self.voc, &mel, &self.frames.f0[mels..mels + m], last, &mut wav, s);
            mels += m;
            if !wav.is_empty() && !sink(&mut wav) {
                return false;
            }
            (a, n) = (b, size(block));
        }
        true
    }
}
