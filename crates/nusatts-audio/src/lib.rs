//! Waveform helpers: 16-bit PCM, WAV headers and the level of a clip.

pub const SAMPLE_RATE: u32 = 24_000;
const PEAK: f32 = 0.98;

pub fn pcm16(wav: &[f32]) -> Vec<u8> {
    wav.iter().flat_map(|x| ((x.clamp(-1.0, 1.0) * 32767.0).round() as i16).to_le_bytes()).collect()
}

/// A WAV header for mono 16-bit audio. `samples: None` writes the largest size, as is usual for a stream whose length is not known yet.
pub fn wav_header(samples: Option<usize>) -> [u8; 44] {
    let data = samples.map_or(u32::MAX - 36, |n| (n * 2).min((u32::MAX - 36) as usize) as u32);
    let mut h = [0u8; 44];
    h[..4].copy_from_slice(b"RIFF");
    h[4..8].copy_from_slice(&(data + 36).to_le_bytes());
    h[8..16].copy_from_slice(b"WAVEfmt ");
    h[16..20].copy_from_slice(&16u32.to_le_bytes());
    h[20..22].copy_from_slice(&1u16.to_le_bytes());
    h[22..24].copy_from_slice(&1u16.to_le_bytes());
    h[24..28].copy_from_slice(&SAMPLE_RATE.to_le_bytes());
    h[28..32].copy_from_slice(&(SAMPLE_RATE * 2).to_le_bytes());
    h[32..34].copy_from_slice(&2u16.to_le_bytes());
    h[34..36].copy_from_slice(&16u16.to_le_bytes());
    h[36..40].copy_from_slice(b"data");
    h[40..].copy_from_slice(&data.to_le_bytes());
    h
}

pub fn wav_bytes(wav: &[f32]) -> Vec<u8> {
    let mut out = wav_header(Some(wav.len())).to_vec();
    out.extend(pcm16(wav));
    out
}

/// Turns a whole clip down when its loudest sample is over full scale; any other clip stays as it is.
pub fn level(wav: &mut [f32]) {
    let top = wav.iter().fold(0f32, |a, x| a.max(x.abs()));
    if top > PEAK {
        wav.iter_mut().for_each(|x| *x *= PEAK / top);
    }
}

/// The same for a stream: from the first block that goes over full scale on, the rest is turned down too.
pub struct Gain(f32);

impl Default for Gain {
    fn default() -> Self {
        Self(1.0)
    }
}

impl Gain {
    pub fn apply(&mut self, wav: &mut [f32]) {
        let top = wav.iter().fold(0f32, |a, x| a.max(x.abs()));
        let old = self.0;
        if top * old > PEAK {
            self.0 = PEAK / top;
        } else if old == 1.0 {
            return;
        }
        for (i, x) in wav.iter_mut().enumerate() {
            // over the first 10 ms, so that the step is not heard
            let k = ((i + 1) as f32 / 240.0).min(1.0);
            *x = (*x * (old + (self.0 - old) * k)).clamp(-PEAK, PEAK);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn header_and_levels() {
        let b = wav_bytes(&[0.0, 1.0, -2.0]);
        assert_eq!(b.len(), 50);
        assert_eq!(u32::from_le_bytes(b[40..44].try_into().unwrap()), 6);
        assert_eq!(i16::from_le_bytes(b[46..48].try_into().unwrap()), 32767);
        let mut g = Gain::default();
        let mut a = vec![0.5; 10];
        g.apply(&mut a);
        assert_eq!(a, vec![0.5; 10]);
        let mut a = vec![2.0; 1000];
        g.apply(&mut a);
        assert!(a.iter().all(|x| *x <= PEAK));
    }
}
