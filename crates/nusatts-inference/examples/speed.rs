use nusatts_core::Container;
use nusatts_inference::{acoustic::*, layers::Scratch, stream::Sentence, vocoder::Vocoder};
use std::time::Instant;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let t = Instant::now();
    let m = Container::open(&a[1]).unwrap();
    let (am, voc, mut s) = (Acoustic::load(&m).unwrap(), Vocoder::load(&m).unwrap(), Scratch::default());
    println!("load {:?}", t.elapsed());
    let g = Container::open(&a[2]).unwrap();
    let get = |n: &str| g.floats(n).unwrap().1;
    let c = am.cond(0, 0, 1);
    let ph: Vec<u32> = get("ph").iter().map(|x| *x as u32).collect();
    for _ in 0..3 {
        let t = Instant::now();
        let h = am.encode(&ph, &c, &mut s);
        let t1 = t.elapsed();
        let p = am.prosody(&h, &c, get("noise"), 8, None, &mut s);
        let t2 = t.elapsed();
        let dur = Acoustic::durations(&get("p"), 1.0);
        let fr = am.frames(&h, &p, &dur, &c, Melody { f0_mu: 5.5, f0_sd: 0.27, shift: 0.0, scale: 1.0, hush: false }, &mut s);
        let t3 = t.elapsed();
        let (mut x, mut mel) = (vec![], vec![]);
        am.decoder_input(&fr, 0, fr.len(), &mut x, &mut s);
        for (i, d) in am.dec.iter().enumerate() { nusatts_inference::layers::whole(d, &mut x, c.dec(i), &mut s); }
        am.mel(&mut x, &mut mel, &mut s);
        let t4 = t.elapsed();
        let mut n = 0;
        let mut st = nusatts_inference::vocoder::VocoderStream::new(&voc, &fr.f0);
        let mut w = vec![];
        st.push(&voc, &mel, &fr.f0, true, &mut w, &mut s);
        n += w.len();
        let t5 = t.elapsed();
        println!("enc {t1:?} pros {:?} frames {:?} dec {:?} voc {:?} audio {:.2}s RTF {:.3}", t2 - t1, t3 - t2, t4 - t3, t5 - t4, n as f32 / 24000.0, t5.as_secs_f32() / (n as f32 / 24000.0));
        let t = Instant::now();
        let mut f = None;
        Sentence { am: &am, voc: &voc, cond: &c, frames: &fr, grain: None }.run(0.16, 0.32, &mut s, &mut |_| { f.get_or_insert(t.elapsed()); true });
        println!("  stream {:?} first {:?}", t.elapsed(), f);
    }
}
