//! Every line of a fixture read as the reference phonemizer reads it. `NUSATTS_LINES` names a larger fixture (tools/make_phoneme_fixture.py).
//! Left out: lines with an English word that the table lacks, which the reference reads with espeak and this crate by learned rules.
use nusatts_phonemizer::tag::{mixed, Tag};
use nusatts_phonemizer::{analyse, english, phonemize, Lang};

#[test]
fn writes_out_short_forms_of_chats() {
    assert_eq!(phonemize("xde masa nk makan, sbb bnyk kerja", Lang::Ms), phonemize("tak ada masa nak makan, sebab banyak kerja", Lang::Ms));
}

#[test]
fn reads_as_the_reference() {
    let more = std::env::var("NUSATTS_LINES").ok().map(|p| std::fs::read_to_string(p).unwrap());
    let text = more.as_deref().unwrap_or(include_str!("lines.tsv"));
    let (mut n, mut bad, mut skipped) = (0, 0, 0);
    for l in text.lines() {
        let [lang, line, want] = l.split('\t').collect::<Vec<_>>()[..] else { panic!("bad line {l}") };
        let lang: Lang = lang.parse().unwrap();
        let guessed = analyse(line, lang).iter().any(|t| {
            let w = t.word.to_lowercase();
            match t.tag {
                Tag::En => !english::known(&w),
                Tag::Mix => !english::known(&mixed(w.trim_matches('\'')).unwrap().1),
                _ => false,
            }
        });
        // the reference does not know the short forms of chats
        let chat = |w: &str| include_str!("../data/ms-chat.txt").lines().any(|l| l.split('\t').next() == Some(w.to_lowercase().trim_end_matches([',', '.', '!', '?'])));
        if guessed || (lang == Lang::Ms && line.split_whitespace().any(chat)) {
            skipped += 1;
            continue;
        }
        // the model has no symbols for these, and they are dropped later
        let got = phonemize(line, lang).replace([';', '(', ')', '\''], "");
        n += 1;
        if got != want {
            bad += 1;
            if bad <= 40 {
                println!("{line}\n  want {want}\n  got  {got}");
                let d: Vec<_> = analyse(line, lang).into_iter().map(|t| format!("{}/{:?}", t.word, t.tag)).collect();
                println!("  {}", d.join(" "));
            }
        }
    }
    println!("{bad} of {n} lines differ, {skipped} left out");
    assert!(bad == 0 && n > 5 * skipped);
}
