//! Every line of a fixture read as the reference phonemizer reads it. `NUSATTS_LINES` names a larger fixture (tools/make_phoneme_fixture.py).
//! Left out: lines with an English word that the table lacks, which the reference reads with espeak and this crate by learned rules.
use nusatts_phonemizer::tag::{mixed, Tag};
use nusatts_phonemizer::{analyse, english, malay, phonemize, Lang};

fn own_short(w: &str) -> bool {
    let list = include_str!("../data/ms-own.txt").split_once("@SHORT\n").unwrap().1;
    let w = w.to_lowercase();
    list.lines().any(|l| l.split('\t').next() == Some(w.trim_end_matches([',', '.', '!', '?'])))
}

#[test]
fn reads_malay_words_of_a_malay_line_as_malay() {
    for (line, want) in [
        ("Foto hospital itu popular.", "ˈfoto hosˈpital ˈitu poˈpular."),
        ("Videonya tentang teori", "viˈdeoɲə tənˈtaŋ teˈori"),
        ("xde masa nk makan", "ˈtaʔ ˈadə ˈmasə nˈaʔ ˈmakan"),
    ] {
        assert_eq!(phonemize(line, Lang::Ms).replace("tˈaʔ", "ˈtaʔ"), want);
    }
    // next to an English word, and in Malaysian English, they stay English
    assert!(phonemize("Esok ada final exam", Lang::Ms).contains("fˈaɪnəl"));
    assert!(phonemize("The hospital is near", Lang::EnMy).contains("hˈɑːspɪɾəl"));
}

#[test]
fn reads_as_the_reference() {
    let more = std::env::var("NUSATTS_LINES").ok().map(|p| std::fs::read_to_string(p).unwrap());
    let text = more.as_deref().unwrap_or(include_str!("lines.tsv"));
    let (mut n, mut bad, mut skipped, mut own) = (0, 0, 0, 0);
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
        // nor a word that we read otherwise on purpose
        let ours = lang == Lang::Ms && (line.split_whitespace().any(own_short) || analyse(line, lang).iter().any(|t| malay::own(&t.word).is_some()));
        if ours {
            own += 1;
            continue;
        }
        if guessed {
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
    println!("{bad} of {n} lines differ, {skipped} left out, {own} with words of our own");
    assert!(bad == 0 && n > 5 * skipped && n > 5 * own);
}
