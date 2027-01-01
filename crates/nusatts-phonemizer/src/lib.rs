//! Malay, Malaysian English and code-switched text -> IPA, with no espeak and no other native library.
//!
//! A port of the phonemizer the acoustic model was trained with (Tiny-TTS `g2p_ms.py`, Apache-2.0): numbers, money, time and short forms are
//! written out ([`normalize`]), each word is given a language ([`tag`]), Malay words are read by rule ([`malay`]) and English ones from a
//! table ([`english`]). What the model hears must be spelt as in its training data, so the rules follow the reference to the letter;
//! `tests/reference.rs` checks that on thousands of lines.
pub mod english;
mod lists;
pub mod malay;
pub mod marks;
pub mod normalize;
pub mod tag;

pub use marks::{first_sentence, pieces, symbols, user_marks};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Lang {
    /// Malay, English words in it included.
    Ms,
    /// Malaysian English (Manglish), Malay words in it included.
    EnMy,
}

impl Lang {
    /// The name the model's table of languages uses.
    pub fn name(self) -> &'static str {
        match self {
            Lang::Ms => "ms",
            Lang::EnMy => "en-my",
        }
    }
}

impl std::str::FromStr for Lang {
    type Err = String;
    /// `en` is spoken as Malaysian English: the model has no other English in a Malaysian voice.
    fn from_str(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().replace('_', "-").as_str() {
            "ms" | "ms-my" | "malay" | "bm" => Ok(Lang::Ms),
            "en" | "en-my" | "en-sg" | "english" | "manglish" => Ok(Lang::EnMy),
            _ => Err(format!("unknown language {s:?}: ms (Malay) or en-my (Malaysian English; en is the same)")),
        }
    }
}

/// A word with its language.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Token {
    pub word: String,
    pub tag: tag::Tag,
}

/// Curly quotes, dashes and white space as the other functions expect them.
pub fn clean(s: &str) -> String {
    let s = s.replace(['\u{2019}', '\u{2018}'], "'").replace('\u{2013}', "-").replace('\u{2014}', ", ");
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// The words of a text after [`normalize::normalize`], each with its language.
pub fn analyse(text: &str, lang: Lang) -> Vec<Token> {
    let t = normalize::normalize(text, lang);
    let words = tag::tokens(&t);
    let tags = tag::tag(&words, lang);
    words.into_iter().zip(tags).map(|(w, tag)| Token { word: w.to_string(), tag }).collect()
}

/// The language to speak a sentence in: Malaysian English for one that is all English although Malay was asked for, else what was asked for.
/// Numbers and marks decide nothing, and fewer than three English words are too few to tell.
pub fn spoken_in(sentence: &str, asked: Lang) -> Lang {
    let words: Vec<&str> = sentence.split_whitespace().filter(|w| !w.starts_with('<') && !w.contains(|c: char| c.is_ascii_digit())).collect();
    let tags = analyse(&clean(&words.join(" ")), asked);
    let count = |t| tags.iter().filter(|w| w.tag == t).count();
    if count(tag::Tag::En) >= 3 && count(tag::Tag::Ms) + count(tag::Tag::Mix) == 0 {
        return Lang::EnMy;
    }
    asked
}

/// Text -> IPA with stress marks and punctuation.
pub fn phonemize(text: &str, lang: Lang) -> String {
    use tag::Tag;
    let l = lists::lists();
    let mut out = String::new();
    for Token { word, tag } in analyse(&clean(text), lang) {
        let low = word.to_lowercase();
        match tag {
            Tag::Punct => {
                out.truncate(out.trim_end().len());
                out.push_str(&word);
            }
            Tag::Abc => out.push_str(&tag::spell(&word)),
            Tag::Hush => out.push_str("ʃː"),
            Tag::En => out.push_str(&english::read(&low)),
            Tag::Mix => match tag::mixed(low.trim_matches('\'')) {
                Some((pre, stem, suf)) => {
                    out.push_str(l.pre_read.get(pre.as_str()).copied().unwrap_or(""));
                    out.push_str(&english::read(&stem));
                    let parts: &[&str] = match suf.as_str() {
                        "kannya" => &["kan", "nya"],
                        "kanlah" => &["kan", "lah"],
                        "" => &[],
                        s => &[s],
                    };
                    parts.iter().for_each(|s| out.push_str(l.suf_read.get(s).copied().unwrap_or("")));
                }
                None => out.push_str(&english::read(&low)),
            },
            Tag::Ms => {
                let k = low.as_str();
                let name = word.chars().next().is_some_and(char::is_uppercase) && !l.malay.contains(k) && !l.fixed.contains_key(k) && !l.sure.contains_key(k);
                out.push_str(&malay::word(&word, name));
            }
        }
        out.push(' ');
    }
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}
