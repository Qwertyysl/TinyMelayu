//! Which language each word of a line is in.
use crate::english::{listed, CMUDICT, COMMON, MORE};
use crate::lists::{has, lists, regex};
use crate::malay::{own, PREFIXES, SUFFIXES};
use crate::Lang;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tag {
    Ms,
    En,
    /// Said letter by letter.
    Abc,
    /// A Malay word that our own list reads.
    Own,
    /// An English word with Malay affixes: mengcancel, updatekan.
    Mix,
    /// Shh.
    Hush,
    Punct,
}

/// A tag, or a guess that the words around it may overturn.
#[derive(Clone, Copy, PartialEq)]
enum Guess {
    Sure(Tag),
    Maybe(Tag),
    Unknown,
}

regex!(token_re, r#"[A-Za-zÀ-ÿ'][A-Za-zÀ-ÿ'\-]*|[;:,.!?¡¿…"«»“”()]"#);
regex!(en_cues, r"(th|ph|wh|ck|ee|oo|ou|ea|tion|sion|ght|[qvxz]|c(?!h)|w$|[^aeiou]e$|y$|ly$|ing$|ed$)");
regex!(ms_cues, r"(^ng|^ny|ny|sy|kh|gh|kan$|nya$|lah$|kah$|an$|^meng|^meny|^mem|^men|^ber|^ter|^per|^peng|^di)");
regex!(malay_shape, r"^(?:(?:ng|ny|sy|kh|gh|[bcdfgkpt][lr]|[bcdfghjklmnprstvwyz])?[aeiou](?:ng|[bdfghjklmnprst])?)+$");

pub fn tokens(t: &str) -> Vec<&str> {
    token_re().find_iter(t).flatten().map(|m| m.as_str()).collect()
}

fn common(w: &str) -> bool {
    listed(w, COMMON)
}

/// British spelling -> the American one, where the English lists hold that (paediatrician, catalogue).
pub(crate) fn american(k: &str) -> String {
    if k.chars().count() > 5 {
        for (a, b) in [("ae", "e"), ("oe", "e"), ("our", "or"), ("yse", "yze"), ("isation", "ization"), ("ogue", "og")] {
            let r = k.replace(a, b);
            if r != k && listed(&r, COMMON | MORE | CMUDICT) {
                return r;
            }
        }
    }
    k.to_string()
}

/// A longer word made of a common English one: overdue, psychologist, thoughtless.
fn derived(k: &str) -> bool {
    let n = |s: &str| s.chars().count();
    ["over", "under", "non", "anti", "mis", "inter"].iter().any(|a| k.strip_prefix(a).is_some_and(|r| n(r) >= 3 && common(r) && !by_morph(r)))
        || [("ist", "y"), ("ists", "y"), ("ness", ""), ("less", ""), ("ful", ""), ("ship", ""), ("ment", ""), ("ments", ""), ("iness", "y")].iter().any(|(a, b)| k.strip_suffix(a).is_some_and(|r| n(r) >= 4 && common(&format!("{r}{b}"))))
}

/// Can be cut into Malay syllables.
fn malay_shaped(w: &str) -> bool {
    let s = w.replace("ngg", "ng");
    let odd = s.as_bytes().windows(2).any(|p| (p[0] == p[1] && !b"aiu".contains(&p[0])) || p == b"ou");
    has(malay_shape(), w) && !odd && !w.ends_with('y')
}

/// A word of a Manglish line that no English list holds and that can be cut into Malay syllables (makcik, ketupat), or a doubled one.
fn unlisted_malay(k: &str) -> bool {
    let parts: Vec<&str> = k.split('-').filter(|p| !p.is_empty()).collect();
    if parts.is_empty() || !parts.iter().all(|p| malay_shaped(p) && !lists().not_malay.contains(p)) {
        return false;
    }
    let c: Vec<bool> = parts.iter().map(|p| common(p)).collect();
    if let [a, b] = parts[..] {
        if !(c[0] && c[1]) && (a == b || (a.len() >= 4 && a.len().abs_diff(b.len()) <= 1 && a.as_bytes()[0] == b.as_bytes()[0])) {
            return true;
        }
    }
    !c.contains(&true) && !parts.iter().any(|p| listed(p, CMUDICT))
}

/// (prefix, English word, suffix) of an English word with Malay affixes: di-reschedule-kan, updatekan, bossnya.
pub fn mixed(k: &str) -> Option<(String, String, String)> {
    let l = lists();
    let is_ms = |w: &str| by_morph(w) || l.sure.get(w) == Some(&"ms");
    if k.contains('-') {
        let english = |w: &str| {
            w.chars().count() >= 2 && !is_ms(w) && (l.stems.contains(w) || listed(w, COMMON | CMUDICT) || !malay_shaped(w) || common(w.strip_suffix("ing").or(w.strip_suffix("ed")).unwrap_or(w)))
        };
        let mut parts: Vec<&str> = k.split('-').filter(|p| !p.is_empty()).collect();
        let pre = if parts.len() > 1 && l.pre_read.contains_key(parts[0]) { parts.remove(0) } else { "" };
        let suf = if parts.len() > 1 && l.suf_read.contains_key(parts[parts.len() - 1]) { parts.pop().unwrap_or("") } else { "" };
        return (!(pre.is_empty() && suf.is_empty()) && parts.iter().all(|p| english(p))).then(|| (pre.into(), parts.join("-"), suf.into()));
    }
    let english = |w: &str| w.chars().count() >= 4 && !is_ms(w) && (l.stems.contains(w) || l.not_malay.contains(w) || (common(w) && !malay_shaped(w)));
    for pre in ["", "memper", "diper", "meng", "mem", "men", "ber", "ter", "nge", "me", "di"] {
        for suf in ["", "kannya", "kanlah", "kan", "nya", "lah", "kah"] {
            if let Some(w) = k.strip_prefix(pre).and_then(|r| r.strip_suffix(suf)).filter(|w| !(pre.is_empty() && suf.is_empty()) && english(w)) {
                return Some((pre.into(), w.into(), suf.into()));
            }
        }
    }
    None
}

/// Malay by the lists, or an affixed form of a word in them.
fn by_morph(w: &str) -> bool {
    let l = lists();
    let stem = |s: &str| l.malay.contains(s) || l.taling.contains(s) || l.schwa.contains(s);
    stem(w)
        || l.fixed.contains_key(w)
        || l.singlish.contains(w)
        || l.e_pattern.contains_key(w)
        || l.corpus.contains(w)
        || std::iter::once("").chain(PREFIXES).filter_map(|p| Some((p, w.strip_prefix(p)?))).any(|(p, rest)| {
            std::iter::once("").chain(SUFFIXES).filter(|s| !(p.is_empty() && s.is_empty())).filter_map(|s| rest.strip_suffix(s)).any(|r| r.len() >= 3 && stem(r))
        })
}

pub(crate) fn is_upper(w: &str) -> bool {
    w.chars().any(char::is_uppercase) && !w.chars().any(char::is_lowercase)
}

/// Said letter by letter: capitals without a vowel, or listed initials.
fn initials(w: &str) -> bool {
    let l = lists();
    (2..=6).contains(&w.len()) && w.bytes().all(|c| c.is_ascii_uppercase()) && !l.not_initials.contains(w) && (l.initials.contains(w) || !w.contains(['A', 'E', 'I', 'O', 'U']))
}

/// A capital letter alone is a letter of a code or a plate, but not "I", nor "A" where it opens a sentence before an ordinary word.
fn letter(words: &[&str], i: usize) -> bool {
    let w = words[i];
    let capital = |w: &str| w.len() == 1 && w.as_bytes()[0].is_ascii_uppercase();
    if !capital(w) || w == "I" {
        return false;
    }
    let next = words.get(i + 1).copied().unwrap_or("");
    let start = i == 0 || !words[i - 1].bytes().any(|c| c.is_ascii_alphabetic());
    !(w == "A" && start && next.chars().next().is_some_and(char::is_alphabetic) && !(next.chars().count() == 1 && is_upper(next)) && !initials(next))
}

pub(crate) fn spell(w: &str) -> String {
    let n = w.chars().count();
    w.chars().enumerate().map(|(i, c)| lists().letters.get(c.encode_utf8(&mut [0; 4]) as &str).map_or(String::new(), |r| r.replace("{}", if i + 1 == n { "ˈ" } else { "ˌ" }))).collect()
}

/// Ends in a consonant and e: hardly any Malay word does.
fn final_e(k: &str) -> bool {
    let mut c = k.chars().rev();
    c.next() == Some('e') && c.next().is_some_and(|c| !"aeiou".contains(c))
}

fn guess(words: &[&str], i: usize, lang: Lang) -> Guess {
    use Guess::{Maybe, Sure, Unknown};
    let l = lists();
    let low = words[i].to_lowercase();
    let k = low.trim_matches('\'');
    let n = k.chars().count();
    let parts = || k.split('-').filter(|p| !p.is_empty());
    let line = lang == Lang::Ms;
    if !k.bytes().any(|c| c.is_ascii_lowercase()) {
        return Sure(Tag::Punct);
    }
    if initials(words[i]) || letter(words, i) {
        return Sure(Tag::Abc);
    }
    if l.not_malay.contains(k) {
        return Sure(Tag::En);
    }
    if k.trim_end_matches('h').len() < k.len() && k.trim_end_matches('h').bytes().all(|c| c == b's') && k.starts_with('s') {
        return Sure(Tag::Hush);
    }
    let stem = ["nya", "lah", "kah", "ku", "mu"].iter().find_map(|s| k.strip_suffix(s)).unwrap_or(k);
    if line && (l.months.contains(k) || l.ms_line.contains(k) || l.read.contains_key(k) || l.read.contains_key(stem)) {
        return Sure(Tag::Ms);
    }
    if l.places.contains(k) || l.fixed.contains_key(k) || l.taling.contains(k) || l.schwa.contains(k) || l.e_pattern.contains_key(k) || l.singlish.contains(k) {
        return Sure(Tag::Ms);
    }
    if let Some(t) = l.sure.get(k) {
        return Sure(if *t == "ms" { Tag::Ms } else { Tag::En });
    }
    let morph = by_morph(k);
    if k.contains('-') && parts().all(|p| by_morph(p) || l.sure.get(p) == Some(&"ms")) {
        return Sure(Tag::Ms);
    }
    let (common_, cmu) = (common(k), listed(k, CMUDICT));
    if !common_ && !morph && (listed(k, MORE) || american(k) != k || derived(k)) {
        return Sure(Tag::En);
    }
    if !common_ && !cmu && mixed(k).is_some() {
        return Sure(Tag::Mix);
    }
    if morph {
        return if common_ && n > 2 { Maybe(Tag::Ms) } else { Sure(Tag::Ms) };
    }
    let (en_cue, ms_cue) = (has(en_cues(), k), has(ms_cues(), k));
    if common_ || common(&k.replace('\'', "")) || k.split_once('\'').is_some_and(|(a, _)| common(a)) {
        let either = ms_cue && !en_cue && !l.looks_malay.contains(k) && !(n > 6 && k.ends_with("ian")) && (malay_shaped(k) || n < 6 || k == "sheikh");
        return if either { Maybe(Tag::En) } else { Sure(Tag::En) };
    }
    let hyphened = k.contains('-') && k.split('-').all(|p| !p.is_empty() && p.bytes().all(|c| c.is_ascii_lowercase()));
    if hyphened && k.split('-').all(|p| p.len() == 1 || common(p)) && !k.split('-').all(malay_shaped) {
        return Sure(Tag::En); // U-turn, check-in
    }
    if cmu && final_e(k) {
        let a = format!("{}a", &k[..k.len() - 1]);
        if !(by_morph(&a) || l.sure.get(a.as_str()) == Some(&"ms")) {
            return Sure(Tag::En);
        }
    }
    if line && !k.trim_matches('-').is_empty() && parts().all(|p| malay_shaped(p) && !common(p) && !l.not_malay.contains(p)) {
        return Sure(Tag::Ms);
    }
    if (!line || k.contains('-')) && !words[i].ends_with('\'') && unlisted_malay(k) {
        return Sure(Tag::Ms);
    }
    match (en_cue && !ms_cue, ms_cue && !cmu) {
        (true, _) => Sure(Tag::En),
        (_, true) => Sure(Tag::Ms),
        _ => Unknown,
    }
}

/// The language of each word. One that could be either follows its neighbours, then the majority of the line.
pub fn tag(words: &[&str], lang: Lang) -> Vec<Tag> {
    let mut g: Vec<Guess> = (0..words.len()).map(|i| guess(words, i, lang)).collect();
    if lang == Lang::Ms {
        // next to an English word (final exam) it stays what it was
        let own: Vec<bool> = words.iter().map(|w| own(w).is_some()).collect();
        let english = |i: usize| !own[i] && g[i] == Guess::Sure(Tag::En);
        let ours: Vec<usize> = (0..words.len()).filter(|&i| own[i] && !(i > 0 && english(i - 1)) && !(i + 1 < words.len() && english(i + 1))).collect();
        ours.into_iter().for_each(|i| g[i] = Guess::Sure(Tag::Own));
    }
    let sure = |g: &Guess| match g {
        Guess::Sure(Tag::Own) => Some(Tag::Ms),
        Guess::Sure(t @ (Tag::Ms | Tag::En)) => Some(*t),
        _ => None,
    };
    let count = |t: Tag| g.iter().filter(|g| sure(g) == Some(t)).count();
    let major = if count(Tag::Ms) >= count(Tag::En) { Tag::Ms } else { Tag::En };
    g.iter()
        .enumerate()
        .map(|(i, t)| {
            let near = || (g[..i].iter().rev().find_map(sure), g[i + 1..].iter().find_map(sure));
            match *t {
                Guess::Sure(t) => t,
                Guess::Unknown => {
                    let (l, r) = near();
                    l.or(r).unwrap_or(major)
                }
                Guess::Maybe(t) => match near() {
                    (Some(l), Some(r)) if l == r => l,
                    _ if t == major => t,
                    (l, r) => l.or(r).unwrap_or(t),
                },
            }
        })
        .collect()
}
