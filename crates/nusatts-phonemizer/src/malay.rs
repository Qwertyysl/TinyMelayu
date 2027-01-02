//! Malay words by rule. Digraphs ng ny sy kh gh sh; c = tʃ, j = dʒ, y = j; a final k is a glottal stop; an open final a is ə (saya: sajə,
//! the standard of Malaysian broadcasting); e is ə except where the rules or the lists make it e taling; stress on the penultimate
//! syllable, or on the last when the penultimate has ə.
use crate::lists::lists;

pub const PREFIXES: [&str; 21] = ["memper", "mempe", "menge", "meny", "meng", "mem", "men", "me", "ber", "be", "ter", "te", "per", "pe", "peng", "pem", "pen", "peny", "di", "ke", "se"];
pub const SUFFIXES: [&str; 11] = ["kannya", "annya", "kanlah", "nya", "kan", "lah", "kah", "an", "i", "pun", "tah"];
const DIGRAPHS: [(&str, &str); 7] = [("ng", "ŋ"), ("ny", "ɲ"), ("sy", "ʃ"), ("sh", "ʃ"), ("kh", "x"), ("gh", "ɣ"), ("ch", "tʃ")];

/// Parts of loans whose kl or kr begins a syllable, so that the k is no stop: nu-klear, de-klarasi, but mak-lum, ik-rar.
const KL_KR: [&str; 29] = [
    "nukle", "nukli", "proklam", "deklar", "konklu", "eksklu", "siklop", "klasi", "klini", "klon", "klaim", "krasi", "krat", "kritik", "kretari", "rekrut",
    "mikro", "skrip", "nkrip", "okrit", "nkrit", "rekrea", "akronim", "krimin", "bankr", "dekri", "ukrain", "kredi", "krim",
];

#[derive(Clone)]
struct Unit {
    /// The letter of a vowel.
    vowel: Option<char>,
    sound: String,
    at: usize,
}

fn units(w: &str) -> Vec<Unit> {
    let (mut out, mut i) = (vec![], 0);
    let c = |sound: &str, at| Unit { vowel: None, sound: sound.into(), at };
    while let Some(ch) = w[i..].chars().next() {
        let rest = &w[i..];
        if rest.starts_with("ngg") {
            let h = rest.starts_with("nggh");
            out.extend([c("ŋ", i), c(if h { "ɣ" } else { "ɡ" }, i + 2)]);
            i += 3 + h as usize;
        } else if let Some((g, s)) = DIGRAPHS.iter().find(|(g, _)| rest.starts_with(g)) {
            out.push(c(s, i));
            i += g.len();
        } else {
            out.push(match ch {
                'a' | 'e' | 'i' | 'o' | 'u' => Unit { vowel: Some(ch), sound: String::new(), at: i },
                'c' => c("tʃ", i),
                'j' => c("dʒ", i),
                'y' => c("j", i),
                'g' => c("ɡ", i),
                'q' => c("k", i),
                'x' => c("ks", i),
                _ => c(ch.encode_utf8(&mut [0; 4]), i),
            });
            i += ch.len_utf8();
        }
    }
    out
}

/// (prefix, root) of an affixed word whose root has a known e, the longest root first: menyemak -> meny, semak.
fn root(w: &str) -> Option<(&'static str, String)> {
    let l = lists();
    let mut best: Option<(&'static str, String)> = None;
    for p in std::iter::once("").chain(PREFIXES) {
        let Some(rest) = w.strip_prefix(p) else { continue };
        for s in std::iter::once("").chain(SUFFIXES).chain(["ku", "mu", "anku", "anmu", "nyalah"]) {
            let Some(stem) = rest.strip_suffix(s).filter(|_| !p.is_empty() || !s.is_empty()) else { continue };
            // the first letter of the root that the prefix takes the place of: menyewa is sewa
            let lost = l.lost.get(p).copied().unwrap_or("");
            for lost in std::iter::once("").chain((!lost.is_empty()).then_some(lost)) {
                let r = format!("{lost}{stem}");
                let k = r.as_str();
                if r.chars().count() >= 4
                    && best.as_ref().is_none_or(|b| r.len() > b.1.len())
                    && (l.e_dict.contains_key(k)
                        || l.root_e.contains(k)
                        || l.taling.contains(k)
                        || l.taling_more.contains(k)
                        || l.e_pattern.contains_key(k)
                        || l.e_more.contains_key(k)
                        || l.schwa.contains(k)
                        || (!s.is_empty() && p.is_empty() && l.malay.contains(k)))
                {
                    best = Some((p, r));
                }
            }
        }
    }
    best
}

/// Whether `w` has an ending from `at` on, and the vowel before it ends the stem: baik-an and naik-an have no -kan.
fn stem_ends(w: &str, at: usize) -> bool {
    let (stem, end) = w.split_at(at);
    let ends = ["kan", "nya", "lah", "kah", "ku", "mu", "pun", "an", "kannya", "annya", "kanlah", "nyalah"].contains(&end);
    ends && !(end.starts_with("ka") && end != "kah" && ["bai", "nai", "tai"].iter().any(|s| stem.ends_with(s)))
}

/// The quality of each e of a word the lists know, itself or through its root. None: the rules decide.
fn e_qualities(w: &str) -> Option<Vec<char>> {
    let l = lists();
    let count = |w: &str| w.matches('e').count();
    let n = count(w);
    let filled = |mut q: Vec<char>, with: char| {
        q.resize(n, with);
        Some(q)
    };
    if let Some(q) = l.e_dict.get(w) {
        return filled(q.chars().collect(), 'e');
    }
    if let Some(q) = l.e_pattern.get(w).or(l.e_more.get(w)) {
        return filled(q.chars().collect(), 'e');
    }
    if l.taling.contains(w) || l.taling_more.contains(w) {
        return filled(vec![], 'e');
    }
    if n == 0 || l.malay.contains(w) || l.schwa.contains(w) || l.months.contains(w) {
        return None;
    }
    let (p, r) = root(w)?;
    let mut q = vec!['ə'; count(p)];
    q.extend(e_qualities(&r).unwrap_or_else(|| word(&r, false).chars().filter(|c| matches!(c, 'e' | 'ə')).take(count(&r)).collect()));
    filled(q, 'ə')
}

/// `name`: a capitalised word no list knows (Rohana, Melaka), whose final open a stays a.
pub fn word(w: &str, name: bool) -> String {
    let l = lists();
    let w = w.to_lowercase();
    let w = w.trim_matches('\'');
    if let Some(r) = l.fixed.get(w).or(l.read.get(w)) {
        return r.to_string();
    }
    for (x, r) in [("nya", "ɲə"), ("lah", "lah"), ("kah", "kah"), ("ku", "ku"), ("mu", "mu")] {
        if let Some(s) = w.strip_suffix(x).and_then(|s| l.read.get(s)) {
            return format!("{s}{r}");
        }
    }
    if w.contains('-') {
        // reduplication and compounds: each part, one word
        return w.split('-').filter(|p| !p.is_empty()).map(|p| word(p, false)).collect();
    }
    let u = units(w);
    let vowels: Vec<usize> = (0..u.len()).filter(|i| u[*i].vowel.is_some()).collect();
    let Some(&first) = vowels.first() else { return u.into_iter().map(|u| u.sound).collect() };
    let pre = PREFIXES.into_iter().find(|p| w.starts_with(p) && w.chars().count() >= p.len() + 3).map_or(0, str::len);
    // a diphthong at the end of the word, or of its stem before an ending: walaupun, sampaikan, pakaian
    let n = vowels.len();
    let pair = (1..n).rev().find(|&k| vowels[k] == vowels[k - 1] + 1 && (k + 1 == n && vowels[k] + 1 == u.len() || stem_ends(w, u[vowels[k]].at + 1)));
    let diph = pair.and_then(|k| match (u[vowels[k - 1]].vowel, u[vowels[k]].vowel) {
        (Some('a'), Some('i')) => Some((vowels[k - 1], "aɪ")),
        (Some('a'), Some('u')) => Some((vowels[k - 1], "aʊ")),
        (Some('o'), Some('i')) => Some((vowels[k - 1], "ɔɪ")),
        (Some('e'), Some('i')) if k + 1 == n => Some((vowels[k - 1], "eɪ")),
        _ => None,
    });
    let at_diph = |i: usize| diph.is_some_and(|d| d.0 == i);
    let nuclei: Vec<usize> = vowels.into_iter().filter(|i| *i == 0 || !at_diph(i - 1)).collect();
    let n = nuclei.len();
    let known = e_qualities(w);
    let mut quality = vec![String::new(); u.len()];
    let mut seen_e = 0;
    for (k, &i) in nuclei.iter().enumerate() {
        let (v, last) = (u[i].vowel.expect("a nucleus is a vowel"), k + 1 == n);
        if at_diph(i) {
            quality[i] = diph.expect("just checked").1.into();
            continue;
        }
        let q = if v == 'e' {
            let next = nuclei.get(k + 1).and_then(|j| u[*j].vowel);
            // bengkok, senggol: two syllables, so be- and se- are no prefixes there
            let in_prefix = u[i].at < pre && (n > 2 || ["ber", "ter", "per"].iter().any(|p| w.starts_with(p)));
            let before_last = !in_prefix && k + 2 == n;
            seen_e += 1;
            // komputer, sumber, fesyen: weak, but leher and karier keep theirs
            let weak = last && n > 1 && (w.ends_with("syen") || w.ends_with("er") && !w.ends_with("ier")) && u[nuclei[k - 1]].vowel != Some('e');
            if let Some(q) = &known {
                q[seen_e - 1]
            } else if weak {
                'ə'
            } else if last
                || (before_last && next == Some('o') && diph.is_none()) // elok, but gelombang keeps the schwa
                || (before_last && next == Some('e') && w.ends_with(['h', 'k', 'r']))
            {
                'e'
            } else {
                'ə'
            }
        } else if v == 'a' && last && i == u.len() - 1 && n > 1 && !name {
            'ə'
        } else {
            v
        };
        quality[i] = q.into();
    }
    let stress = if n == 1 {
        0
    } else if quality[nuclei[n - 2]] == "ə" && quality[nuclei[n - 1]] != "ə" {
        n - 1
    } else {
        n - 2
    };
    // a syllable takes one consonant before its vowel, and the first one all of them
    let i = nuclei[stress];
    let free = stress == 0 || i - 1 > nuclei[stress - 1] + at_diph(nuclei[stress - 1]) as usize;
    let mut start = if stress == 0 { 0 } else if u[i - 1].vowel.is_none() && free { i - 1 } else { i };
    let opens = |i: usize| u[i].sound == "k" && KL_KR.iter().any(|p| w.match_indices(p).any(|(at, _)| (at..at + p.len()).contains(&u[i].at)) && p.contains(if w[u[i].at..].starts_with("kl") { "kl" } else { "kr" }));
    if start > 1 && opens(start - 1) && matches!(u[start].sound.as_str(), "l" | "r") {
        start -= 1;
    }
    let mut out = String::new();
    for (i, x) in u.iter().enumerate() {
        if i == start {
            out.push('ˈ');
        }
        if x.vowel.is_some() {
            if i > 0 && at_diph(i - 1) {
                continue;
            }
            if i > 0 && u[i - 1].vowel == x.vowel {
                out.push('ʔ'); // maaf, saat
            }
            out.push_str(&quality[i]);
        } else {
            let coda = i > first && u.get(i + 1).is_none_or(|n| n.vowel.is_none());
            // a k that closes a syllable; rakyat keeps its k
            let onset = u.get(i + 1).is_some_and(|n| matches!(n.sound.as_str(), "l" | "r")) && opens(i);
            let stop = x.sound == "k" && coda && !onset && u.get(i + 1).is_none_or(|n| n.sound != "j");
            out.push_str(if stop { "ʔ" } else { &x.sound });
        }
    }
    out
}
