//! English words: a table of 128,000 readings (data/en.lex) and, for the rest, letter-to-sound rules learned from it (data/en.lts).
//! tools/build_en_lexicon.py makes both.
use std::sync::OnceLock;

pub const COMMON: u8 = 1;
pub const MORE: u8 = 2;
pub const CMUDICT: u8 = 4;

struct Lexicon {
    symbols: Vec<char>,
    blocks: Vec<u32>,
    data: &'static [u8],
}

fn lexicon() -> &'static Lexicon {
    static L: OnceLock<Lexicon> = OnceLock::new();
    L.get_or_init(|| {
        let b: &[u8] = include_bytes!("../data/en.lex");
        let int = |at: usize| u32::from_le_bytes(b[at..at + 4].try_into().expect("four bytes")) as usize;
        let a = int(8);
        let symbols = std::str::from_utf8(&b[12..12 + a]).expect("en.lex is built by our tool").chars().collect();
        let (n, at) = (int(12 + a), 16 + a);
        Lexicon { symbols, blocks: (0..n).map(|i| int(at + 4 * i) as u32).collect(), data: &b[at + 4 * n..] }
    })
}

/// (flags, symbol codes) of a word in the table.
fn find(w: &str) -> Option<(u8, &'static [u8])> {
    let l = lexicon();
    let w = w.as_bytes();
    // the first word of a block shares nothing: [0][length][word]
    let first = |k: &u32| {
        let d = &l.data[*k as usize..];
        &d[2..2 + d[1] as usize]
    };
    let block = l.blocks.partition_point(|k| first(k) <= w).checked_sub(1)?;
    let mut d = &l.data[l.blocks[block] as usize..];
    let mut word = vec![];
    for _ in 0..16 {
        let [shared, n, ..] = *d else { return None };
        word.truncate(shared as usize);
        word.extend_from_slice(&d[2..2 + n as usize]);
        d = &d[2 + n as usize..];
        let (flags, k) = (d[0], d[1] as usize);
        if word == w {
            return Some((flags, &d[2..2 + k]));
        }
        d = &d[2 + k..];
    }
    None
}

/// Is the word in one of the lists `which`?
pub fn listed(w: &str, which: u8) -> bool {
    find(w).is_some_and(|(f, _)| f & which != 0)
}

/// Does the table hold the reading of a word, so that no rule has to guess it?
pub fn known(w: &str) -> bool {
    find(w).is_some()
}

fn spell_out(codes: &[u8], out: &mut String) {
    let l = lexicon();
    out.extend(codes.iter().map(|c| l.symbols[*c as usize]));
}

/// A lower-case word -> IPA.
pub fn read(w: &str) -> String {
    if let Some(r) = crate::lists::lists().modern.get(w) {
        return r.to_string();
    }
    let mut out = String::new();
    if let Some((_, c)) = find(w) {
        spell_out(c, &mut out);
        return out;
    }
    let bare = w.trim_matches('\'');
    if bare != w {
        return read(bare);
    }
    if w.contains('-') {
        return w.split('-').filter(|p| !p.is_empty()).map(read).collect();
    }
    if let Some(base) = w.strip_suffix("'s").filter(|b| !b.is_empty()) {
        let mut r = read(base);
        let end = r.chars().last();
        r.push_str(match end {
            Some('s' | 'z' | 'ʃ' | 'ʒ') => "ᵻz",
            Some('p' | 't' | 'k' | 'f' | 'θ') => "s",
            _ => "z",
        });
        return r;
    }
    let us = crate::tag::american(w);
    if us != w {
        return read(&us);
    }
    by_rule(w)
}

/// Decision lists: for each letter, the widest window of letters around it that the rules know.
fn by_rule(w: &str) -> String {
    let plain: Vec<u8> = w
        .chars()
        .filter_map(|c| match c {
            'a'..='z' | '\'' => Some(c as u8),
            'à'..='å' => Some(b'a'),
            'è'..='ë' => Some(b'e'),
            'ì'..='ï' => Some(b'i'),
            'ò'..='ö' | 'ø' => Some(b'o'),
            'ù'..='ü' => Some(b'u'),
            'ç' => Some(b'c'),
            'ñ' => Some(b'n'),
            'ý' | 'ÿ' => Some(b'y'),
            _ => None,
        })
        .collect();
    let padded = [&b"####"[..], &plain, b"####"].concat();
    let mut best: Vec<&[u8]> = vec![&[]; plain.len()];
    let b: &[u8] = include_bytes!("../data/en.lts");
    let mut d = &b[5..];
    // windows come from the narrowest to the widest, so that a later one wins
    for _ in 0..b[4] {
        let (l, r) = (d[0] as usize, d[1] as usize);
        let n = u32::from_le_bytes(d[2..6].try_into().expect("four bytes"));
        d = &d[6..];
        for _ in 0..n {
            let (ctx, rest) = d.split_at(l + 1 + r);
            let k = rest[0] as usize;
            for (i, best) in best.iter_mut().enumerate() {
                if plain[i] == ctx[l] && &padded[4 + i - l..5 + i + r] == ctx {
                    *best = &rest[1..1 + k];
                }
            }
            d = &rest[1 + k..];
        }
    }
    let mut out = String::new();
    best.iter().for_each(|c| spell_out(c, &mut out));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn table_and_rules() {
        assert_eq!(read("hello"), "həlˈoʊ");
        assert!(listed("hello", COMMON) && !listed("zzzz", COMMON | MORE | CMUDICT));
        assert!(find("").is_none() && find("~").is_none() && find("zzzzzzzzz").is_none());
        for w in ["blorfing", "café", "vibecoding", "rizz"] {
            assert!(!read(w).is_empty(), "{w}");
        }
        // every word of the table can be found
        let l = lexicon();
        assert!(l.blocks.iter().all(|k| {
            let d = &l.data[*k as usize..];
            find(std::str::from_utf8(&d[2..2 + d[1] as usize]).unwrap()).is_some()
        }));
    }
}
