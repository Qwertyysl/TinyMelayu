//! Numbers, money, time, percentages, ordinals, phone numbers, short forms (yg, dgn) and reduplication with 2 (budak2), written out.
//! In Malay; in a Malaysian English line, a number among English words is said in English.
//!
//! Three readings differ from the reference on purpose: an amount of money is never read digit by digit (RM15000), a number with a comma is
//! never a year (1,940), and no "kosong sen" is
//! said after a round one (RM50.00).
use crate::lists::{has, lists, regex};
use crate::tag::{is_upper, tag, Tag};
use crate::Lang;
use fancy_regex::{Captures, Regex};

const ONES: [&str; 10] = ["sifar", "satu", "dua", "tiga", "empat", "lima", "enam", "tujuh", "lapan", "sembilan"];
const ONES_EN: [&str; 20] = [
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen",
];
const TENS_EN: [&str; 10] = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"];

regex!(code_cue, r"(?i)\b(number|no|code|pin|id|case|ending|ends?|extension|ext|digits?|nombor|kod|siri|rujukan|kes|berakhir|sambungan|digit|plat|plate|[A-Z])\.?( (is|with|in|dengan|ialah|adalah|akhir|terakhir|last|four|tracking|akaun|telefon|anda|saya|awak|encik|puan|your|my))* ?$");
regex!(phone, r"(?<![0-9.,])(?:\+?(6?0[- ]?[0-9]{1,2})[- ]?([0-9]{3,4})[- ]?([0-9]{4})|(1)[- ]?([38]00)[- ]?([0-9][0-9])[- ]?([0-9]{4}))(?![0-9]|[.,][0-9])");
regex!(ordinal_re, r"(?i)\b([0-9]{1,4})(?:st|nd|rd|th)\b");
regex!(number_re, r"(?i)(?<![A-Za-z0-9])(?P<rm>RM\s?)?(?P<n>[0-9]{1,2}:[0-9]{2}|[0-9][0-9,]*(?<!,)(?:\.[0-9]+)?)(?![0-9])(?P<u>\s?%|\s?k\b)?");
regex!(clock_after, r"(?i)^\s*(am|pm|a\.m|p\.m|o'clock|tonight|tomorrow|this|later)\b");
regex!(rm_sen, r"(?i)\bRM\s?([0-9][0-9,]*)\.([0-9]{2})\b");
regex!(rm, r"(?i)\bRM\s?([0-9][0-9,]*(?:\.[0-9]+)?)(?:\s?(k|j|juta|bilion)\b)?");
regex!(percent, r"([0-9][0-9,]*(?:\.[0-9]+)?)\s?%");
regex!(clock, r"\b([0-9]{1,2})[.:]([0-9]{2})\b(?=\s*(pagi|petang|malam|tengahari|am|pm|a\.m\.|p\.m\.|$|\s))");
regex!(ke_number, r"\bke-?([0-9]+)\b");
regex!(doubled, r"\b([A-Za-z]+)2\b");
regex!(number, r"[0-9][0-9,]*(?<!,)(?:\.[0-9]+)?");

fn below_1000(n: u64) -> String {
    let mut out: Vec<String> = vec![];
    match n / 100 {
        0 => {}
        1 => out.push("seratus".into()),
        h => out.push(format!("{} ratus", ONES[h as usize])),
    }
    match n % 100 {
        0 => {}
        r @ 1..=9 => out.push(ONES[r as usize].into()),
        10 => out.push("sepuluh".into()),
        11 => out.push("sebelas".into()),
        r @ 12..=19 => out.push(format!("{} belas", ONES[r as usize - 10])),
        r => {
            out.push(format!("{} puluh", ONES[r as usize / 10]));
            if r % 10 > 0 {
                out.push(ONES[r as usize % 10].into());
            }
        }
    }
    out.join(" ")
}

/// Malay cardinal: 1500 -> seribu lima ratus.
pub fn number_ms(mut n: u64) -> String {
    if n == 0 {
        return "kosong".into();
    }
    let mut out = vec![];
    for (value, one, name) in [(1_000_000_000, "satu bilion", "bilion"), (1_000_000, "sejuta", "juta"), (1000, "seribu", "ribu")] {
        match n / value {
            0 => {}
            1 => out.push(one.to_string()),
            q if q < 1000 => out.push(format!("{} {name}", below_1000(q))),
            q => out.push(format!("{} {name}", number_ms(q))),
        }
        n %= value;
    }
    if n > 0 {
        out.push(below_1000(n));
    }
    out.join(" ")
}

/// English cardinal: 1500 -> one thousand five hundred.
pub fn number_en(n: u64) -> String {
    if n < 20 {
        return ONES_EN[n as usize].into();
    }
    if n < 100 {
        let tens = TENS_EN[n as usize / 10];
        return if n % 10 > 0 { format!("{tens} {}", ONES_EN[n as usize % 10]) } else { tens.into() };
    }
    let (value, name) = [(1_000_000_000, "billion"), (1_000_000, "million"), (1000, "thousand"), (100, "hundred")].into_iter().find(|(v, _)| n >= *v).expect("n is 100 or more");
    let (q, r) = (number_en(n / value), n % value);
    match r {
        0 => format!("{q} {name}"),
        1..=99 => format!("{q} {name} and {}", number_en(r)),
        _ => format!("{q} {name} {}", number_en(r)),
    }
}

fn ordinal_en(n: u64) -> String {
    let c = number_en(n);
    let (head, last) = c.rsplit_once(' ').map_or(("", c.as_str()), |(a, b)| (a, b));
    let last = match last {
        "one" => "first".into(),
        "two" => "second".into(),
        "three" => "third".into(),
        "five" => "fifth".into(),
        "eight" => "eighth".into(),
        "nine" => "ninth".into(),
        "twelve" => "twelfth".into(),
        l => l.strip_suffix('y').map_or_else(|| format!("{l}th"), |s| format!("{s}ieth")),
    };
    format!("{head} {last}").trim_start().into()
}

fn digits(s: &str, en: bool) -> String {
    s.bytes()
        .filter(u8::is_ascii_digit)
        .map(|c| match (en, c - b'0') {
            (true, d) => ONES_EN[d as usize],
            (false, 0) => "kosong",
            (false, d) => ONES[d as usize],
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// Said one by one: a leading zero, five digits or more without a comma, or four after a word such as number or ends with.
fn is_code(s: &str, before: &str) -> bool {
    s.bytes().all(|c| c.is_ascii_digit()) && ((s.len() > 1 && s.starts_with('0')) || s.len() > 4 || (s.len() == 4 && has(code_cue(), before)))
}

/// "1,500", "12.5" -> words.
fn cardinal(s: &str, en: bool) -> String {
    let s = s.replace(',', "");
    let whole = |a: &str| match a.parse::<u64>() {
        Ok(n) if en => number_en(n),
        Ok(n) => number_ms(n),
        Err(_) => digits(a, en), // longer than any number with a name
    };
    match s.split_once('.') {
        Some((a, b)) => format!("{} {} {}", whole(if a.is_empty() { "0" } else { a }), if en { "point" } else { "perpuluhan" }, digits(b, en)),
        None => whole(&s),
    }
}

fn num_ms(s: &str, before: &str) -> String {
    if is_code(s, before) { digits(s, false) } else { cardinal(s, false) }
}

fn num_en(s: &str, before: &str) -> String {
    if is_code(s, before) {
        return digits(s, true);
    }
    if let (4, Ok(n)) = (s.len(), s.parse::<u64>()) {
        if (1900..2100).contains(&n) && !(2000..2010).contains(&n) {
            // a year: twenty twenty six
            let rest = match n % 100 {
                0 => "hundred".into(),
                r @ 1..=9 => format!("oh {}", number_en(r)),
                r => number_en(r),
            };
            return format!("{} {rest}", number_en(n / 100));
        }
    }
    cardinal(s, true)
}

fn int(s: &str) -> u64 {
    s.replace(',', "").parse().unwrap_or(0)
}

/// Replaces every match; `f` gets the match and the text before it.
fn sub(r: &Regex, t: &str, f: impl Fn(&Captures, &str) -> String) -> String {
    r.replace_all(t, |c: &Captures| f(c, &t[..c.get(0).map_or(0, |m| m.start())])).into_owned()
}

fn g<'a>(c: &'a Captures, i: usize) -> &'a str {
    c.get(i).map_or("", |m| m.as_str())
}

/// The ASCII words of a text ([A-Za-z][A-Za-z']*).
fn ascii_words(t: &str) -> Vec<&str> {
    t.split(|c: char| !(c.is_ascii_alphabetic() || c == '\'')).map(|w| w.trim_start_matches('\'')).filter(|w| !w.is_empty()).collect()
}

/// The numbers of a Malaysian English line that stand among English words, in English; the others are left for the Malay rules.
fn numbers_en(t: &str) -> String {
    let t = sub(ordinal_re(), t, |c, _| ordinal_en(int(g(c, 1))));
    let all = t.as_str();
    sub(number_re(), all, |c, before| {
        let end = c.get(0).map_or(0, |m| m.end());
        let (left, right) = (ascii_words(before), ascii_words(&all[end..]));
        let near: Vec<&str> = left[left.len().saturating_sub(2)..].iter().chain(right.iter().take(2)).copied().filter(|w| w.len() > 1 && !lists().fixed.contains_key(w.to_lowercase().as_str()) && !w.eq_ignore_ascii_case("rm")).collect();
        let english = tag(&near, Lang::EnMy).iter().filter(|t| **t == Tag::En).count();
        if near.is_empty() || english * 2 < near.len() {
            return g(c, 0).to_string();
        }
        let (a, unit) = (c.name("n").map_or("", |m| m.as_str()), c.name("u").map_or("", |m| m.as_str()));
        let thousand = unit.trim().eq_ignore_ascii_case("k");
        if c.name("rm").is_some() {
            return match a.split_once('.') {
                Some((r, s)) if s.len() == 2 && !thousand => {
                    let sen = if int(s) > 0 { format!(" {} sen", number_en(int(s))) } else { String::new() };
                    format!(" {} ringgit{sen} {unit}", number_en(int(r)))
                }
                _ if thousand => format!(" {} thousand ringgit ", cardinal(a, true)),
                _ => format!(" {} ringgit {unit}", cardinal(a, true)),
            };
        }
        if unit.trim() == "%" {
            return format!(" {} percent ", num_en(a, ""));
        }
        if let Some((h, m)) = a.split_once([':', '.']).filter(|(h, m)| h.len() <= 2 && m.len() == 2) {
            let after = c.name("n").map_or("", |m| &all[m.end()..]);
            if a.contains(':') || has(clock_after(), after) {
                let minutes = match int(m) {
                    0 => String::new(),
                    m @ 1..=9 => format!(" oh {}", number_en(m)),
                    m => format!(" {}", number_en(m)),
                };
                return format!(" {}{minutes} {unit}", number_en(int(h)));
            }
        }
        format!(" {} {unit}", num_en(a, before.trim_end()))
    })
}

pub fn normalize(text: &str, lang: Lang) -> String {
    let t = format!(" {text} ");
    let t = sub(phone(), &t, |c, _| {
        let spaced = |s: &str| s.chars().filter(char::is_ascii_digit).map(String::from).collect::<Vec<_>>().join(" ");
        (1..c.len()).filter_map(|i| c.get(i)).map(|m| spaced(m.as_str())).collect::<Vec<_>>().join(" - ")
    });
    let t = if lang == Lang::EnMy { numbers_en(&t) } else { t };
    let t = sub(rm_sen(), &t, |c, _| {
        let sen = int(g(c, 2));
        let sen = if sen > 0 { format!(" {} sen", number_ms(sen)) } else { String::new() };
        format!("{} ringgit{sen}", cardinal(g(c, 1), false))
    });
    let t = sub(rm(), &t, |c, _| {
        let unit = match g(c, 2).to_lowercase().as_str() {
            "k" => " ribu",
            "j" | "juta" => " juta",
            "bilion" => " bilion",
            _ => "",
        };
        format!("{}{unit} ringgit", cardinal(g(c, 1), false))
    });
    let t = sub(percent(), &t, |c, _| format!("{} peratus", num_ms(g(c, 1), "")));
    let t = sub(clock(), &t, |c, _| number_ms(int(g(c, 1))) + &if g(c, 2) == "00" { String::new() } else { format!(" {}", number_ms(int(g(c, 2)))) });
    let t = sub(ke_number(), &t, |c, _| if g(c, 1) == "1" { "pertama".into() } else { format!("ke{}", number_ms(int(g(c, 1)))) });
    let t = sub(doubled(), &t, |c, _| format!("{0}-{0}", g(c, 1)));
    let t = sub(number(), &t, |c, before| format!(" {} ", num_ms(g(c, 0), before.trim_end())));
    let l = lists();
    let short = |k: &str| l.short.get(k).or(l.own_short.get(k).filter(|_| lang == Lang::Ms));
    t.split_whitespace()
        .map(|w| {
            if is_upper(w) && !w.contains('.') {
                return w.to_string(); // in capitals: a letter of a code or initials, not a short form
            }
            let k = w.to_lowercase();
            let bare = k.trim_end_matches([',', '.', '!', '?']);
            match (short(&k), short(bare)) {
                (Some(s), _) => s.to_string(),
                (_, Some(s)) => format!("{s}{}", &k[bare.len()..]),
                _ => w.to_string(),
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}
