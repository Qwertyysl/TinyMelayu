//! The word lists (data/ms-lists.txt), parsed once.
use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

type Set = HashSet<&'static str>;
type Map = HashMap<&'static str, &'static str>;

pub struct Lists {
    pub malay: Set,
    pub schwa: Set,
    pub taling: Set,
    pub taling_more: Set,
    pub months: Set,
    pub places: Set,
    pub ms_line: Set,
    pub not_malay: Set,
    pub singlish: Set,
    pub root_e: Set,
    pub stems: Set,
    pub initials: Set,
    pub not_initials: Set,
    pub looks_malay: Set,
    pub corpus: Set,
    pub e_pattern: Map,
    pub e_more: Map,
    pub fixed: Map,
    pub read: Map,
    pub short: Map,
    pub pre_read: Map,
    pub suf_read: Map,
    pub lost: Map,
    pub letters: Map,
    pub sure: Map,
    /// Our own corrections (data/ms-own.txt), for Malay lines only: words that are Malay there although the reference reads them as American
    /// English or with the wrong e, and short forms of chats.
    pub own: Map,
    pub own_short: Map,
}

pub fn lists() -> &'static Lists {
    static L: OnceLock<Lists> = OnceLock::new();
    L.get_or_init(|| {
        let mut all: HashMap<&str, Map> = HashMap::new();
        let mut name = "";
        let own = include_str!("../data/ms-own.txt").replace('@', "@OWN_").leak();
        for line in include_str!("../data/ms-lists.txt").lines().chain(own.lines()) {
            if let Some(n) = line.strip_prefix('@') {
                name = n;
                all.insert(n, Map::new());
            } else {
                let (k, v) = line.split_once('\t').unwrap_or((line, ""));
                all.get_mut(name).expect("the file starts with a name").insert(k, v);
            }
        }
        let mut map = |n: &str| all.remove(n).unwrap_or_else(|| panic!("ms-lists.txt has no {n}"));
        let mut set = |n: &str| map(n).into_keys().collect::<Set>();
        Lists {
            malay: set("MALAY"),
            schwa: set("SCHWA_FIX"),
            taling: set("TALING"),
            taling_more: set("TALING_MORE"),
            months: set("MONTHS_MS"),
            places: set("PLACES_MS"),
            ms_line: set("MS_LINE"),
            not_malay: set("NOT_MALAY"),
            singlish: set("SINGLISH"),
            root_e: set("ROOT_E"),
            stems: set("STEMS"),
            initials: set("INITIALS"),
            not_initials: set("NOT_INITIALS"),
            looks_malay: set("LOOKS_MALAY"),
            corpus: set("CORPUS"),
            e_pattern: map("E_PATTERN"),
            e_more: map("E_MORE"),
            fixed: map("FIXED"),
            read: map("READ"),
            short: map("SHORT"),
            pre_read: map("PRE_READ"),
            suf_read: map("SUF_READ"),
            lost: map("LOST"),
            letters: map("LETTERS"),
            sure: map("SURE"),
            own: map("OWN_READ"),
            own_short: map("OWN_SHORT"),
        }
    })
}

/// Defines a function that returns a compiled regular expression.
macro_rules! regex {
    ($name:ident, $re:expr) => {
        pub(crate) fn $name() -> &'static fancy_regex::Regex {
            static R: std::sync::OnceLock<fancy_regex::Regex> = std::sync::OnceLock::new();
            R.get_or_init(|| fancy_regex::Regex::new($re).expect("the pattern is a constant"))
        }
    };
}
pub(crate) use regex;

/// A pattern too hard for the engine's backtracking limit counts as no match.
pub fn has(r: &fancy_regex::Regex, s: &str) -> bool {
    r.is_match(s).unwrap_or(false)
}
