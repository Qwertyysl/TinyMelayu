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
    /// Short forms of chats that the reference does not know (data/ms-chat.txt), for Malay lines only.
    pub chat: Map,
    /// English words and some place names that the reference misreads, or that no table has, and how they are read (data/en-modern.txt).
    pub modern: Map,
    /// Each e of a word as the dictionary has it, where the reference reads it otherwise. In data/ms-read.txt, which also has whole
    /// readings, of place names above all: those go to `read`.
    pub e_dict: Map,
}

pub fn lists() -> &'static Lists {
    static L: OnceLock<Lists> = OnceLock::new();
    L.get_or_init(|| {
        let mut all: HashMap<&str, Map> = HashMap::new();
        let mut name = "";
        for line in include_str!("../data/ms-lists.txt").lines() {
            if let Some(n) = line.strip_prefix('@') {
                name = n;
                all.insert(n, Map::new());
            } else {
                let (k, v) = line.split_once('\t').unwrap_or((line, ""));
                all.get_mut(name).expect("the file starts with a name").insert(k, v);
            }
        }
        let mut map = |n: &str| all.remove(n).unwrap_or_else(|| panic!("ms-lists.txt has no {n}"));
        let (e_dict, whole): (Map, Map) =
            include_str!("../data/ms-read.txt").lines().filter_map(|l| l.split_once('\t')).partition(|(_, r)| r.chars().all(|c| matches!(c, 'e' | 'ə')));
        let mut read = map("READ");
        read.extend(whole);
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
            read,
            short: map("SHORT"),
            pre_read: map("PRE_READ"),
            suf_read: map("SUF_READ"),
            lost: map("LOST"),
            letters: map("LETTERS"),
            sure: map("SURE"),
            modern: include_str!("../data/en-modern.txt").lines().filter_map(|l| l.split_once('\t')).collect(),
            e_dict,
            chat: include_str!("../data/ms-chat.txt").lines().filter_map(|l| l.split_once('\t')).collect(),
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
