//! Marks in a text: `[chuckle]` and other vocal sounds, `*word*` for emphasis. And the cut of a long text into sentences.
use crate::lists::regex;
use crate::{clean, phonemize, Lang};

const EM: &str = "<em>";
/// Words in a sentence of its own.
const LEAST: usize = 4;
pub const BURST: &str = "<burst>";

regex!(bracket, r"\[([a-z_]+)\]");
regex!(stars, r"\*+([^*]+)\*+");
regex!(mark, r"<[^>]+>");
regex!(sentence_end, r#"[.!?…]+["')\]]*$"#);

/// What a user writes -> marks as the model's table has them: [chuckle] -> <chuckle>, *word* -> <em> word. Angle brackets in the text are
/// no marks.
pub fn user_marks(text: &str) -> String {
    let t = text.replace(['<', '>'], " ");
    let t = bracket().replace_all(&t, " <$1> ");
    let t = stars().replace_all(&t, format!(" {EM} $1 ")).replace('*', " ");
    clean(&t.replace(['"', '“', '”', '„', '«', '»'], " ").replace('…', "..."))
}

/// Where the first sentence of a text that is still being written ends, in bytes, once that is certain: a sentence end is one only when the
/// next word has begun ("RM1." may go on "50"). The rule is that of [`pieces`], save that a short last sentence stays on its own, since the
/// one before it may have been spoken already. The answer does not depend on how the text was cut into messages.
pub fn first_sentence(text: &str, most: usize) -> Option<usize> {
    let (mut words, mut at) = (0, 0);
    loop {
        let start = at + text[at..].find(|c: char| !c.is_whitespace())?;
        let end = start + text[start..].find(char::is_whitespace)?;
        let next = text[end..].trim_start().chars().next()?;
        let t = &text[start..end];
        words += !t.starts_with('[') as usize;
        let bare = t.trim_end_matches(['"', '\'', ')', ']', '*', '”', '»']);
        let ends = bare.ends_with(['.', '!', '?', '…']) && words >= if next == '[' { 1 } else { LEAST };
        if ends || (words * 2 >= most && bare.ends_with([',', ';', ':'])) || words >= most {
            return Some(end);
        }
        at = end;
    }
}

fn is_sound(t: &str) -> bool {
    t.starts_with('<') && t != EM
}

/// Marked text -> sentences, none shorter than 4 words. A vocal sound between two sentences starts the second one, however short the first.
/// A sentence longer than `most` words is cut at a comma or, failing that, between words.
pub fn pieces(marked: &str, most: usize) -> Vec<String> {
    let toks: Vec<&str> = marked.split_whitespace().collect();
    let (mut out, mut cur, mut words): (Vec<String>, Vec<&str>, usize) = (vec![], vec![], 0);
    for (i, t) in toks.iter().enumerate() {
        cur.push(t);
        words += !t.starts_with('<') as usize;
        let Some(next) = toks.get(i + 1) else { break };
        let least = if is_sound(next) { 1 } else { LEAST };
        let ends = !is_sound(t) && sentence_end().is_match(t).unwrap_or(false) && words >= least;
        let long = *t != EM && ((words * 2 >= most && t.ends_with([',', ';', ':'])) || words >= most);
        if ends || long {
            out.push(cur.join(" "));
            (cur, words) = (vec![], 0);
        }
    }
    if let Some(first) = cur.first() {
        match out.last_mut() {
            Some(l) if words < if is_sound(first) { 1 } else { LEAST } => {
                l.push(' ');
                l.push_str(&cur.join(" "));
            }
            _ => out.push(cur.join(" ")),
        }
    }
    out
}

/// Marked text -> the model's symbols. A vocal sound is two symbols, the general `<burst>` and its kind (`known` tells whether the model
/// has it), with no space around them; everything else is joined by a space.
pub fn symbols(marked: &str, lang: Lang, known: impl Fn(&str) -> bool) -> Vec<String> {
    let (mut out, mut after_sound, mut at): (Vec<String>, _, _) = (vec![], false, 0);
    let mut add = |part: &str, is_mark: bool| {
        let sound = is_mark && part != EM;
        if !out.is_empty() && !sound && !after_sound {
            out.push(" ".into());
        }
        if sound {
            out.push(BURST.into());
            if part != BURST && known(part) {
                out.push(part.into());
            }
        } else if is_mark {
            out.push(part.into());
        } else {
            out.extend(phonemize(part, lang).chars().map(String::from));
        }
        after_sound = sound;
    };
    for m in mark().find_iter(marked).flatten() {
        let text = marked[at..m.start()].trim();
        if !text.is_empty() {
            add(text, false);
        }
        add(m.as_str(), true);
        at = m.end();
    }
    let text = marked[at..].trim();
    if !text.is_empty() {
        add(text, false);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn marks_and_pieces() {
        assert_eq!(user_marks("Eh [laugh] *betul* ke… “ya” <x>"), "Eh <laugh> <em> betul ke... ya x");
        assert_eq!(pieces("Ya. Saya faham semua ini. Betul. <sigh> Penat.", 40), ["Ya. Saya faham semua ini.", "Betul.", "<sigh> Penat."]);
        let t = "Harganya RM1.50 sahaja hari ini. Ya. Betul tu kawan saya [laugh] kan? [sigh] Penat";
        let (mut buf, mut out) = (String::new(), vec![]);
        for c in t.chars() {
            buf.push(c);
            while let Some(n) = first_sentence(&buf, 40) {
                out.push(buf.drain(..n).collect::<String>().trim().to_string());
            }
        }
        assert_eq!(out, ["Harganya RM1.50 sahaja hari ini.", "Ya. Betul tu kawan saya [laugh] kan?"]);
        assert_eq!(first_sentence(&"kata ".repeat(50), 40), Some(199));
        let long = vec!["kata"; 100].join(" ");
        assert_eq!(pieces(&long, 40).iter().map(|p| p.split(' ').count()).collect::<Vec<_>>(), [40, 40, 20]);
        let s = symbols("Ya <laugh> eh <zzz> tak", Lang::Ms, |m| m == "<laugh>").concat();
        assert_eq!(s, "jˈa<burst><laugh>ˈe<burst>tˈaʔ");
    }
}
