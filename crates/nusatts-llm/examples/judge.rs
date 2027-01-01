//! `judge gemma.gguf THREADS in.json`: reads `{"chats": [[{"role", "content"}]], "texts": [{"pieces": [..], "after": n}]}` and prints the pieces of each
//! chat, and for each text what `Llm::judge` says. To compare this engine with another one, or one model file with another.
use nusatts_llm::{Llm, Message};
use serde_json::{json, Value};

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let mut llm = Llm::open(a[0].as_ref(), a[1].parse()?, 4096)?;
    let d: Value = serde_json::from_slice(&std::fs::read(&a[2])?)?;
    let list = |v: &Value| v.as_array().cloned().unwrap_or_default();
    let text = |v: &Value| v.as_str().unwrap_or_default().to_owned();
    let mut chats = vec![];
    for c in list(&d["chats"]) {
        let m: Vec<Message> = list(&c).iter().map(|m| Message { role: text(&m["role"]), content: text(&m["content"]) }).collect();
        chats.push(llm.pieces(&m)?);
    }
    let mut texts = vec![];
    for t in list(&d["texts"]) {
        let pieces: Vec<u32> = list(&t["pieces"]).iter().map(|p| p.as_u64().unwrap_or(0) as u32).collect();
        texts.push(llm.judge(&pieces, t["after"].as_u64().unwrap_or(1) as usize)?);
    }
    println!("{}", json!({"chats": chats, "texts": texts}));
    Ok(())
}
