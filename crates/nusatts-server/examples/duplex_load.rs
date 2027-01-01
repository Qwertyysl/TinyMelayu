//! What full-duplex clients of a running server see, when each writes as a language model does, 15 words a second, and interrupts every
//! third turn. Development only.
//!
//!     cargo run --release -p nusatts-server --example duplex_load -- 127.0.0.1:8080 [clients ...]
use futures_util::{SinkExt, StreamExt};
use serde_json::{json, Value};
use std::time::{Duration, Instant};
use tokio_tungstenite::{connect_async, tungstenite::Message};

const TEXT: &str = "Baik, saya dah semak tempahan tu. Bilik untuk dua orang masih ada pada hari Jumaat ni, harganya RM185.50 semalam termasuk sarapan. \
    Kalau nak, I can hold the room for you until six o'clock. Lepas tu kena buat payment dulu, boleh?";

#[derive(Default)]
struct Seen {
    /// ms from the message that completes the first sentence to its first sound.
    first: Vec<f64>,
    /// ms from an interruption to its answer.
    stop: Vec<f64>,
    /// Seconds for which a player that started at the first sound had nothing to play, though complete text was waiting.
    dry: Vec<f64>,
}

async fn client(at: String, turns: usize) -> Seen {
    let (ws, _) = connect_async(format!("ws://{at}/v1/audio/speech/duplex")).await.expect("cannot connect");
    let (mut out, mut inn) = ws.split();
    let (mut seen, words) = (Seen::default(), TEXT.split_inclusive(' ').collect::<Vec<_>>());
    let full = words.iter().position(|w| w.ends_with(". ")).unwrap() + 1; // the word after it makes the sentence certain
    for turn in 0..turns {
        let say = |v: Value| Message::text(v.to_string());
        let (mut next, mut due, mut sent, mut played, mut dry, mut asked) = (0, Instant::now(), None::<Instant>, None::<Instant>, 0.0, None::<Instant>);
        loop {
            tokio::select! {
                _ = tokio::time::sleep_until(due.into()), if next <= words.len() && asked.is_none() => {
                    if next == full { sent = Some(Instant::now()); }
                    let m = words.get(next).map_or(json!({"type": "flush"}), |w| json!({"type": "text", "text": w}));
                    out.send(say(m)).await.unwrap();
                    (next, due) = (next + 1, due + Duration::from_millis(67));
                }
                m = inn.next() => match m.expect("closed").unwrap() {
                    Message::Binary(b) => {
                        let now = Instant::now();
                        let until = *played.get_or_insert_with(|| {
                            seen.first.push(sent.expect("sound before text").elapsed().as_secs_f64() * 1e3);
                            now
                        });
                        dry += now.saturating_duration_since(until).as_secs_f64();
                        played = Some(until.max(now) + Duration::from_secs_f64(b.len() as f64 / 48e3));
                        if turn % 3 == 2 && next > words.len() / 2 && asked.is_none() {
                            asked = Some(Instant::now());
                            out.send(say(json!({"type": "interrupt"}))).await.unwrap();
                        }
                    }
                    Message::Text(t) => match serde_json::from_str::<Value>(&t).unwrap()["type"].as_str().unwrap() {
                        "interrupted" => { seen.stop.push(asked.unwrap().elapsed().as_secs_f64() * 1e3); break }
                        "done" => {
                            seen.dry.push(dry);
                            // the answer is listened to before the next one begins, as in a conversation
                            tokio::time::sleep_until(played.unwrap_or(due).into()).await;
                            break
                        }
                        "error" => panic!("{t}"),
                        _ => {}
                    },
                    _ => {}
                },
            }
        }
    }
    seen
}

#[tokio::main(flavor = "multi_thread", worker_threads = 2)]
async fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let levels: Vec<usize> = a[1..].iter().map(|x| x.parse().unwrap()).collect();
    println!("clients   first sound ms: median  worst   answer to an interruption ms: median  worst   turns in which a player ran dry, and for how long at most");
    for n in levels {
        let all: Vec<_> = (0..n).map(|i| { let at = a[0].clone(); tokio::spawn(async move { tokio::time::sleep(Duration::from_millis(137 * i as u64 % 1000)).await; client(at, 3).await }) }).collect();
        let mut s = Seen::default();
        for c in all {
            let c = c.await.unwrap();
            s.first.extend(c.first); s.stop.extend(c.stop); s.dry.extend(c.dry);
        }
        s.first.sort_by(f64::total_cmp);
        s.stop.sort_by(f64::total_cmp);
        println!("{n:7} {:24.0} {:6.0} {:37.2} {:6.2} {:12} of {}, {:.2} s", s.first[s.first.len() / 2], s.first[s.first.len() - 1], s.stop[s.stop.len() / 2], s.stop[s.stop.len() - 1], s.dry.iter().filter(|d| **d > 0.02).count(), s.dry.len(), s.dry.iter().fold(0.0, |a, b| f64::max(a, *b)));
    }
}
