//! Full duplex over a real socket. `NUSATTS_MODEL` names the model; skipped without.
use futures_util::{SinkExt, StreamExt};
use nusatts_inference::Engine;
use nusatts_server::{router, App, Config};
use serde_json::{json, Value};
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::net::TcpStream;
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use tokio_tungstenite::tungstenite::{Error, Message};
use tokio_tungstenite::{connect_async, MaybeTlsStream, WebSocketStream};

type Socket = WebSocketStream<MaybeTlsStream<TcpStream>>;

async fn server(workers: usize, key: Option<&str>) -> Option<(Arc<App>, SocketAddr)> {
    let Ok(m) = std::env::var("NUSATTS_MODEL") else {
        eprintln!("skipped: NUSATTS_MODEL is not set");
        return None;
    };
    let config = Config { listen: ([127, 0, 0, 1], 0).into(), workers, queue: 0, sessions: 3, max_chars: 600, api_key: key.map(Into::into), grace: Duration::from_secs(1) };
    let (app, _) = App::start(Engine::load(m).unwrap(), config).unwrap();
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let at = l.local_addr().unwrap();
    let r = router(app.clone());
    tokio::spawn(async move { axum::serve(l, r).await });
    Some((app, at))
}

async fn open(at: SocketAddr, headers: &[(&'static str, &str)]) -> Result<Socket, u16> {
    let mut q = format!("ws://{at}/v1/audio/speech/duplex").into_client_request().unwrap();
    headers.iter().for_each(|(k, v)| drop(q.headers_mut().insert(*k, v.parse().unwrap())));
    match connect_async(q).await {
        Ok((mut s, _)) => {
            assert_eq!(event(&mut s).await.0["type"], "ready");
            Ok(s)
        }
        Err(Error::Http(r)) => Err(r.status().as_u16()),
        Err(e) => panic!("{e}"),
    }
}

async fn tell(s: &mut Socket, v: Value) {
    s.send(Message::text(v.to_string())).await.unwrap();
}

async fn text(s: &mut Socket, t: &str) {
    tell(s, json!({"type": "text", "text": t})).await;
}

/// The next event, and the sound before it.
async fn event(s: &mut Socket) -> (Value, Vec<u8>) {
    let mut sound = vec![];
    loop {
        match tokio::time::timeout(Duration::from_secs(20), s.next()).await.expect("nothing came").expect("closed").unwrap() {
            Message::Binary(b) => sound.extend_from_slice(&b),
            Message::Text(t) => return (serde_json::from_str(&t).unwrap(), sound),
            Message::Close(c) => return (json!({"type": "close", "code": u16::from(c.unwrap().code)}), sound),
            _ => {}
        }
    }
}

/// Everything up to an event of this type: the texts of the sentences, the sound, the event.
async fn until(s: &mut Socket, kind: &str) -> (Vec<String>, Vec<u8>, Value) {
    let (mut said, mut sound) = (vec![], vec![]);
    loop {
        let (e, b) = event(s).await;
        sound.extend(b);
        match e["type"].as_str().unwrap() {
            "sentence" => {
                assert_eq!(e["start"].as_f64().unwrap(), (sound.len() as f64 / 48.0).round() / 1000.0);
                said.push(e["text"].as_str().unwrap().to_string());
            }
            k if k == kind => return (said, sound, e),
            _ => panic!("{e}"),
        }
    }
}

const TEXT: &str = "Selamat pagi semua orang. Harganya RM1.50 sahaja untuk hari ini. Okay, nanti aku update kau.";

#[tokio::test(flavor = "multi_thread")]
async fn speaks_while_text_comes_in() {
    let Some((_, at)) = server(2, None).await else { return };
    let mut s = open(at, &[]).await.unwrap();
    // the first sentence is heard although its turn has not ended
    text(&mut s, "Selamat pagi semua orang. Har").await;
    let (e, _) = event(&mut s).await;
    assert_eq!((e["type"].as_str(), e["text"].as_str()), (Some("sentence"), Some("Selamat pagi semua orang.")));
    let mut sound = 0;
    while sound < 24_000 {
        sound += s.next().await.unwrap().unwrap().into_data().len();
    }
    text(&mut s, "ganya RM1").await;
    text(&mut s, ".50 sahaja untuk hari ini.").await;
    tell(&mut s, json!({"type": "flush"})).await;
    let (_, rest, done) = loop {
        let (e, b) = event(&mut s).await;
        sound += b.len();
        if e["type"] == "sentence" {
            assert_eq!(e["text"], "Harganya RM1.50 sahaja untuk hari ini.");
            break until(&mut s, "done").await;
        }
    };
    assert_eq!(done["turn"], 1);
    assert!((done["seconds"].as_f64().unwrap() - (sound + rest.len()) as f64 / 48_000.0).abs() < 1e-3);

    // however the text is cut into messages, the sound is the same
    let mut all = vec![];
    for n in [1, 7, 1000] {
        for t in TEXT.chars().collect::<Vec<_>>().chunks(n) {
            text(&mut s, &t.iter().collect::<String>()).await;
        }
        tell(&mut s, json!({"type": "flush"})).await;
        all.push(until(&mut s, "done").await);
    }
    assert_eq!(all[0].0, ["Selamat pagi semua orang.", "Harganya RM1.50 sahaja untuk hari ini.", "Okay, nanti aku update kau."]);
    assert!(all.iter().all(|a| (&a.0, &a.1) == (&all[0].0, &all[0].1)));
    assert!(all[0].1.len() > 150_000);

    // a whole turn can wait behind another, with another voice
    text(&mut s, "Apa khabar?").await;
    tell(&mut s, json!({"type": "flush"})).await;
    tell(&mut s, json!({"type": "config", "voice": "malay_male"})).await;
    text(&mut s, "Apa khabar?").await;
    tell(&mut s, json!({"type": "flush"})).await;
    let (a, b) = (until(&mut s, "done").await, until(&mut s, "done").await);
    assert!(a.0 == b.0 && a.1 != b.1);
}

#[tokio::test(flavor = "multi_thread")]
async fn can_be_interrupted() {
    let Some((_, at)) = server(1, None).await else { return };
    let mut s = open(at, &[]).await.unwrap();
    for _ in 0..3 {
        text(&mut s, &TEXT.repeat(5)).await;
        while !matches!(s.next().await.unwrap().unwrap(), Message::Binary(_)) {}
        let t = Instant::now();
        tell(&mut s, json!({"type": "interrupt"})).await;
        let e = loop {
            let (e, _) = event(&mut s).await;
            if e["type"] == "interrupted" {
                break e;
            }
        };
        println!("interrupted after {:?}", t.elapsed());
        // what follows is the new turn from its first sample
        text(&mut s, "Ya, saya dengar.").await;
        tell(&mut s, json!({"type": "flush"})).await;
        let (said, sound, done) = until(&mut s, "done").await;
        assert_eq!(said, ["Ya, saya dengar."]);
        assert_eq!(done["turn"].as_u64(), e["turn"].as_u64().map(|t| t + 1));
        assert!((done["seconds"].as_f64().unwrap() - sound.len() as f64 / 48_000.0).abs() < 1e-3);
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn refuses_and_shares() {
    let Some((_, at)) = server(1, None).await else { return };
    let mut s = open(at, &[]).await.unwrap();
    for m in [
        "{".to_string(), r#"{"type":"sing"}"#.into(), r#"{"type":"text"}"#.into(), r#"{"type":"config","voice":"nobody"}"#.into(), r#"{"type":"config","speed":9}"#.into(),
        json!({"type": "text", "text": "a".repeat(601)}).to_string(),
    ] {
        s.send(Message::text(m)).await.unwrap();
        assert_eq!(event(&mut s).await.0["type"], "error");
    }
    s.send(Message::binary(vec![0; 10])).await.unwrap();
    assert_eq!(event(&mut s).await.0["type"], "error");
    // nothing to say is no error, and the connection still works
    text(&mut s, " — ").await;
    tell(&mut s, json!({"type": "flush"})).await;
    assert!(until(&mut s, "done").await.1.is_empty());

    // one worker and no queue: three connections take turns
    let (mut b, mut c) = (open(at, &[]).await.unwrap(), open(at, &[]).await.unwrap());
    assert_eq!(open(at, &[]).await.err(), Some(503));
    for s in [&mut s, &mut b, &mut c] {
        text(s, TEXT).await;
        tell(s, json!({"type": "flush"})).await;
    }
    let (x, y, z) = tokio::join!(until(&mut s, "done"), until(&mut b, "done"), until(&mut c, "done"));
    assert!(x.1 == y.1 && y.1 == z.1);
    drop(c);
    tokio::time::sleep(Duration::from_millis(200)).await;
    assert!(open(at, &[("origin", &format!("http://{at}"))]).await.is_ok());
    tokio::time::sleep(Duration::from_millis(200)).await;
    assert_eq!(open(at, &[("origin", "https://example.com")]).await.err(), Some(403));
}

#[tokio::test(flavor = "multi_thread")]
async fn key_and_end() {
    let Some((app, at)) = server(1, Some("abc123")).await else { return };
    assert_eq!(open(at, &[]).await.err(), Some(401));
    assert_eq!(open(at, &[("sec-websocket-protocol", "nusatts, key.abc124")]).await.err(), Some(401));
    assert!(open(at, &[("authorization", "Bearer abc123")]).await.is_ok());
    let mut s = open(at, &[("sec-websocket-protocol", "nusatts, key.abc123"), ("origin", "https://example.com")]).await.unwrap();
    text(&mut s, TEXT).await;
    tell(&mut s, json!({"type": "flush"})).await;
    tokio::time::sleep(Duration::from_millis(150)).await;
    // told to stop, it ends what it was given and says goodbye
    let end = tokio::spawn(async move { app.end_sessions().await });
    let (said, _, _) = until(&mut s, "done").await;
    assert_eq!(said.len(), 3);
    assert_eq!(event(&mut s).await.0, json!({"type": "close", "code": 1001}));
    tokio::time::timeout(Duration::from_secs(3), end).await.unwrap().unwrap();
}
