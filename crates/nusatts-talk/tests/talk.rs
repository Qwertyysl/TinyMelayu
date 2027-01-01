//! The server with a made-up mind and ear: what is served, who may talk, and that one thing ends another.
use anyhow::{bail, Result};
use axum::body::Body;
use axum::http::Request;
use futures_util::{SinkExt, StreamExt};
use http_body_util::BodyExt;
use nusatts_ear::Event;
use nusatts_talk::{router, App, Ear, Hears, Line, Mind};
use serde_json::{json, Value};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio_tungstenite::tungstenite::{client::IntoClientRequest, Message};
use tokio_tungstenite::{connect_async, MaybeTlsStream, WebSocketStream};
use tower::ServiceExt;

/// Repeats the last message word by word; "long" goes on until it is told to stop, "fail" fails.
struct Parrot(Arc<AtomicUsize>);

impl Mind for Parrot {
    fn answer(&mut self, messages: &[Line], heard: &mut dyn FnMut(&str) -> bool) -> Result<()> {
        let text = &messages.last().unwrap().content;
        if text == "fail" {
            bail!("as asked");
        }
        if text == "long" {
            while heard("on ") {
                std::thread::sleep(Duration::from_millis(5));
            }
            self.0.fetch_add(1, SeqCst);
            return Ok(());
        }
        for w in text.split_inclusive(' ') {
            heard(w);
        }
        Ok(())
    }
}

/// Everything above zero is speech; a piece of silence ends it.
struct Simple;

impl Ear for Simple {
    fn listen(&self) -> Hears {
        let mut said = vec![];
        Box::new(move |x| {
            let mut e = vec![];
            if x.iter().any(|x| *x > 0.0) {
                if said.is_empty() {
                    e.push(Event::Speech(true));
                }
                said.extend_from_slice(x);
            } else if !said.is_empty() {
                e.extend([Event::Speech(false), Event::Said(std::mem::take(&mut said))]);
            }
            Ok(e)
        })
    }
    fn write(&self, x: &[f32]) -> Result<String> {
        Ok(format!("{} samples of {}", x.len(), x[0]))
    }
}

struct Site(PathBuf);

impl Drop for Site {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn app(key: Option<&str>) -> (Arc<App>, Arc<AtomicUsize>, Site) {
    static N: AtomicUsize = AtomicUsize::new(0);
    let dir = std::env::temp_dir().join(format!("nusatts-talk-{}-{}", std::process::id(), N.fetch_add(1, SeqCst)));
    std::fs::create_dir_all(dir.join("inner")).unwrap();
    for (name, text) in [("index.html", "<p>hai"), ("site.json", r#"{"wasm":1}"#), ("inner/secret.txt", "no")] {
        std::fs::write(dir.join(name), text).unwrap();
    }
    std::fs::write(dir.join("model-1.ntts"), vec![7; 200_000]).unwrap();
    let stopped = Arc::new(AtomicUsize::new(0));
    (App::new(&dir, "Burung", key.map(Into::into), Parrot(stopped.clone()), Some(Arc::new(Simple))).unwrap(), stopped, Site(dir))
}

type Socket = WebSocketStream<MaybeTlsStream<tokio::net::TcpStream>>;

async fn start(key: Option<&str>) -> (String, Arc<AtomicUsize>, Site) {
    let (app, stopped, site) = app(key);
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let at = format!("ws://{}", l.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(l, router(app)).await });
    (at, stopped, site)
}

async fn open(at: &str, way: &str, first: Value) -> Socket {
    let (mut s, _) = connect_async(format!("{at}{way}")).await.unwrap();
    s.send(Message::text(first.to_string())).await.unwrap();
    s
}

/// The next message; None at the end.
async fn next(s: &mut Socket) -> Option<Value> {
    loop {
        match tokio::time::timeout(Duration::from_secs(15), s.next()).await.expect("an answer in time") {
            Some(Ok(Message::Text(t))) => return Some(serde_json::from_str(&t).unwrap()),
            Some(Ok(Message::Close(_))) => {
                s.next().await; // sends the answer to it, as a browser does by itself
                return None;
            }
            Some(Err(_)) | None => return None,
            _ => {}
        }
    }
}

async fn all(s: &mut Socket) -> Vec<Value> {
    let mut v = vec![];
    while let Some(m) = next(s).await {
        v.push(m);
    }
    v
}

fn ask(text: &str) -> Value {
    json!({"messages": [{"role": "user", "content": text}]})
}

#[tokio::test]
async fn serves_only_the_files_of_the_page() {
    let (app, _, _site) = app(Some("rahsia"));
    let get = |method: &str, path: &str| router(app.clone()).oneshot(Request::builder().method(method).uri(path).body(Body::empty()).unwrap());
    for (path, kind, cache, n) in [
        ("/", "text/html; charset=utf-8", "no-cache", 6),
        ("/index.html?x=1", "text/html; charset=utf-8", "no-cache", 6),
        ("/model-1.ntts", "application/octet-stream", "public, max-age=31536000, immutable", 200_000),
    ] {
        let r = get("GET", path).await.unwrap();
        let h = |n: &str| r.headers()[n].to_str().unwrap().to_owned();
        assert_eq!((r.status().as_u16(), h("content-type").as_str(), h("cache-control").as_str()), (200, kind, cache));
        assert_eq!((h("content-length"), h("x-content-type-options")), (n.to_string(), "nosniff".into()));
        assert_eq!(r.into_body().collect().await.unwrap().to_bytes().len(), n);
    }
    let r = get("HEAD", "/model-1.ntts").await.unwrap();
    assert_eq!(r.headers()["content-length"], "200000");
    assert!(r.into_body().collect().await.unwrap().to_bytes().is_empty());
    let site = get("GET", "/site.json").await.unwrap().into_body().collect().await.unwrap().to_bytes();
    assert_eq!(serde_json::from_slice::<Value>(&site).unwrap(), json!({"wasm": 1, "llm": {"name": "Burung", "key": true, "ear": true}}));
    for (method, path) in [("GET", "/nothing"), ("GET", "/inner"), ("GET", "/inner/secret.txt"), ("GET", "/../Cargo.toml"), ("GET", "/..%2fCargo.toml"), ("GET", "//index.html"), ("POST", "/")] {
        assert_eq!(get(method, path).await.unwrap().status(), 404, "{method} {path}");
    }
}

#[tokio::test]
async fn answers_piece_by_piece() {
    let (at, _, _site) = start(None).await;
    assert_eq!(all(&mut open(&at, "/chat", ask("apa khabar")).await).await, [json!({"text": "apa "}), json!({"text": "khabar"}), json!({"done": true})]);
    assert_eq!(all(&mut open(&at, "/chat", ask("fail")).await).await, [json!({"error": "failed"})]);
    assert_eq!(all(&mut open(&at, "/chat", ask("lagi")).await).await.len(), 2, "a failure is not the end");
}

#[tokio::test]
async fn refuses_what_is_not_a_conversation() {
    let (at, _, _site) = start(None).await;
    let many = |n: usize, long: usize| json!({"messages": vec![json!({"role": "user", "content": "é".repeat(long)}); n]});
    for bad in [json!({}), json!([1]), json!({"messages": []}), json!({"messages": [{"role": "tool", "content": "x"}]}), json!({"messages": [{"role": "user", "content": 1}]}), many(21, 1), many(2, 4001)] {
        assert_eq!(all(&mut open(&at, "/chat", bad.clone()).await).await, [json!({"error": "bad"})], "{bad}");
    }
    assert!(all(&mut open(&at, "/chat", many(2, 4000)).await).await.contains(&json!({"done": true})));
    // more than a message may hold: no answer at all
    assert!(all(&mut open(&at, "/chat", ask(&"x".repeat(70_000))).await).await.is_empty());
}

#[tokio::test]
async fn asks_for_the_password() {
    let (at, _, _site) = start(Some("rahsia")).await;
    for way in ["/chat", "/ear"] {
        for wrong in [json!({}), json!({"key": "rahsi"}), json!({"key": "rahsiarahsia"}), json!({"key": ""}), json!({"key": 1})] {
            let t = Instant::now();
            assert_eq!(all(&mut open(&at, way, wrong).await).await, [json!({"error": "key"})]);
            assert!(t.elapsed() >= Duration::from_secs(1), "guessing is slow");
        }
    }
    let mut right = ask("ya");
    right["key"] = "rahsia".into();
    assert_eq!(all(&mut open(&at, "/chat", right).await).await.last().unwrap(), &json!({"done": true}));
    assert_eq!(next(&mut open(&at, "/ear", json!({"key": "rahsia"})).await).await, Some(json!({"ready": true})));
}

#[tokio::test]
async fn a_new_question_ends_the_one_before() {
    let (at, stopped, _site) = start(None).await;
    let mut old = open(&at, "/chat", ask("long")).await;
    assert_eq!(next(&mut old).await, Some(json!({"text": "on "})));
    assert_eq!(all(&mut open(&at, "/chat", ask("baru")).await).await, [json!({"text": "baru"}), json!({"done": true})]);
    assert_eq!(all(&mut old).await.last().unwrap(), &json!({"error": "replaced"}));
    assert_eq!(stopped.load(SeqCst), 1);
    // and so does leaving
    let mut left = open(&at, "/chat", ask("long")).await;
    next(&mut left).await;
    drop(left);
    for _ in 0..200 {
        tokio::time::sleep(Duration::from_millis(10)).await;
        if stopped.load(SeqCst) == 2 {
            return;
        }
    }
    panic!("the answer goes on for nobody");
}

#[tokio::test]
async fn hears() {
    let (at, _, _site) = start(None).await;
    let mut old = open(&at, "/ear", json!({})).await;
    assert_eq!(next(&mut old).await, Some(json!({"ready": true})));
    let sound = |v: i16, n: usize| Message::binary(v.to_le_bytes().repeat(n));
    for m in [sound(0, 800), sound(16384, 1600), sound(16384, 800), sound(0, 800)] {
        old.send(m).await.unwrap();
    }
    assert_eq!(next(&mut old).await, Some(json!({"speech": true})));
    assert_eq!(next(&mut old).await, Some(json!({"speech": false})));
    let h = next(&mut old).await.unwrap();
    assert_eq!((h["heard"].as_str(), h["ms"].is_u64()), (Some("2400 samples of 0.5"), true));
    assert!((h["seconds"].as_f64().unwrap() - 0.15).abs() < 1e-6);

    let mut new = open(&at, "/ear", json!({})).await;
    assert_eq!(next(&mut new).await, Some(json!({"ready": true})));
    assert_eq!(all(&mut old).await, [json!({"error": "replaced"})]);

    // six seconds of sound in no time is not a microphone
    for _ in 0..8 {
        let _ = new.send(sound(0, 12_000)).await;
    }
    assert!(all(&mut new).await.is_empty());
}

#[tokio::test]
async fn ends_are_proper_ends() {
    let (at, _, _site) = start(None).await;
    let sound = || Message::binary(vec![0; 24_000]);
    for (way, first, flood) in [("/ear", json!({}), 0), ("/ear", json!({}), 12), ("/chat", ask("long"), 0)] {
        let mut s = open(&at, way, first).await;
        next(&mut s).await;
        for _ in 0..flood {
            s.send(sound()).await.unwrap(); // too much at once: the server hangs up
        }
        if flood == 0 {
            s.close(None).await.unwrap();
        }
        let mut closed = false;
        while let Some(m) = s.next().await {
            closed |= matches!(m.expect("no broken connection"), Message::Close(_));
        }
        assert!(closed, "{way}");
    }
}

#[tokio::test]
async fn who_connects_must_ask_and_not_too_many_may() {
    let (at, _, _site) = start(None).await;
    let t = Instant::now();
    let mut idle = vec![];
    for _ in 0..16 {
        idle.push(connect_async(format!("{at}/chat")).await.unwrap().0);
    }
    assert!(connect_async(format!("{at}/chat")).await.is_err());
    assert!(connect_async(format!("{at}/else")).await.is_err());
    for s in &mut idle {
        assert_eq!(next(s).await, None);
    }
    assert!((9.5..14.0).contains(&t.elapsed().as_secs_f32()));
    assert_eq!(all(&mut open(&at, "/chat", ask("ya")).await).await.len(), 2);
}

#[tokio::test]
async fn pages_of_others_may_not_use_it_without_a_password() {
    let (at, _, _site) = start(None).await;
    let from = |o: &str| {
        let mut r = format!("{at}/chat").into_client_request().unwrap();
        r.headers_mut().insert("origin", o.parse().unwrap());
        connect_async(r)
    };
    assert!(from("https://example.com").await.is_err());
    assert!(from(&at.replace("ws:", "http:")).await.is_ok());
}
