//! The service with a real model. `NUSATTS_MODEL` names it; skipped without.
use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use nusatts_inference::Engine;
use nusatts_server::{router, App, Config};
use std::time::Duration;
use tower::ServiceExt;

fn app(workers: usize, queue: usize, key: Option<&str>) -> Option<(axum::Router, Vec<std::thread::JoinHandle<()>>)> {
    let Ok(m) = std::env::var("NUSATTS_MODEL") else {
        eprintln!("skipped: NUSATTS_MODEL is not set");
        return None;
    };
    let config = Config { listen: ([127, 0, 0, 1], 0).into(), workers, queue, sessions: 3, max_chars: 300, api_key: key.map(Into::into), grace: Duration::from_secs(1) };
    let (app, threads) = App::start(Engine::load(m).unwrap(), config).unwrap();
    Some((router(app), threads))
}

fn post(path: &str, body: &str) -> Request<Body> {
    Request::post(path).header("content-type", "application/json").body(Body::from(body.to_string())).unwrap()
}

async fn send(r: &axum::Router, q: Request<Body>) -> (StatusCode, Option<String>, Vec<u8>) {
    let a = r.clone().oneshot(q).await.unwrap();
    let kind = a.headers().get("content-type").map(|v| v.to_str().unwrap().to_string());
    (a.status(), kind, a.into_body().collect().await.unwrap().to_bytes().to_vec())
}

const SPEECH: &str = "/v1/audio/speech";
const STREAM: &str = "/v1/audio/speech/stream";

#[tokio::test(flavor = "multi_thread")]
async fn speaks_and_refuses() {
    let Some((r, threads)) = app(2, 8, None) else { return };
    let (s, _, b) = send(&r, Request::get("/health").body(Body::empty()).unwrap()).await;
    assert!(s == StatusCode::OK && String::from_utf8_lossy(&b).contains("\"ok\""));
    for p in ["/v1/voices", "/v1/models"] {
        let (s, _, b) = send(&r, Request::get(p).body(Body::empty()).unwrap()).await;
        assert!(s == StatusCode::OK && serde_json::from_slice::<serde_json::Value>(&b).is_ok());
    }
    let ok = r#"{"input":"Selamat pagi semua.","language":"ms","voice":"malay_female","format":"FMT"}"#;
    let (s, kind, wav) = send(&r, post(SPEECH, &ok.replace("FMT", "wav"))).await;
    assert_eq!((s, kind.as_deref()), (StatusCode::OK, Some("audio/wav")));
    assert_eq!(&wav[..4], b"RIFF");
    assert_eq!(u32::from_le_bytes(wav[40..44].try_into().unwrap()) as usize, wav.len() - 44);
    assert!(wav.len() > 24_000);
    // the stream is the same audio
    let (s, kind, pcm) = send(&r, post(STREAM, &ok.replace("FMT", "pcm"))).await;
    assert_eq!((s, kind.as_deref()), (StatusCode::OK, Some("audio/pcm")));
    assert_eq!(pcm, wav[44..]);

    for bad in [
        "{", r#"{"language":"ms"}"#, r#"{"input":""}"#, r#"{"input":"... !"}"#, r#"{"input":"hai","voice":"nobody"}"#, r#"{"input":"hai","language":"fr"}"#, r#"{"input":"hai","format":"mp3"}"#,
        r#"{"input":"hai","speed":9}"#, r#"{"input":"hai","pitch":-50}"#, r#"{"input":"hai","style":"no such style"}"#, r#"{"input":"hai","emotion":"no such style"}"#, r#"{"input":"hai","speed":"fast"}"#,
    ] {
        for p in [SPEECH, STREAM] {
            let (s, _, b) = send(&r, post(p, bad)).await;
            assert!(s.is_client_error(), "{bad}: {s}");
            assert!(serde_json::from_slice::<serde_json::Value>(&b).unwrap()["error"]["message"].is_string());
        }
    }
    let (s, ..) = send(&r, post(SPEECH, &format!(r#"{{"input":"{}"}}"#, "a".repeat(301)))).await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    let (s, ..) = send(&r, post(SPEECH, &format!(r#"{{"input":"{}"}}"#, "a".repeat(90_000)))).await;
    assert_eq!(s, StatusCode::PAYLOAD_TOO_LARGE);
    let (s, ..) = send(&r, post(SPEECH, r#"{"input":"hai","speed":1,"pitch":-2,"pause":0.5,"seed":3,"emotion":"sad","response_format":"pcm"}"#)).await;
    assert_eq!(s, StatusCode::OK);
    drop(r);
    threads.into_iter().for_each(|t| t.join().unwrap());
}

#[tokio::test(flavor = "multi_thread")]
async fn full_queue_and_lost_clients() {
    let Some((r, _threads)) = app(1, 1, None) else { return };
    let long = format!(r#"{{"input":"{}","format":"pcm"}}"#, "Saya suka makan nasi lemak setiap hari. ".repeat(7));
    // two streams whose bodies nobody reads hold both places
    let a = r.clone().oneshot(post(STREAM, &long)).await.unwrap();
    let b = tokio::spawn(r.clone().oneshot(post(STREAM, &long)));
    tokio::time::sleep(Duration::from_millis(100)).await;
    let (s, ..) = send(&r, post(SPEECH, &long)).await;
    assert_eq!(s, StatusCode::SERVICE_UNAVAILABLE);
    // when the clients leave, their places are free again
    drop(a);
    drop(b.await.unwrap().unwrap());
    let (s, ..) = send(&r, post(SPEECH, r#"{"input":"hai"}"#)).await;
    assert_eq!(s, StatusCode::OK);
}

#[tokio::test]
async fn asks_for_the_key() {
    let Some((r, _threads)) = app(1, 1, Some("secret")) else { return };
    let get = |key: Option<&str>| {
        let q = Request::get("/v1/voices");
        key.map_or(Request::get("/v1/voices"), |k| q.header("authorization", format!("Bearer {k}"))).body(Body::empty()).unwrap()
    };
    assert_eq!(send(&r, get(None)).await.0, StatusCode::UNAUTHORIZED);
    assert_eq!(send(&r, get(Some("secreT"))).await.0, StatusCode::UNAUTHORIZED);
    assert_eq!(send(&r, get(Some("secret"))).await.0, StatusCode::OK);
    assert_eq!(send(&r, Request::get("/health").body(Body::empty()).unwrap()).await.0, StatusCode::OK);
}
