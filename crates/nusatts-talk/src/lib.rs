//! Serves the web page together with a language model and an ear, so that one can talk with the voice: the page speaks, the model answers.
//!
//! Besides the files of the page there are two WebSockets. On both the client speaks first, with a JSON message that holds the password (`key`).
//!
//! * `/chat`: `{key, messages}`; back come `{text}` piece by piece, and `{done: true}`. Closing the connection stops the answer.
//! * `/ear`: `{key}`; then `{ready: true}` comes back, and the client sends 16-bit samples at 16 kHz. `{speech: true or false}` tells at once when
//!   someone starts or stops, `{heard, seconds, ms}` what was said, about half a second after they stop; it is empty when it was a noise. Nothing
//!   of it is kept.
//!
//! There is one answer and one microphone at a time: a newer one ends the one before, which is told `{error: "replaced"}`.
mod files;
mod mind;

use anyhow::Result;
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::{Request, State};
use axum::http::{header, HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use axum::Router;
use files::Files;
use nusatts_ear::{Event, RATE};
pub use nusatts_llm::Message as Line;
use serde::Deserialize;
use serde_json::{json, Value};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc as std_mpsc, Arc, Mutex};
use std::time::Duration;
use tokio::sync::{mpsc, Notify, Semaphore};
use tokio::time::{sleep, timeout, Instant};

/// Who connects must ask within this time.
const LATE: Duration = Duration::from_secs(10);
/// A client that takes nothing for so long is given up.
const STUCK: Duration = Duration::from_secs(30);
const GOODBYE: Duration = Duration::from_secs(1);
/// Makes guessing the password slow.
const WRONG: Duration = Duration::from_secs(1);
const CLIENTS: usize = 16;
const LARGEST: usize = 65536;
const BYTES_A_SECOND: usize = 2 * RATE;
/// A microphone cannot be further ahead of the clock than this.
const AHEAD: usize = 5 * BYTES_A_SECOND;

/// Gets a conversation, and a function that takes the answer piece by piece and returns whether to go on.
pub trait Mind: Send + 'static {
    fn answer(&mut self, messages: &[Line], heard: &mut dyn FnMut(&str) -> bool) -> Result<()>;
    /// A question may come soon.
    fn wake(&mut self) {}
    /// Nothing has come for a while; returns how long it may stay quiet before the next call.
    fn rest(&mut self) -> Option<Duration> {
        None
    }
}
pub use mind::Gemma;

pub type Hears = Box<dyn FnMut(&[f32]) -> Result<Vec<Event>> + Send>;

/// Finds speech in sound, and writes it down.
pub trait Ear: Send + Sync + 'static {
    fn listen(&self) -> Hears;
    fn write(&self, samples: &[f32]) -> Result<String>;
}

/// The ear of `nusatts-ear`.
pub struct Networks {
    detector: Arc<nusatts_ear::Detector>,
    writer: nusatts_ear::Writer,
}

impl Networks {
    pub fn open(dir: &Path, threads: usize) -> Result<Self> {
        Ok(Self { detector: Arc::new(nusatts_ear::Detector::open(dir)?), writer: nusatts_ear::Writer::open(dir, threads)? })
    }
}

impl Ear for Networks {
    fn listen(&self) -> Hears {
        let mut l = self.detector.listen();
        Box::new(move |x| l.hear(x.iter().copied()))
    }
    fn write(&self, samples: &[f32]) -> Result<String> {
        self.writer.write(samples)
    }
}

/// What `/chat` sends.
enum Said {
    Text(String),
    Done,
    Failed,
}

enum Task {
    Wake,
    Answer(Vec<Line>, Arc<AtomicBool>, mpsc::UnboundedSender<Said>),
}

type Writing = (Vec<f32>, mpsc::UnboundedSender<Value>);

pub struct App {
    files: Files,
    key: Option<String>,
    places: Arc<Semaphore>,
    mind: std_mpsc::Sender<Task>,
    ear: Option<(Arc<dyn Ear>, std_mpsc::Sender<Writing>)>,
    /// Who is being answered and who is being heard; told when someone newer comes.
    answering: Mutex<Arc<Notify>>,
    hearing: Mutex<Arc<Notify>>,
}

/// One answer after the other. A question that was given up before its turn costs nothing.
fn think(mut mind: impl Mind, tasks: std_mpsc::Receiver<Task>) {
    let mut quiet = mind.rest();
    loop {
        let task = match quiet {
            Some(d) => tasks.recv_timeout(d),
            None => tasks.recv().map_err(|_| std_mpsc::RecvTimeoutError::Disconnected),
        };
        match task {
            Err(std_mpsc::RecvTimeoutError::Disconnected) => return,
            Err(std_mpsc::RecvTimeoutError::Timeout) => {
                quiet = mind.rest();
                continue;
            }
            Ok(Task::Wake) => mind.wake(),
            Ok(Task::Answer(messages, stop, to)) => {
                if stop.load(Ordering::Relaxed) {
                    continue;
                }
                let r = mind.answer(&messages, &mut |t| !stop.load(Ordering::Relaxed) && (t.is_empty() || to.send(Said::Text(t.into())).is_ok()));
                if let Err(e) = &r {
                    eprintln!("the language model: {e:#}");
                }
                let _ = to.send(if r.is_ok() { Said::Done } else { Said::Failed });
            }
        }
        quiet = mind.rest();
    }
}

impl App {
    /// `name` is how the page calls the model; `key` is asked of everyone who talks (the page itself is open to all).
    pub fn new(dir: &Path, name: &str, key: Option<String>, mind: impl Mind, ear: Option<Arc<dyn Ear>>) -> Result<Arc<Self>> {
        let key = key.filter(|k| !k.is_empty());
        let files = Files::read(dir, json!({"name": name, "key": key.is_some(), "ear": ear.is_some()}))?;
        let (to_mind, tasks) = std_mpsc::channel();
        std::thread::Builder::new().name("mind".into()).spawn(move || think(mind, tasks))?;
        let ear = match ear {
            None => None,
            Some(ear) => {
                let (tx, rx) = std_mpsc::channel::<Writing>();
                let e = ear.clone();
                std::thread::Builder::new().name("writer".into()).spawn(move || {
                    for (samples, to) in rx {
                        if to.is_closed() {
                            continue;
                        }
                        let t = Instant::now();
                        let text = e.write(&samples).unwrap_or_else(|e| {
                            eprintln!("the ear: {e:#}");
                            String::new()
                        });
                        let _ = to.send(json!({"heard": text, "seconds": samples.len() as f32 / RATE as f32, "ms": t.elapsed().as_millis() as u64}));
                    }
                })?;
                Some((ear, tx))
            }
        };
        Ok(Arc::new(Self { files, key, places: Arc::new(Semaphore::new(CLIENTS)), mind: to_mind, ear, answering: Default::default(), hearing: Default::default() }))
    }

    /// The time it takes does not tell how much of the key was right.
    fn allows(&self, given: &str) -> bool {
        let Some(k) = &self.key else { return true };
        given.bytes().zip(k.bytes().cycle()).fold(given.len() ^ k.len(), |a, (x, y)| a | (x ^ y) as usize) == 0
    }
}

pub fn router(app: Arc<App>) -> Router {
    Router::new().route("/chat", get(chat)).route("/ear", get(ear)).fallback(file).with_state(app)
}

async fn file(State(app): State<Arc<App>>, r: Request) -> Response {
    app.files.answer(r.method(), r.uri().path())
}

#[derive(Deserialize, Default)]
struct Ask {
    #[serde(default)]
    key: Value,
    #[serde(default)]
    messages: Value,
}

struct Client(WebSocket);

impl Client {
    /// Whether the client is still there.
    async fn tell(&mut self, v: Value) -> bool {
        self.send(Message::Text(v.to_string().into())).await
    }
    async fn send(&mut self, m: Message) -> bool {
        matches!(timeout(STUCK, self.0.send(m)).await, Ok(Ok(())))
    }
    /// Sound; None when the client has left.
    async fn sound(&mut self) -> Option<axum::body::Bytes> {
        loop {
            match self.0.recv().await {
                Some(Ok(Message::Binary(b))) => return Some(b),
                Some(Ok(Message::Close(_))) => {
                    // the answer to it goes out with the next look
                    let _ = timeout(GOODBYE, self.0.recv()).await;
                    return None;
                }
                Some(Err(_)) | None => return None,
                Some(Ok(_)) => {}
            }
        }
    }
    /// Says goodbye and waits for the answer: with something of the client's still unread, the connection would break instead of end.
    async fn close(&mut self) {
        if self.send(Message::Close(None)).await {
            let _ = timeout(GOODBYE, async { while matches!(self.0.recv().await, Some(Ok(_))) {} }).await;
        }
    }
    async fn gone(&mut self) {
        while self.sound().await.is_some() {}
    }
}

async fn open<F: std::future::Future<Output = ()> + Send + 'static>(app: Arc<App>, headers: HeaderMap, ws: WebSocketUpgrade, way: fn(Arc<App>, Client, Ask) -> F) -> Response {
    // a browser lets any page open a WebSocket to any address, this machine's own included; without a password only our own page may
    let text = |h| headers.get(h).map(|v| v.to_str().unwrap_or_default());
    if let (None, Some(origin)) = (&app.key, text(header::ORIGIN)) {
        if origin.split_once("://").map(|(_, h)| h) != text(header::HOST) {
            return StatusCode::FORBIDDEN.into_response();
        }
    }
    let Ok(place) = app.places.clone().try_acquire_owned() else { return StatusCode::SERVICE_UNAVAILABLE.into_response() };
    ws.max_message_size(LARGEST).max_frame_size(LARGEST).on_upgrade(move |socket| async move {
        let _place = place;
        let mut c = Client(socket);
        let first = timeout(LATE, async {
            loop {
                match c.0.recv().await {
                    Some(Ok(Message::Text(t))) => return Some(serde_json::from_str::<Ask>(&t).unwrap_or_default()),
                    Some(Ok(Message::Binary(_))) => return Some(Ask::default()),
                    Some(Ok(Message::Close(_)) | Err(_)) | None => return None,
                    Some(Ok(_)) => {}
                }
            }
        });
        let Ok(ask) = first.await else {
            c.close().await;
            return;
        };
        let Some(ask) = ask else { return };
        if !app.allows(ask.key.as_str().unwrap_or_default()) {
            sleep(WRONG).await;
            c.tell(json!({"error": "key"})).await;
            c.close().await;
            return;
        }
        way(app, c, ask).await;
    })
}

async fn chat(State(app): State<Arc<App>>, headers: HeaderMap, ws: WebSocketUpgrade) -> Response {
    open(app, headers, ws, answer).await
}

async fn ear(State(app): State<Arc<App>>, headers: HeaderMap, ws: WebSocketUpgrade) -> Response {
    if app.ear.is_none() {
        return StatusCode::NOT_FOUND.into_response();
    }
    open(app, headers, ws, hear).await
}

/// A conversation of a sensible size.
fn lines(v: &Value) -> Option<Vec<Line>> {
    let all = v.as_array().filter(|a| (1..=20).contains(&a.len()))?;
    let (mut out, mut long) = (vec![], 0);
    for m in all {
        let (role, content) = (m.get("role")?.as_str()?, m.get("content")?.as_str()?);
        long += content.encode_utf16().count();
        if !["system", "user", "assistant"].contains(&role) || long > 8000 {
            return None;
        }
        out.push(Line { role: role.into(), content: content.into() });
    }
    Some(out)
}

/// Takes the place of whoever had it.
fn take(place: &Mutex<Arc<Notify>>) -> Arc<Notify> {
    let me = Arc::new(Notify::new());
    std::mem::replace(&mut *place.lock().unwrap(), me.clone()).notify_one();
    me
}

/// Says stop when it goes, however that happens.
struct Stop(Arc<AtomicBool>);

impl Drop for Stop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

async fn answer(app: Arc<App>, mut c: Client, ask: Ask) {
    if let Some(messages) = lines(&ask.messages) {
        let replaced = take(&app.answering);
        let (tx, mut rx) = mpsc::unbounded_channel();
        let stop = Stop(Arc::default());
        let _ = app.mind.send(Task::Answer(messages, stop.0.clone(), tx));
        loop {
            let said = tokio::select! {
                _ = c.gone() => return,
                _ = replaced.notified() => json!({"error": "replaced"}),
                s = rx.recv() => match s {
                    Some(Said::Text(t)) => {
                        if !c.tell(json!({"text": t})).await {
                            return;
                        }
                        continue;
                    }
                    Some(Said::Done) => json!({"done": true}),
                    Some(Said::Failed) | None => json!({"error": "failed"}),
                },
            };
            drop(stop);
            c.tell(said).await;
            break;
        }
    } else {
        c.tell(json!({"error": "bad"})).await;
    }
    c.close().await;
}

async fn hear(app: Arc<App>, mut c: Client, _: Ask) {
    let Some((ear, writer)) = &app.ear else { return };
    let replaced = take(&app.hearing);
    let _ = app.mind.send(Task::Wake);
    let (tx, mut rx) = mpsc::unbounded_channel();
    let (sound, sounds) = std_mpsc::channel::<axum::body::Bytes>();
    let (mut hears, writer) = (ear.listen(), writer.clone());
    // ends with `sound`
    std::thread::spawn(move || {
        for b in sounds {
            let x: Vec<f32> = b.chunks_exact(2).map(|b| i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.0).collect();
            match hears(&x) {
                Ok(events) => events.into_iter().for_each(|e| {
                    let _ = match e {
                        Event::Speech(s) => tx.send(json!({"speech": s})).is_ok(),
                        Event::Said(x) => writer.send((x, tx.clone())).is_ok(),
                    };
                }),
                Err(e) => return eprintln!("the ear: {e:#}"),
            }
        }
    });
    if !c.tell(json!({"ready": true})).await {
        return;
    }
    let (start, mut got) = (Instant::now(), 0);
    loop {
        tokio::select! {
            b = c.sound() => {
                let Some(b) = b else { return };
                got += b.len();
                if got > AHEAD + (start.elapsed().as_secs_f64() * BYTES_A_SECOND as f64) as usize || sound.send(b).is_err() {
                    break; // not a microphone, or the ear has failed
                }
            }
            Some(v) = rx.recv() => if !c.tell(v).await { return },
            _ = replaced.notified() => {
                c.tell(json!({"error": "replaced"})).await;
                break;
            }
        }
    }
    c.close().await;
}
