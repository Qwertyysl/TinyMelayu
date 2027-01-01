//! The HTTP service. One copy of the weights, a fixed number of synthesis threads, and a queue of fixed length: when it is full a client gets
//! 503 at once. That, and the limit on a text's length, bound the memory.
mod duplex;

use anyhow::{Context, Result};
use axum::body::{Body, Bytes};
use axum::extract::rejection::JsonRejection;
use axum::extract::{DefaultBodyLimit, Request as HttpRequest, State};
use axum::http::{header, HeaderName, HeaderValue, StatusCode};
use axum::middleware::{self, Next};
use axum::response::{Html, IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use nusatts_audio::{pcm16, wav_bytes, wav_header, SAMPLE_RATE};
use nusatts_inference::{Engine, Request, Scratch, Turn};
use nusatts_phonemizer::Lang;
use serde::Deserialize;
use serde_json::{json, Value};
use std::future::Future;
use std::net::SocketAddr;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::pin::Pin;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::{mpsc as std_mpsc, Arc, Mutex};
use std::task::Poll;
use std::time::{Duration, Instant};
use tokio::sync::{mpsc, oneshot, watch, OwnedSemaphorePermit, Semaphore};

#[derive(Clone, Debug)]
pub struct Config {
    pub listen: SocketAddr,
    /// Synthesis threads: one request each.
    pub workers: usize,
    /// Requests that may wait for a worker.
    pub queue: usize,
    /// Open full-duplex connections.
    pub sessions: usize,
    /// Characters in a request, or waiting on a full-duplex connection.
    pub max_chars: usize,
    /// When set, every path but /health asks for `Authorization: Bearer <key>`.
    pub api_key: Option<String>,
    /// How long running requests may go on after a signal to stop.
    pub grace: Duration,
}

struct Job {
    request: Request,
    reply: Reply,
}

enum Reply {
    Whole(oneshot::Sender<Done>),
    /// Blocks of samples. Unbounded, so that a slow client does not hold a worker; a request's length bounds it.
    Stream(mpsc::UnboundedSender<Vec<u8>>),
    /// The same for a sentence of a full-duplex connection.
    Turn(Turn, mpsc::UnboundedSender<duplex::Piece>),
}

struct Done {
    samples: Vec<f32>,
    took: Duration,
}

pub struct App {
    engine: Arc<Engine>,
    config: Config,
    jobs: Mutex<Option<std_mpsc::Sender<Job>>>,
    /// One permit for each request in the house, kept until its last byte is sent.
    room: Arc<Semaphore>,
    /// One permit for each open full-duplex connection.
    sessions: Arc<Semaphore>,
    /// Turns true when the server should stop.
    stop: watch::Sender<bool>,
    busy: Arc<AtomicUsize>,
    started: Instant,
}

/// What a request to either speech path holds. Field names follow OpenAI's API, which many clients speak.
#[derive(Deserialize)]
struct Speech {
    input: String,
    #[serde(default, alias = "response_format")]
    format: Option<String>,
    #[serde(flatten)]
    options: Options,
}

/// How to speak.
#[derive(Deserialize)]
struct Options {
    #[serde(default)]
    language: Option<String>,
    #[serde(default)]
    voice: Option<String>,
    #[serde(default, alias = "emotion")]
    style: Option<String>,
    speed: Option<f32>,
    /// Semitones.
    pitch: Option<f32>,
    /// Silence between sentences, times the usual.
    pause: Option<f32>,
    seed: Option<u64>,
}

impl Options {
    fn request(self, text: String) -> Result<Request, Failure> {
        let d = Request::default();
        Ok(Request {
            text,
            lang: self.language.as_deref().unwrap_or("ms").parse::<Lang>().map_err(bad)?,
            voice: self.voice.unwrap_or(d.voice),
            style: self.style,
            speed: self.speed.unwrap_or(d.speed),
            pitch: self.pitch.unwrap_or(d.pitch),
            pause: self.pause.unwrap_or(d.pause),
            seed: self.seed.unwrap_or(d.seed),
        })
    }
}

struct Failure(StatusCode, String);

impl IntoResponse for Failure {
    fn into_response(self) -> Response {
        let mut r = (self.0, Json(json!({"error": {"message": self.1, "type": if self.0.is_client_error() { "invalid_request_error" } else { "server_error" }}}))).into_response();
        if self.0 == StatusCode::SERVICE_UNAVAILABLE {
            r.headers_mut().insert(header::RETRY_AFTER, HeaderValue::from_static("1"));
        }
        r
    }
}

fn bad(m: impl Into<String>) -> Failure {
    Failure(StatusCode::BAD_REQUEST, m.into())
}

#[derive(Clone, Copy, PartialEq)]
enum Format {
    Wav,
    Pcm,
}

impl Format {
    fn mime(self) -> HeaderValue {
        HeaderValue::from_static(match self {
            Format::Wav => "audio/wav",
            Format::Pcm => "audio/pcm",
        })
    }
}

/// Starts the worker threads. They end when the app's job sender is dropped.
fn start_workers(n: usize, engine: &Arc<Engine>, busy: &Arc<AtomicUsize>, jobs: std_mpsc::Receiver<Job>) -> Result<Vec<std::thread::JoinHandle<()>>> {
    let jobs = Arc::new(Mutex::new(jobs));
    (0..n)
        .map(|i| {
            let (engine, jobs, busy) = (engine.clone(), jobs.clone(), busy.clone());
            let run = move || {
                let mut s = Scratch::default();
                loop {
                    let job = jobs.lock().unwrap_or_else(|p| p.into_inner()).recv();
                    let Ok(job) = job else { return };
                    busy.fetch_add(1, Relaxed);
                    // a bug met by one text must not take the worker down with it: the client gets an error, the next one is served
                    if catch_unwind(AssertUnwindSafe(|| speak(&engine, job, &mut s))).is_err() {
                        s = Scratch::default();
                    }
                    busy.fetch_sub(1, Relaxed);
                }
            };
            std::thread::Builder::new().name(format!("speech-{i}")).spawn(run).context("cannot start a worker thread")
        })
        .collect()
}

fn speak(engine: &Engine, job: Job, s: &mut Scratch) {
    let start = Instant::now();
    // checked when the request came in; a client that has left is not served
    if let Reply::Turn(mut turn, tx) = job.reply {
        let Ok(spoken) = engine.prepare_next(&job.request, &turn) else { return };
        if !tx.is_closed() && spoken.stream_next(0.16, 0.32, &mut turn, s, |w| tx.send(duplex::Piece::Sound(pcm16(w))).is_ok()) {
            let _ = tx.send(duplex::Piece::End(turn));
        }
        return;
    }
    let Ok(spoken) = engine.prepare(&job.request) else { return };
    match job.reply {
        Reply::Turn(..) => {}
        Reply::Whole(tx) => {
            if let Some(samples) = spoken.whole(s, || !tx.is_closed()) {
                let _ = tx.send(Done { samples, took: start.elapsed() });
            }
        }
        Reply::Stream(tx) => {
            if !tx.is_closed() {
                spoken.stream(0.16, 0.32, s, |w| tx.send(pcm16(w)).is_ok());
            }
        }
    }
}

impl App {
    /// The app and its worker threads.
    pub fn start(engine: Engine, config: Config) -> Result<(Arc<Self>, Vec<std::thread::JoinHandle<()>>)> {
        anyhow::ensure!(config.workers > 0, "at least one worker is needed");
        let (engine, busy) = (Arc::new(engine), Arc::new(AtomicUsize::new(0)));
        let (tx, rx) = std_mpsc::channel();
        let threads = start_workers(config.workers, &engine, &busy, rx)?;
        let room = Arc::new(Semaphore::new(config.workers + config.queue));
        let sessions = Arc::new(Semaphore::new(config.sessions));
        Ok((Arc::new(Self { engine, room, sessions, stop: watch::Sender::new(false), config, jobs: Mutex::new(Some(tx)), busy, started: Instant::now() }), threads))
    }

    fn check(&self, body: Result<Json<Speech>, JsonRejection>) -> Result<(Request, Format), Failure> {
        let Json(b) = body.map_err(|e| Failure(e.status(), e.body_text()))?;
        let format = match b.format.as_deref().unwrap_or("wav") {
            "wav" => Format::Wav,
            "pcm" => Format::Pcm,
            f => return Err(bad(format!("format {f:?} is not supported: wav or pcm (16-bit little-endian mono at {SAMPLE_RATE} Hz)"))),
        };
        let n = b.input.chars().count();
        if n > self.config.max_chars {
            return Err(bad(format!("input has {n} characters; this server takes {} at a time", self.config.max_chars)));
        }
        let request = b.options.request(b.input)?;
        self.engine.prepare(&request).map_err(bad)?;
        Ok((request, format))
    }

    fn submit(&self, request: Request, reply: Reply) -> Result<OwnedSemaphorePermit, Failure> {
        let permit = self.room.clone().try_acquire_owned().map_err(|_| Failure(StatusCode::SERVICE_UNAVAILABLE, "all workers are busy and the queue is full: try again soon".into()))?;
        self.send(Job { request, reply })?;
        Ok(permit)
    }

    /// Requests in the house, spoken or waiting.
    fn inside(&self) -> usize {
        self.config.workers + self.config.queue - self.room.available_permits()
    }

    /// To the workers. The caller holds a permit.
    fn send(&self, job: Job) -> Result<(), Failure> {
        let stopped = || Failure(StatusCode::SERVICE_UNAVAILABLE, "the server is stopping".into());
        self.jobs.lock().unwrap_or_else(|p| p.into_inner()).as_ref().ok_or_else(stopped)?.send(job).map_err(|_| stopped())
    }

    /// Tells the full-duplex connections to end, and waits until they have: each ends the sentences it was given.
    pub async fn end_sessions(&self) {
        self.stop.send_replace(true);
        let _ = self.sessions.acquire_many(self.config.sessions as u32).await;
    }

    /// No more jobs: the workers finish what is queued and end.
    fn close(&self) {
        self.jobs.lock().unwrap_or_else(|p| p.into_inner()).take();
    }
}

/// The body of an answer. It holds the request's place in the house until it is sent or the client leaves.
struct Blocks {
    first: Option<Bytes>,
    rest: Option<mpsc::UnboundedReceiver<Vec<u8>>>,
    _permit: OwnedSemaphorePermit,
}

impl Blocks {
    fn body(self) -> Body {
        Body::new(self)
    }
}

impl axum::body::HttpBody for Blocks {
    type Data = Bytes;
    type Error = std::convert::Infallible;

    fn poll_frame(mut self: Pin<&mut Self>, cx: &mut std::task::Context<'_>) -> Poll<Option<Result<http_body::Frame<Bytes>, Self::Error>>> {
        if let Some(b) = self.first.take() {
            return Poll::Ready(Some(Ok(http_body::Frame::data(b))));
        }
        match &mut self.rest {
            Some(rx) => rx.poll_recv(cx).map(|b| b.map(|b| Ok(http_body::Frame::data(b.into())))),
            None => Poll::Ready(None),
        }
    }
}

async fn speech(State(app): State<Arc<App>>, body: Result<Json<Speech>, JsonRejection>) -> Result<Response, Failure> {
    let (request, format) = app.check(body)?;
    let (tx, rx) = oneshot::channel();
    let permit = app.submit(request, Reply::Whole(tx))?;
    let done = rx.await.map_err(|_| Failure(StatusCode::INTERNAL_SERVER_ERROR, "the synthesis failed".into()))?;
    let seconds = done.samples.len() as f64 / SAMPLE_RATE as f64;
    let bytes = if format == Format::Wav { wav_bytes(&done.samples) } else { pcm16(&done.samples) };
    let length = bytes.len();
    let mut r = Blocks { first: Some(bytes.into()), rest: None, _permit: permit }.body().into_response();
    let h = r.headers_mut();
    h.insert(header::CONTENT_TYPE, format.mime());
    h.insert(header::CONTENT_LENGTH, length.into());
    for (k, v) in [("x-audio-seconds", format!("{seconds:.3}")), ("x-synthesis-seconds", format!("{:.3}", done.took.as_secs_f64()))] {
        h.insert(HeaderName::from_static(k), HeaderValue::from_str(&v).expect("a number is a valid header"));
    }
    Ok(r)
}

async fn speech_stream(State(app): State<Arc<App>>, body: Result<Json<Speech>, JsonRejection>) -> Result<Response, Failure> {
    let (request, format) = app.check(body)?;
    let (tx, mut rx) = mpsc::unbounded_channel();
    let permit = app.submit(request, Reply::Stream(tx))?;
    // the status line waits for the first sound, so that a failure can still be told
    let first = rx.recv().await.ok_or_else(|| Failure(StatusCode::INTERNAL_SERVER_ERROR, "the synthesis failed".into()))?;
    let head: &[u8] = if format == Format::Wav { &wav_header(None) } else { &[] };
    let mut r = Blocks { first: Some([head, &first].concat().into()), rest: Some(rx), _permit: permit }.body().into_response();
    r.headers_mut().insert(header::CONTENT_TYPE, format.mime());
    r.headers_mut().insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    Ok(r)
}

async fn health(State(app): State<Arc<App>>) -> Json<Value> {
    let busy = app.busy.load(Relaxed);
    let inside = app.inside();
    Json(json!({"status": "ok", "version": env!("CARGO_PKG_VERSION"), "uptime_seconds": app.started.elapsed().as_secs(), "workers": app.config.workers, "busy": busy, "waiting": inside.saturating_sub(busy), "queue": app.config.queue, "connections": app.config.sessions - app.sessions.available_permits()}))
}

async fn voices(State(app): State<Arc<App>>) -> Json<Value> {
    let e = &app.engine;
    let list: Vec<Value> = e.voices().map(|v| json!({"id": v, "gender": v.rsplit('_').next(), "languages": e.languages(), "styles": e.styles(v)})).collect();
    Json(json!({"voices": list, "sounds": e.sounds(), "synthetic": true}))
}

async fn models(State(app): State<Arc<App>>) -> Json<Value> {
    Json(json!({"object": "list", "data": [{"id": "nusatts", "object": "model", "languages": app.engine.languages(), "sample_rate": SAMPLE_RATE, "about": app.engine.about}]}))
}

async fn authorise(State(app): State<Arc<App>>, r: HttpRequest, next: Next) -> Result<Response, Failure> {
    if let Some(key) = &app.config.api_key {
        // a browser cannot give a WebSocket an Authorization header; what it can give is a protocol name
        let named = || r.headers().get(header::SEC_WEBSOCKET_PROTOCOL)?.to_str().ok()?.split(',').find_map(|p| p.trim().strip_prefix("key.")).map(str::as_bytes);
        let given = r.headers().get(header::AUTHORIZATION).and_then(|v| v.as_bytes().strip_prefix(b"Bearer ")).or_else(named).unwrap_or_default();
        // every byte is compared whatever the first ones are, so that the time taken tells nothing
        let same = given.len() == key.len() && given.iter().zip(key.as_bytes()).fold(0, |d, (a, b)| d | (a ^ b)) == 0;
        if !same {
            return Err(Failure(StatusCode::UNAUTHORIZED, "a valid API key is needed: Authorization: Bearer <key>".into()));
        }
    }
    Ok(next.run(r).await)
}

pub fn router(app: Arc<App>) -> Router {
    let limit = app.config.max_chars * 6 + 4096; // JSON may write a character as \uXXXX
    Router::new()
        .route("/v1/audio/speech", post(speech))
        .route("/v1/audio/speech/stream", post(speech_stream))
        .route("/v1/audio/speech/duplex", get(duplex::duplex))
        .route("/v1/voices", get(voices))
        .route("/v1/models", get(models))
        .layer(middleware::from_fn_with_state(app.clone(), authorise))
        .route("/health", get(health))
        .route("/", get(|| async { Html(include_str!("../demo.html")) }))
        .layer(DefaultBodyLimit::max(limit))
        .with_state(app)
}

async fn stop_signal() {
    let ctrl_c = tokio::signal::ctrl_c();
    #[cfg(unix)]
    {
        if let Ok(mut term) = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            tokio::select! { _ = ctrl_c => {}, _ = term.recv() => {} }
            return;
        }
    }
    let _ = ctrl_c.await;
}

/// Serves until SIGTERM or Ctrl-C, then lets running requests end.
pub fn serve(engine: Engine, config: Config) -> Result<()> {
    let (grace, listen) = (config.grace, config.listen);
    let (workers, queue) = (config.workers, config.queue);
    let (app, threads) = App::start(engine, config)?;
    // the network needs little: all real work is on the worker threads
    let rt = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build()?;
    rt.block_on(async {
        let listener = tokio::net::TcpListener::bind(listen).await.with_context(|| format!("cannot listen on {listen}"))?;
        eprintln!("nusatts listens on http://{} ({workers} workers, queue of {queue})", listener.local_addr()?);
        let (told, stop) = oneshot::channel::<()>();
        let ending = app.clone();
        let server = axum::serve(listener, router(app.clone())).with_graceful_shutdown(async move {
            stop_signal().await;
            eprintln!("stopping: running requests may end");
            let _ = told.send(());
            ending.stop.send_replace(true);
        });
        // the server does not wait for connections that became WebSockets
        let all = async {
            server.await?;
            app.end_sessions().await;
            Ok(())
        };
        run_with_grace(all, stop, grace).await
    })?;
    app.close();
    // a request cut off above is noticed by its worker at its next block
    threads.into_iter().for_each(|t| drop(t.join()));
    Ok(())
}

async fn run_with_grace(server: impl Future<Output = std::io::Result<()>>, stop: oneshot::Receiver<()>, grace: Duration) -> Result<()> {
    let late = async {
        let _ = stop.await;
        tokio::time::sleep(grace).await;
    };
    tokio::select! {
        r = server => r.context("the server failed"),
        _ = late => {
            eprintln!("some requests did not end within {} s and were cut off", grace.as_secs());
            Ok(())
        }
    }
}
