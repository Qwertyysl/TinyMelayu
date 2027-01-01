//! One WebSocket on which text comes in while speech goes out, and which can be interrupted at any time. Text may arrive in pieces of any
//! size, as a language model writes it; each sentence is spoken as soon as it is certain to be one. The protocol is in docs/api.md.
use crate::{bad, App, Failure, Job, Reply};
use axum::extract::ws::{close_code, CloseFrame, Message, WebSocket, WebSocketUpgrade};
use axum::extract::State;
use axum::http::{header, HeaderMap, StatusCode};
use axum::response::Response;
use nusatts_audio::SAMPLE_RATE;
use nusatts_inference::{Engine, Request, Turn};
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::{mpsc, OwnedSemaphorePermit};
use tokio::time::{interval_at, sleep_until, timeout, Instant};

/// A connection on which nothing was said or asked for so long is closed.
const IDLE: Duration = Duration::from_secs(300);
/// Keeps proxies from closing a quiet connection.
const PING: Duration = Duration::from_secs(25);
/// A client that takes nothing for so long is given up.
const STUCK: Duration = Duration::from_secs(30);
/// While workers are scarce, a client with more sound than this still to play lets others go first.
const AHEAD: Duration = Duration::from_secs(1);
/// Messages that may wait behind the sentence being spoken.
const MOST_MESSAGES: usize = 10_000;

/// What a worker sends while it speaks.
pub(crate) enum Piece {
    Sound(Vec<u8>),
    /// The sentence is complete; the turn can go on.
    End(Turn),
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum Command {
    Config(crate::Options),
    Text { text: String },
    Flush,
    Interrupt,
}

/// What was asked for and not begun, in order.
enum Step {
    Config(Request),
    Text(String),
    Flush,
}

enum Work {
    None,
    /// For a place in the house.
    Waiting(Pin<Box<dyn Future<Output = OwnedSemaphorePermit> + Send>>, Box<Request>, bool /* last */),
    /// `last`: the sentence ends its turn.
    Speaking { rx: mpsc::UnboundedReceiver<Piece>, _permit: OwnedSemaphorePermit, last: bool },
}

enum Event {
    Place(OwnedSemaphorePermit),
    Piece(Option<Piece>),
}

impl Work {
    /// Safe to drop and call again.
    async fn next(&mut self) -> Event {
        match self {
            Work::None => std::future::pending().await,
            Work::Waiting(place, ..) => Event::Place(place.await),
            Work::Speaking { rx, .. } => Event::Piece(rx.recv().await),
        }
    }
}

/// Why a connection ends.
enum End {
    /// The client has left.
    Gone,
    Close(u16, &'static str),
}

struct Session {
    app: Arc<App>,
    socket: WebSocket,
    config: Request,
    steps: VecDeque<Step>,
    /// Characters in `steps` and `text`.
    unspoken: usize,
    text: String,
    work: Work,
    turn: Turn,
    /// Number of the turn, from 1.
    number: u64,
    /// Sentences and samples sent in this turn.
    sentences: usize,
    samples: usize,
    /// When a client that plays everything as it comes will have played all.
    played: Instant,
}

pub(crate) async fn duplex(State(app): State<Arc<App>>, headers: HeaderMap, ws: WebSocketUpgrade) -> Result<Response, Failure> {
    // a browser lets any page open a WebSocket to any address, this machine's own included; without a key only our own page may
    let host = headers.get(header::HOST).and_then(|h| h.to_str().ok()).unwrap_or_default();
    if let (None, Some(origin)) = (&app.config.api_key, headers.get(header::ORIGIN)) {
        let from = origin.to_str().unwrap_or_default();
        if from.split_once("://").map(|(_, h)| h) != Some(host) {
            return Err(Failure(StatusCode::FORBIDDEN, format!("pages of {from:?} may not use this server unless it asks for an API key")));
        }
    }
    let place = app.sessions.clone().try_acquire_owned().map_err(|_| Failure(StatusCode::SERVICE_UNAVAILABLE, "too many open connections".into()))?;
    let limit = app.config.max_chars * 6 + 4096;
    Ok(ws.protocols(["nusatts"]).max_message_size(limit).max_frame_size(limit).on_upgrade(move |socket| async move {
        let config = Request::default();
        let mut s = Session { app, socket, config, steps: VecDeque::new(), unspoken: 0, text: String::new(), work: Work::None, turn: Turn::default(), number: 1, sentences: 0, samples: 0, played: Instant::now() };
        if let End::Close(code, reason) = s.run().await {
            let _ = timeout(Duration::from_secs(2), s.socket.send(Message::Close(Some(CloseFrame { code, reason: reason.into() })))).await;
        }
        drop(place);
    }))
}

impl Session {
    async fn run(&mut self) -> End {
        match self.serve().await {
            Ok(never) => match never {},
            Err(end) => end,
        }
    }

    async fn serve(&mut self) -> Result<std::convert::Infallible, End> {
        self.tell(json!({"type": "ready", "sample_rate": SAMPLE_RATE, "encoding": "pcm_s16le", "channels": 1, "voices": self.app.engine.voices().collect::<Vec<_>>()})).await?;
        let mut stop = self.app.stop.subscribe();
        let mut ping = interval_at(Instant::now() + PING, PING);
        let mut last = Instant::now();
        loop {
            let resting = matches!(self.work, Work::None);
            if resting && *stop.borrow() {
                return Err(End::Close(close_code::AWAY, "the server is stopping"));
            }
            tokio::select! {
                biased; // a word from the client, such as an interruption, goes before more sound
                m = self.socket.recv() => match m {
                    Some(Ok(Message::Text(t))) => {
                        last = Instant::now();
                        self.hear(t.as_str()).await?;
                    }
                    Some(Ok(Message::Binary(_))) => self.complain("messages are JSON text; this service speaks, it does not listen to audio").await?,
                    Some(Ok(Message::Ping(_) | Message::Pong(_))) => {}
                    Some(Ok(Message::Close(_)) | Err(_)) | None => return Err(End::Gone),
                },
                e = self.work.next() => {
                    last = Instant::now();
                    self.go_on(e).await?;
                }
                r = stop.changed(), if !*stop.borrow() => if r.is_err() { return Err(End::Close(close_code::AWAY, "the server is stopping")) },
                _ = ping.tick() => self.send(Message::Ping(Default::default())).await?,
                _ = sleep_until(last + IDLE), if resting => return Err(End::Close(close_code::NORMAL, "nothing happened for five minutes")),
            }
        }
    }

    async fn send(&mut self, m: Message) -> Result<(), End> {
        match timeout(STUCK, self.socket.send(m)).await {
            Ok(Ok(())) => Ok(()),
            _ => Err(End::Gone),
        }
    }

    async fn tell(&mut self, v: Value) -> Result<(), End> {
        self.send(Message::Text(v.to_string().into())).await
    }

    async fn complain(&mut self, m: &str) -> Result<(), End> {
        self.tell(json!({"type": "error", "turn": self.number, "message": m})).await
    }

    async fn hear(&mut self, message: &str) -> Result<(), End> {
        let step = match serde_json::from_str(message) {
            Err(e) => return self.complain(&format!("not understood: {e}")).await,
            Ok(Command::Interrupt) => {
                // dropping the channel stops the worker at its next block; what it had sent goes with it
                self.work = Work::None;
                self.steps.clear();
                self.text.clear();
                self.unspoken = 0;
                self.played = Instant::now();
                let (turn, seconds) = (self.number, self.seconds());
                self.new_turn();
                return self.tell(json!({"type": "interrupted", "turn": turn, "sent_seconds": seconds})).await;
            }
            Ok(Command::Config(o)) => match o.request("a".into()).and_then(|r| self.app.engine.prepare(&r).map(|_| r).map_err(bad)) {
                Ok(r) => Step::Config(r),
                Err(e) => return self.complain(&e.1).await,
            },
            Ok(Command::Text { text }) => {
                let (n, most) = (text.chars().count(), self.app.config.max_chars);
                if self.unspoken + n > most {
                    return self.complain(&format!("this text was left out: {} characters wait to be spoken, and {most} is the most", self.unspoken)).await;
                }
                Step::Text(text)
            }
            Ok(Command::Flush) => Step::Flush,
        };
        if self.steps.len() >= MOST_MESSAGES {
            return self.complain("this message was left out: too many wait").await;
        }
        if let Step::Text(t) = &step {
            self.unspoken += t.chars().count();
        }
        self.steps.push_back(step);
        self.advance().await
    }

    /// Begins the next sentence if none is being spoken and one is complete.
    async fn advance(&mut self) -> Result<(), End> {
        while matches!(self.work, Work::None) {
            if let Some(n) = Engine::first_sentence(&self.text) {
                let sentence: String = self.text.drain(..n).collect();
                self.begin(sentence, false).await?;
                continue;
            }
            match self.steps.pop_front() {
                None => break,
                Some(Step::Text(t)) => self.text.push_str(&t),
                Some(Step::Config(r)) => {
                    self.config = r;
                    self.turn = Turn::default();
                }
                Some(Step::Flush) => {
                    let rest = std::mem::take(&mut self.text);
                    if !self.begin(rest, true).await? {
                        self.done().await?;
                    }
                }
            }
        }
        Ok(())
    }

    /// Whether there was something to say.
    async fn begin(&mut self, text: String, last: bool) -> Result<bool, End> {
        self.unspoken = self.unspoken.saturating_sub(text.chars().count());
        let r = Request { text, ..self.config.clone() };
        // the voice and the rest were checked before, so this can only be a text without words, such as a lone dash
        if self.app.engine.prepare_next(&r, &self.turn).is_err() {
            return Ok(false);
        }
        self.work = Work::Waiting(Box::pin(place(self.app.clone(), self.played.checked_sub(AHEAD))), Box::new(r), last);
        Ok(true)
    }

    async fn go_on(&mut self, e: Event) -> Result<(), End> {
        match (e, std::mem::replace(&mut self.work, Work::None)) {
            (Event::Place(permit), Work::Waiting(_, request, last)) => {
                let (tx, rx) = mpsc::unbounded_channel();
                let event = json!({"type": "sentence", "turn": self.number, "index": self.sentences, "text": request.text.trim(), "start": self.seconds()});
                let reply = Reply::Turn(std::mem::take(&mut self.turn), tx);
                if self.app.send(Job { request: *request, reply }).is_err() {
                    return Err(End::Close(close_code::AWAY, "the server is stopping"));
                }
                self.work = Work::Speaking { rx, _permit: permit, last };
                self.sentences += 1;
                self.tell(event).await
            }
            (Event::Piece(Some(Piece::Sound(b))), work) => {
                self.work = work;
                self.samples += b.len() / 2;
                self.played = self.played.max(Instant::now()) + Duration::from_secs_f64(b.len() as f64 / 2.0 / SAMPLE_RATE as f64);
                self.send(Message::Binary(b.into())).await
            }
            (Event::Piece(end), Work::Speaking { last, .. }) => {
                match end {
                    Some(Piece::End(turn)) => self.turn = turn,
                    _ => self.complain("the synthesis of a sentence failed").await?,
                }
                if last {
                    self.done().await?;
                }
                self.advance().await
            }
            _ => Ok(()),
        }
    }

    async fn done(&mut self) -> Result<(), End> {
        let event = json!({"type": "done", "turn": self.number, "seconds": self.seconds()});
        self.new_turn();
        self.tell(event).await
    }

    fn new_turn(&mut self) {
        (self.turn, self.sentences, self.samples) = (Turn::default(), 0, 0);
        self.number += 1;
    }

    fn seconds(&self) -> f64 {
        (self.samples as f64 / SAMPLE_RATE as f64 * 1000.0).round() / 1000.0
    }
}

/// A connection holds a place only while it speaks. It takes one when a worker is idle, and no later than at `due`, when its client begins to
/// run out of sound. The number of connections bounds the waiting.
async fn place(app: Arc<App>, due: Option<Instant>) -> OwnedSemaphorePermit {
    while due.is_some_and(|t| Instant::now() < t) && app.inside() >= app.config.workers {
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    app.room.clone().acquire_owned().await.expect("the semaphore is never closed")
}
