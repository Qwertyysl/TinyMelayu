//! The engine for a web page. Plain functions on numbers, so that no generator of bindings is needed; site/worker.js is the other side.
//!
//! Text and bytes go in through [`alloc`]; what a function has to say is left in a buffer that [`reply`] and [`reply_len`] point at. Sound
//! comes out of [`speak`] through the imported `emit`, block by block. A page has one worker and this has one state.
#![cfg(target_arch = "wasm32")]
use nusatts_core::Container;
use nusatts_inference::{Engine, Request, Scratch, Turn};
use nusatts_phonemizer::Lang;
use serde::Deserialize;
use serde_json::json;
use std::cell::RefCell;

#[link(wasm_import_module = "page")]
extern "C" {
    /// Samples at 24 kHz. Returns 0 to stop.
    fn emit(samples: *const f32, n: usize) -> i32;
}

/// Seconds in the first block of a turn, and in the others.
const BLOCKS: (f32, f32) = (0.16, 0.32);

#[derive(Default)]
struct State {
    engine: Option<Engine>,
    scratch: Scratch,
    request: Request,
    turn: Turn,
    /// Nothing of this turn was spoken yet.
    fresh: bool,
    whole: bool,
    /// Text not spoken yet.
    text: String,
    reply: Vec<u8>,
}

thread_local!(static STATE: RefCell<State> = RefCell::default());

#[derive(Deserialize)]
struct Config {
    language: String,
    voice: String,
    style: Option<String>,
    speed: f32,
    pitch: f32,
    pause: f32,
    seed: u64,
    /// Speak the first sentence as the first of several, where more text follows it by the time it is taken.
    whole: bool,
}

/// Runs `f`, keeps what it says, and returns 1, or 0 after an error.
fn answer(f: impl FnOnce(&mut State) -> Result<String, String>) -> i32 {
    STATE.with_borrow_mut(|s| {
        let r = f(s);
        let ok = r.is_ok() as i32;
        s.reply = r.unwrap_or_else(|e| e).into_bytes();
        ok
    })
}

/// Memory for `n` bytes, which the function they are passed to takes over.
#[no_mangle]
pub extern "C" fn alloc(n: usize) -> *mut u8 {
    Box::into_raw(vec![0u8; n].into_boxed_slice()).cast()
}

/// # Safety
/// `p` came from `alloc(n)` and is not used again.
unsafe fn take(p: *mut u8, n: usize) -> Vec<u8> {
    Box::from_raw(std::ptr::slice_from_raw_parts_mut(p, n)).into_vec()
}

#[no_mangle]
pub extern "C" fn reply() -> *const u8 {
    STATE.with_borrow(|s| s.reply.as_ptr())
}

#[no_mangle]
pub extern "C" fn reply_len() -> usize {
    STATE.with_borrow(|s| s.reply.len())
}

/// Takes the model file. Says what it can do, as JSON.
///
/// # Safety
/// `p` came from `alloc(n)`.
#[no_mangle]
pub unsafe extern "C" fn load(p: *mut u8, n: usize) -> i32 {
    let b = take(p, n);
    answer(|s| {
        let e = Container::from_bytes(b).and_then(Engine::from_container).map_err(|e| format!("{e:#}"))?;
        let voices: serde_json::Map<_, _> = e.voices().map(|v| (v.to_string(), json!(e.styles(v)))).collect();
        let out = json!({"voices": voices, "languages": e.languages(), "sounds": e.sounds(), "about": e.about}).to_string();
        s.engine = Some(e);
        Ok(out)
    })
}

/// Begins a new turn with these settings; whatever was left of the old one is dropped.
///
/// # Safety
/// `p` came from `alloc(n)`.
#[no_mangle]
pub unsafe extern "C" fn begin(p: *mut u8, n: usize) -> i32 {
    let b = take(p, n);
    answer(|s| {
        (s.turn, s.fresh) = (Turn::default(), true);
        s.text.clear();
        let c: Config = serde_json::from_slice(&b).map_err(|e| e.to_string())?;
        s.whole = c.whole;
        let lang: Lang = c.language.parse().map_err(|e| format!("{e}"))?;
        s.request = Request { text: "a".into(), lang, voice: c.voice, style: c.style, speed: c.speed, pitch: c.pitch, pause: c.pause, seed: c.seed };
        s.engine.as_ref().ok_or("no model")?.prepare(&s.request)?;
        Ok(String::new())
    })
}

/// Adds text to the turn.
///
/// # Safety
/// `p` came from `alloc(n)`.
#[no_mangle]
pub unsafe extern "C" fn feed(p: *mut u8, n: usize) -> i32 {
    let b = take(p, n);
    answer(|s| {
        s.text.push_str(&String::from_utf8_lossy(&b));
        Ok(String::new())
    })
}

/// Takes the next sentence and says what it is; nothing if none is certain yet. `all`: no more text will come, so what is there is enough.
#[no_mangle]
pub extern "C" fn next(all: i32) -> i32 {
    answer(|s| {
        let cut = Engine::first_sentence(&s.text).unwrap_or(if all != 0 { s.text.len() } else { 0 });
        let rest = s.text.split_off(cut);
        s.request.text = std::mem::replace(&mut s.text, rest);
        if s.fresh && s.whole && !s.request.text.trim().is_empty() && !s.text.trim().is_empty() {
            s.turn = Turn::of_many();
        }
        Ok(s.request.text.clone())
    })
}

/// Speaks the sentence that [`next`] took.
#[no_mangle]
pub extern "C" fn speak() -> i32 {
    answer(|s| {
        let spoken = s.engine.as_ref().ok_or("no model")?.prepare_next(&s.request, &s.turn)?;
        let first = if std::mem::take(&mut s.fresh) { BLOCKS.0 } else { BLOCKS.1 };
        // SAFETY: the page copies the samples before it returns.
        spoken.stream_next(first, BLOCKS.1, &mut s.turn, &mut s.scratch, |w| unsafe { emit(w.as_ptr(), w.len()) != 0 });
        Ok(String::new())
    })
}
