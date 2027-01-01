//! Tiny-TTS inference in Rust: text to waveform, in blocks.
pub mod acoustic;
pub mod compare;
pub mod engine;
pub mod layers;
pub mod rng;
pub mod stream;
pub mod variety;
pub mod vocoder;

pub use engine::{Engine, Request, Spoken, Turn};
pub use layers::Scratch;
