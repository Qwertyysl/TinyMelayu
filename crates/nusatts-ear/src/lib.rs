//! The ear: finds speech in a stream of sound and writes it down. CPU only, in Rust all the way down (the networks run on `rten`).
//!
//! The networks are ONNX files of others: Scicom-intl/Tiny-Malaysian-STT-Transducer (`encoder.int8.onnx`, `decoder.int8.onnx`,
//! `joiner.int8.onnx`, `tokens.txt`) and Silero's voice detector, version 4, as exported by k2-fsa (`silero_vad.onnx`). What goes on around them
//! follows sherpa-onnx, which they were made for.
mod detect;
mod sound;
mod write;

pub use detect::{Detector, Event, Listening};
pub use write::Writer;

/// Samples a second.
pub const RATE: usize = 16000;
