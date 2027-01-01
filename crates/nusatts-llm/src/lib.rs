//! Gemma 4 E2B on a CPU, in Rust: reads a GGUF file with `Q4_0` layers, such as Google's own or the one that [`trim`] makes.
//!
//! Made for little memory at full speed. The layers are laid out for the processor while they are read, so there is one copy of them and not
//! two. The tables with a row for each word piece stay on disk: an answer needs a few hundred rows of 7 KB.
mod chat;
mod gguf;
mod kernels;
mod matrix;
mod model;
mod team;
#[cfg(test)]
mod tests;
mod trim;
mod words;

pub use chat::{Llm, Message, Options};
pub use trim::trim;
