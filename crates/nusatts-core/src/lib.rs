//! Numeric kernels, quantised linear layers and the `.ntts` weight container. No native libraries.
pub mod container;
pub mod kernels;
pub mod linear;

pub use container::{Container, Writer};
pub use linear::{Linear, Precision};
