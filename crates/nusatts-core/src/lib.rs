//! Numeric kernels, quantised linear layers and the `.ntts` weight container. No native libraries.
pub mod container;
pub mod kernels;
pub mod linear;
pub mod tune;

pub use container::{Container, Writer};
pub use linear::{Linear, Precision};
