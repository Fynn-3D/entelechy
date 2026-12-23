#![warn(missing_docs)]
//! The Player's devices, the sound card and the pads, the pointer held in
//! its window, and the native window loop `entelechy-player` and
//! `entelechy-runner` share.
//!
//! When the optional `studio` feature is enabled, the hardware-independent
//! [`entelechy_studio`] crate (`cmd`, `graph_canvas`, `inspector`, `theme`) is
//! mounted into [`window::WindowRunner`] and re-exported here; standalone
//! `entelechy-runner` and slim builds omit it completely.

pub mod audio;
#[cfg(feature = "studio")]
pub use entelechy_studio::{cmd, graph_canvas, inspector, theme};
pub mod fatal;
pub mod gamepad;
pub mod pointer;
pub mod sound_worker;
pub mod window;
