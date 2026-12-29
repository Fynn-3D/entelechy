#![warn(missing_docs)]
//! The Player's devices, the sound card and the pads, the pointer held in
//! its window, and the native window loop `entelechy-player` and
//! `entelechy-runner` share.

pub mod audio;
pub mod fatal;
pub mod gamepad;
pub mod pointer;
pub mod sound_worker;
pub mod window;
