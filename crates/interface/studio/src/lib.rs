#![warn(missing_docs)]
//! Hardware-independent Studio UI for Entelechy: the collapsible
//! `CAPSULE | GRAPH | DEBUG | SESSION` Inspector, interactive Houdini-style
//! node graph canvas, tmux/Vim-style command palette, and skins.
//!
//! Renders purely into [`entelechy_session::play::hud::Panel`] buffers over
//! [`entelechy_session::Session`] and [`entelechy_session::play::Play`], with
//! zero windowing, audio, GPU, or third-party crate dependencies.

pub mod cmd;
pub mod dispatch;
pub mod graph_canvas;
pub mod host;
pub mod inspector;
pub mod stage;
pub mod theme;
