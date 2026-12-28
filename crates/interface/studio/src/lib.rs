#![warn(missing_docs)]
//! Hardware-independent Studio UI for Entelechy: the collapsible
//! `CAPSULE | GRAPH | DEBUG | SESSION` Inspector, interactive Houdini-style
//! node graph canvas, tmux/Vim-style command palette, and skins.
//!
//! Renders purely into [`entelechy_stage::hud::Panel`] buffers over
//! [`entelechy_session::Session`] and [`entelechy_stage::Play`], with
//! zero windowing, audio, GPU, or third-party crate dependencies.

pub mod cmd;
pub mod compare;
pub mod dispatch;
pub mod field_scope;
pub mod graph_canvas;
pub mod host;
pub mod inspector;
pub mod probe;
pub mod solve_ui;
pub mod stage;
pub mod theme;
