#![warn(missing_docs)]
//! The command line's own commands over an `entelechy-session` session:
//! packages, rendering frames to files, replays, and scaffolding.

pub mod commands;
pub mod help;
pub mod inspect;
pub mod lsp;
pub mod mcp;
mod mcp_capsule;
mod mcp_surface;
mod mcp_tools;
pub mod package;
pub mod pq_cmd;
pub mod render;
/// Replays, owned by the session.
pub use entelechy_session::replay;
pub mod scaffold;
