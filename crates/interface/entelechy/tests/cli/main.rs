//! Consolidated `entelechy` CLI integration test harness.
//!
//! `bridges.rs` remains its own executable (`cargo test -p entelechy --test bridges`)
//! so `xtask` runs bridge checks concurrently alongside the rest of the suite.

#[path = "../common/mod.rs"]
mod common;

mod agent;
mod commands;
mod docs;
mod findings;
mod hostile;
mod layers;
mod mcp;
mod owners;
mod protocol;
mod rigs;
mod session;
mod wasm;
