//! Consolidated `entelechy-session` integration test harness.
//!
//! Sharing one test executable across these independent modules avoids
//! linking and generating `.dSYM` bundles for 61 separate test binaries on
//! every workspace build. `sources.rs` stays in its own executable because
//! one of its tests changes the process working directory.

mod bench_waits;
mod binds;
mod bundle;
mod checks;
mod clipboard;
mod compile_ahead;
mod composition;
mod counted;
mod cow_and_hash;
mod egraph_and_proof;
mod failing;
mod few;
mod fields_node;
mod files;
mod files_node;
mod font_node;
mod four_peaks;
mod fused_built_ahead;
mod genesis;
mod gpu;
mod grad_node;
mod handed_in;
mod hot_swap;
mod in_flight;
mod large;
mod later;
mod lazy;
mod memory;
mod memory_map;
mod mixed;
mod multiverse;
mod offset;
mod outline;
mod outputs;
mod overlap;
mod own_saves;
mod package;
mod placed;
mod placed_sources;
mod placed_uses;
mod play;
mod pointer;
mod prime;
mod progress;
mod properties;
mod reach;
mod reads;
mod recall;
mod refused;
mod resident;
mod routing;
mod scene_change;
mod scope;
mod show;
mod shown_while_building;
mod tables;
mod tiled_3dgs;
mod turns;
mod typed;
mod unbuilt;
mod unread;
mod unrun;
mod used_documents;
mod waits;
mod warm;
mod wrapping_backends;
mod writes;
