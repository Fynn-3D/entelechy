//! The IR interpreter.
//!
//! A module compiles once, at prepare, into a flat stream of compact 16-byte
//! word-addressed bytecode instructions that run once per element. Every value
//! lives in a flat stack of 32-bit words at a compile-time offset, in the
//! ABI's element layout: a scalar one word, a vector one per component, a
//! struct its fields in order. Arguments, fields, components and carried
//! values are compile-time aliases; a Field read copies words from a slice
//! the scope lent once; hot execution allocates nothing per element.

mod code;
mod compile;
mod misc;
mod run;

pub(crate) use compile::{Compiled, Program};
pub(crate) use run::{Answers, CALL_RECORDS, Machine};
