//! First-party AArch64 (ARMv8-A + NEON) native code generator.

pub(crate) mod asm;
pub(crate) mod compile;
pub(crate) mod ops;
pub(crate) mod regalloc;
pub(crate) mod simd;
