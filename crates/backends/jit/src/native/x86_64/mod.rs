//! First-party zero-dependency x86-64 + SSE4.1/4.2 native JIT backend
//! (SysV AMD64 on macOS/Linux and Microsoft x64 ABI on Windows).

pub(crate) mod asm;
pub(crate) mod compile;
pub(crate) mod ops;
pub(crate) mod regalloc;
pub(crate) mod simd;
