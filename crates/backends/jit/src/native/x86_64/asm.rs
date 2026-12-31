//! First-party zero-dependency x86-64 + SSE4.1/4.2 (+ runtime-dispatched
//! FMA3 & BMI1) machine-code assembler.
//!
//! Emits exact Intel/AMD64 encodings directly into a growable byte buffer with
//! forward/backward `Rel32` branches, RIP-relative `LEA`/`MOVUPS` addressing
//! for inline read-only tables and 128-bit literal pools, and PC-relative
//! `TableRel32` jump tables. Targets the universal x86-64 + SSE4.2 baseline
//! (supported on every modern Intel/AMD CPU and Apple Rosetta 2) and safely
//! enables hardware FMA3 (`VFMADD213SS/SD/PS`) and BMI1 (`TZCNT`) when
//! detected at runtime via `CPUID` + `XGETBV` OSXSAVE verification.

#![allow(dead_code)]

#[cfg(target_arch = "x86_64")]
use std::sync::OnceLock;

/// Runtime-detected x86-64 ISA extensions above the universal SSE4.2 baseline.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct CpuFeatures {
    /// AVX + OSXSAVE XCR0[2:1] enabled by OS.
    pub(crate) avx: bool,
    /// AVX2 + OSXSAVE enabled by OS.
    pub(crate) avx2: bool,
    /// FMA3 (`VFMADD213SS/SD/PS`) + OSXSAVE enabled by OS.
    pub(crate) fma: bool,
    /// BMI1 (`TZCNT`).
    pub(crate) bmi1: bool,
}

/// Target ABI & ISA configuration for x86-64 code generation (host JIT or cross-target AOT).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct X64Target {
    /// Uses Microsoft x64 calling convention (`RCX/RDX/R8/R9`, 32 B shadow space, callee-saved `XMM6..XMM15`).
    pub(crate) win64: bool,
    /// Enabled optional ISA extensions (`AVX2`, `FMA3`, `BMI1`).
    pub(crate) features: CpuFeatures,
}

impl X64Target {
    /// Configuration matching the current host x86-64 machine.
    pub(crate) fn host() -> Self {
        Self {
            win64: cfg!(target_os = "windows"),
            features: CpuFeatures::host(),
        }
    }

    /// Portable baseline x86-64 + SSE4.2 configuration for cross-compiled AOT objects.
    #[cfg_attr(not(feature = "aot-compile"), allow(dead_code))]
    pub(crate) const fn portable(win64: bool) -> Self {
        Self {
            win64,
            features: CpuFeatures {
                avx: false,
                avx2: false,
                fma: false,
                bmi1: false,
            },
        }
    }

    /// Reserved outgoing C-ABI shadow + stack-arg area at `[RSP + 0..outgoing_arg_bytes()]`.
    #[inline]
    pub(crate) const fn outgoing_arg_bytes(self) -> u32 {
        if self.win64 { 96 } else { 0 }
    }
}

impl CpuFeatures {
    /// Detects host x86-64 extensions once via zero-dependency `CPUID` + `XGETBV`.
    pub(crate) fn host() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            static HOST: OnceLock<CpuFeatures> = OnceLock::new();
            *HOST.get_or_init(|| {
                // SAFETY: `CPUID` is mandatory on every x86-64 CPU; `XGETBV` is
                // guarded by CPUID.01H:ECX.OSXSAVE[bit 27].
                unsafe {
                    let leaf0 = core::arch::x86_64::__cpuid(0);
                    let leaf1 = core::arch::x86_64::__cpuid(1);
                    let osxsave = (leaf1.ecx & (1 << 27)) != 0;
                    let avx_bit = (leaf1.ecx & (1 << 28)) != 0;
                    let fma_bit = (leaf1.ecx & (1 << 12)) != 0;
                    let os_avx = if osxsave {
                        let lo: u32;
                        let _hi: u32;
                        core::arch::asm!(
                            "xgetbv",
                            in("ecx") 0u32,
                            out("eax") lo,
                            out("edx") _hi,
                            options(nomem, nostack, preserves_flags),
                        );
                        (lo & 0x6) == 0x6
                    } else {
                        false
                    };
                    let leaf7_ebx = if leaf0.eax >= 7 {
                        core::arch::x86_64::__cpuid_count(7, 0).ebx
                    } else {
                        0
                    };
                    let bmi1 = (leaf7_ebx & (1 << 3)) != 0;
                    let avx2_bit = (leaf7_ebx & (1 << 5)) != 0;
                    let avx = avx_bit && os_avx;
                    Self {
                        avx,
                        avx2: avx && avx2_bit,
                        fma: avx && fma_bit,
                        bmi1,
                    }
                }
            })
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            Self::default()
        }
    }
}

/// 64-bit general-purpose register (`0..=15`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Reg(pub(crate) u8);

impl Reg {
    pub(crate) const RAX: Self = Self(0);
    pub(crate) const RCX: Self = Self(1);
    pub(crate) const RDX: Self = Self(2);
    pub(crate) const RBX: Self = Self(3);
    pub(crate) const RSP: Self = Self(4);
    pub(crate) const RBP: Self = Self(5);
    pub(crate) const RSI: Self = Self(6);
    pub(crate) const RDI: Self = Self(7);
    pub(crate) const R8: Self = Self(8);
    pub(crate) const R9: Self = Self(9);
    pub(crate) const R10: Self = Self(10);
    pub(crate) const R11: Self = Self(11);
    pub(crate) const R12: Self = Self(12);
    pub(crate) const R13: Self = Self(13);
    pub(crate) const R14: Self = Self(14);
    pub(crate) const R15: Self = Self(15);
}

/// 128-bit SSE/XMM register (`0..=15`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Xmm(pub(crate) u8);

impl Xmm {
    pub(crate) const XMM0: Self = Self(0);
    pub(crate) const XMM1: Self = Self(1);
    pub(crate) const XMM2: Self = Self(2);
    pub(crate) const XMM3: Self = Self(3);
    pub(crate) const XMM4: Self = Self(4);
    pub(crate) const XMM5: Self = Self(5);
    pub(crate) const XMM6: Self = Self(6);
    pub(crate) const XMM7: Self = Self(7);
    pub(crate) const XMM8: Self = Self(8);
    pub(crate) const XMM9: Self = Self(9);
    pub(crate) const XMM10: Self = Self(10);
    pub(crate) const XMM11: Self = Self(11);
    pub(crate) const XMM12: Self = Self(12);
    pub(crate) const XMM13: Self = Self(13);
    pub(crate) const XMM14: Self = Self(14);
    pub(crate) const XMM15: Self = Self(15);
}

/// x86-64 condition code (`0x0..=0xF`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum Cc {
    O = 0x0,
    No = 0x1,
    B = 0x2,  // unsigned <
    Ae = 0x3, // unsigned >=
    E = 0x4,  // ==
    Ne = 0x5, // !=
    Be = 0x6, // unsigned <=
    A = 0x7,  // unsigned >
    S = 0x8,  // sign < 0
    Ns = 0x9, // sign >= 0
    P = 0xA,  // parity (unordered / NaN)
    Np = 0xB, // not parity (ordered)
    L = 0xC,  // signed <
    Ge = 0xD, // signed >=
    Le = 0xE, // signed <=
    G = 0xF,  // signed >
}

impl Cc {
    /// Logical complement of this x86-64 condition code (`E <-> Ne`, `L <-> Ge`, `A <-> Be`, ...).
    #[inline]
    pub(crate) const fn invert(self) -> Self {
        match self {
            Self::O => Self::No,
            Self::No => Self::O,
            Self::B => Self::Ae,
            Self::Ae => Self::B,
            Self::E => Self::Ne,
            Self::Ne => Self::E,
            Self::Be => Self::A,
            Self::A => Self::Be,
            Self::S => Self::Ns,
            Self::Ns => Self::S,
            Self::P => Self::Np,
            Self::Np => Self::P,
            Self::L => Self::Ge,
            Self::Ge => Self::L,
            Self::Le => Self::G,
            Self::G => Self::Le,
        }
    }
}

/// SSE4.1 `ROUNDSS`/`ROUNDSD`/`ROUNDPS` rounding mode immediates (suppress precision exc).
pub(crate) mod round_mode {
    pub(crate) const NEAREST: u8 = 0x08;
    pub(crate) const FLOOR: u8 = 0x09;
    pub(crate) const CEIL: u8 = 0x0A;
    pub(crate) const TRUNC: u8 = 0x0B;
}

/// SSE `CMPPS` predicate immediates.
pub(crate) mod cmp_ps {
    pub(crate) const EQ: u8 = 0;
    pub(crate) const LT: u8 = 1;
    pub(crate) const LE: u8 = 2;
    pub(crate) const UNORD: u8 = 3;
    pub(crate) const NEQ: u8 = 4;
    pub(crate) const NLT: u8 = 5;
    pub(crate) const NLE: u8 = 6;
    pub(crate) const ORD: u8 = 7;
}

/// Symbolic code/data label resolved during [`Asm::finish`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Label(u32);

enum Fixup {
    /// 32-bit RIP-relative displacement at `at`: `target - (at + 4)`.
    Rel32 { at: usize, target: Label },
    /// 32-bit table entry at `at`: `target - base`.
    TableRel32 {
        at: usize,
        base: Label,
        target: Label,
    },
}

/// Growable x86-64 machine-code assembler.
pub(crate) struct Asm {
    code: Vec<u8>,
    labels: Vec<Option<usize>>,
    fixups: Vec<Fixup>,
    aot: bool,
    ext_relocs: Vec<crate::native::object::CodeReloc>,
}

impl Asm {
    pub(crate) fn new() -> Self {
        Self {
            code: Vec::with_capacity(4096),
            labels: Vec::new(),
            fixups: Vec::new(),
            aot: false,
            ext_relocs: Vec::new(),
        }
    }

    #[cfg_attr(not(feature = "aot-compile"), allow(dead_code))]
    pub(crate) fn new_aot() -> Self {
        Self {
            code: Vec::with_capacity(4096),
            labels: Vec::new(),
            fixups: Vec::new(),
            aot: true,
            ext_relocs: Vec::new(),
        }
    }

    #[inline]
    pub(crate) fn pos(&self) -> usize {
        self.code.len()
    }

    pub(crate) fn label(&mut self) -> Label {
        let id = self.labels.len() as u32;
        self.labels.push(None);
        Label(id)
    }

    pub(crate) fn bind(&mut self, label: Label) {
        let slot = &mut self.labels[label.0 as usize];
        debug_assert!(slot.is_none(), "label bound twice");
        *slot = Some(self.code.len());
    }

    pub(crate) fn align(&mut self, align: usize) {
        debug_assert!(align.is_power_of_two());
        while !self.code.len().is_multiple_of(align) {
            self.code.push(0x90); // NOP
        }
    }

    pub(crate) fn align_zero(&mut self, align: usize) {
        debug_assert!(align.is_power_of_two());
        while !self.code.len().is_multiple_of(align) {
            self.code.push(0x00);
        }
    }

    #[inline]
    pub(crate) fn emit_u8(&mut self, b: u8) {
        self.code.push(b);
    }

    #[inline]
    pub(crate) fn emit_u32(&mut self, w: u32) {
        self.code.extend_from_slice(&w.to_le_bytes());
    }

    #[inline]
    pub(crate) fn emit_i32(&mut self, w: i32) {
        self.code.extend_from_slice(&w.to_le_bytes());
    }

    #[inline]
    pub(crate) fn emit_u64(&mut self, w: u64) {
        self.code.extend_from_slice(&w.to_le_bytes());
    }

    pub(crate) fn emit_rel32(&mut self, base: Label, target: Label) {
        let at = self.code.len();
        self.emit_i32(0);
        self.fixups.push(Fixup::TableRel32 { at, base, target });
    }

    /// Resolves all label fixups and returns the finalized machine-code image.
    pub(crate) fn finish(self) -> Result<Vec<u8>, String> {
        self.finish_with_relocs().map(|(bytes, _)| bytes)
    }

    /// Resolves all label fixups and returns finalized bytes plus any AOT external relocations.
    pub(crate) fn finish_with_relocs(
        mut self,
    ) -> Result<(Vec<u8>, Vec<crate::native::object::CodeReloc>), String> {
        for fix in self.fixups {
            match fix {
                Fixup::Rel32 { at, target } => {
                    let tgt = self.labels[target.0 as usize]
                        .ok_or_else(|| format!("unbound x86_64 label {}", target.0))?;
                    let disp = (tgt as isize) - ((at + 4) as isize);
                    let disp32 = i32::try_from(disp)
                        .map_err(|_| format!("x86_64 rel32 displacement out of range: {disp}"))?;
                    self.code[at..at + 4].copy_from_slice(&disp32.to_le_bytes());
                }
                Fixup::TableRel32 { at, base, target } => {
                    let b = self.labels[base.0 as usize]
                        .ok_or_else(|| format!("unbound x86_64 base label {}", base.0))?;
                    let t = self.labels[target.0 as usize]
                        .ok_or_else(|| format!("unbound x86_64 target label {}", target.0))?;
                    let disp = (t as isize) - (b as isize);
                    let disp32 = i32::try_from(disp)
                        .map_err(|_| format!("x86_64 table rel32 out of range: {disp}"))?;
                    self.code[at..at + 4].copy_from_slice(&disp32.to_le_bytes());
                }
            }
        }
        Ok((self.code, self.ext_relocs))
    }

    // -------------------------------------------------------------------------
    // Core REX / ModRM / SIB Encoding Helpers
    // -------------------------------------------------------------------------

    #[inline]
    fn rex(&mut self, w: bool, r: u8, x: u8, b: u8, force: bool) {
        let mut byte = 0x40u8;
        if w {
            byte |= 0x08;
        }
        if (r & 8) != 0 {
            byte |= 0x04;
        }
        if (x & 8) != 0 {
            byte |= 0x02;
        }
        if (b & 8) != 0 {
            byte |= 0x01;
        }
        if force || byte != 0x40 {
            self.code.push(byte);
        }
    }

    #[inline]
    fn modrm_rr(&mut self, reg: u8, rm: u8) {
        self.code.push(0xC0 | ((reg & 7) << 3) | (rm & 7));
    }

    /// Emits ModRM (+ optional SIB + displacement) for `[base + disp]`.
    /// Handles both `RSP`/`R12` (mandatory SIB `0x24`) and `RBP`/`R13` (mandatory disp8 for 0).
    #[inline]
    fn modrm_mem(&mut self, reg: u8, base: Reg, disp: i32) {
        let r = (reg & 7) << 3;
        let b = base.0 & 7;
        let needs_sib = b == 4; // RSP or R12
        if disp == 0 && b != 5 {
            self.code.push(r | b);
            if needs_sib {
                self.code.push(0x24);
            }
        } else if (-128..=127).contains(&disp) {
            self.code.push(0x40 | r | b);
            if needs_sib {
                self.code.push(0x24);
            }
            self.code.push(disp as i8 as u8);
        } else {
            self.code.push(0x80 | r | b);
            if needs_sib {
                self.code.push(0x24);
            }
            self.emit_i32(disp);
        }
    }

    /// Emits ModRM + SIB (+ displacement) for `[base + index * (1 << scale_shift) + disp]`.
    /// `index` must not be `RSP` (4); `R12` (12) is legal as index!
    #[inline]
    fn modrm_sib(&mut self, reg: u8, base: Reg, index: Reg, scale_shift: u8, disp: i32) {
        debug_assert!(index != Reg::RSP, "RSP cannot be a SIB index");
        debug_assert!(scale_shift <= 3);
        let r = (reg & 7) << 3;
        let b = base.0 & 7;
        let sib = (scale_shift << 6) | ((index.0 & 7) << 3) | b;
        if disp == 0 && b != 5 {
            self.code.push(r | 4);
            self.code.push(sib);
        } else if (-128..=127).contains(&disp) {
            self.code.push(0x40 | r | 4);
            self.code.push(sib);
            self.code.push(disp as i8 as u8);
        } else {
            self.code.push(0x80 | r | 4);
            self.code.push(sib);
            self.emit_i32(disp);
        }
    }

    // -------------------------------------------------------------------------
    // Stack, Control Flow & Call Instructions
    // -------------------------------------------------------------------------

    pub(crate) fn push(&mut self, reg: Reg) {
        if reg.0 >= 8 {
            self.emit_u8(0x41);
        }
        self.emit_u8(0x50 | (reg.0 & 7));
    }

    pub(crate) fn pop(&mut self, reg: Reg) {
        if reg.0 >= 8 {
            self.emit_u8(0x41);
        }
        self.emit_u8(0x58 | (reg.0 & 7));
    }

    pub(crate) fn ret(&mut self) {
        self.emit_u8(0xC3);
    }

    pub(crate) fn nop(&mut self) {
        self.emit_u8(0x90);
    }

    pub(crate) fn jmp(&mut self, target: Label) {
        self.emit_u8(0xE9);
        let at = self.code.len();
        self.emit_i32(0);
        self.fixups.push(Fixup::Rel32 { at, target });
    }

    pub(crate) fn jcc(&mut self, cc: Cc, target: Label) {
        self.emit_u8(0x0F);
        self.emit_u8(0x80 | (cc as u8));
        let at = self.code.len();
        self.emit_i32(0);
        self.fixups.push(Fixup::Rel32 { at, target });
    }

    pub(crate) fn jmp_r(&mut self, reg: Reg) {
        self.rex(false, 0, 0, reg.0, false);
        self.emit_u8(0xFF);
        self.modrm_rr(4, reg.0);
    }

    pub(crate) fn call(&mut self, target: Label) {
        self.emit_u8(0xE8);
        let at = self.code.len();
        self.emit_i32(0);
        self.fixups.push(Fixup::Rel32 { at, target });
    }

    pub(crate) fn call_r(&mut self, reg: Reg) {
        self.rex(false, 0, 0, reg.0, false);
        self.emit_u8(0xFF);
        self.modrm_rr(2, reg.0);
    }

    /// Loads `addr` into `scratch` and emits `CALL scratch` (JIT), or emits a
    /// relocatable `CALL rel32` targeting the exported C symbol (AOT).
    pub(crate) fn call_abs(&mut self, addr: usize, scratch: Reg) {
        if self.aot {
            let symbol = crate::helper_symbol_name(addr)
                .unwrap_or_else(|| panic!("unknown AOT helper address {addr:#x}"));
            self.emit_u8(0xE8);
            let offset = self.code.len();
            self.emit_i32(0);
            self.ext_relocs
                .push(crate::native::object::CodeReloc { offset, symbol });
            return;
        }
        self.mov_imm64(scratch, addr as u64);
        self.call_r(scratch);
    }

    // -------------------------------------------------------------------------
    // Scalar GPR Moves, Immediates, Extensions & Memory Accesses
    // -------------------------------------------------------------------------

    pub(crate) fn mov_rr(&mut self, wide: bool, dst: Reg, src: Reg) {
        if dst == src && wide {
            return;
        }
        // Note: 32-bit `mov eax, eax` intentionally zero-extends 32 -> 64!
        self.rex(wide, src.0, 0, dst.0, false);
        self.emit_u8(0x89);
        self.modrm_rr(src.0, dst.0);
    }

    /// Zero-extending 32-bit immediate move (`MOV r32, imm32`; uses `XOR r32, r32` for `0`).
    pub(crate) fn mov_imm32(&mut self, dst: Reg, imm: u32) {
        if imm == 0 {
            self.xor_rr(false, dst, dst);
            return;
        }
        self.rex(false, 0, 0, dst.0, false);
        self.emit_u8(0xB8 | (dst.0 & 7));
        self.emit_u32(imm);
    }

    /// Zero-extending 32-bit immediate move that ALWAYS preserves `EFLAGS` (never emits `XOR`).
    pub(crate) fn mov_imm32_keep_flags(&mut self, dst: Reg, imm: u32) {
        self.rex(false, 0, 0, dst.0, false);
        self.emit_u8(0xB8 | (dst.0 & 7));
        self.emit_u32(imm);
    }

    /// 64-bit immediate move (compacts to 32-bit zero-ext or sign-ext `C7 /0` when possible).
    pub(crate) fn mov_imm64(&mut self, dst: Reg, imm: u64) {
        if imm == 0 {
            self.xor_rr(false, dst, dst);
        } else if imm <= u64::from(u32::MAX) {
            self.mov_imm32(dst, imm as u32);
        } else if (imm as i64) >= i64::from(i32::MIN) && (imm as i64) <= i64::from(i32::MAX) {
            self.rex(true, 0, 0, dst.0, false);
            self.emit_u8(0xC7);
            self.modrm_rr(0, dst.0);
            self.emit_i32(imm as i32);
        } else {
            self.rex(true, 0, 0, dst.0, false);
            self.emit_u8(0xB8 | (dst.0 & 7));
            self.emit_u64(imm);
        }
    }

    /// `MOVSXD dst64, src32` (sign-extend 32 -> 64).
    pub(crate) fn movsx_32_64(&mut self, dst: Reg, src: Reg) {
        self.rex(true, dst.0, 0, src.0, false);
        self.emit_u8(0x63);
        self.modrm_rr(dst.0, src.0);
    }

    /// `MOVZX dst32, src8` (zero-extend low byte of `src` to 32/64 bits).
    pub(crate) fn movzx_8(&mut self, dst: Reg, src: Reg) {
        let force = (4..=7).contains(&src.0);
        self.rex(false, dst.0, 0, src.0, force);
        self.emit_u8(0x0F);
        self.emit_u8(0xB6);
        self.modrm_rr(dst.0, src.0);
    }

    /// `MOV dst, [base + disp]` (32-bit zero-extending when `!wide`, 64-bit when `wide`).
    pub(crate) fn mov_rm(&mut self, wide: bool, dst: Reg, base: Reg, disp: i32) {
        self.rex(wide, dst.0, 0, base.0, false);
        self.emit_u8(0x8B);
        self.modrm_mem(dst.0, base, disp);
    }

    /// `MOV [base + disp], src` (32-bit when `!wide`, 64-bit when `wide`).
    pub(crate) fn mov_mr(&mut self, wide: bool, base: Reg, disp: i32, src: Reg) {
        self.rex(wide, src.0, 0, base.0, false);
        self.emit_u8(0x89);
        self.modrm_mem(src.0, base, disp);
    }

    /// `MOV dst, [base + index * (1 << scale_shift) + disp]`.
    pub(crate) fn mov_rm_sib(
        &mut self,
        wide: bool,
        dst: Reg,
        base: Reg,
        index: Reg,
        scale_shift: u8,
        disp: i32,
    ) {
        self.rex(wide, dst.0, index.0, base.0, false);
        self.emit_u8(0x8B);
        self.modrm_sib(dst.0, base, index, scale_shift, disp);
    }

    /// `MOV [base + index * (1 << scale_shift) + disp], src`.
    pub(crate) fn mov_mr_sib(
        &mut self,
        wide: bool,
        base: Reg,
        index: Reg,
        scale_shift: u8,
        disp: i32,
        src: Reg,
    ) {
        self.rex(wide, src.0, index.0, base.0, false);
        self.emit_u8(0x89);
        self.modrm_sib(src.0, base, index, scale_shift, disp);
    }

    /// `MOVSXD dst64, [base + index * 4 + disp]` (for jump tables).
    pub(crate) fn movsxd_rm_sib(&mut self, dst: Reg, base: Reg, index: Reg, scale_shift: u8) {
        self.rex(true, dst.0, index.0, base.0, false);
        self.emit_u8(0x63);
        self.modrm_sib(dst.0, base, index, scale_shift, 0);
    }

    /// `MOVZX dst32, BYTE PTR [base + disp]`.
    pub(crate) fn movzx_rm8(&mut self, dst: Reg, base: Reg, disp: i32) {
        self.rex(false, dst.0, 0, base.0, false);
        self.emit_u8(0x0F);
        self.emit_u8(0xB6);
        self.modrm_mem(dst.0, base, disp);
    }

    /// `MOVSX dst32, BYTE PTR [base + disp]`.
    pub(crate) fn movsx_rm8(&mut self, dst: Reg, base: Reg, disp: i32) {
        self.rex(false, dst.0, 0, base.0, false);
        self.emit_u8(0x0F);
        self.emit_u8(0xBE);
        self.modrm_mem(dst.0, base, disp);
    }

    /// `MOVZX dst32, WORD PTR [base + disp]`.
    pub(crate) fn movzx_rm16(&mut self, dst: Reg, base: Reg, disp: i32) {
        self.rex(false, dst.0, 0, base.0, false);
        self.emit_u8(0x0F);
        self.emit_u8(0xB7);
        self.modrm_mem(dst.0, base, disp);
    }

    /// `MOVSX dst32, WORD PTR [base + disp]`.
    pub(crate) fn movsx_rm16(&mut self, dst: Reg, base: Reg, disp: i32) {
        self.rex(false, dst.0, 0, base.0, false);
        self.emit_u8(0x0F);
        self.emit_u8(0xBF);
        self.modrm_mem(dst.0, base, disp);
    }

    /// `MOV BYTE PTR [base + disp], src8`.
    pub(crate) fn mov_mr8(&mut self, base: Reg, disp: i32, src: Reg) {
        let force = (4..=7).contains(&src.0);
        self.rex(false, src.0, 0, base.0, force);
        self.emit_u8(0x88);
        self.modrm_mem(src.0, base, disp);
    }

    /// `MOV WORD PTR [base + disp], src16`.
    pub(crate) fn mov_mr16(&mut self, base: Reg, disp: i32, src: Reg) {
        self.emit_u8(0x66);
        self.rex(false, src.0, 0, base.0, false);
        self.emit_u8(0x89);
        self.modrm_mem(src.0, base, disp);
    }

    /// `MOVZX dst32, BYTE PTR [base + index]`.
    pub(crate) fn movzx_rm8_sib(&mut self, dst: Reg, base: Reg, index: Reg) {
        self.rex(false, dst.0, index.0, base.0, false);
        self.emit_u8(0x0F);
        self.emit_u8(0xB6);
        self.modrm_sib(dst.0, base, index, 0, 0);
    }

    /// `MOVSX dst32, BYTE PTR [base + index]`.
    pub(crate) fn movsx_rm8_sib(&mut self, dst: Reg, base: Reg, index: Reg) {
        self.rex(false, dst.0, index.0, base.0, false);
        self.emit_u8(0x0F);
        self.emit_u8(0xBE);
        self.modrm_sib(dst.0, base, index, 0, 0);
    }

    /// `MOVZX dst32, WORD PTR [base + index * 2]`.
    pub(crate) fn movzx_rm16_sib(&mut self, dst: Reg, base: Reg, index: Reg) {
        self.rex(false, dst.0, index.0, base.0, false);
        self.emit_u8(0x0F);
        self.emit_u8(0xB7);
        self.modrm_sib(dst.0, base, index, 1, 0);
    }

    /// `MOVSX dst32, WORD PTR [base + index * 2]`.
    pub(crate) fn movsx_rm16_sib(&mut self, dst: Reg, base: Reg, index: Reg) {
        self.rex(false, dst.0, index.0, base.0, false);
        self.emit_u8(0x0F);
        self.emit_u8(0xBF);
        self.modrm_sib(dst.0, base, index, 1, 0);
    }

    /// `MOVSS dst, DWORD PTR [base + index * 4]`.
    pub(crate) fn movss_rm_sib(&mut self, dst: Xmm, base: Reg, index: Reg) {
        self.emit_u8(0xF3);
        self.rex(false, dst.0, index.0, base.0, false);
        self.emit_u8(0x0F);
        self.emit_u8(0x10);
        self.modrm_sib(dst.0, base, index, 2, 0);
    }

    /// `LEA dst64, [base + disp]`.
    pub(crate) fn lea(&mut self, dst: Reg, base: Reg, disp: i32) {
        self.rex(true, dst.0, 0, base.0, false);
        self.emit_u8(0x8D);
        self.modrm_mem(dst.0, base, disp);
    }

    /// `LEA dst32, [base + disp]` (3-address 32-bit add/sub immediate without modifying `EFLAGS`).
    pub(crate) fn lea32_disp(&mut self, dst: Reg, base: Reg, disp: i32) {
        self.rex(false, dst.0, 0, base.0, false);
        self.emit_u8(0x8D);
        self.modrm_mem(dst.0, base, disp);
    }

    /// `LEA dst64, [base + index * (1 << scale_shift) + disp]`.
    pub(crate) fn lea_sib(&mut self, dst: Reg, base: Reg, index: Reg, scale_shift: u8, disp: i32) {
        self.rex(true, dst.0, index.0, base.0, false);
        self.emit_u8(0x8D);
        self.modrm_sib(dst.0, base, index, scale_shift, disp);
    }

    /// `LEA dst32, [base + index * (1 << scale_shift) + disp]` (3-address 32-bit `a+b`, `a*3/5/9`).
    pub(crate) fn lea32_sib(
        &mut self,
        dst: Reg,
        base: Reg,
        index: Reg,
        scale_shift: u8,
        disp: i32,
    ) {
        self.rex(false, dst.0, index.0, base.0, false);
        self.emit_u8(0x8D);
        self.modrm_sib(dst.0, base, index, scale_shift, disp);
    }

    /// `LEA dst32, [index * (1 << scale_shift) + disp]` (base-less scaled shift `a << {1,2,3}`).
    pub(crate) fn lea32_scaled(&mut self, dst: Reg, index: Reg, scale_shift: u8, disp: i32) {
        debug_assert!(index != Reg::RSP, "RSP cannot be a SIB index");
        debug_assert!(scale_shift <= 3);
        self.rex(false, dst.0, index.0, 0, false);
        self.emit_u8(0x8D);
        self.emit_u8(((dst.0 & 7) << 3) | 4);
        self.emit_u8((scale_shift << 6) | ((index.0 & 7) << 3) | 5);
        self.emit_i32(disp);
    }

    /// `LEA dst64, [RIP + target]`.
    pub(crate) fn lea_rip(&mut self, dst: Reg, target: Label) {
        self.rex(true, dst.0, 0, 0, false);
        self.emit_u8(0x8D);
        self.emit_u8(((dst.0 & 7) << 3) | 5);
        let at = self.code.len();
        self.emit_i32(0);
        self.fixups.push(Fixup::Rel32 { at, target });
    }

    // -------------------------------------------------------------------------
    // Scalar GPR Arithmetic, Bitwise, Shifts, Multiply/Divide & Atomics
    // -------------------------------------------------------------------------

    #[inline]
    fn alu_rr(&mut self, wide: bool, opcode: u8, dst: Reg, src: Reg) {
        self.rex(wide, src.0, 0, dst.0, false);
        self.emit_u8(opcode);
        self.modrm_rr(src.0, dst.0);
    }

    #[inline]
    fn alu_ri(&mut self, wide: bool, ext: u8, dst: Reg, imm: i32) {
        self.rex(wide, 0, 0, dst.0, false);
        if (-128..=127).contains(&imm) {
            self.emit_u8(0x83);
            self.modrm_rr(ext, dst.0);
            self.emit_u8(imm as i8 as u8);
        } else {
            self.emit_u8(0x81);
            self.modrm_rr(ext, dst.0);
            self.emit_i32(imm);
        }
    }

    pub(crate) fn add_rr(&mut self, wide: bool, dst: Reg, src: Reg) {
        self.alu_rr(wide, 0x01, dst, src);
    }
    pub(crate) fn sub_rr(&mut self, wide: bool, dst: Reg, src: Reg) {
        self.alu_rr(wide, 0x29, dst, src);
    }
    pub(crate) fn and_rr(&mut self, wide: bool, dst: Reg, src: Reg) {
        self.alu_rr(wide, 0x21, dst, src);
    }
    pub(crate) fn or_rr(&mut self, wide: bool, dst: Reg, src: Reg) {
        self.alu_rr(wide, 0x09, dst, src);
    }
    pub(crate) fn xor_rr(&mut self, wide: bool, dst: Reg, src: Reg) {
        self.alu_rr(wide, 0x31, dst, src);
    }
    pub(crate) fn cmp_rr(&mut self, wide: bool, lhs: Reg, rhs: Reg) {
        self.alu_rr(wide, 0x39, lhs, rhs);
    }
    pub(crate) fn test_rr(&mut self, wide: bool, a: Reg, b: Reg) {
        self.alu_rr(wide, 0x85, a, b);
    }

    /// `TEST a, imm32` (sets ZF/SF/PF for `(a & imm32)` without modifying `a`).
    pub(crate) fn test_ri(&mut self, wide: bool, a: Reg, imm: i32) {
        self.rex(wide, 0, 0, a.0, false);
        self.emit_u8(0xF7);
        self.modrm_rr(0, a.0);
        self.emit_i32(imm);
    }

    pub(crate) fn add_ri(&mut self, wide: bool, dst: Reg, imm: i32) {
        self.alu_ri(wide, 0, dst, imm);
    }
    pub(crate) fn or_ri(&mut self, wide: bool, dst: Reg, imm: i32) {
        self.alu_ri(wide, 1, dst, imm);
    }
    pub(crate) fn and_ri(&mut self, wide: bool, dst: Reg, imm: i32) {
        self.alu_ri(wide, 4, dst, imm);
    }
    pub(crate) fn sub_ri(&mut self, wide: bool, dst: Reg, imm: i32) {
        self.alu_ri(wide, 5, dst, imm);
    }
    pub(crate) fn xor_ri(&mut self, wide: bool, dst: Reg, imm: i32) {
        self.alu_ri(wide, 6, dst, imm);
    }
    pub(crate) fn cmp_ri(&mut self, wide: bool, lhs: Reg, imm: i32) {
        self.alu_ri(wide, 7, lhs, imm);
    }

    /// `OR QWORD PTR [base + disp], src` (non-atomic bitset update for single-threaded Scan Put).
    pub(crate) fn or_mr(&mut self, wide: bool, base: Reg, disp: i32, src: Reg) {
        self.rex(wide, src.0, 0, base.0, false);
        self.emit_u8(0x09);
        self.modrm_mem(src.0, base, disp);
    }

    /// `LOCK XADD [base + disp], src` (atomic fetch-add; old value returned in `src`).
    pub(crate) fn lock_xadd_mr(&mut self, wide: bool, base: Reg, disp: i32, src: Reg) {
        self.emit_u8(0xF0);
        self.rex(wide, src.0, 0, base.0, false);
        self.emit_u8(0x0F);
        self.emit_u8(0xC1);
        self.modrm_mem(src.0, base, disp);
    }

    pub(crate) fn neg(&mut self, wide: bool, dst: Reg) {
        self.rex(wide, 0, 0, dst.0, false);
        self.emit_u8(0xF7);
        self.modrm_rr(3, dst.0);
    }

    pub(crate) fn not(&mut self, wide: bool, dst: Reg) {
        self.rex(wide, 0, 0, dst.0, false);
        self.emit_u8(0xF7);
        self.modrm_rr(2, dst.0);
    }

    /// Two-operand signed multiply (`IMUL dst, src`; sets `OF`/`CF` on signed overflow!).
    pub(crate) fn imul_rr(&mut self, wide: bool, dst: Reg, src: Reg) {
        self.rex(wide, dst.0, 0, src.0, false);
        self.emit_u8(0x0F);
        self.emit_u8(0xAF);
        self.modrm_rr(dst.0, src.0);
    }

    /// Three-operand signed immediate multiply (`IMUL dst, src, imm32`).
    pub(crate) fn imul_rri(&mut self, wide: bool, dst: Reg, src: Reg, imm: i32) {
        self.rex(wide, dst.0, 0, src.0, false);
        if (-128..=127).contains(&imm) {
            self.emit_u8(0x6B);
            self.modrm_rr(dst.0, src.0);
            self.emit_u8(imm as i8 as u8);
        } else {
            self.emit_u8(0x69);
            self.modrm_rr(dst.0, src.0);
            self.emit_i32(imm);
        }
    }

    /// One-operand signed widening multiply (`RDX:RAX = RAX * src`).
    pub(crate) fn imul_1(&mut self, wide: bool, src: Reg) {
        self.rex(wide, 0, 0, src.0, false);
        self.emit_u8(0xF7);
        self.modrm_rr(5, src.0);
    }

    /// One-operand unsigned widening multiply (`RDX:RAX = RAX * src`).
    pub(crate) fn mul_1(&mut self, wide: bool, src: Reg) {
        self.rex(wide, 0, 0, src.0, false);
        self.emit_u8(0xF7);
        self.modrm_rr(4, src.0);
    }

    /// `CDQ` (`EDX:EAX = sign_extend(EAX)`).
    pub(crate) fn cdq(&mut self) {
        self.emit_u8(0x99);
    }

    /// `CQO` (`RDX:RAX = sign_extend(RAX)`).
    pub(crate) fn cqo(&mut self) {
        self.emit_u8(0x48);
        self.emit_u8(0x99);
    }

    /// Signed divide (`RAX = RDX:RAX / src`, `RDX = RDX:RAX % src`).
    pub(crate) fn idiv(&mut self, wide: bool, src: Reg) {
        self.rex(wide, 0, 0, src.0, false);
        self.emit_u8(0xF7);
        self.modrm_rr(7, src.0);
    }

    /// Unsigned divide (`RAX = RDX:RAX / src`, `RDX = RDX:RAX % src`).
    pub(crate) fn div(&mut self, wide: bool, src: Reg) {
        self.rex(wide, 0, 0, src.0, false);
        self.emit_u8(0xF7);
        self.modrm_rr(6, src.0);
    }

    #[inline]
    fn shift_ri(&mut self, wide: bool, ext: u8, dst: Reg, count: u8) {
        self.rex(wide, 0, 0, dst.0, false);
        self.emit_u8(0xC1);
        self.modrm_rr(ext, dst.0);
        self.emit_u8(count);
    }

    #[inline]
    fn shift_cl(&mut self, wide: bool, ext: u8, dst: Reg) {
        self.rex(wide, 0, 0, dst.0, false);
        self.emit_u8(0xD3);
        self.modrm_rr(ext, dst.0);
    }

    pub(crate) fn rol_ri(&mut self, wide: bool, dst: Reg, imm: u8) {
        self.shift_ri(wide, 0, dst, imm);
    }
    pub(crate) fn ror_ri(&mut self, wide: bool, dst: Reg, imm: u8) {
        self.shift_ri(wide, 1, dst, imm);
    }
    pub(crate) fn shl_ri(&mut self, wide: bool, dst: Reg, imm: u8) {
        self.shift_ri(wide, 4, dst, imm);
    }
    pub(crate) fn shr_ri(&mut self, wide: bool, dst: Reg, imm: u8) {
        self.shift_ri(wide, 5, dst, imm);
    }
    pub(crate) fn sar_ri(&mut self, wide: bool, dst: Reg, imm: u8) {
        self.shift_ri(wide, 7, dst, imm);
    }

    pub(crate) fn rol_cl(&mut self, wide: bool, dst: Reg) {
        self.shift_cl(wide, 0, dst);
    }
    pub(crate) fn ror_cl(&mut self, wide: bool, dst: Reg) {
        self.shift_cl(wide, 1, dst);
    }
    pub(crate) fn shl_cl(&mut self, wide: bool, dst: Reg) {
        self.shift_cl(wide, 4, dst);
    }
    pub(crate) fn shr_cl(&mut self, wide: bool, dst: Reg) {
        self.shift_cl(wide, 5, dst);
    }
    pub(crate) fn sar_cl(&mut self, wide: bool, dst: Reg) {
        self.shift_cl(wide, 7, dst);
    }

    pub(crate) fn popcnt(&mut self, wide: bool, dst: Reg, src: Reg) {
        self.emit_u8(0xF3);
        self.rex(wide, dst.0, 0, src.0, false);
        self.emit_u8(0x0F);
        self.emit_u8(0xB8);
        self.modrm_rr(dst.0, src.0);
    }

    pub(crate) fn bsf(&mut self, wide: bool, dst: Reg, src: Reg) {
        self.rex(wide, dst.0, 0, src.0, false);
        self.emit_u8(0x0F);
        self.emit_u8(0xBC);
        self.modrm_rr(dst.0, src.0);
    }

    pub(crate) fn bsr(&mut self, wide: bool, dst: Reg, src: Reg) {
        self.rex(wide, dst.0, 0, src.0, false);
        self.emit_u8(0x0F);
        self.emit_u8(0xBD);
        self.modrm_rr(dst.0, src.0);
    }

    pub(crate) fn cmov(&mut self, wide: bool, cc: Cc, dst: Reg, src: Reg) {
        self.rex(wide, dst.0, 0, src.0, false);
        self.emit_u8(0x0F);
        self.emit_u8(0x40 | (cc as u8));
        self.modrm_rr(dst.0, src.0);
    }

    pub(crate) fn setcc(&mut self, cc: Cc, dst: Reg) {
        let force = (4..=7).contains(&dst.0);
        self.rex(false, 0, 0, dst.0, force);
        self.emit_u8(0x0F);
        self.emit_u8(0x90 | (cc as u8));
        self.modrm_rr(0, dst.0);
    }

    // -------------------------------------------------------------------------
    // Scalar SSE2 / SSE4.1 (`SS` / `SD`) & Moves Between GPR / XMM / Memory
    // -------------------------------------------------------------------------

    #[inline]
    fn sse_rr(&mut self, prefix: Option<u8>, op: u8, dst: u8, src: u8) {
        if let Some(p) = prefix {
            self.emit_u8(p);
        }
        self.rex(false, dst, 0, src, false);
        self.emit_u8(0x0F);
        self.emit_u8(op);
        self.modrm_rr(dst, src);
    }

    #[inline]
    fn sse_38_rr(&mut self, prefix: u8, op: u8, dst: u8, src: u8) {
        self.emit_u8(prefix);
        self.rex(false, dst, 0, src, false);
        self.emit_u8(0x0F);
        self.emit_u8(0x38);
        self.emit_u8(op);
        self.modrm_rr(dst, src);
    }

    #[inline]
    fn sse_3a_rri(&mut self, prefix: u8, op: u8, reg_field: u8, rm_field: u8, imm: u8) {
        self.emit_u8(prefix);
        self.rex(false, reg_field, 0, rm_field, false);
        self.emit_u8(0x0F);
        self.emit_u8(0x3A);
        self.emit_u8(op);
        self.modrm_rr(reg_field, rm_field);
        self.emit_u8(imm);
    }

    pub(crate) fn movaps_rr(&mut self, dst: Xmm, src: Xmm) {
        if dst == src {
            return;
        }
        self.sse_rr(None, 0x28, dst.0, src.0);
    }

    pub(crate) fn movss_rm(&mut self, dst: Xmm, base: Reg, disp: i32) {
        self.emit_u8(0xF3);
        self.rex(false, dst.0, 0, base.0, false);
        self.emit_u8(0x0F);
        self.emit_u8(0x10);
        self.modrm_mem(dst.0, base, disp);
    }

    pub(crate) fn movss_mr(&mut self, base: Reg, disp: i32, src: Xmm) {
        self.emit_u8(0xF3);
        self.rex(false, src.0, 0, base.0, false);
        self.emit_u8(0x0F);
        self.emit_u8(0x11);
        self.modrm_mem(src.0, base, disp);
    }

    pub(crate) fn movsd_rm(&mut self, dst: Xmm, base: Reg, disp: i32) {
        self.emit_u8(0xF2);
        self.rex(false, dst.0, 0, base.0, false);
        self.emit_u8(0x0F);
        self.emit_u8(0x10);
        self.modrm_mem(dst.0, base, disp);
    }

    pub(crate) fn movsd_mr(&mut self, base: Reg, disp: i32, src: Xmm) {
        self.emit_u8(0xF2);
        self.rex(false, src.0, 0, base.0, false);
        self.emit_u8(0x0F);
        self.emit_u8(0x11);
        self.modrm_mem(src.0, base, disp);
    }

    pub(crate) fn movdqu_rm(&mut self, dst: Xmm, base: Reg, disp: i32) {
        self.emit_u8(0xF3);
        self.rex(false, dst.0, 0, base.0, false);
        self.emit_u8(0x0F);
        self.emit_u8(0x6F);
        self.modrm_mem(dst.0, base, disp);
    }

    pub(crate) fn movdqu_mr(&mut self, base: Reg, disp: i32, src: Xmm) {
        self.emit_u8(0xF3);
        self.rex(false, src.0, 0, base.0, false);
        self.emit_u8(0x0F);
        self.emit_u8(0x7F);
        self.modrm_mem(src.0, base, disp);
    }

    pub(crate) fn movups_rm(&mut self, dst: Xmm, base: Reg, disp: i32) {
        self.rex(false, dst.0, 0, base.0, false);
        self.emit_u8(0x0F);
        self.emit_u8(0x10);
        self.modrm_mem(dst.0, base, disp);
    }

    pub(crate) fn movups_mr(&mut self, base: Reg, disp: i32, src: Xmm) {
        self.rex(false, src.0, 0, base.0, false);
        self.emit_u8(0x0F);
        self.emit_u8(0x11);
        self.modrm_mem(src.0, base, disp);
    }

    /// `MOVD dst_xmm, src_r32` (zeroes upper 96 bits of `dst_xmm`).
    pub(crate) fn movd_xmm_r(&mut self, dst: Xmm, src: Reg) {
        self.emit_u8(0x66);
        self.rex(false, dst.0, 0, src.0, false);
        self.emit_u8(0x0F);
        self.emit_u8(0x6E);
        self.modrm_rr(dst.0, src.0);
    }

    /// `MOVD dst_r32, src_xmm` (zero-extends to 64-bit `dst_r64`).
    pub(crate) fn movd_r_xmm(&mut self, dst: Reg, src: Xmm) {
        self.emit_u8(0x66);
        self.rex(false, src.0, 0, dst.0, false);
        self.emit_u8(0x0F);
        self.emit_u8(0x7E);
        self.modrm_rr(src.0, dst.0);
    }

    /// `MOVQ dst_xmm, src_r64` (zeroes upper 64 bits of `dst_xmm`).
    pub(crate) fn movq_xmm_r(&mut self, dst: Xmm, src: Reg) {
        self.emit_u8(0x66);
        self.rex(true, dst.0, 0, src.0, false);
        self.emit_u8(0x0F);
        self.emit_u8(0x6E);
        self.modrm_rr(dst.0, src.0);
    }

    /// `MOVQ dst_r64, src_xmm`.
    pub(crate) fn movq_r_xmm(&mut self, dst: Reg, src: Xmm) {
        self.emit_u8(0x66);
        self.rex(true, src.0, 0, dst.0, false);
        self.emit_u8(0x0F);
        self.emit_u8(0x7E);
        self.modrm_rr(src.0, dst.0);
    }

    pub(crate) fn addss(&mut self, dst: Xmm, src: Xmm) {
        self.sse_rr(Some(0xF3), 0x58, dst.0, src.0);
    }
    pub(crate) fn subss(&mut self, dst: Xmm, src: Xmm) {
        self.sse_rr(Some(0xF3), 0x5C, dst.0, src.0);
    }
    pub(crate) fn mulss(&mut self, dst: Xmm, src: Xmm) {
        self.sse_rr(Some(0xF3), 0x59, dst.0, src.0);
    }
    pub(crate) fn divss(&mut self, dst: Xmm, src: Xmm) {
        self.sse_rr(Some(0xF3), 0x5E, dst.0, src.0);
    }
    pub(crate) fn sqrtss(&mut self, dst: Xmm, src: Xmm) {
        self.sse_rr(Some(0xF3), 0x51, dst.0, src.0);
    }
    pub(crate) fn minss(&mut self, dst: Xmm, src: Xmm) {
        self.sse_rr(Some(0xF3), 0x5D, dst.0, src.0);
    }
    pub(crate) fn maxss(&mut self, dst: Xmm, src: Xmm) {
        self.sse_rr(Some(0xF3), 0x5F, dst.0, src.0);
    }

    pub(crate) fn addsd(&mut self, dst: Xmm, src: Xmm) {
        self.sse_rr(Some(0xF2), 0x58, dst.0, src.0);
    }
    pub(crate) fn subsd(&mut self, dst: Xmm, src: Xmm) {
        self.sse_rr(Some(0xF2), 0x5C, dst.0, src.0);
    }
    pub(crate) fn mulsd(&mut self, dst: Xmm, src: Xmm) {
        self.sse_rr(Some(0xF2), 0x59, dst.0, src.0);
    }
    pub(crate) fn divsd(&mut self, dst: Xmm, src: Xmm) {
        self.sse_rr(Some(0xF2), 0x5E, dst.0, src.0);
    }
    pub(crate) fn sqrtsd(&mut self, dst: Xmm, src: Xmm) {
        self.sse_rr(Some(0xF2), 0x51, dst.0, src.0);
    }
    pub(crate) fn minsd(&mut self, dst: Xmm, src: Xmm) {
        self.sse_rr(Some(0xF2), 0x5D, dst.0, src.0);
    }
    pub(crate) fn maxsd(&mut self, dst: Xmm, src: Xmm) {
        self.sse_rr(Some(0xF2), 0x5F, dst.0, src.0);
    }

    pub(crate) fn ucomiss(&mut self, a: Xmm, b: Xmm) {
        self.sse_rr(None, 0x2E, a.0, b.0);
    }
    pub(crate) fn ucomisd(&mut self, a: Xmm, b: Xmm) {
        self.sse_rr(Some(0x66), 0x2E, a.0, b.0);
    }

    pub(crate) fn roundss(&mut self, dst: Xmm, src: Xmm, mode: u8) {
        self.sse_3a_rri(0x66, 0x0A, dst.0, src.0, mode);
    }
    pub(crate) fn roundsd(&mut self, dst: Xmm, src: Xmm, mode: u8) {
        self.sse_3a_rri(0x66, 0x0B, dst.0, src.0, mode);
    }

    pub(crate) fn cvtsi2ss(&mut self, wide: bool, dst: Xmm, src: Reg) {
        self.emit_u8(0xF3);
        self.rex(wide, dst.0, 0, src.0, false);
        self.emit_u8(0x0F);
        self.emit_u8(0x2A);
        self.modrm_rr(dst.0, src.0);
    }
    pub(crate) fn cvtsi2sd(&mut self, wide: bool, dst: Xmm, src: Reg) {
        self.emit_u8(0xF2);
        self.rex(wide, dst.0, 0, src.0, false);
        self.emit_u8(0x0F);
        self.emit_u8(0x2A);
        self.modrm_rr(dst.0, src.0);
    }
    pub(crate) fn cvttss2si(&mut self, wide: bool, dst: Reg, src: Xmm) {
        self.emit_u8(0xF3);
        self.rex(wide, dst.0, 0, src.0, false);
        self.emit_u8(0x0F);
        self.emit_u8(0x2C);
        self.modrm_rr(dst.0, src.0);
    }
    pub(crate) fn cvttsd2si(&mut self, wide: bool, dst: Reg, src: Xmm) {
        self.emit_u8(0xF2);
        self.rex(wide, dst.0, 0, src.0, false);
        self.emit_u8(0x0F);
        self.emit_u8(0x2C);
        self.modrm_rr(dst.0, src.0);
    }
    pub(crate) fn cvtss2sd(&mut self, dst: Xmm, src: Xmm) {
        self.sse_rr(Some(0xF3), 0x5A, dst.0, src.0);
    }
    pub(crate) fn cvtsd2ss(&mut self, dst: Xmm, src: Xmm) {
        self.sse_rr(Some(0xF2), 0x5A, dst.0, src.0);
    }

    // -------------------------------------------------------------------------
    // Packed 4-Wide SSE2 / SSSE3 / SSE4.1 (`PS` / `DQ`)
    // -------------------------------------------------------------------------

    pub(crate) fn addps(&mut self, dst: Xmm, src: Xmm) {
        self.sse_rr(None, 0x58, dst.0, src.0);
    }
    pub(crate) fn subps(&mut self, dst: Xmm, src: Xmm) {
        self.sse_rr(None, 0x5C, dst.0, src.0);
    }
    pub(crate) fn mulps(&mut self, dst: Xmm, src: Xmm) {
        self.sse_rr(None, 0x59, dst.0, src.0);
    }
    pub(crate) fn divps(&mut self, dst: Xmm, src: Xmm) {
        self.sse_rr(None, 0x5E, dst.0, src.0);
    }
    pub(crate) fn sqrtps(&mut self, dst: Xmm, src: Xmm) {
        self.sse_rr(None, 0x51, dst.0, src.0);
    }
    pub(crate) fn minps(&mut self, dst: Xmm, src: Xmm) {
        self.sse_rr(None, 0x5D, dst.0, src.0);
    }
    pub(crate) fn maxps(&mut self, dst: Xmm, src: Xmm) {
        self.sse_rr(None, 0x5F, dst.0, src.0);
    }
    pub(crate) fn roundps(&mut self, dst: Xmm, src: Xmm, mode: u8) {
        self.sse_3a_rri(0x66, 0x08, dst.0, src.0, mode);
    }
    pub(crate) fn cmpps(&mut self, dst: Xmm, src: Xmm, pred: u8) {
        self.sse_rr(None, 0xC2, dst.0, src.0);
        self.emit_u8(pred);
    }

    pub(crate) fn andps(&mut self, dst: Xmm, src: Xmm) {
        self.sse_rr(None, 0x54, dst.0, src.0);
    }
    pub(crate) fn andnps(&mut self, dst: Xmm, src: Xmm) {
        self.sse_rr(None, 0x55, dst.0, src.0);
    }
    pub(crate) fn orps(&mut self, dst: Xmm, src: Xmm) {
        self.sse_rr(None, 0x56, dst.0, src.0);
    }
    pub(crate) fn xorps(&mut self, dst: Xmm, src: Xmm) {
        self.sse_rr(None, 0x57, dst.0, src.0);
    }

    pub(crate) fn pand(&mut self, dst: Xmm, src: Xmm) {
        self.sse_rr(Some(0x66), 0xDB, dst.0, src.0);
    }
    /// `dst = (~dst) & src`.
    pub(crate) fn pandn(&mut self, dst: Xmm, src: Xmm) {
        self.sse_rr(Some(0x66), 0xDF, dst.0, src.0);
    }
    pub(crate) fn por(&mut self, dst: Xmm, src: Xmm) {
        self.sse_rr(Some(0x66), 0xEB, dst.0, src.0);
    }
    pub(crate) fn pxor(&mut self, dst: Xmm, src: Xmm) {
        self.sse_rr(Some(0x66), 0xEF, dst.0, src.0);
    }

    pub(crate) fn paddd(&mut self, dst: Xmm, src: Xmm) {
        self.sse_rr(Some(0x66), 0xFE, dst.0, src.0);
    }
    pub(crate) fn psubd(&mut self, dst: Xmm, src: Xmm) {
        self.sse_rr(Some(0x66), 0xFA, dst.0, src.0);
    }
    pub(crate) fn pmulld(&mut self, dst: Xmm, src: Xmm) {
        self.sse_38_rr(0x66, 0x40, dst.0, src.0);
    }
    /// Signed 32×32->64 multiply of even lanes (`0` and `2`), SSE4.1.
    pub(crate) fn pmuldq(&mut self, dst: Xmm, src: Xmm) {
        self.sse_38_rr(0x66, 0x28, dst.0, src.0);
    }
    /// Unsigned 32×32->64 multiply of even lanes (`0` and `2`), SSE2.
    pub(crate) fn pmuludq(&mut self, dst: Xmm, src: Xmm) {
        self.sse_rr(Some(0x66), 0xF4, dst.0, src.0);
    }
    pub(crate) fn pminsd(&mut self, dst: Xmm, src: Xmm) {
        self.sse_38_rr(0x66, 0x39, dst.0, src.0);
    }
    pub(crate) fn pmaxsd(&mut self, dst: Xmm, src: Xmm) {
        self.sse_38_rr(0x66, 0x3D, dst.0, src.0);
    }
    pub(crate) fn pminud(&mut self, dst: Xmm, src: Xmm) {
        self.sse_38_rr(0x66, 0x3B, dst.0, src.0);
    }
    pub(crate) fn pmaxud(&mut self, dst: Xmm, src: Xmm) {
        self.sse_38_rr(0x66, 0x3F, dst.0, src.0);
    }
    pub(crate) fn pabsd(&mut self, dst: Xmm, src: Xmm) {
        self.sse_38_rr(0x66, 0x1E, dst.0, src.0);
    }
    pub(crate) fn pcmpeqd(&mut self, dst: Xmm, src: Xmm) {
        self.sse_rr(Some(0x66), 0x76, dst.0, src.0);
    }
    pub(crate) fn pcmpgtd(&mut self, dst: Xmm, src: Xmm) {
        self.sse_rr(Some(0x66), 0x66, dst.0, src.0);
    }

    #[inline]
    fn pshift_i(&mut self, ext: u8, dst: Xmm, imm: u8) {
        self.emit_u8(0x66);
        self.rex(false, 0, 0, dst.0, false);
        self.emit_u8(0x0F);
        self.emit_u8(0x72);
        self.modrm_rr(ext, dst.0);
        self.emit_u8(imm);
    }

    pub(crate) fn psrld_i(&mut self, dst: Xmm, imm: u8) {
        self.pshift_i(2, dst, imm);
    }
    pub(crate) fn psrad_i(&mut self, dst: Xmm, imm: u8) {
        self.pshift_i(4, dst, imm);
    }
    pub(crate) fn pslld_i(&mut self, dst: Xmm, imm: u8) {
        self.pshift_i(6, dst, imm);
    }

    pub(crate) fn pslld_x(&mut self, dst: Xmm, count_xmm: Xmm) {
        self.sse_rr(Some(0x66), 0xF2, dst.0, count_xmm.0);
    }
    pub(crate) fn psrld_x(&mut self, dst: Xmm, count_xmm: Xmm) {
        self.sse_rr(Some(0x66), 0xD2, dst.0, count_xmm.0);
    }
    pub(crate) fn psrad_x(&mut self, dst: Xmm, count_xmm: Xmm) {
        self.sse_rr(Some(0x66), 0xE2, dst.0, count_xmm.0);
    }

    pub(crate) fn cvtdq2ps(&mut self, dst: Xmm, src: Xmm) {
        self.sse_rr(None, 0x5B, dst.0, src.0);
    }
    pub(crate) fn cvttps2dq(&mut self, dst: Xmm, src: Xmm) {
        self.sse_rr(Some(0xF3), 0x5B, dst.0, src.0);
    }

    pub(crate) fn pshufd(&mut self, dst: Xmm, src: Xmm, imm: u8) {
        self.sse_rr(Some(0x66), 0x70, dst.0, src.0);
        self.emit_u8(imm);
    }
    pub(crate) fn shufps(&mut self, dst: Xmm, src: Xmm, imm: u8) {
        self.sse_rr(None, 0xC6, dst.0, src.0);
        self.emit_u8(imm);
    }
    pub(crate) fn unpcklps(&mut self, dst: Xmm, src: Xmm) {
        self.sse_rr(None, 0x14, dst.0, src.0);
    }
    pub(crate) fn unpckhps(&mut self, dst: Xmm, src: Xmm) {
        self.sse_rr(None, 0x15, dst.0, src.0);
    }
    pub(crate) fn movlhps(&mut self, dst: Xmm, src: Xmm) {
        self.sse_rr(None, 0x16, dst.0, src.0);
    }
    pub(crate) fn movhlps(&mut self, dst: Xmm, src: Xmm) {
        self.sse_rr(None, 0x12, dst.0, src.0);
    }

    /// `PINSRD dst_xmm, src_r32, lane` (`lane` in `0..=3`), SSE4.1.
    pub(crate) fn pinsrd(&mut self, dst: Xmm, src: Reg, lane: u8) {
        self.sse_3a_rri(0x66, 0x22, dst.0, src.0, lane & 3);
    }
    /// `PEXTRD dst_r32, src_xmm, lane` (`lane` in `0..=3`), SSE4.1.
    pub(crate) fn pextrd(&mut self, dst: Reg, src: Xmm, lane: u8) {
        self.sse_3a_rri(0x66, 0x16, src.0, dst.0, lane & 3);
    }

    /// `BLENDVPS dst, src, <XMM0>` (`dst[i] = (XMM0[i] < 0) ? src[i] : dst[i]`), SSE4.1.
    pub(crate) fn blendvps(&mut self, dst: Xmm, src: Xmm) {
        self.sse_38_rr(0x66, 0x14, dst.0, src.0);
    }

    /// `PTEST a, b` (`ZF = ((a & b) == 0)`, `CF = ((!a & b) == 0)`), SSE4.1.
    pub(crate) fn ptest(&mut self, a: Xmm, b: Xmm) {
        self.sse_38_rr(0x66, 0x17, a.0, b.0);
    }

    /// `MOVMSKPS dst_r32, src_xmm` (packs 4 sign bits of `src_xmm` into bits `0..3` of `dst`).
    pub(crate) fn movmskps(&mut self, dst: Reg, src: Xmm) {
        self.sse_rr(None, 0x50, dst.0, src.0);
    }

    /// `MOVUPS dst_xmm, [RIP + target]` (1-instruction PC-relative 128-bit literal load).
    pub(crate) fn movups_rip(&mut self, dst: Xmm, target: Label) {
        self.rex(false, dst.0, 0, 0, false);
        self.emit_u8(0x0F);
        self.emit_u8(0x10);
        self.emit_u8(((dst.0 & 7) << 3) | 0b101);
        let at = self.code.len();
        self.emit_u32(0);
        self.fixups.push(Fixup::Rel32 { at, target });
    }

    /// `TZCNT dst, src` (BMI1: counts trailing zeros, returns 32/64 for 0 in 1 instruction).
    pub(crate) fn tzcnt(&mut self, wide: bool, dst: Reg, src: Reg) {
        self.emit_u8(0xF3);
        self.rex(wide, dst.0, 0, src.0, false);
        self.emit_u8(0x0F);
        self.emit_u8(0xBC);
        self.modrm_rr(dst.0, src.0);
    }

    /// 3-byte VEX (`0F 38`, `66`, `L=0`) FMA3 helper: `dst = src1 * dst + src2`.
    #[inline]
    fn vex_fma3_128(&mut self, w1: bool, opcode: u8, dst: Xmm, src1: Xmm, src2: Xmm) {
        let r_inv = u8::from(dst.0 < 8);
        let b_inv = u8::from(src2.0 < 8);
        let b1 = (r_inv << 7) | (1 << 6) | (b_inv << 5) | 0x02; // mmmmm = 00010 (0F 38)
        let b2 = (u8::from(w1) << 7) | ((!src1.0 & 0xF) << 3) | 0x01; // L=0 (128), pp=01 (66)
        self.emit_u8(0xC4);
        self.emit_u8(b1);
        self.emit_u8(b2);
        self.emit_u8(opcode);
        self.modrm_rr(dst.0, src2.0);
    }

    /// `VFMADD213SS dst, src1, src2`: `dst[0] = src1[0] * dst[0] + src2[0]` (IEEE-754 single rounding).
    pub(crate) fn vfmadd213ss(&mut self, dst: Xmm, src1: Xmm, src2: Xmm) {
        self.vex_fma3_128(false, 0xA9, dst, src1, src2);
    }

    /// `VFMADD213SD dst, src1, src2`: `dst[0] = src1[0] * dst[0] + src2[0]` (IEEE-754 single rounding).
    pub(crate) fn vfmadd213sd(&mut self, dst: Xmm, src1: Xmm, src2: Xmm) {
        self.vex_fma3_128(true, 0xA9, dst, src1, src2);
    }

    /// `VFMADD213PS dst, src1, src2`: 4-wide `dst = src1 * dst + src2` (IEEE-754 single rounding).
    pub(crate) fn vfmadd213ps(&mut self, dst: Xmm, src1: Xmm, src2: Xmm) {
        self.vex_fma3_128(false, 0xA8, dst, src1, src2);
    }

    // -------------------------------------------------------------------------
    // AVX / AVX2 / FMA3 256-bit (`YMM`) & 128-bit VEX Instructions
    // -------------------------------------------------------------------------

    /// 3-byte VEX prefix (`0xC4`) with no SIB index (`X_inv = 1`).
    /// `map`: `1` = `0F`, `2` = `0F 38`, `3` = `0F 3A`.
    /// `pp`: `0` = none, `1` = `66`, `2` = `F3`, `3` = `F2`.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn vex3(&mut self, l256: bool, pp: u8, map: u8, w1: bool, reg: u8, vvvv: u8, rm: u8) {
        let r_inv = u8::from(reg < 8);
        let b_inv = u8::from(rm < 8);
        let b1 = (r_inv << 7) | (1 << 6) | (b_inv << 5) | (map & 0x1F);
        let b2 = (u8::from(w1) << 7) | ((!vvvv & 0xF) << 3) | (u8::from(l256) << 2) | (pp & 0x3);
        self.emit_u8(0xC4);
        self.emit_u8(b1);
        self.emit_u8(b2);
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn vex_rr(&mut self, l256: bool, pp: u8, map: u8, opcode: u8, reg: u8, vvvv: u8, rm: u8) {
        self.vex3(l256, pp, map, false, reg, vvvv, rm);
        self.emit_u8(opcode);
        self.modrm_rr(reg, rm);
    }

    /// `VZEROUPPER`: zeroes upper 128 bits of all `YMM0..YMM15` before C-ABI calls / epilogue.
    pub(crate) fn vzeroupper(&mut self) {
        self.emit_u8(0xC5);
        self.emit_u8(0xF8);
        self.emit_u8(0x77);
    }

    // --- 256-bit YMM load / store / move / broadcast / extract / insert ---

    pub(crate) fn vmovdqu_rm(&mut self, dst: Xmm, base: Reg, disp: i32) {
        self.vex3(true, 2, 1, false, dst.0, 0, base.0);
        self.emit_u8(0x6F);
        self.modrm_mem(dst.0, base, disp);
    }
    pub(crate) fn vmovdqu_mr(&mut self, base: Reg, disp: i32, src: Xmm) {
        self.vex3(true, 2, 1, false, src.0, 0, base.0);
        self.emit_u8(0x7F);
        self.modrm_mem(src.0, base, disp);
    }
    pub(crate) fn vmovdqu128_rm(&mut self, dst: Xmm, base: Reg, disp: i32) {
        self.vex3(false, 2, 1, false, dst.0, 0, base.0);
        self.emit_u8(0x6F);
        self.modrm_mem(dst.0, base, disp);
    }
    pub(crate) fn vmovdqu128_mr(&mut self, base: Reg, disp: i32, src: Xmm) {
        self.vex3(false, 2, 1, false, src.0, 0, base.0);
        self.emit_u8(0x7F);
        self.modrm_mem(src.0, base, disp);
    }
    pub(crate) fn vmovaps_rr(&mut self, dst: Xmm, src: Xmm) {
        self.vex_rr(true, 0, 1, 0x28, dst.0, 0, src.0);
    }
    /// `VBROADCASTSS ymm, [RIP + target]`: broadcasts a 4-byte literal to all 8 lanes!
    pub(crate) fn vbroadcastss_rip(&mut self, dst: Xmm, target: Label) {
        self.vex3(true, 1, 2, false, dst.0, 0, 0);
        self.emit_u8(0x18);
        self.emit_u8(((dst.0 & 7) << 3) | 0b101);
        let at = self.code.len();
        self.emit_u32(0);
        self.fixups.push(Fixup::Rel32 { at, target });
    }
    pub(crate) fn vpbroadcastd_xmm(&mut self, dst: Xmm, src: Xmm) {
        self.vex_rr(true, 1, 2, 0x58, dst.0, 0, src.0);
    }
    pub(crate) fn vpbroadcastd_m(&mut self, dst: Xmm, base: Reg, disp: i32) {
        self.vex3(true, 1, 2, false, dst.0, 0, base.0);
        self.emit_u8(0x58);
        self.modrm_mem(dst.0, base, disp);
    }
    pub(crate) fn vpmovzxbd_256(&mut self, dst: Xmm, base: Reg, disp: i32) {
        self.vex3(true, 1, 2, false, dst.0, 0, base.0);
        self.emit_u8(0x31);
        self.modrm_mem(dst.0, base, disp);
    }
    pub(crate) fn vpmovsxbd_256(&mut self, dst: Xmm, base: Reg, disp: i32) {
        self.vex3(true, 1, 2, false, dst.0, 0, base.0);
        self.emit_u8(0x21);
        self.modrm_mem(dst.0, base, disp);
    }
    pub(crate) fn vpmovzxwd_256(&mut self, dst: Xmm, base: Reg, disp: i32) {
        self.vex3(true, 1, 2, false, dst.0, 0, base.0);
        self.emit_u8(0x33);
        self.modrm_mem(dst.0, base, disp);
    }
    pub(crate) fn vpmovsxwd_256(&mut self, dst: Xmm, base: Reg, disp: i32) {
        self.vex3(true, 1, 2, false, dst.0, 0, base.0);
        self.emit_u8(0x23);
        self.modrm_mem(dst.0, base, disp);
    }
    pub(crate) fn vextracti128_rr(&mut self, dst_xmm: Xmm, src_ymm: Xmm, imm8: u8) {
        self.vex_rr(true, 1, 3, 0x39, src_ymm.0, 0, dst_xmm.0);
        self.emit_u8(imm8 & 1);
    }
    pub(crate) fn vinserti128_rr(&mut self, dst: Xmm, src1: Xmm, src2_xmm: Xmm, imm8: u8) {
        self.vex_rr(true, 1, 3, 0x38, dst.0, src1.0, src2_xmm.0);
        self.emit_u8(imm8 & 1);
    }
    pub(crate) fn vperm2f128(&mut self, dst: Xmm, src1: Xmm, src2: Xmm, imm8: u8) {
        self.vex_rr(true, 1, 3, 0x06, dst.0, src1.0, src2.0);
        self.emit_u8(imm8);
    }

    // --- 128-bit VEX scalar/lane ops (zero AVX/SSE transition penalty) ---

    pub(crate) fn vmovd_xmm_r(&mut self, dst: Xmm, src: Reg) {
        self.vex_rr(false, 1, 1, 0x6E, dst.0, 0, src.0);
    }
    pub(crate) fn vmovd_r_xmm(&mut self, dst: Reg, src: Xmm) {
        self.vex_rr(false, 1, 1, 0x7E, src.0, 0, dst.0);
    }
    pub(crate) fn vpinsrd(&mut self, dst: Xmm, src1: Xmm, src_r32: Reg, lane: u8) {
        self.vex_rr(false, 1, 3, 0x22, dst.0, src1.0, src_r32.0);
        self.emit_u8(lane & 3);
    }
    pub(crate) fn vpextrd(&mut self, dst_r32: Reg, src: Xmm, lane: u8) {
        self.vex_rr(false, 1, 3, 0x16, src.0, 0, dst_r32.0);
        self.emit_u8(lane & 3);
    }
    pub(crate) fn vpmaxud_128(&mut self, dst: Xmm, src1: Xmm, src2: Xmm) {
        self.vex_rr(false, 1, 2, 0x3F, dst.0, src1.0, src2.0);
    }
    pub(crate) fn vpshufd_128(&mut self, dst: Xmm, src: Xmm, imm: u8) {
        self.vex_rr(false, 1, 1, 0x70, dst.0, 0, src.0);
        self.emit_u8(imm);
    }

    // --- 256-bit YMM floating-point (8 × f32) ---

    pub(crate) fn vaddps(&mut self, dst: Xmm, s1: Xmm, s2: Xmm) {
        self.vex_rr(true, 0, 1, 0x58, dst.0, s1.0, s2.0);
    }
    pub(crate) fn vsubps(&mut self, dst: Xmm, s1: Xmm, s2: Xmm) {
        self.vex_rr(true, 0, 1, 0x5C, dst.0, s1.0, s2.0);
    }
    pub(crate) fn vmulps(&mut self, dst: Xmm, s1: Xmm, s2: Xmm) {
        self.vex_rr(true, 0, 1, 0x59, dst.0, s1.0, s2.0);
    }
    pub(crate) fn vdivps(&mut self, dst: Xmm, s1: Xmm, s2: Xmm) {
        self.vex_rr(true, 0, 1, 0x5E, dst.0, s1.0, s2.0);
    }
    pub(crate) fn vminps(&mut self, dst: Xmm, s1: Xmm, s2: Xmm) {
        self.vex_rr(true, 0, 1, 0x5D, dst.0, s1.0, s2.0);
    }
    pub(crate) fn vmaxps(&mut self, dst: Xmm, s1: Xmm, s2: Xmm) {
        self.vex_rr(true, 0, 1, 0x5F, dst.0, s1.0, s2.0);
    }
    pub(crate) fn vsqrtps(&mut self, dst: Xmm, src: Xmm) {
        self.vex_rr(true, 0, 1, 0x51, dst.0, 0, src.0);
    }
    pub(crate) fn vroundps(&mut self, dst: Xmm, src: Xmm, mode: u8) {
        self.vex_rr(true, 1, 3, 0x08, dst.0, 0, src.0);
        self.emit_u8(mode);
    }
    pub(crate) fn vcmpps(&mut self, dst: Xmm, s1: Xmm, s2: Xmm, pred: u8) {
        self.vex_rr(true, 0, 1, 0xC2, dst.0, s1.0, s2.0);
        self.emit_u8(pred);
    }
    /// `VBLENDVPS dst, false_src, true_src, mask`: `dst[i] = mask[i] < 0 ? true_src[i] : false_src[i]`.
    pub(crate) fn vblendvps(&mut self, dst: Xmm, false_src: Xmm, true_src: Xmm, mask: Xmm) {
        self.vex_rr(true, 1, 3, 0x4A, dst.0, false_src.0, true_src.0);
        self.emit_u8(mask.0 << 4);
    }
    /// `VFMADD213PS ymm_dst, ymm_s1, ymm_s2`: 8-wide `dst = s1 * dst + s2`.
    pub(crate) fn vfmadd213ps_256(&mut self, dst: Xmm, s1: Xmm, s2: Xmm) {
        self.vex_rr(true, 1, 2, 0xA8, dst.0, s1.0, s2.0);
    }
    pub(crate) fn vcvtdq2ps(&mut self, dst: Xmm, src: Xmm) {
        self.vex_rr(true, 0, 1, 0x5B, dst.0, 0, src.0);
    }
    pub(crate) fn vcvttps2dq(&mut self, dst: Xmm, src: Xmm) {
        self.vex_rr(true, 2, 1, 0x5B, dst.0, 0, src.0);
    }
    pub(crate) fn vandps(&mut self, dst: Xmm, s1: Xmm, s2: Xmm) {
        self.vex_rr(true, 0, 1, 0x54, dst.0, s1.0, s2.0);
    }
    pub(crate) fn vorps(&mut self, dst: Xmm, s1: Xmm, s2: Xmm) {
        self.vex_rr(true, 0, 1, 0x56, dst.0, s1.0, s2.0);
    }
    pub(crate) fn vxorps(&mut self, dst: Xmm, s1: Xmm, s2: Xmm) {
        self.vex_rr(true, 0, 1, 0x57, dst.0, s1.0, s2.0);
    }

    // --- 256-bit YMM integer / bitwise / shifts / shuffles (8 × i32) ---

    pub(crate) fn vpaddd(&mut self, dst: Xmm, s1: Xmm, s2: Xmm) {
        self.vex_rr(true, 1, 1, 0xFE, dst.0, s1.0, s2.0);
    }
    pub(crate) fn vpsubd(&mut self, dst: Xmm, s1: Xmm, s2: Xmm) {
        self.vex_rr(true, 1, 1, 0xFA, dst.0, s1.0, s2.0);
    }
    pub(crate) fn vpmulld(&mut self, dst: Xmm, s1: Xmm, s2: Xmm) {
        self.vex_rr(true, 1, 2, 0x40, dst.0, s1.0, s2.0);
    }
    pub(crate) fn vpmuldq(&mut self, dst: Xmm, s1: Xmm, s2: Xmm) {
        self.vex_rr(true, 1, 2, 0x28, dst.0, s1.0, s2.0);
    }
    pub(crate) fn vpmuludq(&mut self, dst: Xmm, s1: Xmm, s2: Xmm) {
        self.vex_rr(true, 1, 1, 0xF4, dst.0, s1.0, s2.0);
    }
    pub(crate) fn vpminsd(&mut self, dst: Xmm, s1: Xmm, s2: Xmm) {
        self.vex_rr(true, 1, 2, 0x39, dst.0, s1.0, s2.0);
    }
    pub(crate) fn vpmaxsd(&mut self, dst: Xmm, s1: Xmm, s2: Xmm) {
        self.vex_rr(true, 1, 2, 0x3D, dst.0, s1.0, s2.0);
    }
    pub(crate) fn vpminud(&mut self, dst: Xmm, s1: Xmm, s2: Xmm) {
        self.vex_rr(true, 1, 2, 0x3B, dst.0, s1.0, s2.0);
    }
    pub(crate) fn vpmaxud(&mut self, dst: Xmm, s1: Xmm, s2: Xmm) {
        self.vex_rr(true, 1, 2, 0x3F, dst.0, s1.0, s2.0);
    }
    pub(crate) fn vpabsd(&mut self, dst: Xmm, src: Xmm) {
        self.vex_rr(true, 1, 2, 0x1E, dst.0, 0, src.0);
    }
    pub(crate) fn vpand(&mut self, dst: Xmm, s1: Xmm, s2: Xmm) {
        self.vex_rr(true, 1, 1, 0xDB, dst.0, s1.0, s2.0);
    }
    /// `VPANDN dst, s1, s2`: `dst = (!s1) & s2`.
    pub(crate) fn vpandn(&mut self, dst: Xmm, s1: Xmm, s2: Xmm) {
        self.vex_rr(true, 1, 1, 0xDF, dst.0, s1.0, s2.0);
    }
    pub(crate) fn vpor(&mut self, dst: Xmm, s1: Xmm, s2: Xmm) {
        self.vex_rr(true, 1, 1, 0xEB, dst.0, s1.0, s2.0);
    }
    pub(crate) fn vpxor(&mut self, dst: Xmm, s1: Xmm, s2: Xmm) {
        self.vex_rr(true, 1, 1, 0xEF, dst.0, s1.0, s2.0);
    }
    pub(crate) fn vpcmpeqd(&mut self, dst: Xmm, s1: Xmm, s2: Xmm) {
        self.vex_rr(true, 1, 1, 0x76, dst.0, s1.0, s2.0);
    }
    pub(crate) fn vpcmpgtd(&mut self, dst: Xmm, s1: Xmm, s2: Xmm) {
        self.vex_rr(true, 1, 1, 0x66, dst.0, s1.0, s2.0);
    }
    pub(crate) fn vpslld_i(&mut self, dst: Xmm, src: Xmm, imm: u8) {
        self.vex_rr(true, 1, 1, 0x72, 6, dst.0, src.0);
        self.emit_u8(imm);
    }
    pub(crate) fn vpsrld_i(&mut self, dst: Xmm, src: Xmm, imm: u8) {
        self.vex_rr(true, 1, 1, 0x72, 2, dst.0, src.0);
        self.emit_u8(imm);
    }
    pub(crate) fn vpsrad_i(&mut self, dst: Xmm, src: Xmm, imm: u8) {
        self.vex_rr(true, 1, 1, 0x72, 4, dst.0, src.0);
        self.emit_u8(imm);
    }
    /// Per-lane 8-wide variable shift left (`dst[i] = src[i] << count[i]`), AVX2.
    pub(crate) fn vpsllvd(&mut self, dst: Xmm, src: Xmm, count: Xmm) {
        self.vex_rr(true, 1, 2, 0x47, dst.0, src.0, count.0);
    }
    /// Per-lane 8-wide variable logical shift right (`dst[i] = src[i] >>> count[i]`), AVX2.
    pub(crate) fn vpsrlvd(&mut self, dst: Xmm, src: Xmm, count: Xmm) {
        self.vex_rr(true, 1, 2, 0x45, dst.0, src.0, count.0);
    }
    /// Per-lane 8-wide variable arithmetic shift right (`dst[i] = src[i] >> count[i]`), AVX2.
    pub(crate) fn vpsravd(&mut self, dst: Xmm, src: Xmm, count: Xmm) {
        self.vex_rr(true, 1, 2, 0x46, dst.0, src.0, count.0);
    }
    pub(crate) fn vptest(&mut self, a: Xmm, b: Xmm) {
        self.vex_rr(true, 1, 2, 0x17, a.0, 0, b.0);
    }
    pub(crate) fn vmovmskps(&mut self, dst: Reg, src: Xmm) {
        self.vex_rr(true, 0, 1, 0x50, dst.0, 0, src.0);
    }
    pub(crate) fn vpshufd(&mut self, dst: Xmm, src: Xmm, imm: u8) {
        self.vex_rr(true, 1, 1, 0x70, dst.0, 0, src.0);
        self.emit_u8(imm);
    }
    pub(crate) fn vshufps(&mut self, dst: Xmm, s1: Xmm, s2: Xmm, imm: u8) {
        self.vex_rr(true, 0, 1, 0xC6, dst.0, s1.0, s2.0);
        self.emit_u8(imm);
    }
    pub(crate) fn vunpcklps(&mut self, dst: Xmm, s1: Xmm, s2: Xmm) {
        self.vex_rr(true, 0, 1, 0x14, dst.0, s1.0, s2.0);
    }
    pub(crate) fn vunpckhps(&mut self, dst: Xmm, s1: Xmm, s2: Xmm) {
        self.vex_rr(true, 0, 1, 0x15, dst.0, s1.0, s2.0);
    }

    /// Broadcasts `imm32` into all 4 lanes of `dst` using scratch GPR `tmp`.
    pub(crate) fn splat_u32(&mut self, dst: Xmm, bits: u32, tmp: Reg) {
        if bits == 0 {
            self.pxor(dst, dst);
        } else if bits == 0xFFFF_FFFF {
            self.pcmpeqd(dst, dst);
        } else {
            self.mov_imm32(tmp, bits);
            self.movd_xmm_r(dst, tmp);
            self.pshufd(dst, dst, 0x00);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn x86_64_and_sse41_encodings_match_amd64_isa() {
        let mut a = Asm::new();
        // Prologue/epilogue & SIB edge cases (RSP, R12, RBP, R13).
        a.push(Reg::RBP);
        a.push(Reg::R12);
        a.mov_rm(true, Reg::RAX, Reg::RSP, 0);
        a.mov_rm(true, Reg::R8, Reg::R12, 16);
        a.mov_rm(true, Reg::RCX, Reg::RBP, 0);
        a.mov_rm(true, Reg::RDX, Reg::R13, 0);
        a.mov_mr(false, Reg::RSP, 256, Reg::R15);
        a.mov_rm_sib(false, Reg::R9, Reg::R12, Reg::R13, 2, 4);
        a.lea_sib(Reg::R10, Reg::R14, Reg::RCX, 3, -8);

        // Byte/halfword & REX-forced SIL/DIL.
        a.setcc(Cc::E, Reg::RSI);
        a.movzx_8(Reg::RAX, Reg::RSI);
        a.mov_mr8(Reg::RDI, 3, Reg::RDI);
        a.mov_mr16(Reg::R8, 2, Reg::R9);
        a.movzx_rm8(Reg::R10, Reg::R11, 0);
        a.movsx_rm16(Reg::RAX, Reg::R12, 8);

        // ALU / multiply / divide / bitops / atomic.
        a.add_ri(true, Reg::RSP, -64);
        a.imul_rr(false, Reg::R8, Reg::R9);
        a.imul_rri(false, Reg::RAX, Reg::RCX, 12);
        a.cdq();
        a.idiv(false, Reg::RCX);
        a.popcnt(true, Reg::R11, Reg::R12);
        a.bsr(false, Reg::RAX, Reg::RBX);
        a.lock_xadd_mr(false, Reg::R12, 0, Reg::RAX);

        // SSE2 / SSE4.1 scalar & packed.
        a.movdqu_rm(Xmm::XMM12, Reg::RSP, 32);
        a.movdqu_mr(Reg::RSP, 48, Xmm::XMM13);
        a.roundss(Xmm::XMM1, Xmm::XMM9, round_mode::FLOOR);
        a.roundps(Xmm::XMM14, Xmm::XMM15, round_mode::CEIL);
        a.pmulld(Xmm::XMM8, Xmm::XMM9);
        a.pmuldq(Xmm::XMM10, Xmm::XMM11);
        a.pmuludq(Xmm::XMM10, Xmm::XMM11);
        a.pminsd(Xmm::XMM2, Xmm::XMM3);
        a.pmaxud(Xmm::XMM4, Xmm::XMM12);
        a.pinsrd(Xmm::XMM13, Reg::R14, 3);
        a.pextrd(Reg::R15, Xmm::XMM14, 2);
        a.blendvps(Xmm::XMM8, Xmm::XMM9);
        a.ptest(Xmm::XMM10, Xmm::XMM10);
        a.movmskps(Reg::R8, Xmm::XMM11);
        a.psrad_i(Xmm::XMM12, 31);
        a.pslld_i(Xmm::XMM13, 5);
        a.psrld_i(Xmm::XMM14, 31);
        a.ret();

        let bytes = a.finish().expect("finish");
        assert_eq!(bytes[0], 0x55); // push rbp
        assert_eq!(&bytes[1..3], &[0x41, 0x54]); // push r12
        assert_eq!(&bytes[3..7], &[0x48, 0x8B, 0x04, 0x24]); // mov rax, [rsp]
        assert_eq!(&bytes[7..12], &[0x4D, 0x8B, 0x44, 0x24, 0x10]); // mov r8, [r12+16]
        assert_eq!(&bytes[12..16], &[0x48, 0x8B, 0x4D, 0x00]); // mov rcx, [rbp+0]
        assert_eq!(&bytes[16..20], &[0x49, 0x8B, 0x55, 0x00]); // mov rdx, [r13+0]
        assert_eq!(*bytes.last().unwrap(), 0xC3); // ret
    }

    #[test]
    fn x86_64_vex_fma3_bmi1_and_rip_movups_match_clang_encodings() {
        let mut a = Asm::new();
        a.vfmadd213ss(Xmm::XMM0, Xmm::XMM1, Xmm::XMM2);
        a.vfmadd213ss(Xmm::XMM13, Xmm::XMM14, Xmm::XMM15);
        a.vfmadd213sd(Xmm::XMM0, Xmm::XMM1, Xmm::XMM2);
        a.vfmadd213sd(Xmm::XMM13, Xmm::XMM14, Xmm::XMM15);
        a.vfmadd213ps(Xmm::XMM0, Xmm::XMM1, Xmm::XMM2);
        a.vfmadd213ps(Xmm::XMM13, Xmm::XMM14, Xmm::XMM15);
        a.tzcnt(false, Reg::RAX, Reg::RCX);
        a.tzcnt(false, Reg::R8, Reg::R9);
        a.tzcnt(true, Reg::RAX, Reg::RCX);
        a.tzcnt(true, Reg::R8, Reg::R9);
        let lit = a.label();
        a.movups_rip(Xmm::XMM0, lit);
        a.movups_rip(Xmm::XMM15, lit);
        a.align(16);
        a.bind(lit);
        a.emit_u32(0x7feb_352d);
        let bytes = a.finish().expect("finish");
        assert_eq!(&bytes[0..5], &[0xC4, 0xE2, 0x71, 0xA9, 0xC2]); // vfmadd213ss xmm0, xmm1, xmm2
        assert_eq!(&bytes[5..10], &[0xC4, 0x42, 0x09, 0xA9, 0xEF]); // vfmadd213ss xmm13, xmm14, xmm15
        assert_eq!(&bytes[10..15], &[0xC4, 0xE2, 0xF1, 0xA9, 0xC2]); // vfmadd213sd xmm0, xmm1, xmm2
        assert_eq!(&bytes[15..20], &[0xC4, 0x42, 0x89, 0xA9, 0xEF]); // vfmadd213sd xmm13, xmm14, xmm15
        assert_eq!(&bytes[20..25], &[0xC4, 0xE2, 0x71, 0xA8, 0xC2]); // vfmadd213ps xmm0, xmm1, xmm2
        assert_eq!(&bytes[25..30], &[0xC4, 0x42, 0x09, 0xA8, 0xEF]); // vfmadd213ps xmm13, xmm14, xmm15
        assert_eq!(&bytes[30..34], &[0xF3, 0x0F, 0xBC, 0xC1]); // tzcntl eax, ecx
        assert_eq!(&bytes[34..39], &[0xF3, 0x45, 0x0F, 0xBC, 0xC1]); // tzcntl r8d, r9d
        assert_eq!(&bytes[39..44], &[0xF3, 0x48, 0x0F, 0xBC, 0xC1]); // tzcntq rax, rcx
        assert_eq!(&bytes[44..49], &[0xF3, 0x4D, 0x0F, 0xBC, 0xC1]); // tzcntq r8, r9
        assert_eq!(&bytes[49..52], &[0x0F, 0x10, 0x05]); // movups xmm0, [rip + rel32]
        assert_eq!(&bytes[56..60], &[0x44, 0x0F, 0x10, 0x3D]); // movups xmm15, [rip + rel32]
        // Verify runtime feature detection executes cleanly without crashing on any x86-64 host.
        let _ = CpuFeatures::host();
    }

    #[test]
    fn x86_64_avx2_256bit_vex_encodings_match_intel_sdm() {
        let mut a = Asm::new();
        a.vzeroupper();
        a.vmovdqu_rm(Xmm::XMM12, Reg::RSP, 32);
        a.vmovdqu_mr(Reg::RSP, 64, Xmm::XMM13);
        a.vaddps(Xmm::XMM0, Xmm::XMM1, Xmm::XMM2);
        a.vaddps(Xmm::XMM14, Xmm::XMM15, Xmm::XMM8);
        a.vblendvps(Xmm::XMM14, Xmm::XMM14, Xmm::XMM15, Xmm::XMM0);
        a.vfmadd213ps_256(Xmm::XMM13, Xmm::XMM14, Xmm::XMM15);
        a.vpsllvd(Xmm::XMM2, Xmm::XMM3, Xmm::XMM9);
        a.vpsravd(Xmm::XMM10, Xmm::XMM11, Xmm::XMM12);
        a.vpslld_i(Xmm::XMM14, Xmm::XMM15, 5);
        a.vptest(Xmm::XMM10, Xmm::XMM11);
        a.vmovmskps(Reg::R8, Xmm::XMM14);
        a.vpbroadcastd_xmm(Xmm::XMM14, Xmm::XMM0);
        a.vextracti128_rr(Xmm::XMM15, Xmm::XMM14, 1);
        a.vinserti128_rr(Xmm::XMM14, Xmm::XMM14, Xmm::XMM15, 1);
        a.vperm2f128(Xmm::XMM0, Xmm::XMM1, Xmm::XMM2, 0x20);
        a.vpmovzxbd_256(Xmm::XMM14, Reg::RDX, 0);
        let lit = a.label();
        a.vbroadcastss_rip(Xmm::XMM14, lit);
        a.align(4);
        a.bind(lit);
        a.emit_u32(0x3f80_0000);
        let bytes = a.finish().expect("finish");

        // Exact Intel SDM VEX256 byte verification:
        assert_eq!(&bytes[0..3], &[0xC5, 0xF8, 0x77]); // vzeroupper
        assert_eq!(&bytes[3..9], &[0xC4, 0x61, 0x7E, 0x6F, 0x64, 0x24]); // vmovdqu ymm12, [rsp+32] (+ disp8 0x20)
        assert_eq!(bytes[9], 0x20);
        assert_eq!(&bytes[10..17], &[0xC4, 0x61, 0x7E, 0x7F, 0x6C, 0x24, 0x40]); // vmovdqu [rsp+64], ymm13
        assert_eq!(&bytes[17..22], &[0xC4, 0xE1, 0x74, 0x58, 0xC2]); // vaddps ymm0, ymm1, ymm2
        assert_eq!(&bytes[22..27], &[0xC4, 0x41, 0x04, 0x58, 0xF0]); // vaddps ymm14, ymm15, ymm8
        assert_eq!(&bytes[27..33], &[0xC4, 0x43, 0x0D, 0x4A, 0xF7, 0x00]); // vblendvps ymm14, ymm14, ymm15, ymm0
        assert_eq!(&bytes[33..38], &[0xC4, 0x42, 0x0D, 0xA8, 0xEF]); // vfmadd213ps ymm13, ymm14, ymm15
        assert_eq!(&bytes[38..43], &[0xC4, 0xC2, 0x65, 0x47, 0xD1]); // vpsllvd ymm2, ymm3, ymm9
        assert_eq!(&bytes[43..48], &[0xC4, 0x42, 0x25, 0x46, 0xD4]); // vpsravd ymm10, ymm11, ymm12
        assert_eq!(&bytes[48..54], &[0xC4, 0xC1, 0x0D, 0x72, 0xF7, 0x05]); // vpslld ymm14, ymm15, 5
        assert_eq!(&bytes[54..59], &[0xC4, 0x42, 0x7D, 0x17, 0xD3]); // vptest ymm10, ymm11
        assert_eq!(&bytes[59..64], &[0xC4, 0x41, 0x7C, 0x50, 0xC6]); // vmovmskps r8d, ymm14
        assert_eq!(&bytes[64..69], &[0xC4, 0x62, 0x7D, 0x58, 0xF0]); // vpbroadcastd ymm14, xmm0
        assert_eq!(&bytes[69..75], &[0xC4, 0x43, 0x7D, 0x39, 0xF7, 0x01]); // vextracti128 xmm15, ymm14, 1
        assert_eq!(&bytes[75..81], &[0xC4, 0x43, 0x0D, 0x38, 0xF7, 0x01]); // vinserti128 ymm14, ymm14, xmm15, 1
        assert_eq!(&bytes[81..87], &[0xC4, 0xE3, 0x75, 0x06, 0xC2, 0x20]); // vperm2f128 ymm0, ymm1, ymm2, 0x20
        assert_eq!(&bytes[87..92], &[0xC4, 0x62, 0x7D, 0x31, 0x32]); // vpmovzxbd ymm14, [rdx]
        assert_eq!(&bytes[92..97], &[0xC4, 0x62, 0x7D, 0x18, 0x35]); // vbroadcastss ymm14, [rip + rel32]
    }
}
