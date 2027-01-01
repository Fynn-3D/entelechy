//! First-party zero-dependency AArch64 + NEON machine code assembler.
//!
//! Encodes fixed-width 32-bit ARMv8-A instructions directly into a byte buffer
//! with forward/backward label patching and inline read-only data pools
//! (lookup tables and jump tables).

/// General-purpose register `X0..X30`, plus `31` (`XZR` or `SP` by encoding).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Reg(pub(crate) u8);

#[allow(dead_code)]
impl Reg {
    pub(crate) const X0: Self = Self(0);
    pub(crate) const X1: Self = Self(1);
    pub(crate) const X2: Self = Self(2);
    pub(crate) const X3: Self = Self(3);
    pub(crate) const X4: Self = Self(4);
    pub(crate) const X5: Self = Self(5);
    pub(crate) const X6: Self = Self(6);
    pub(crate) const X7: Self = Self(7);
    pub(crate) const X8: Self = Self(8);
    pub(crate) const X9: Self = Self(9);
    pub(crate) const X10: Self = Self(10);
    pub(crate) const X11: Self = Self(11);
    pub(crate) const X12: Self = Self(12);
    pub(crate) const X13: Self = Self(13);
    pub(crate) const X14: Self = Self(14);
    pub(crate) const X15: Self = Self(15);
    /// Assembler scratch IP0 (never handed to the register allocator).
    pub(crate) const X16: Self = Self(16);
    /// Assembler scratch IP1 (never handed to the register allocator).
    pub(crate) const X17: Self = Self(17);
    // Note: X18 is platform-reserved on macOS Darwin and MUST NEVER be used.
    pub(crate) const X19: Self = Self(19);
    pub(crate) const X20: Self = Self(20);
    pub(crate) const X21: Self = Self(21);
    pub(crate) const X22: Self = Self(22);
    pub(crate) const X23: Self = Self(23);
    pub(crate) const X24: Self = Self(24);
    pub(crate) const X25: Self = Self(25);
    pub(crate) const X26: Self = Self(26);
    pub(crate) const X27: Self = Self(27);
    pub(crate) const X28: Self = Self(28);
    pub(crate) const FP: Self = Self(29);
    pub(crate) const LR: Self = Self(30);
    pub(crate) const SP: Self = Self(31);
    pub(crate) const XZR: Self = Self(31);

    #[inline]
    pub(crate) const fn idx(self) -> u32 {
        (self.0 & 31) as u32
    }
}

/// Floating-point / 128-bit NEON SIMD register `V0..V31`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct VReg(pub(crate) u8);

#[allow(dead_code)]
impl VReg {
    pub(crate) const V0: Self = Self(0);
    pub(crate) const V1: Self = Self(1);
    pub(crate) const V2: Self = Self(2);
    pub(crate) const V3: Self = Self(3);
    pub(crate) const V4: Self = Self(4);
    pub(crate) const V5: Self = Self(5);
    pub(crate) const V6: Self = Self(6);
    pub(crate) const V7: Self = Self(7);
    pub(crate) const V8: Self = Self(8);
    pub(crate) const V9: Self = Self(9);
    pub(crate) const V10: Self = Self(10);
    pub(crate) const V11: Self = Self(11);
    pub(crate) const V12: Self = Self(12);
    pub(crate) const V13: Self = Self(13);
    pub(crate) const V14: Self = Self(14);
    pub(crate) const V15: Self = Self(15);
    pub(crate) const V16: Self = Self(16);
    pub(crate) const V17: Self = Self(17);
    pub(crate) const V18: Self = Self(18);
    pub(crate) const V19: Self = Self(19);
    pub(crate) const V20: Self = Self(20);
    pub(crate) const V21: Self = Self(21);
    pub(crate) const V22: Self = Self(22);
    pub(crate) const V23: Self = Self(23);
    pub(crate) const V24: Self = Self(24);
    pub(crate) const V25: Self = Self(25);
    pub(crate) const V26: Self = Self(26);
    pub(crate) const V27: Self = Self(27);
    /// Scratch FP/NEON registers reserved for the emitter.
    pub(crate) const V28: Self = Self(28);
    pub(crate) const V29: Self = Self(29);
    pub(crate) const V30: Self = Self(30);
    pub(crate) const V31: Self = Self(31);

    #[inline]
    pub(crate) const fn idx(self) -> u32 {
        (self.0 & 31) as u32
    }
}

/// ARMv8 condition codes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
#[allow(dead_code)]
pub(crate) enum Cond {
    /// Equal (`Z == 1`). Float: `==` (false for NaN).
    Eq = 0b0000,
    /// Not equal (`Z == 0`). Float: `!=` (true for NaN).
    Ne = 0b0001,
    /// Unsigned `>=` (`C == 1`).
    Hs = 0b0010,
    /// Unsigned `<` (`C == 0`).
    Lo = 0b0011,
    /// Minus / negative (`N == 1`). Float: `<` (false for NaN!).
    Mi = 0b0100,
    /// Plus / non-negative (`N == 0`).
    Pl = 0b0101,
    /// Signed overflow set (`V == 1`).
    Vs = 0b0110,
    /// Signed overflow clear (`V == 0`).
    Vc = 0b0111,
    /// Unsigned `>` (`C == 1 && Z == 0`).
    Hi = 0b1000,
    /// Unsigned `<=` (`C == 0 || Z == 1`). Float: `<=` (false for NaN!).
    Ls = 0b1001,
    /// Signed `>=` (`N == V`). Float: `>=` (false for NaN!).
    Ge = 0b1010,
    /// Signed `<` (`N != V`). NOTE: true for float NaN — use [`Cond::Mi`] for float `<`.
    Lt = 0b1011,
    /// Signed `>` (`Z == 0 && N == V`). Float: `>` (false for NaN!).
    Gt = 0b1100,
    /// Signed `<=` (`Z == 1 || N != V`). NOTE: true for float NaN — use [`Cond::Ls`] for float `<=`.
    Le = 0b1101,
}

impl Cond {
    #[inline]
    pub(crate) const fn invert(self) -> Self {
        match self {
            Self::Eq => Self::Ne,
            Self::Ne => Self::Eq,
            Self::Hs => Self::Lo,
            Self::Lo => Self::Hs,
            Self::Mi => Self::Pl,
            Self::Pl => Self::Mi,
            Self::Vs => Self::Vc,
            Self::Vc => Self::Vs,
            Self::Hi => Self::Ls,
            Self::Ls => Self::Hi,
            Self::Ge => Self::Lt,
            Self::Lt => Self::Ge,
            Self::Gt => Self::Le,
            Self::Le => Self::Gt,
        }
    }
}

/// Label handle into [`Asm`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Label(pub(crate) u32);

#[derive(Clone, Copy, Debug)]
enum FixupKind {
    /// 26-bit signed instruction offset (`B`, `BL`): ±128 MiB.
    Branch26,
    /// 19-bit signed instruction offset (`B.cond`, `CBZ`, `CBNZ`): ±1 MiB.
    Branch19,
    /// 21-bit signed byte offset (`ADR`): ±1 MiB.
    Adr21,
    /// `ADRP` (page delta) + `ADD` (12-bit page offset): ±4 GiB, 2 instructions!
    /// Uses relative byte offset when finalized; wait — because `ADRP` depends
    /// on the runtime page alignment of the mapped buffer, we use `ADR` when
    /// within ±1 MiB and store 64-bit runtime addresses or a 32-bit signed
    /// byte offset relative to an `ADR` anchor for tables past 1 MiB.
    /// Signed 32-bit byte delta from `base_label` stored as a data word (jump table).
    Rel32 { base: Label },
}

#[derive(Clone, Copy, Debug)]
struct Fixup {
    at_byte: usize,
    target: Label,
    kind: FixupKind,
}

/// Direct AArch64 + NEON code and rodata buffer.
pub(crate) struct Asm {
    buf: Vec<u8>,
    labels: Vec<Option<usize>>,
    fixups: Vec<Fixup>,
    aot: bool,
    ext_relocs: Vec<crate::native::object::CodeReloc>,
}

#[inline]
const fn sf(wide: bool) -> u32 {
    if wide { 1 << 31 } else { 0 }
}

#[inline]
const fn ftype(f64_wide: bool) -> u32 {
    if f64_wide { 1 << 22 } else { 0 }
}

#[allow(dead_code)]
impl Asm {
    pub(crate) fn new() -> Self {
        Self {
            buf: Vec::with_capacity(1024),
            labels: Vec::with_capacity(64),
            fixups: Vec::with_capacity(64),
            aot: false,
            ext_relocs: Vec::new(),
        }
    }

    #[cfg_attr(not(feature = "aot-compile"), allow(dead_code))]
    pub(crate) fn new_aot() -> Self {
        Self {
            buf: Vec::with_capacity(1024),
            labels: Vec::with_capacity(64),
            fixups: Vec::with_capacity(64),
            aot: true,
            ext_relocs: Vec::new(),
        }
    }

    /// Current byte offset in the emitted buffer.
    #[inline]
    pub(crate) fn pos(&self) -> usize {
        self.buf.len()
    }

    /// Emits one 32-bit AArch64 instruction word (little-endian).
    #[inline]
    pub(crate) fn emit(&mut self, word: u32) {
        self.buf.extend_from_slice(&word.to_le_bytes());
    }

    /// Emits a raw 32-bit data word (for inline rodata / jump tables).
    #[inline]
    pub(crate) fn emit_u32(&mut self, word: u32) {
        self.buf.extend_from_slice(&word.to_le_bytes());
    }

    /// Emits a raw 64-bit data word.
    #[inline]
    pub(crate) fn emit_u64(&mut self, word: u64) {
        self.buf.extend_from_slice(&word.to_le_bytes());
    }

    /// Pads with zero bytes until `pos()` is a multiple of `align` (power of 2).
    pub(crate) fn align(&mut self, align: usize) {
        debug_assert!(align.is_power_of_two());
        let rem = self.buf.len() & (align - 1);
        if rem != 0 {
            self.buf.resize(self.buf.len() + (align - rem), 0);
        }
    }

    /// Creates an unbound label.
    pub(crate) fn label(&mut self) -> Label {
        let id = self.labels.len() as u32;
        self.labels.push(None);
        Label(id)
    }

    /// Binds `label` to the current byte offset.
    pub(crate) fn bind(&mut self, label: Label) {
        let slot = &mut self.labels[label.0 as usize];
        debug_assert!(slot.is_none(), "label bound twice");
        *slot = Some(self.buf.len());
    }

    /// Emits a 32-bit signed byte offset `target - base` into a jump table.
    pub(crate) fn emit_rel32(&mut self, base: Label, target: Label) {
        let at_byte = self.buf.len();
        self.emit_u32(0);
        self.fixups.push(Fixup {
            at_byte,
            target,
            kind: FixupKind::Rel32 { base },
        });
    }

    /// Resolves all label fixups and returns the finalized bytes.
    pub(crate) fn finish(self) -> Result<Vec<u8>, String> {
        self.finish_with_relocs().map(|(bytes, _)| bytes)
    }

    /// Resolves all label fixups and returns finalized bytes plus any AOT external relocations.
    pub(crate) fn finish_with_relocs(
        mut self,
    ) -> Result<(Vec<u8>, Vec<crate::native::object::CodeReloc>), String> {
        for fixup in &self.fixups {
            let target = self.labels[fixup.target.0 as usize]
                .ok_or_else(|| format!("unbound label {}", fixup.target.0))?;
            match fixup.kind {
                FixupKind::Branch26 => {
                    let delta = (target as isize) - (fixup.at_byte as isize);
                    if (delta & 3) != 0 {
                        return Err("unaligned Branch26 target".into());
                    }
                    let imm = delta >> 2;
                    if !(-(1 << 25)..(1 << 25)).contains(&imm) {
                        return Err(format!("Branch26 out of range: {delta} bytes"));
                    }
                    let cur = u32::from_le_bytes(
                        self.buf[fixup.at_byte..fixup.at_byte + 4]
                            .try_into()
                            .unwrap(),
                    );
                    let patched = (cur & !0x03FF_FFFF) | ((imm as u32) & 0x03FF_FFFF);
                    self.buf[fixup.at_byte..fixup.at_byte + 4]
                        .copy_from_slice(&patched.to_le_bytes());
                }
                FixupKind::Branch19 => {
                    let delta = (target as isize) - (fixup.at_byte as isize);
                    if (delta & 3) != 0 {
                        return Err("unaligned Branch19 target".into());
                    }
                    let imm = delta >> 2;
                    if !(-(1 << 18)..(1 << 18)).contains(&imm) {
                        return Err(format!("Branch19 out of range: {delta} bytes"));
                    }
                    let cur = u32::from_le_bytes(
                        self.buf[fixup.at_byte..fixup.at_byte + 4]
                            .try_into()
                            .unwrap(),
                    );
                    let patched = (cur & !(0x7FFFF << 5)) | (((imm as u32) & 0x7FFFF) << 5);
                    self.buf[fixup.at_byte..fixup.at_byte + 4]
                        .copy_from_slice(&patched.to_le_bytes());
                }
                FixupKind::Adr21 => {
                    let delta = (target as isize) - (fixup.at_byte as isize);
                    if !(-(1 << 20)..(1 << 20)).contains(&delta) {
                        return Err(format!("ADR out of range: {delta} bytes"));
                    }
                    let u = delta as u32;
                    let immlo = (u & 3) << 29;
                    let immhi = ((u >> 2) & 0x7FFFF) << 5;
                    let cur = u32::from_le_bytes(
                        self.buf[fixup.at_byte..fixup.at_byte + 4]
                            .try_into()
                            .unwrap(),
                    );
                    let patched = (cur & 0x1F) | (0b10000 << 24) | immlo | immhi;
                    self.buf[fixup.at_byte..fixup.at_byte + 4]
                        .copy_from_slice(&patched.to_le_bytes());
                }
                FixupKind::Rel32 { base } => {
                    let base_off = self.labels[base.0 as usize]
                        .ok_or_else(|| format!("unbound base label {}", base.0))?;
                    let delta = (target as isize) - (base_off as isize);
                    let val = i32::try_from(delta)
                        .map_err(|_| format!("Rel32 jump table offset out of range: {delta}"))?;
                    self.buf[fixup.at_byte..fixup.at_byte + 4].copy_from_slice(&val.to_le_bytes());
                }
            }
        }
        Ok((self.buf, self.ext_relocs))
    }

    // -------------------------------------------------------------------------
    // Moves & Immediates
    // -------------------------------------------------------------------------

    #[inline]
    pub(crate) fn nop(&mut self) {
        self.emit(0xD503_201F);
    }

    /// `MOV rd, rm` (32-bit `W` or 64-bit `X`, non-SP).
    #[inline]
    pub(crate) fn mov(&mut self, wide: bool, rd: Reg, rm: Reg) {
        if rd == rm && wide {
            return;
        }
        // ORR rd, XZR, rm
        self.emit(sf(wide) | 0x2A00_03E0 | (rm.idx() << 16) | rd.idx());
    }

    /// `MOV rd, sp` or `MOV sp, rn` (64-bit via `ADD rd, rn, #0`).
    #[inline]
    pub(crate) fn mov_sp(&mut self, rd: Reg, rn: Reg) {
        self.add_imm(true, rd, rn, 0);
    }

    #[inline]
    pub(crate) fn movz(&mut self, wide: bool, rd: Reg, imm16: u16, shift: u32) {
        debug_assert!(shift.is_multiple_of(16) && shift < if wide { 64 } else { 32 });
        let hw = shift / 16;
        self.emit(sf(wide) | 0x5280_0000 | (hw << 21) | (u32::from(imm16) << 5) | rd.idx());
    }

    #[inline]
    pub(crate) fn movn(&mut self, wide: bool, rd: Reg, imm16: u16, shift: u32) {
        debug_assert!(shift.is_multiple_of(16) && shift < if wide { 64 } else { 32 });
        let hw = shift / 16;
        self.emit(sf(wide) | 0x1280_0000 | (hw << 21) | (u32::from(imm16) << 5) | rd.idx());
    }

    #[inline]
    pub(crate) fn movk(&mut self, wide: bool, rd: Reg, imm16: u16, shift: u32) {
        debug_assert!(shift.is_multiple_of(16) && shift < if wide { 64 } else { 32 });
        let hw = shift / 16;
        self.emit(sf(wide) | 0x7280_0000 | (hw << 21) | (u32::from(imm16) << 5) | rd.idx());
    }

    /// Loads any 32-bit constant into `Wd` (zero-extended to `Xd`) in 1–2 instructions.
    pub(crate) fn mov_imm32(&mut self, rd: Reg, v: u32) {
        let lo = (v & 0xFFFF) as u16;
        let hi = (v >> 16) as u16;
        if hi == 0 {
            self.movz(false, rd, lo, 0);
        } else if lo == 0 {
            self.movz(false, rd, hi, 16);
        } else if hi == 0xFFFF {
            self.movn(false, rd, !lo, 0);
        } else if lo == 0xFFFF {
            self.movn(false, rd, !hi, 16);
        } else {
            self.movz(false, rd, lo, 0);
            self.movk(false, rd, hi, 16);
        }
    }

    /// Loads any 64-bit constant into `Xd` in 1–4 instructions.
    pub(crate) fn mov_imm64(&mut self, rd: Reg, v: u64) {
        if v <= 0xFFFF_FFFF {
            self.mov_imm32(rd, v as u32);
            return;
        }
        let chunks = [
            (v & 0xFFFF) as u16,
            ((v >> 16) & 0xFFFF) as u16,
            ((v >> 32) & 0xFFFF) as u16,
            ((v >> 48) & 0xFFFF) as u16,
        ];
        let zeros = chunks.iter().filter(|&&c| c == 0).count();
        let ones = chunks.iter().filter(|&&c| c == 0xFFFF).count();
        if ones > zeros {
            let mut started = false;
            for (i, &c) in chunks.iter().enumerate() {
                if c != 0xFFFF {
                    if !started {
                        self.movn(true, rd, !c, (i * 16) as u32);
                        started = true;
                    } else {
                        self.movk(true, rd, c, (i * 16) as u32);
                    }
                }
            }
            if !started {
                self.movn(true, rd, 0, 0);
            }
        } else {
            let mut started = false;
            for (i, &c) in chunks.iter().enumerate() {
                if c != 0 {
                    if !started {
                        self.movz(true, rd, c, (i * 16) as u32);
                        started = true;
                    } else {
                        self.movk(true, rd, c, (i * 16) as u32);
                    }
                }
            }
            if !started {
                self.movz(true, rd, 0, 0);
            }
        }
    }

    /// `ADR Xd, label` (PC-relative address within ±1 MiB).
    pub(crate) fn adr(&mut self, rd: Reg, target: Label) {
        let at_byte = self.buf.len();
        self.emit(0x1000_0000 | rd.idx());
        self.fixups.push(Fixup {
            at_byte,
            target,
            kind: FixupKind::Adr21,
        });
    }

    // -------------------------------------------------------------------------
    // Scalar Integer Arithmetic & Bitwise
    // -------------------------------------------------------------------------

    #[inline]
    pub(crate) fn add_imm(&mut self, wide: bool, rd: Reg, rn: Reg, imm12: u32) {
        debug_assert!(imm12 < 4096);
        self.emit(sf(wide) | 0x1100_0000 | (imm12 << 10) | (rn.idx() << 5) | rd.idx());
    }

    #[inline]
    pub(crate) fn adds_imm(&mut self, wide: bool, rd: Reg, rn: Reg, imm12: u32) {
        debug_assert!(imm12 < 4096);
        self.emit(sf(wide) | 0x3100_0000 | (imm12 << 10) | (rn.idx() << 5) | rd.idx());
    }

    #[inline]
    pub(crate) fn add_imm_lsl12(&mut self, wide: bool, rd: Reg, rn: Reg, imm12: u32) {
        debug_assert!(imm12 < 4096);
        self.emit(sf(wide) | 0x1140_0000 | (imm12 << 10) | (rn.idx() << 5) | rd.idx());
    }

    #[inline]
    pub(crate) fn sub_imm(&mut self, wide: bool, rd: Reg, rn: Reg, imm12: u32) {
        debug_assert!(imm12 < 4096);
        self.emit(sf(wide) | 0x5100_0000 | (imm12 << 10) | (rn.idx() << 5) | rd.idx());
    }

    #[inline]
    pub(crate) fn subs_imm(&mut self, wide: bool, rd: Reg, rn: Reg, imm12: u32) {
        debug_assert!(imm12 < 4096);
        self.emit(sf(wide) | 0x7100_0000 | (imm12 << 10) | (rn.idx() << 5) | rd.idx());
    }

    #[inline]
    pub(crate) fn sub_imm_lsl12(&mut self, wide: bool, rd: Reg, rn: Reg, imm12: u32) {
        debug_assert!(imm12 < 4096);
        self.emit(sf(wide) | 0x5140_0000 | (imm12 << 10) | (rn.idx() << 5) | rd.idx());
    }

    /// Adds signed `delta` to `rn` into `rd` (safe with `SP`, uses `scratch` if large).
    pub(crate) fn add_signed_imm(
        &mut self,
        wide: bool,
        rd: Reg,
        rn: Reg,
        delta: i64,
        scratch: Reg,
    ) {
        if delta == 0 {
            if rd != rn {
                if rd == Reg::SP || rn == Reg::SP {
                    self.mov_sp(rd, rn);
                } else {
                    self.mov(wide, rd, rn);
                }
            }
            return;
        }
        let abs = delta.unsigned_abs();
        if abs < 4096 {
            if delta > 0 {
                self.add_imm(wide, rd, rn, abs as u32);
            } else {
                self.sub_imm(wide, rd, rn, abs as u32);
            }
        } else if abs < (4096 << 12) && (abs & 0xFFF) == 0 {
            if delta > 0 {
                self.add_imm_lsl12(wide, rd, rn, (abs >> 12) as u32);
            } else {
                self.sub_imm_lsl12(wide, rd, rn, (abs >> 12) as u32);
            }
        } else if abs < (4096 << 12) {
            let hi = (abs >> 12) as u32;
            let lo = (abs & 0xFFF) as u32;
            if delta > 0 {
                self.add_imm_lsl12(wide, rd, rn, hi);
                self.add_imm(wide, rd, rd, lo);
            } else {
                self.sub_imm_lsl12(wide, rd, rn, hi);
                self.sub_imm(wide, rd, rd, lo);
            }
        } else {
            if wide {
                self.mov_imm64(scratch, delta as u64);
            } else {
                self.mov_imm32(scratch, delta as u32);
            }
            if rd == Reg::SP || rn == Reg::SP {
                // ADD (extended reg) supports SP in rd/rn
                self.emit(
                    sf(wide) | 0x0B20_6000 | (scratch.idx() << 16) | (rn.idx() << 5) | rd.idx(),
                );
            } else {
                self.add(wide, rd, rn, scratch);
            }
        }
    }

    #[inline]
    pub(crate) fn cmp_imm(&mut self, wide: bool, rn: Reg, imm12: u32) {
        debug_assert!(imm12 < 4096);
        self.emit(sf(wide) | 0x7100_001F | (imm12 << 10) | (rn.idx() << 5));
    }

    #[inline]
    pub(crate) fn cmn_imm(&mut self, wide: bool, rn: Reg, imm12: u32) {
        debug_assert!(imm12 < 4096);
        self.emit(sf(wide) | 0x3100_001F | (imm12 << 10) | (rn.idx() << 5));
    }

    #[inline]
    pub(crate) fn add(&mut self, wide: bool, rd: Reg, rn: Reg, rm: Reg) {
        self.emit(sf(wide) | 0x0B00_0000 | (rm.idx() << 16) | (rn.idx() << 5) | rd.idx());
    }

    #[inline]
    pub(crate) fn adds(&mut self, wide: bool, rd: Reg, rn: Reg, rm: Reg) {
        self.emit(sf(wide) | 0x2B00_0000 | (rm.idx() << 16) | (rn.idx() << 5) | rd.idx());
    }

    #[inline]
    pub(crate) fn sub(&mut self, wide: bool, rd: Reg, rn: Reg, rm: Reg) {
        self.emit(sf(wide) | 0x4B00_0000 | (rm.idx() << 16) | (rn.idx() << 5) | rd.idx());
    }

    #[inline]
    pub(crate) fn subs(&mut self, wide: bool, rd: Reg, rn: Reg, rm: Reg) {
        self.emit(sf(wide) | 0x6B00_0000 | (rm.idx() << 16) | (rn.idx() << 5) | rd.idx());
    }

    #[inline]
    pub(crate) fn cmp(&mut self, wide: bool, rn: Reg, rm: Reg) {
        self.subs(wide, Reg::XZR, rn, rm);
    }

    /// `CMP Xn, Wm, SXTW` (used for 32-bit signed mul overflow check).
    #[inline]
    pub(crate) fn cmp_sxtw(&mut self, xn: Reg, wm: Reg) {
        self.emit(0xEB20_C01F | (wm.idx() << 16) | (xn.idx() << 5));
    }

    /// `CMP Xn, Xm, ASR #63` (used for 64-bit signed mul overflow check).
    #[inline]
    pub(crate) fn cmp_asr63(&mut self, xn: Reg, xm: Reg) {
        self.emit(0xEB80_FC1F | (xm.idx() << 16) | (xn.idx() << 5));
    }

    /// `ADD Xd, Xn, Wm, UXTW` (base + zero-extended 32-bit byte offset).
    #[inline]
    pub(crate) fn add_uxtw(&mut self, xd: Reg, xn: Reg, wm: Reg) {
        self.emit(0x8B20_4000 | (wm.idx() << 16) | (xn.idx() << 5) | xd.idx());
    }

    /// `ADD rd, rn, rm, LSL #shift`.
    #[inline]
    pub(crate) fn add_lsl(&mut self, wide: bool, rd: Reg, rn: Reg, rm: Reg, shift: u32) {
        debug_assert!(shift < if wide { 64 } else { 32 });
        self.emit(
            sf(wide) | 0x0B00_0000 | (rm.idx() << 16) | (shift << 10) | (rn.idx() << 5) | rd.idx(),
        );
    }

    #[inline]
    pub(crate) fn neg(&mut self, wide: bool, rd: Reg, rm: Reg) {
        self.sub(wide, rd, Reg::XZR, rm);
    }

    #[inline]
    pub(crate) fn negs(&mut self, wide: bool, rd: Reg, rm: Reg) {
        self.subs(wide, rd, Reg::XZR, rm);
    }

    #[inline]
    pub(crate) fn mul(&mut self, wide: bool, rd: Reg, rn: Reg, rm: Reg) {
        self.emit(sf(wide) | 0x1B00_7C00 | (rm.idx() << 16) | (rn.idx() << 5) | rd.idx());
    }

    /// `MADD rd, rn, rm, ra` (`rd = ra + rn * rm`).
    #[inline]
    pub(crate) fn madd(&mut self, wide: bool, rd: Reg, rn: Reg, rm: Reg, ra: Reg) {
        self.emit(
            sf(wide)
                | 0x1B00_0000
                | (rm.idx() << 16)
                | (ra.idx() << 10)
                | (rn.idx() << 5)
                | rd.idx(),
        );
    }

    /// `MSUB rd, rn, rm, ra` (`rd = ra - rn * rm`).
    #[inline]
    pub(crate) fn msub(&mut self, wide: bool, rd: Reg, rn: Reg, rm: Reg, ra: Reg) {
        self.emit(
            sf(wide)
                | 0x1B00_8000
                | (rm.idx() << 16)
                | (ra.idx() << 10)
                | (rn.idx() << 5)
                | rd.idx(),
        );
    }

    /// `SMULL Xd, Wn, Wm` (`Xd = sext(Wn) * sext(Wm)`).
    #[inline]
    pub(crate) fn smull(&mut self, xd: Reg, wn: Reg, wm: Reg) {
        self.emit(0x9B20_7C00 | (wm.idx() << 16) | (wn.idx() << 5) | xd.idx());
    }

    /// `UMULL Xd, Wn, Wm` (`Xd = zext(Wn) * zext(Wm)`).
    #[inline]
    pub(crate) fn umull(&mut self, xd: Reg, wn: Reg, wm: Reg) {
        self.emit(0x9BA0_7C00 | (wm.idx() << 16) | (wn.idx() << 5) | xd.idx());
    }

    /// `SMULH Xd, Xn, Xm` (high 64 bits of signed 64×64 product).
    #[inline]
    pub(crate) fn smulh(&mut self, xd: Reg, xn: Reg, xm: Reg) {
        self.emit(0x9B40_7C00 | (xm.idx() << 16) | (xn.idx() << 5) | xd.idx());
    }

    /// `UMULH Xd, Xn, Xm` (high 64 bits of unsigned 64×64 product).
    #[inline]
    pub(crate) fn umulh(&mut self, xd: Reg, xn: Reg, xm: Reg) {
        self.emit(0x9BC0_7C00 | (xm.idx() << 16) | (xn.idx() << 5) | xd.idx());
    }

    #[inline]
    pub(crate) fn sdiv(&mut self, wide: bool, rd: Reg, rn: Reg, rm: Reg) {
        self.emit(sf(wide) | 0x1AC0_0C00 | (rm.idx() << 16) | (rn.idx() << 5) | rd.idx());
    }

    #[inline]
    pub(crate) fn udiv(&mut self, wide: bool, rd: Reg, rn: Reg, rm: Reg) {
        self.emit(sf(wide) | 0x1AC0_0800 | (rm.idx() << 16) | (rn.idx() << 5) | rd.idx());
    }

    #[inline]
    pub(crate) fn and(&mut self, wide: bool, rd: Reg, rn: Reg, rm: Reg) {
        self.emit(sf(wide) | 0x0A00_0000 | (rm.idx() << 16) | (rn.idx() << 5) | rd.idx());
    }

    #[inline]
    pub(crate) fn orr(&mut self, wide: bool, rd: Reg, rn: Reg, rm: Reg) {
        self.emit(sf(wide) | 0x2A00_0000 | (rm.idx() << 16) | (rn.idx() << 5) | rd.idx());
    }

    #[inline]
    pub(crate) fn eor(&mut self, wide: bool, rd: Reg, rn: Reg, rm: Reg) {
        self.emit(sf(wide) | 0x4A00_0000 | (rm.idx() << 16) | (rn.idx() << 5) | rd.idx());
    }

    /// Encodes a 32-bit ARMv8 logical bitmask immediate (`val != 0 && val != u32::MAX`)
    /// into `(immr, imms)` for 32-bit `AND`/`ORR`/`EOR`/`TST` (`sf=0, N=0`).
    pub(crate) fn encode_bitmask_imm32(val: u32) -> Option<(u32, u32)> {
        if val == 0 || val == u32::MAX {
            return None;
        }
        // Find smallest repeating element size in {2, 4, 8, 16, 32}.
        let mut size = 32u32;
        while size > 2 {
            let half = size >> 1;
            if val == val.rotate_right(half) {
                size = half;
            } else {
                break;
            }
        }
        let mask = (1u64 << size) - 1;
        let pat = u64::from(val) & mask;
        let ones = pat.count_ones();
        if ones == 0 || ones == size {
            return None;
        }
        let target = (1u64 << ones) - 1;
        // Find right-rotation `rot` in `0..size` that turns `pat` into `target`.
        for rot in 0..size {
            let rotated = if rot == 0 {
                pat
            } else {
                ((pat >> rot) | (pat << (size - rot))) & mask
            };
            if rotated == target {
                let immr = (size - rot) % size;
                let imms = ((!(size * 2 - 1)) & 0x3F) | (ones - 1);
                return Some((immr, imms));
            }
        }
        None
    }

    /// `AND Wd, Wn, #imm` (`encode_bitmask_imm32` encoded).
    #[inline]
    pub(crate) fn and_imm32(&mut self, rd: Reg, rn: Reg, immr: u32, imms: u32) {
        self.emit(0x1200_0000 | (immr << 16) | (imms << 10) | (rn.idx() << 5) | rd.idx());
    }

    /// `ORR Wd, Wn, #imm` (`encode_bitmask_imm32` encoded).
    #[inline]
    pub(crate) fn orr_imm32(&mut self, rd: Reg, rn: Reg, immr: u32, imms: u32) {
        self.emit(0x3200_0000 | (immr << 16) | (imms << 10) | (rn.idx() << 5) | rd.idx());
    }

    /// `EOR Wd, Wn, #imm` (`encode_bitmask_imm32` encoded).
    #[inline]
    pub(crate) fn eor_imm32(&mut self, rd: Reg, rn: Reg, immr: u32, imms: u32) {
        self.emit(0x5200_0000 | (immr << 16) | (imms << 10) | (rn.idx() << 5) | rd.idx());
    }

    /// `TST Wn, #imm` (`ANDS WZR, Wn, #imm`, `encode_bitmask_imm32` encoded).
    #[inline]
    pub(crate) fn tst_imm32(&mut self, rn: Reg, immr: u32, imms: u32) {
        self.emit(0x7200_0000 | (immr << 16) | (imms << 10) | (rn.idx() << 5) | 31);
    }

    /// `TST Rn, Rm` (`ANDS XZR/WZR, Rn, Rm`).
    #[inline]
    pub(crate) fn tst(&mut self, wide: bool, rn: Reg, rm: Reg) {
        self.emit(sf(wide) | 0x6A00_0000 | (rm.idx() << 16) | (rn.idx() << 5) | 31);
    }

    /// `AND rd, rn, #((1 << bits) - 1)` for `1 <= bits < width` (e.g. `bits = 8` for `0xFF`).
    #[inline]
    pub(crate) fn and_low_bits(&mut self, wide: bool, rd: Reg, rn: Reg, bits: u32) {
        debug_assert!(bits >= 1 && bits < if wide { 64 } else { 32 });
        let n_bit = if wide { 1 << 22 } else { 0 };
        self.emit(sf(wide) | 0x1200_0000 | n_bit | ((bits - 1) << 10) | (rn.idx() << 5) | rd.idx());
    }

    /// `ORR rd, rn, #((1 << bits) - 1)` for `1 <= bits < width`.
    #[inline]
    pub(crate) fn orr_low_bits(&mut self, wide: bool, rd: Reg, rn: Reg, bits: u32) {
        debug_assert!(bits >= 1 && bits < if wide { 64 } else { 32 });
        let n_bit = if wide { 1 << 22 } else { 0 };
        self.emit(sf(wide) | 0x3200_0000 | n_bit | ((bits - 1) << 10) | (rn.idx() << 5) | rd.idx());
    }

    /// `EOR rd, rn, #1` (boolean invert).
    #[inline]
    pub(crate) fn eor_one(&mut self, wide: bool, rd: Reg, rn: Reg) {
        let n_bit = if wide { 1 << 22 } else { 0 };
        self.emit(sf(wide) | 0x5200_0000 | n_bit | (rn.idx() << 5) | rd.idx());
    }

    #[inline]
    pub(crate) fn lslv(&mut self, wide: bool, rd: Reg, rn: Reg, rm: Reg) {
        self.emit(sf(wide) | 0x1AC0_2000 | (rm.idx() << 16) | (rn.idx() << 5) | rd.idx());
    }

    #[inline]
    pub(crate) fn lsrv(&mut self, wide: bool, rd: Reg, rn: Reg, rm: Reg) {
        self.emit(sf(wide) | 0x1AC0_2400 | (rm.idx() << 16) | (rn.idx() << 5) | rd.idx());
    }

    #[inline]
    pub(crate) fn asrv(&mut self, wide: bool, rd: Reg, rn: Reg, rm: Reg) {
        self.emit(sf(wide) | 0x1AC0_2800 | (rm.idx() << 16) | (rn.idx() << 5) | rd.idx());
    }

    #[inline]
    pub(crate) fn rorv(&mut self, wide: bool, rd: Reg, rn: Reg, rm: Reg) {
        self.emit(sf(wide) | 0x1AC0_2C00 | (rm.idx() << 16) | (rn.idx() << 5) | rd.idx());
    }

    /// `LSL rd, rn, #shift` (`1 <= shift < width`).
    #[inline]
    pub(crate) fn lsl_imm(&mut self, wide: bool, rd: Reg, rn: Reg, shift: u32) {
        let w = if wide { 64 } else { 32 };
        if shift == 0 {
            self.mov(wide, rd, rn);
            return;
        }
        debug_assert!(shift < w);
        let n_bit = if wide { 1 << 22 } else { 0 };
        let immr = (w - shift) & (w - 1);
        let imms = w - 1 - shift;
        self.emit(
            sf(wide)
                | 0x5300_0000
                | n_bit
                | (immr << 16)
                | (imms << 10)
                | (rn.idx() << 5)
                | rd.idx(),
        );
    }

    /// `LSR rd, rn, #shift` (`0 <= shift < width`).
    #[inline]
    pub(crate) fn lsr_imm(&mut self, wide: bool, rd: Reg, rn: Reg, shift: u32) {
        let w = if wide { 64 } else { 32 };
        if shift == 0 {
            self.mov(wide, rd, rn);
            return;
        }
        debug_assert!(shift < w);
        let n_bit = if wide { 1 << 22 } else { 0 };
        let imms = w - 1;
        self.emit(
            sf(wide)
                | 0x5300_0000
                | n_bit
                | (shift << 16)
                | (imms << 10)
                | (rn.idx() << 5)
                | rd.idx(),
        );
    }

    /// `ASR rd, rn, #shift` (`0 <= shift < width`).
    #[inline]
    pub(crate) fn asr_imm(&mut self, wide: bool, rd: Reg, rn: Reg, shift: u32) {
        let w = if wide { 64 } else { 32 };
        if shift == 0 {
            self.mov(wide, rd, rn);
            return;
        }
        debug_assert!(shift < w);
        let n_bit = if wide { 1 << 22 } else { 0 };
        let imms = w - 1;
        self.emit(
            sf(wide)
                | 0x1300_0000
                | n_bit
                | (shift << 16)
                | (imms << 10)
                | (rn.idx() << 5)
                | rd.idx(),
        );
    }

    /// `SXTW Xd, Wn` (sign-extend 32-bit to 64-bit).
    #[inline]
    pub(crate) fn sxtw(&mut self, xd: Reg, wn: Reg) {
        self.emit(0x9340_7C00 | (wn.idx() << 5) | xd.idx());
    }

    /// `UXTW Xd, Wn` (zero-extend 32-bit to 64-bit via 32-bit `MOV Wd, Wn`).
    #[inline]
    pub(crate) fn uxtw(&mut self, xd: Reg, wn: Reg) {
        self.mov(false, xd, wn);
    }

    #[inline]
    pub(crate) fn rbit(&mut self, wide: bool, rd: Reg, rn: Reg) {
        self.emit(sf(wide) | 0x5AC0_0000 | (rn.idx() << 5) | rd.idx());
    }

    #[inline]
    pub(crate) fn clz(&mut self, wide: bool, rd: Reg, rn: Reg) {
        self.emit(sf(wide) | 0x5AC0_1000 | (rn.idx() << 5) | rd.idx());
    }

    #[inline]
    pub(crate) fn csel(&mut self, wide: bool, rd: Reg, rn: Reg, rm: Reg, cond: Cond) {
        self.emit(
            sf(wide)
                | 0x1A80_0000
                | (rm.idx() << 16)
                | ((cond as u32) << 12)
                | (rn.idx() << 5)
                | rd.idx(),
        );
    }

    #[inline]
    pub(crate) fn csneg(&mut self, wide: bool, rd: Reg, rn: Reg, rm: Reg, cond: Cond) {
        self.emit(
            sf(wide)
                | 0x5A80_0400
                | (rm.idx() << 16)
                | ((cond as u32) << 12)
                | (rn.idx() << 5)
                | rd.idx(),
        );
    }

    /// `CSET rd, cond` (`1` if `cond`, else `0`).
    #[inline]
    pub(crate) fn cset(&mut self, wide: bool, rd: Reg, cond: Cond) {
        let inv = cond.invert() as u32;
        self.emit(sf(wide) | 0x1A9F_07E0 | (inv << 12) | rd.idx());
    }

    // -------------------------------------------------------------------------
    // Branches & Calls
    // -------------------------------------------------------------------------

    pub(crate) fn b(&mut self, target: Label) {
        let at_byte = self.buf.len();
        self.emit(0x1400_0000);
        self.fixups.push(Fixup {
            at_byte,
            target,
            kind: FixupKind::Branch26,
        });
    }

    pub(crate) fn bl(&mut self, target: Label) {
        let at_byte = self.buf.len();
        self.emit(0x9400_0000);
        self.fixups.push(Fixup {
            at_byte,
            target,
            kind: FixupKind::Branch26,
        });
    }

    pub(crate) fn b_cond(&mut self, cond: Cond, target: Label) {
        let at_byte = self.buf.len();
        self.emit(0x5400_0000 | (cond as u32));
        self.fixups.push(Fixup {
            at_byte,
            target,
            kind: FixupKind::Branch19,
        });
    }

    pub(crate) fn cbz(&mut self, wide: bool, rt: Reg, target: Label) {
        let at_byte = self.buf.len();
        self.emit(sf(wide) | 0x3400_0000 | rt.idx());
        self.fixups.push(Fixup {
            at_byte,
            target,
            kind: FixupKind::Branch19,
        });
    }

    pub(crate) fn cbnz(&mut self, wide: bool, rt: Reg, target: Label) {
        let at_byte = self.buf.len();
        self.emit(sf(wide) | 0x3500_0000 | rt.idx());
        self.fixups.push(Fixup {
            at_byte,
            target,
            kind: FixupKind::Branch19,
        });
    }

    #[inline]
    pub(crate) fn br(&mut self, rn: Reg) {
        self.emit(0xD61F_0000 | (rn.idx() << 5));
    }

    #[inline]
    pub(crate) fn blr(&mut self, rn: Reg) {
        self.emit(0xD63F_0000 | (rn.idx() << 5));
    }

    #[inline]
    pub(crate) fn ret(&mut self) {
        self.emit(0xD65F_03C0);
    }

    /// Calls an absolute C-ABI function pointer via scratch register `X16` (JIT)
    /// or emits a relocatable `BL #0` instruction targeting the C symbol (AOT).
    pub(crate) fn call_abs(&mut self, addr: usize) {
        if self.aot {
            let symbol = crate::helper_symbol_name(addr)
                .unwrap_or_else(|| panic!("unknown AOT helper address {addr:#x}"));
            let offset = self.buf.len();
            self.emit(0x9400_0000); // BL #0
            self.ext_relocs
                .push(crate::native::object::CodeReloc { offset, symbol });
            return;
        }
        self.mov_imm64(Reg::X16, addr as u64);
        self.blr(Reg::X16);
    }

    // -------------------------------------------------------------------------
    // Memory: Scalar Loads / Stores, Stack Pairs, Atomics
    // -------------------------------------------------------------------------

    /// `LDR Wt/Xt, [Xn, #off]` (handles any signed byte offset using `X17` if out of range).
    pub(crate) fn ldr(&mut self, wide: bool, rt: Reg, rn: Reg, off: i32) {
        let scale = if wide { 8 } else { 4 };
        let base_op = if wide { 0xF940_0000 } else { 0xB940_0000 };
        if off >= 0 && (off % scale) == 0 && (off / scale) < 4096 {
            let imm12 = (off / scale) as u32;
            self.emit(base_op | (imm12 << 10) | (rn.idx() << 5) | rt.idx());
        } else if (-256..=255).contains(&off) {
            let u9 = (off as u32) & 0x1FF;
            let op = if wide { 0xF840_0000 } else { 0xB840_0000 };
            self.emit(op | (u9 << 12) | (rn.idx() << 5) | rt.idx());
        } else {
            self.add_signed_imm(true, Reg::X17, rn, i64::from(off), Reg::X16);
            self.emit(base_op | (Reg::X17.idx() << 5) | rt.idx());
        }
    }

    /// `STR Wt/Xt, [Xn, #off]` (handles any signed byte offset using `X17` if out of range).
    pub(crate) fn str(&mut self, wide: bool, rt: Reg, rn: Reg, off: i32) {
        let scale = if wide { 8 } else { 4 };
        let base_op = if wide { 0xF900_0000 } else { 0xB900_0000 };
        if off >= 0 && (off % scale) == 0 && (off / scale) < 4096 {
            let imm12 = (off / scale) as u32;
            self.emit(base_op | (imm12 << 10) | (rn.idx() << 5) | rt.idx());
        } else if (-256..=255).contains(&off) {
            let u9 = (off as u32) & 0x1FF;
            let op = if wide { 0xF800_0000 } else { 0xB800_0000 };
            self.emit(op | (u9 << 12) | (rn.idx() << 5) | rt.idx());
        } else {
            self.add_signed_imm(true, Reg::X17, rn, i64::from(off), Reg::X16);
            self.emit(base_op | (Reg::X17.idx() << 5) | rt.idx());
        }
    }

    pub(crate) fn ldrb(&mut self, wt: Reg, rn: Reg, off: i32) {
        if (0..4096).contains(&off) {
            self.emit(0x3940_0000 | ((off as u32) << 10) | (rn.idx() << 5) | wt.idx());
        } else if (-256..=255).contains(&off) {
            self.emit(0x3840_0000 | (((off as u32) & 0x1FF) << 12) | (rn.idx() << 5) | wt.idx());
        } else {
            self.add_signed_imm(true, Reg::X17, rn, i64::from(off), Reg::X16);
            self.emit(0x3940_0000 | (Reg::X17.idx() << 5) | wt.idx());
        }
    }

    pub(crate) fn ldrsb(&mut self, wt: Reg, rn: Reg, off: i32) {
        if (0..4096).contains(&off) {
            self.emit(0x39C0_0000 | ((off as u32) << 10) | (rn.idx() << 5) | wt.idx());
        } else if (-256..=255).contains(&off) {
            self.emit(0x38C0_0000 | (((off as u32) & 0x1FF) << 12) | (rn.idx() << 5) | wt.idx());
        } else {
            self.add_signed_imm(true, Reg::X17, rn, i64::from(off), Reg::X16);
            self.emit(0x39C0_0000 | (Reg::X17.idx() << 5) | wt.idx());
        }
    }

    pub(crate) fn ldrh(&mut self, wt: Reg, rn: Reg, off: i32) {
        if off >= 0 && (off & 1) == 0 && (off >> 1) < 4096 {
            self.emit(0x7940_0000 | (((off >> 1) as u32) << 10) | (rn.idx() << 5) | wt.idx());
        } else if (-256..=255).contains(&off) {
            self.emit(0x7840_0000 | (((off as u32) & 0x1FF) << 12) | (rn.idx() << 5) | wt.idx());
        } else {
            self.add_signed_imm(true, Reg::X17, rn, i64::from(off), Reg::X16);
            self.emit(0x7940_0000 | (Reg::X17.idx() << 5) | wt.idx());
        }
    }

    pub(crate) fn ldrsh(&mut self, wt: Reg, rn: Reg, off: i32) {
        if off >= 0 && (off & 1) == 0 && (off >> 1) < 4096 {
            self.emit(0x79C0_0000 | (((off >> 1) as u32) << 10) | (rn.idx() << 5) | wt.idx());
        } else if (-256..=255).contains(&off) {
            self.emit(0x78C0_0000 | (((off as u32) & 0x1FF) << 12) | (rn.idx() << 5) | wt.idx());
        } else {
            self.add_signed_imm(true, Reg::X17, rn, i64::from(off), Reg::X16);
            self.emit(0x79C0_0000 | (Reg::X17.idx() << 5) | wt.idx());
        }
    }

    pub(crate) fn strb(&mut self, wt: Reg, rn: Reg, off: i32) {
        if (0..4096).contains(&off) {
            self.emit(0x3900_0000 | ((off as u32) << 10) | (rn.idx() << 5) | wt.idx());
        } else if (-256..=255).contains(&off) {
            self.emit(0x3800_0000 | (((off as u32) & 0x1FF) << 12) | (rn.idx() << 5) | wt.idx());
        } else {
            self.add_signed_imm(true, Reg::X17, rn, i64::from(off), Reg::X16);
            self.emit(0x3900_0000 | (Reg::X17.idx() << 5) | wt.idx());
        }
    }

    pub(crate) fn strh(&mut self, wt: Reg, rn: Reg, off: i32) {
        if off >= 0 && (off & 1) == 0 && (off >> 1) < 4096 {
            self.emit(0x7900_0000 | (((off >> 1) as u32) << 10) | (rn.idx() << 5) | wt.idx());
        } else if (-256..=255).contains(&off) {
            self.emit(0x7800_0000 | (((off as u32) & 0x1FF) << 12) | (rn.idx() << 5) | wt.idx());
        } else {
            self.add_signed_imm(true, Reg::X17, rn, i64::from(off), Reg::X16);
            self.emit(0x7900_0000 | (Reg::X17.idx() << 5) | wt.idx());
        }
    }

    /// `LDRSW Xt, [Xn, Xm, LSL #2]` (signed 32-bit jump-table load).
    #[inline]
    pub(crate) fn ldrsw_reg_lsl2(&mut self, xt: Reg, xn: Reg, xm: Reg) {
        self.emit(0xB8A0_7800 | (xm.idx() << 16) | (xn.idx() << 5) | xt.idx());
    }

    /// `LDRSW Xt, [Xn, Wm, UXTW #2]` (signed 32-bit jump-table load with zero-extended 32-bit index).
    #[inline]
    pub(crate) fn ldrsw_reg_uxtw2(&mut self, xt: Reg, xn: Reg, wm: Reg) {
        self.emit(0xB8A0_5800 | (wm.idx() << 16) | (xn.idx() << 5) | xt.idx());
    }

    /// `LDRB Wt, [Xn, Wm, UXTW]`.
    #[inline]
    pub(crate) fn ldrb_reg_uxtw(&mut self, wt: Reg, xn: Reg, wm: Reg) {
        self.emit(0x3860_4800 | (wm.idx() << 16) | (xn.idx() << 5) | wt.idx());
    }

    /// `LDRSB Wt, [Xn, Wm, UXTW]`.
    #[inline]
    pub(crate) fn ldrsb_reg_uxtw(&mut self, wt: Reg, xn: Reg, wm: Reg) {
        self.emit(0x38E0_4800 | (wm.idx() << 16) | (xn.idx() << 5) | wt.idx());
    }

    /// `LDRH Wt, [Xn, Wm, UXTW #1]`.
    #[inline]
    pub(crate) fn ldrh_reg_uxtw1(&mut self, wt: Reg, xn: Reg, wm: Reg) {
        self.emit(0x7860_5800 | (wm.idx() << 16) | (xn.idx() << 5) | wt.idx());
    }

    /// `LDRSH Wt, [Xn, Wm, UXTW #1]`.
    #[inline]
    pub(crate) fn ldrsh_reg_uxtw1(&mut self, wt: Reg, xn: Reg, wm: Reg) {
        self.emit(0x78E0_5800 | (wm.idx() << 16) | (xn.idx() << 5) | wt.idx());
    }

    /// `LDR Wt, [Xn, Wm, UXTW #2]`.
    #[inline]
    pub(crate) fn ldr_w_reg_uxtw2(&mut self, wt: Reg, xn: Reg, wm: Reg) {
        self.emit(0xB860_5800 | (wm.idx() << 16) | (xn.idx() << 5) | wt.idx());
    }

    /// `LDR St, [Xn, Wm, UXTW #2]`.
    #[inline]
    pub(crate) fn ldr_s_reg_uxtw2(&mut self, vt: VReg, xn: Reg, wm: Reg) {
        self.emit(0xBC60_5800 | (wm.idx() << 16) | (xn.idx() << 5) | vt.idx());
    }

    /// `STRB Wt, [Xn, Wm, UXTW]`.
    #[inline]
    pub(crate) fn strb_reg_uxtw(&mut self, wt: Reg, xn: Reg, wm: Reg) {
        self.emit(0x3820_4800 | (wm.idx() << 16) | (xn.idx() << 5) | wt.idx());
    }

    /// `STRH Wt, [Xn, Wm, UXTW #1]`.
    #[inline]
    pub(crate) fn strh_reg_uxtw1(&mut self, wt: Reg, xn: Reg, wm: Reg) {
        self.emit(0x7820_5800 | (wm.idx() << 16) | (xn.idx() << 5) | wt.idx());
    }

    /// `STR Wt, [Xn, Wm, UXTW #2]`.
    #[inline]
    pub(crate) fn str_w_reg_uxtw2(&mut self, wt: Reg, xn: Reg, wm: Reg) {
        self.emit(0xB820_5800 | (wm.idx() << 16) | (xn.idx() << 5) | wt.idx());
    }

    /// `LDR Wt, [Xn, Xm, LSL #2]`.
    #[inline]
    pub(crate) fn ldr_w_reg_lsl2(&mut self, wt: Reg, xn: Reg, xm: Reg) {
        self.emit(0xB860_7800 | (xm.idx() << 16) | (xn.idx() << 5) | wt.idx());
    }

    /// `LDR Xt, [Xn, Xm, LSL #3]`.
    #[inline]
    pub(crate) fn ldr_x_reg_lsl3(&mut self, xt: Reg, xn: Reg, xm: Reg) {
        self.emit(0xF860_7800 | (xm.idx() << 16) | (xn.idx() << 5) | xt.idx());
    }

    /// `STR Xt, [Xn, Xm, LSL #3]`.
    #[inline]
    pub(crate) fn str_x_reg_lsl3(&mut self, xt: Reg, xn: Reg, xm: Reg) {
        self.emit(0xF820_7800 | (xm.idx() << 16) | (xn.idx() << 5) | xt.idx());
    }

    /// `LDR St/Dt, [Xn, #off]` (handles arbitrary signed byte offsets).
    pub(crate) fn ldr_fp(&mut self, f64_wide: bool, vt: VReg, rn: Reg, off: i32) {
        let scale = if f64_wide { 8 } else { 4 };
        let base_op = if f64_wide { 0xFD40_0000 } else { 0xBD40_0000 };
        if off >= 0 && (off % scale) == 0 && (off / scale) < 4096 {
            let imm12 = (off / scale) as u32;
            self.emit(base_op | (imm12 << 10) | (rn.idx() << 5) | vt.idx());
        } else if (-256..=255).contains(&off) {
            let u9 = (off as u32) & 0x1FF;
            let op = if f64_wide { 0xFC40_0000 } else { 0xBC40_0000 };
            self.emit(op | (u9 << 12) | (rn.idx() << 5) | vt.idx());
        } else {
            self.add_signed_imm(true, Reg::X17, rn, i64::from(off), Reg::X16);
            self.emit(base_op | (Reg::X17.idx() << 5) | vt.idx());
        }
    }

    /// `STR St/Dt, [Xn, #off]` (handles arbitrary signed byte offsets).
    pub(crate) fn str_fp(&mut self, f64_wide: bool, vt: VReg, rn: Reg, off: i32) {
        let scale = if f64_wide { 8 } else { 4 };
        let base_op = if f64_wide { 0xFD00_0000 } else { 0xBD00_0000 };
        if off >= 0 && (off % scale) == 0 && (off / scale) < 4096 {
            let imm12 = (off / scale) as u32;
            self.emit(base_op | (imm12 << 10) | (rn.idx() << 5) | vt.idx());
        } else if (-256..=255).contains(&off) {
            let u9 = (off as u32) & 0x1FF;
            let op = if f64_wide { 0xFC00_0000 } else { 0xBC00_0000 };
            self.emit(op | (u9 << 12) | (rn.idx() << 5) | vt.idx());
        } else {
            self.add_signed_imm(true, Reg::X17, rn, i64::from(off), Reg::X16);
            self.emit(base_op | (Reg::X17.idx() << 5) | vt.idx());
        }
    }

    /// `LDR Qt, [Xn, #off]` (128-bit vector load, handles arbitrary signed offsets).
    pub(crate) fn ldr_q(&mut self, vt: VReg, rn: Reg, off: i32) {
        if off >= 0 && (off & 15) == 0 && (off >> 4) < 4096 {
            let imm12 = (off >> 4) as u32;
            self.emit(0x3DC0_0000 | (imm12 << 10) | (rn.idx() << 5) | vt.idx());
        } else if (-256..=255).contains(&off) {
            let u9 = (off as u32) & 0x1FF;
            self.emit(0x3CC0_0000 | (u9 << 12) | (rn.idx() << 5) | vt.idx());
        } else {
            self.add_signed_imm(true, Reg::X17, rn, i64::from(off), Reg::X16);
            self.emit(0x3DC0_0000 | (Reg::X17.idx() << 5) | vt.idx());
        }
    }

    /// `STR Qt, [Xn, #off]` (128-bit vector store, handles arbitrary signed offsets).
    pub(crate) fn str_q(&mut self, vt: VReg, rn: Reg, off: i32) {
        if off >= 0 && (off & 15) == 0 && (off >> 4) < 4096 {
            let imm12 = (off >> 4) as u32;
            self.emit(0x3D80_0000 | (imm12 << 10) | (rn.idx() << 5) | vt.idx());
        } else if (-256..=255).contains(&off) {
            let u9 = (off as u32) & 0x1FF;
            self.emit(0x3C80_0000 | (u9 << 12) | (rn.idx() << 5) | vt.idx());
        } else {
            self.add_signed_imm(true, Reg::X17, rn, i64::from(off), Reg::X16);
            self.emit(0x3D80_0000 | (Reg::X17.idx() << 5) | vt.idx());
        }
    }

    /// `STP Xt1, Xt2, [Xn, #off]` (off multiple of 8, `-512..=504`).
    pub(crate) fn stp_x(&mut self, rt1: Reg, rt2: Reg, rn: Reg, off: i32) {
        debug_assert!((off & 7) == 0 && (-512..=504).contains(&off));
        let imm7 = ((off / 8) as u32) & 0x7F;
        self.emit(0xA900_0000 | (imm7 << 15) | (rt2.idx() << 10) | (rn.idx() << 5) | rt1.idx());
    }

    /// `LDP Xt1, Xt2, [Xn, #off]`.
    pub(crate) fn ldp_x(&mut self, rt1: Reg, rt2: Reg, rn: Reg, off: i32) {
        debug_assert!((off & 7) == 0 && (-512..=504).contains(&off));
        let imm7 = ((off / 8) as u32) & 0x7F;
        self.emit(0xA940_0000 | (imm7 << 15) | (rt2.idx() << 10) | (rn.idx() << 5) | rt1.idx());
    }

    /// `STP Xt1, Xt2, [Xn, #off]!` (pre-index).
    pub(crate) fn stp_x_pre(&mut self, rt1: Reg, rt2: Reg, rn: Reg, off: i32) {
        debug_assert!((off & 7) == 0 && (-512..=504).contains(&off));
        let imm7 = ((off / 8) as u32) & 0x7F;
        self.emit(0xA980_0000 | (imm7 << 15) | (rt2.idx() << 10) | (rn.idx() << 5) | rt1.idx());
    }

    /// `LDP Xt1, Xt2, [Xn], #off` (post-index).
    pub(crate) fn ldp_x_post(&mut self, rt1: Reg, rt2: Reg, rn: Reg, off: i32) {
        debug_assert!((off & 7) == 0 && (-512..=504).contains(&off));
        let imm7 = ((off / 8) as u32) & 0x7F;
        self.emit(0xA8C0_0000 | (imm7 << 15) | (rt2.idx() << 10) | (rn.idx() << 5) | rt1.idx());
    }

    /// `STP Dt1, Dt2, [Xn, #off]`.
    pub(crate) fn stp_d(&mut self, vt1: VReg, vt2: VReg, rn: Reg, off: i32) {
        debug_assert!((off & 7) == 0 && (-512..=504).contains(&off));
        let imm7 = ((off / 8) as u32) & 0x7F;
        self.emit(0x6D00_0000 | (imm7 << 15) | (vt2.idx() << 10) | (rn.idx() << 5) | vt1.idx());
    }

    /// `LDP Dt1, Dt2, [Xn, #off]`.
    pub(crate) fn ldp_d(&mut self, vt1: VReg, vt2: VReg, rn: Reg, off: i32) {
        debug_assert!((off & 7) == 0 && (-512..=504).contains(&off));
        let imm7 = ((off / 8) as u32) & 0x7F;
        self.emit(0x6D40_0000 | (imm7 << 15) | (vt2.idx() << 10) | (rn.idx() << 5) | vt1.idx());
    }

    /// `STP Qt1, Qt2, [Xn, #off]` (off multiple of 16, `-1024..=1008`).
    pub(crate) fn stp_q(&mut self, vt1: VReg, vt2: VReg, rn: Reg, off: i32) {
        debug_assert!((off & 15) == 0 && (-1024..=1008).contains(&off));
        let imm7 = ((off / 16) as u32) & 0x7F;
        self.emit(0xAD00_0000 | (imm7 << 15) | (vt2.idx() << 10) | (rn.idx() << 5) | vt1.idx());
    }

    /// `LDP Qt1, Qt2, [Xn, #off]` (off multiple of 16, `-1024..=1008`).
    pub(crate) fn ldp_q(&mut self, vt1: VReg, vt2: VReg, rn: Reg, off: i32) {
        debug_assert!((off & 15) == 0 && (-1024..=1008).contains(&off));
        let imm7 = ((off / 16) as u32) & 0x7F;
        self.emit(0xAD40_0000 | (imm7 << 15) | (vt2.idx() << 10) | (rn.idx() << 5) | vt1.idx());
    }

    /// Saves a list of 128-bit `Q` registers into `[rn + base_off..]` using
    /// paired `STP Q, Q` where in range (32 bytes per instruction).
    pub(crate) fn save_q_regs(&mut self, regs: &[VReg], rn: Reg, base_off: i32) {
        let mut off = base_off;
        for pair in regs.chunks(2) {
            if pair.len() == 2 && (off & 15) == 0 && (-1024..=1008).contains(&off) {
                self.stp_q(pair[0], pair[1], rn, off);
            } else {
                self.str_q(pair[0], rn, off);
                if pair.len() == 2 {
                    self.str_q(pair[1], rn, off + 16);
                }
            }
            off += 32;
        }
    }

    /// Restores a list of 128-bit `Q` registers from `[rn + base_off..]` using
    /// paired `LDP Q, Q` where in range (32 bytes per instruction).
    pub(crate) fn restore_q_regs(&mut self, regs: &[VReg], rn: Reg, base_off: i32) {
        let mut off = base_off;
        for pair in regs.chunks(2) {
            if pair.len() == 2 && (off & 15) == 0 && (-1024..=1008).contains(&off) {
                self.ldp_q(pair[0], pair[1], rn, off);
            } else {
                self.ldr_q(pair[0], rn, off);
                if pair.len() == 2 {
                    self.ldr_q(pair[1], rn, off + 16);
                }
            }
            off += 32;
        }
    }

    /// `LDAXR Wt, [Xn]`.
    #[inline]
    pub(crate) fn ldaxr_w(&mut self, wt: Reg, xn: Reg) {
        self.emit(0x885F_FC00 | (xn.idx() << 5) | wt.idx());
    }

    /// `STLXR Ws, Wt, [Xn]`.
    #[inline]
    pub(crate) fn stlxr_w(&mut self, ws: Reg, wt: Reg, xn: Reg) {
        self.emit(0x8800_FC00 | (ws.idx() << 16) | (xn.idx() << 5) | wt.idx());
    }

    // -------------------------------------------------------------------------
    // Scalar Floating-Point (`f32` / `f64`)
    // -------------------------------------------------------------------------

    #[inline]
    pub(crate) fn fadd(&mut self, f64_wide: bool, vd: VReg, vn: VReg, vm: VReg) {
        self.emit(0x1E20_2800 | ftype(f64_wide) | (vm.idx() << 16) | (vn.idx() << 5) | vd.idx());
    }

    #[inline]
    pub(crate) fn fsub(&mut self, f64_wide: bool, vd: VReg, vn: VReg, vm: VReg) {
        self.emit(0x1E20_3800 | ftype(f64_wide) | (vm.idx() << 16) | (vn.idx() << 5) | vd.idx());
    }

    #[inline]
    pub(crate) fn fmul(&mut self, f64_wide: bool, vd: VReg, vn: VReg, vm: VReg) {
        self.emit(0x1E20_0800 | ftype(f64_wide) | (vm.idx() << 16) | (vn.idx() << 5) | vd.idx());
    }

    #[inline]
    pub(crate) fn fdiv(&mut self, f64_wide: bool, vd: VReg, vn: VReg, vm: VReg) {
        self.emit(0x1E20_1800 | ftype(f64_wide) | (vm.idx() << 16) | (vn.idx() << 5) | vd.idx());
    }

    /// `FMINNM` — IEEE-754 `minNum` (NaN gives way; `-0.0` beats `+0.0`).
    #[inline]
    pub(crate) fn fminnm(&mut self, f64_wide: bool, vd: VReg, vn: VReg, vm: VReg) {
        self.emit(0x1E20_7800 | ftype(f64_wide) | (vm.idx() << 16) | (vn.idx() << 5) | vd.idx());
    }

    /// `FMAXNM` — IEEE-754 `maxNum` (NaN gives way; `+0.0` beats `-0.0`).
    #[inline]
    pub(crate) fn fmaxnm(&mut self, f64_wide: bool, vd: VReg, vn: VReg, vm: VReg) {
        self.emit(0x1E20_6800 | ftype(f64_wide) | (vm.idx() << 16) | (vn.idx() << 5) | vd.idx());
    }

    /// `FMADD vd, vn, vm, va` (`vd = vn * vm + va`, single rounding).
    #[inline]
    pub(crate) fn fmadd(&mut self, f64_wide: bool, vd: VReg, vn: VReg, vm: VReg, va: VReg) {
        self.emit(
            0x1F00_0000
                | ftype(f64_wide)
                | (vm.idx() << 16)
                | (va.idx() << 10)
                | (vn.idx() << 5)
                | vd.idx(),
        );
    }

    #[inline]
    pub(crate) fn fmov_reg(&mut self, f64_wide: bool, vd: VReg, vn: VReg) {
        if vd == vn {
            return;
        }
        self.emit(0x1E20_4000 | ftype(f64_wide) | (vn.idx() << 5) | vd.idx());
    }

    #[inline]
    pub(crate) fn fabs(&mut self, f64_wide: bool, vd: VReg, vn: VReg) {
        self.emit(0x1E20_C000 | ftype(f64_wide) | (vn.idx() << 5) | vd.idx());
    }

    #[inline]
    pub(crate) fn fneg(&mut self, f64_wide: bool, vd: VReg, vn: VReg) {
        self.emit(0x1E21_4000 | ftype(f64_wide) | (vn.idx() << 5) | vd.idx());
    }

    #[inline]
    pub(crate) fn fsqrt(&mut self, f64_wide: bool, vd: VReg, vn: VReg) {
        self.emit(0x1E21_C000 | ftype(f64_wide) | (vn.idx() << 5) | vd.idx());
    }

    /// Round to nearest ties-to-even (`FRINTN`).
    #[inline]
    pub(crate) fn frintn(&mut self, f64_wide: bool, vd: VReg, vn: VReg) {
        self.emit(0x1E24_4000 | ftype(f64_wide) | (vn.idx() << 5) | vd.idx());
    }

    /// Ceil (`FRINTP`).
    #[inline]
    pub(crate) fn frintp(&mut self, f64_wide: bool, vd: VReg, vn: VReg) {
        self.emit(0x1E24_C000 | ftype(f64_wide) | (vn.idx() << 5) | vd.idx());
    }

    /// Floor (`FRINTM`).
    #[inline]
    pub(crate) fn frintm(&mut self, f64_wide: bool, vd: VReg, vn: VReg) {
        self.emit(0x1E25_4000 | ftype(f64_wide) | (vn.idx() << 5) | vd.idx());
    }

    /// Trunc (`FRINTZ`).
    #[inline]
    pub(crate) fn frintz(&mut self, f64_wide: bool, vd: VReg, vn: VReg) {
        self.emit(0x1E25_C000 | ftype(f64_wide) | (vn.idx() << 5) | vd.idx());
    }

    #[inline]
    pub(crate) fn fcmp(&mut self, f64_wide: bool, vn: VReg, vm: VReg) {
        self.emit(0x1E20_2000 | ftype(f64_wide) | (vm.idx() << 16) | (vn.idx() << 5));
    }

    #[inline]
    pub(crate) fn fcmp_zero(&mut self, f64_wide: bool, vn: VReg) {
        self.emit(0x1E20_2008 | ftype(f64_wide) | (vn.idx() << 5));
    }

    #[inline]
    pub(crate) fn fcsel(&mut self, f64_wide: bool, vd: VReg, vn: VReg, vm: VReg, cond: Cond) {
        self.emit(
            0x1E20_0C00
                | ftype(f64_wide)
                | (vm.idx() << 16)
                | ((cond as u32) << 12)
                | (vn.idx() << 5)
                | vd.idx(),
        );
    }

    /// `FCVT Dd, Sn` (`f32 -> f64`).
    #[inline]
    pub(crate) fn fcvt_s_to_d(&mut self, vd: VReg, vn: VReg) {
        self.emit(0x1E22_C000 | (vn.idx() << 5) | vd.idx());
    }

    /// `FCVT Sd, Dn` (`f64 -> f32`).
    #[inline]
    pub(crate) fn fcvt_d_to_s(&mut self, vd: VReg, vn: VReg) {
        self.emit(0x1E62_4000 | (vn.idx() << 5) | vd.idx());
    }

    /// `SCVTF Sd/Dd, Wn/Xn` (signed integer to float).
    #[inline]
    pub(crate) fn scvtf(&mut self, int_wide: bool, f64_wide: bool, vd: VReg, rn: Reg) {
        self.emit(sf(int_wide) | 0x1E22_0000 | ftype(f64_wide) | (rn.idx() << 5) | vd.idx());
    }

    /// `UCVTF Sd/Dd, Wn/Xn` (unsigned integer to float).
    #[inline]
    pub(crate) fn ucvtf(&mut self, int_wide: bool, f64_wide: bool, vd: VReg, rn: Reg) {
        self.emit(sf(int_wide) | 0x1E23_0000 | ftype(f64_wide) | (rn.idx() << 5) | vd.idx());
    }

    /// `FCVTZS Wd/Xd, Sn/Dn` (truncating saturating float to signed int; NaN -> 0).
    #[inline]
    pub(crate) fn fcvtzs(&mut self, int_wide: bool, f64_wide: bool, rd: Reg, vn: VReg) {
        self.emit(sf(int_wide) | 0x1E38_0000 | ftype(f64_wide) | (vn.idx() << 5) | rd.idx());
    }

    /// `FCVTZU Wd/Xd, Sn/Dn` (truncating saturating float to unsigned int; NaN/neg -> 0).
    #[inline]
    pub(crate) fn fcvtzu(&mut self, int_wide: bool, f64_wide: bool, rd: Reg, vn: VReg) {
        self.emit(sf(int_wide) | 0x1E39_0000 | ftype(f64_wide) | (vn.idx() << 5) | rd.idx());
    }

    /// `FMOV Wd, Sn` (`f32 -> u32` bits).
    #[inline]
    pub(crate) fn fmov_s_to_w(&mut self, rd: Reg, vn: VReg) {
        self.emit(0x1E26_0000 | (vn.idx() << 5) | rd.idx());
    }

    /// `FMOV Sd, Wn` (`u32 -> f32` bits).
    #[inline]
    pub(crate) fn fmov_w_to_s(&mut self, vd: VReg, rn: Reg) {
        self.emit(0x1E27_0000 | (rn.idx() << 5) | vd.idx());
    }

    /// `FMOV Xd, Dn` (`f64 -> u64` bits).
    #[inline]
    pub(crate) fn fmov_d_to_x(&mut self, rd: Reg, vn: VReg) {
        self.emit(0x9E66_0000 | (vn.idx() << 5) | rd.idx());
    }

    /// `FMOV Dd, Xn` (`u64 -> f64` bits).
    #[inline]
    pub(crate) fn fmov_x_to_d(&mut self, vd: VReg, rn: Reg) {
        self.emit(0x9E67_0000 | (rn.idx() << 5) | vd.idx());
    }

    /// `FMOV Sd, #imm8` (8-bit modified IEEE-754 float immediate, 1 cycle).
    #[inline]
    pub(crate) fn fmov_s_imm8(&mut self, vd: VReg, imm8: u32) {
        debug_assert!(imm8 < 256);
        self.emit(0x1E20_1000 | (imm8 << 13) | vd.idx());
    }

    /// Encodes an IEEE-754 `f32` bit pattern as an ARMv8 8-bit float immediate
    /// (`FMOV Sd, #imm8` / `FMOV Vd.4S, #imm8`), covering `±(1 + n/16) * 2^e`
    /// for `e in -3..=4` (e.g. `±0.125, ±0.25, ±0.5, ±1.0, ±1.5, ±2.0, ±3.0, ±6.0, ±10.0, ±15.0`).
    #[inline]
    pub(crate) const fn encode_fmov_imm8(bits: u32) -> Option<u32> {
        if (bits & 0x0007_FFFF) != 0 {
            return None;
        }
        let exp = (bits >> 23) & 0xFF;
        if exp < 124 || exp > 131 {
            return None;
        }
        let a = (bits >> 31) & 1;
        let b = if exp < 128 { 1 } else { 0 };
        let cd = exp & 3;
        let efgh = (bits >> 19) & 0xF;
        Some((a << 7) | (b << 6) | (cd << 4) | efgh)
    }

    /// Materializes an `f32` constant into `Sd` (1-cycle `FMOV Sd, #imm8` when
    /// representable, zero GP->FP stall; otherwise via `X16`).
    pub(crate) fn fmov_imm32(&mut self, vd: VReg, bits: u32) {
        if bits == 0 {
            self.fmov_w_to_s(vd, Reg::XZR);
        } else if let Some(imm8) = Self::encode_fmov_imm8(bits) {
            self.fmov_s_imm8(vd, imm8);
        } else {
            self.mov_imm32(Reg::X16, bits);
            self.fmov_w_to_s(vd, Reg::X16);
        }
    }

    /// Materializes an `f64` constant into `Dd` via `X16`.
    pub(crate) fn fmov_imm64(&mut self, vd: VReg, bits: u64) {
        if bits == 0 {
            self.fmov_x_to_d(vd, Reg::XZR);
        } else {
            self.mov_imm64(Reg::X16, bits);
            self.fmov_x_to_d(vd, Reg::X16);
        }
    }

    // -------------------------------------------------------------------------
    // 128-bit NEON SIMD (`4S` / `16B`) & Popcount Helpers
    // -------------------------------------------------------------------------

    /// `CNT Vd.8B, Vn.8B` (per-byte bit popcount).
    #[inline]
    pub(crate) fn cnt_8b(&mut self, vd: VReg, vn: VReg) {
        self.emit(0x0E20_5800 | (vn.idx() << 5) | vd.idx());
    }

    /// `ADDV Bd, Vn.8B` (horizontal byte sum into lane 0).
    #[inline]
    pub(crate) fn addv_8b(&mut self, vd: VReg, vn: VReg) {
        self.emit(0x0E31_B800 | (vn.idx() << 5) | vd.idx());
    }

    #[inline]
    pub(crate) fn vmov_16b(&mut self, vd: VReg, vn: VReg) {
        if vd == vn {
            return;
        }
        self.vorr_16b(vd, vn, vn);
    }

    #[inline]
    pub(crate) fn vdup_4s_w(&mut self, vd: VReg, rn: Reg) {
        self.emit(0x4E04_0C00 | (rn.idx() << 5) | vd.idx());
    }

    #[inline]
    pub(crate) fn vdup_4s_lane(&mut self, vd: VReg, vn: VReg, lane: u32) {
        debug_assert!(lane < 4);
        self.emit(0x4E04_0400 | (lane << 19) | (vn.idx() << 5) | vd.idx());
    }

    #[inline]
    pub(crate) fn vins_s_w(&mut self, vd: VReg, lane: u32, rn: Reg) {
        debug_assert!(lane < 4);
        self.emit(0x4E04_1C00 | (lane << 19) | (rn.idx() << 5) | vd.idx());
    }

    #[inline]
    pub(crate) fn vumov_w_s(&mut self, rd: Reg, vn: VReg, lane: u32) {
        debug_assert!(lane < 4);
        self.emit(0x0E04_3C00 | (lane << 19) | (vn.idx() << 5) | rd.idx());
    }

    #[inline]
    pub(crate) fn vfadd_4s(&mut self, vd: VReg, vn: VReg, vm: VReg) {
        self.emit(0x4E20_D400 | (vm.idx() << 16) | (vn.idx() << 5) | vd.idx());
    }

    #[inline]
    pub(crate) fn vfsub_4s(&mut self, vd: VReg, vn: VReg, vm: VReg) {
        self.emit(0x4EA0_D400 | (vm.idx() << 16) | (vn.idx() << 5) | vd.idx());
    }

    #[inline]
    pub(crate) fn vfmul_4s(&mut self, vd: VReg, vn: VReg, vm: VReg) {
        self.emit(0x6E20_DC00 | (vm.idx() << 16) | (vn.idx() << 5) | vd.idx());
    }

    #[inline]
    pub(crate) fn vfdiv_4s(&mut self, vd: VReg, vn: VReg, vm: VReg) {
        self.emit(0x6E20_FC00 | (vm.idx() << 16) | (vn.idx() << 5) | vd.idx());
    }

    /// `FMLA Vd.4S, Vn.4S, Vm.4S` (`Vd += Vn * Vm`).
    #[inline]
    pub(crate) fn vfmla_4s(&mut self, vd: VReg, vn: VReg, vm: VReg) {
        self.emit(0x4E20_CC00 | (vm.idx() << 16) | (vn.idx() << 5) | vd.idx());
    }

    #[inline]
    pub(crate) fn vfminnm_4s(&mut self, vd: VReg, vn: VReg, vm: VReg) {
        self.emit(0x4EA0_C400 | (vm.idx() << 16) | (vn.idx() << 5) | vd.idx());
    }

    #[inline]
    pub(crate) fn vfmaxnm_4s(&mut self, vd: VReg, vn: VReg, vm: VReg) {
        self.emit(0x4E20_C400 | (vm.idx() << 16) | (vn.idx() << 5) | vd.idx());
    }

    #[inline]
    pub(crate) fn vfabs_4s(&mut self, vd: VReg, vn: VReg) {
        self.emit(0x4EA0_F800 | (vn.idx() << 5) | vd.idx());
    }

    #[inline]
    pub(crate) fn vfneg_4s(&mut self, vd: VReg, vn: VReg) {
        self.emit(0x6EA0_F800 | (vn.idx() << 5) | vd.idx());
    }

    #[inline]
    pub(crate) fn vfsqrt_4s(&mut self, vd: VReg, vn: VReg) {
        self.emit(0x6EA1_F800 | (vn.idx() << 5) | vd.idx());
    }

    #[inline]
    pub(crate) fn vfrintm_4s(&mut self, vd: VReg, vn: VReg) {
        self.emit(0x4E21_9800 | (vn.idx() << 5) | vd.idx());
    }

    #[inline]
    pub(crate) fn vfrintp_4s(&mut self, vd: VReg, vn: VReg) {
        self.emit(0x4EA1_8800 | (vn.idx() << 5) | vd.idx());
    }

    #[inline]
    pub(crate) fn vfrintn_4s(&mut self, vd: VReg, vn: VReg) {
        self.emit(0x4E21_8800 | (vn.idx() << 5) | vd.idx());
    }

    #[inline]
    pub(crate) fn vfrintz_4s(&mut self, vd: VReg, vn: VReg) {
        self.emit(0x4EA1_9800 | (vn.idx() << 5) | vd.idx());
    }

    #[inline]
    pub(crate) fn vscvtf_4s(&mut self, vd: VReg, vn: VReg) {
        self.emit(0x4E21_D800 | (vn.idx() << 5) | vd.idx());
    }

    #[inline]
    pub(crate) fn vucvtf_4s(&mut self, vd: VReg, vn: VReg) {
        self.emit(0x6E21_D800 | (vn.idx() << 5) | vd.idx());
    }

    #[inline]
    pub(crate) fn vfcvtzs_4s(&mut self, vd: VReg, vn: VReg) {
        self.emit(0x4EA1_B800 | (vn.idx() << 5) | vd.idx());
    }

    #[inline]
    pub(crate) fn vfcvtzu_4s(&mut self, vd: VReg, vn: VReg) {
        self.emit(0x6EA1_B800 | (vn.idx() << 5) | vd.idx());
    }

    #[inline]
    pub(crate) fn vadd_4s(&mut self, vd: VReg, vn: VReg, vm: VReg) {
        self.emit(0x4EA0_8400 | (vm.idx() << 16) | (vn.idx() << 5) | vd.idx());
    }

    #[inline]
    pub(crate) fn vsub_4s(&mut self, vd: VReg, vn: VReg, vm: VReg) {
        self.emit(0x6EA0_8400 | (vm.idx() << 16) | (vn.idx() << 5) | vd.idx());
    }

    #[inline]
    pub(crate) fn vsqadd_4s(&mut self, vd: VReg, vn: VReg, vm: VReg) {
        self.emit(0x4EA0_0C00 | (vm.idx() << 16) | (vn.idx() << 5) | vd.idx());
    }

    #[inline]
    pub(crate) fn vsqsub_4s(&mut self, vd: VReg, vn: VReg, vm: VReg) {
        self.emit(0x4EA0_2C00 | (vm.idx() << 16) | (vn.idx() << 5) | vd.idx());
    }

    #[inline]
    pub(crate) fn vmul_4s(&mut self, vd: VReg, vn: VReg, vm: VReg) {
        self.emit(0x4EA0_9C00 | (vm.idx() << 16) | (vn.idx() << 5) | vd.idx());
    }

    #[inline]
    pub(crate) fn vsmull_2d(&mut self, vd: VReg, vn: VReg, vm: VReg) {
        self.emit(0x0EA0_C000 | (vm.idx() << 16) | (vn.idx() << 5) | vd.idx());
    }

    #[inline]
    pub(crate) fn vsmull2_2d(&mut self, vd: VReg, vn: VReg, vm: VReg) {
        self.emit(0x4EA0_C000 | (vm.idx() << 16) | (vn.idx() << 5) | vd.idx());
    }

    #[inline]
    pub(crate) fn vuzp1_4s(&mut self, vd: VReg, vn: VReg, vm: VReg) {
        self.emit(0x4E80_1800 | (vm.idx() << 16) | (vn.idx() << 5) | vd.idx());
    }

    #[inline]
    pub(crate) fn vuzp2_4s(&mut self, vd: VReg, vn: VReg, vm: VReg) {
        self.emit(0x4E80_5800 | (vm.idx() << 16) | (vn.idx() << 5) | vd.idx());
    }

    #[inline]
    pub(crate) fn vabs_4s(&mut self, vd: VReg, vn: VReg) {
        self.emit(0x4EA0_B800 | (vn.idx() << 5) | vd.idx());
    }

    #[inline]
    pub(crate) fn vneg_4s(&mut self, vd: VReg, vn: VReg) {
        self.emit(0x6EA0_B800 | (vn.idx() << 5) | vd.idx());
    }

    #[inline]
    pub(crate) fn vsmin_4s(&mut self, vd: VReg, vn: VReg, vm: VReg) {
        self.emit(0x4EA0_6C00 | (vm.idx() << 16) | (vn.idx() << 5) | vd.idx());
    }

    #[inline]
    pub(crate) fn vsmax_4s(&mut self, vd: VReg, vn: VReg, vm: VReg) {
        self.emit(0x4EA0_6400 | (vm.idx() << 16) | (vn.idx() << 5) | vd.idx());
    }

    #[inline]
    pub(crate) fn vumin_4s(&mut self, vd: VReg, vn: VReg, vm: VReg) {
        self.emit(0x6EA0_6C00 | (vm.idx() << 16) | (vn.idx() << 5) | vd.idx());
    }

    #[inline]
    pub(crate) fn vumax_4s(&mut self, vd: VReg, vn: VReg, vm: VReg) {
        self.emit(0x6EA0_6400 | (vm.idx() << 16) | (vn.idx() << 5) | vd.idx());
    }

    #[inline]
    pub(crate) fn vand_16b(&mut self, vd: VReg, vn: VReg, vm: VReg) {
        self.emit(0x4E20_1C00 | (vm.idx() << 16) | (vn.idx() << 5) | vd.idx());
    }

    #[inline]
    pub(crate) fn vbic_16b(&mut self, vd: VReg, vn: VReg, vm: VReg) {
        self.emit(0x4E60_1C00 | (vm.idx() << 16) | (vn.idx() << 5) | vd.idx());
    }

    #[inline]
    pub(crate) fn vorr_16b(&mut self, vd: VReg, vn: VReg, vm: VReg) {
        self.emit(0x4EA0_1C00 | (vm.idx() << 16) | (vn.idx() << 5) | vd.idx());
    }

    #[inline]
    pub(crate) fn veor_16b(&mut self, vd: VReg, vn: VReg, vm: VReg) {
        self.emit(0x6E20_1C00 | (vm.idx() << 16) | (vn.idx() << 5) | vd.idx());
    }

    /// `BSL Vd.16B, Vn.16B, Vm.16B` (`Vd = (Vd & Vn) | (!Vd & Vm)`).
    #[inline]
    pub(crate) fn vbsl_16b(&mut self, vd: VReg, vn: VReg, vm: VReg) {
        self.emit(0x6E60_1C00 | (vm.idx() << 16) | (vn.idx() << 5) | vd.idx());
    }

    /// `BIT Vd.16B, Vn.16B, Vm.16B` (`Vd = (Vm & Vn) | (!Vm & Vd)`).
    #[inline]
    pub(crate) fn vbit_16b(&mut self, vd: VReg, vn: VReg, vm: VReg) {
        self.emit(0x6EA0_1C00 | (vm.idx() << 16) | (vn.idx() << 5) | vd.idx());
    }

    /// `BIF Vd.16B, Vn.16B, Vm.16B` (`Vd = (!Vm & Vn) | (Vm & Vd)`).
    #[inline]
    pub(crate) fn vbif_16b(&mut self, vd: VReg, vn: VReg, vm: VReg) {
        self.emit(0x6EE0_1C00 | (vm.idx() << 16) | (vn.idx() << 5) | vd.idx());
    }

    #[inline]
    pub(crate) fn vmvn_16b(&mut self, vd: VReg, vn: VReg) {
        self.emit(0x6E20_5800 | (vn.idx() << 5) | vd.idx());
    }

    #[inline]
    pub(crate) fn vcmeq_4s(&mut self, vd: VReg, vn: VReg, vm: VReg) {
        self.emit(0x6EA0_8C00 | (vm.idx() << 16) | (vn.idx() << 5) | vd.idx());
    }

    #[inline]
    pub(crate) fn vcmgt_4s(&mut self, vd: VReg, vn: VReg, vm: VReg) {
        self.emit(0x4EA0_3400 | (vm.idx() << 16) | (vn.idx() << 5) | vd.idx());
    }

    #[inline]
    pub(crate) fn vcmge_4s(&mut self, vd: VReg, vn: VReg, vm: VReg) {
        self.emit(0x4EA0_3C00 | (vm.idx() << 16) | (vn.idx() << 5) | vd.idx());
    }

    #[inline]
    pub(crate) fn vcmhi_4s(&mut self, vd: VReg, vn: VReg, vm: VReg) {
        self.emit(0x6EA0_3400 | (vm.idx() << 16) | (vn.idx() << 5) | vd.idx());
    }

    #[inline]
    pub(crate) fn vfcmeq_4s(&mut self, vd: VReg, vn: VReg, vm: VReg) {
        self.emit(0x4E20_E400 | (vm.idx() << 16) | (vn.idx() << 5) | vd.idx());
    }

    #[inline]
    pub(crate) fn vfcmgt_4s(&mut self, vd: VReg, vn: VReg, vm: VReg) {
        self.emit(0x6EA0_E400 | (vm.idx() << 16) | (vn.idx() << 5) | vd.idx());
    }

    #[inline]
    pub(crate) fn vfcmge_4s(&mut self, vd: VReg, vn: VReg, vm: VReg) {
        self.emit(0x6E20_E400 | (vm.idx() << 16) | (vn.idx() << 5) | vd.idx());
    }

    /// `SSHL Vd.4S, Vn.4S, Vm.4S` (signed shift by per-lane signed shift amount).
    #[inline]
    pub(crate) fn vsshl_4s(&mut self, vd: VReg, vn: VReg, vm: VReg) {
        self.emit(0x4EA0_4400 | (vm.idx() << 16) | (vn.idx() << 5) | vd.idx());
    }

    /// `USHL Vd.4S, Vn.4S, Vm.4S` (unsigned shift by per-lane signed shift amount).
    #[inline]
    pub(crate) fn vushl_4s(&mut self, vd: VReg, vn: VReg, vm: VReg) {
        self.emit(0x6EA0_4400 | (vm.idx() << 16) | (vn.idx() << 5) | vd.idx());
    }

    /// `USHR Vd.4S, Vn.4S, #shift` (`1 <= shift <= 32`).
    #[inline]
    pub(crate) fn vushr_imm_4s(&mut self, vd: VReg, vn: VReg, shift: u32) {
        debug_assert!((1..=32).contains(&shift));
        let immh_immb = 64 - shift; // immh = 0b0100 (32-bit) | immb
        self.emit(0x6F00_0400 | (immh_immb << 16) | (vn.idx() << 5) | vd.idx());
    }

    /// `SSHR Vd.4S, Vn.4S, #shift` (`1 <= shift <= 32`).
    #[inline]
    pub(crate) fn vsshr_imm_4s(&mut self, vd: VReg, vn: VReg, shift: u32) {
        debug_assert!((1..=32).contains(&shift));
        let immh_immb = 64 - shift;
        self.emit(0x4F00_0400 | (immh_immb << 16) | (vn.idx() << 5) | vd.idx());
    }

    /// `SHL Vd.4S, Vn.4S, #shift` (`0 <= shift <= 31`).
    #[inline]
    pub(crate) fn vshl_imm_4s(&mut self, vd: VReg, vn: VReg, shift: u32) {
        debug_assert!(shift < 32);
        self.emit(0x4F20_5400 | (shift << 16) | (vn.idx() << 5) | vd.idx());
    }

    /// `CNT Vd.16B, Vn.16B` (per-byte bit popcount).
    #[inline]
    pub(crate) fn vcnt_16b(&mut self, vd: VReg, vn: VReg) {
        self.emit(0x4E20_5800 | (vn.idx() << 5) | vd.idx());
    }

    /// `UADDLP Vd.8H, Vn.16B` (pairwise unsigned byte -> halfword sum).
    #[inline]
    pub(crate) fn vuaddlp_8h(&mut self, vd: VReg, vn: VReg) {
        self.emit(0x6E20_2800 | (vn.idx() << 5) | vd.idx());
    }

    /// `UADDLP Vd.4S, Vn.8H` (pairwise unsigned halfword -> word sum).
    #[inline]
    pub(crate) fn vuaddlp_4s(&mut self, vd: VReg, vn: VReg) {
        self.emit(0x6E60_2800 | (vn.idx() << 5) | vd.idx());
    }

    /// `CLZ Vd.4S, Vn.4S` (count leading zeros in 4×32-bit lanes).
    #[inline]
    pub(crate) fn vclz_4s(&mut self, vd: VReg, vn: VReg) {
        self.emit(0x6EA0_4800 | (vn.idx() << 5) | vd.idx());
    }

    /// `RBIT Vd.16B, Vn.16B` (reverse bits within each byte).
    #[inline]
    pub(crate) fn vrbit_16b(&mut self, vd: VReg, vn: VReg) {
        self.emit(0x6E60_5800 | (vn.idx() << 5) | vd.idx());
    }

    /// `REV32 Vd.16B, Vn.16B` (reverse bytes within each 32-bit word).
    #[inline]
    pub(crate) fn vrev32_16b(&mut self, vd: VReg, vn: VReg) {
        self.emit(0x6E20_0800 | (vn.idx() << 5) | vd.idx());
    }

    /// `UMULL Vd.2D, Vn.2S, Vm.2S` (unsigned 32×32->64 multiply of low 2 lanes).
    #[inline]
    pub(crate) fn vumull_2d(&mut self, vd: VReg, vn: VReg, vm: VReg) {
        self.emit(0x2EA0_C000 | (vm.idx() << 16) | (vn.idx() << 5) | vd.idx());
    }

    /// `UMULL2 Vd.2D, Vn.4S, Vm.4S` (unsigned 32×32->64 multiply of high 2 lanes).
    #[inline]
    pub(crate) fn vumull2_2d(&mut self, vd: VReg, vn: VReg, vm: VReg) {
        self.emit(0x6EA0_C000 | (vm.idx() << 16) | (vn.idx() << 5) | vd.idx());
    }

    /// `UMAXV Sd, Vn.4S` (horizontal unsigned max — nonzero iff any lane nonzero).
    #[inline]
    pub(crate) fn vumaxv_4s(&mut self, vd: VReg, vn: VReg) {
        self.emit(0x6EB0_A800 | (vn.idx() << 5) | vd.idx());
    }

    /// `UMINV Sd, Vn.4S` (horizontal unsigned min — nonzero iff all lanes nonzero).
    #[inline]
    pub(crate) fn vuminv_4s(&mut self, vd: VReg, vn: VReg) {
        self.emit(0x6EB1_A800 | (vn.idx() << 5) | vd.idx());
    }

    /// `LDR Qt, label` (PC-relative 128-bit literal load, ±1 MiB range, 1 instruction).
    pub(crate) fn ldr_q_lit(&mut self, vt: VReg, target: Label) {
        let at_byte = self.buf.len();
        self.emit(0x9C00_0000 | vt.idx());
        self.fixups.push(Fixup {
            at_byte,
            target,
            kind: FixupKind::Branch19,
        });
    }

    /// `MOVI Vd.4S, #imm8, LSL #(shift_idx * 8)` (`shift_idx` in `0..=3`, 1-cycle NEON imm).
    #[inline]
    pub(crate) fn vmovi_4s(&mut self, vd: VReg, imm8: u32, shift_idx: u32) {
        debug_assert!(imm8 < 256 && shift_idx < 4);
        let abc = (imm8 >> 5) & 7;
        let defgh = imm8 & 0x1F;
        let cmode = shift_idx << 1;
        self.emit(0x4F00_0400 | (abc << 16) | (cmode << 12) | (defgh << 5) | vd.idx());
    }

    /// `MOVI Vd.4S, #imm8, MSL #(8 or 16)` (`msl_16`: false = MSL #8, true = MSL #16).
    #[inline]
    pub(crate) fn vmovi_4s_msl(&mut self, vd: VReg, imm8: u32, msl_16: bool) {
        debug_assert!(imm8 < 256);
        let abc = (imm8 >> 5) & 7;
        let defgh = imm8 & 0x1F;
        let cmode = if msl_16 { 0xD } else { 0xC };
        self.emit(0x4F00_0400 | (abc << 16) | (cmode << 12) | (defgh << 5) | vd.idx());
    }

    /// `MVNI Vd.4S, #imm8, LSL #(shift_idx * 8)` (`shift_idx` in `0..=3`, 1-cycle NEON inverted imm).
    #[inline]
    pub(crate) fn vmvni_4s(&mut self, vd: VReg, imm8: u32, shift_idx: u32) {
        debug_assert!(imm8 < 256 && shift_idx < 4);
        let abc = (imm8 >> 5) & 7;
        let defgh = imm8 & 0x1F;
        let cmode = shift_idx << 1;
        self.emit(0x6F00_0400 | (abc << 16) | (cmode << 12) | (defgh << 5) | vd.idx());
    }

    /// `FMOV Vd.4S, #imm8` (1-cycle 4-wide IEEE-754 float immediate splat).
    #[inline]
    pub(crate) fn vfmov_4s_imm8(&mut self, vd: VReg, imm8: u32) {
        debug_assert!(imm8 < 256);
        let abc = (imm8 >> 5) & 7;
        let defgh = imm8 & 0x1F;
        self.emit(0x4F00_F400 | (abc << 16) | (defgh << 5) | vd.idx());
    }

    /// `LD1R {Vt.4S}, [Xn]` (single-instruction 32-bit load and replicate across 4 lanes).
    #[inline]
    pub(crate) fn ld1r_4s(&mut self, vt: VReg, rn: Reg) {
        self.emit(0x4D40_C800 | (rn.idx() << 5) | vt.idx());
    }

    /// `LD1R {Vt.4S}, [Xn], #4` (load-and-replicate 32-bit word + post-increment `Xn += 4`).
    #[inline]
    pub(crate) fn ld1r_4s_post4(&mut self, vt: VReg, rn: Reg) {
        self.emit(0x4DDF_C800 | (rn.idx() << 5) | vt.idx());
    }

    /// De-interleaving NEON structure loads/stores (contiguous consecutive elements!).
    /// `LD1 {vt.4S}, [xn]`.
    #[inline]
    pub(crate) fn ld1_4s(&mut self, vt: VReg, xn: Reg) {
        self.emit(0x4C40_7800 | (xn.idx() << 5) | vt.idx());
    }

    /// `ST1 {vt.4S}, [xn]`.
    #[inline]
    pub(crate) fn st1_4s(&mut self, vt: VReg, xn: Reg) {
        self.emit(0x4C00_7800 | (xn.idx() << 5) | vt.idx());
    }

    /// `LD2 {vt.4S, vt+1.4S}, [xn]`.
    #[inline]
    pub(crate) fn ld2_4s(&mut self, vt: VReg, xn: Reg) {
        self.emit(0x4C40_8800 | (xn.idx() << 5) | vt.idx());
    }

    /// `ST2 {vt.4S, vt+1.4S}, [xn]`.
    #[inline]
    pub(crate) fn st2_4s(&mut self, vt: VReg, xn: Reg) {
        self.emit(0x4C00_8800 | (xn.idx() << 5) | vt.idx());
    }

    /// `LD3 {vt.4S..vt+2.4S}, [xn]`.
    #[inline]
    pub(crate) fn ld3_4s(&mut self, vt: VReg, xn: Reg) {
        self.emit(0x4C40_4800 | (xn.idx() << 5) | vt.idx());
    }

    /// `ST3 {vt.4S..vt+2.4S}, [xn]`.
    #[inline]
    pub(crate) fn st3_4s(&mut self, vt: VReg, xn: Reg) {
        self.emit(0x4C00_4800 | (xn.idx() << 5) | vt.idx());
    }

    /// `LD4 {vt.4S..vt+3.4S}, [xn]`.
    #[inline]
    pub(crate) fn ld4_4s(&mut self, vt: VReg, xn: Reg) {
        self.emit(0x4C40_0800 | (xn.idx() << 5) | vt.idx());
    }

    /// `ST4 {vt.4S..vt+3.4S}, [xn]`.
    #[inline]
    pub(crate) fn st4_4s(&mut self, vt: VReg, xn: Reg) {
        self.emit(0x4C00_0800 | (xn.idx() << 5) | vt.idx());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn words(asm: Asm) -> Vec<u32> {
        let bytes = asm.finish().expect("valid assembly");
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect()
    }

    #[test]
    fn scalar_and_neon_encodings_match_arm64_isa() {
        let mut a = Asm::new();
        a.add(false, Reg::X0, Reg::X1, Reg::X2);
        a.adds(false, Reg::X0, Reg::X1, Reg::X2);
        a.sub(true, Reg::X0, Reg::X1, Reg::X2);
        a.subs(true, Reg::X0, Reg::X1, Reg::X2);
        a.cmp_sxtw(Reg::X1, Reg::X2);
        a.add_uxtw(Reg::X0, Reg::X1, Reg::X2);
        a.add_lsl(true, Reg::X0, Reg::X1, Reg::X2, 2);
        a.mul(false, Reg::X0, Reg::X1, Reg::X2);
        a.msub(false, Reg::X0, Reg::X1, Reg::X2, Reg::X3);
        a.smull(Reg::X0, Reg::X1, Reg::X2);
        a.umull(Reg::X0, Reg::X1, Reg::X2);
        a.smulh(Reg::X0, Reg::X1, Reg::X2);
        a.umulh(Reg::X0, Reg::X1, Reg::X2);
        a.sdiv(false, Reg::X0, Reg::X1, Reg::X2);
        a.udiv(true, Reg::X0, Reg::X1, Reg::X2);
        a.and_low_bits(false, Reg::X0, Reg::X1, 8);
        a.and_low_bits(true, Reg::X0, Reg::X1, 6);
        a.eor_one(false, Reg::X0, Reg::X1);
        a.cset(false, Reg::X0, Cond::Eq);
        a.fmadd(false, VReg::V0, VReg::V1, VReg::V2, VReg::V3);
        a.fminnm(false, VReg::V0, VReg::V1, VReg::V2);
        a.fmaxnm(false, VReg::V0, VReg::V1, VReg::V2);
        a.vfminnm_4s(VReg::V0, VReg::V1, VReg::V2);
        a.vfmaxnm_4s(VReg::V0, VReg::V1, VReg::V2);
        a.vfadd_4s(VReg::V0, VReg::V1, VReg::V2);
        a.vfmla_4s(VReg::V0, VReg::V1, VReg::V2);
        a.vbsl_16b(VReg::V0, VReg::V1, VReg::V2);
        a.ld4_4s(VReg::V0, Reg::X4);
        a.st4_4s(VReg::V0, Reg::X4);
        a.ldaxr_w(Reg::X0, Reg::X1);
        a.stlxr_w(Reg::X2, Reg::X0, Reg::X1);
        a.vsqadd_4s(VReg::V0, VReg::V1, VReg::V2);
        a.vsqsub_4s(VReg::V0, VReg::V1, VReg::V2);
        a.vbic_16b(VReg::V0, VReg::V1, VReg::V2);
        a.vsmull_2d(VReg::V0, VReg::V1, VReg::V2);
        a.vsmull2_2d(VReg::V0, VReg::V1, VReg::V2);
        a.vuzp1_4s(VReg::V0, VReg::V1, VReg::V2);
        a.vuzp2_4s(VReg::V0, VReg::V1, VReg::V2);
        a.vsshr_imm_4s(VReg::V0, VReg::V1, 31);
        a.vshl_imm_4s(VReg::V0, VReg::V1, 9);
        a.vcnt_16b(VReg::V0, VReg::V1);
        a.vuaddlp_8h(VReg::V0, VReg::V1);
        a.vuaddlp_4s(VReg::V0, VReg::V1);
        a.vclz_4s(VReg::V0, VReg::V1);
        a.vrbit_16b(VReg::V0, VReg::V1);
        a.vrev32_16b(VReg::V0, VReg::V1);
        a.vumull_2d(VReg::V0, VReg::V1, VReg::V2);
        a.vumull2_2d(VReg::V0, VReg::V1, VReg::V2);

        assert_eq!(
            words(a),
            vec![
                0x0B02_0020,
                0x2B02_0020,
                0xCB02_0020,
                0xEB02_0020,
                0xEB22_C03F,
                0x8B22_4020,
                0x8B02_0820,
                0x1B02_7C20,
                0x1B02_8C20,
                0x9B22_7C20,
                0x9BA2_7C20,
                0x9B42_7C20,
                0x9BC2_7C20,
                0x1AC2_0C20,
                0x9AC2_0820,
                0x1200_1C20,
                0x9240_1420,
                0x5200_0020,
                0x1A9F_17E0,
                0x1F02_0C20,
                0x1E22_7820,
                0x1E22_6820,
                0x4EA2_C420,
                0x4E22_C420,
                0x4E22_D420,
                0x4E22_CC20,
                0x6E62_1C20,
                0x4C40_0880,
                0x4C00_0880,
                0x885F_FC20,
                0x8802_FC20,
                0x4EA2_0C20,
                0x4EA2_2C20,
                0x4E62_1C20,
                0x0EA2_C020,
                0x4EA2_C020,
                0x4E82_1820,
                0x4E82_5820,
                0x4F21_0420,
                0x4F29_5420,
                0x4E20_5820,
                0x6E20_2820,
                0x6E60_2820,
                0x6EA0_4820,
                0x6E60_5820,
                0x6E20_0820,
                0x2EA2_C020,
                0x6EA2_C020,
            ]
        );
    }

    #[test]
    fn overdrive_neon_immediates_pairs_and_fmov_imm8_match_arm64_isa() {
        let mut a = Asm::new();
        a.stp_q(VReg::V0, VReg::V1, Reg::SP, 32);
        a.ldp_q(VReg::V8, VReg::V9, Reg::SP, -16);
        a.fmov_s_imm8(VReg::V0, 0x70);
        a.vfmov_4s_imm8(VReg::V0, 0x70);
        a.vmovi_4s(VReg::V0, 1, 0);
        a.vmovi_4s(VReg::V0, 0x80, 3);
        a.vmovi_4s_msl(VReg::V0, 0xFF, true);
        a.vmvni_4s(VReg::V0, 0, 0);
        a.ld1r_4s(VReg::V2, Reg::X4);
        a.ld1r_4s_post4(VReg::V2, Reg::X4);
        let lit = a.label();
        a.ldr_q_lit(VReg::V3, lit);
        a.bind(lit);
        a.emit_u32(0x1234_5678);

        assert_eq!(
            words(a),
            vec![
                0xAD01_07E0,
                0xAD7F_A7E8,
                0x1E2E_1000,
                0x4F03_F600,
                0x4F00_0420,
                0x4F04_6400,
                0x4F07_D7E0,
                0x6F00_0400,
                0x4D40_C882,
                0x4DDF_C882,
                0x9C00_0023,
                0x1234_5678,
            ]
        );

        // Exhaustive 256-value round-trip of ARMv8 `VFPExpandImm` <-> `encode_fmov_imm8`.
        for imm8 in 0..256u32 {
            let sign = (imm8 >> 7) & 1;
            let b = (imm8 >> 6) & 1;
            let exp = ((b ^ 1) << 7) | (if b == 1 { 0x1F << 2 } else { 0 }) | ((imm8 >> 4) & 3);
            let mant = (imm8 & 0xF) << 19;
            let bits = (sign << 31) | (exp << 23) | mant;
            assert_eq!(
                Asm::encode_fmov_imm8(bits),
                Some(imm8),
                "imm8={imm8:#04x} bits={bits:#010x}"
            );
        }
        for non_imm in [
            0.0f32.to_bits(),
            (-0.0f32).to_bits(),
            (1.0f32 / 3.0).to_bits(),
            0.0625f32.to_bits(),
            32.0f32.to_bits(),
            f32::INFINITY.to_bits(),
            f32::NEG_INFINITY.to_bits(),
            f32::NAN.to_bits(),
        ] {
            assert_eq!(Asm::encode_fmov_imm8(non_imm), None);
        }
    }
}
