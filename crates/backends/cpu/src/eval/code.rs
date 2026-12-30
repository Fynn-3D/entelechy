//! Compact 16-byte flat bytecode and cold side-tables for the CPU interpreter.
//!
//! Every hot instruction fits in 16 bytes so four instructions share a single
//! 64-byte cache line and execute inside one flat `while pc < code.len()` loop
//! with zero recursive Rust frames for `if`, `match`, `loop`, or `each`.
//! Rare, 64-bit, or multi-operand instructions live in [`MiscOp`] side tables
//! reached through [`Op::Misc`].

use entelechy_ir::BinaryOp;

use crate::ArithmeticError;

/// Where a value lives: a frame-relative word offset and a width in words.
#[derive(Clone, Copy, Debug)]
pub(super) struct Loc {
    pub(super) at: usize,
    pub(super) n: usize,
}

/// Word layout of one struct type.
pub(super) struct StructLayout {
    pub(super) words: usize,
    pub(super) field_offsets: Vec<usize>,
}

/// How a vector component is made from a part.
#[derive(Clone, Copy)]
pub(super) enum Widen {
    /// Already a float word.
    Float,
    /// An `Int` or `Bool` word, converted.
    Int,
}

/// How an address is read for `at` and `at_linear`.
#[derive(Clone, Copy)]
pub(super) enum Address {
    Int,
    Float,
    Vec2,
    Vec3,
}

pub(super) type F1 = fn(f32) -> f32;
pub(super) type F2 = fn(f32, f32) -> f32;
pub(super) type F3 = fn(f32, f32, f32) -> f32;

pub(super) type D1 = fn(f64) -> f64;
pub(super) type D2 = fn(f64, f64) -> f64;
pub(super) type D3 = fn(f64, f64, f64) -> f64;

/// What a scalar is, for a conversion between kinds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Lane {
    Float,
    Int,
    Bool,
    Double,
    Long,
}

impl Lane {
    /// Words a scalar of this kind takes.
    pub(super) fn words(self) -> usize {
        match self {
            Self::Double | Self::Long => 2,
            _ => 1,
        }
    }
}

/// Dense O(1) `match` jump table: `targets[val - lo]` when in range, else `default_pc`.
pub(super) struct JumpTable {
    pub(super) lo: i32,
    pub(super) default_pc: u32,
    pub(super) targets: Vec<u32>,
}

/// Sorted sparse `match` table dispatched by O(log N) binary search.
pub(super) struct SparseMatch {
    pub(super) default_pc: u32,
    /// Sorted by key, first-arm-wins already resolved at compile time.
    pub(super) entries: Vec<(i32, u32)>,
}

/// Pure-constant `match` lookup table stored in [`Code::words_pool`].
/// Layout in `words_pool`: `span` entries of `stride` words each, followed by
/// one `stride`-word default entry at `data_off + span * stride`.
pub(super) struct ConstTable {
    pub(super) lo: i32,
    pub(super) span: u32,
    pub(super) stride: u16,
    pub(super) data_off: u32,
}

/// Metadata for a function call.
pub(super) struct CallMeta {
    pub(super) function: u32,
    pub(super) args_start: u32,
    pub(super) args_len: u16,
    pub(super) dst: u32,
    pub(super) n: u32,
    /// Enclosing loop's carried slot for `Exhausted` fault attribution (`u32::MAX` if none).
    pub(super) fault_slot: u32,
}

/// Metadata for a dynamically bounded loop header.
pub(super) struct LoopBoundMeta {
    pub(super) max_count: u32,
    pub(super) end_pc: u32,
}

/// Metadata for a generic `Part` field read.
pub(super) struct PartMeta {
    pub(super) dst: usize,
    pub(super) input: usize,
    pub(super) address: Option<(usize, Address)>,
    pub(super) base: usize,
    pub(super) steps: Vec<(usize, usize, usize)>,
    pub(super) n: usize,
}

/// Metadata for a group's `Lanes` stretch, executed over `code[start..end]`.
pub(super) struct LanesMeta {
    pub(super) start: u32,
    pub(super) end: u32,
    pub(super) dst: usize,
    pub(super) result: usize,
    pub(super) n: usize,
}

/// One hot flat bytecode instruction (strictly 16 bytes).
#[derive(Clone, Copy)]
pub(super) enum Op {
    /// Eliminated before execution by the compaction pass.
    Nop,

    // --- Constants, parameters, and frame copies ---
    Const1 {
        dst: u32,
        word: u32,
    },
    Const2 {
        dst: u32,
        w0: u32,
        w1: u32,
    },
    ConstPool {
        n: u16,
        dst: u32,
        off: u32,
    },
    Param1 {
        dst: u32,
        at: u32,
    },
    ParamN {
        n: u16,
        dst: u32,
        at: u32,
    },
    Copy1 {
        dst: u32,
        src: u32,
    },
    Copy2 {
        dst: u32,
        src: u32,
    },
    Copy3 {
        dst: u32,
        src: u32,
    },
    Copy4 {
        dst: u32,
        src: u32,
    },
    CopyN {
        n: u16,
        dst: u32,
        src: u32,
    },
    Vec2Build {
        dst: u32,
        x: u32,
        y: u32,
    },
    Vec3Build {
        dst: u16,
        x: u16,
        y: u16,
        z: u16,
    },
    Vec4Build {
        dst: u16,
        x: u16,
        y: u16,
        z: u16,
        w: u16,
    },

    // --- Scalar f32 inline arithmetic & intrinsics ---
    FAdd1 {
        dst: u32,
        a: u32,
        b: u32,
    },
    FSub1 {
        dst: u32,
        a: u32,
        b: u32,
    },
    FMul1 {
        dst: u32,
        a: u32,
        b: u32,
    },
    FDiv1 {
        dst: u32,
        a: u32,
        b: u32,
    },
    FRem1 {
        dst: u32,
        a: u32,
        b: u32,
    },
    FAddImm1 {
        dst: u32,
        a: u32,
        bits: u32,
    },
    FSubImm1 {
        dst: u32,
        a: u32,
        bits: u32,
    },
    FMulImm1 {
        dst: u32,
        a: u32,
        bits: u32,
    },
    FDivImm1 {
        dst: u32,
        a: u32,
        bits: u32,
    },
    /// IEEE exact `(a * b) + c` (two roundings).
    FMulAdd1 {
        dst: u16,
        a: u16,
        b: u16,
        c: u16,
    },
    /// IEEE exact `(a * b) - c`.
    FMulSub1 {
        dst: u16,
        a: u16,
        b: u16,
        c: u16,
    },
    /// IEEE exact `c - (a * b)`.
    FSubMul1 {
        dst: u16,
        a: u16,
        b: u16,
        c: u16,
    },
    /// Hardware fused multiply-add `a.mul_add(b, c)` (`Intrinsic::Fma`).
    FFma1 {
        dst: u16,
        a: u16,
        b: u16,
        c: u16,
    },
    FNeg1 {
        dst: u32,
        src: u32,
    },
    FAbs1 {
        dst: u32,
        src: u32,
    },
    FSqrt1 {
        dst: u32,
        src: u32,
    },
    FFloor1 {
        dst: u32,
        src: u32,
    },
    FCeil1 {
        dst: u32,
        src: u32,
    },
    FFract1 {
        dst: u32,
        src: u32,
    },
    FMin1 {
        dst: u32,
        a: u32,
        b: u32,
    },
    FMax1 {
        dst: u32,
        a: u32,
        b: u32,
    },
    FClamp1 {
        dst: u16,
        v: u16,
        lo: u16,
        hi: u16,
    },
    FMix1 {
        dst: u16,
        a: u16,
        b: u16,
        t: u16,
    },
    FSmoothstep1 {
        dst: u16,
        lo: u16,
        hi: u16,
        x: u16,
    },
    FStep1 {
        dst: u32,
        edge: u32,
        x: u32,
    },
    FSin1 {
        dst: u32,
        src: u32,
    },
    FCos1 {
        dst: u32,
        src: u32,
    },
    FExp1 {
        dst: u32,
        src: u32,
    },
    FLog1 {
        dst: u32,
        src: u32,
    },
    FPow1 {
        dst: u32,
        a: u32,
        b: u32,
    },
    FAtan2 {
        dst: u32,
        y: u32,
        x: u32,
    },

    // --- Unrolled Vec2 / Vec3 / Vec4 float ops ---
    FAdd2 {
        dst: u32,
        a: u32,
        b: u32,
    },
    FSub2 {
        dst: u32,
        a: u32,
        b: u32,
    },
    FMul2 {
        dst: u32,
        a: u32,
        b: u32,
    },
    FDiv2 {
        dst: u32,
        a: u32,
        b: u32,
    },
    FMulS2 {
        dst: u32,
        v: u32,
        s: u32,
    },
    FAddS2 {
        dst: u32,
        v: u32,
        s: u32,
    },
    FSubS2 {
        dst: u32,
        v: u32,
        s: u32,
    },
    FAdd3 {
        dst: u32,
        a: u32,
        b: u32,
    },
    FSub3 {
        dst: u32,
        a: u32,
        b: u32,
    },
    FMul3 {
        dst: u32,
        a: u32,
        b: u32,
    },
    FDiv3 {
        dst: u32,
        a: u32,
        b: u32,
    },
    FMulS3 {
        dst: u32,
        v: u32,
        s: u32,
    },
    FAddS3 {
        dst: u32,
        v: u32,
        s: u32,
    },
    FSubS3 {
        dst: u32,
        v: u32,
        s: u32,
    },
    FNeg3 {
        dst: u32,
        src: u32,
    },
    FMulAdd3 {
        dst: u16,
        a: u16,
        b: u16,
        c: u16,
    },
    FMulAddS3 {
        dst: u16,
        v: u16,
        s: u16,
        c: u16,
    },
    FAdd4 {
        dst: u32,
        a: u32,
        b: u32,
    },
    FSub4 {
        dst: u32,
        a: u32,
        b: u32,
    },
    FMul4 {
        dst: u32,
        a: u32,
        b: u32,
    },
    FDiv4 {
        dst: u32,
        a: u32,
        b: u32,
    },
    FMulS4 {
        dst: u32,
        v: u32,
        s: u32,
    },
    FMulAdd4 {
        dst: u16,
        a: u16,
        b: u16,
        c: u16,
    },
    FMulAddS4 {
        dst: u16,
        v: u16,
        s: u16,
        c: u16,
    },

    // --- Scalar i32 inline ops (proved no-overflow fast + checked + immediates) ---
    IAdd1Fast {
        dst: u32,
        a: u32,
        b: u32,
    },
    ISub1Fast {
        dst: u32,
        a: u32,
        b: u32,
    },
    IMul1Fast {
        dst: u32,
        a: u32,
        b: u32,
    },
    IDiv1Fast {
        dst: u32,
        a: u32,
        b: u32,
    },
    IRem1Fast {
        dst: u32,
        a: u32,
        b: u32,
    },
    INeg1Fast {
        dst: u32,
        src: u32,
    },
    IAddImmFast {
        dst: u32,
        a: u32,
        imm: i32,
    },
    IAddImmChk {
        dst: u32,
        a: u32,
        imm: i32,
    },
    IMulImmFast {
        dst: u32,
        a: u32,
        imm: i32,
    },
    IAdd1Chk {
        dst: u32,
        a: u32,
        b: u32,
    },
    ISub1Chk {
        dst: u32,
        a: u32,
        b: u32,
    },
    IMul1Chk {
        dst: u32,
        a: u32,
        b: u32,
    },
    IDiv1Chk {
        dst: u32,
        a: u32,
        b: u32,
    },
    IRem1Chk {
        dst: u32,
        a: u32,
        b: u32,
    },
    INeg1Chk {
        dst: u32,
        src: u32,
    },
    IBitAnd1 {
        dst: u32,
        a: u32,
        b: u32,
    },
    IBitOr1 {
        dst: u32,
        a: u32,
        b: u32,
    },
    IBitXor1 {
        dst: u32,
        a: u32,
        b: u32,
    },
    IShl1 {
        dst: u32,
        a: u32,
        b: u32,
    },
    IShr1 {
        dst: u32,
        a: u32,
        b: u32,
    },
    IUshr1 {
        dst: u32,
        a: u32,
        b: u32,
    },
    IBitAndImm {
        dst: u32,
        a: u32,
        imm: u32,
    },
    IBitOrImm {
        dst: u32,
        a: u32,
        imm: u32,
    },
    IBitXorImm {
        dst: u32,
        a: u32,
        imm: u32,
    },
    IShlImm {
        dst: u32,
        a: u32,
        imm: u32,
    },
    IShrImm {
        dst: u32,
        a: u32,
        imm: u32,
    },
    IUshrImm {
        dst: u32,
        a: u32,
        imm: u32,
    },
    IMin1 {
        dst: u32,
        a: u32,
        b: u32,
    },
    IMax1 {
        dst: u32,
        a: u32,
        b: u32,
    },
    IAbs1 {
        dst: u32,
        src: u32,
    },
    IClamp1 {
        dst: u16,
        v: u16,
        lo: u16,
        hi: u16,
    },
    Not1 {
        dst: u32,
        src: u32,
    },
    And1 {
        dst: u32,
        a: u32,
        b: u32,
    },
    Or1 {
        dst: u32,
        a: u32,
        b: u32,
    },
    ToFloat1 {
        dst: u32,
        src: u32,
    },
    ToInt1 {
        dst: u32,
        src: u32,
    },

    // --- Scalar comparisons ---
    ICmpLt1 {
        dst: u32,
        a: u32,
        b: u32,
    },
    ICmpLe1 {
        dst: u32,
        a: u32,
        b: u32,
    },
    ICmpGt1 {
        dst: u32,
        a: u32,
        b: u32,
    },
    ICmpGe1 {
        dst: u32,
        a: u32,
        b: u32,
    },
    IEq1 {
        dst: u32,
        a: u32,
        b: u32,
    },
    INe1 {
        dst: u32,
        a: u32,
        b: u32,
    },
    IEqImm1 {
        dst: u32,
        a: u32,
        imm: i32,
    },
    INeImm1 {
        dst: u32,
        a: u32,
        imm: i32,
    },
    ICmpLtImm1 {
        dst: u32,
        a: u32,
        imm: i32,
    },
    ICmpGeImm1 {
        dst: u32,
        a: u32,
        imm: i32,
    },
    FCmpLt1 {
        dst: u32,
        a: u32,
        b: u32,
    },
    FCmpLe1 {
        dst: u32,
        a: u32,
        b: u32,
    },
    FCmpGt1 {
        dst: u32,
        a: u32,
        b: u32,
    },
    FCmpGe1 {
        dst: u32,
        a: u32,
        b: u32,
    },
    FEq1 {
        dst: u32,
        a: u32,
        b: u32,
    },
    FNe1 {
        dst: u32,
        a: u32,
        b: u32,
    },

    // --- Flat control flow & O(1) match dispatch ---
    Jump {
        target: u32,
    },
    JumpIfFalse {
        cond: u32,
        target: u32,
    },
    JumpIfTrue {
        cond: u32,
        target: u32,
    },
    JmpIfIEqImmFalse {
        a: u32,
        imm: i32,
        target: u32,
    },
    JmpIfINeImmFalse {
        a: u32,
        imm: i32,
        target: u32,
    },
    JmpIfILtImmFalse {
        a: u32,
        imm: i32,
        target: u32,
    },
    JmpIfIGeImmFalse {
        a: u32,
        imm: i32,
        target: u32,
    },
    Select1 {
        dst: u16,
        cond: u16,
        a: u16,
        b: u16,
    },
    JmpIfILtFalse {
        a: u32,
        b: u32,
        target: u32,
    },
    JmpIfILeFalse {
        a: u32,
        b: u32,
        target: u32,
    },
    JmpIfIGtFalse {
        a: u32,
        b: u32,
        target: u32,
    },
    JmpIfIGeFalse {
        a: u32,
        b: u32,
        target: u32,
    },
    JmpIfIEqFalse {
        a: u32,
        b: u32,
        target: u32,
    },
    JmpIfINeFalse {
        a: u32,
        b: u32,
        target: u32,
    },
    JmpIfFLtFalse {
        a: u32,
        b: u32,
        target: u32,
    },
    JmpIfFLeFalse {
        a: u32,
        b: u32,
        target: u32,
    },
    JmpIfFGtFalse {
        a: u32,
        b: u32,
        target: u32,
    },
    JmpIfFGeFalse {
        a: u32,
        b: u32,
        target: u32,
    },
    JumpTable {
        scrutinee: u32,
        table: u32,
    },
    SparseMatch {
        scrutinee: u32,
        table: u32,
    },
    ConstTable1 {
        dst: u32,
        scrutinee: u32,
        table: u32,
    },
    ConstTableN {
        dst: u32,
        scrutinee: u32,
        table: u32,
    },

    // --- Flat loops & work accounting ---
    LoopInitConst {
        idx: u16,
        limit: u16,
        count: u32,
        end: u32,
    },
    LoopInitBound {
        idx: u16,
        limit: u16,
        bound: u32,
        meta: u32,
    },
    LoopNext {
        idx: u32,
        limit: u32,
        body: u32,
    },
    EachCopy {
        dst: u16,
        n: u16,
        src: u32,
        idx: u32,
    },
    SpendSlot {
        dst: u32,
        ran: u32,
    },
    LookBudget {
        dst: u32,
        fault_slot: u32,
    },

    // --- Function calls ---
    Call {
        meta: u32,
    },

    // --- Fast specialized Field / Memory & Context ops ---
    AtRows1 {
        input: u16,
        dst: u32,
        addr: u32,
    },
    AtRows1InBounds {
        input: u16,
        dst: u32,
        addr: u32,
    },
    AtMemRows1 {
        input: u16,
        dst: u32,
        addr: u32,
    },
    AtMemRows1InBounds {
        input: u16,
        dst: u32,
        addr: u32,
    },
    AtGrid1 {
        input: u16,
        dst: u32,
        addr: u32,
    },
    AtGrid2 {
        input: u16,
        dst: u32,
        addr: u32,
    },
    AtGrid4 {
        input: u16,
        dst: u32,
        addr: u32,
    },
    Size2 {
        input: u16,
        dst: u32,
    },
    PutMemRows1 {
        input: u16,
        dst: u16,
        addr: u32,
        val: u32,
    },
    PartRowsOffset1 {
        input: u16,
        offset: u16,
        dst: u32,
        addr: u32,
    },
    Sample1 {
        input: u16,
        dst: u32,
    },
    Sample4 {
        input: u16,
        dst: u32,
    },
    Coord2 {
        dst: u32,
    },
    Coord3 {
        dst: u32,
    },
    Element {
        dst: u32,
    },
    ScanIndex {
        dst: u32,
    },
    Count {
        input: u16,
        dst: u32,
    },

    // --- Cold / generic / 64-bit / rare operations ---
    Misc {
        idx: u32,
    },
}

const _: () = assert!(std::mem::size_of::<Op>() == 16);

/// Cold, 64-bit, multi-word generic, or rare instructions stored out-of-line
/// in [`Code::misc`] so the hot dispatch stream stays strictly 16 bytes per op.
pub(super) enum MiscOp {
    ConstWords {
        dst: usize,
        off: usize,
        n: usize,
    },
    Param {
        dst: usize,
        at: usize,
        n: usize,
    },
    Move {
        dst: usize,
        src: usize,
        n: usize,
    },
    Gather {
        dst: usize,
        parts: Vec<Loc>,
    },
    Vector {
        dst: usize,
        parts: Vec<(usize, Widen)>,
    },
    Subscript {
        dst: usize,
        base: usize,
        index: usize,
        count: usize,
        n: usize,
    },
    DMap1 {
        f: D1,
        dst: usize,
        src: usize,
        n: usize,
    },
    DMap2 {
        f: D2,
        dst: usize,
        a: usize,
        sa: usize,
        b: usize,
        sb: usize,
        n: usize,
    },
    DMap3 {
        f: D3,
        dst: usize,
        a: usize,
        sa: usize,
        b: usize,
        sb: usize,
        c: usize,
        sc: usize,
        n: usize,
    },
    DCmp {
        op: BinaryOp,
        dst: usize,
        a: usize,
        b: usize,
    },
    DEq {
        dst: usize,
        a: usize,
        b: usize,
        n: usize,
        negate: bool,
    },
    LBin {
        op: BinaryOp,
        dst: usize,
        a: usize,
        sa: usize,
        b: usize,
        sb: usize,
        n: usize,
    },
    LNeg {
        dst: usize,
        src: usize,
        n: usize,
    },
    LMap1 {
        f: fn(i64) -> i64,
        dst: usize,
        src: usize,
        n: usize,
    },
    LMap2 {
        f: fn(i64, i64) -> i64,
        dst: usize,
        a: usize,
        sa: usize,
        b: usize,
        sb: usize,
        n: usize,
    },
    LMap3 {
        f: fn(i64, i64, i64) -> i64,
        dst: usize,
        a: usize,
        sa: usize,
        b: usize,
        sb: usize,
        c: usize,
        sc: usize,
        n: usize,
    },
    LCmp {
        op: BinaryOp,
        dst: usize,
        a: usize,
        b: usize,
    },
    Convert {
        from: Lane,
        to: Lane,
        dst: usize,
        src: usize,
        n: usize,
    },
    FNeg {
        dst: usize,
        src: usize,
        n: usize,
    },
    INeg {
        dst: usize,
        src: usize,
        n: usize,
        no_overflow: bool,
    },
    FBin {
        f: F2,
        dst: usize,
        a: usize,
        sa: usize,
        b: usize,
        sb: usize,
        n: usize,
    },
    IBin {
        op: BinaryOp,
        dst: usize,
        a: usize,
        sa: usize,
        b: usize,
        sb: usize,
        n: usize,
        no_overflow: bool,
        safe_div_rem: bool,
    },
    FEq {
        dst: usize,
        a: usize,
        b: usize,
        n: usize,
        negate: bool,
    },
    IEq {
        dst: usize,
        a: usize,
        b: usize,
        n: usize,
        negate: bool,
    },
    Map1 {
        f: F1,
        dst: usize,
        src: usize,
        n: usize,
    },
    Map2 {
        f: F2,
        dst: usize,
        a: usize,
        sa: usize,
        b: usize,
        sb: usize,
        n: usize,
    },
    Map3 {
        f: F3,
        dst: usize,
        a: usize,
        sa: usize,
        b: usize,
        sb: usize,
        c: usize,
        sc: usize,
        n: usize,
    },
    IMap1 {
        f: fn(i32) -> i32,
        dst: usize,
        src: usize,
        n: usize,
    },
    IMap2Checked {
        f: fn(i32, i32) -> Result<i32, ArithmeticError>,
        dst: usize,
        a: usize,
        b: usize,
    },
    IMap2 {
        f: fn(i32, i32) -> i32,
        dst: usize,
        a: usize,
        sa: usize,
        b: usize,
        sb: usize,
        n: usize,
    },
    IClamp {
        dst: usize,
        v: usize,
        low: usize,
        sl: usize,
        high: usize,
        sh: usize,
        n: usize,
    },
    ToFloat {
        dst: usize,
        src: usize,
        n: usize,
    },
    ToInt {
        dst: usize,
        src: usize,
        n: usize,
    },
    LoopInitConstLarge {
        idx: usize,
        limit: usize,
        count: u32,
        end: u32,
    },
    LoopInitBoundLarge {
        idx: usize,
        limit: usize,
        bound: usize,
        max_count: u32,
        end: u32,
    },
    EachCopyLarge {
        dst: usize,
        n: usize,
        src: usize,
        idx: usize,
    },
    Lanes(LanesMeta),
    Meet {
        dst: usize,
        given: Option<(usize, usize)>,
    },
    Lane {
        dst: usize,
    },
    Exchange {
        dst: usize,
        lane: usize,
        n: usize,
    },
    Coord {
        dst: usize,
        n: usize,
    },
    Extent {
        dst: usize,
    },
    Time {
        dst: usize,
    },
    Clock {
        dst: usize,
    },
    Rate {
        dst: usize,
    },
    Queued {
        dst: usize,
    },
    Pointer {
        dst: usize,
    },
    PointerDown {
        dst: usize,
    },
    Key {
        dst: usize,
        code: usize,
    },
    Typed {
        dst: usize,
        k: usize,
    },
    Button {
        dst: usize,
        code: usize,
    },
    Stick {
        dst: usize,
        which: usize,
    },
    Wheel {
        dst: usize,
    },
    Pads {
        dst: usize,
    },
    Window {
        dst: usize,
    },
    Scale {
        dst: usize,
    },
    Size {
        dst: usize,
        input: usize,
    },
    Sample {
        dst: usize,
        input: usize,
        n: usize,
    },
    At {
        dst: usize,
        input: usize,
        address: usize,
        kind: Address,
        n: usize,
    },
    Part(PartMeta),
    AtLinear {
        dst: usize,
        input: usize,
        position: usize,
        kind: Address,
        n: usize,
    },
    AtFiltered {
        dst: usize,
        input: usize,
        position: usize,
        kind: Address,
        repeat: bool,
        lod: Option<usize>,
        grad: Option<(usize, usize)>,
        n: usize,
    },
    Put {
        dst: usize,
        input: usize,
        address: usize,
        kind: Address,
        value: usize,
        n: usize,
    },
    Emit {
        dst: usize,
        pair: usize,
        n: usize,
    },
}

/// A compiled function: its frame size in words, where its arguments and
/// results live in the frame, its flat 16-byte instruction stream, and its
/// out-of-line side tables.
pub(super) struct Code {
    pub(super) frame: usize,
    pub(super) args: Vec<Loc>,
    pub(super) results: Vec<Loc>,
    pub(super) code: Vec<Op>,
    pub(super) words_pool: Vec<u32>,
    pub(super) jump_tables: Vec<JumpTable>,
    pub(super) sparse_matches: Vec<SparseMatch>,
    pub(super) const_tables: Vec<ConstTable>,
    pub(super) calls: Vec<CallMeta>,
    pub(super) call_args: Vec<Loc>,
    pub(super) loop_bounds: Vec<LoopBoundMeta>,
    pub(super) misc: Vec<MiscOp>,
    /// Where every value of the function lives in its frame, by id.
    pub(super) locs: Vec<Loc>,
}
