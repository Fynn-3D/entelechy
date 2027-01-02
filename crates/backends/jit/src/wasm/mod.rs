//! The JIT on WebAssembly: a Kernel's IR written as a module
//! ([`translate`]) that the host loads into Entelechy's function table
//! (`entelechy.load`, imported under `wasm-host`). The module imports Entelechy's
//! memory and table, so it reads Fields in place and calls helpers by
//! their table index. The returned index is a function pointer, called
//! like native code.

mod encode;
mod simd;
mod translate;

use std::collections::HashMap;

use entelechy_ir::{Mode, Validated};

use encode::{Module, Val};
use translate::{Fx, Kind, Shared, signature};

#[cfg(feature = "wasm-host")]
#[link(wasm_import_module = "entelechy")]
unsafe extern "C" {
    /// Compiles `len` bytes of a module, instantiates it over Entelechy's
    /// memory and table with its `"frame"` global set to `frame`, puts the
    /// functions it exports as "0", "1", ... into the table, writes their
    /// indices to `slots` (at most `most`), and answers how many; below zero
    /// when the host refuses the module.
    fn load(bytes: *const u8, len: usize, frame: usize, slots: *mut u32, most: u32) -> i32;
    /// Gives the table's slots back.
    fn unload(slots: *const u32, count: u32);
}

#[cfg(not(feature = "wasm-host"))]
unsafe fn load(_: *const u8, _: usize, _: usize, _: *mut u32, _: u32) -> i32 {
    -1
}

#[cfg(not(feature = "wasm-host"))]
unsafe fn unload(_: *const u32, _: u32) {}

/// A loaded module: the entry, an optional 4-wide `v128` SIMD entry for
/// `Mode::Map`, a scan's `init`, and a reduction's `merge` as table indices,
/// plus the immutable constant-table memory (which lives as long as the code)
/// and the per-thread mutable scratch byte size bound into `Ctx::scratch`.
pub struct Compiled {
    pub entry: usize,
    pub entry_simd: Option<usize>,
    pub init: Option<usize>,
    pub merge: Option<usize>,
    pub scratch_bytes: usize,
    slots: Vec<u32>,
    _frame: Vec<u64>,
}

impl Drop for Compiled {
    fn drop(&mut self) {
        // The runtime drops prepared code after its last execution.
        unsafe { unload(self.slots.as_ptr(), self.slots.len() as u32) };
    }
}

struct Encoded {
    bytes: Vec<u8>,
    rodata_bytes: u32,
    scratch_bytes: usize,
    tables: Vec<(u32, Vec<u32>)>,
    has_simd: bool,
    has_init: bool,
    has_merge: bool,
}

/// Translates `module` into position-independent WebAssembly bytes and its
/// constant-table layout. When `allow_simd` is true and `module` is an eligible
/// `Mode::Map` Kernel, appends 4-wide `v128` SPMD SIMD helpers and exports the
/// SIMD entry point as `"1"`.
fn encode_module(module: &Validated, allow_simd: bool) -> Result<Encoded, String> {
    const MAX_WASM_OPT_SLOTS: usize = 4096;
    let cpu_module;
    let module =
        if !module.functions.is_empty() && !matches!(module.manifest.mode, Mode::Group { .. }) {
            let opt = entelechy_ir::optimize_for_cpu((**module).clone());
            match entelechy_ir::validate(opt) {
                Ok(validated)
                    if crate::frame::bound(&validated) <= crate::frame::MAX_FRAME_BYTES
                        && validated.entry.slot_count() <= MAX_WASM_OPT_SLOTS
                        && validated
                            .functions
                            .iter()
                            .all(|f| f.slot_count() <= MAX_WASM_OPT_SLOTS) =>
                {
                    cpu_module = validated;
                    &cpu_module
                }
                _ => module,
            }
        } else {
            module
        };
    for port in module
        .manifest
        .inputs
        .iter()
        .chain(&module.manifest.outputs)
    {
        if port.ty.schema.uniform_encoding().is_none() && !port.ty.schema.is_wide() {
            return Err(format!(
                "`{}` keeps its scalars in more than one encoding ({}); a port keeps them one way",
                port.name, port.ty.schema
            ));
        }
    }
    // A pointer to a helper is its index in Entelechy's table.
    let helpers: HashMap<&'static str, u32> = crate::symbols()
        .into_iter()
        .map(|(name, address)| (name, address as usize as u32))
        .collect();
    let pair = match module.manifest.mode {
        Mode::Scatter { base, .. } => {
            module.manifest.inputs[base as usize]
                .ty
                .schema
                .value_words()
                + 3
        }
        _ => 0,
    };
    let max_stride = module
        .manifest
        .inputs
        .iter()
        .map(|port| port.ty.schema.value_words())
        .max()
        .unwrap_or(1)
        .max(pair)
        .max(1) as u32;
    let safety = entelechy_ir::proof::derive_safety_facts(module);
    let mut shared = Shared::default();
    let mut functions = Vec::new();
    // The module's functions first, so a call's index is the IR's.
    for (index, function) in module.functions.iter().enumerate() {
        let sig = signature(module, function, Kind::Function);
        let params = sig.params.clone();
        let ty = shared.type_index(sig);
        let body = Fx::new(
            module,
            &safety.functions[index],
            &mut shared,
            &helpers,
            params,
            max_stride,
        )
        .function(function, Kind::Function);
        functions.push((ty, body));
    }
    let scan = module.manifest.mode == Mode::Scan;
    let mut exports = Vec::new();
    let entry_kind = if scan { Kind::Scan } else { Kind::Map };
    let sig = signature(module, &module.entry, entry_kind);
    let params = sig.params.clone();
    let ty = shared.type_index(sig);
    let body = Fx::new(
        module,
        &safety.entry,
        &mut shared,
        &helpers,
        params,
        max_stride,
    )
    .function(&module.entry, entry_kind);
    exports.push(("0".to_owned(), functions.len() as u32));
    functions.push((ty, body));
    let mut has_simd = false;
    if allow_simd
        && matches!(
            module.manifest.mode,
            Mode::Map | Mode::Reduce | Mode::Prefix { .. } | Mode::Scatter { .. }
        )
        && let Some((simd_funcs, simd_entry_idx)) = simd::try_compile(
            module,
            &safety,
            &mut shared,
            &helpers,
            functions.len() as u32,
        )
    {
        functions.extend(simd_funcs);
        exports.push((exports.len().to_string(), simd_entry_idx));
        has_simd = true;
    }
    let mut has_init = false;
    if let (true, Some(init)) = (scan, &module.init) {
        let sig = encode::Signature {
            params: vec![Val::I32, Val::I32],
            results: Vec::new(),
        };
        let params = sig.params.clone();
        let ty = shared.type_index(sig);
        let body = Fx::new(
            module,
            &safety.init,
            &mut shared,
            &helpers,
            params,
            max_stride,
        )
        .function(init, Kind::Function);
        exports.push((exports.len().to_string(), functions.len() as u32));
        functions.push((ty, body));
        has_init = true;
    }
    let mut has_merge = false;
    if let (Mode::Reduce, Some(merge)) = (module.manifest.mode, &module.merge) {
        let sig = signature(module, merge, Kind::Merge);
        let params = sig.params.clone();
        let ty = shared.type_index(sig);
        let body = Fx::new(
            module,
            &safety.merge,
            &mut shared,
            &helpers,
            params,
            max_stride,
        )
        .function(merge, Kind::Merge);
        exports.push((exports.len().to_string(), functions.len() as u32));
        functions.push((ty, body));
        has_merge = true;
    }
    let bytes = Module {
        types: shared.types,
        functions,
        exports,
    }
    .encode();
    Ok(Encoded {
        bytes,
        rodata_bytes: shared.rodata,
        scratch_bytes: shared.scratch as usize,
        tables: shared.tables,
        has_simd,
        has_init,
        has_merge,
    })
}

/// Whether the host can instantiate only precompiled WebAssembly modules and
/// cannot compile new module bytes at run time.
pub fn aot_only() -> bool {
    unsafe { load(std::ptr::null(), 0, 0, std::ptr::null_mut(), 0) == -2 }
}

/// Emits position-independent WebAssembly bytes for `module`, linked against
/// this build's helper table indices.
pub fn bytes(module: &Validated) -> Result<Vec<u8>, String> {
    encode_module(module, true).map(|encoded| encoded.bytes)
}

fn load_encoded(encoded: Encoded) -> Result<Compiled, String> {
    // Immutable constant tables, kept read-only in the Kernel's own memory.
    let mut frame = vec![0u64; (encoded.rodata_bytes as usize).div_ceil(8).max(1)];
    for (offset, words) in &encoded.tables {
        for (k, word) in words.iter().enumerate() {
            let at = *offset as usize / 4 + k;
            let slot = &mut frame[at / 2];
            let shift = (at % 2) * 32;
            *slot = (*slot & !(0xffff_ffffu64 << shift)) | (u64::from(*word) << shift);
        }
    }
    let mut slots = [0u32; 3];
    let loaded = unsafe {
        load(
            encoded.bytes.as_ptr(),
            encoded.bytes.len(),
            frame.as_mut_ptr() as usize,
            slots.as_mut_ptr(),
            3,
        )
    };
    let wanted = 1
        + usize::from(encoded.has_simd)
        + usize::from(encoded.has_init)
        + usize::from(encoded.has_merge);
    if loaded < wanted as i32 {
        return Err("the host refused the compiled Kernel".into());
    }
    let slots = slots[..wanted].to_vec();
    let mut rest = slots.iter().skip(1).map(|slot| *slot as usize);
    let entry_simd = encoded.has_simd.then(|| rest.next()).flatten();
    let init = encoded.has_init.then(|| rest.next()).flatten();
    let merge = encoded.has_merge.then(|| rest.next()).flatten();
    Ok(Compiled {
        entry: slots[0] as usize,
        entry_simd,
        init,
        merge,
        scratch_bytes: encoded.scratch_bytes,
        slots,
        _frame: frame,
    })
}

/// Compiles the module and has the host load it. Falls back transparently to
/// scalar WebAssembly if the host rejects 128-bit `v128` SIMD instructions.
pub fn compile(module: &Validated) -> Result<Compiled, String> {
    let encoded = encode_module(module, true)?;
    let tried_simd = encoded.has_simd;
    match load_encoded(encoded) {
        Ok(compiled) => Ok(compiled),
        Err(_) if tried_simd => {
            let scalar = encode_module(module, false)?;
            load_encoded(scalar)
        }
        Err(error) => Err(error),
    }
}
