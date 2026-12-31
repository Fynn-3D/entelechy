//! Zero-dependency native relocatable object emitter (`Mach-O 64`, `ELF64`, `COFF/PE64`).
//!
//! Packages raw machine code produced by the first-party AArch64 and x86-64
//! backends into standard linkable `.o` / `.obj` object files exporting
//! [`crate::aot::AOT_REGISTRY_SYMBOL`] (`entelechy_aot_registry`) with 100%
//! PIC relocations — completely eliminating `cranelift-object` from the
//! default workspace build.

#[cfg(any(feature = "aot-compile", test))]
use std::collections::{BTreeMap, HashMap};

#[cfg(any(feature = "aot-compile", test))]
use crate::aot::{AOT_ABI_VERSION, AOT_REGISTRY_SYMBOL};

/// One external C-ABI helper call relocation recorded by the native assembler.
#[derive(Clone, Debug)]
#[cfg_attr(not(feature = "aot-compile"), allow(dead_code))]
pub(crate) struct CodeReloc {
    /// Byte offset inside the module's `.text` code buffer:
    /// - AArch64: offset of the 4-byte `BL #0` instruction (`Branch26`).
    /// - x86-64: offset of the 4-byte `rel32` displacement right after `0xE8`.
    pub(crate) offset: usize,
    /// Exact C symbol name (without Mach-O leading `_`).
    pub(crate) symbol: &'static str,
}

/// Raw compiled native code for one validated Kernel module.
#[cfg_attr(not(feature = "aot-compile"), allow(dead_code))]
pub(crate) struct RawNativeCode {
    pub(crate) bytes: Vec<u8>,
    pub(crate) relocs: Vec<CodeReloc>,
    pub(crate) entry_off: usize,
    pub(crate) entry_simd_off: Option<usize>,
    pub(crate) init_off: Option<usize>,
    pub(crate) merge_off: Option<usize>,
    pub(crate) elided_checks: usize,
    pub(crate) const_match_tables: usize,
    pub(crate) simd_pass: &'static str,
    pub(crate) simd_loss: Option<&'static str>,
    pub(crate) simd_reason: String,
    pub(crate) simd_outgrown: bool,
}

#[cfg(any(feature = "aot-compile", test))]
pub(crate) use emitter::{AotModuleInput, NativeArch, emit_object_file, parse_aot_target};

#[cfg(any(feature = "aot-compile", test))]
mod emitter {
    use super::*;

    /// Target architecture supported by the first-party AOT object emitter.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum NativeArch {
        Aarch64,
        X86_64,
    }

    /// Apple Mach-O `LC_BUILD_VERSION` platform identifier.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum MachPlatform {
        MacOs,
        Ios,
        IosSimulator,
    }

    impl MachPlatform {
        const fn code(self) -> u32 {
            match self {
                Self::MacOs => 1,        // PLATFORM_MACOS
                Self::Ios => 2,          // PLATFORM_IOS
                Self::IosSimulator => 7, // PLATFORM_IOSSIMULATOR
            }
        }

        const fn minos(self) -> u32 {
            match self {
                Self::MacOs => 0x000D_0000,                    // macOS 13.0.0
                Self::Ios | Self::IosSimulator => 0x000E_0000, // iOS 14.0.0
            }
        }
    }

    /// Object file container format.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum ObjFormat {
        MachO { platform: MachPlatform },
        Elf,
        Coff,
    }

    /// Resolved AOT compilation target.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub(crate) struct AotTarget {
        pub(crate) triple: String,
        pub(crate) arch: NativeArch,
        pub(crate) format: ObjFormat,
        /// Uses Microsoft x64 calling convention (`RCX/RDX/R8/R9` + 32 B shadow space).
        pub(crate) win64: bool,
        /// True when compiling for the current host machine (`target_triple == None`).
        pub(crate) host_native: bool,
    }

    /// Parses an optional Rust/LLVM target triple into a native [`AotTarget`].
    pub(crate) fn parse_aot_target(target_triple: Option<&str>) -> Result<AotTarget, String> {
        match target_triple {
            None => host_aot_target(),
            Some(raw) => {
                let trimmed = raw.trim();
                let lower = trimmed.to_ascii_lowercase();
                let parts: Vec<&str> = lower.split('-').collect();
                let arch_str = parts.first().copied().unwrap_or("");
                let arch = match arch_str {
                    "aarch64" | "arm64" | "arm64e" => NativeArch::Aarch64,
                    "x86_64" | "amd64" => NativeArch::X86_64,
                    other => {
                        return Err(format!(
                            "unsupported AOT target architecture `{other}` in `{trimmed}` \
                         (native AOT supports aarch64 and x86_64)"
                        ));
                    }
                };

                let has = |needle: &str| parts.iter().any(|p| p.contains(needle));
                let (format, win64) = if has("ios") || has("tvos") || has("watchos") {
                    let sim = has("sim") || arch == NativeArch::X86_64;
                    let platform = if sim {
                        MachPlatform::IosSimulator
                    } else {
                        MachPlatform::Ios
                    };
                    (ObjFormat::MachO { platform }, false)
                } else if has("darwin") || has("macos") || has("apple") {
                    (
                        ObjFormat::MachO {
                            platform: MachPlatform::MacOs,
                        },
                        false,
                    )
                } else if has("windows") || has("msvc") || has("mingw") || has("cygwin") {
                    (ObjFormat::Coff, true)
                } else if has("linux")
                    || has("android")
                    || has("freebsd")
                    || has("netbsd")
                    || has("openbsd")
                    || has("elf")
                    || has("none")
                {
                    (ObjFormat::Elf, false)
                } else {
                    return Err(format!(
                        "unsupported AOT target OS/format in `{trimmed}` \
                     (expected darwin/macos/ios, linux/android/elf, or windows)"
                    ));
                };

                Ok(AotTarget {
                    triple: trimmed.to_owned(),
                    arch,
                    format,
                    win64,
                    host_native: false,
                })
            }
        }
    }

    fn host_aot_target() -> Result<AotTarget, String> {
        let arch = if cfg!(target_arch = "aarch64") {
            NativeArch::Aarch64
        } else if cfg!(target_arch = "x86_64") {
            NativeArch::X86_64
        } else {
            return Err("native AOT host target requires aarch64 or x86_64".into());
        };

        let (format, os_triple, win64) = if cfg!(target_os = "macos") {
            (
                ObjFormat::MachO {
                    platform: MachPlatform::MacOs,
                },
                "apple-darwin",
                false,
            )
        } else if cfg!(target_os = "ios") {
            (
                ObjFormat::MachO {
                    platform: MachPlatform::Ios,
                },
                "apple-ios",
                false,
            )
        } else if cfg!(target_os = "windows") {
            (ObjFormat::Coff, "pc-windows-msvc", true)
        } else if cfg!(target_os = "linux") {
            (ObjFormat::Elf, "unknown-linux-gnu", false)
        } else if cfg!(target_os = "android") {
            (ObjFormat::Elf, "linux-android", false)
        } else {
            (ObjFormat::Elf, "unknown-elf", false)
        };

        let arch_name = match arch {
            NativeArch::Aarch64 => "aarch64",
            NativeArch::X86_64 => "x86_64",
        };

        Ok(AotTarget {
            triple: format!("{arch_name}-{os_triple}"),
            arch,
            format,
            win64,
            host_native: true,
        })
    }

    /// One compiled Kernel module ready to be packaged into an AOT object file.
    pub(crate) struct AotModuleInput {
        pub(crate) hash: [u8; 32],
        pub(crate) code: RawNativeCode,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum SymSection {
        Text,
        Data,
        Undef,
    }

    #[derive(Clone, Debug)]
    struct ObjSymbol {
        name: String,
        section: SymSection,
        offset: u64,
        size: u64,
        global: bool,
        is_func: bool,
    }

    #[derive(Clone, Copy, Debug)]
    struct ObjReloc {
        /// Byte offset inside the section (`.text` or `.data`).
        offset: u32,
        /// Index into the emitted symbol table (`syms`, excluding ELF's index-0 null sym).
        sym_idx: u32,
        /// `true` = PC-relative call relocation in `.text`; `false` = 64-bit absolute pointer in `.data`.
        is_call: bool,
    }

    struct ObjectImage {
        text: Vec<u8>,
        data: Vec<u8>,
        /// Ordered: all local defined symbols first, then global defined symbols, then undefined externals.
        syms: Vec<ObjSymbol>,
        /// Index into `syms` of the first global (defined or undefined) symbol.
        first_global: usize,
        text_relocs: Vec<ObjReloc>,
        data_relocs: Vec<ObjReloc>,
    }

    /// Emits a complete relocatable object file (`.o` / `.obj`) exporting
    /// `entelechy_aot_registry` for `target`.
    pub(crate) fn emit_object_file(
        target: &AotTarget,
        modules: &[AotModuleInput],
    ) -> Result<Vec<u8>, String> {
        let image = build_image(target.arch, modules);
        match target.format {
            ObjFormat::MachO { platform } => Ok(emit_macho64(target.arch, platform, &image)),
            ObjFormat::Elf => Ok(emit_elf64(target.arch, &image)),
            ObjFormat::Coff => Ok(emit_coff64(target.arch, &image)),
        }
    }

    fn pad_text_nops(buf: &mut Vec<u8>, arch: NativeArch, align: usize) {
        debug_assert!(align.is_power_of_two());
        let rem = buf.len() & (align - 1);
        if rem == 0 {
            return;
        }
        let need = align - rem;
        match arch {
            NativeArch::Aarch64 => {
                debug_assert!(need.is_multiple_of(4));
                for _ in 0..(need / 4) {
                    buf.extend_from_slice(&0xD503_201Fu32.to_le_bytes()); // NOP
                }
            }
            NativeArch::X86_64 => {
                buf.resize(buf.len() + need, 0x90); // NOP
            }
        }
    }

    #[inline]
    const fn align_up(v: usize, align: usize) -> usize {
        (v + (align - 1)) & !(align - 1)
    }

    fn build_image(arch: NativeArch, modules: &[AotModuleInput]) -> ObjectImage {
        let mut text = Vec::new();
        let mut local_syms: Vec<ObjSymbol> = Vec::new();
        let mut raw_text_relocs: Vec<(u32, &'static str)> = Vec::new();
        let mut ext_names: BTreeMap<&'static str, ()> = BTreeMap::new();

        struct RecSyms {
            hash: [u8; 32],
            entry_sym: u32,
            simd_sym: Option<u32>,
            init_sym: Option<u32>,
            merge_sym: Option<u32>,
        }
        let mut rec_syms: Vec<RecSyms> = Vec::with_capacity(modules.len());

        for (idx, m) in modules.iter().enumerate() {
            pad_text_nops(&mut text, arch, 16);
            let base = text.len();
            text.extend_from_slice(&m.code.bytes);
            let end = text.len();

            let mut push_fn = |suffix: &str, off: usize| -> u32 {
                let sym_id = local_syms.len() as u32;
                local_syms.push(ObjSymbol {
                    name: format!("k{idx}_{suffix}"),
                    section: SymSection::Text,
                    offset: (base + off) as u64,
                    size: (end.saturating_sub(base + off)) as u64,
                    global: false,
                    is_func: true,
                });
                sym_id
            };

            let entry_sym = push_fn("entry", m.code.entry_off);
            let simd_sym = m.code.entry_simd_off.map(|off| push_fn("simd", off));
            let init_sym = m.code.init_off.map(|off| push_fn("init", off));
            let merge_sym = m.code.merge_off.map(|off| push_fn("merge", off));

            for rel in &m.code.relocs {
                raw_text_relocs.push(((base + rel.offset) as u32, rel.symbol));
                ext_names.insert(rel.symbol, ());
            }

            rec_syms.push(RecSyms {
                hash: m.hash,
                entry_sym,
                simd_sym,
                init_sym,
                merge_sym,
            });
        }

        // Keep `.text` non-empty so every linker accepts a valid executable section.
        if text.is_empty() {
            match arch {
                NativeArch::Aarch64 => text.extend_from_slice(&0xD503_201Fu32.to_le_bytes()),
                NativeArch::X86_64 => text.push(0x90),
            }
        }

        // Build `.data`:
        //   [0..16]  `entelechy_aot_registry` (`AotTable { abi_version, count, records }`)
        //   [16..]   `entelechy_aot_records`  (`[AotKernelRecord; N]`, 64 bytes each)
        let rec_size = 32usize + 4 * 8;
        let mut data = vec![0u8; 16 + rec_syms.len() * rec_size];
        data[0..4].copy_from_slice(&AOT_ABI_VERSION.to_le_bytes());
        data[4..8].copy_from_slice(&(rec_syms.len() as u32).to_le_bytes());

        let mut data_relocs: Vec<ObjReloc> = Vec::new();
        let records_sym = if !rec_syms.is_empty() {
            let sym_id = local_syms.len() as u32;
            local_syms.push(ObjSymbol {
                name: "entelechy_aot_records".to_owned(),
                section: SymSection::Data,
                offset: 16,
                size: (rec_syms.len() * rec_size) as u64,
                global: false,
                is_func: false,
            });
            Some(sym_id)
        } else {
            None
        };

        if let Some(rsym) = records_sym {
            data_relocs.push(ObjReloc {
                offset: 8,
                sym_idx: rsym,
                is_call: false,
            });
        }

        for (i, rec) in rec_syms.iter().enumerate() {
            let base = 16 + i * rec_size;
            data[base..base + 32].copy_from_slice(&rec.hash);
            data_relocs.push(ObjReloc {
                offset: (base + 32) as u32,
                sym_idx: rec.entry_sym,
                is_call: false,
            });
            if let Some(sym) = rec.simd_sym {
                data_relocs.push(ObjReloc {
                    offset: (base + 40) as u32,
                    sym_idx: sym,
                    is_call: false,
                });
            }
            if let Some(sym) = rec.init_sym {
                data_relocs.push(ObjReloc {
                    offset: (base + 48) as u32,
                    sym_idx: sym,
                    is_call: false,
                });
            }
            if let Some(sym) = rec.merge_sym {
                data_relocs.push(ObjReloc {
                    offset: (base + 56) as u32,
                    sym_idx: sym,
                    is_call: false,
                });
            }
        }

        // Finalize symbol ordering: [locals..., global exported registry, external undefs...].
        let first_global = local_syms.len();
        let mut syms = local_syms;
        syms.push(ObjSymbol {
            name: AOT_REGISTRY_SYMBOL.to_owned(),
            section: SymSection::Data,
            offset: 0,
            size: 16,
            global: true,
            is_func: false,
        });

        let mut ext_idx: HashMap<&'static str, u32> = HashMap::with_capacity(ext_names.len());
        for name in ext_names.keys() {
            let id = syms.len() as u32;
            syms.push(ObjSymbol {
                name: (*name).to_owned(),
                section: SymSection::Undef,
                offset: 0,
                size: 0,
                global: true,
                is_func: true,
            });
            ext_idx.insert(*name, id);
        }

        let text_relocs: Vec<ObjReloc> = raw_text_relocs
            .into_iter()
            .map(|(offset, sym)| ObjReloc {
                offset,
                sym_idx: ext_idx[sym],
                is_call: true,
            })
            .collect();

        ObjectImage {
            text,
            data,
            syms,
            first_global,
            text_relocs,
            data_relocs,
        }
    }

    // =============================================================================
    // 1. Mach-O 64-bit (`MH_OBJECT`, macOS / iOS / iOS Simulator)
    // =============================================================================

    fn emit_macho64(arch: NativeArch, platform: MachPlatform, img: &ObjectImage) -> Vec<u8> {
        const MH_MAGIC_64: u32 = 0xFEED_FACF;
        const CPU_TYPE_ARM64: u32 = 0x0100_000C;
        const CPU_TYPE_X86_64: u32 = 0x0100_0007;
        const CPU_SUBTYPE_ARM64_ALL: u32 = 0;
        const CPU_SUBTYPE_X86_64_ALL: u32 = 3;
        const MH_OBJECT: u32 = 1;

        const LC_SYMTAB: u32 = 0x02;
        const LC_SEGMENT_64: u32 = 0x19;
        const LC_BUILD_VERSION: u32 = 0x32;

        const S_TEXT_FLAGS: u32 = 0x8000_0400; // S_ATTR_PURE_INSTRUCTIONS | S_ATTR_SOME_INSTRUCTIONS
        const S_REGULAR: u32 = 0x0;

        const N_UNDF: u8 = 0x00;
        const N_SECT: u8 = 0x0E;
        const N_EXT: u8 = 0x01;

        let (cpu_type, cpu_subtype) = match arch {
            NativeArch::Aarch64 => (CPU_TYPE_ARM64, CPU_SUBTYPE_ARM64_ALL),
            NativeArch::X86_64 => (CPU_TYPE_X86_64, CPU_SUBTYPE_X86_64_ALL),
        };

        let header_size = 32usize;
        let seg_cmd_size = 72usize + 2 * 80usize; // 232
        let build_cmd_size = 24usize;
        let symtab_cmd_size = 24usize;
        let sizeofcmds = seg_cmd_size + build_cmd_size + symtab_cmd_size; // 280

        let text_fileoff = align_up(header_size + sizeofcmds, 16); // 320
        let text_size = img.text.len();
        let data_vmaddr = align_up(text_size, 8);
        let data_fileoff = text_fileoff + data_vmaddr;
        let data_size = img.data.len();
        let seg_filesize = (data_fileoff - text_fileoff) + data_size;
        let seg_vmsize = data_vmaddr + data_size;

        let text_reloff = if img.text_relocs.is_empty() {
            0
        } else {
            align_up(data_fileoff + data_size, 4)
        };
        let after_text_relocs = if img.text_relocs.is_empty() {
            data_fileoff + data_size
        } else {
            text_reloff + img.text_relocs.len() * 8
        };
        let data_reloff = if img.data_relocs.is_empty() {
            0
        } else {
            align_up(after_text_relocs, 4)
        };
        let after_data_relocs = if img.data_relocs.is_empty() {
            after_text_relocs
        } else {
            data_reloff + img.data_relocs.len() * 8
        };

        let symoff = align_up(after_data_relocs, 8);
        let nsyms = img.syms.len();
        let stroff = symoff + nsyms * 16;

        // Build Mach-O string table (leading `_` on every C symbol).
        let mut strtab = vec![0u8];
        let mut strx = Vec::with_capacity(nsyms);
        for sym in &img.syms {
            strx.push(strtab.len() as u32);
            strtab.push(b'_');
            strtab.extend_from_slice(sym.name.as_bytes());
            strtab.push(0);
        }
        let strsize = strtab.len();

        let mut out = Vec::with_capacity(stroff + strsize);
        let push_u16 = |b: &mut Vec<u8>, v: u16| b.extend_from_slice(&v.to_le_bytes());
        let push_u32 = |b: &mut Vec<u8>, v: u32| b.extend_from_slice(&v.to_le_bytes());
        let push_u64 = |b: &mut Vec<u8>, v: u64| b.extend_from_slice(&v.to_le_bytes());
        let push_fixed16 = |b: &mut Vec<u8>, s: &str| {
            let mut buf = [0u8; 16];
            let bytes = s.as_bytes();
            buf[..bytes.len()].copy_from_slice(bytes);
            b.extend_from_slice(&buf);
        };

        // mach_header_64 (32 B)
        push_u32(&mut out, MH_MAGIC_64);
        push_u32(&mut out, cpu_type);
        push_u32(&mut out, cpu_subtype);
        push_u32(&mut out, MH_OBJECT);
        push_u32(&mut out, 3); // ncmds
        push_u32(&mut out, sizeofcmds as u32);
        push_u32(&mut out, 0); // flags (keep inline literal/jump tables contiguous)
        push_u32(&mut out, 0); // reserved

        // LC_SEGMENT_64 (72 B + 2 * 80 B)
        push_u32(&mut out, LC_SEGMENT_64);
        push_u32(&mut out, seg_cmd_size as u32);
        push_fixed16(&mut out, ""); // unnamed segment for MH_OBJECT
        push_u64(&mut out, 0); // vmaddr
        push_u64(&mut out, seg_vmsize as u64);
        push_u64(&mut out, text_fileoff as u64);
        push_u64(&mut out, seg_filesize as u64);
        push_u32(&mut out, 7); // maxprot: RWX
        push_u32(&mut out, 7); // initprot: RWX
        push_u32(&mut out, 2); // nsects
        push_u32(&mut out, 0); // flags

        // section_64[0]: __TEXT,__text (80 B)
        push_fixed16(&mut out, "__text");
        push_fixed16(&mut out, "__TEXT");
        push_u64(&mut out, 0); // addr
        push_u64(&mut out, text_size as u64);
        push_u32(&mut out, text_fileoff as u32);
        push_u32(&mut out, 4); // align = 2^4 = 16
        push_u32(&mut out, text_reloff as u32);
        push_u32(&mut out, img.text_relocs.len() as u32);
        push_u32(&mut out, S_TEXT_FLAGS);
        push_u32(&mut out, 0); // reserved1
        push_u32(&mut out, 0); // reserved2
        push_u32(&mut out, 0); // reserved3

        // section_64[1]: __DATA,__data (80 B)
        push_fixed16(&mut out, "__data");
        push_fixed16(&mut out, "__DATA");
        push_u64(&mut out, data_vmaddr as u64);
        push_u64(&mut out, data_size as u64);
        push_u32(&mut out, data_fileoff as u32);
        push_u32(&mut out, 3); // align = 2^3 = 8
        push_u32(&mut out, data_reloff as u32);
        push_u32(&mut out, img.data_relocs.len() as u32);
        push_u32(&mut out, S_REGULAR);
        push_u32(&mut out, 0);
        push_u32(&mut out, 0);
        push_u32(&mut out, 0);

        // LC_BUILD_VERSION (24 B)
        push_u32(&mut out, LC_BUILD_VERSION);
        push_u32(&mut out, build_cmd_size as u32);
        push_u32(&mut out, platform.code());
        push_u32(&mut out, platform.minos());
        push_u32(&mut out, platform.minos());
        push_u32(&mut out, 0); // ntools

        // LC_SYMTAB (24 B)
        push_u32(&mut out, LC_SYMTAB);
        push_u32(&mut out, symtab_cmd_size as u32);
        push_u32(&mut out, symoff as u32);
        push_u32(&mut out, nsyms as u32);
        push_u32(&mut out, stroff as u32);
        push_u32(&mut out, strsize as u32);

        // __text
        out.resize(text_fileoff, 0);
        out.extend_from_slice(&img.text);

        // __data
        out.resize(data_fileoff, 0);
        out.extend_from_slice(&img.data);

        // Relocations (`ARM64_RELOC_BRANCH26=2` / `X86_64_RELOC_BRANCH=2` for calls,
        // `ARM64_RELOC_UNSIGNED=0` / `X86_64_RELOC_UNSIGNED=0` for 64-bit pointers).
        let emit_relocs = |out: &mut Vec<u8>, off: usize, relocs: &[ObjReloc]| {
            if relocs.is_empty() {
                return;
            }
            out.resize(off, 0);
            for rel in relocs {
                let (pcrel, length, rtype) = if rel.is_call {
                    (1u32, 2u32, 2u32) // pcrel=1, 4 bytes, BRANCH26 / X86_64_RELOC_BRANCH
                } else {
                    (0u32, 3u32, 0u32) // pcrel=0, 8 bytes, UNSIGNED
                };
                let info = (rel.sym_idx & 0x00FF_FFFF)
                | (pcrel << 24)
                | (length << 25)
                | (1u32 << 27) // r_extern = 1
                | (rtype << 28);
                push_u32(out, rel.offset);
                push_u32(out, info);
            }
        };
        emit_relocs(&mut out, text_reloff, &img.text_relocs);
        emit_relocs(&mut out, data_reloff, &img.data_relocs);

        // Symbol table (`nlist_64`, 16 B each)
        out.resize(symoff, 0);
        for (sym, &sx) in img.syms.iter().zip(&strx) {
            let (n_type, n_sect, n_value) = match sym.section {
                SymSection::Text => (N_SECT | if sym.global { N_EXT } else { 0 }, 1u8, sym.offset),
                SymSection::Data => (
                    N_SECT | if sym.global { N_EXT } else { 0 },
                    2u8,
                    (data_vmaddr as u64) + sym.offset,
                ),
                SymSection::Undef => (N_UNDF | N_EXT, 0u8, 0u64),
            };
            push_u32(&mut out, sx);
            out.push(n_type);
            out.push(n_sect);
            push_u16(&mut out, 0); // n_desc
            push_u64(&mut out, n_value);
        }

        // String table
        debug_assert_eq!(out.len(), stroff);
        out.extend_from_slice(&strtab);
        out
    }

    // =============================================================================
    // 2. ELF64 (`ET_REL`, Linux / Android / BSD)
    // =============================================================================

    fn emit_elf64(arch: NativeArch, img: &ObjectImage) -> Vec<u8> {
        const ET_REL: u16 = 1;
        const EM_X86_64: u16 = 62;
        const EM_AARCH64: u16 = 183;

        const SHT_NULL: u32 = 0;
        const SHT_PROGBITS: u32 = 1;
        const SHT_SYMTAB: u32 = 2;
        const SHT_STRTAB: u32 = 3;
        const SHT_RELA: u32 = 4;

        const SHF_WRITE: u64 = 0x1;
        const SHF_ALLOC: u64 = 0x2;
        const SHF_EXECINSTR: u64 = 0x4;
        const SHF_INFO_LINK: u64 = 0x40;

        const STB_LOCAL: u8 = 0;
        const STB_GLOBAL: u8 = 1;
        const STT_OBJECT: u8 = 1;
        const STT_FUNC: u8 = 2;

        const R_AARCH64_ABS64: u64 = 257;
        const R_AARCH64_CALL26: u64 = 283;
        const R_X86_64_64: u64 = 1;
        const R_X86_64_PLT32: u64 = 4;

        let e_machine = match arch {
            NativeArch::Aarch64 => EM_AARCH64,
            NativeArch::X86_64 => EM_X86_64,
        };

        // Build `.strtab` and `.shstrtab`.
        let mut strtab = vec![0u8];
        let mut sym_strx = Vec::with_capacity(img.syms.len());
        for sym in &img.syms {
            sym_strx.push(strtab.len() as u32);
            strtab.extend_from_slice(sym.name.as_bytes());
            strtab.push(0);
        }

        let mut shstrtab = vec![0u8];
        let mut add_shstr = |s: &str| -> u32 {
            let off = shstrtab.len() as u32;
            shstrtab.extend_from_slice(s.as_bytes());
            shstrtab.push(0);
            off
        };
        let sh_text_name = add_shstr(".text");
        let sh_data_name = add_shstr(".data");
        let sh_rela_text_name = add_shstr(".rela.text");
        let sh_rela_data_name = add_shstr(".rela.data");
        let sh_symtab_name = add_shstr(".symtab");
        let sh_strtab_name = add_shstr(".strtab");
        let sh_note_name = add_shstr(".note.GNU-stack");
        let sh_shstrtab_name = add_shstr(".shstrtab");

        // Layout: Ehdr (64) -> .text -> .data -> .rela.text -> .rela.data -> .symtab -> .strtab -> .shstrtab -> Shdrs
        let text_off = 64usize;
        let data_off = align_up(text_off + img.text.len(), 8);
        let rela_text_off = align_up(data_off + img.data.len(), 8);
        let rela_text_size = img.text_relocs.len() * 24;
        let rela_data_off = align_up(rela_text_off + rela_text_size, 8);
        let rela_data_size = img.data_relocs.len() * 24;
        let symtab_off = align_up(rela_data_off + rela_data_size, 8);
        let symtab_count = 1 + img.syms.len(); // index 0 = STN_UNDEF
        let symtab_size = symtab_count * 24;
        let strtab_off = symtab_off + symtab_size;
        let shstrtab_off = strtab_off + strtab.len();
        let shoff = align_up(shstrtab_off + shstrtab.len(), 8);

        let mut out = Vec::with_capacity(shoff + 9 * 64);
        let push_u16 = |b: &mut Vec<u8>, v: u16| b.extend_from_slice(&v.to_le_bytes());
        let push_u32 = |b: &mut Vec<u8>, v: u32| b.extend_from_slice(&v.to_le_bytes());
        let push_u64 = |b: &mut Vec<u8>, v: u64| b.extend_from_slice(&v.to_le_bytes());
        let push_i64 = |b: &mut Vec<u8>, v: i64| b.extend_from_slice(&v.to_le_bytes());

        // Elf64_Ehdr (64 B)
        out.extend_from_slice(&[
            0x7F, b'E', b'L', b'F', // magic
            2,    // ELFCLASS64
            1,    // ELFDATA2LSB
            1,    // EV_CURRENT
            0,    // ELFOSABI_NONE
            0, 0, 0, 0, 0, 0, 0, 0,
        ]);
        push_u16(&mut out, ET_REL);
        push_u16(&mut out, e_machine);
        push_u32(&mut out, 1); // e_version
        push_u64(&mut out, 0); // e_entry
        push_u64(&mut out, 0); // e_phoff
        push_u64(&mut out, shoff as u64);
        push_u32(&mut out, 0); // e_flags
        push_u16(&mut out, 64); // e_ehsize
        push_u16(&mut out, 0); // e_phentsize
        push_u16(&mut out, 0); // e_phnum
        push_u16(&mut out, 64); // e_shentsize
        push_u16(&mut out, 9); // e_shnum
        push_u16(&mut out, 8); // e_shstrndx

        // .text
        debug_assert_eq!(out.len(), text_off);
        out.extend_from_slice(&img.text);

        // .data
        out.resize(data_off, 0);
        out.extend_from_slice(&img.data);

        // .rela.text
        out.resize(rela_text_off, 0);
        for rel in &img.text_relocs {
            let elf_sym = (rel.sym_idx as u64) + 1;
            let (rtype, addend) = match arch {
                NativeArch::Aarch64 => (R_AARCH64_CALL26, 0i64),
                NativeArch::X86_64 => (R_X86_64_PLT32, -4i64),
            };
            push_u64(&mut out, rel.offset as u64);
            push_u64(&mut out, (elf_sym << 32) | rtype);
            push_i64(&mut out, addend);
        }

        // .rela.data
        out.resize(rela_data_off, 0);
        for rel in &img.data_relocs {
            let elf_sym = (rel.sym_idx as u64) + 1;
            let rtype = match arch {
                NativeArch::Aarch64 => R_AARCH64_ABS64,
                NativeArch::X86_64 => R_X86_64_64,
            };
            push_u64(&mut out, rel.offset as u64);
            push_u64(&mut out, (elf_sym << 32) | rtype);
            push_i64(&mut out, 0);
        }

        // .symtab (Elf64_Sym, 24 B each)
        out.resize(symtab_off, 0);
        out.extend_from_slice(&[0u8; 24]); // index 0 = null symbol
        for (sym, &sx) in img.syms.iter().zip(&sym_strx) {
            let bind = if sym.global { STB_GLOBAL } else { STB_LOCAL };
            let stype = if sym.is_func { STT_FUNC } else { STT_OBJECT };
            let shndx: u16 = match sym.section {
                SymSection::Text => 1,
                SymSection::Data => 2,
                SymSection::Undef => 0,
            };
            push_u32(&mut out, sx);
            out.push((bind << 4) | stype);
            out.push(0); // st_other = STV_DEFAULT
            push_u16(&mut out, shndx);
            push_u64(&mut out, sym.offset);
            push_u64(&mut out, sym.size);
        }

        // .strtab & .shstrtab
        debug_assert_eq!(out.len(), strtab_off);
        out.extend_from_slice(&strtab);
        debug_assert_eq!(out.len(), shstrtab_off);
        out.extend_from_slice(&shstrtab);

        // Section headers (9 * 64 B)
        out.resize(shoff, 0);
        #[allow(clippy::too_many_arguments)]
        let push_shdr = |b: &mut Vec<u8>,
                         name: u32,
                         sh_type: u32,
                         flags: u64,
                         off: usize,
                         size: usize,
                         link: u32,
                         info: u32,
                         align: u64,
                         entsize: u64| {
            push_u32(b, name);
            push_u32(b, sh_type);
            push_u64(b, flags);
            push_u64(b, 0); // sh_addr
            push_u64(b, off as u64);
            push_u64(b, size as u64);
            push_u32(b, link);
            push_u32(b, info);
            push_u64(b, align);
            push_u64(b, entsize);
        };

        // 0: NULL
        push_shdr(&mut out, 0, SHT_NULL, 0, 0, 0, 0, 0, 0, 0);
        // 1: .text
        push_shdr(
            &mut out,
            sh_text_name,
            SHT_PROGBITS,
            SHF_ALLOC | SHF_EXECINSTR,
            text_off,
            img.text.len(),
            0,
            0,
            16,
            0,
        );
        // 2: .data
        push_shdr(
            &mut out,
            sh_data_name,
            SHT_PROGBITS,
            SHF_WRITE | SHF_ALLOC,
            data_off,
            img.data.len(),
            0,
            0,
            8,
            0,
        );
        // 3: .rela.text
        push_shdr(
            &mut out,
            sh_rela_text_name,
            SHT_RELA,
            SHF_INFO_LINK,
            rela_text_off,
            rela_text_size,
            5, // .symtab
            1, // .text
            8,
            24,
        );
        // 4: .rela.data
        push_shdr(
            &mut out,
            sh_rela_data_name,
            SHT_RELA,
            SHF_INFO_LINK,
            rela_data_off,
            rela_data_size,
            5, // .symtab
            2, // .data
            8,
            24,
        );
        // 5: .symtab (`sh_info` = first global symbol index, +1 for null symbol)
        push_shdr(
            &mut out,
            sh_symtab_name,
            SHT_SYMTAB,
            0,
            symtab_off,
            symtab_size,
            6, // .strtab
            (img.first_global + 1) as u32,
            8,
            24,
        );
        // 6: .strtab
        push_shdr(
            &mut out,
            sh_strtab_name,
            SHT_STRTAB,
            0,
            strtab_off,
            strtab.len(),
            0,
            0,
            1,
            0,
        );
        // 7: .note.GNU-stack (non-executable stack marker)
        push_shdr(
            &mut out,
            sh_note_name,
            SHT_PROGBITS,
            0,
            shoff,
            0,
            0,
            0,
            1,
            0,
        );
        // 8: .shstrtab
        push_shdr(
            &mut out,
            sh_shstrtab_name,
            SHT_STRTAB,
            0,
            shstrtab_off,
            shstrtab.len(),
            0,
            0,
            1,
            0,
        );

        out
    }

    // =============================================================================
    // 3. COFF / PE64 (Windows x86-64 & Windows ARM64)
    // =============================================================================

    fn emit_coff64(arch: NativeArch, img: &ObjectImage) -> Vec<u8> {
        const IMAGE_FILE_MACHINE_AMD64: u16 = 0x8664;
        const IMAGE_FILE_MACHINE_ARM64: u16 = 0xAA64;

        const IMAGE_SCN_CNT_CODE: u32 = 0x0000_0020;
        const IMAGE_SCN_CNT_INITIALIZED_DATA: u32 = 0x0000_0040;
        const IMAGE_SCN_LNK_NRELOC_OVFL: u32 = 0x0100_0000;
        const IMAGE_SCN_ALIGN_8BYTES: u32 = 0x0040_0000;
        const IMAGE_SCN_ALIGN_16BYTES: u32 = 0x0050_0000;
        const IMAGE_SCN_MEM_EXECUTE: u32 = 0x2000_0000;
        const IMAGE_SCN_MEM_READ: u32 = 0x4000_0000;
        const IMAGE_SCN_MEM_WRITE: u32 = 0x8000_0000;

        const IMAGE_REL_AMD64_ADDR64: u16 = 0x0001;
        const IMAGE_REL_AMD64_REL32: u16 = 0x0004;
        const IMAGE_REL_ARM64_BRANCH26: u16 = 0x0003;
        const IMAGE_REL_ARM64_ADDR64: u16 = 0x000E;

        const IMAGE_SYM_CLASS_EXTERNAL: u8 = 2;
        const IMAGE_SYM_CLASS_STATIC: u8 = 3;

        let machine = match arch {
            NativeArch::X86_64 => IMAGE_FILE_MACHINE_AMD64,
            NativeArch::Aarch64 => IMAGE_FILE_MACHINE_ARM64,
        };

        let text_ovfl = img.text_relocs.len() >= 0xFFFF;
        let data_ovfl = img.data_relocs.len() >= 0xFFFF;
        let text_reloc_entries = img.text_relocs.len() + usize::from(text_ovfl);
        let data_reloc_entries = img.data_relocs.len() + usize::from(data_ovfl);

        let header_end = 20usize + 2 * 40usize; // 100
        let text_off = align_up(header_end, 16); // 112
        let text_reloff = if text_reloc_entries == 0 {
            0
        } else {
            text_off + img.text.len()
        };
        let after_text = text_off + img.text.len() + text_reloc_entries * 10;

        let data_off = align_up(after_text, 8);
        let data_reloff = if data_reloc_entries == 0 {
            0
        } else {
            data_off + img.data.len()
        };
        let symtab_off = data_off + img.data.len() + data_reloc_entries * 10;

        // Build COFF string table (4-byte LE size prefix + long names > 8 bytes).
        let mut strtab: Vec<u8> = vec![0u8; 4];
        let mut sym_names: Vec<[u8; 8]> = Vec::with_capacity(img.syms.len());
        for sym in &img.syms {
            let bytes = sym.name.as_bytes();
            let mut field = [0u8; 8];
            if bytes.len() <= 8 {
                field[..bytes.len()].copy_from_slice(bytes);
            } else {
                let off = strtab.len() as u32;
                field[4..8].copy_from_slice(&off.to_le_bytes());
                strtab.extend_from_slice(bytes);
                strtab.push(0);
            }
            sym_names.push(field);
        }
        let strtab_len = strtab.len() as u32;
        strtab[0..4].copy_from_slice(&strtab_len.to_le_bytes());

        let mut out = Vec::with_capacity(symtab_off + img.syms.len() * 18 + strtab.len());
        let push_u16 = |b: &mut Vec<u8>, v: u16| b.extend_from_slice(&v.to_le_bytes());
        let push_u32 = |b: &mut Vec<u8>, v: u32| b.extend_from_slice(&v.to_le_bytes());

        // COFF File Header (20 B)
        push_u16(&mut out, machine);
        push_u16(&mut out, 2); // NumberOfSections
        push_u32(&mut out, 0); // TimeDateStamp
        push_u32(&mut out, symtab_off as u32);
        push_u32(&mut out, img.syms.len() as u32);
        push_u16(&mut out, 0); // SizeOfOptionalHeader
        push_u16(&mut out, 0); // Characteristics

        // Section 1: .text (40 B)
        out.extend_from_slice(b".text\0\0\0");
        push_u32(&mut out, 0); // VirtualSize
        push_u32(&mut out, 0); // VirtualAddress
        push_u32(&mut out, img.text.len() as u32);
        push_u32(&mut out, text_off as u32);
        push_u32(&mut out, text_reloff as u32);
        push_u32(&mut out, 0); // PointerToLinenumbers
        push_u16(
            &mut out,
            if text_ovfl {
                0xFFFF
            } else {
                img.text_relocs.len() as u16
            },
        );
        push_u16(&mut out, 0); // NumberOfLinenumbers
        push_u32(
            &mut out,
            IMAGE_SCN_CNT_CODE
                | IMAGE_SCN_ALIGN_16BYTES
                | IMAGE_SCN_MEM_EXECUTE
                | IMAGE_SCN_MEM_READ
                | if text_ovfl {
                    IMAGE_SCN_LNK_NRELOC_OVFL
                } else {
                    0
                },
        );

        // Section 2: .data (40 B)
        out.extend_from_slice(b".data\0\0\0");
        push_u32(&mut out, 0);
        push_u32(&mut out, 0);
        push_u32(&mut out, img.data.len() as u32);
        push_u32(&mut out, data_off as u32);
        push_u32(&mut out, data_reloff as u32);
        push_u32(&mut out, 0);
        push_u16(
            &mut out,
            if data_ovfl {
                0xFFFF
            } else {
                img.data_relocs.len() as u16
            },
        );
        push_u16(&mut out, 0);
        push_u32(
            &mut out,
            IMAGE_SCN_CNT_INITIALIZED_DATA
                | IMAGE_SCN_ALIGN_8BYTES
                | IMAGE_SCN_MEM_READ
                | IMAGE_SCN_MEM_WRITE
                | if data_ovfl {
                    IMAGE_SCN_LNK_NRELOC_OVFL
                } else {
                    0
                },
        );

        // .text data + relocations
        out.resize(text_off, 0);
        out.extend_from_slice(&img.text);
        if text_ovfl {
            push_u32(&mut out, text_reloc_entries as u32);
            push_u32(&mut out, 0);
            push_u16(&mut out, 0);
        }
        let call_rtype = match arch {
            NativeArch::X86_64 => IMAGE_REL_AMD64_REL32,
            NativeArch::Aarch64 => IMAGE_REL_ARM64_BRANCH26,
        };
        for rel in &img.text_relocs {
            push_u32(&mut out, rel.offset);
            push_u32(&mut out, rel.sym_idx);
            push_u16(&mut out, call_rtype);
        }

        // .data data + relocations
        out.resize(data_off, 0);
        out.extend_from_slice(&img.data);
        if data_ovfl {
            push_u32(&mut out, data_reloc_entries as u32);
            push_u32(&mut out, 0);
            push_u16(&mut out, 0);
        }
        let ptr_rtype = match arch {
            NativeArch::X86_64 => IMAGE_REL_AMD64_ADDR64,
            NativeArch::Aarch64 => IMAGE_REL_ARM64_ADDR64,
        };
        for rel in &img.data_relocs {
            push_u32(&mut out, rel.offset);
            push_u32(&mut out, rel.sym_idx);
            push_u16(&mut out, ptr_rtype);
        }

        // COFF Symbol Table (18 B each)
        debug_assert_eq!(out.len(), symtab_off);
        for (sym, name_field) in img.syms.iter().zip(&sym_names) {
            let sec_num: i16 = match sym.section {
                SymSection::Text => 1,
                SymSection::Data => 2,
                SymSection::Undef => 0,
            };
            let sym_type: u16 = if sym.is_func { 0x0020 } else { 0x0000 };
            let storage_class = if sym.global {
                IMAGE_SYM_CLASS_EXTERNAL
            } else {
                IMAGE_SYM_CLASS_STATIC
            };
            out.extend_from_slice(name_field);
            push_u32(&mut out, sym.offset as u32);
            push_u16(&mut out, sec_num as u16);
            push_u16(&mut out, sym_type);
            out.push(storage_class);
            out.push(0); // NumberOfAuxSymbols
        }

        // COFF String Table
        out.extend_from_slice(&strtab);
        out
    }
} // mod emitter

#[cfg(test)]
mod tests {
    use super::*;

    fn dummy_module(arch: NativeArch) -> AotModuleInput {
        let (bytes, offset) = match arch {
            NativeArch::Aarch64 => (vec![0x00, 0x00, 0x00, 0x94, 0xC0, 0x03, 0x5F, 0xD6], 0),
            NativeArch::X86_64 => (vec![0xE8, 0x00, 0x00, 0x00, 0x00, 0xC3], 1),
        };
        AotModuleInput {
            hash: [0xAB; 32],
            code: RawNativeCode {
                bytes,
                relocs: vec![CodeReloc {
                    offset,
                    symbol: "entelechy_jit_sinf",
                }],
                entry_off: 0,
                entry_simd_off: None,
                init_off: None,
                merge_off: None,
                elided_checks: 0,
                const_match_tables: 0,
                simd_pass: "native.scalar",
                simd_loss: None,
                simd_reason: String::new(),
                simd_outgrown: false,
            },
        }
    }

    #[test]
    fn emits_valid_macho_elf_and_coff_headers() {
        for (triple, magic_off, expected_magic) in [
            ("aarch64-apple-ios", 0, &[0xCF, 0xFA, 0xED, 0xFE][..]),
            ("x86_64-apple-darwin", 0, &[0xCF, 0xFA, 0xED, 0xFE][..]),
            (
                "aarch64-unknown-linux-gnu",
                0,
                &[0x7F, b'E', b'L', b'F'][..],
            ),
            ("x86_64-unknown-linux-gnu", 0, &[0x7F, b'E', b'L', b'F'][..]),
            ("x86_64-pc-windows-msvc", 0, &[0x64, 0x86][..]),
            ("aarch64-pc-windows-msvc", 0, &[0x64, 0xAA][..]),
        ] {
            let target = parse_aot_target(Some(triple)).expect(triple);
            let bytes = emit_object_file(&target, &[dummy_module(target.arch)]).expect(triple);
            assert_eq!(
                &bytes[magic_off..magic_off + expected_magic.len()],
                expected_magic,
                "magic mismatch for {triple}"
            );
            assert!(
                bytes
                    .windows(AOT_REGISTRY_SYMBOL.len())
                    .any(|w| w == AOT_REGISTRY_SYMBOL.as_bytes()),
                "missing exported registry symbol in {triple}"
            );
            assert!(
                bytes
                    .windows("entelechy_jit_sinf".len())
                    .any(|w| w == b"entelechy_jit_sinf"),
                "missing external helper symbol in {triple}"
            );
        }
    }
}
