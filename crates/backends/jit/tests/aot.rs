#![cfg(all(not(target_arch = "wasm32"), feature = "aot-compile"))]

#[cfg(target_os = "macos")]
use std::ffi::{CString, c_char, c_int, c_void};
#[cfg(target_os = "macos")]
use std::process::Command;

#[cfg(target_os = "macos")]
use entelechy_abi::{
    Capabilities, Capability, Context, Domain, FieldData, Host, Invocation, Scope,
};
#[cfg(target_os = "macos")]
use entelechy_cpu::CpuBackend;
use entelechy_ir::Validated;
use entelechy_jit::aot::compile_object;
#[cfg(target_os = "macos")]
use entelechy_jit::aot::{
    AOT_REGISTRY_SYMBOL, AotBackend, AotTable, register_aot_table, registered_aot_count,
};
#[cfg(target_os = "macos")]
use entelechy_rules::Backend;

fn compile(src: &str) -> Validated {
    entelechy_compiler::compile(src).unwrap_or_else(|e| panic!("compile failed: {e}"))
}

#[cfg(target_os = "macos")]
fn all_caps() -> Capabilities {
    Capability::ALL.into_iter().collect()
}

#[cfg(target_os = "macos")]
unsafe extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
}

#[cfg(target_os = "macos")]
fn link_and_load_aot_table(obj_bytes: &[u8], tag: &str) -> *const AotTable {
    let dir =
        std::env::temp_dir().join(format!("entelechy_aot_test_{}_{}", std::process::id(), tag));
    let _ = std::fs::create_dir_all(&dir);
    let obj_path = dir.join("kernels.o");
    let lib_path = dir.join("libkernels.dylib");
    std::fs::write(&obj_path, obj_bytes).expect("write .o");

    let mut cc = Command::new("cc");
    cc.arg("-shared")
        .args(["-undefined", "dynamic_lookup"])
        .arg(&obj_path)
        .arg("-o")
        .arg(&lib_path);
    let out = cc.output().expect("invoke system C linker `cc`");
    assert!(
        out.status.success(),
        "cc -shared failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );

    let c_path = CString::new(lib_path.to_str().expect("utf8 path")).expect("cstr");
    // RTLD_NOW = 2 on macOS.
    let handle = unsafe { dlopen(c_path.as_ptr(), 2) };
    assert!(!handle.is_null(), "dlopen failed: {}", unsafe {
        let e = dlerror();
        if e.is_null() {
            "unknown".to_owned()
        } else {
            std::ffi::CStr::from_ptr(e).to_string_lossy().into_owned()
        }
    });
    let sym = CString::new(AOT_REGISTRY_SYMBOL).expect("sym");
    let ptr = unsafe { dlsym(handle, sym.as_ptr()) };
    assert!(!ptr.is_null(), "dlsym({AOT_REGISTRY_SYMBOL}) returned null");
    let _ = std::fs::remove_dir_all(&dir);
    ptr as *const AotTable
}

#[cfg(target_os = "macos")]
fn run_both(
    aot: &AotBackend,
    module: &Validated,
    in_fields: &[FieldData],
    domain: Domain,
) -> (Vec<Vec<u32>>, Vec<Vec<u32>>) {
    let exec_on = |backend: &dyn Backend| -> Vec<Vec<u32>> {
        let mut host = Host::new(1 << 20);
        let handles: Vec<_> = in_fields
            .iter()
            .map(|f| host.adopt(f.clone()).expect("adopt"))
            .collect();
        let inv = Invocation {
            inputs: handles,
            params: vec![],
            context: Context::default(),
            domain,
        };
        let prep = backend.prepare(module).expect("prepare");
        let outs = {
            let mut scope = Scope::new(&mut host, all_caps());
            backend
                .execute(prep.as_ref(), module, &inv, &mut scope)
                .expect("execute")
        };
        outs.into_iter()
            .map(|h| host.data(h).unwrap().values().to_vec())
            .collect()
    };
    (exec_on(aot), exec_on(&CpuBackend))
}

#[test]
#[cfg(unix)]
fn aot_object_links_and_matches_cpu_across_all_modes_and_simd() {
    // 1. 4-wide SIMD Map kernel calling runtime math helpers (`sin`, `pow`).
    let simd_map = compile(
        "kernel test.aot_simd_map@1 {
            requires { field.read; field.write; }
            input src: Rows<Float>;
            output out: Rows<Vec4>;
            compute {
                let x = sample(src);
                let s = sin(x * 1.5);
                let c = cos(x * 0.75);
                let p = pow(abs(x) + 0.25, 1.3);
                return vec4(s, c, p, x * 2.0 + 0.5);
            }
        }",
    );

    // 2. Integer match LUT + proved-safe loop (emulator-style hot path).
    let match_lut = compile(
        "kernel test.aot_match_lut@1 {
            requires { field.read; field.write; }
            input ops: Rows<Int>;
            output out: Rows<Int>;
            compute {
                let op = sample(ops);
                let acc = loop 16 with v = op {
                    let k = (v + index()) & 7;
                    let delta = match k {
                        0 => 11,
                        1 => 23,
                        2 | 3 => 37,
                        4 => -5,
                        5 => 41,
                        6 => 53,
                        _ => 7,
                    };
                    (v + delta) & 0xFFFF
                };
                return acc;
            }
        }",
    );

    // 3. Scan with mutable memory (`put`) + `init`.
    let scan_mem = compile(
        "kernel test.aot_scan_mem@1 {
            requires { field.read; field.write; }
            input steps: Rows<Int>;
            memory ram: Rows<Int>;
            output state: Rows<Int>;
            scan over steps with acc = 1 {
                let s = at(steps, index());
                let prev = at(ram, s & 7);
                let next = (acc + prev + s) & 0xFFF;
                put(ram, (index() + 1) & 7, next);
                return next;
            }
        }",
    );

    // 4. Reduce with `merge`.
    let reduce_sum = compile(
        "kernel test.aot_reduce@1 {
            requires { field.read; field.write; }
            input xs: Rows<Float>;
            output total: Rows<Float>;
            compute over xs { return sample(xs) * 2.0; }
            merge(a, b) { return a + b; }
        }",
    );

    // 5. Scatter with `emit`.
    let scatter_emit = compile(
        "kernel test.aot_scatter@1 {
            requires { field.read; field.write; }
            input xs: Rows<Int>;
            input slots: Rows<Int>;
            output out: Rows<Int>;
            struct Pair { at: Int; value: Int; }
            scatter over xs into slots with sum {
                let v = sample(xs);
                emit(Pair { at: v & 3, value: 10 });
                return Pair { at: (v + 1) & 3, value: v + 1 };
            }
        }",
    );

    // 6. Group mode with lane exchange.
    let group_ex = compile(
        "kernel test.aot_group@1 {
            requires { field.read; field.write; }
            input xs: Rows<Int>;
            output out: Rows<Int>;
            group 4 {
                let v = sample(xs);
                let partner = exchange(v, 3 - lane());
                return v * 10 + partner;
            }
        }",
    );

    // Dynamic fallback kernel (NOT compiled into the AOT object).
    let dynamic_fallback = compile(
        "kernel test.aot_dynamic_only@1 {
            requires { field.read; field.write; }
            input xs: Rows<Int>;
            output out: Rows<Int>;
            compute { return sample(xs) * 3 + 7; }
        }",
    );

    let aot_mods = [
        &simd_map,
        &match_lut,
        &scan_mem,
        &reduce_sum,
        &scatter_emit,
        &group_ex,
    ];
    let obj = compile_object(&aot_mods, None).expect("compile host AOT object");
    assert_eq!(obj.kernels, 6);
    assert!(
        obj.simd_kernels >= 1,
        "expected at least 1 4-wide SIMD kernel in AOT object, got {obj:?}"
    );
    assert!(
        obj.elided_checks > 0,
        "expected proof elisions in AOT object"
    );
    assert!(
        obj.const_match_tables >= 1,
        "expected constant match LUT in AOT object"
    );

    // Live dynamic-link execution requires the host test binary to export its
    // `#[no_mangle]` helper symbols (`ld64` does this by default on macOS).
    #[cfg(not(target_os = "macos"))]
    let _ = (&dynamic_fallback, &obj);

    #[cfg(target_os = "macos")]
    {
        // Link real `.o` into a native shared library and register `entelechy_aot_registry`.
        let table_ptr = link_and_load_aot_table(&obj.bytes, "all_modes");
        let registered = unsafe { register_aot_table(table_ptr) }.expect("register AOT table");
        assert_eq!(registered, 6);
        assert!(registered_aot_count() >= 6);

        let aot = AotBackend::new(Some(Box::new(CpuBackend)));

        // Execute all 6 AOT kernels + 1 dynamic fallback kernel and assert 100% bit parity.
        let f_schema = simd_map.manifest.inputs[0].ty.schema.clone();
        let f_words: Vec<u32> = (0..64)
            .map(|i| ((i as f32) * 0.125 - 3.0).to_bits())
            .collect();
        let f_field = FieldData::from_storage(f_schema, Domain::Rows(64), f_words).unwrap();
        let (a, c) = run_both(
            &aot,
            &simd_map,
            std::slice::from_ref(&f_field),
            Domain::Rows(64),
        );
        assert_eq!(a, c, "AOT 4-wide SIMD map must be bit-identical to CPU");

        let i_schema = match_lut.manifest.inputs[0].ty.schema.clone();
        let i_words: Vec<u32> = (0..64).map(|i| (i * 13 + 5) as u32).collect();
        let i_field = FieldData::from_storage(i_schema.clone(), Domain::Rows(64), i_words).unwrap();
        let (a, c) = run_both(
            &aot,
            &match_lut,
            std::slice::from_ref(&i_field),
            Domain::Rows(64),
        );
        assert_eq!(a, c, "AOT match LUT kernel must be bit-identical to CPU");

        let ram_field = FieldData::from_storage(
            i_schema.clone(),
            Domain::Rows(8),
            vec![1, 2, 3, 4, 5, 6, 7, 8],
        )
        .unwrap();
        let (a, c) = run_both(
            &aot,
            &scan_mem,
            &[i_field.clone(), ram_field],
            Domain::Rows(64),
        );
        assert_eq!(a, c, "AOT scan + put memory must be bit-identical to CPU");

        let (a, c) = run_both(&aot, &reduce_sum, &[f_field], Domain::Rows(1));
        assert_eq!(a, c, "AOT reduce + merge must be bit-identical to CPU");

        let slots = FieldData::from_storage(i_schema, Domain::Rows(4), vec![0; 4]).unwrap();
        let (a, c) = run_both(
            &aot,
            &scatter_emit,
            &[i_field.clone(), slots],
            Domain::Rows(64),
        );
        assert_eq!(a, c, "AOT scatter + emit must be bit-identical to CPU");

        let (a, c) = run_both(
            &aot,
            &group_ex,
            std::slice::from_ref(&i_field),
            Domain::Rows(64),
        );
        assert_eq!(a, c, "AOT group exchange must be bit-identical to CPU");

        // Verify dynamic fallback kernel transparently executes via CpuBackend.
        let (a, c) = run_both(&aot, &dynamic_fallback, &[i_field], Domain::Rows(64));
        assert_eq!(a, c, "AOT fallback kernel must match CPU");

        // Verify compile notes accurately report SIMD, scalar, and fallback paths.
        let notes = aot.compile_notes();
        assert!(
            notes
                .iter()
                .any(|n| n.kernel == "test.aot_simd_map@1" && n.path == "aot.simd_4wide"),
            "expected aot.simd_4wide note: {notes:?}"
        );
        assert!(
            notes
                .iter()
                .any(|n| n.kernel == "test.aot_scan_mem@1" && n.path == "aot.scalar"),
            "expected aot.scalar note: {notes:?}"
        );
        assert!(
            notes
                .iter()
                .any(|n| n.kernel == "test.aot_dynamic_only@1" && n.path == "aot.fallback"),
            "expected aot.fallback note: {notes:?}"
        );
    }
}

#[test]
fn aot_cross_compiles_valid_macho_elf_and_coff_objects() {
    let simd_kernel = compile(
        "kernel test.cross_simd@1 {
            requires { field.read; field.write; }
            input src: Rows<Float>;
            output out: Rows<Vec2>;
            compute {
                let x = sample(src);
                return vec2(sin(x) * 2.5 + 1.0, cos(x));
            }
        }",
    );
    let scan_kernel = compile(
        "kernel test.cross_scan@1 {
            requires { field.read; field.write; }
            input xs: Rows<Int>;
            output out: Rows<Int>;
            scan over xs with acc = 0 {
                return acc + at(xs, index());
            }
        }",
    );
    let mods = [&simd_kernel, &scan_kernel];

    // 1. ARM64 iOS Mach-O (`MH_MAGIC_64` + `CPU_TYPE_ARM64`).
    let ios = compile_object(&mods, Some("aarch64-apple-ios"))
        .expect("cross-compile aarch64-apple-ios Mach-O object");
    assert_eq!(ios.kernels, 2);
    assert_eq!(ios.simd_kernels, 1);
    assert_eq!(&ios.bytes[0..4], &0xfeed_facfu32.to_le_bytes());
    assert_eq!(&ios.bytes[4..8], &0x0100_000cu32.to_le_bytes());

    // 2. x86-64 macOS Mach-O (`MH_MAGIC_64` + `CPU_TYPE_X86_64`).
    let x64_mac = compile_object(&mods, Some("x86_64-apple-darwin"))
        .expect("cross-compile x86_64-apple-darwin Mach-O object");
    assert_eq!(x64_mac.kernels, 2);
    assert_eq!(x64_mac.simd_kernels, 1);
    assert_eq!(&x64_mac.bytes[0..4], &0xfeed_facfu32.to_le_bytes());
    assert_eq!(&x64_mac.bytes[4..8], &0x0100_0007u32.to_le_bytes());

    // 3. AArch64 Linux ELF64 (`\x7fELF`, `ET_REL=1`, `EM_AARCH64=183`).
    let arm_elf = compile_object(&mods, Some("aarch64-unknown-linux-gnu"))
        .expect("cross-compile aarch64-unknown-linux-gnu ELF64 object");
    assert_eq!(arm_elf.kernels, 2);
    assert_eq!(arm_elf.simd_kernels, 1);
    assert_eq!(&arm_elf.bytes[0..4], b"\x7fELF");
    assert_eq!(&arm_elf.bytes[16..18], &1u16.to_le_bytes());
    assert_eq!(&arm_elf.bytes[18..20], &183u16.to_le_bytes());

    // 4. x86-64 Linux ELF64 (`\x7fELF`, `ET_REL=1`, `EM_X86_64=62`).
    let x64_elf = compile_object(&mods, Some("x86_64-unknown-linux-gnu"))
        .expect("cross-compile x86_64-unknown-linux-gnu ELF64 object");
    assert_eq!(x64_elf.kernels, 2);
    assert_eq!(x64_elf.simd_kernels, 1);
    assert_eq!(&x64_elf.bytes[0..4], b"\x7fELF");
    assert_eq!(&x64_elf.bytes[16..18], &1u16.to_le_bytes());
    assert_eq!(&x64_elf.bytes[18..20], &62u16.to_le_bytes());

    // 5. x86-64 Windows COFF (`IMAGE_FILE_MACHINE_AMD64=0x8664`, Win64 ABI).
    let x64_coff = compile_object(&mods, Some("x86_64-pc-windows-msvc"))
        .expect("cross-compile x86_64-pc-windows-msvc COFF object");
    assert_eq!(x64_coff.kernels, 2);
    assert_eq!(x64_coff.simd_kernels, 1);
    assert_eq!(&x64_coff.bytes[0..2], &0x8664u16.to_le_bytes());

    // 6. ARM64 Windows COFF (`IMAGE_FILE_MACHINE_ARM64=0xAA64`).
    let arm_coff = compile_object(&mods, Some("aarch64-pc-windows-msvc"))
        .expect("cross-compile aarch64-pc-windows-msvc COFF object");
    assert_eq!(arm_coff.kernels, 2);
    assert_eq!(arm_coff.simd_kernels, 1);
    assert_eq!(&arm_coff.bytes[0..2], &0xAA64u16.to_le_bytes());
}
