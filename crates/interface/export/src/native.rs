//! Native standalone application exports: macOS `.app` bundles, Windows `.exe`
//! and Linux `.bin` self-contained executables, iOS Xcode projects (`.ios`),
//! and Android NDK projects (`.android`).
//!
//! Desktop exports pair a precompiled `entelechy-runner` binary with a
//! [`Standalone`](entelechy_session::bundle::Standalone) envelope holding the
//! compiled scene [`Bundle`](entelechy_session::bundle::Bundle), so no Rust or C
//! toolchain runs at export time. Mobile exports emit clean Xcode / Android NDK
//! project directories over `entelechy.h` and `scene.bundle`.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use entelechy_session::bundle::{PointerMode, Standalone, pack_executable};

use crate::codesign;
use crate::page::{self, default_title, fill};

/// Options shared across native export targets.
#[derive(Clone, Debug, Default)]
pub struct Options<'a> {
    /// Prebuilt `entelechy-runner` binary for `.app`, `.exe`, or `.bin`.
    pub runner: Option<&'a Path>,
    /// Root directory holding `bridges/{ios,android}` and `entelechy.h`.
    pub bridge_root: Option<&'a Path>,
    /// Optional prebuilt `libentelechy_ffi.{a,so}` copied into `.ios` or `.android`.
    pub lib: Option<&'a Path>,
    /// Preferred runtime backend (`gpu`, `jit`, `cpu`, or `best`).
    pub backend: Option<&'a str>,
    /// Optional character whitelist for subsetting `font` nodes.
    pub chars: Option<&'a str>,
    /// Pointer capture mode on click or touch drag.
    pub pointer: PointerMode,
    /// Application display title (defaults to [`default_title`]).
    pub title: Option<&'a str>,
    /// Fixed initial logical window dimensions, when requested.
    pub window: Option<(u32, u32)>,
    /// Reverse-DNS bundle / package identifier (`run.entelechy.<slug>` by default).
    pub app_id: Option<&'a str>,
    /// Anonymize internal implementation symbols in the compiled [`Bundle`].
    pub strip_symbols: bool,
    /// Precompile scene Kernels ahead-of-time into a native object file
    /// (`lib/entelechy_aot.o` for `.ios`, or standalone `.o` output).
    pub aot: bool,
    /// Target triple for AOT object emission (e.g. `aarch64-apple-ios`;
    /// defaults to `aarch64-apple-ios` for `.ios` and the host triple for `.o`).
    pub aot_target: Option<&'a str>,
}

/// Kind of single-file packed desktop executable.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExeKind {
    /// Windows Portable Executable (`.exe`, `"MZ"` header).
    WindowsPe,
    /// Unix standalone binary (`.bin`, ELF or Mach-O header).
    UnixBin,
}

/// Summary of an exported desktop application (`.app`, `.exe`, or `.bin`).
pub struct MadeApp {
    pub modules: usize,
    pub inputs: usize,
    pub bundle_bytes: usize,
    pub runner_bytes: usize,
    pub total_bytes: usize,
    pub aot_kernels: usize,
    pub aot_simd_kernels: usize,
    pub aot_bytes: usize,
    pub aot_linked: bool,
    pub fonts: Vec<(String, usize, usize)>,
}

/// Summary of an exported mobile project directory (`.ios` or `.android`).
pub struct MadeMobile {
    pub modules: usize,
    pub inputs: usize,
    pub bundle_bytes: usize,
    pub lib_copied: bool,
    pub aot_kernels: usize,
    pub aot_simd_kernels: usize,
    pub aot_bytes: usize,
    pub fonts: Vec<(String, usize, usize)>,
}

/// Summary of an exported standalone ahead-of-time native object file (`.o`).
pub struct MadeAot {
    pub target: String,
    pub kernels: usize,
    pub simd_kernels: usize,
    pub scalar_kernels: usize,
    pub elided_checks: usize,
    pub const_match_tables: usize,
    pub bytes: usize,
}

fn validate_bundle_modules(bundle_bytes: &[u8]) -> Result<Vec<entelechy_ir::Validated>, String> {
    let bundle = if let Ok(verified) = entelechy_capsule::Capsule::verify(bundle_bytes) {
        verified.bundle
    } else {
        entelechy_session::bundle::Bundle::decode(bundle_bytes)?
    };
    let mut validated = Vec::with_capacity(bundle.modules.len());
    for module in bundle.modules {
        validated.push(entelechy_ir::validate(module).map_err(|e| e.to_string())?);
    }
    Ok(validated)
}

/// Compiles all Kernels in `scene` (`.esn`, `.bundle`, or `.entc`) ahead of
/// time into a single relocatable native object file (`.o`) exporting
/// `entelechy_aot_registry`.
pub fn aot_object(scene: &Path, out: &Path, opts: &Options<'_>) -> Result<MadeAot, String> {
    let compiled = page::load_or_compile_with_options(scene, opts.chars, opts.strip_symbols)?;
    let validated = validate_bundle_modules(&compiled.bundle)?;
    let refs: Vec<&entelechy_ir::Validated> = validated.iter().collect();
    let obj = entelechy_jit::aot::compile_object(&refs, opts.aot_target)?;
    if let Some(parent) = out.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
    }
    std::fs::write(out, &obj.bytes).map_err(|e| format!("{}: {e}", out.display()))?;
    Ok(MadeAot {
        target: obj.target,
        kernels: obj.kernels,
        simd_kernels: obj.simd_kernels,
        scalar_kernels: obj.scalar_kernels,
        elided_checks: obj.elided_checks,
        const_match_tables: obj.const_match_tables,
        bytes: obj.bytes.len(),
    })
}

fn chosen_title(scene: &Path, title: Option<&str>) -> String {
    title
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .unwrap_or_else(|| default_title(scene))
}

fn ascii_slug(text: &str, fallback: &str) -> String {
    let mut out = String::new();
    let mut prev_underscore = false;
    for ch in text.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            prev_underscore = false;
        } else if !out.is_empty() && !prev_underscore {
            out.push('_');
            prev_underscore = true;
        }
    }
    while out.ends_with('_') {
        out.pop();
    }
    if out.is_empty() {
        return fallback.to_owned();
    }
    if out.as_bytes()[0].is_ascii_digit() {
        out.insert_str(0, "app_");
    }
    out
}

fn executable_stem(out: &Path, fallback_title: &str) -> String {
    let raw = out
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or(fallback_title);
    let mut clean: String = raw
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_')
        .collect();
    if clean.is_empty() {
        clean = ascii_slug(fallback_title, "EntelechyApp");
    }
    clean
}

fn default_app_id(title: &str) -> String {
    format!("run.entelechy.{}", ascii_slug(title, "app"))
}

fn validate_app_id(id: &str) -> Result<String, String> {
    let trimmed = id.trim();
    let segments: Vec<&str> = trimmed.split('.').collect();
    if segments.len() < 2 {
        return Err(format!(
            "--app-id `{trimmed}` needs at least two dot-separated segments (e.g. run.entelechy.game)"
        ));
    }
    for seg in &segments {
        if seg.is_empty()
            || seg.as_bytes()[0].is_ascii_digit()
            || !seg.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
        {
            return Err(format!(
                "--app-id `{trimmed}` has invalid segment `{seg}` (use ASCII letters, digits and underscores, starting with a letter)"
            ));
        }
    }
    Ok(trimmed.to_owned())
}

fn escape_xml(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&apos;")
}

fn is_macho(bytes: &[u8]) -> bool {
    let Some(head) = bytes.get(..4) else {
        return false;
    };
    matches!(
        u32::from_be_bytes([head[0], head[1], head[2], head[3]]),
        0xFEED_FACF | 0xCFFA_EDFE | 0xFEED_FACE | 0xCEFA_EDFE | 0xCAFE_BABE
    )
}

fn is_pe(bytes: &[u8]) -> bool {
    bytes.starts_with(b"MZ")
}

fn is_elf(bytes: &[u8]) -> bool {
    bytes.starts_with(b"\x7fELF")
}

fn find_runner(explicit: Option<&Path>, bin_name: &str) -> Result<PathBuf, String> {
    if let Some(path) = explicit {
        if path.is_file() {
            return Ok(path.to_path_buf());
        }
        return Err(format!("{}: runner binary not found", path.display()));
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        let beside = dir.join(bin_name);
        if beside.is_file() {
            return Ok(beside);
        }
    }
    Err(format!(
        "cannot find `{bin_name}` beside `entelechy-export`; build it (`cargo build --release -p entelechy-player --bin entelechy-runner`) or pass `--runner <file>`"
    ))
}

#[cfg(unix)]
fn mark_executable(path: &Path) -> Result<(), String> {
    use std::os::unix::fs::PermissionsExt;
    let mut perms = std::fs::metadata(path)
        .map_err(|e| format!("{}: {e}", path.display()))?
        .permissions();
    perms.set_mode(0o755);
    std::fs::set_permissions(path, perms).map_err(|e| format!("{}: {e}", path.display()))
}

#[cfg(not(unix))]
fn mark_executable(_path: &Path) -> Result<(), String> {
    Ok(())
}

fn link_aot_shared_library(
    obj_bytes: &[u8],
    target: &str,
    out_lib: &Path,
) -> Result<Option<usize>, String> {
    let lower = target.to_ascii_lowercase();
    let mut cmd = std::process::Command::new("cc");
    if cfg!(target_os = "macos") {
        if !lower.contains("darwin") && !lower.contains("macos") {
            return Ok(None);
        }
        let arch = if lower.starts_with("aarch64") || lower.starts_with("arm64") {
            "arm64"
        } else if lower.starts_with("x86_64") {
            "x86_64"
        } else {
            return Ok(None);
        };
        cmd.args(["-shared", "-arch", arch, "-Wl,-undefined,dynamic_lookup"]);
    } else if cfg!(target_os = "linux") {
        if !lower.contains("linux") || lower.contains("android") {
            return Ok(None);
        }
        let host_matches = (cfg!(target_arch = "aarch64") && lower.starts_with("aarch64"))
            || (cfg!(target_arch = "x86_64") && lower.starts_with("x86_64"));
        if !host_matches {
            return Ok(None);
        }
        cmd.arg("-shared");
    } else {
        return Ok(None);
    }

    let parent = out_lib
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
    let tmp_obj = parent.join(format!(".entelechy_aot_link_{}.o", std::process::id()));
    std::fs::write(&tmp_obj, obj_bytes).map_err(|e| format!("{}: {e}", tmp_obj.display()))?;

    let status = cmd.arg(&tmp_obj).arg("-o").arg(out_lib).output();
    let _ = std::fs::remove_file(&tmp_obj);
    let output = match status {
        Ok(out) => out,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(err) => return Err(format!("cc link {}: {err}", out_lib.display())),
    };
    if !output.status.success() {
        return Err(format!(
            "cc link {}: {}",
            out_lib.display(),
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    let len = std::fs::metadata(out_lib)
        .map_err(|e| format!("{}: {e}", out_lib.display()))?
        .len() as usize;
    Ok(Some(len))
}

/// Exports `scene` as a macOS `.app` application bundle at `out`.
///
/// The Mach-O `entelechy-runner` binary is copied untouched into
/// `Contents/MacOS/` so its Apple Silicon linker signature remains valid, and
/// the compiled [`Standalone`] envelope is written to
/// `Contents/Resources/app.entapp`. When `opts.aot` is set, all scene Kernels
/// are precompiled into `Contents/Frameworks/libentelechy_aot.dylib` (on macOS
/// hosts) or `Contents/Resources/entelechy_aot.o` (when cross-exporting).
pub fn macos_app(scene: &Path, out: &Path, opts: &Options<'_>) -> Result<MadeApp, String> {
    let backend = match opts.backend {
        None | Some("best") => "best",
        Some(name @ ("gpu" | "jit" | "aot" | "cpu")) => name,
        Some(other) => {
            return Err(format!(
                "--backend for a .app is gpu, jit, aot, cpu or best, not `{other}`"
            ));
        }
    };
    let runner_path = find_runner(opts.runner, "entelechy-runner")?;
    let mut runner_bytes =
        std::fs::read(&runner_path).map_err(|e| format!("{}: {e}", runner_path.display()))?;
    if !is_macho(&runner_bytes) {
        return Err(format!(
            "{}: a macOS .app needs a Mach-O `entelechy-runner` binary",
            runner_path.display()
        ));
    }

    let title = chosen_title(scene, opts.title);
    let presigned_id = codesign::bundle_signing_id(&runner_bytes);
    let host_codesign = cfg!(target_os = "macos")
        && runner_bytes.len() >= 4096
        && Path::new("/usr/bin/codesign").is_file();
    let requested_id = match opts.app_id {
        Some(id) => Some(validate_app_id(id)?),
        None => None,
    };
    let use_presigned_seal = !opts.aot
        && match (&presigned_id, &requested_id) {
            (Some(pre), None) => {
                let _ = pre;
                true
            }
            (Some(pre), Some(req)) if pre == req => true,
            (Some(_), Some(_)) => !host_codesign,
            (None, _) => false,
        };
    let app_id = if use_presigned_seal {
        presigned_id.clone().expect("checked Some above")
    } else {
        requested_id.unwrap_or_else(|| default_app_id(&title))
    };
    let exe_name = executable_stem(out, &title);
    let compiled = page::load_or_compile_with_options(scene, opts.chars, opts.strip_symbols)?;
    let app = Standalone {
        title: title.clone(),
        backend: backend.to_owned(),
        pointer: opts.pointer,
        window: opts.window,
        bundle: compiled.bundle.clone(),
    };
    let app_bytes = app.encode();

    let aot_obj = if opts.aot {
        let validated = validate_bundle_modules(&compiled.bundle)?;
        let refs: Vec<&entelechy_ir::Validated> = validated.iter().collect();
        let target = opts
            .aot_target
            .or_else(|| (!cfg!(target_os = "macos")).then_some("aarch64-apple-darwin"));
        Some(entelechy_jit::aot::compile_object(&refs, target)?)
    } else {
        None
    };

    let contents = out.join("Contents");
    let macos_dir = contents.join("MacOS");
    let resources_dir = contents.join("Resources");
    std::fs::create_dir_all(&macos_dir).map_err(|e| format!("{}: {e}", macos_dir.display()))?;
    std::fs::create_dir_all(&resources_dir)
        .map_err(|e| format!("{}: {e}", resources_dir.display()))?;

    let plist = format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n\
<!DOCTYPE plist PUBLIC \"-//Apple//DTD PLIST 1.0//EN\" \"http://www.apple.com/DTDs/PropertyList-1.0.dtd\">\n\
<plist version=\"1.0\">\n\
<dict>\n\
    <key>CFBundleDevelopmentRegion</key>\n\
    <string>en</string>\n\
    <key>CFBundleDisplayName</key>\n\
    <string>{title_xml}</string>\n\
    <key>CFBundleExecutable</key>\n\
    <string>{exe_xml}</string>\n\
    <key>CFBundleIdentifier</key>\n\
    <string>{id_xml}</string>\n\
    <key>CFBundleInfoDictionaryVersion</key>\n\
    <string>6.0</string>\n\
    <key>CFBundleName</key>\n\
    <string>{title_xml}</string>\n\
    <key>CFBundlePackageType</key>\n\
    <string>APPL</string>\n\
    <key>CFBundleShortVersionString</key>\n\
    <string>0.1.0</string>\n\
    <key>CFBundleVersion</key>\n\
    <string>1</string>\n\
    <key>NSHighResolutionCapable</key>\n\
    <true/>\n\
</dict>\n\
</plist>\n",
        title_xml = escape_xml(&title),
        exe_xml = escape_xml(&exe_name),
        id_xml = escape_xml(&app_id),
    );
    let plist_path = contents.join("Info.plist");
    std::fs::write(&plist_path, plist.as_bytes())
        .map_err(|e| format!("{}: {e}", plist_path.display()))?;

    let res_out = resources_dir.join("app.entapp");
    std::fs::write(&res_out, &app_bytes).map_err(|e| format!("{}: {e}", res_out.display()))?;

    let (aot_kernels, aot_simd_kernels, aot_bytes, aot_linked) = if let Some(obj) = aot_obj {
        let dylib_path = contents.join("Frameworks").join("libentelechy_aot.dylib");
        if let Some(len) = link_aot_shared_library(&obj.bytes, &obj.target, &dylib_path)? {
            (obj.kernels, obj.simd_kernels, len, true)
        } else {
            let obj_path = resources_dir.join("entelechy_aot.o");
            std::fs::write(&obj_path, &obj.bytes)
                .map_err(|e| format!("{}: {e}", obj_path.display()))?;
            (obj.kernels, obj.simd_kernels, obj.bytes.len(), false)
        }
    } else {
        (0, 0, 0, false)
    };

    let mut sealed_in_rust = false;
    let mut cr_len = 0usize;
    if use_presigned_seal {
        let cr_bytes = codesign::code_resources_xml(&app_bytes);
        if codesign::seal_macho_bundle(&mut runner_bytes, plist.as_bytes(), &cr_bytes) {
            let sig_dir = contents.join("_CodeSignature");
            std::fs::create_dir_all(&sig_dir).map_err(|e| format!("{}: {e}", sig_dir.display()))?;
            let cr_path = sig_dir.join("CodeResources");
            cr_len = cr_bytes.len();
            std::fs::write(&cr_path, &cr_bytes)
                .map_err(|e| format!("{}: {e}", cr_path.display()))?;
            sealed_in_rust = true;
        }
    }

    let exe_out = macos_dir.join(&exe_name);
    std::fs::write(&exe_out, &runner_bytes).map_err(|e| format!("{}: {e}", exe_out.display()))?;
    mark_executable(&exe_out)?;

    #[cfg(target_os = "macos")]
    if !sealed_in_rust && host_codesign {
        let signed = std::process::Command::new("/usr/bin/codesign")
            .args(["--force", "--deep", "-i", &app_id, "-s", "-"])
            .arg(out)
            .output()
            .map_err(|e| format!("codesign {}: {e}", out.display()))?;
        if !signed.status.success() {
            return Err(format!(
                "codesign {}: {}",
                out.display(),
                String::from_utf8_lossy(&signed.stderr).trim()
            ));
        }
    }
    #[cfg(not(target_os = "macos"))]
    let _ = (sealed_in_rust, host_codesign);

    Ok(MadeApp {
        modules: compiled.modules,
        inputs: compiled.inputs,
        bundle_bytes: compiled.bundle.len(),
        runner_bytes: runner_bytes.len(),
        total_bytes: runner_bytes.len() + app_bytes.len() + plist.len() + cr_len + aot_bytes,
        aot_kernels,
        aot_simd_kernels,
        aot_bytes,
        aot_linked,
        fonts: compiled.fonts,
    })
}

/// Exports `scene` as a single-file desktop executable (`.exe` or `.bin`) with
/// the compiled [`Standalone`] envelope appended as a trailer.
///
/// When `opts.aot` is set, also emits a companion ahead-of-time native sidecar
/// beside `out` (`<stem>.aot.{dylib,so}` when linked for the host Unix target,
/// otherwise `<stem>.aot.o` / `<stem>.aot.obj`).
pub fn packed_executable(
    scene: &Path,
    out: &Path,
    kind: ExeKind,
    opts: &Options<'_>,
) -> Result<MadeApp, String> {
    let backend = match opts.backend {
        None | Some("best") => "best",
        Some(name @ ("gpu" | "jit" | "aot" | "cpu")) => name,
        Some(other) => {
            return Err(format!(
                "--backend for a standalone executable is gpu, jit, aot, cpu or best, not `{other}`"
            ));
        }
    };
    let default_bin = match kind {
        ExeKind::WindowsPe => "entelechy-runner.exe",
        ExeKind::UnixBin => "entelechy-runner",
    };
    let runner_path = find_runner(opts.runner, default_bin)?;
    let runner_bytes =
        std::fs::read(&runner_path).map_err(|e| format!("{}: {e}", runner_path.display()))?;
    match kind {
        ExeKind::WindowsPe => {
            if !is_pe(&runner_bytes) {
                return Err(format!(
                    "{}: a Windows .exe needs a PE `entelechy-runner.exe` binary (pass `--runner <path-to-entelechy-runner.exe>`)",
                    runner_path.display()
                ));
            }
        }
        ExeKind::UnixBin => {
            if !is_elf(&runner_bytes) && !is_macho(&runner_bytes) {
                return Err(format!(
                    "{}: expected an ELF or Mach-O `entelechy-runner` binary",
                    runner_path.display()
                ));
            }
        }
    }

    let title = chosen_title(scene, opts.title);
    let compiled = page::load_or_compile_with_options(scene, opts.chars, opts.strip_symbols)?;
    let app = Standalone {
        title: title.clone(),
        backend: backend.to_owned(),
        pointer: opts.pointer,
        window: opts.window,
        bundle: compiled.bundle.clone(),
    };
    let packed = pack_executable(&runner_bytes, &app);
    if let Some(parent) = out.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
    }
    std::fs::write(out, &packed).map_err(|e| format!("{}: {e}", out.display()))?;
    if kind == ExeKind::UnixBin {
        mark_executable(out)?;
    }

    let (aot_kernels, aot_simd_kernels, aot_bytes, aot_linked) = if opts.aot {
        let validated = validate_bundle_modules(&compiled.bundle)?;
        let refs: Vec<&entelechy_ir::Validated> = validated.iter().collect();
        let target = match kind {
            ExeKind::WindowsPe => opts.aot_target.or(Some("x86_64-pc-windows-msvc")),
            ExeKind::UnixBin => opts.aot_target,
        };
        let obj = entelechy_jit::aot::compile_object(&refs, target)?;
        let stem = executable_stem(out, &title);
        let dir = out
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        match kind {
            ExeKind::WindowsPe => {
                let obj_path = dir.join(format!("{stem}.aot.obj"));
                std::fs::write(&obj_path, &obj.bytes)
                    .map_err(|e| format!("{}: {e}", obj_path.display()))?;
                (obj.kernels, obj.simd_kernels, obj.bytes.len(), false)
            }
            ExeKind::UnixBin => {
                let ext = if obj.target.to_ascii_lowercase().contains("darwin")
                    || obj.target.to_ascii_lowercase().contains("macos")
                {
                    "dylib"
                } else {
                    "so"
                };
                let lib_path = dir.join(format!("{stem}.aot.{ext}"));
                if let Some(len) = link_aot_shared_library(&obj.bytes, &obj.target, &lib_path)? {
                    (obj.kernels, obj.simd_kernels, len, true)
                } else {
                    let obj_path = dir.join(format!("{stem}.aot.o"));
                    std::fs::write(&obj_path, &obj.bytes)
                        .map_err(|e| format!("{}: {e}", obj_path.display()))?;
                    (obj.kernels, obj.simd_kernels, obj.bytes.len(), false)
                }
            }
        }
    } else {
        (0, 0, 0, false)
    };

    Ok(MadeApp {
        modules: compiled.modules,
        inputs: compiled.inputs,
        bundle_bytes: compiled.bundle.len(),
        runner_bytes: runner_bytes.len(),
        total_bytes: packed.len() + aot_bytes,
        aot_kernels,
        aot_simd_kernels,
        aot_bytes,
        aot_linked,
        fonts: compiled.fonts,
    })
}

/// Exports `scene` (`.esn`, `.bundle`, or `.entc`) as a standalone `.entapp`
/// envelope (`Standalone::encode`) ready to pair with `entelechy-runner`.
pub fn standalone_envelope(
    scene: &Path,
    out: &Path,
    opts: &Options<'_>,
) -> Result<MadeApp, String> {
    let backend = match opts.backend {
        None | Some("best") => "best",
        Some(name @ ("gpu" | "jit" | "aot" | "cpu")) => name,
        Some(other) => {
            return Err(format!(
                "--backend for .entapp is gpu, jit, aot, cpu or best, not `{other}`"
            ));
        }
    };
    let title = chosen_title(scene, opts.title);
    let compiled = page::load_or_compile_with_options(scene, opts.chars, opts.strip_symbols)?;
    let app = Standalone {
        title,
        backend: backend.to_owned(),
        pointer: opts.pointer,
        window: opts.window,
        bundle: compiled.bundle.clone(),
    };
    let bytes = app.encode();
    if let Some(parent) = out.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
    }
    std::fs::write(out, &bytes).map_err(|e| format!("{}: {e}", out.display()))?;
    Ok(MadeApp {
        modules: compiled.modules,
        inputs: compiled.inputs,
        bundle_bytes: compiled.bundle.len(),
        runner_bytes: 0,
        total_bytes: bytes.len(),
        aot_kernels: 0,
        aot_simd_kernels: 0,
        aot_bytes: 0,
        aot_linked: false,
        fonts: compiled.fonts,
    })
}

fn find_header(root: &Path) -> Result<Vec<u8>, String> {
    for rel in [
        "crates/interface/ffi/include/entelechy.h",
        "include/entelechy.h",
    ] {
        let candidate = root.join(rel);
        if candidate.is_file() {
            return std::fs::read(&candidate).map_err(|e| format!("{}: {e}", candidate.display()));
        }
    }
    Err(format!(
        "cannot find `entelechy.h` under `{}` (looked in crates/interface/ffi/include/ and include/)",
        root.display()
    ))
}

fn read_template(bridge: &Path, rel: &str) -> Result<String, String> {
    let path = bridge.join(rel);
    std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))
}

fn write_filled(
    bridge: &Path,
    rel: &str,
    slots: &BTreeMap<&str, String>,
    dst: &Path,
) -> Result<(), String> {
    let tpl = read_template(bridge, rel)?;
    let text = fill(&tpl, bridge, slots)?;
    if let Some(parent) = dst.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
    }
    std::fs::write(dst, text.as_bytes()).map_err(|e| format!("{}: {e}", dst.display()))
}

/// Exports `scene` as an iOS Xcode project directory (`.ios`) over `bridges/ios`.
pub fn ios_project(scene: &Path, out: &Path, opts: &Options<'_>) -> Result<MadeMobile, String> {
    let backend = match opts.backend {
        None | Some("best") => "best",
        Some(name @ ("gpu" | "aot" | "cpu")) => name,
        Some("jit") => {
            return Err(
                "iOS forbids mapping executable pages for a runtime JIT; use gpu, aot, cpu or best"
                    .into(),
            );
        }
        Some(other) => {
            return Err(format!(
                "--backend for .ios is gpu, aot, cpu or best, not `{other}`"
            ));
        }
    };
    let root = opts.bridge_root.unwrap_or(Path::new("."));
    let bridge = root.join("bridges").join("ios");
    let header = find_header(root)?;

    let title = chosen_title(scene, opts.title);
    let app_id = match opts.app_id {
        Some(id) => validate_app_id(id)?,
        None => default_app_id(&title),
    };
    let exe_name = executable_stem(out, &title);
    let compiled = page::load_or_compile_with_options(scene, opts.chars, opts.strip_symbols)?;

    let aot_obj = if opts.aot {
        let validated = validate_bundle_modules(&compiled.bundle)?;
        let refs: Vec<&entelechy_ir::Validated> = validated.iter().collect();
        let target = opts.aot_target.unwrap_or("aarch64-apple-ios");
        Some(entelechy_jit::aot::compile_object(&refs, Some(target))?)
    } else {
        None
    };

    let mut slots = BTreeMap::new();
    slots.insert("title", escape_xml(&title));
    slots.insert("executable", exe_name.clone());
    slots.insert("bundle_id", app_id);
    slots.insert("backend", backend.to_owned());
    slots.insert("pointer", opts.pointer.as_str().to_owned());
    slots.insert(
        "aot_ldflags",
        if aot_obj.is_some() {
            "\n\t\t\t\t\t\"$(PROJECT_DIR)/lib/entelechy_aot.o\",".to_owned()
        } else {
            String::new()
        },
    );

    std::fs::create_dir_all(out).map_err(|e| format!("{}: {e}", out.display()))?;
    write_filled(&bridge, "Info.plist", &slots, &out.join("Info.plist"))?;
    write_filled(&bridge, "App.m", &slots, &out.join("App.m"))?;
    write_filled(&bridge, "README.md", &slots, &out.join("README.md"))?;
    write_filled(
        &bridge,
        "project.pbxproj",
        &slots,
        &out.join(format!("{exe_name}.xcodeproj"))
            .join("project.pbxproj"),
    )?;

    let h_dst = out.join("entelechy.h");
    std::fs::write(&h_dst, &header).map_err(|e| format!("{}: {e}", h_dst.display()))?;
    let b_dst = out.join("scene.bundle");
    std::fs::write(&b_dst, &compiled.bundle).map_err(|e| format!("{}: {e}", b_dst.display()))?;

    let lib_dir = out.join("lib");
    std::fs::create_dir_all(&lib_dir).map_err(|e| format!("{}: {e}", lib_dir.display()))?;
    let mut lib_copied = false;
    if let Some(lib_path) = opts.lib {
        let bytes = std::fs::read(lib_path).map_err(|e| format!("{}: {e}", lib_path.display()))?;
        let dst = lib_dir.join("libentelechy_ffi.a");
        std::fs::write(&dst, bytes).map_err(|e| format!("{}: {e}", dst.display()))?;
        lib_copied = true;
    }
    let (aot_kernels, aot_simd_kernels, aot_bytes) = if let Some(obj) = aot_obj {
        let dst = lib_dir.join("entelechy_aot.o");
        std::fs::write(&dst, &obj.bytes).map_err(|e| format!("{}: {e}", dst.display()))?;
        (obj.kernels, obj.simd_kernels, obj.bytes.len())
    } else {
        (0, 0, 0)
    };

    Ok(MadeMobile {
        modules: compiled.modules,
        inputs: compiled.inputs,
        bundle_bytes: compiled.bundle.len(),
        lib_copied,
        aot_kernels,
        aot_simd_kernels,
        aot_bytes,
        fonts: compiled.fonts,
    })
}

/// Exports `scene` as an Android NDK (`NativeActivity`) project directory
/// (`.android`) over `bridges/android`.
pub fn android_project(scene: &Path, out: &Path, opts: &Options<'_>) -> Result<MadeMobile, String> {
    let backend = match opts.backend {
        None | Some("best") => "best",
        Some(name @ ("gpu" | "jit" | "aot" | "cpu")) => name,
        Some(other) => {
            return Err(format!(
                "--backend for .android is gpu, jit, aot, cpu or best, not `{other}`"
            ));
        }
    };
    let root = opts.bridge_root.unwrap_or(Path::new("."));
    let bridge = root.join("bridges").join("android");
    let header = find_header(root)?;

    let title = chosen_title(scene, opts.title);
    let package_id = match opts.app_id {
        Some(id) => validate_app_id(id)?,
        None => default_app_id(&title),
    };
    let target_name = executable_stem(out, &title);
    let lib_name = ascii_slug(&target_name, "entelechy_app");
    let compiled = page::load_or_compile_with_options(scene, opts.chars, opts.strip_symbols)?;

    let aot_obj = if opts.aot {
        let validated = validate_bundle_modules(&compiled.bundle)?;
        let refs: Vec<&entelechy_ir::Validated> = validated.iter().collect();
        let target = opts.aot_target.unwrap_or("aarch64-linux-android");
        Some(entelechy_jit::aot::compile_object(&refs, Some(target))?)
    } else {
        None
    };

    let mut slots = BTreeMap::new();
    slots.insert("title", escape_xml(&title));
    slots.insert("target_name", target_name);
    slots.insert("package_id", package_id);
    slots.insert("lib_name", lib_name);
    slots.insert("backend", backend.to_owned());
    slots.insert("pointer", opts.pointer.as_str().to_owned());
    slots.insert(
        "aot_link",
        if aot_obj.is_some() {
            "\n    \"${CMAKE_CURRENT_SOURCE_DIR}/entelechy_aot.o\"".to_owned()
        } else {
            String::new()
        },
    );

    std::fs::create_dir_all(out).map_err(|e| format!("{}: {e}", out.display()))?;
    for rel in [
        "settings.gradle",
        "build.gradle",
        "app/build.gradle",
        "app/src/main/AndroidManifest.xml",
        "app/src/main/cpp/CMakeLists.txt",
        "app/src/main/cpp/main.c",
        "README.md",
    ] {
        write_filled(&bridge, rel, &slots, &out.join(rel))?;
    }

    let h_dst = out.join("app/src/main/cpp/entelechy.h");
    std::fs::write(&h_dst, &header).map_err(|e| format!("{}: {e}", h_dst.display()))?;
    let assets_dir = out.join("app/src/main/assets");
    std::fs::create_dir_all(&assets_dir).map_err(|e| format!("{}: {e}", assets_dir.display()))?;
    let b_dst = assets_dir.join("scene.bundle");
    std::fs::write(&b_dst, &compiled.bundle).map_err(|e| format!("{}: {e}", b_dst.display()))?;

    let mut lib_copied = false;
    if let Some(lib_path) = opts.lib {
        let bytes = std::fs::read(lib_path).map_err(|e| format!("{}: {e}", lib_path.display()))?;
        let jni_dir = out.join("app/src/main/jniLibs/arm64-v8a");
        std::fs::create_dir_all(&jni_dir).map_err(|e| format!("{}: {e}", jni_dir.display()))?;
        let dst = jni_dir.join("libentelechy_ffi.so");
        std::fs::write(&dst, bytes).map_err(|e| format!("{}: {e}", dst.display()))?;
        lib_copied = true;
    }

    let (aot_kernels, aot_simd_kernels, aot_bytes) = if let Some(obj) = aot_obj {
        let dst = out.join("app/src/main/cpp/entelechy_aot.o");
        std::fs::write(&dst, &obj.bytes).map_err(|e| format!("{}: {e}", dst.display()))?;
        (obj.kernels, obj.simd_kernels, obj.bytes.len())
    } else {
        (0, 0, 0)
    };

    Ok(MadeMobile {
        modules: compiled.modules,
        inputs: compiled.inputs,
        bundle_bytes: compiled.bundle.len(),
        lib_copied,
        aot_kernels,
        aot_simd_kernels,
        aot_bytes,
        fonts: compiled.fonts,
    })
}
