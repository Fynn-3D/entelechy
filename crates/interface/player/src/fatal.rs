//! Graceful fatal error reporting for standalone native `entelechy-runner`
//! applications (and GUI launches where `windows_subsystem = "windows"` hides
//! `stderr`).
//!
//! When an interactive GUI launch fails (missing Vulkan/GPU driver, tampered
//! post-quantum `.entc` capsule, corrupt bundle, or unexpected panic), writes a
//! clean `<app>.error.log` next to the executable (falling back to the OS temp
//! directory if the application folder is read-only) and, when compiled with
//! the `dialogs` feature, presents a native OS error dialog via `rfd` with zero
//! `unsafe` code. Headless CLI/test invocations (`--frames <n>` or
//! `ENTELECHY_NO_DIALOG=1`) never block on a modal dialog.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

static REPORTING_FATAL: AtomicBool = AtomicBool::new(false);

/// Returns concise, actionable user guidance for common runtime startup errors.
pub fn guidance_for(message: &str) -> Option<&'static str> {
    let lower = message.to_ascii_lowercase();
    if lower.contains("gpu presenter unavailable")
        || lower.contains("vulkan")
        || lower.contains("no suitable graphics adapter")
        || lower.contains("failed to find an appropriate adapter")
        || lower.contains("surface")
    {
        return Some(
            "Hint: install or update your GPU Vulkan driver, or export this app with the `slim-windows-dx12` runner on DX12-only machines.",
        );
    }
    if lower.contains("invalid capsule")
        || lower.contains("signature")
        || lower.contains("capsule")
        || lower.contains("world_hash")
        || lower.contains("zero-trust sandbox")
    {
        return Some(
            "Hint: this signed .entc capsule failed post-quantum integrity or sandbox verification and was refused for your safety.",
        );
    }
    if lower.contains("no embedded application found") || lower.contains("invalid bundle") {
        return Some(
            "Hint: pass a .bundle or .entc file, or re-export a standalone app with `entelechy-export`.",
        );
    }
    None
}

/// Formats a structured, human-readable fatal diagnostic report.
pub fn format_error_report(title: &str, exe: Option<&Path>, message: &str) -> String {
    let mut out = String::with_capacity(256);
    out.push_str(title);
    out.push_str(" — fatal startup error\n");
    if let Some(path) = exe {
        out.push_str("executable: ");
        out.push_str(&path.display().to_string());
        out.push('\n');
    }
    out.push_str("platform: ");
    out.push_str(std::env::consts::OS);
    out.push('-');
    out.push_str(std::env::consts::ARCH);
    if let Ok(since) = SystemTime::now().duration_since(UNIX_EPOCH) {
        out.push_str("\ntimestamp_utc_s: ");
        out.push_str(&since.as_secs().to_string());
    }
    out.push_str("\n\n");
    out.push_str("error: ");
    out.push_str(message.trim());
    out.push('\n');
    if let Some(hint) = guidance_for(message) {
        out.push('\n');
        out.push_str(hint);
        out.push('\n');
    }
    out
}

/// Writes `<stem>.error.log` inside `dir` and returns the written path on success.
pub fn write_error_log_in(dir: &Path, stem: &str, report: &str) -> Option<PathBuf> {
    let clean: String = stem
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_')
        .collect();
    let base = if clean.is_empty() {
        "entelechy"
    } else {
        clean.as_str()
    };
    let path = dir.join(format!("{base}.error.log"));
    use entelechy_session::Store as _;
    entelechy_session::Disk::default()
        .write(&path, report.as_bytes())
        .ok()?;
    Some(path)
}

fn write_error_log(exe: Option<&Path>, title: &str, report: &str) -> Option<PathBuf> {
    let stem = exe
        .and_then(|p| p.file_stem())
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or(title);
    if let Some(parent) = exe.and_then(Path::parent)
        && let Some(written) = write_error_log_in(parent, stem, report)
    {
        return Some(written);
    }
    write_error_log_in(&std::env::temp_dir(), stem, report)
}

#[cfg(feature = "dialogs")]
fn can_show_native_dialog() -> bool {
    if std::env::var_os("ENTELECHY_NO_DIALOG").is_some() {
        return false;
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        std::env::var_os("DISPLAY").is_some() || std::env::var_os("WAYLAND_DISPLAY").is_some()
    }
    #[cfg(not(all(unix, not(target_os = "macos"))))]
    {
        true
    }
}

/// Reports a fatal error cleanly: always prints to `stderr`, and on interactive
/// GUI launches (`!headless`) writes `<app>.error.log` and shows a native OS
/// error dialog (unless `ENTELECHY_NO_DIALOG` is set or running headless on
/// Unix without a display server). Re-entrant panics are guarded safely.
pub fn report_fatal(title: &str, message: &str, headless: bool) -> Option<PathBuf> {
    eprintln!("error: {message}");
    if headless {
        return None;
    }
    if REPORTING_FATAL.swap(true, Ordering::SeqCst) {
        return None;
    }
    let exe = std::env::current_exe().ok();
    let report = format_error_report(title, exe.as_deref(), message);
    let log_path = write_error_log(exe.as_deref(), title, &report);

    #[cfg(feature = "dialogs")]
    if can_show_native_dialog() {
        let mut body = message.trim().to_owned();
        if let Some(hint) = guidance_for(message) {
            body.push_str("\n\n");
            body.push_str(hint);
        }
        if let Some(path) = &log_path {
            body.push_str("\n\nDetails saved to:\n");
            body.push_str(&path.display().to_string());
        }
        let title_owned = title.to_owned();
        let _ = std::panic::catch_unwind(move || {
            rfd::MessageDialog::new()
                .set_level(rfd::MessageLevel::Error)
                .set_title(&title_owned)
                .set_description(&body)
                .set_buttons(rfd::MessageButtons::Ok)
                .show();
        });
    }

    REPORTING_FATAL.store(false, Ordering::SeqCst);
    log_path
}

/// Installs a panic hook for interactive GUI runs so unexpected panics still
/// leave a readable `<app>.error.log` and display a native error dialog.
pub fn install_panic_hook(title: String, headless: bool) {
    if headless {
        return;
    }
    std::panic::set_hook(Box::new(move |info| {
        let payload = if let Some(s) = info.payload().downcast_ref::<&str>() {
            (*s).to_owned()
        } else if let Some(s) = info.payload().downcast_ref::<String>() {
            s.clone()
        } else {
            "unexpected internal panic".to_owned()
        };
        let msg = if let Some(loc) = info.location() {
            format!("internal panic at {}:{}: {payload}", loc.file(), loc.line())
        } else {
            format!("internal panic: {payload}")
        };
        let _ = report_fatal(&title, &msg, false);
    }));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guidance_classifies_gpu_capsule_and_bundle_errors() {
        assert!(
            guidance_for("GPU presenter unavailable (Vulkan adapter missing)")
                .is_some_and(|h| h.contains("Vulkan"))
        );
        assert!(
            guidance_for("invalid capsule: ML-DSA-65 signature mismatch")
                .is_some_and(|h| h.contains("post-quantum"))
        );
        assert!(
            guidance_for("no embedded application found in app.exe")
                .is_some_and(|h| h.contains("entelechy-export"))
        );
        assert!(guidance_for("unclassified custom message").is_none());
    }

    #[test]
    fn writes_error_log_and_skips_side_effects_in_headless_mode() {
        assert!(report_fatal("TestApp", "headless error", true).is_none());

        let dir = std::env::temp_dir().join(format!("entelechy-fatal-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("temp dir");

        let report = format_error_report(
            "Megacity",
            Some(Path::new("C:/Games/megacity.exe")),
            "GPU presenter unavailable (no Vulkan driver)",
        );
        let written = write_error_log_in(&dir, "megacity", &report).expect("log written");
        assert!(written.ends_with("megacity.error.log"));
        let text = std::fs::read_to_string(&written).expect("read log");
        assert!(text.contains("Megacity — fatal startup error"));
        assert!(text.contains("no Vulkan driver"));
        assert!(text.contains("slim-windows-dx12"));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
