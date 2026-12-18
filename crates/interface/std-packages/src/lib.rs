//! Built-in standard atom packages (`.entpkg` v2 archives) bundled inside
//! native `entelechy` and `entelechy-player` builds so `cargo install` works
//! out of the box with zero `ENTELECHY_PACKAGES` configuration.
//!
//! Each embedded archive is a deterministic, zlib-compressed, content-addressed
//! `.entpkg` v2 archive packed from the repository's `packages/*.entpkg`
//! (excluding `tests/` and `README.md`) and kept in lockstep by
//! `cargo xtask sync-std-packages` and `cargo xtask packages`.
//!
//! Archives are materialized once into a version- and content-tagged cache
//! directory (`<cache_root>/std-<version>-<tag>/`) and mounted transparently
//! read-only by `entelechy_documents::store::Disk`.

use std::fs;
use std::path::{Path, PathBuf};

/// The 20 official standard atom packages in sorted order: `(file_name, archive_bytes)`.
pub const ARCHIVES: &[(&str, &[u8])] = &[
    (
        "animation.entpkg",
        include_bytes!("../archives/animation.entpkg"),
    ),
    ("audio.entpkg", include_bytes!("../archives/audio.entpkg")),
    (
        "controls.entpkg",
        include_bytes!("../archives/controls.entpkg"),
    ),
    (
        "geometry.entpkg",
        include_bytes!("../archives/geometry.entpkg"),
    ),
    ("image.entpkg", include_bytes!("../archives/image.entpkg")),
    ("mesh.entpkg", include_bytes!("../archives/mesh.entpkg")),
    ("music.entpkg", include_bytes!("../archives/music.entpkg")),
    (
        "navigation.entpkg",
        include_bytes!("../archives/navigation.entpkg"),
    ),
    ("neural.entpkg", include_bytes!("../archives/neural.entpkg")),
    (
        "parallel.entpkg",
        include_bytes!("../archives/parallel.entpkg"),
    ),
    (
        "physics.entpkg",
        include_bytes!("../archives/physics.entpkg"),
    ),
    ("random.entpkg", include_bytes!("../archives/random.entpkg")),
    ("raster.entpkg", include_bytes!("../archives/raster.entpkg")),
    ("signal.entpkg", include_bytes!("../archives/signal.entpkg")),
    (
        "terrain.entpkg",
        include_bytes!("../archives/terrain.entpkg"),
    ),
    ("text.entpkg", include_bytes!("../archives/text.entpkg")),
    (
        "texture.entpkg",
        include_bytes!("../archives/texture.entpkg"),
    ),
    ("ui.entpkg", include_bytes!("../archives/ui.entpkg")),
    ("vector.entpkg", include_bytes!("../archives/vector.entpkg")),
    ("voxel.entpkg", include_bytes!("../archives/voxel.entpkg")),
];

/// Deterministic 16-character lowercase hex digest covering the crate version
/// and every embedded archive's name and byte payload.
pub fn content_tag() -> String {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    let feed = |h: &mut u64, bytes: &[u8]| {
        for &b in bytes {
            *h ^= u64::from(b);
            *h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    feed(&mut hash, env!("CARGO_PKG_VERSION").as_bytes());
    feed(&mut hash, &[0]);
    for &(name, bytes) in ARCHIVES {
        feed(&mut hash, name.as_bytes());
        feed(&mut hash, &[0]);
        feed(&mut hash, &(bytes.len() as u64).to_le_bytes());
        feed(&mut hash, bytes);
    }
    format!("{hash:016x}")
}

/// Directory name under a package cache root holding this build's standard
/// atom packages (`std-<version>-<tag>`).
pub fn shelf_dir_name() -> String {
    format!("std-{}-{}", env!("CARGO_PKG_VERSION"), content_tag())
}

/// Ensures every embedded standard atom package `.entpkg` archive is
/// materialized under `<cache_root>/std-<version>-<tag>/` and returns that
/// directory path for `ENTELECHY_PACKAGES`-compatible lookup.
///
/// Fast path after first run is a single `stat()` on `.ready`. Concurrent first
/// runs write through PID-scoped temporary files and atomic renames. Returns
/// `None` if `cache_root` is unwritable.
pub fn ensure_shelf(cache_root: &Path) -> Option<PathBuf> {
    let dir = cache_root.join(shelf_dir_name());
    let marker = dir.join(".ready");
    if marker.is_file() {
        return Some(dir);
    }
    fs::create_dir_all(&dir).ok()?;
    let pid = std::process::id();
    for &(name, bytes) in ARCHIVES {
        let dest = dir.join(name);
        if dest.is_file() && fs::metadata(&dest).is_ok_and(|m| m.len() == bytes.len() as u64) {
            continue;
        }
        let tmp = dir.join(format!(".{name}.{pid}.tmp"));
        if fs::write(&tmp, bytes).is_err() {
            let _ = fs::remove_file(&tmp);
            return None;
        }
        if fs::rename(&tmp, &dest).is_err() {
            let _ = fs::remove_file(&tmp);
            if !dest.is_file() {
                return None;
            }
        }
    }
    let tmp_marker = dir.join(format!(".ready.{pid}.tmp"));
    let _ = fs::write(&tmp_marker, env!("CARGO_PKG_VERSION").as_bytes());
    let _ = fs::rename(&tmp_marker, &marker);
    Some(dir)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embeds_all_twenty_standard_atom_packages() {
        assert_eq!(ARCHIVES.len(), 20);
        for &(name, bytes) in ARCHIVES {
            assert!(name.ends_with(".entpkg"), "{name}");
            assert!(
                bytes.starts_with(b"ENTELECHYPKG\n"),
                "{name} must be a valid .entpkg archive"
            );
        }
    }

    #[test]
    fn ensure_shelf_materializes_idempotently() {
        let root = std::env::temp_dir().join(format!(
            "entelechy-std-packages-test-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        let first = ensure_shelf(&root).expect("materialize std shelf");
        assert!(first.join(".ready").is_file());
        for &(name, bytes) in ARCHIVES {
            let written = fs::read(first.join(name)).expect("read archive");
            assert_eq!(written.len(), bytes.len(), "{name}");
        }
        let second = ensure_shelf(&root).expect("fast-path std shelf");
        assert_eq!(first, second);
        let _ = fs::remove_dir_all(&root);
    }
}
