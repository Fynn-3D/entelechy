//! Packs the repository's 20 official standard atom packages (`packages/*.entpkg`,
//! excluding `tests/` and `README.md`) into deterministic v2 `.entpkg` archives
//! inside `crates/interface/std-packages/archives/`, and verifies zero drift.

use std::fs;
use std::path::Path;

use entelechy_capsule::{PackageArchive, PackageMeta};
use entelechy_documents::package::{collect_package_files, package_capabilities, parse_package_id};
use entelechy_documents::sources::package_manifest;
use entelechy_documents::store::Disk;

/// Packs `pkg_dir` into a deterministic v2 `.entpkg` archive omitting test
/// suites and prose READMEs so `entelechy-std-packages` stays minimal.
fn pack_std_archive(packages_root: &Path, pkg_dir: &Path) -> Result<Vec<u8>, String> {
    let store = Disk::with_packages(vec![packages_root.to_path_buf()]);
    let declared = package_manifest(&store, &pkg_dir.join("package.esn"))?;
    let (name, edition) = parse_package_id(&declared.id.value);
    let capabilities = package_capabilities(&store, pkg_dir)?;
    let files: Vec<(String, Vec<u8>)> = collect_package_files(&store, pkg_dir)?
        .into_iter()
        .filter(|(rel, _)| {
            rel != "README.md" && !rel.starts_with("tests/") && !rel.contains("/tests/")
        })
        .collect();
    let meta = PackageMeta {
        name,
        edition,
        language: declared.language,
        ir: declared.ir,
        capabilities,
    };
    let archive = PackageArchive::pack(meta, files, None)?;
    let encoded = archive.encode();
    PackageArchive::verify(&encoded)?;
    Ok(encoded)
}

/// Lists sorted `<stem>.entpkg` directories directly under `packages_root`.
fn standard_package_dirs(
    packages_root: &Path,
) -> Result<Vec<(String, std::path::PathBuf)>, String> {
    let mut dirs = Vec::new();
    let entries =
        fs::read_dir(packages_root).map_err(|e| format!("{}: {e}", packages_root.display()))?;
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() && path.extension().is_some_and(|e| e == "entpkg") {
            let file_name = entry.file_name().to_string_lossy().into_owned();
            dirs.push((file_name, path));
        }
    }
    dirs.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(dirs)
}

/// Writes all 20 deterministic `.entpkg` v2 archives into
/// `crates/interface/std-packages/archives/`.
pub fn sync(repo_root: &Path) -> Result<String, String> {
    let packages_root = repo_root.join("packages");
    let out_dir = repo_root.join("crates/interface/std-packages/archives");
    fs::create_dir_all(&out_dir).map_err(|e| format!("{}: {e}", out_dir.display()))?;
    let dirs = standard_package_dirs(&packages_root)?;
    let expected_names: std::collections::BTreeSet<&str> =
        dirs.iter().map(|(name, _)| name.as_str()).collect();
    if let Ok(entries) = fs::read_dir(&out_dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().is_some_and(|e| e == "entpkg") {
                let name = entry.file_name().to_string_lossy().into_owned();
                if !expected_names.contains(name.as_str()) {
                    let _ = fs::remove_file(&path);
                }
            }
        }
    }
    let mut total_bytes = 0usize;
    for (file_name, pkg_dir) in &dirs {
        let encoded = pack_std_archive(&packages_root, pkg_dir)?;
        total_bytes += encoded.len();
        let dest = out_dir.join(file_name);
        fs::write(&dest, &encoded).map_err(|e| format!("{}: {e}", dest.display()))?;
    }
    Ok(format!(
        "synced {} standard package archives ({:.1} KiB total) to {}",
        dirs.len(),
        total_bytes as f64 / 1024.0,
        out_dir.display()
    ))
}

/// Verifies every archive in `crates/interface/std-packages/archives/` is
/// byte-for-byte identical to the freshly packed `packages/*.entpkg` source,
/// no stale archive lingers, and `crates/interface/std-packages/src/lib.rs`
/// embeds every standard package.
pub fn drift_faults(repo_root: &Path) -> Vec<String> {
    let packages_root = repo_root.join("packages");
    let out_dir = repo_root.join("crates/interface/std-packages/archives");
    let lib_rs = repo_root.join("crates/interface/std-packages/src/lib.rs");
    let lib_text = fs::read_to_string(&lib_rs).unwrap_or_default();
    let dirs = match standard_package_dirs(&packages_root) {
        Ok(d) => d,
        Err(e) => return vec![e],
    };
    let expected_names: std::collections::BTreeSet<&str> =
        dirs.iter().map(|(name, _)| name.as_str()).collect();
    let mut faults = Vec::new();
    for (file_name, pkg_dir) in &dirs {
        let expected = match pack_std_archive(&packages_root, pkg_dir) {
            Ok(bytes) => bytes,
            Err(e) => {
                faults.push(format!("{file_name}: failed to pack standard archive: {e}"));
                continue;
            }
        };
        let dest = out_dir.join(file_name);
        match fs::read(&dest) {
            Ok(actual) if actual == expected => {}
            Ok(_) => faults.push(format!(
                "{} is out of date with `packages/{file_name}`; run `cargo xtask sync-std-packages`",
                dest.display()
            )),
            Err(_) => faults.push(format!(
                "{} is missing; run `cargo xtask sync-std-packages`",
                dest.display()
            )),
        }
        let needle = format!("include_bytes!(\"../archives/{file_name}\")");
        if !lib_text.contains(&needle) {
            faults.push(format!(
                "{} does not embed `{file_name}` (`{needle}`)",
                lib_rs.display()
            ));
        }
    }
    if let Ok(entries) = fs::read_dir(&out_dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().is_some_and(|e| e == "entpkg") {
                let name = entry.file_name().to_string_lossy().into_owned();
                if !expected_names.contains(name.as_str()) {
                    faults.push(format!(
                        "{} has no matching `packages/{name}`; run `cargo xtask sync-std-packages`",
                        path.display()
                    ));
                }
            }
        }
    }
    faults
}
