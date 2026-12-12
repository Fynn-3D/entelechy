//! Packages: a directory (or mounted single-file `.entpkg` archive) holding a
//! `package.esn` manifest, its Kernels, graph presets, and assets.
//!
//! `pack` produces a v2 compressed, content-addressed (`pkg_hash`), optionally
//! Post-Quantum signed `.entpkg` archive that can be mounted directly without
//! unpacking, cached into the local `entpkg://` CAS shelf, or unpacked back
//! into a directory. `unpack` verifies both v1 and v2 archives before writing.

use std::path::{Path, PathBuf};

use entelechy_session::capsule::transport::{
    FetchOutcome, PackageUri, fetch_package, pkg_cache_put,
};
use entelechy_session::capsule::{PackageArchive, PackageMeta, PackageTrust};
use entelechy_session::pq::PqKeyPair;
use entelechy_session::{
    collect_package_files, package_capabilities, package_manifest, parse_package_id,
};

/// Result of packing a package directory into a verified `.entpkg` v2 archive.
#[derive(Clone, Debug)]
pub struct PackReport {
    /// Number of files packed into the archive.
    pub files: usize,
    /// Encoded archive size in bytes.
    pub bytes: usize,
    /// Verified package identity, `pkg_hash`, capabilities, and optional PQ signature.
    pub trust: PackageTrust,
    /// Path in the local `by-hash` CAS when `--cache` was requested.
    pub cached_hash: Option<PathBuf>,
    /// Path in the local mounted `shelf` when `--cache` was requested.
    pub cached_shelf: Option<PathBuf>,
}

/// Writes a package directory as one compressed v2 `.entpkg` archive after
/// checking its manifest.
pub fn pack(dir: &Path, out: &Path) -> Result<usize, String> {
    pack_with_options(dir, out, None, false).map(|r| r.files)
}

/// Writes a package directory (or existing `.entpkg` archive) as one v2
/// compressed, content-addressed, optionally Post-Quantum signed `.entpkg`
/// archive, self-verifies it before writing, and optionally stores it in the
/// local `entpkg://` CAS and mounted shelf.
pub fn pack_with_options(
    dir: &Path,
    out: &Path,
    keypair: Option<&PqKeyPair>,
    store_in_cache: bool,
) -> Result<PackReport, String> {
    let store = entelechy_session::Disk::with_packages(entelechy_session::environment_packages());
    let declared = package_manifest(&store, &dir.join("package.esn"))?;
    let (name, edition) = parse_package_id(&declared.id.value);
    let capabilities = package_capabilities(&store, dir)?;
    let files = collect_package_files(&store, dir)?;
    let meta = PackageMeta {
        name,
        edition,
        language: declared.language,
        ir: declared.ir,
        capabilities,
    };
    let archive = PackageArchive::pack(meta, files, keypair)?;
    let encoded = archive.encode();
    // Self-verify before touching disk.
    let verified = PackageArchive::verify(&encoded)?;

    if let Some(parent) = out.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
    }
    std::fs::write(out, &encoded).map_err(|e| format!("{}: {e}", out.display()))?;

    let (cached_hash, cached_shelf) = if store_in_cache {
        let (h, s) = pkg_cache_put(&verified, &encoded)?;
        (Some(h), s)
    } else {
        (None, None)
    };

    Ok(PackReport {
        files: verified.files.len(),
        bytes: encoded.len(),
        trust: verified.trust,
        cached_hash,
        cached_shelf,
    })
}

/// Verifies and unpacks an `.entpkg` archive (local path, `entpkg://<hash>`, or
/// `http(s)://...`, v1 or v2) into a new directory and checks its manifest.
pub fn unpack(target: &str, dir: &Path) -> Result<usize, String> {
    let uri = PackageUri::parse(target)?;
    let bytes = match fetch_package(&uri)? {
        FetchOutcome::Ready(bytes) => bytes,
        FetchOutcome::PaymentRequired(challenge) => return Err(challenge.summary()),
    };
    let verified = PackageArchive::verify(&bytes).map_err(|e| format!("{target}: {e}"))?;
    if dir.exists() {
        return Err(format!(
            "{} exists; unpack into a new directory",
            dir.display()
        ));
    }
    std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    // A refused archive leaves nothing: the directory is this call's own.
    let unpacked = (|| {
        for (rel, data) in &verified.files {
            let dest = dir.join(rel);
            if let Some(parent) = dest.parent() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("{}: {e}", parent.display()))?;
            }
            std::fs::write(&dest, data).map_err(|e| format!("{}: {e}", dest.display()))?;
        }
        package_manifest(
            &entelechy_session::Disk::default(),
            &dir.join("package.esn"),
        )
    })();
    if let Err(error) = unpacked {
        let _ = std::fs::remove_dir_all(dir);
        return Err(error);
    }
    Ok(verified.files.len())
}

/// A package's id, needs, and counts of Kernel files, graph presets and
/// other files, once its manifest's Kernels compile and its presets read,
/// each checked as `entelechy check` checks it. Works identically on a
/// package directory and a mounted single-file `.entpkg` archive.
pub fn describe(dir: &Path) -> Result<String, String> {
    let store = entelechy_session::Disk::with_packages(entelechy_session::environment_packages());
    let declared = package_manifest(&store, &dir.join("package.esn"))?;
    let collected = collect_package_files(&store, dir)?;
    let files: Vec<PathBuf> = collected
        .iter()
        .map(|(rel, _)| PathBuf::from(rel))
        .collect();
    let kernels = files
        .iter()
        .filter(|f| f.extension().is_some_and(|e| e == "ent"))
        .count();
    let graphs = files
        .iter()
        .filter(|f| {
            f.extension().is_some_and(|e| e == "esn")
                && f.file_name().is_some_and(|n| n != "package.esn")
        })
        .count();
    let others = files.len().saturating_sub(kernels + graphs + 1);
    let checked = std::iter::once(dir.join("package.esn")).chain(
        files
            .iter()
            .filter(|f| {
                f.extension().is_some_and(|e| e == "esn")
                    && f.file_name().is_some_and(|n| n != "package.esn")
            })
            .map(|f| dir.join(f)),
    );
    let problems: Vec<String> = checked
        .flat_map(|path| entelechy_session::check_document(&store, &path, false).lines)
        .filter(|(problem, _)| *problem)
        .map(|(_, line)| line)
        .collect();
    if !problems.is_empty() {
        return Err(format!(
            "{}\n{} problem(s) found",
            problems.join("\n"),
            problems.len()
        ));
    }
    let summary = format!(
        "package {} (needs language {}, ir {}): {kernels} kernel file(s), {graphs} graph preset(s), {others} other file(s)",
        declared.id.value, declared.language, declared.ir
    );
    if let Some(trust) = entelechy_session::Store::package_trust(&store, dir) {
        let sig_note = match (&trust.author_fingerprint, trust.suite) {
            (Some(fp), Some(suite)) => format!("signed by {fp} ({})", suite.name()),
            _ => "unsigned".to_owned(),
        };
        return Ok(format!(
            "{summary}\n  pkg-hash: {} ({sig_note})",
            trust.pkg_hash_hex()
        ));
    }
    Ok(summary)
}
