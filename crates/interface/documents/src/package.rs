//! What a package is to the session that reads it: the parts of a
//! package directory and how a scene reaches one by name, each kept by
//! the code that reads it: the manifest and the Kernels by the sources,
//! the presets by the scene's lowering, the directories a name is looked
//! for in by the session's options. `help`'s `packages` section
//! answers this table; `tests/package.rs` holds a package to it.

use std::collections::BTreeSet;
use std::path::Path;

use entelechy_capsule::{PackageLineage, compute_package_hash};

use crate::sources::{package_files, package_manifest};
use crate::store::{Kind, Store};

/// Splits a declared package identifier (`name@edition`) into `(name, edition)`.
pub fn parse_package_id(id: &str) -> (String, u32) {
    match id.split_once('@') {
        Some((name, ver)) => (name.to_owned(), ver.parse::<u32>().unwrap_or(1)),
        None => (id.to_owned(), 1),
    }
}

/// Normalizes CRLF line endings to canonical LF for UTF-8 text package files
/// so `.entpkg` archives and `pkg_hash` values are byte-for-byte identical
/// across Windows (`core.autocrlf=true`), macOS, and Linux checkouts.
fn canonical_package_bytes(rel: &str, bytes: Vec<u8>) -> Vec<u8> {
    let is_text = Path::new(rel)
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| {
            matches!(
                ext.to_ascii_lowercase().as_str(),
                "ent" | "esn" | "csv" | "json" | "md" | "txt" | "replay" | "toml"
            )
        });
    if !is_text || !bytes.windows(2).any(|w| w == b"\r\n") {
        return bytes;
    }
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if i + 1 < bytes.len() && bytes[i] == b'\r' && bytes[i + 1] == b'\n' {
            out.push(b'\n');
            i += 2;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    out
}

/// Collects every non-hidden file under a package root `dir` through `store`
/// as sorted `(relative_forward_path, bytes)` pairs.
pub fn collect_package_files(
    store: &dyn Store,
    dir: &Path,
) -> Result<Vec<(String, Vec<u8>)>, String> {
    fn walk(
        store: &dyn Store,
        root: &Path,
        dir: &Path,
        out: &mut Vec<(String, Vec<u8>)>,
    ) -> Result<(), String> {
        let mut entries = store
            .list(dir)
            .map_err(|e| format!("{}: {e}", dir.display()))?;
        entries.sort();
        for path in entries {
            if path
                .file_name()
                .is_some_and(|n| n.to_string_lossy().starts_with('.'))
            {
                continue;
            }
            match store.kind(&path) {
                Some(Kind::Dir) => walk(store, root, &path, out)?,
                Some(Kind::File) => {
                    let rel = path
                        .strip_prefix(root)
                        .unwrap_or(&path)
                        .to_string_lossy()
                        .replace('\\', "/");
                    let bytes = store
                        .read(&path)
                        .map_err(|e| format!("{}: {e}", path.display()))?;
                    let bytes = canonical_package_bytes(&rel, bytes);
                    out.push((rel, bytes));
                }
                None => {}
            }
        }
        Ok(())
    }
    let mut out = Vec::new();
    walk(store, dir, dir, &mut out)?;
    out.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(out)
}

/// Collects the sorted unique union of ABI capability strings declared across
/// every Kernel exported by the package at `dir`.
pub fn package_capabilities(store: &dyn Store, dir: &Path) -> Result<Vec<String>, String> {
    let files = package_files(store, dir)?;
    let mut caps = BTreeSet::new();
    for file in files {
        let Ok(doc) = store.document(&file) else {
            continue;
        };
        for kernel in &doc.kernels {
            for req in &kernel.requires {
                let name = req.value.trim();
                if !name.is_empty() {
                    caps.insert(name.to_owned());
                }
            }
        }
    }
    Ok(caps.into_iter().collect())
}

/// Computes the cryptographic [`PackageLineage`] record for the package at
/// `dir` (whether mounted from a PQ-signed single-file `.entpkg` archive or
/// loaded from a plain directory on disk).
pub fn package_lineage(store: &dyn Store, dir: &Path) -> Result<PackageLineage, String> {
    let manifest = dir.join("package.esn");
    let declared = package_manifest(store, &manifest)?;
    let (name, edition) = parse_package_id(&declared.id.value);

    if let Some(trust) = store.package_trust(dir) {
        return Ok(PackageLineage {
            name: if trust.name.is_empty() {
                name
            } else {
                trust.name
            },
            edition: if trust.edition == 0 {
                edition
            } else {
                trust.edition
            },
            pkg_hash: trust.pkg_hash,
            author_suite: trust.suite,
            author_pubkey: trust.author_pubkey,
        });
    }

    let files = collect_package_files(store, dir)?;
    let pkg_hash = compute_package_hash(&files)?;
    Ok(PackageLineage {
        name,
        edition,
        pkg_hash,
        author_suite: None,
        author_pubkey: None,
    })
}

/// One part of a package, as the session reads it.
pub struct Part {
    /// Its name.
    pub name: &'static str,
    /// How it is written or where it lies.
    pub shape: &'static str,
    /// What the session makes of it, one or two sentences.
    pub doc: &'static str,
}

/// The parts of a package directory, and how one is found by name.
pub const LAYOUT: [Part; 6] = [
    Part {
        name: "manifest",
        shape: "name.entpkg/package.esn: package name@1 { language = 1; ir = 1; }",
        doc: "Its name and edition, and the least language and IR it needs: one this Entelechy does not have refuses the package, naming both. The directory is named for the package, `name.entpkg`; a scene reaches one package of a name, and two, as two editions of one, are refused.",
    },
    Part {
        name: "kernels",
        shape: "use \"kernels/\";   (in the manifest)",
        doc: "The documents the manifest uses, inside the directory, are the package's Kernels; a scene that uses the package publishes every one of them. A document outside the package uses it whole, never a file inside it, so the manifest's versions hold.",
    },
    Part {
        name: "graphs",
        shape: "name.entpkg/graphs/*.esn",
        doc: "Preset graphs, placed with `node n: graph \"name.entpkg/graphs/g.esn\" { ... }`.",
    },
    Part {
        name: "docs",
        shape: "//! at the top of a manifest or a preset;   /// above a Kernel, a port or a param",
        doc: "What each part is for, in its source; `kernel` and `kernels` answer a published Kernel's.",
    },
    Part {
        name: "assets",
        shape: "name.entpkg/font.png",
        doc: "Any other file in the directory, which a scene's `input` reads by its path or through the package's name (`name.entpkg/font.png`), as a document is; a package's files are readable wherever reads are held.",
    },
    Part {
        name: "by name",
        shape: "use \"name.entpkg\";",
        doc: "A package not beside the document is found by its name: beside the package the document is in, so packages kept together name one another; then in each directory of `ENTELECHY_PACKAGES`; then in `packages/` beside the program; then in the local package cache shelf and native builds' built-in standard atom packages. Among files handed in (a page), in `packages/` among them.",
    },
];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::Memory;

    #[test]
    fn collect_package_files_normalizes_crlf_for_text_but_preserves_binary() {
        let lf = Memory::default();
        lf.put(
            Path::new("demo.entpkg/package.esn"),
            b"package demo@1 {\n    language = 1;\n}\n".to_vec(),
        );
        lf.put(
            Path::new("demo.entpkg/kernels/a.ent"),
            b"// hi\nfn f() -> Int { return 1; }\n".to_vec(),
        );
        lf.put(
            Path::new("demo.entpkg/assets/blob.field"),
            vec![0x00, b'\r', b'\n', 0xFF],
        );

        let crlf = Memory::default();
        crlf.put(
            Path::new("demo.entpkg/package.esn"),
            b"package demo@1 {\r\n    language = 1;\r\n}\r\n".to_vec(),
        );
        crlf.put(
            Path::new("demo.entpkg/kernels/a.ent"),
            b"// hi\r\nfn f() -> Int { return 1; }\r\n".to_vec(),
        );
        crlf.put(
            Path::new("demo.entpkg/assets/blob.field"),
            vec![0x00, b'\r', b'\n', 0xFF],
        );

        let lf_files = collect_package_files(&lf, Path::new("demo.entpkg")).unwrap();
        let crlf_files = collect_package_files(&crlf, Path::new("demo.entpkg")).unwrap();
        assert_eq!(lf_files, crlf_files);
        assert_eq!(
            compute_package_hash(&lf_files).unwrap(),
            compute_package_hash(&crlf_files).unwrap()
        );
        let blob = crlf_files
            .iter()
            .find(|(p, _)| p == "assets/blob.field")
            .unwrap();
        assert_eq!(blob.1, vec![0x00, b'\r', b'\n', 0xFF]);
    }
}
