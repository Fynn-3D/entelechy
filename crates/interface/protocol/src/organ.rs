//! Creation Organ discovery and read-only-base + differential-overlay mounting.
//!
//! An Organ is a runnable Entelechy scene workbench (for example a 3D CAD
//! studio, co-editor, or audio lab) mounted read-only under a writable
//! [`entelechy_session::Kept`] overlay so creator/AI edits never mutate the
//! organ base on disk.
//!
//! Organs can live either as:
//! - A portable `.json` organ archive (`{ id, title, scene, window?, editable_defaults?, files }`,
//!   wire-compatible with web playground organ archives), or
//! - Any local directory containing an optional `organ.json` manifest or a
//!   runnable `.esn` entry (`scene.esn` or `<dir-name>.esn`).

use std::collections::BTreeSet;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;

use serde_json::{Value as Json, json};

use entelechy_session::{Kept, OrganInfo, Store};

/// Environment variable listing search directories for Creation Organs
/// (colon-separated on Unix, semicolon-separated on Windows).
pub const ORGANS_ENV: &str = "ENTELECHY_ORGANS";

/// Maximum UTF-8 byte length retained for an organ's bundled quick-start guide.
pub const MAX_GUIDE_BYTES: usize = 16 * 1024;

/// Maximum byte size accepted when auto-seeding a sibling `organ.ir` pack.
const MAX_IR_PACK_BYTES: u64 = 64 * 1024 * 1024;

/// Summary of one Creation Organ discovered in an organ search directory.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiscoveredOrgan {
    /// Stable organ identifier (filename stem for `.json` archives or directory name).
    pub id: String,
    /// Human-friendly display title.
    pub title: String,
    /// `"archive"` for `.json` organ bundles, `"directory"` for local folders.
    pub kind: &'static str,
    /// Path to the `.json` archive or organ directory on disk.
    pub source: PathBuf,
    /// Scene entry path relative to the organ root (e.g. `"scene.esn"` or `"work/scene.esn"`).
    pub scene: String,
    /// Optional suggested logical window dimensions `[width, height]`.
    pub window: Option<(u32, u32)>,
    /// Relative paths (from the scene directory) seeded into the editable overlay.
    pub editable_defaults: Vec<String>,
    /// Number of files inside an archive's read-only base (`0` for direct directories).
    pub base_files_count: usize,
    /// Optional creator/AI quick-start guide bundled with the organ.
    pub guide: Option<String>,
    /// Whether this organ carries a pre-linked binary IR pack (`ir_cache` or `organ.ir`).
    pub has_ir_cache: bool,
}

impl DiscoveredOrgan {
    /// JSON representation returned by MCP `organ({ list: true })`.
    pub fn to_json(&self) -> Json {
        let mut out = json!({
            "id": self.id,
            "title": self.title,
            "kind": self.kind,
            "source": self.source.display().to_string(),
            "scene": self.scene,
            "editable_defaults": self.editable_defaults,
            "has_guide": self.guide.is_some(),
            "has_ir_cache": self.has_ir_cache,
        });
        if self.base_files_count > 0 {
            out["base_files_count"] = json!(self.base_files_count);
        }
        if let Some((w, h)) = self.window {
            out["window"] = json!([w, h]);
        }
        if let Some(summary) = self.guide.as_deref().and_then(guide_summary) {
            out["guide_summary"] = json!(summary);
        }
        out
    }
}

/// Consistent wire JSON representation of a mounted [`OrganInfo`] plus active
/// editable overlay paths, shared across `status`, `document`, `open`, and MCP
/// `organ({ mount })`.
pub fn organ_info_json(organ: &OrganInfo, overlay_files: &[String]) -> Json {
    let mut out = json!({
        "id": organ.id,
        "title": organ.title,
        "source": organ.source.display().to_string(),
        "base_files_count": organ.base_files_count,
        "editable_defaults": organ.editable_defaults,
        "overlay_files": overlay_files,
    });
    if let Some(guide) = &organ.guide {
        out["guide"] = json!(guide);
    }
    if organ.seeded_ir_modules > 0 {
        out["seeded_ir_modules"] = json!(organ.seeded_ir_modules);
    }
    out
}

/// Ready-to-open Creation Organ: a read-only base wrapped in a writable
/// [`Kept`] overlay, its scene entry path, and attached [`OrganInfo`].
pub struct PreparedOrgan {
    /// Store layering the editable [`Kept`] overlay above the read-only organ base.
    pub store: Arc<dyn Store>,
    /// Entry `.esn` path inside [`PreparedOrgan::store`].
    pub scene: PathBuf,
    /// Metadata attached to the opened [`entelechy_session::Session`].
    pub info: OrganInfo,
    /// Optional suggested logical window size `[width, height]`.
    pub window: Option<(u32, u32)>,
}

/// Search directories named by [`ORGANS_ENV`].
pub fn environment_organs() -> Vec<PathBuf> {
    let Some(raw) = std::env::var_os(ORGANS_ENV) else {
        return Vec::new();
    };
    std::env::split_paths(&raw)
        .filter(|p| !p.as_os_str().is_empty())
        .collect()
}

/// Discovers all organs across `dirs` (earlier directories win on duplicate ids).
pub fn discover_organs(dirs: &[PathBuf]) -> Vec<DiscoveredOrgan> {
    let mut seen: BTreeSet<String> = BTreeSet::new();
    let mut found = Vec::new();
    for dir in dirs {
        if dir.is_file() {
            if let Ok(item) = inspect_archive(dir)
                && seen.insert(item.id.to_ascii_lowercase())
            {
                found.push(item);
            }
            continue;
        }
        let Ok(entries) = std::fs::read_dir(dir) else {
            continue;
        };
        let mut paths: Vec<PathBuf> = entries.filter_map(Result::ok).map(|e| e.path()).collect();
        paths.sort();
        for path in paths {
            let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if name.starts_with('.') {
                continue;
            }
            let discovered = if path.is_file()
                && path
                    .extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("json"))
            {
                inspect_archive(&path).ok()
            } else if path.is_dir() {
                inspect_directory(&path).ok()
            } else {
                None
            };
            if let Some(item) = discovered
                && seen.insert(item.id.to_ascii_lowercase())
            {
                found.push(item);
            }
        }
    }
    found
}

/// Prepares an organ by id (discovered from `organ_dirs`), `.json` archive
/// path, local organ directory, or `.esn` scene file (mounted read-only with a
/// writable [`Kept`] overlay).
pub fn prepare_organ(
    spec: &str,
    organ_dirs: &[PathBuf],
    base_store: Arc<dyn Store>,
) -> Result<PreparedOrgan, String> {
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        return Err("organ target cannot be empty".to_owned());
    }
    let path = Path::new(trimmed);
    if path.is_file() {
        if path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("json"))
        {
            return mount_archive(path, base_store);
        }
        if path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("esn"))
        {
            return mount_scene_overlay(path, base_store);
        }
        return Err(format!(
            "`{}` is neither a `.json` organ archive nor a `.esn` scene",
            path.display()
        ));
    }
    if path.is_dir() {
        return mount_directory(path, base_store);
    }

    let wanted = trimmed.to_ascii_lowercase();
    let discovered = discover_organs(organ_dirs);
    if let Some(found) = discovered
        .iter()
        .find(|item| item.id.to_ascii_lowercase() == wanted)
    {
        return match found.kind {
            "archive" => mount_archive(&found.source, base_store),
            _ => mount_directory(&found.source, base_store),
        };
    }

    let available: Vec<&str> = discovered.iter().map(|d| d.id.as_str()).collect();
    if available.is_empty() {
        Err(format!(
            "organ `{trimmed}` not found (pass a path to an organ `.json`/directory, or set `{ORGANS_ENV}`)"
        ))
    } else {
        Err(format!(
            "organ `{trimmed}` not found; available organs: {}",
            available.join(", ")
        ))
    }
}

/// Mounts any `.esn` scene path as a read-only base under a writable [`Kept`]
/// overlay so edits stay in memory and disk stays untouched.
pub fn mount_scene_overlay(
    scene_path: &Path,
    base_store: Arc<dyn Store>,
) -> Result<PreparedOrgan, String> {
    let canon = std::fs::canonicalize(scene_path).unwrap_or_else(|_| scene_path.to_path_buf());
    if !canon.is_file() {
        return Err(format!("{}: scene file not found", scene_path.display()));
    }
    let dir = canon.parent().unwrap_or_else(|| Path::new("."));
    let id = dir
        .file_name()
        .and_then(|n| n.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("scene")
        .to_owned();
    let overlay = Arc::new(Kept::new(base_store));
    let guide = read_dir_guide(&[dir]);
    let seeded_ir_modules = seed_dir_ir_pack(dir, dir);
    let info = OrganInfo {
        id: id.clone(),
        title: id,
        source: dir.to_path_buf(),
        base_files_count: 0,
        editable_defaults: Vec::new(),
        guide,
        seeded_ir_modules,
    };
    Ok(PreparedOrgan {
        store: overlay,
        scene: canon,
        info,
        window: None,
    })
}

fn inspect_archive(path: &Path) -> Result<DiscoveredOrgan, String> {
    let raw = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let val: Json =
        serde_json::from_str(&raw).map_err(|e| format!("{}: invalid JSON: {e}", path.display()))?;
    let Some(obj) = val.as_object() else {
        return Err(format!(
            "{}: organ archive must be a JSON object",
            path.display()
        ));
    };
    let Some(files) = obj.get("files").and_then(Json::as_object) else {
        return Err(format!(
            "{}: organ archive missing `files` map",
            path.display()
        ));
    };
    let Some(scene) = obj
        .get("scene")
        .and_then(Json::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty() && safe_rel(s))
    else {
        return Err(format!(
            "{}: organ archive missing valid `scene`",
            path.display()
        ));
    };
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| safe_organ_id(s))
        .unwrap_or("organ")
        .to_owned();
    let id = obj
        .get("id")
        .and_then(Json::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .unwrap_or(stem);
    if !safe_organ_id(&id) {
        return Err(format!("{}: unsafe organ id `{id}`", path.display()));
    }
    let title = obj
        .get("title")
        .and_then(Json::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .unwrap_or_else(|| id.clone());
    let window = parse_window(obj.get("window"));
    let scene_dir = Path::new(scene).parent().unwrap_or_else(|| Path::new(""));
    let editable_defaults = extract_editable_default_keys(obj.get("editable_defaults"), scene_dir);
    let guide = extract_archive_guide(obj, files, scene_dir);
    let has_ir_cache = obj.get("ir_cache").is_some() || sibling_archive_ir(path).is_file();
    Ok(DiscoveredOrgan {
        id,
        title,
        kind: "archive",
        source: std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf()),
        scene: scene.to_owned(),
        window,
        editable_defaults,
        base_files_count: files.len(),
        guide,
        has_ir_cache,
    })
}

fn inspect_directory(dir: &Path) -> Result<DiscoveredOrgan, String> {
    let canon_dir = std::fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf());
    let dir_name = canon_dir
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("organ")
        .to_owned();
    let manifest_path = canon_dir.join("organ.json");
    if manifest_path.is_file() {
        let raw = std::fs::read_to_string(&manifest_path)
            .map_err(|e| format!("{}: {e}", manifest_path.display()))?;
        let val: Json = serde_json::from_str(&raw)
            .map_err(|e| format!("{}: invalid JSON: {e}", manifest_path.display()))?;
        let obj = val.as_object().ok_or_else(|| {
            format!(
                "{}: `organ.json` must be an object",
                manifest_path.display()
            )
        })?;
        let scene = match obj.get("scene").and_then(Json::as_str).map(str::trim) {
            Some(s) if !s.is_empty() => {
                if !safe_rel(s) {
                    return Err(format!(
                        "{}: unsafe organ scene path `{s}`",
                        manifest_path.display()
                    ));
                }
                s.to_owned()
            }
            _ => default_dir_scene(&canon_dir, &dir_name)
                .ok_or_else(|| format!("{}: no `.esn` scene entry found", canon_dir.display()))?,
        };
        let id = obj
            .get("id")
            .and_then(Json::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .unwrap_or(dir_name);
        if !safe_organ_id(&id) {
            return Err(format!(
                "{}: unsafe organ id `{id}`",
                manifest_path.display()
            ));
        }
        let title = obj
            .get("title")
            .and_then(Json::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .unwrap_or_else(|| id.clone());
        let window = parse_window(obj.get("window"));
        let scene_dir = Path::new(&scene).parent().unwrap_or_else(|| Path::new(""));
        let scene_dir_abs = canon_dir.join(scene_dir);
        let editable_defaults =
            extract_editable_default_keys(obj.get("editable_defaults"), scene_dir);
        let guide = obj
            .get("guide")
            .and_then(Json::as_str)
            .and_then(clamp_guide)
            .or_else(|| read_dir_guide(&[&canon_dir, &scene_dir_abs]));
        let has_ir_cache = has_dir_ir_pack(&canon_dir, &scene_dir_abs);
        return Ok(DiscoveredOrgan {
            id,
            title,
            kind: "directory",
            source: canon_dir,
            scene,
            window,
            editable_defaults,
            base_files_count: 0,
            guide,
            has_ir_cache,
        });
    }
    let Some(scene) = default_dir_scene(&canon_dir, &dir_name) else {
        return Err(format!(
            "{}: directory has no `organ.json`, `scene.esn`, or `{dir_name}.esn`",
            canon_dir.display()
        ));
    };
    let guide = read_dir_guide(&[&canon_dir]);
    let has_ir_cache = has_dir_ir_pack(&canon_dir, &canon_dir);
    Ok(DiscoveredOrgan {
        id: dir_name.clone(),
        title: dir_name,
        kind: "directory",
        source: canon_dir,
        scene,
        window: None,
        editable_defaults: Vec::new(),
        base_files_count: 0,
        guide,
        has_ir_cache,
    })
}

fn default_dir_scene(dir: &Path, dir_name: &str) -> Option<String> {
    if dir.join("scene.esn").is_file() {
        return Some("scene.esn".to_owned());
    }
    let named = format!("{dir_name}.esn");
    if dir.join(&named).is_file() {
        return Some(named);
    }
    None
}

fn mount_directory(dir: &Path, base_store: Arc<dyn Store>) -> Result<PreparedOrgan, String> {
    let meta = inspect_directory(dir)?;
    let scene_path = meta.source.join(&meta.scene);
    if !scene_path.is_file() {
        return Err(format!(
            "{}: organ scene `{}` does not exist",
            meta.source.display(),
            meta.scene
        ));
    }
    let overlay = Arc::new(Kept::new(base_store));
    let scene_dir = scene_path.parent().unwrap_or(&meta.source);
    let seeded_ir_modules = seed_dir_ir_pack(&meta.source, scene_dir);
    for rel in &meta.editable_defaults {
        let p = scene_dir.join(rel);
        if let Ok(bytes) = std::fs::read(&p) {
            let _ = overlay.write(&p, &bytes);
        }
    }
    let info = OrganInfo {
        id: meta.id,
        title: meta.title,
        source: meta.source,
        base_files_count: 0,
        editable_defaults: meta.editable_defaults,
        guide: meta.guide,
        seeded_ir_modules,
    };
    Ok(PreparedOrgan {
        store: overlay,
        scene: scene_path,
        info,
        window: meta.window,
    })
}

fn mount_archive(path: &Path, base_store: Arc<dyn Store>) -> Result<PreparedOrgan, String> {
    let raw = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let val: Json =
        serde_json::from_str(&raw).map_err(|e| format!("{}: invalid JSON: {e}", path.display()))?;
    let obj = val
        .as_object()
        .ok_or_else(|| format!("{}: organ archive must be a JSON object", path.display()))?;
    let files = obj
        .get("files")
        .and_then(Json::as_object)
        .ok_or_else(|| format!("{}: organ archive missing `files` map", path.display()))?;
    let scene_rel = obj
        .get("scene")
        .and_then(Json::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty() && safe_rel(s))
        .ok_or_else(|| format!("{}: organ archive missing valid `scene`", path.display()))?;
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| safe_organ_id(s))
        .unwrap_or("organ")
        .to_owned();
    let id = obj
        .get("id")
        .and_then(Json::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .unwrap_or(stem);
    if !safe_organ_id(&id) {
        return Err(format!("{}: unsafe organ id `{id}`", path.display()));
    }
    let title = obj
        .get("title")
        .and_then(Json::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .unwrap_or_else(|| id.clone());
    let window = parse_window(obj.get("window"));

    let mount_root = base_store.whole(Path::new(&format!("__organ__/{id}")));
    let read_only_base = Arc::new(Kept::new(base_store));
    for (rel, entry) in files {
        if !safe_rel(rel) {
            return Err(format!("{}: unsafe archive path `{rel}`", path.display()));
        }
        let bytes = decode_archive_entry(rel, entry)?;
        read_only_base
            .write(&mount_root.join(rel), &bytes)
            .map_err(|e| format!("{rel}: {e}"))?;
    }

    let overlay = Arc::new(Kept::new(read_only_base));
    let scene_dir_rel = Path::new(scene_rel)
        .parent()
        .unwrap_or_else(|| Path::new(""));
    let mut editable_defaults = Vec::new();
    if let Some(defaults) = obj.get("editable_defaults") {
        match defaults {
            Json::Object(map) => {
                for (rel, val) in map {
                    if !safe_rel(rel) {
                        continue;
                    }
                    let bytes = decode_archive_entry(rel, val)?;
                    overlay
                        .write(&mount_root.join(rel), &bytes)
                        .map_err(|e| format!("{rel}: {e}"))?;
                    if let Some(from_scene) = rel_from_scene_dir(rel, scene_dir_rel) {
                        editable_defaults.push(from_scene);
                    }
                }
            }
            Json::Array(list) => {
                for item in list.iter().filter_map(Json::as_str) {
                    if !safe_rel(item) {
                        continue;
                    }
                    let full = mount_root.join(item);
                    if let Ok(bytes) = overlay.read(&full) {
                        let _ = overlay.write(&full, &bytes);
                    }
                    if let Some(from_scene) = rel_from_scene_dir(item, scene_dir_rel) {
                        editable_defaults.push(from_scene);
                    }
                }
            }
            _ => {}
        }
    }
    editable_defaults.sort();
    editable_defaults.dedup();

    let guide = extract_archive_guide(obj, files, scene_dir_rel);
    let seeded_ir_modules = seed_archive_ir_pack(path, obj);

    let info = OrganInfo {
        id,
        title,
        source: std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf()),
        base_files_count: files.len(),
        editable_defaults,
        guide,
        seeded_ir_modules,
    };
    Ok(PreparedOrgan {
        store: overlay,
        scene: mount_root.join(scene_rel),
        info,
        window,
    })
}

/// Decoded contents of a `.json` organ archive ready to materialize on disk.
#[derive(Clone, Debug)]
pub struct DecodedArchive {
    /// Scene entry's relative subdirectory inside the unpacked root (empty when
    /// every archive entry lived under the scene's directory and was stripped).
    pub scene_subdir: PathBuf,
    /// Relative `(path, bytes)` entries decoded from the archive's `files` map.
    pub files: Vec<(PathBuf, Vec<u8>)>,
}

/// Decodes every file in a `.json` organ archive into relative `(path, bytes)`
/// entries in memory without writing to disk.
///
/// If every archive entry lives under the archive's `scene` directory (for
/// example `scene: "work/scene.esn"` and all files start with `work/`), that
/// prefix is stripped so `scene.esn` sits at the returned root (`PathBuf::new()`).
/// Otherwise entries keep their archive-relative paths and the scene's relative
/// subdirectory is returned.
pub fn decode_archive_files(archive_path: &Path) -> Result<DecodedArchive, String> {
    let raw = std::fs::read_to_string(archive_path)
        .map_err(|e| format!("{}: {e}", archive_path.display()))?;
    let val: Json = serde_json::from_str(&raw)
        .map_err(|e| format!("{}: invalid JSON: {e}", archive_path.display()))?;
    let obj = val.as_object().ok_or_else(|| {
        format!(
            "{}: organ archive must be a JSON object",
            archive_path.display()
        )
    })?;
    let files = obj.get("files").and_then(Json::as_object).ok_or_else(|| {
        format!(
            "{}: organ archive missing `files` map",
            archive_path.display()
        )
    })?;
    let scene_rel = obj
        .get("scene")
        .and_then(Json::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty() && safe_rel(s))
        .ok_or_else(|| {
            format!(
                "{}: organ archive missing valid `scene`",
                archive_path.display()
            )
        })?;
    let scene_dir_rel = Path::new(scene_rel)
        .parent()
        .unwrap_or_else(|| Path::new(""));
    let strip_scene_dir = !scene_dir_rel.as_os_str().is_empty()
        && files
            .keys()
            .all(|rel| Path::new(rel).starts_with(scene_dir_rel));

    let mut out = Vec::with_capacity(files.len());
    for (rel, entry) in files {
        if !safe_rel(rel) {
            return Err(format!(
                "{}: unsafe archive path `{rel}`",
                archive_path.display()
            ));
        }
        let target_rel = if strip_scene_dir {
            Path::new(rel)
                .strip_prefix(scene_dir_rel)
                .unwrap_or_else(|_| Path::new(rel))
        } else {
            Path::new(rel)
        };
        if target_rel.as_os_str().is_empty() {
            continue;
        }
        let bytes = decode_archive_entry(rel, entry)?;
        out.push((target_rel.to_path_buf(), bytes));
    }
    let scene_subdir = if strip_scene_dir {
        PathBuf::new()
    } else {
        scene_dir_rel.to_path_buf()
    };
    Ok(DecodedArchive {
        scene_subdir,
        files: out,
    })
}

fn decode_archive_entry(rel: &str, entry: &Json) -> Result<Vec<u8>, String> {
    if let Some(text) = entry.as_str() {
        return Ok(text.as_bytes().to_vec());
    }
    if let Some(b64) = entry
        .as_object()
        .and_then(|o| o.get("base64"))
        .and_then(Json::as_str)
    {
        return decode_base64(b64).map_err(|e| format!("{rel}: invalid base64: {e}"));
    }
    Err(format!(
        "{rel}: archive entry must be a UTF-8 string or `{{ \"base64\": \"...\" }}`"
    ))
}

fn extract_editable_default_keys(val: Option<&Json>, scene_dir: &Path) -> Vec<String> {
    let mut out = Vec::new();
    match val {
        Some(Json::Object(map)) => {
            for k in map.keys() {
                if let Some(rel) = rel_from_scene_dir(k, scene_dir) {
                    out.push(rel);
                }
            }
        }
        Some(Json::Array(arr)) => {
            for item in arr.iter().filter_map(Json::as_str) {
                if let Some(rel) = rel_from_scene_dir(item, scene_dir) {
                    out.push(rel);
                }
            }
        }
        _ => {}
    }
    out.sort();
    out.dedup();
    out
}

fn rel_from_scene_dir(rel: &str, scene_dir: &Path) -> Option<String> {
    let p = Path::new(rel);
    let stripped = if scene_dir.as_os_str().is_empty() {
        p
    } else {
        p.strip_prefix(scene_dir).unwrap_or(p)
    };
    let mut parts = Vec::new();
    for c in stripped.components() {
        match c {
            Component::Normal(s) => parts.push(s.to_str()?.to_owned()),
            Component::CurDir => {}
            _ => return None,
        }
    }
    (!parts.is_empty()).then(|| parts.join("/"))
}

fn parse_window(val: Option<&Json>) -> Option<(u32, u32)> {
    let arr = val?.as_array()?;
    if arr.len() != 2 {
        return None;
    }
    let w = u32::try_from(arr[0].as_u64()?).ok().filter(|&n| n > 0)?;
    let h = u32::try_from(arr[1].as_u64()?).ok().filter(|&n| n > 0)?;
    Some((w, h))
}

fn safe_rel(path: &str) -> bool {
    let mut has_normal = false;
    for c in Path::new(path).components() {
        match c {
            Component::Normal(_) => has_normal = true,
            Component::CurDir => {}
            _ => return false,
        }
    }
    has_normal
}

fn safe_organ_id(id: &str) -> bool {
    if id.is_empty()
        || id.contains('/')
        || id.contains('\\')
        || id.contains('\0')
        || id == "."
        || id == ".."
    {
        return false;
    }
    let mut components = Path::new(id).components();
    matches!(components.next(), Some(Component::Normal(_))) && components.next().is_none()
}

pub(crate) fn decode_base64(input: &str) -> Result<Vec<u8>, String> {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len() * 3 / 4);
    let mut buf = [0u8; 4];
    let mut len = 0usize;
    let mut pads = 0usize;
    for &b in bytes {
        if b.is_ascii_whitespace() {
            continue;
        }
        let v = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            b'=' => {
                pads += 1;
                0
            }
            _ => return Err(format!("unexpected base64 byte 0x{b:02x}")),
        };
        buf[len] = v;
        len += 1;
        if len == 4 {
            out.push((buf[0] << 2) | (buf[1] >> 4));
            if pads < 2 {
                out.push((buf[1] << 4) | (buf[2] >> 2));
            }
            if pads < 1 {
                out.push((buf[2] << 6) | buf[3]);
            }
            len = 0;
            pads = 0;
        }
    }
    if len != 0 {
        return Err("truncated base64 input".to_owned());
    }
    Ok(out)
}

fn clamp_guide(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    if trimmed.len() <= MAX_GUIDE_BYTES {
        return Some(trimmed.to_owned());
    }
    let mut end = MAX_GUIDE_BYTES;
    while end > 0 && !trimmed.is_char_boundary(end) {
        end -= 1;
    }
    Some(trimmed[..end].to_owned())
}

fn guide_summary(guide: &str) -> Option<String> {
    let line = guide
        .lines()
        .map(str::trim)
        .find(|line| !line.is_empty() && !line.starts_with('#'))
        .or_else(|| {
            guide
                .lines()
                .map(|l| l.trim().trim_start_matches('#').trim())
                .find(|l| !l.is_empty())
        })?;
    let mut chars = line.chars();
    let short: String = chars.by_ref().take(160).collect();
    if chars.next().is_some() {
        Some(format!("{short}..."))
    } else {
        Some(short)
    }
}

fn read_dir_guide(dirs: &[&Path]) -> Option<String> {
    for dir in dirs {
        for name in ["ORGAN.md", "GUIDE.md"] {
            let p = dir.join(name);
            if p.is_file()
                && let Ok(text) = std::fs::read_to_string(&p)
                && let Some(guide) = clamp_guide(&text)
            {
                return Some(guide);
            }
        }
    }
    None
}

fn extract_archive_guide(
    obj: &serde_json::Map<String, Json>,
    files: &serde_json::Map<String, Json>,
    scene_dir_rel: &Path,
) -> Option<String> {
    if let Some(guide) = obj
        .get("guide")
        .and_then(Json::as_str)
        .and_then(clamp_guide)
    {
        return Some(guide);
    }
    let mut candidates = vec!["ORGAN.md".to_owned(), "GUIDE.md".to_owned()];
    if !scene_dir_rel.as_os_str().is_empty() {
        let prefix = scene_dir_rel.to_string_lossy().replace('\\', "/");
        candidates.push(format!("{prefix}/ORGAN.md"));
        candidates.push(format!("{prefix}/GUIDE.md"));
    }
    for key in candidates {
        if let Some(entry) = files.get(&key)
            && let Some(text) = entry.as_str()
            && let Some(guide) = clamp_guide(text)
        {
            return Some(guide);
        }
    }
    None
}

fn sibling_archive_ir(archive_path: &Path) -> PathBuf {
    archive_path.with_extension("ir")
}

fn has_dir_ir_pack(organ_dir: &Path, scene_dir: &Path) -> bool {
    organ_dir.join("organ.ir").is_file()
        || (scene_dir != organ_dir && scene_dir.join("organ.ir").is_file())
}

fn seed_ir_pack_file(path: &Path) -> usize {
    let Ok(meta) = std::fs::metadata(path) else {
        return 0;
    };
    if !meta.is_file() || meta.len() == 0 || meta.len() > MAX_IR_PACK_BYTES {
        return 0;
    }
    let Ok(bytes) = std::fs::read(path) else {
        return 0;
    };
    entelechy_session::ir_cache::seed_pack(&bytes).unwrap_or(0)
}

fn seed_dir_ir_pack(organ_dir: &Path, scene_dir: &Path) -> usize {
    let primary = organ_dir.join("organ.ir");
    if primary.is_file() {
        return seed_ir_pack_file(&primary);
    }
    if scene_dir != organ_dir {
        let secondary = scene_dir.join("organ.ir");
        if secondary.is_file() {
            return seed_ir_pack_file(&secondary);
        }
    }
    0
}

fn seed_archive_ir_pack(archive_path: &Path, obj: &serde_json::Map<String, Json>) -> usize {
    if let Some(val) = obj.get("ir_cache") {
        let b64 = val.as_str().or_else(|| {
            val.as_object()
                .and_then(|o| o.get("base64"))
                .and_then(Json::as_str)
        });
        if let Some(b64) = b64
            && let Ok(bytes) = decode_base64(b64)
        {
            return entelechy_session::ir_cache::seed_pack(&bytes).unwrap_or(0);
        }
    }
    let sibling = sibling_archive_ir(archive_path);
    if sibling.is_file() {
        return seed_ir_pack_file(&sibling);
    }
    0
}
