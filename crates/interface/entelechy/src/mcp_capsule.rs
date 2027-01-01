//! Post-Quantum `.entc` World Capsule lifecycle tool for `entelechy mcp`:
//! `pack` (fold & PQ-sign the live session or an explicit `.esn` scene into a
//! verified `.entc v2` capsule with automatic parent lineage), `unfold` (verify
//! and materialize a forkable `.entc` into a local project directory), and
//! `keygen` (generate an offline 0600 `.pqkey` creator keypair without ever
//! returning secret key bytes in tool output).

use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde_json::{Value as Json, json};

use entelechy_protocol::mcp::ToolSpec;
use entelechy_session::capsule::transport::{WorldUri, cache_put};
use entelechy_session::capsule::{
    Capsule, CapsulePackOptions, CapsuleTrust, SandboxPolicy, clean_source_path,
};
use entelechy_session::pq::{PqKeyPair, SuiteId};
use entelechy_session::{Event, Kept, Limits, Session, Store, Wait};

use crate::mcp::{ActiveCapsuleOrigin, LocalMcpHost, Target};
use crate::pq_cmd::{
    generate_os_keypair, parse_parent_world_hash, sign_detached_digest, unfold_capsule,
    write_bytes_atomic, write_secret_bytes_atomic,
};

/// MCP tool specification for the `capsule` lifecycle tool.
pub(crate) fn capsule_tool() -> ToolSpec {
    ToolSpec {
        name: "capsule",
        title: "Pack, Unfold & Sign PQ World Capsules",
        description: "Close the Post-Quantum `.entc v2` World Capsule lifecycle over MCP: `action: \"pack\"` folds & NIST PQ-signs the live session (including in-memory `compose`/`publish` hot-swaps on a forked `.entc` overlay or an attached live Player, automatically chaining `parent_world_hash`) or an explicit `scene` path into a self-verified `.entc` capsule; `action: \"unfold\"` verifies and materializes a forkable `.entc` (local path, `ent://<hash>`, or `http(s)://...`) into a local project directory; `action: \"keygen\"` generates a 0600 `.pqkey` creator keypair without echoing secret bytes; `action: \"sign_digest\"` signs a 32-byte detached `signing_digest` (e.g. from Web Studio `prepare_capsule`) completely offline without exposing secret bytes. Use `open({ scene: \"world.entc\" })` to open/fork a `.entc` live in memory and `verify` to inspect provenance.".into(),
        input_schema: json!({
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["pack", "unfold", "keygen", "sign_digest"],
                    "description": "Operation: `pack` (fold & sign `.entc`), `unfold` (verify & extract `.entc` sources to disk), `keygen` (generate `.pqkey`), or `sign_digest` (offline 32-byte detached digest signature for two-phase sealing)."
                },
                "key": {
                    "type": "string",
                    "description": "For `pack` or `sign_digest`: path to the Post-Quantum creator `.pqkey` signing key file."
                },
                "digest": {
                    "type": "string",
                    "description": "For `sign_digest`: 64-character hex SHA-256 `signing_digest` returned by `prepare_capsule`."
                },
                "ctx": {
                    "type": "string",
                    "description": "For `sign_digest`: optional ASCII signing context (defaults to `entelechy.capsule.v1`)."
                },
                "out": {
                    "type": "string",
                    "description": "Output path: `.entc` file for `pack` (defaults to the active local `.entc` path for atomic in-place re-fold or `<scene>.entc`), destination directory for `unfold`, or `.pqkey` file for `keygen`."
                },
                "scene": {
                    "type": "string",
                    "description": "For `pack`: optional `.esn` scene file to pack offline without disturbing the active live session. Omit to fold the active live session."
                },
                "universe": {
                    "type": "string",
                    "description": "For `pack`: optional Multiverse branch name to fold & sign into `.entc` without switching or disturbing HEAD."
                },
                "title": {
                    "type": "string",
                    "description": "For `pack`: optional human-readable world title (defaults to active capsule title or graph name)."
                },
                "parent": {
                    "type": "string",
                    "description": "For `pack`: optional parent `world_hash` (`64-hex` or `ent://<hash>`). Automatically inherited from `forked_from` when re-folding a forked `.entc`."
                },
                "include_sources": {
                    "type": "boolean",
                    "description": "For `pack`: embed signed project sources so the capsule remains forkable/unfoldable (default true)."
                },
                "include_proofs": {
                    "type": "boolean",
                    "description": "For `pack`: automatically certify and embed compile-time IR interval/finiteness/reduction proofs (default true)."
                },
                "strip_symbols": {
                    "type": "boolean",
                    "description": "For `pack`: anonymize internal Kernel, node, port, helper, struct, and asset symbols in the compiled bundle (default false; implies `include_sources: false` and omits package lineage names)."
                },
                "cache": {
                    "type": "boolean",
                    "description": "For `pack` or `unfold`: also store the verified `.entc` in the local `ent://<world_hash>` content-addressed cache (default false)."
                },
                "target": {
                    "type": "string",
                    "description": "For `unfold`: `.entc` path, `ent://<world_hash>`, or `http(s)://...` URL."
                },
                "overwrite": {
                    "type": "boolean",
                    "description": "For `unfold`: allow writing into an existing non-empty directory (default false)."
                },
                "open": {
                    "type": "boolean",
                    "description": "For `unfold`: open the unfolded root `.esn` scene immediately after extracting (default false)."
                },
                "suite": {
                    "type": "string",
                    "enum": ["ml-dsa-65", "slh-dsa-128s", "slh-dsa-128f"],
                    "description": "For `keygen`: Post-Quantum signature suite (default `ml-dsa-65`, NIST FIPS 204)."
                }
            },
            "required": ["action"],
            "additionalProperties": false
        }),
    }
}

/// Formats verified [`CapsuleTrust`] metadata cleanly for MCP JSON responses.
pub(crate) fn capsule_trust_json(trust: &CapsuleTrust, forked_overlay: Option<bool>) -> Json {
    let packages: Vec<Json> = trust
        .packages
        .iter()
        .map(|p| {
            json!({
                "name": p.name,
                "edition": p.edition,
                "pkg_hash": p.pkg_hash_hex(),
                "uri": p.uri(),
                "author_fingerprint": p.author_fingerprint(),
            })
        })
        .collect();
    let mut out = json!({
        "title": trust.title,
        "suite": trust.suite.name(),
        "standard": trust.suite.standard(),
        "author_fingerprint": trust.author_fingerprint,
        "world_hash": trust.world_hash_hex(),
        "uri": format!("ent://{}", trust.world_hash_hex()),
        "parent_world_hash": trust.parent_world_hash_hex(),
        "capabilities": trust.capabilities,
        "max_budget": trust.max_budget,
        "ir_modules": trust.ir_hashes.len(),
        "proof_count": trust.proofs.len(),
        "packages": packages,
        "forkable": trust.forkable,
        "source_count": trust.source_count,
        "sandboxed": trust.sandboxed,
    });
    if let Some(forked) = forked_overlay {
        out["forked_overlay"] = json!(forked);
    }
    out
}

impl LocalMcpHost {
    pub(crate) fn call_capsule(&mut self, args: &Json) -> Result<Json, Json> {
        let Some(action) = args.get("action").and_then(Json::as_str) else {
            return Err(json!({
                "message": "`capsule` requires `action`: \"pack\", \"unfold\", or \"keygen\"",
            }));
        };
        match action {
            "pack" => self.call_capsule_pack(args),
            "unfold" => self.call_capsule_unfold(args),
            "keygen" => self.call_capsule_keygen(args),
            "sign_digest" => self.call_capsule_sign_digest(args),
            other => Err(json!({
                "message": format!("unknown `capsule` action `{other}` (expected \"pack\", \"unfold\", \"keygen\", or \"sign_digest\")"),
            })),
        }
    }

    fn call_capsule_sign_digest(&self, args: &Json) -> Result<Json, Json> {
        let Some(key_str) = args
            .get("key")
            .and_then(Json::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        else {
            return Err(json!({
                "message": "`capsule` action `sign_digest` requires `key` path to a `.pqkey` file",
            }));
        };
        let Some(digest) = args
            .get("digest")
            .and_then(Json::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        else {
            return Err(json!({
                "message": "`capsule` action `sign_digest` requires 64-character hex `digest`",
            }));
        };
        let ctx = args.get("ctx").and_then(Json::as_str);
        let report = sign_detached_digest(Path::new(key_str), digest, ctx)
            .map_err(|m| json!({ "message": m }))?;
        Ok(json!({
            "ok": true,
            "action": "sign_digest",
            "suite": report.suite.name(),
            "standard": report.suite.standard(),
            "author_fingerprint": report.author_fingerprint,
            "author_pubkey": report.author_pubkey,
            "digest": report.digest_hex,
            "ctx": report.ctx,
            "signature_hex": report.signature_hex,
            "signature_bytes": report.signature_bytes,
        }))
    }

    fn call_capsule_keygen(&self, args: &Json) -> Result<Json, Json> {
        let Some(out_str) = args
            .get("out")
            .and_then(Json::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        else {
            return Err(json!({
                "message": "`capsule` action `keygen` requires `out` ending in `.pqkey`",
            }));
        };
        let out_path = PathBuf::from(out_str);
        if out_path
            .extension()
            .and_then(|e| e.to_str())
            .is_none_or(|e| !e.eq_ignore_ascii_case("pqkey"))
        {
            return Err(json!({
                "message": format!("`out` for keygen must end with `.pqkey`, found `{out_str}`"),
            }));
        }
        let suite_name = args
            .get("suite")
            .and_then(Json::as_str)
            .unwrap_or("ml-dsa-65");
        let suite = SuiteId::parse(suite_name).ok_or_else(|| {
            json!({
                "message": format!(
                    "unknown PQ suite `{suite_name}` (expected ml-dsa-65, slh-dsa-128s, or slh-dsa-128f)"
                ),
            })
        })?;

        let kp = generate_os_keypair(suite).map_err(|m| json!({ "message": m }))?;
        let mut encoded = kp.encode_keyfile().into_bytes();
        let write_res =
            write_secret_bytes_atomic(&out_path, &encoded).map_err(|m| json!({ "message": m }));
        entelechy_session::pq::zeroize_bytes(&mut encoded);
        write_res?;

        Ok(json!({
            "ok": true,
            "action": "keygen",
            "suite": kp.suite.name(),
            "standard": kp.suite.standard(),
            "fingerprint": kp.public.fingerprint(),
            "public_key": kp.public.encode_text(),
            "path": out_path.display().to_string(),
        }))
    }

    fn call_capsule_unfold(&mut self, args: &Json) -> Result<Json, Json> {
        let Some(target) = args
            .get("target")
            .and_then(Json::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        else {
            return Err(json!({
                "message": "`capsule` action `unfold` requires string `target` (`.entc` path, `ent://<hash>`, or `http(s)://...`)",
            }));
        };
        let out_dir = args
            .get("out")
            .and_then(Json::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(PathBuf::from);
        let overwrite = args
            .get("overwrite")
            .and_then(Json::as_bool)
            .unwrap_or(false);
        let store_in_cache = args.get("cache").and_then(Json::as_bool).unwrap_or(false);
        let should_open = args.get("open").and_then(Json::as_bool).unwrap_or(false);

        let report = unfold_capsule(target, out_dir.as_deref(), overwrite, store_in_cache)
            .map_err(|m| json!({ "message": m }))?;

        let mut out = json!({
            "ok": true,
            "action": "unfold",
            "dir": report.dir.display().to_string(),
            "root_scene": report.root_scene.display().to_string(),
            "files": report.files,
            "file_count": report.files.len(),
            "capsule": capsule_trust_json(&report.trust, None),
            "installed_packages": report.installed_packages,
            "missing_packages": report.missing_packages,
            "zero_trust": report.zero_trust_passed,
            "zero_trust_note": report.zero_trust_note,
        });
        if let Some(c) = &report.cached_path {
            out["cached_path"] = json!(c.display().to_string());
        }
        if should_open {
            let opened = self.call_open(&json!({
                "scene": report.root_scene.display().to_string(),
            }))?;
            out["opened"] = opened;
        }
        Ok(out)
    }

    fn call_capsule_pack(&mut self, args: &Json) -> Result<Json, Json> {
        let Some(key_str) = args
            .get("key")
            .and_then(Json::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        else {
            return Err(json!({
                "message": "`capsule` action `pack` requires `key` path to a `.pqkey` file",
            }));
        };
        let key_path = PathBuf::from(key_str);
        let key_text = std::fs::read_to_string(&key_path)
            .map_err(|e| json!({ "message": format!("{}: {e}", key_path.display()) }))?;
        let keypair = PqKeyPair::decode_keyfile(&key_text)
            .map_err(|e| json!({ "message": format!("{}: {e}", key_path.display()) }))?;

        let explicit_scene = args
            .get("scene")
            .and_then(Json::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(PathBuf::from);
        let explicit_universe = args
            .get("universe")
            .and_then(Json::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
        if explicit_scene.is_some() && explicit_universe.is_some() {
            return Err(json!({
                "message": "cannot combine `scene` and `universe` on `capsule` action `pack`",
            }));
        }
        let explicit_title = args
            .get("title")
            .and_then(Json::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
        let explicit_parent = match args
            .get("parent")
            .and_then(Json::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            Some(raw) => Some(parse_parent_world_hash(raw).map_err(|m| json!({ "message": m }))?),
            None => None,
        };
        let include_sources = args
            .get("include_sources")
            .and_then(Json::as_bool)
            .unwrap_or(true);
        let include_proofs = args
            .get("include_proofs")
            .and_then(Json::as_bool)
            .unwrap_or(true);
        let strip_symbols = args
            .get("strip_symbols")
            .and_then(Json::as_bool)
            .unwrap_or(false);
        let pack_options = CapsulePackOptions {
            include_sources: include_sources && !strip_symbols,
            include_proofs,
            strip_symbols,
        };
        let store_in_cache = args.get("cache").and_then(Json::as_bool).unwrap_or(false);
        let explicit_out = args
            .get("out")
            .and_then(Json::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(PathBuf::from);

        enum PackOrigin {
            OfflineScene,
            LiveLocal,
            Branch,
            Attached { root: String },
        }

        let (encoded, resolved_out, origin_kind) = if let Some(scene_path) = explicit_scene {
            let under = self.base_options.store();
            let built = Session::build("cpu", Limits::default(), Wait::blocking())
                .map_err(|why| json!({ "message": format!("{}: {why}", scene_path.display()) }))?;
            let mut session = Session::open_in(under, &scene_path, None, built.runtime);
            session.start_from_nothing_saved();
            let events = session.sync();
            for event in &events {
                match event {
                    Event::SceneRejected(error) => {
                        return Err(
                            json!({ "message": format!("{}: {error}", scene_path.display()) }),
                        );
                    }
                    Event::Rejected { path, error } => {
                        return Err(json!({ "message": format!("{}: {error}", path.display()) }));
                    }
                    _ => {}
                }
            }
            if session.graph().is_none() {
                return Err(json!({
                    "message": format!("{}: scene did not load", scene_path.display()),
                }));
            }
            let cap = session
                .pack_capsule_with_options(
                    explicit_title.as_deref(),
                    explicit_parent,
                    pack_options,
                    Vec::new(),
                    &keypair,
                )
                .map_err(|m| json!({ "message": m }))?;
            let out = explicit_out.unwrap_or_else(|| default_out_for_scene(&scene_path));
            (cap.encode(), out, PackOrigin::OfflineScene)
        } else {
            let explicit_title_was_given = explicit_title.is_some();
            let default_title = explicit_title.clone().or_else(|| {
                explicit_universe
                    .is_none()
                    .then(|| {
                        self.active_capsule
                            .as_ref()
                            .map(|origin| origin.title.clone())
                    })
                    .flatten()
            });
            match &mut self.target {
                Target::Idle => {
                    return Err(json!({
                        "message": "`capsule` action `pack` needs an active session (call `open` or `new` first) or an explicit `scene` path",
                    }));
                }
                Target::Local(session) => {
                    if let Some(branch) = explicit_universe.as_deref() {
                        let packed = session
                            .with_universe(branch, false, |s| {
                                if s.capsule_trust().is_some() && s.forked_from().is_none() {
                                    return Err(json!({
                                        "message": format!(
                                            "universe `{branch}` is a read-only compiled capsule bundle (not forked); fork it first to pack edits"
                                        ),
                                    }));
                                }
                                let cap = s
                                    .pack_capsule_with_options(
                                        explicit_title.as_deref(),
                                        explicit_parent,
                                        pack_options,
                                        Vec::new(),
                                        &keypair,
                                    )
                                    .map_err(|m| json!({ "message": m }))?;
                                Ok(cap.encode())
                            })
                            .map_err(|m| json!({ "message": m }))??;
                        let out = explicit_out.unwrap_or_else(|| default_out_for_branch(branch));
                        (packed, out, PackOrigin::Branch)
                    } else {
                        if session.capsule_trust().is_some() && session.forked_from().is_none() {
                            return Err(json!({
                                "message": "active session is a read-only compiled capsule bundle (not forked); pass `scene` or open a forkable `.entc` without `fork: false` to pack edits",
                            }));
                        }
                        let cap = session
                            .pack_capsule_with_options(
                                default_title.as_deref(),
                                explicit_parent,
                                pack_options,
                                Vec::new(),
                                &keypair,
                            )
                            .map_err(|m| json!({ "message": m }))?;
                        let out = explicit_out
                            .or_else(|| {
                                self.active_capsule
                                    .as_ref()
                                    .and_then(|o| o.local_path.clone())
                            })
                            .unwrap_or_else(|| default_out_for_scene(session.root()));
                        (cap.encode(), out, PackOrigin::LiveLocal)
                    }
                }
                Target::Attached(remote) => {
                    let mut doc_req = json!({ "all": true, "include_published": true });
                    let mut status_req = json!({});
                    if let Some(branch) = &explicit_universe {
                        doc_req["universe"] = json!(branch);
                        status_req["universe"] = json!(branch);
                    }
                    let snap = remote.send("document", &doc_req)?;
                    let status = remote.send("status", &status_req)?;
                    let root_str = snap
                        .get("root")
                        .and_then(Json::as_str)
                        .unwrap_or("world.esn")
                        .to_owned();
                    let same_attached_origin = if explicit_universe.is_some() {
                        None
                    } else {
                        self.active_capsule
                            .as_ref()
                            .filter(|o| o.attached_root.as_deref() == Some(root_str.as_str()))
                    };
                    let chained_parent = same_attached_origin.and_then(|o| o.world_hash);
                    let inherited_parent = match status.get("forked_from").and_then(Json::as_str) {
                        Some(raw) => Some(
                            parse_parent_world_hash(raw).map_err(|m| json!({ "message": m }))?,
                        ),
                        None => None,
                    };
                    let parent = explicit_parent.or(chained_parent).or(inherited_parent);
                    let effective_title = default_title
                        .filter(|_| explicit_title_was_given || same_attached_origin.is_some());
                    let root_rel = snap
                        .get("root_relative")
                        .and_then(Json::as_str)
                        .unwrap_or("scene.esn");
                    let root_clean =
                        clean_source_path(root_rel).map_err(|m| json!({ "message": m }))?;
                    // Preserve the on-disk scene directory whenever it actually exists
                    // on disk (including `--overlay` sessions over local projects) so
                    // sibling binary assets and fonts resolve cleanly under `Kept`.
                    let disk_home = Path::new(&root_str)
                        .parent()
                        .filter(|p| !p.as_os_str().is_empty() && p.is_dir())
                        .map(Path::to_path_buf);
                    let base_dir = disk_home.unwrap_or_else(|| PathBuf::from("__mcp_pack__"));
                    let kept = Arc::new(Kept::new(self.base_options.store()));
                    let mut written_docs = 0usize;
                    if let Some(arr) = snap.get("documents").and_then(Json::as_array) {
                        for doc in arr {
                            let Some(rel) = doc
                                .get("path")
                                .or_else(|| doc.get("relative"))
                                .and_then(Json::as_str)
                            else {
                                continue;
                            };
                            let Some(text) = doc.get("text").and_then(Json::as_str) else {
                                continue;
                            };
                            let clean =
                                clean_source_path(rel).map_err(|m| json!({ "message": m }))?;
                            let dest = base_dir.join(&clean);
                            Store::write(kept.as_ref(), &dest, text.as_bytes())
                                .map_err(|e| json!({ "message": format!("{clean}: {e}") }))?;
                            written_docs += 1;
                        }
                    }
                    if written_docs == 0 {
                        return Err(json!({
                            "message": "attached session returned no packable source documents (cannot pack a read-only `--no-source` capsule)",
                        }));
                    }
                    if let Some(arr) = snap.get("editable_inputs").and_then(Json::as_array) {
                        for doc in arr {
                            let Some(rel) = doc
                                .get("path")
                                .or_else(|| doc.get("relative"))
                                .and_then(Json::as_str)
                            else {
                                continue;
                            };
                            let Some(text) = doc.get("text").and_then(Json::as_str) else {
                                continue;
                            };
                            let clean =
                                clean_source_path(rel).map_err(|m| json!({ "message": m }))?;
                            let dest = base_dir.join(&clean);
                            Store::write(kept.as_ref(), &dest, text.as_bytes())
                                .map_err(|e| json!({ "message": format!("{clean}: {e}") }))?;
                        }
                    }
                    let root_path = base_dir.join(&root_clean);
                    let built = Session::build("cpu", Limits::default(), Wait::blocking())
                        .map_err(|m| json!({ "message": m }))?;
                    let mut tmp_session = Session::open_in(kept, &root_path, None, built.runtime);
                    tmp_session.start_from_nothing_saved();
                    let events = tmp_session.sync();
                    for event in &events {
                        match event {
                            Event::SceneRejected(err) => {
                                return Err(json!({ "message": err.to_string() }));
                            }
                            Event::Rejected { path, error } => {
                                return Err(
                                    json!({ "message": format!("{}: {error}", path.display()) }),
                                );
                            }
                            _ => {}
                        }
                    }
                    if tmp_session.graph().is_none() {
                        return Err(json!({
                            "message": "attached session scene did not load for capsule packing",
                        }));
                    }
                    let cap = tmp_session
                        .pack_capsule_with_options(
                            effective_title.as_deref(),
                            parent,
                            pack_options,
                            Vec::new(),
                            &keypair,
                        )
                        .map_err(|m| json!({ "message": m }))?;
                    let out = explicit_out
                        .or_else(|| explicit_universe.as_deref().map(default_out_for_branch))
                        .or_else(|| same_attached_origin.and_then(|o| o.local_path.clone()))
                        .unwrap_or_else(|| default_out_for_scene(Path::new(&root_str)));
                    let origin = if explicit_universe.is_some() {
                        PackOrigin::Branch
                    } else {
                        PackOrigin::Attached { root: root_str }
                    };
                    (cap.encode(), out, origin)
                }
            }
        };

        // Self-verify the signed wire bytes before touching disk.
        let mut verified = Capsule::verify(&encoded).map_err(|m| json!({ "message": m }))?;
        let policy = SandboxPolicy::zero_trust();
        let (zero_trust_passed, zero_trust_note) = match entelechy_session::capsule::enforce_limits(
            &policy,
            &mut verified,
            Limits::default(),
        ) {
            Ok(_) => (true, "passed".to_owned()),
            Err(why) => (false, why),
        };

        write_bytes_atomic(&resolved_out, &encoded).map_err(|m| json!({ "message": m }))?;
        let cached_path = if store_in_cache {
            Some(cache_put(&verified, &encoded).map_err(|m| json!({ "message": m }))?)
        } else {
            None
        };

        // Chain lineage forward on live local and attached sessions so subsequent
        // edits naturally reference the newly sealed world hash as their parent.
        match origin_kind {
            PackOrigin::LiveLocal => {
                if let Target::Local(session) = &mut self.target {
                    session.set_forked_from(Some(verified.trust.world_hash));
                    self.active_capsule = Some(ActiveCapsuleOrigin {
                        local_path: Some(resolved_out.clone()),
                        title: verified.trust.title.clone(),
                        world_hash: Some(verified.trust.world_hash),
                        attached_root: None,
                    });
                }
            }
            PackOrigin::Attached { root } => {
                self.active_capsule = Some(ActiveCapsuleOrigin {
                    local_path: Some(resolved_out.clone()),
                    title: verified.trust.title.clone(),
                    world_hash: Some(verified.trust.world_hash),
                    attached_root: Some(root),
                });
            }
            PackOrigin::OfflineScene | PackOrigin::Branch => {}
        }

        let mut out = json!({
            "ok": true,
            "action": "pack",
            "verified": true,
            "out": resolved_out.display().to_string(),
            "bytes": encoded.len(),
            "zero_trust": zero_trust_passed,
            "zero_trust_note": zero_trust_note,
            "capsule": capsule_trust_json(&verified.trust, None),
        });
        if let Some(branch) = &explicit_universe {
            out["universe"] = json!(branch);
        }
        if let Some(c) = &cached_path {
            out["cached_path"] = json!(c.display().to_string());
        }
        Ok(out)
    }
}

/// Returns `Some(local_path)` when `target` names a local `.entc` file path
/// (as opposed to a remote `http(s)://` URL or `ent://` URI).
pub(crate) fn local_capsule_path(target: &str) -> Option<PathBuf> {
    match WorldUri::parse(target).ok()? {
        WorldUri::Local(path) => Some(path),
        WorldUri::Ent { .. } | WorldUri::Http(_) => None,
    }
}

fn default_out_for_branch(branch: &str) -> PathBuf {
    let clean: String = branch
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '_' | '-') {
                c
            } else {
                '_'
            }
        })
        .collect();
    let stem = clean.trim_matches('_');
    let stem = if stem.is_empty() { "world" } else { stem };
    PathBuf::from(format!("{stem}.entc"))
}

fn default_out_for_scene(scene: &Path) -> PathBuf {
    let stem = scene
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| *s != "scene")
        .or_else(|| {
            scene
                .parent()
                .and_then(|p| p.file_name())
                .and_then(|s| s.to_str())
        })
        .unwrap_or("world");
    PathBuf::from(format!("{stem}.entc"))
}
