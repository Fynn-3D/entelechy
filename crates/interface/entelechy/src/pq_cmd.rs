//! CLI handlers for Post-Quantum Entelechy World Protocol (`PQ-EWP`) commands:
//! `keygen`, `capsule`, `unfold`, `verify`, `install`, and `attest`.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use entelechy_session::capsule::attest::{
    ExecutionAttestation, attest_replay, verify_replay_attestation,
};
use entelechy_session::capsule::transport::{
    FetchOutcome, PackageUri, WorldUri, cache_put, fetch_capsule, fetch_package, pkg_cache_get,
    pkg_cache_put,
};
use entelechy_session::capsule::{
    CAPSULE_SIGN_CTX, Capsule, CapsulePackOptions, CapsuleTrust, PackageArchive, SandboxPolicy,
    clean_source_path, is_capsule_bytes, is_package_archive_bytes,
};
use entelechy_session::pq::{PqKeyPair, SuiteId, decode_hex, encode_hex};
use entelechy_session::{Event, Limits, Session, SessionOptions, Wait};

/// Writes `bytes` to `path` atomically via a sibling temporary file and rename
/// so in-place `.entc` re-folds never leave half-written files on disk.
pub fn write_bytes_atomic(path: &Path, bytes: &[u8]) -> Result<(), String> {
    write_bytes_atomic_with_mode(path, bytes, false)
}

/// Writes sensitive key material (`bytes`) to `path` atomically, creating the
/// temporary file with mode `0o600` on Unix before writing any secret bytes.
pub fn write_secret_bytes_atomic(path: &Path, bytes: &[u8]) -> Result<(), String> {
    write_bytes_atomic_with_mode(path, bytes, true)
}

fn write_bytes_atomic_with_mode(
    path: &Path,
    bytes: &[u8],
    #[cfg_attr(not(unix), allow(unused_variables))] secret: bool,
) -> Result<(), String> {
    use std::io::Write;

    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
    }
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("capsule.entc");
    let pid = std::process::id();
    let mut attempt = 0u32;
    let (tmp, mut file) = loop {
        let candidate = path.with_file_name(format!(".{file_name}.tmp-{pid}-{nanos}-{attempt}"));
        let mut opts = std::fs::OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        if secret {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        match opts.open(&candidate) {
            Ok(f) => break (candidate, f),
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists && attempt < 64 => {
                attempt += 1;
            }
            Err(err) => return Err(format!("{}: {err}", candidate.display())),
        }
    };
    let write_res = (|| -> Result<(), String> {
        #[cfg(unix)]
        if secret {
            use std::os::unix::fs::PermissionsExt;
            file.set_permissions(std::fs::Permissions::from_mode(0o600))
                .map_err(|e| format!("{}: {e}", tmp.display()))?;
        }
        file.write_all(bytes)
            .and_then(|()| file.flush())
            .map_err(|e| format!("{}: {e}", tmp.display()))?;
        Ok(())
    })();
    drop(file);
    if let Err(err) = write_res {
        let _ = std::fs::remove_file(&tmp);
        return Err(err);
    }
    if let Err(err) = std::fs::rename(&tmp, path) {
        let _ = std::fs::remove_file(&tmp);
        return Err(format!("{}: {err}", path.display()));
    }
    Ok(())
}

/// Parses a 64-character hex parent `world_hash` (with or without `ent://` prefix).
pub fn parse_parent_world_hash(raw: &str) -> Result<[u8; 32], String> {
    let cleaned = raw.trim().strip_prefix("ent://").unwrap_or(raw.trim());
    let decoded = decode_hex(cleaned).map_err(|e| format!("invalid parent hash `{raw}`: {e}"))?;
    if decoded.len() != 32 {
        return Err(format!(
            "parent hash must be a 64-character hex world hash, got {} bytes",
            decoded.len()
        ));
    }
    let mut arr = [0u8; 32];
    arr.copy_from_slice(&decoded);
    Ok(arr)
}

/// Generates a fresh Post-Quantum keypair using the host OS CSPRNG
/// (`/dev/urandom` on Unix, `BCryptGenRandom` via `getrandom` on Windows) and
/// wipes any temporary seed buffer immediately after derivation.
pub fn generate_os_keypair(suite: SuiteId) -> Result<PqKeyPair, String> {
    #[cfg(windows)]
    {
        let mut seed = vec![0u8; suite.seed_bytes()];
        getrandom::fill(&mut seed)
            .map_err(|e| format!("failed to obtain Windows OS cryptographic entropy: {e}"))?;
        let res = PqKeyPair::from_seed_slice(suite, &seed);
        entelechy_session::pq::zeroize_bytes(&mut seed);
        res
    }
    #[cfg(not(windows))]
    {
        PqKeyPair::generate(suite)
    }
}

/// Runs `entelechy keygen [--suite <name>] [--out <file.pqkey>]`.
pub fn keygen(args: &[String]) -> Result<(), String> {
    let mut suite = SuiteId::MlDsa65;
    let mut out: Option<PathBuf> = None;
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--suite" => {
                let name = iter.next().ok_or_else(|| {
                    "--suite needs ml-dsa-65, slh-dsa-128s, or slh-dsa-128f".to_owned()
                })?;
                suite = SuiteId::parse(name).ok_or_else(|| {
                    format!(
                        "unknown PQ suite `{name}` (expected ml-dsa-65, slh-dsa-128s, or slh-dsa-128f)"
                    )
                })?;
            }
            "--out" => {
                let path = iter
                    .next()
                    .ok_or_else(|| "--out needs a file path".to_owned())?;
                let p = PathBuf::from(path);
                if p.extension()
                    .and_then(|e| e.to_str())
                    .is_none_or(|e| !e.eq_ignore_ascii_case("pqkey"))
                {
                    return Err(format!(
                        "--out for keygen must end with `.pqkey`, found `{path}`"
                    ));
                }
                out = Some(p);
            }
            other => return Err(format!("unexpected argument `{other}`")),
        }
    }

    let kp = generate_os_keypair(suite)?;
    let mut encoded = kp.encode_keyfile().into_bytes();
    let write_res = if let Some(path) = out {
        let r = write_secret_bytes_atomic(&path, &encoded);
        if r.is_ok() {
            println!("suite:       {} ({})", kp.suite.name(), kp.suite.standard());
            println!("fingerprint: {}", kp.public.fingerprint());
            println!("public-key:  {}", kp.public.encode_text());
            println!("wrote:       {}", path.display());
        }
        r
    } else {
        eprintln!(
            "generated {} ({}) keypair · fingerprint {}",
            kp.suite.name(),
            kp.suite.standard(),
            kp.public.fingerprint()
        );
        let text = std::str::from_utf8(&encoded).expect("keyfile is valid UTF-8");
        print!("{text}");
        Ok(())
    };
    entelechy_session::pq::zeroize_bytes(&mut encoded);
    write_res
}

/// Runs `entelechy capsule <scene.esn> --key <file.pqkey> [--out <world.entc>] ...`.
pub fn capsule(args: &[String]) -> Result<(), String> {
    let mut scene: Option<PathBuf> = None;
    let mut key_path: Option<PathBuf> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut parent_hash: Option<[u8; 32]> = None;
    let mut title: Option<String> = None;
    let mut include_sources = true;
    let mut include_proofs = true;
    let mut strip_symbols = false;
    let mut store_in_cache = false;

    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--key" => {
                let path = iter
                    .next()
                    .ok_or_else(|| "--key needs a .pqkey file path".to_owned())?;
                key_path = Some(PathBuf::from(path));
            }
            "--out" => {
                let path = iter
                    .next()
                    .ok_or_else(|| "--out needs a .entc file path".to_owned())?;
                out_path = Some(PathBuf::from(path));
            }
            "--parent" => {
                let hex = iter
                    .next()
                    .ok_or_else(|| "--parent needs a 64-character hex world hash".to_owned())?;
                parent_hash = Some(parse_parent_world_hash(hex)?);
            }
            "--title" => {
                let t = iter
                    .next()
                    .ok_or_else(|| "--title needs a world title".to_owned())?;
                title = Some(t.clone());
            }
            "--no-source" => include_sources = false,
            "--no-proofs" => include_proofs = false,
            "--strip-symbols" => {
                strip_symbols = true;
                include_sources = false;
            }
            "--cache" => store_in_cache = true,
            other if !other.starts_with("--") => {
                if scene.is_some() {
                    return Err(format!("capsule takes one scene, found extra `{other}`"));
                }
                scene = Some(PathBuf::from(other));
            }
            other => return Err(format!("unexpected argument `{other}`")),
        }
    }

    let scene = scene.ok_or_else(|| "capsule needs a `<scene.esn>` path".to_owned())?;
    let key_path = key_path.ok_or_else(|| "capsule requires `--key <file.pqkey>`".to_owned())?;
    let key_text =
        std::fs::read_to_string(&key_path).map_err(|e| format!("{}: {e}", key_path.display()))?;
    let keypair =
        PqKeyPair::decode_keyfile(&key_text).map_err(|e| format!("{}: {e}", key_path.display()))?;

    let under = SessionOptions::from_environment().store();
    let built = Session::build("cpu", Limits::default(), Wait::blocking())
        .map_err(|why| format!("{}: {why}", scene.display()))?;
    let mut session = Session::open_in(Arc::clone(&under), &scene, None, built.runtime);
    session.start_from_nothing_saved();
    let events = session.sync();
    for event in &events {
        match event {
            Event::SceneRejected(error) => return Err(format!("{}: {error}", scene.display())),
            Event::Rejected { path, error } => {
                return Err(format!("{}: {error}", path.display()));
            }
            _ => {}
        }
    }
    if session.graph().is_none() {
        return Err(format!("{}: scene did not load", scene.display()));
    }

    let cap = session.pack_capsule_with_options(
        title.as_deref(),
        parent_hash,
        CapsulePackOptions {
            include_sources,
            include_proofs,
            strip_symbols,
        },
        Vec::new(),
        &keypair,
    )?;
    let encoded = cap.encode();
    // Self-check before writing to disk.
    let verified = Capsule::verify(&encoded)?;

    let out = out_path.unwrap_or_else(|| default_capsule_out(&scene));
    write_bytes_atomic(&out, &encoded)?;

    let cached_at = if store_in_cache {
        Some(cache_put(&verified, &encoded)?)
    } else {
        None
    };

    println!("title:       {}", verified.trust.title);
    println!(
        "suite:       {} ({})",
        verified.trust.suite.name(),
        verified.trust.suite.standard()
    );
    println!("author:      {}", verified.trust.author_fingerprint);
    println!("world-hash:  {}", verified.trust.world_hash_hex());
    println!("uri:         ent://{}", verified.trust.world_hash_hex());
    if let Some(parent) = verified.trust.parent_world_hash_hex() {
        println!("parent:      ent://{parent}");
    }
    println!("modules:     {}", verified.trust.ir_hashes.len());
    println!("proofs:      {}", verified.trust.proofs.len());
    if !verified.trust.packages.is_empty() {
        println!("packages:    {}", verified.trust.packages.len());
        for pkg in &verified.trust.packages {
            let author = pkg
                .author_fingerprint()
                .map(|fp| format!(" ({fp})"))
                .unwrap_or_default();
            println!("  pkg: {}@{} {}{author}", pkg.name, pkg.edition, pkg.uri());
        }
    }
    println!("capabilities:{}", format_list(&verified.trust.capabilities));
    println!("max-budget:  {}", verified.trust.max_budget);
    println!(
        "forkable:    {} ({} source files)",
        verified.trust.forkable, verified.trust.source_count
    );
    if strip_symbols {
        println!("stripped:    true (internal IR/graph symbols anonymized)");
    }
    println!("bytes:       {}", encoded.len());
    println!("wrote:       {}", out.display());
    if let Some(c) = cached_at {
        println!("cached:      {}", c.display());
    }
    Ok(())
}

fn default_capsule_out(scene: &Path) -> PathBuf {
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

/// Runs `entelechy verify <capsule.entc|pkg.entpkg|ent://hash|entpkg://hash|http(s)://...|file.entattest> ...`.
pub fn verify(args: &[String]) -> Result<(), String> {
    let mut target: Option<String> = None;
    let mut replay_path: Option<PathBuf> = None;
    let mut backend = "jit".to_owned();
    let mut as_json = false;
    let mut store_in_cache = false;

    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--replay" => {
                let p = iter
                    .next()
                    .ok_or_else(|| "--replay needs a .replay path".to_owned())?;
                replay_path = Some(PathBuf::from(p));
            }
            "--backend" => {
                let b = iter
                    .next()
                    .ok_or_else(|| "--backend needs jit, native, or cpu".to_owned())?;
                if !matches!(b.as_str(), "jit" | "native" | "cpu") {
                    return Err(format!(
                        "--backend for deterministic verification must be `jit`, `native`, or `cpu`, got `{b}`"
                    ));
                }
                backend = b.clone();
            }
            "--json" => as_json = true,
            "--cache" => store_in_cache = true,
            other if !other.starts_with("--") => {
                if target.is_some() {
                    return Err(format!("verify takes one target, found extra `{other}`"));
                }
                target = Some(other.to_owned());
            }
            other => return Err(format!("unexpected argument `{other}`")),
        }
    }

    let target = target.ok_or_else(|| {
        "verify needs a `<world.entc>`, `<pkg.entpkg>`, `ent://<hash>`, `entpkg://<hash>`, `http(s)://...`, or `<file.entattest>`"
            .to_owned()
    })?;

    let bytes = if PackageUri::is_package_target(&target) {
        let uri = PackageUri::parse(&target)?;
        match fetch_package(&uri)? {
            FetchOutcome::Ready(bytes) => bytes,
            FetchOutcome::PaymentRequired(challenge) => {
                return Err(challenge.summary());
            }
        }
    } else {
        let uri = WorldUri::parse(&target)?;
        match fetch_capsule(&uri)? {
            FetchOutcome::Ready(bytes) => bytes,
            FetchOutcome::PaymentRequired(challenge) => {
                return Err(challenge.summary());
            }
        }
    };

    if is_package_archive_bytes(&bytes) {
        if replay_path.is_some() {
            return Err("--replay applies to `.entattest` files, not `.entpkg` packages".into());
        }
        let verified = PackageArchive::verify(&bytes)?;
        let (cached_hash, cached_shelf) = if store_in_cache {
            let (h, s) = pkg_cache_put(&verified, &bytes)?;
            (Some(h), s)
        } else {
            (None, None)
        };
        let t = &verified.trust;
        let mut trust_notes: Vec<String> = Vec::new();
        if !t.is_signed() {
            trust_notes.push(
                "package is unsigned (integrity verified by hash only, not author signature)"
                    .to_owned(),
            );
        }
        let clean = trust_notes.is_empty();
        if as_json {
            let mut obj = serde_json::json!({
                "kind": "package",
                "verified": true,
                "clean": clean,
                "trust_notes": trust_notes,
                "format_version": t.format_version,
                "name": t.name,
                "edition": t.edition,
                "language": t.language,
                "ir": t.ir,
                "pkg_hash": t.pkg_hash_hex(),
                "uri": t.uri(),
                "capabilities": t.capabilities,
                "file_count": t.file_count,
                "compressed": t.compressed,
                "signed": t.is_signed(),
                "suite": t.suite.map(|s| s.name()),
                "standard": t.suite.map(|s| s.standard()),
                "author_fingerprint": t.author_fingerprint,
                "author_pubkey": t.author_pubkey.as_ref().map(|pk| pk.encode_text()),
            });
            if let Some(p) = &cached_hash {
                obj["cached_path"] = serde_json::json!(p.display().to_string());
            }
            if let Some(s) = &cached_shelf {
                obj["cached_shelf"] = serde_json::json!(s.display().to_string());
            }
            println!(
                "{}",
                serde_json::to_string_pretty(&obj).map_err(|e| e.to_string())?
            );
        } else {
            if t.is_signed() {
                println!("VERIFIED PQ CAPABILITY PACKAGE");
            } else {
                println!("VERIFIED CAPABILITY PACKAGE (UNSIGNED)");
            }
            if !t.name.is_empty() {
                println!("package:      {}@{}", t.name, t.edition);
            }
            println!("format:       v{}", t.format_version);
            println!("pkg-hash:     {}", t.pkg_hash_hex());
            println!("uri:          {}", t.uri());
            if let (Some(suite), Some(fp)) = (t.suite, &t.author_fingerprint) {
                println!("suite:        {} ({})", suite.name(), suite.standard());
                println!("author:       {fp}");
            }
            if t.language > 0 || t.ir > 0 {
                println!("requires-ver: language {}, ir {}", t.language, t.ir);
            }
            println!("capabilities:{}", format_list(&t.capabilities));
            println!("files:        {}", t.file_count);
            println!("compressed:   {}", t.compressed);
            println!("clean:        {clean}");
            for note in &trust_notes {
                println!("  trust-note: {note}");
            }
            if let Some(p) = &cached_hash {
                println!("cached-hash:  {}", p.display());
            }
            if let Some(s) = &cached_shelf {
                println!("cached-shelf: {}", s.display());
            }
        }
        return Ok(());
    }

    if is_capsule_bytes(&bytes) {
        if replay_path.is_some() {
            return Err("--replay applies to `.entattest` files, not `.entc` capsules".into());
        }
        let mut verified = Capsule::verify(&bytes)?;
        let cached_at = if store_in_cache {
            Some(cache_put(&verified, &bytes)?)
        } else {
            None
        };
        let policy = SandboxPolicy::zero_trust();
        let zero_trust_check =
            entelechy_session::capsule::enforce_limits(&policy, &mut verified, Limits::default());
        let (zero_trust_ok, zero_trust_note) = match zero_trust_check {
            Ok(_) => (true, "passed".to_owned()),
            Err(why) => (false, why),
        };
        let t = &verified.trust;
        let mut trust_notes: Vec<String> = Vec::new();
        if !zero_trust_ok {
            trust_notes.push(format!("zero-trust sandbox failed: {zero_trust_note}"));
        }
        let proved_kernels: std::collections::BTreeSet<&str> = t
            .proofs
            .iter()
            .filter(|p| p.kind == entelechy_session::capsule::IR_PROOF_KIND)
            .map(|p| p.kernel_id.as_str())
            .collect();
        let missing_proofs = t
            .ir_hashes
            .iter()
            .filter(|(k, _)| !proved_kernels.contains(k.as_str()))
            .count();
        if missing_proofs > 0 {
            trust_notes.push(format!(
                "{missing_proofs} kernel(s) lack IR proof certificates"
            ));
        }
        for p in &t.proofs {
            if p.summary.contains("=unknown") || p.summary.contains("=disproved") {
                trust_notes.push(format!(
                    "kernel {} has non-proved certificate ({})",
                    p.kernel_id, p.summary
                ));
            }
        }
        for pkg in &t.packages {
            if pkg.author_pubkey.is_none() {
                trust_notes.push(format!(
                    "dependency package {}@{} is unsigned",
                    pkg.name, pkg.edition
                ));
            }
        }
        let clean = trust_notes.is_empty();
        if as_json {
            let ir_map: serde_json::Map<String, serde_json::Value> = t
                .ir_hashes
                .iter()
                .map(|(k, v)| (k.clone(), serde_json::Value::String(v.to_hex())))
                .collect();
            let proofs_json: Vec<serde_json::Value> = t
                .proofs
                .iter()
                .map(|p| {
                    let mut entry = serde_json::json!({
                        "kernel_id": p.kernel_id,
                        "kind": p.kind,
                        "summary": p.summary,
                        "digest": encode_hex(&p.digest),
                    });
                    if let Some(detail) = proof_unknown_detail(&verified.bundle.modules, p) {
                        entry["detail"] = serde_json::Value::String(detail);
                    }
                    entry
                })
                .collect();
            let packages_json: Vec<serde_json::Value> = t
                .packages
                .iter()
                .map(|p| {
                    serde_json::json!({
                        "name": p.name,
                        "edition": p.edition,
                        "pkg_hash": p.pkg_hash_hex(),
                        "uri": p.uri(),
                        "author_fingerprint": p.author_fingerprint(),
                        "author_pubkey": p.author_pubkey.as_ref().map(|pk| pk.encode_text()),
                    })
                })
                .collect();
            let mut obj = serde_json::json!({
                "kind": "capsule",
                "verified": true,
                "clean": clean,
                "trust_notes": trust_notes,
                "suite": t.suite.name(),
                "standard": t.suite.standard(),
                "author_fingerprint": t.author_fingerprint,
                "author_pubkey": t.author_pubkey.encode_text(),
                "title": t.title,
                "world_hash": t.world_hash_hex(),
                "uri": format!("ent://{}", t.world_hash_hex()),
                "parent_world_hash": t.parent_world_hash_hex(),
                "ir_hashes": ir_map,
                "capabilities": t.capabilities,
                "max_budget": t.max_budget,
                "proof_count": t.proofs.len(),
                "proofs": proofs_json,
                "packages": packages_json,
                "forkable": t.forkable,
                "source_count": t.source_count,
                "zero_trust_ok": zero_trust_ok,
                "zero_trust_note": zero_trust_note,
            });
            if let Some(c) = &cached_at {
                obj["cached_path"] = serde_json::json!(c.display().to_string());
            }
            println!(
                "{}",
                serde_json::to_string_pretty(&obj).map_err(|e| e.to_string())?
            );
        } else {
            println!("VERIFIED PQ WORLD CAPSULE");
            println!("title:        {}", t.title);
            println!("suite:        {} ({})", t.suite.name(), t.suite.standard());
            println!("author:       {}", t.author_fingerprint);
            println!("world-hash:   {}", t.world_hash_hex());
            println!("uri:          ent://{}", t.world_hash_hex());
            if let Some(parent) = t.parent_world_hash_hex() {
                println!("parent:       ent://{parent}");
            }
            println!("capabilities:{}", format_list(&t.capabilities));
            println!("max-budget:   {}", t.max_budget);
            println!("ir-modules:   {}", t.ir_hashes.len());
            for (id, ir) in &t.ir_hashes {
                println!("  ir: {id} {}", ir.to_hex());
            }
            if !t.proofs.is_empty() {
                println!("proofs:       {}", t.proofs.len());
                for p in &t.proofs {
                    println!("  proof: {} [{}] {}", p.kernel_id, p.kind, p.summary);
                    if let Some(detail) = proof_unknown_detail(&verified.bundle.modules, p) {
                        println!("    note: {detail}");
                    }
                }
            }
            if !t.packages.is_empty() {
                println!("packages:     {}", t.packages.len());
                for pkg in &t.packages {
                    let author = pkg
                        .author_fingerprint()
                        .map(|fp| format!(" ({fp})"))
                        .unwrap_or_default();
                    println!("  pkg: {}@{} {}{author}", pkg.name, pkg.edition, pkg.uri());
                }
            }
            println!("forkable:     {} ({} sources)", t.forkable, t.source_count);
            println!("zero-trust:   {zero_trust_note}");
            println!("clean:        {clean}");
            for note in &trust_notes {
                println!("  trust-note: {note}");
            }
            if let Some(c) = &cached_at {
                println!("cached:       {}", c.display());
            }
        }
        return Ok(());
    }

    if store_in_cache {
        return Err(
            "--cache applies to `.entc` capsules and `.entpkg` packages, not `.entattest` files"
                .into(),
        );
    }

    // Otherwise check whether the file is a `.entattest` text attestation.
    let text = std::str::from_utf8(&bytes).map_err(|_| {
        "file is not an Entelechy `.entc` capsule, `.entpkg` package, or `.entattest` attestation"
            .to_owned()
    })?;
    if !ExecutionAttestation::is_attestation_text(text) {
        return Err(
            "file is not an Entelechy `.entc` capsule, `.entpkg` package, or `.entattest` attestation"
                .into(),
        );
    }

    let attest = ExecutionAttestation::decode_text(text)?;
    attest.verify_signature()?;

    let reexecuted = if let Some(replay) = &replay_path {
        Some(verify_replay_attestation(&attest, replay, &backend)?)
    } else {
        None
    };

    let mut trust_notes: Vec<String> = Vec::new();
    if reexecuted.is_none() {
        trust_notes.push(
            "signature verified only; pass --replay <file.replay> to re-execute and verify output digest"
                .to_owned(),
        );
    }
    let clean = trust_notes.is_empty();

    if as_json {
        let obj = serde_json::json!({
            "kind": "attestation",
            "signature_verified": true,
            "reexecution_verified": reexecuted.is_some(),
            "clean": clean,
            "trust_notes": trust_notes,
            "verified_backend": reexecuted.as_ref().map(|r| r.verified_backend.as_str()),
            "suite": attest.suite.name(),
            "standard": attest.suite.standard(),
            "author_fingerprint": attest.author_pubkey.fingerprint(),
            "world_hash": encode_hex(&attest.world_hash),
            "replay_hash": encode_hex(&attest.replay_hash),
            "frames": attest.frames,
            "attested_backend": attest.backend,
            "end_state_hash": encode_hex(&attest.end_state_hash),
            "ir_modules": attest.ir_hashes.len(),
        });
        println!(
            "{}",
            serde_json::to_string_pretty(&obj).map_err(|e| e.to_string())?
        );
    } else {
        if let Some(res) = reexecuted {
            println!(
                "VERIFIED PQ EXECUTION ATTESTATION (signature + bit-exact `{}` re-execution)",
                res.verified_backend
            );
        } else {
            println!(
                "VERIFIED PQ EXECUTION ATTESTATION SIGNATURE (pass --replay <file.replay> to re-execute)"
            );
        }
        println!(
            "suite:          {} ({})",
            attest.suite.name(),
            attest.suite.standard()
        );
        println!("author:         {}", attest.author_pubkey.fingerprint());
        println!("world-hash:     {}", encode_hex(&attest.world_hash));
        println!("replay-hash:    {}", encode_hex(&attest.replay_hash));
        println!("frames:         {}", attest.frames);
        println!("backend:        {}", attest.backend);
        println!("end-state-hash: {}", encode_hex(&attest.end_state_hash));
        println!("ir-modules:     {}", attest.ir_hashes.len());
        println!("clean:          {clean}");
        for note in &trust_notes {
            println!("  trust-note:   {note}");
        }
    }
    Ok(())
}

/// Runs `entelechy attest <file.replay> --key <file.pqkey> [--out <file.entattest>] [--backend jit|cpu]`.
pub fn attest(args: &[String]) -> Result<(), String> {
    let mut replay: Option<PathBuf> = None;
    let mut key_path: Option<PathBuf> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut backend = "jit".to_owned();

    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--key" => {
                let p = iter
                    .next()
                    .ok_or_else(|| "--key needs a .pqkey file path".to_owned())?;
                key_path = Some(PathBuf::from(p));
            }
            "--out" => {
                let p = iter.next().ok_or_else(|| {
                    "--out needs a .entattest path (or `-` for stdout)".to_owned()
                })?;
                out_path = Some(PathBuf::from(p));
            }
            "--backend" => {
                let b = iter
                    .next()
                    .ok_or_else(|| "--backend needs jit, native, or cpu".to_owned())?;
                if !matches!(b.as_str(), "jit" | "native" | "cpu") {
                    return Err(format!(
                        "--backend for deterministic attestation must be `jit`, `native`, or `cpu`, got `{b}`"
                    ));
                }
                backend = b.clone();
            }
            other if !other.starts_with("--") => {
                if replay.is_some() {
                    return Err(format!("attest takes one replay, found extra `{other}`"));
                }
                replay = Some(PathBuf::from(other));
            }
            other => return Err(format!("unexpected argument `{other}`")),
        }
    }

    let replay = replay.ok_or_else(|| "attest needs a `<file.replay>` path".to_owned())?;
    let key_path = key_path.ok_or_else(|| "attest requires `--key <file.pqkey>`".to_owned())?;
    let key_text =
        std::fs::read_to_string(&key_path).map_err(|e| format!("{}: {e}", key_path.display()))?;
    let keypair =
        PqKeyPair::decode_keyfile(&key_text).map_err(|e| format!("{}: {e}", key_path.display()))?;

    let attestation = attest_replay(&replay, &keypair, &backend)?;
    let encoded = attestation.encode_text();

    let out = out_path.unwrap_or_else(|| {
        let mut p = replay.clone();
        p.set_extension("entattest");
        p
    });
    if out == Path::new("-") {
        print!("{encoded}");
    } else {
        if let Some(parent) = out.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
        }
        std::fs::write(&out, encoded.as_bytes()).map_err(|e| format!("{}: {e}", out.display()))?;
        println!(
            "suite:          {} ({})",
            attestation.suite.name(),
            attestation.suite.standard()
        );
        println!(
            "author:         {}",
            attestation.author_pubkey.fingerprint()
        );
        println!("world-hash:     {}", encode_hex(&attestation.world_hash));
        println!("replay-hash:    {}", encode_hex(&attestation.replay_hash));
        println!("frames:         {}", attestation.frames);
        println!("backend:        {}", attestation.backend);
        println!(
            "end-state-hash: {}",
            encode_hex(&attestation.end_state_hash)
        );
        println!("wrote:          {}", out.display());
    }
    Ok(())
}

/// Runs `entelechy install <pkg.entpkg|entpkg://hash|http(s)://...> [--json]`.
pub fn install(args: &[String]) -> Result<(), String> {
    let mut target: Option<String> = None;
    let mut as_json = false;

    for arg in args {
        match arg.as_str() {
            "--json" => as_json = true,
            other if !other.starts_with("--") => {
                if target.is_some() {
                    return Err(format!("install takes one target, found extra `{other}`"));
                }
                target = Some(other.to_owned());
            }
            other => return Err(format!("unexpected argument `{other}`")),
        }
    }

    let target = target.ok_or_else(|| {
        "install needs a `<pkg.entpkg>`, `entpkg://<hash>`, or `http(s)://...` target".to_owned()
    })?;

    let uri = PackageUri::parse(&target)?;
    let bytes = match fetch_package(&uri)? {
        FetchOutcome::Ready(bytes) => bytes,
        FetchOutcome::PaymentRequired(challenge) => return Err(challenge.summary()),
    };
    if !is_package_archive_bytes(&bytes) {
        return Err(format!(
            "`{target}` is not an Entelechy `.entpkg` capability package archive"
        ));
    }
    let verified = PackageArchive::verify(&bytes)?;
    if verified.trust.name.is_empty() {
        return Err(
            "cannot install an unnamed legacy v1 `.entpkg` archive; repack it with `entelechy pack`"
                .into(),
        );
    }

    let (cached_hash, cached_shelf) = pkg_cache_put(&verified, &bytes)?;
    let shelf = cached_shelf
        .ok_or_else(|| "installed package could not be mounted on the local shelf".to_owned())?;
    let t = &verified.trust;
    let use_stmt = format!("use \"{}.entpkg\";", t.name);

    if as_json {
        let obj = serde_json::json!({
            "kind": "package",
            "installed": true,
            "verified": true,
            "format_version": t.format_version,
            "name": t.name,
            "edition": t.edition,
            "language": t.language,
            "ir": t.ir,
            "pkg_hash": t.pkg_hash_hex(),
            "uri": t.uri(),
            "capabilities": t.capabilities,
            "file_count": t.file_count,
            "bytes": bytes.len(),
            "compressed": t.compressed,
            "signed": t.is_signed(),
            "suite": t.suite.map(|s| s.name()),
            "standard": t.suite.map(|s| s.standard()),
            "author_fingerprint": t.author_fingerprint,
            "author_pubkey": t.author_pubkey.as_ref().map(|pk| pk.encode_text()),
            "use": use_stmt,
            "cached_path": cached_hash.display().to_string(),
            "shelf_path": shelf.display().to_string(),
        });
        println!(
            "{}",
            serde_json::to_string_pretty(&obj).map_err(|e| e.to_string())?
        );
    } else {
        if t.is_signed() {
            println!("INSTALLED PQ CAPABILITY PACKAGE");
        } else {
            println!("INSTALLED CAPABILITY PACKAGE (UNSIGNED)");
        }
        println!("package:      {}@{}", t.name, t.edition);
        println!("pkg-hash:     {}", t.pkg_hash_hex());
        println!("uri:          {}", t.uri());
        if let (Some(suite), Some(fp)) = (t.suite, &t.author_fingerprint) {
            println!("suite:        {} ({})", suite.name(), suite.standard());
            println!("author:       {fp}");
        }
        println!("capabilities:{}", format_list(&t.capabilities));
        println!("files:        {} ({} bytes)", t.file_count, bytes.len());
        println!("shelf:        {}", shelf.display());
        println!("cas:          {}", cached_hash.display());
        println!("use:          {use_stmt}");
    }
    Ok(())
}

/// Result of verifying and unfolding a signed `.entc` World Capsule into a
/// local project directory.
#[derive(Clone, Debug)]
pub struct UnfoldReport {
    /// Destination directory where the signed project sources were materialized.
    pub dir: PathBuf,
    /// Root `.esn` scene document path inside `dir`.
    pub root_scene: PathBuf,
    /// Relative paths of every materialized source file (root scene first).
    pub files: Vec<String>,
    /// Verified Post-Quantum provenance, proof certificates, and `.entpkg` lineage.
    pub trust: CapsuleTrust,
    /// Whether the capsule also passes [`SandboxPolicy::zero_trust`] bounds.
    pub zero_trust_passed: bool,
    /// Human-readable zero-trust verdict (`"passed"` or refusal reason).
    pub zero_trust_note: String,
    /// Package names from `trust.packages` already available locally.
    pub installed_packages: Vec<String>,
    /// Package URIs from `trust.packages` not yet found locally (`name@ed entpkg://...`).
    pub missing_packages: Vec<String>,
    /// Path in the local `ent://` CAS when `--cache` was requested.
    pub cached_path: Option<PathBuf>,
}

/// Fetches, verifies, and unfolds a forkable `.entc` World Capsule (local path,
/// `ent://<world_hash>`, or `http(s)://...`) into a local project directory.
pub fn unfold_capsule(
    target: &str,
    out_dir: Option<&Path>,
    overwrite: bool,
    store_in_cache: bool,
) -> Result<UnfoldReport, String> {
    let uri = WorldUri::parse(target)?;
    let bytes = match fetch_capsule(&uri)? {
        FetchOutcome::Ready(bytes) => bytes,
        FetchOutcome::PaymentRequired(challenge) => return Err(challenge.summary()),
    };
    if !is_capsule_bytes(&bytes) {
        return Err(format!(
            "`{target}` is not an Entelechy `.entc` World Capsule"
        ));
    }
    let mut verified = Capsule::verify(&bytes)?;
    let cached_path = if store_in_cache {
        Some(cache_put(&verified, &bytes)?)
    } else {
        None
    };

    let policy = SandboxPolicy::zero_trust();
    let (zero_trust_passed, zero_trust_note) =
        match entelechy_session::capsule::enforce_limits(&policy, &mut verified, Limits::default())
        {
            Ok(_) => (true, "passed".to_owned()),
            Err(why) => (false, why),
        };

    if !verified.trust.forkable || verified.sources.is_empty() {
        return Err(format!(
            "capsule `{}` (ent://{}) was packed with `--no-source` and carries no signed source documents to unfold; run `entelechy verify` to inspect its manifest or `entelechy player` to run it",
            verified.trust.title,
            verified.trust.world_hash_short()
        ));
    }

    let dir = out_dir
        .map(Path::to_path_buf)
        .unwrap_or_else(|| default_unfold_dir(&verified.trust.title, target));
    let existed = dir.exists();
    if existed {
        if !dir.is_dir() {
            return Err(format!("{} exists and is not a directory", dir.display()));
        }
        let non_empty = std::fs::read_dir(&dir)
            .map_err(|e| format!("{}: {e}", dir.display()))?
            .next()
            .is_some();
        if non_empty && !overwrite {
            return Err(format!(
                "{} already exists and is not empty; pass `--overwrite` or choose a new `--out` directory",
                dir.display()
            ));
        }
    } else {
        std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    }

    let canonical_dir =
        std::fs::canonicalize(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let materialized = (|| -> Result<(PathBuf, Vec<String>), String> {
        let mut files = Vec::with_capacity(verified.sources.len());
        let mut root_scene = None;
        for (idx, (rel, text)) in verified.sources.iter().enumerate() {
            let clean = clean_source_path(rel)?;
            let dest = dir.join(&clean);
            let parent = dest
                .parent()
                .ok_or_else(|| format!("invalid unfold path `{clean}`"))?;
            std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
            let canonical_parent =
                std::fs::canonicalize(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
            if !canonical_parent.starts_with(&canonical_dir) {
                return Err(format!(
                    "refused to unfold `{clean}` outside destination `{}`",
                    dir.display()
                ));
            }
            if let Ok(meta) = std::fs::symlink_metadata(&dest) {
                if meta.file_type().is_symlink() {
                    return Err(format!(
                        "refused to overwrite symlink `{clean}` inside destination `{}`",
                        dir.display()
                    ));
                }
                if meta.is_dir() {
                    return Err(format!(
                        "refused to overwrite directory `{clean}` inside destination `{}`",
                        dir.display()
                    ));
                }
            }
            std::fs::write(&dest, text.as_bytes())
                .map_err(|e| format!("{}: {e}", dest.display()))?;
            if idx == 0 {
                root_scene = Some(dest);
            }
            files.push(clean);
        }
        let root_scene =
            root_scene.ok_or_else(|| "capsule sources had no root scene".to_owned())?;
        Ok((root_scene, files))
    })();

    let (root_scene, files) = match materialized {
        Ok(done) => done,
        Err(err) => {
            if !existed {
                let _ = std::fs::remove_dir_all(&dir);
            }
            return Err(err);
        }
    };

    let store = SessionOptions::from_environment().store();
    let mut installed_packages = Vec::new();
    let mut missing_packages = Vec::new();
    for pkg in &verified.trust.packages {
        let pkg_dir_name = format!("{}.entpkg", pkg.name);
        let available = store.packages().iter().any(|root| {
            let manifest = root.join(&pkg_dir_name).join("package.esn");
            store.read(&manifest).is_ok()
        }) || pkg_cache_get(&pkg.pkg_hash).ok().flatten().is_some();
        if available {
            installed_packages.push(format!("{}@{}", pkg.name, pkg.edition));
        } else {
            missing_packages.push(format!("{}@{} {}", pkg.name, pkg.edition, pkg.uri()));
        }
    }

    Ok(UnfoldReport {
        dir,
        root_scene,
        files,
        trust: verified.trust,
        zero_trust_passed,
        zero_trust_note,
        installed_packages,
        missing_packages,
        cached_path,
    })
}

/// Result of signing a 32-byte detached digest with a local `.pqkey` creator keypair.
#[derive(Clone, Debug)]
pub struct SignedDigestReport {
    /// Post-Quantum signature algorithm suite (`ml-dsa-65`, `slh-dsa-128s`, `slh-dsa-128f`).
    pub suite: SuiteId,
    /// Short sovereign author fingerprint (`pq:<16-hex>`).
    pub author_fingerprint: String,
    /// Portable text-encoded public key (`entpk1:<suite>:<hex>`).
    pub author_pubkey: String,
    /// Canonical lowercase 64-character hex digest that was signed.
    pub digest_hex: String,
    /// ASCII domain-separation signing context (defaults to `entelechy.capsule.v1`).
    pub ctx: String,
    /// Lowercase hex-encoded Post-Quantum signature bytes.
    pub signature_hex: String,
    /// Raw byte length of the signature.
    pub signature_bytes: usize,
}

/// Signs a 32-byte hex `digest` offline using `key_path` under `ctx` (defaulting
/// to [`CAPSULE_SIGN_CTX`]) and immediately self-verifies the signature before returning.
pub fn sign_detached_digest(
    key_path: &Path,
    digest_hex: &str,
    ctx: Option<&str>,
) -> Result<SignedDigestReport, String> {
    let clean_hex = digest_hex.trim();
    let digest =
        decode_hex(clean_hex).map_err(|e| format!("invalid digest `{digest_hex}`: {e}"))?;
    if digest.len() != 32 {
        return Err(format!(
            "digest must be a 64-character hex SHA-256 value (32 bytes), got {} bytes",
            digest.len()
        ));
    }
    let ctx_str = ctx
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| std::str::from_utf8(CAPSULE_SIGN_CTX).unwrap_or("entelechy.capsule.v1"));
    if ctx_str.len() > 128 || !ctx_str.is_ascii() {
        return Err("signing context `--ctx` must be non-empty ASCII (at most 128 bytes)".into());
    }

    let key_text =
        std::fs::read_to_string(key_path).map_err(|e| format!("{}: {e}", key_path.display()))?;
    let keypair =
        PqKeyPair::decode_keyfile(&key_text).map_err(|e| format!("{}: {e}", key_path.display()))?;
    let sig = keypair.sign(&digest, ctx_str.as_bytes())?;
    if !keypair.public.verify(&digest, ctx_str.as_bytes(), &sig) {
        return Err("self-verification of detached PQ signature failed".into());
    }

    Ok(SignedDigestReport {
        suite: keypair.suite,
        author_fingerprint: keypair.public.fingerprint(),
        author_pubkey: keypair.public.encode_text(),
        digest_hex: encode_hex(&digest),
        ctx: ctx_str.to_owned(),
        signature_bytes: sig.len(),
        signature_hex: encode_hex(&sig),
    })
}

/// Runs `entelechy sign-digest <64-hex> --key <file.pqkey> [--ctx <domain>] [--json]`.
pub fn sign_digest(args: &[String]) -> Result<(), String> {
    let mut digest: Option<String> = None;
    let mut key_path: Option<PathBuf> = None;
    let mut ctx: Option<String> = None;
    let mut as_json = false;

    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--key" => {
                let path = iter
                    .next()
                    .ok_or_else(|| "--key needs a .pqkey file path".to_owned())?;
                key_path = Some(PathBuf::from(path));
            }
            "--ctx" => {
                let c = iter
                    .next()
                    .ok_or_else(|| "--ctx needs an ASCII signing context string".to_owned())?;
                ctx = Some(c.clone());
            }
            "--json" => as_json = true,
            other if !other.starts_with("--") => {
                if digest.is_some() {
                    return Err(format!(
                        "sign-digest takes one 64-hex digest, found extra `{other}`"
                    ));
                }
                digest = Some(other.to_owned());
            }
            other => return Err(format!("unexpected argument `{other}`")),
        }
    }

    let digest = digest.ok_or_else(|| {
        "sign-digest needs a 64-character hex digest (e.g. `signing_digest` from `prepare_capsule`)"
            .to_owned()
    })?;
    let key_path =
        key_path.ok_or_else(|| "sign-digest requires `--key <file.pqkey>`".to_owned())?;

    let report = sign_detached_digest(&key_path, &digest, ctx.as_deref())?;
    if as_json {
        let obj = serde_json::json!({
            "kind": "pq_digest_signature",
            "suite": report.suite.name(),
            "standard": report.suite.standard(),
            "author_fingerprint": report.author_fingerprint,
            "author_pubkey": report.author_pubkey,
            "digest": report.digest_hex,
            "ctx": report.ctx,
            "signature_hex": report.signature_hex,
            "signature_bytes": report.signature_bytes,
        });
        println!(
            "{}",
            serde_json::to_string_pretty(&obj).map_err(|e| e.to_string())?
        );
    } else {
        println!(
            "suite:       {} ({})",
            report.suite.name(),
            report.suite.standard()
        );
        println!("fingerprint: {}", report.author_fingerprint);
        println!("public-key:  {}", report.author_pubkey);
        println!("ctx:         {}", report.ctx);
        println!("digest:      {}", report.digest_hex);
        println!("sig-bytes:   {}", report.signature_bytes);
        println!("signature:   {}", report.signature_hex);
    }
    Ok(())
}

/// Runs `entelechy unfold <world.entc|ent://hash|http(s)://...> [--out <dir>] [--overwrite] [--cache] [--json]`.
pub fn unfold(args: &[String]) -> Result<(), String> {
    let mut target: Option<String> = None;
    let mut out_dir: Option<PathBuf> = None;
    let mut overwrite = false;
    let mut store_in_cache = false;
    let mut as_json = false;

    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--out" => {
                let path = iter
                    .next()
                    .ok_or_else(|| "--out needs a directory path".to_owned())?;
                out_dir = Some(PathBuf::from(path));
            }
            "--overwrite" => overwrite = true,
            "--cache" => store_in_cache = true,
            "--json" => as_json = true,
            other if !other.starts_with("--") => {
                if target.is_some() {
                    return Err(format!("unfold takes one target, found extra `{other}`"));
                }
                target = Some(other.to_owned());
            }
            other => return Err(format!("unexpected argument `{other}`")),
        }
    }

    let target = target.ok_or_else(|| {
        "unfold needs a `<world.entc>`, `ent://<hash>`, or `http(s)://...` target".to_owned()
    })?;
    let report = unfold_capsule(&target, out_dir.as_deref(), overwrite, store_in_cache)?;
    let t = &report.trust;
    let refold_cmd = format!(
        "entelechy capsule {} --key <creator.pqkey> --parent {} --out <child.entc>",
        report.root_scene.display(),
        t.world_hash_hex()
    );

    if as_json {
        let packages_json: Vec<serde_json::Value> = t
            .packages
            .iter()
            .map(|p| {
                serde_json::json!({
                    "name": p.name,
                    "edition": p.edition,
                    "pkg_hash": p.pkg_hash_hex(),
                    "uri": p.uri(),
                    "author_fingerprint": p.author_fingerprint(),
                })
            })
            .collect();
        let mut obj = serde_json::json!({
            "kind": "capsule_unfold",
            "verified": true,
            "dir": report.dir.display().to_string(),
            "root_scene": report.root_scene.display().to_string(),
            "files": report.files,
            "file_count": report.files.len(),
            "title": t.title,
            "suite": t.suite.name(),
            "standard": t.suite.standard(),
            "author_fingerprint": t.author_fingerprint,
            "world_hash": t.world_hash_hex(),
            "uri": format!("ent://{}", t.world_hash_hex()),
            "parent_world_hash": t.parent_world_hash_hex(),
            "ir_modules": t.ir_hashes.len(),
            "proof_count": t.proofs.len(),
            "packages": packages_json,
            "installed_packages": report.installed_packages,
            "missing_packages": report.missing_packages,
            "zero_trust": report.zero_trust_passed,
            "zero_trust_note": report.zero_trust_note,
            "refold_command": refold_cmd,
        });
        if let Some(c) = &report.cached_path {
            obj["cached_path"] = serde_json::json!(c.display().to_string());
        }
        println!(
            "{}",
            serde_json::to_string_pretty(&obj).map_err(|e| e.to_string())?
        );
    } else {
        println!("VERIFIED & UNFOLDED PQ WORLD CAPSULE");
        println!("title:       {}", t.title);
        println!("suite:       {} ({})", t.suite.name(), t.suite.standard());
        println!("author:      {}", t.author_fingerprint);
        println!("world-hash:  {}", t.world_hash_hex());
        println!("uri:         ent://{}", t.world_hash_hex());
        if let Some(parent) = t.parent_world_hash_hex() {
            println!("parent:      ent://{parent}");
        }
        println!("zero-trust:  {}", report.zero_trust_note);
        println!("dir:         {}", report.dir.display());
        println!("root:        {}", report.root_scene.display());
        println!("files:       {}", report.files.len());
        for f in &report.files {
            println!("  {f}");
        }
        if !report.installed_packages.is_empty() {
            println!(
                "packages:    {} (installed)",
                report.installed_packages.join(", ")
            );
        }
        if !report.missing_packages.is_empty() {
            println!("missing-pkg: {}", report.missing_packages.join(", "));
        }
        if let Some(c) = &report.cached_path {
            println!("cached:      {}", c.display());
        }
        println!("next-refold: {refold_cmd}");
    }
    Ok(())
}

fn default_unfold_dir(title: &str, target: &str) -> PathBuf {
    let raw = if !title.trim().is_empty() {
        title
    } else {
        Path::new(target)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("unfolded-world")
    };
    let slug: String = raw
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c.to_ascii_lowercase()
            } else {
                '-'
            }
        })
        .collect::<String>()
        .trim_matches('-')
        .to_owned();
    let slug = if slug.is_empty() {
        "unfolded-world".to_owned()
    } else {
        slug
    };
    PathBuf::from(slug)
}

fn format_list(items: &[String]) -> String {
    if items.is_empty() {
        " (none)".to_owned()
    } else {
        format!(" {}", items.join(", "))
    }
}

/// Derives a concise, human-readable witness note for an IR capsule proof whose
/// signed summary contains an `unknown` verdict, without changing the signed
/// proof summary or digest.
fn proof_unknown_detail(
    modules: &[entelechy_ir::Module],
    proof: &entelechy_session::capsule::CapsuleProof,
) -> Option<String> {
    use entelechy_ir::egraph::{ProofVerdict, SaturateLimits};
    use entelechy_ir::proof::{ProofAssumptions, prove_module};

    if proof.kind != entelechy_session::capsule::IR_PROOF_KIND || !proof.summary.contains("unknown")
    {
        return None;
    }
    let module = modules
        .iter()
        .find(|m| m.manifest.id.to_string() == proof.kernel_id)?;
    let validated = entelechy_ir::validate(module.clone()).ok()?;
    let cert = prove_module(
        &validated,
        &ProofAssumptions::default(),
        &[],
        SaturateLimits::default(),
    );
    let raw = match (&cert.no_div_zero, &cert.finite_output) {
        (_, ProofVerdict::Unknown { reason }) if !reason.is_empty() => reason.clone(),
        (ProofVerdict::Unknown { reason }, _) if !reason.is_empty() => reason.clone(),
        _ => "proved by current verifier".to_owned(),
    };
    const MAX_NOTE_CHARS: usize = 240;
    if raw.chars().count() > MAX_NOTE_CHARS {
        let head: String = raw.chars().take(MAX_NOTE_CHARS.saturating_sub(3)).collect();
        Some(format!("{head}..."))
    } else {
        Some(raw)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn write_secret_bytes_atomic_sets_restricted_mode() {
        let base = std::env::temp_dir().join(format!(
            "entelechy-pq-secret-test-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        let key_file = base.join("creator.pqkey");
        write_secret_bytes_atomic(&key_file, b"secret-key-material").expect("write secret");
        assert_eq!(std::fs::read(&key_file).unwrap(), b"secret-key-material");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&key_file).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600, "secret key file must have 0600 permissions");
        }
        let _ = std::fs::remove_dir_all(&base);
    }

    #[cfg(unix)]
    #[test]
    fn unfold_overwrite_refuses_symlink_target_escape() {
        use std::os::unix::fs::symlink;

        let base = std::env::temp_dir().join(format!(
            "entelechy-unfold-symlink-test-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        let src_dir = base.join("src");
        let out_dir = base.join("out");
        let outside = base.join("outside.txt");
        let cap_path = base.join("world.entc");
        std::fs::create_dir_all(&src_dir).unwrap();
        std::fs::create_dir_all(&out_dir).unwrap();
        std::fs::write(&outside, b"ORIGINAL-OUTSIDE").unwrap();
        std::fs::write(
            src_dir.join("scene.esn"),
            concat!(
                "kernel sym.k@1 {\n",
                "    requires { field.write; }\n",
                "    output out: Image;\n",
                "    compute { return vec4(0.1, 0.2, 0.3, 1.0); }\n",
                "}\n",
                "node n: sym.k@1 { domain = vec2(4, 4); }\n",
                "output main <- n.out;\n",
            ),
        )
        .unwrap();

        let kp = PqKeyPair::from_seed(SuiteId::MlDsa65, &[0x33; 48]);
        let built = Session::build("cpu", Limits::default(), Wait::blocking()).unwrap();
        let mut session = Session::open_in(
            Arc::new(entelechy_session::Disk::default()),
            &src_dir.join("scene.esn"),
            None,
            built.runtime,
        );
        let _ = session.sync();
        let cap = session
            .pack_capsule(Some("Symlink Guard"), None, true, true, Vec::new(), &kp)
            .unwrap();
        write_bytes_atomic(&cap_path, &cap.encode()).unwrap();

        // Plant a symlink at `out/scene.esn` pointing outside `out/`.
        symlink(&outside, out_dir.join("scene.esn")).unwrap();
        let err = unfold_capsule(cap_path.to_str().unwrap(), Some(&out_dir), true, false)
            .expect_err("unfold --overwrite must refuse symlink target");
        assert!(
            err.contains("symlink"),
            "expected symlink refusal error, got: {err}"
        );
        assert_eq!(
            std::fs::read_to_string(&outside).unwrap(),
            "ORIGINAL-OUTSIDE",
            "outside target must remain untouched"
        );

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn sign_detached_digest_seals_prepared_capsule_offline() {
        let base = std::env::temp_dir().join(format!(
            "entelechy-sign-digest-test-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        let key_path = base.join("creator.pqkey");
        let src_dir = base.join("src");
        std::fs::create_dir_all(&src_dir).unwrap();
        let kp = PqKeyPair::from_seed(SuiteId::MlDsa65, &[0x77; 48]);
        write_secret_bytes_atomic(&key_path, kp.encode_keyfile().as_bytes()).unwrap();
        std::fs::write(
            src_dir.join("scene.esn"),
            concat!(
                "kernel sd.k@1 {\n",
                "    requires { field.write; }\n",
                "    output out: Image;\n",
                "    compute { return vec4(0.3, 0.6, 0.9, 1.0); }\n",
                "}\n",
                "node n: sd.k@1 { domain = vec2(4, 4); }\n",
                "output main <- n.out;\n",
            ),
        )
        .unwrap();

        let built = Session::build("cpu", Limits::default(), Wait::blocking()).unwrap();
        let mut session = Session::open_in(
            Arc::new(entelechy_session::Disk::default()),
            &src_dir.join("scene.esn"),
            None,
            built.runtime,
        );
        let _ = session.sync();
        let prepared = session
            .prepare_capsule(
                Some("Detached Sign Test"),
                None,
                true,
                true,
                Vec::new(),
                &kp.public,
            )
            .unwrap();
        let digest_hex = encode_hex(&prepared.signing_digest);
        let signed = sign_detached_digest(&key_path, &digest_hex, None).unwrap();
        assert_eq!(signed.author_fingerprint, kp.public.fingerprint());
        assert_eq!(signed.ctx, "entelechy.capsule.v1");

        let sig_bytes = decode_hex(&signed.signature_hex).unwrap();
        let sealed = Capsule::seal_encoded(&prepared.encode_unsigned(), &sig_bytes)
            .unwrap()
            .encode();
        let verified = Capsule::verify(&sealed).unwrap();
        assert_eq!(verified.trust.world_hash_hex(), prepared.world_hash_hex());
        assert_eq!(verified.trust.author_fingerprint, kp.public.fingerprint());

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn verify_proof_unknown_detail_surfaces_deduplicated_witness_and_skips_proved() {
        let base = std::env::temp_dir().join(format!(
            "entelechy-verify-note-test-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        let src_dir = base.join("src");
        std::fs::create_dir_all(&src_dir).unwrap();
        let kp = PqKeyPair::generate(SuiteId::MlDsa65).unwrap();
        std::fs::write(
            src_dir.join("scene.esn"),
            concat!(
                "kernel vn.safe@1 {\n",
                "    requires { field.write; }\n",
                "    output out: Rows<Float>;\n",
                "    compute { return 1.0; }\n",
                "}\n",
                "kernel vn.risky@1 {\n",
                "    requires { field.read; field.write; }\n",
                "    input src: Rows<Float>;\n",
                "    param d: Float = 1.0;\n",
                "    output out: Rows<Float>;\n",
                "    compute { return at(src, 0) / d; }\n",
                "}\n",
                "node s: vn.safe@1 { domain = 1; }\n",
                "node r: vn.risky@1 { src <- s.out; domain = 1; }\n",
                "output main <- r.out;\n",
            ),
        )
        .unwrap();

        let built = Session::build("cpu", Limits::default(), Wait::blocking()).unwrap();
        let mut session = Session::open_in(
            Arc::new(entelechy_session::Disk::default()),
            &src_dir.join("scene.esn"),
            None,
            built.runtime,
        );
        let _ = session.sync();
        let capsule = session
            .pack_capsule(Some("Verify Note Test"), None, true, true, Vec::new(), &kp)
            .unwrap();
        let verified = Capsule::verify(&capsule.encode()).unwrap();

        let safe = verified
            .trust
            .proofs
            .iter()
            .find(|p| p.kernel_id == "vn.safe@1")
            .expect("safe proof");
        assert!(
            proof_unknown_detail(&verified.bundle.modules, safe).is_none(),
            "proved kernel must not emit unknown note"
        );

        let risky = verified
            .trust
            .proofs
            .iter()
            .find(|p| p.kernel_id == "vn.risky@1")
            .expect("risky proof");
        let detail = proof_unknown_detail(&verified.bundle.modules, risky)
            .expect("unknown proof must emit diagnostic note");
        assert!(
            detail.contains("divisor interval"),
            "expected divisor interval witness in verify note, got: {detail}"
        );

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn generate_os_keypair_produces_distinct_valid_keypairs() {
        for suite in [SuiteId::MlDsa65, SuiteId::SlhDsaSha2_128f] {
            let a = generate_os_keypair(suite).expect("keygen a");
            let b = generate_os_keypair(suite).expect("keygen b");
            assert_ne!(a.public, b.public);
            let encoded = a.encode_keyfile();
            let decoded = PqKeyPair::decode_keyfile(&encoded).expect("valid keyfile");
            assert_eq!(decoded.public, a.public);
            let sig = decoded.sign(b"hello", b"ctx").expect("sign");
            assert!(decoded.public.verify(b"hello", b"ctx", &sig));
        }
    }
}
