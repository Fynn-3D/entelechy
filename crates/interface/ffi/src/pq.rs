//! Post-Quantum identity, signing, verification, and `.entc`/`.entpkg` C ABI exports.

use std::cell::RefCell;
use std::ffi::{CString, c_char, c_int};
use std::panic::{AssertUnwindSafe, catch_unwind};

#[cfg(feature = "full")]
use crate::{EntelechySession, enter};
use crate::{OPEN_ERROR, c_string, text};

pub(crate) fn format_capsule_trust_json(
    trust: &entelechy_session::capsule::CapsuleTrust,
) -> String {
    let mut out = String::with_capacity(512);
    out.push('{');
    out.push_str("\"suite\":");
    push_json_str(&mut out, trust.suite.name());
    out.push_str(",\"standard\":");
    push_json_str(&mut out, trust.suite.standard());
    out.push_str(",\"author_pubkey\":");
    push_json_str(&mut out, &trust.author_pubkey.encode_text());
    out.push_str(",\"author_fingerprint\":");
    push_json_str(&mut out, &trust.author_fingerprint);
    let world_hex = trust.world_hash_hex();
    out.push_str(",\"world_hash\":");
    push_json_str(&mut out, &world_hex);
    out.push_str(",\"uri\":");
    push_json_str(&mut out, &format!("ent://{world_hex}"));
    out.push_str(",\"parent_world_hash\":");
    match trust.parent_world_hash_hex() {
        Some(parent) => push_json_str(&mut out, &parent),
        None => out.push_str("null"),
    }
    out.push_str(",\"title\":");
    push_json_str(&mut out, &trust.title);
    out.push_str(",\"capabilities\":[");
    for (i, cap) in trust.capabilities.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        push_json_str(&mut out, cap);
    }
    out.push_str("],\"max_budget\":");
    out.push_str(&trust.max_budget.to_string());
    out.push_str(",\"ir_modules\":");
    out.push_str(&trust.ir_hashes.len().to_string());
    out.push_str(",\"proof_count\":");
    out.push_str(&trust.proofs.len().to_string());
    out.push_str(",\"proofs\":[");
    for (i, proof) in trust.proofs.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("{\"kernel_id\":");
        push_json_str(&mut out, &proof.kernel_id);
        out.push_str(",\"kind\":");
        push_json_str(&mut out, &proof.kind);
        out.push_str(",\"summary\":");
        push_json_str(&mut out, &proof.summary);
        out.push('}');
    }
    out.push_str("],\"packages\":[");
    for (i, pkg) in trust.packages.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("{\"name\":");
        push_json_str(&mut out, &pkg.name);
        out.push_str(",\"edition\":");
        out.push_str(&pkg.edition.to_string());
        out.push_str(",\"pkg_hash\":");
        push_json_str(&mut out, &pkg.pkg_hash_hex());
        out.push_str(",\"uri\":");
        push_json_str(&mut out, &pkg.uri());
        out.push_str(",\"author_fingerprint\":");
        match pkg.author_fingerprint() {
            Some(fp) => push_json_str(&mut out, &fp),
            None => out.push_str("null"),
        }
        out.push_str(",\"author_pubkey\":");
        match &pkg.author_pubkey {
            Some(pk) => push_json_str(&mut out, &pk.encode_text()),
            None => out.push_str("null"),
        }
        out.push('}');
    }
    out.push_str("],\"forkable\":");
    out.push_str(if trust.forkable { "true" } else { "false" });
    out.push_str(",\"source_count\":");
    out.push_str(&trust.source_count.to_string());
    out.push_str(",\"sandboxed\":");
    out.push_str(if trust.sandboxed { "true" } else { "false" });
    out.push('}');
    out
}

thread_local! {
    static PQ_TEXT: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
    static PREPARE_META: RefCell<CString> = RefCell::new(CString::default());
    static CAPSULE_WIRE: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

fn store_pq_text(mut s: String) -> *const c_char {
    let mut bytes = std::mem::take(&mut s).into_bytes();
    for b in &mut bytes {
        if *b == 0 {
            *b = b' ';
        }
    }
    bytes.push(0);
    PQ_TEXT.with(|slot| {
        let mut prev = slot.borrow_mut();
        entelechy_session::pq::zeroize_bytes(&mut prev);
        *prev = bytes;
        prev.as_ptr() as *const c_char
    })
}

/// Securely wipes the thread-local PQ text buffer (such as an exported `.pqkey`
/// containing secret key material) so plaintext secrets do not linger in memory.
#[unsafe(no_mangle)]
pub extern "C" fn entelechy_pq_clear_sensitive_buffers() {
    PQ_TEXT.with(|slot| {
        let mut prev = slot.borrow_mut();
        entelechy_session::pq::zeroize_bytes(&mut prev);
        prev.clear();
    });
}

fn fail_pq_null(msg: String) -> *const c_char {
    OPEN_ERROR.with(|slot| *slot.borrow_mut() = c_string(&msg));
    std::ptr::null()
}

fn parse_pq_suite(suite: *const c_char) -> Result<entelechy_session::pq::SuiteId, String> {
    let raw = unsafe { text(suite) }.unwrap_or("ml-dsa-65").trim();
    if raw.is_empty() {
        return Ok(entelechy_session::pq::SuiteId::MlDsa65);
    }
    entelechy_session::pq::SuiteId::parse(raw).ok_or_else(|| format!("unknown PQ suite `{raw}`"))
}

fn derive_pq_keypair_from_seed(
    suite: entelechy_session::pq::SuiteId,
    seed: *const u8,
    seed_len: usize,
) -> Result<entelechy_session::pq::PqKeyPair, String> {
    if seed.is_null() {
        return Err("PQ seed pointer is NULL".to_owned());
    }
    match suite {
        entelechy_session::pq::SuiteId::MlDsa65 => {
            if seed_len != 32 && seed_len != 48 {
                return Err(format!(
                    "{suite} requires a 32-byte or 48-byte deterministic seed, got {seed_len}"
                ));
            }
            let slice = unsafe { std::slice::from_raw_parts(seed, seed_len) };
            if seed_len == 32 {
                entelechy_session::pq::PqKeyPair::from_seed_slice(suite, slice)
            } else {
                let mut seed48 = [0u8; 48];
                seed48.copy_from_slice(slice);
                let kp = entelechy_session::pq::PqKeyPair::from_seed(suite, &seed48);
                entelechy_session::pq::zeroize_bytes(&mut seed48);
                Ok(kp)
            }
        }
        entelechy_session::pq::SuiteId::SlhDsaSha2_128s
        | entelechy_session::pq::SuiteId::SlhDsaSha2_128f => {
            if seed_len != 48 {
                return Err(format!(
                    "{suite} requires an exact 48-byte deterministic seed, got {seed_len}"
                ));
            }
            let slice = unsafe { std::slice::from_raw_parts(seed, seed_len) };
            entelechy_session::pq::PqKeyPair::from_seed_slice(suite, slice)
        }
    }
}

/// Deterministically derives a Post-Quantum public key and creator fingerprint
/// from an exact deterministic seed (`32` or `48` bytes for `ml-dsa-65`; `48`
/// bytes for `slh-dsa-sha2-128s/f`).
/// Returns a thread-local JSON string (`suite`, `standard`, `pubkey`,
/// `fingerprint`), or NULL with `entelechy_open_error()` set on failure.
///
/// # Safety
/// `suite` is NULL or a NUL-terminated suite name; `seed` points to `seed_len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_pq_derive_pubkey(
    suite: *const c_char,
    seed: *const u8,
    seed_len: usize,
) -> *const c_char {
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<String, String> {
        let suite = parse_pq_suite(suite)?;
        let kp = derive_pq_keypair_from_seed(suite, seed, seed_len)?;
        let mut out = String::with_capacity(4096);
        out.push_str("{\"suite\":");
        push_json_str(&mut out, kp.suite.name());
        out.push_str(",\"standard\":");
        push_json_str(&mut out, kp.suite.standard());
        out.push_str(",\"pubkey\":");
        push_json_str(&mut out, &kp.public.encode_text());
        out.push_str(",\"fingerprint\":");
        push_json_str(&mut out, &kp.public.fingerprint());
        out.push('}');
        Ok(out)
    }));
    match res {
        Ok(Ok(json)) => store_pq_text(json),
        Ok(Err(err)) => fail_pq_null(err),
        Err(_) => fail_pq_null("panic during PQ key derivation".to_owned()),
    }
}

/// Deterministically signs `msg` under domain context `ctx` using a Post-Quantum
/// keypair derived from `seed`. Returns a thread-local JSON string containing
/// `suite`, `standard`, `pubkey`, `fingerprint`, and `signature_hex`, or NULL
/// with `entelechy_open_error()` set on failure.
///
/// # Safety
/// `suite` is NULL or NUL-terminated; `seed`, `msg`, and `ctx` point to their
/// respective lengths (may be NULL when length is 0).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_pq_sign_message(
    suite: *const c_char,
    seed: *const u8,
    seed_len: usize,
    msg: *const u8,
    msg_len: usize,
    ctx: *const u8,
    ctx_len: usize,
) -> *const c_char {
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<String, String> {
        let suite = parse_pq_suite(suite)?;
        let msg_bytes = if msg_len == 0 {
            &[][..]
        } else if msg.is_null() {
            return Err("message pointer is NULL".to_owned());
        } else {
            unsafe { std::slice::from_raw_parts(msg, msg_len) }
        };
        let ctx_bytes = if ctx_len == 0 {
            &[][..]
        } else if ctx.is_null() {
            return Err("context pointer is NULL".to_owned());
        } else {
            unsafe { std::slice::from_raw_parts(ctx, ctx_len) }
        };
        let kp = derive_pq_keypair_from_seed(suite, seed, seed_len)?;
        let sig = kp.sign(msg_bytes, ctx_bytes)?;
        let mut out = String::with_capacity(sig.len() * 2 + kp.public.bytes.len() * 2 + 256);
        out.push_str("{\"suite\":");
        push_json_str(&mut out, kp.suite.name());
        out.push_str(",\"standard\":");
        push_json_str(&mut out, kp.suite.standard());
        out.push_str(",\"pubkey\":");
        push_json_str(&mut out, &kp.public.encode_text());
        out.push_str(",\"fingerprint\":");
        push_json_str(&mut out, &kp.public.fingerprint());
        out.push_str(",\"signature_hex\":");
        push_json_str(&mut out, &entelechy_session::pq::encode_hex(&sig));
        out.push('}');
        Ok(out)
    }));
    match res {
        Ok(Ok(json)) => store_pq_text(json),
        Ok(Err(err)) => fail_pq_null(err),
        Err(_) => fail_pq_null("panic during PQ message signing".to_owned()),
    }
}

/// Verifies a Post-Quantum signature (`sig_hex`) over `msg` under domain context
/// `ctx` against portable public key text `pubkey_text` (`entpk1:<suite>:<hex>`).
/// Returns `1` when valid, `0` when the signature is invalid, or `-1` on
/// malformed inputs (with `entelechy_open_error()` set).
///
/// # Safety
/// `pubkey_text` and `sig_hex` are NUL-terminated strings; `msg` and `ctx` point
/// to their respective lengths.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_pq_verify_message(
    pubkey_text: *const c_char,
    msg: *const u8,
    msg_len: usize,
    ctx: *const u8,
    ctx_len: usize,
    sig_hex: *const c_char,
) -> c_int {
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<bool, String> {
        let pk_str =
            unsafe { text(pubkey_text) }.ok_or_else(|| "pubkey_text is required".to_owned())?;
        let sig_str = unsafe { text(sig_hex) }.ok_or_else(|| "sig_hex is required".to_owned())?;
        let pk = entelechy_session::pq::PqPublicKey::decode_text(pk_str)?;
        let sig = entelechy_session::pq::decode_hex(sig_str)?;
        let msg_bytes = if msg_len == 0 {
            &[][..]
        } else if msg.is_null() {
            return Err("message pointer is NULL".to_owned());
        } else {
            unsafe { std::slice::from_raw_parts(msg, msg_len) }
        };
        let ctx_bytes = if ctx_len == 0 {
            &[][..]
        } else if ctx.is_null() {
            return Err("context pointer is NULL".to_owned());
        } else {
            unsafe { std::slice::from_raw_parts(ctx, ctx_len) }
        };
        Ok(pk.verify(msg_bytes, ctx_bytes, &sig))
    }));
    match res {
        Ok(Ok(true)) => 1,
        Ok(Ok(false)) => 0,
        Ok(Err(err)) => {
            OPEN_ERROR.with(|slot| *slot.borrow_mut() = c_string(&err));
            -1
        }
        Err(_) => {
            OPEN_ERROR.with(|slot| *slot.borrow_mut() = c_string("panic during PQ verification"));
            -1
        }
    }
}

/// Exports the deterministic keypair derived from `seed` as a CLI/Desktop-compatible
/// `.pqkey` keyfile string. Valid until the next PQ text call on this thread;
/// returns NULL with `entelechy_open_error()` set on failure.
///
/// # Safety
/// `suite` is NULL or NUL-terminated; `seed` points to `seed_len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_pq_export_keyfile(
    suite: *const c_char,
    seed: *const u8,
    seed_len: usize,
) -> *const c_char {
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<String, String> {
        let suite = parse_pq_suite(suite)?;
        let kp = derive_pq_keypair_from_seed(suite, seed, seed_len)?;
        Ok(kp.encode_keyfile())
    }));
    match res {
        Ok(Ok(keyfile)) => store_pq_text(keyfile),
        Ok(Err(err)) => fail_pq_null(err),
        Err(_) => fail_pq_null("panic during PQ keyfile export".to_owned()),
    }
}

/// Statically verifies a raw Post-Quantum `.entc` World Capsule without opening
/// a runtime backend: checks the NIST FIPS 204/205 signature, validates every IR
/// module, re-derives every compile-time IR proof certificate, checks the
/// canonical `world_hash`, and enforces the default zero-trust sandbox policy.
/// Returns a thread-local JSON trust report on success, or NULL with
/// `entelechy_open_error()` set on rejection.
///
/// # Safety
/// `data` points to `len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_verify_capsule_json(
    data: *const u8,
    len: usize,
) -> *const c_char {
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<String, String> {
        if data.is_null() || len == 0 {
            return Err("capsule bytes are empty".to_owned());
        }
        let bytes = unsafe { std::slice::from_raw_parts(data, len) };
        if !entelechy_session::capsule::is_capsule_bytes(bytes) {
            return Err("bytes are not a signed .entc Post-Quantum World Capsule".to_owned());
        }
        let mut verified = entelechy_session::capsule::Capsule::verify(bytes)?;
        let policy = entelechy_session::capsule::SandboxPolicy::zero_trust();
        let _ = entelechy_session::capsule::enforce_limits(
            &policy,
            &mut verified,
            entelechy_session::Limits::default(),
        )?;
        let mut json = format_capsule_trust_json(&verified.trust);
        if json.ends_with('}') {
            json.pop();
            json.push_str(&format!(
                ",\"size_bytes\":{},\"zero_trust_ok\":true}}",
                bytes.len()
            ));
        }
        Ok(json)
    }));
    match res {
        Ok(Ok(json)) => store_pq_text(json),
        Ok(Err(err)) => fail_pq_null(err),
        Err(_) => fail_pq_null("panic while verifying .entc capsule".to_owned()),
    }
}

fn format_package_trust_json(
    trust: &entelechy_session::capsule::PackageTrust,
    size_bytes: usize,
) -> String {
    let mut out = String::with_capacity(512);
    out.push_str("{\"kind\":\"package\",\"verified\":true,\"format_version\":");
    out.push_str(&trust.format_version.to_string());
    out.push_str(",\"name\":");
    push_json_str(&mut out, &trust.name);
    out.push_str(",\"edition\":");
    out.push_str(&trust.edition.to_string());
    out.push_str(",\"language\":");
    out.push_str(&trust.language.to_string());
    out.push_str(",\"ir\":");
    out.push_str(&trust.ir.to_string());
    out.push_str(",\"pkg_hash\":");
    push_json_str(&mut out, &trust.pkg_hash_hex());
    out.push_str(",\"uri\":");
    push_json_str(&mut out, &trust.uri());
    out.push_str(",\"capabilities\":[");
    for (i, cap) in trust.capabilities.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        push_json_str(&mut out, cap);
    }
    out.push_str("],\"file_count\":");
    out.push_str(&trust.file_count.to_string());
    out.push_str(",\"compressed\":");
    out.push_str(if trust.compressed { "true" } else { "false" });
    out.push_str(",\"signed\":");
    out.push_str(if trust.is_signed() { "true" } else { "false" });
    out.push_str(",\"suite\":");
    match trust.suite {
        Some(suite) => push_json_str(&mut out, suite.name()),
        None => out.push_str("null"),
    }
    out.push_str(",\"standard\":");
    match trust.suite {
        Some(suite) => push_json_str(&mut out, suite.standard()),
        None => out.push_str("null"),
    }
    out.push_str(",\"author_fingerprint\":");
    match &trust.author_fingerprint {
        Some(fp) => push_json_str(&mut out, fp),
        None => out.push_str("null"),
    }
    out.push_str(",\"author_pubkey\":");
    match &trust.author_pubkey {
        Some(pk) => push_json_str(&mut out, &pk.encode_text()),
        None => out.push_str("null"),
    }
    out.push_str(",\"size_bytes\":");
    out.push_str(&size_bytes.to_string());
    out.push('}');
    out
}

fn is_text_package_file(path: &str) -> bool {
    let lower = path.to_ascii_lowercase();
    lower.ends_with(".ent")
        || lower.ends_with(".esn")
        || lower.ends_with(".csv")
        || lower.ends_with(".json")
        || lower.ends_with(".md")
        || lower.ends_with(".txt")
        || lower.ends_with(".replay")
}

fn encode_base64(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0];
        let b1 = *chunk.get(1).unwrap_or(&0);
        let b2 = *chunk.get(2).unwrap_or(&0);
        out.push(TABLE[(b0 >> 2) as usize] as char);
        out.push(TABLE[(((b0 & 0x03) << 4) | (b1 >> 4)) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[(((b1 & 0x0f) << 2) | (b2 >> 6)) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[(b2 & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

/// Statically verifies a raw `.entpkg` Capability Package archive (v1 or v2):
/// validates wire integrity, decompresses v2 payload, re-derives canonical
/// `pkg_hash`, and checks any attached NIST FIPS 204/205 Post-Quantum
/// signature. Returns a thread-local JSON trust report on success, or NULL
/// with `entelechy_open_error()` set on rejection.
///
/// # Safety
/// `data` points to `len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_verify_package_json(
    data: *const u8,
    len: usize,
) -> *const c_char {
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<String, String> {
        if data.is_null() || len == 0 {
            return Err("package archive bytes are empty".to_owned());
        }
        let bytes = unsafe { std::slice::from_raw_parts(data, len) };
        if !entelechy_session::capsule::is_package_archive_bytes(bytes) {
            return Err("bytes are not an Entelechy .entpkg capability package archive".to_owned());
        }
        let verified = entelechy_session::capsule::PackageArchive::verify(bytes)?;
        Ok(format_package_trust_json(&verified.trust, bytes.len()))
    }));
    match res {
        Ok(Ok(json)) => store_pq_text(json),
        Ok(Err(err)) => fail_pq_null(err),
        Err(_) => fail_pq_null("panic while verifying .entpkg package".to_owned()),
    }
}

/// Verifies and extracts a raw `.entpkg` Capability Package archive (v1 or v2),
/// returning a thread-local JSON object `{"trust": ..., "files": [...]}` where
/// each file carries `{"path", "text"}` for UTF-8 text files or
/// `{"path", "bytes_base64"}` for binary assets, or NULL with
/// `entelechy_open_error()` set on rejection.
///
/// # Safety
/// `data` points to `len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_extract_package_json(
    data: *const u8,
    len: usize,
) -> *const c_char {
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<String, String> {
        if data.is_null() || len == 0 {
            return Err("package archive bytes are empty".to_owned());
        }
        let bytes = unsafe { std::slice::from_raw_parts(data, len) };
        if !entelechy_session::capsule::is_package_archive_bytes(bytes) {
            return Err("bytes are not an Entelechy .entpkg capability package archive".to_owned());
        }
        let verified = entelechy_session::capsule::PackageArchive::verify(bytes)?;
        let trust_json = format_package_trust_json(&verified.trust, bytes.len());
        let mut out = String::with_capacity(trust_json.len() + bytes.len() * 2 + 128);
        out.push_str("{\"trust\":");
        out.push_str(&trust_json);
        out.push_str(",\"files\":[");
        for (i, (rel, raw)) in verified.files.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str("{\"path\":");
            push_json_str(&mut out, rel);
            if is_text_package_file(rel)
                && let Ok(text) = std::str::from_utf8(raw)
            {
                out.push_str(",\"text\":");
                push_json_str(&mut out, text);
            } else {
                out.push_str(",\"bytes_base64\":");
                push_json_str(&mut out, &encode_base64(raw));
            }
            out.push('}');
        }
        out.push_str("]}");
        Ok(out)
    }));
    match res {
        Ok(Ok(json)) => store_pq_text(json),
        Ok(Err(err)) => fail_pq_null(err),
        Err(_) => fail_pq_null("panic while extracting .entpkg package".to_owned()),
    }
}

/// Compiles, certifies IR proofs, and signs the live document-backed `session`
/// into a Post-Quantum `.entc` World Capsule using the keypair derived from
/// `seed`. Writes the byte length to `*out_len` and returns a thread-local
/// pointer to the `.entc` bytes (valid until the next `entelechy_pack_capsule`
/// call on this thread), or NULL with `*out_len = 0` and `entelechy_open_error()`
/// set on failure.
///
/// # Safety
/// `session` is a live session; `suite`, `title`, and `parent_hash_hex` are NULL
/// or NUL-terminated; `seed` points to `seed_len` bytes; `out_len` is writable.
#[cfg(feature = "full")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_pack_capsule(
    session: *mut EntelechySession,
    suite: *const c_char,
    seed: *const u8,
    seed_len: usize,
    title: *const c_char,
    parent_hash_hex: *const c_char,
    include_sources: c_int,
    out_len: *mut usize,
) -> *const u8 {
    if !out_len.is_null() {
        unsafe { *out_len = 0 };
    }
    let fail = |msg: String| -> *const u8 {
        OPEN_ERROR.with(|slot| *slot.borrow_mut() = c_string(&msg));
        std::ptr::null()
    };
    if out_len.is_null() {
        return fail("out_len pointer is required".to_owned());
    }
    let Some(mut s) = (unsafe { enter(session) }) else {
        return fail("entelechy_pack_capsule needs a live session".to_owned());
    };
    let outcome = catch_unwind(AssertUnwindSafe(|| -> Result<Vec<u8>, String> {
        let suite = parse_pq_suite(suite)?;
        let kp = derive_pq_keypair_from_seed(suite, seed, seed_len)?;
        let title_opt = unsafe { text(title) }
            .map(str::trim)
            .filter(|t| !t.is_empty());
        let parent_opt = match unsafe { text(parent_hash_hex) }
            .map(str::trim)
            .filter(|h| !h.is_empty())
        {
            Some(raw) => {
                let clean = raw.strip_prefix("ent://").unwrap_or(raw);
                let decoded = entelechy_session::pq::decode_hex(clean)?;
                let arr: [u8; 32] = decoded
                    .try_into()
                    .map_err(|_| "parent_hash_hex must be 64 hex chars (32 bytes)".to_owned())?;
                Some(arr)
            }
            None => None,
        };
        let capsule = s.session.pack_capsule(
            title_opt,
            parent_opt,
            include_sources != 0,
            true,
            Vec::new(),
            &kp,
        )?;
        Ok(capsule.encode())
    }));
    match outcome {
        Ok(Ok(bytes)) => CAPSULE_WIRE.with(|slot| {
            let mut buf = slot.borrow_mut();
            *buf = bytes;
            unsafe { *out_len = buf.len() };
            buf.as_ptr()
        }),
        Ok(Err(err)) => {
            s.error = c_string(&err);
            fail(err)
        }
        Err(_) => fail("panic while packing .entc capsule".to_owned()),
    }
}

#[cfg(feature = "full")]
fn format_prepared_capsule_meta_json(
    prepared: &entelechy_session::capsule::PreparedCapsule,
    unsigned_bytes: usize,
) -> String {
    let cap = &prepared.capsule;
    let trust = entelechy_session::capsule::CapsuleTrust {
        suite: cap.suite,
        author_pubkey: cap.author_pubkey.clone(),
        author_fingerprint: cap.author_pubkey.fingerprint(),
        world_hash: cap.world_hash,
        parent_world_hash: cap.parent_world_hash,
        title: cap.title.clone(),
        ir_hashes: cap.ir_hashes.clone(),
        capabilities: cap.capabilities.clone(),
        max_budget: cap.max_budget,
        proofs: cap.proofs.clone(),
        packages: cap.packages.clone(),
        forkable: !cap.sources.is_empty(),
        source_count: cap.sources.len(),
        sandboxed: false,
    };
    let mut json = format_capsule_trust_json(&trust);
    if json.ends_with('}') {
        json.pop();
        json.push_str(",\"signing_digest\":");
        push_json_str(&mut json, &prepared.signing_digest_hex());
        json.push_str(",\"signing_ctx\":");
        push_json_str(
            &mut json,
            std::str::from_utf8(entelechy_session::capsule::CAPSULE_SIGN_CTX)
                .unwrap_or("entelechy.capsule.v1"),
        );
        json.push_str(&format!(",\"unsigned_bytes\":{unsigned_bytes}}}"));
    }
    json
}

/// Compiles, certifies IR proofs, and prepares an unsigned `.entc` World Capsule
/// bound to `author_pubkey_text` (`entpk1:<suite>:<hex>`) without requiring any
/// secret key. Writes the byte length to `*out_len`, populates the companion
/// metadata JSON readable via `entelechy_prepare_capsule_meta()`, and returns a
/// thread-local pointer to the unsigned capsule bytes (valid until the next
/// capsule wire call on this thread), or NULL with `entelechy_open_error()` set.
///
/// # Safety
/// `session` is a live session; `author_pubkey_text` is NUL-terminated; `title`
/// and `parent_hash_hex` are NULL or NUL-terminated; `out_len` is writable.
#[cfg(feature = "full")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_prepare_capsule(
    session: *mut EntelechySession,
    author_pubkey_text: *const c_char,
    title: *const c_char,
    parent_hash_hex: *const c_char,
    include_sources: c_int,
    out_len: *mut usize,
) -> *const u8 {
    if !out_len.is_null() {
        unsafe { *out_len = 0 };
    }
    PREPARE_META.with(|slot| *slot.borrow_mut() = CString::default());
    let fail = |msg: String| -> *const u8 {
        OPEN_ERROR.with(|slot| *slot.borrow_mut() = c_string(&msg));
        std::ptr::null()
    };
    if out_len.is_null() {
        return fail("out_len pointer is required".to_owned());
    }
    let Some(mut s) = (unsafe { enter(session) }) else {
        return fail("entelechy_prepare_capsule needs a live session".to_owned());
    };
    let outcome = catch_unwind(AssertUnwindSafe(|| -> Result<(Vec<u8>, String), String> {
        let pk_str = unsafe { text(author_pubkey_text) }
            .map(str::trim)
            .filter(|t| !t.is_empty())
            .ok_or_else(|| "author_pubkey_text is required".to_owned())?;
        let author_pubkey = entelechy_session::pq::PqPublicKey::decode_text(pk_str)?;
        let title_opt = unsafe { text(title) }
            .map(str::trim)
            .filter(|t| !t.is_empty());
        let parent_opt = match unsafe { text(parent_hash_hex) }
            .map(str::trim)
            .filter(|h| !h.is_empty())
        {
            Some(raw) => {
                let clean = raw.strip_prefix("ent://").unwrap_or(raw);
                let decoded = entelechy_session::pq::decode_hex(clean)?;
                let arr: [u8; 32] = decoded
                    .try_into()
                    .map_err(|_| "parent_hash_hex must be 64 hex chars (32 bytes)".to_owned())?;
                Some(arr)
            }
            None => None,
        };
        let prepared = s.session.prepare_capsule(
            title_opt,
            parent_opt,
            include_sources != 0,
            true,
            Vec::new(),
            &author_pubkey,
        )?;
        let unsigned = prepared.encode_unsigned();
        let meta = format_prepared_capsule_meta_json(&prepared, unsigned.len());
        Ok((unsigned, meta))
    }));
    match outcome {
        Ok(Ok((bytes, meta))) => {
            PREPARE_META.with(|slot| *slot.borrow_mut() = c_string(&meta));
            CAPSULE_WIRE.with(|slot| {
                let mut buf = slot.borrow_mut();
                *buf = bytes;
                unsafe { *out_len = buf.len() };
                buf.as_ptr()
            })
        }
        Ok(Err(err)) => {
            s.error = c_string(&err);
            fail(err)
        }
        Err(_) => fail("panic while preparing .entc capsule".to_owned()),
    }
}

/// Returns the thread-local JSON metadata from the last successful
/// `entelechy_prepare_capsule` call (`signing_digest`, `signing_ctx`,
/// `world_hash`, `proofs`, `capabilities`, `unsigned_bytes`), or NULL if none.
#[unsafe(no_mangle)]
pub extern "C" fn entelechy_prepare_capsule_meta() -> *const c_char {
    PREPARE_META.with(|slot| {
        let s = slot.borrow();
        if s.as_bytes().is_empty() {
            std::ptr::null()
        } else {
            s.as_ptr()
        }
    })
}

/// Attaches a detached Post-Quantum `signature` to an unsigned `.entc` capsule
/// from `entelechy_prepare_capsule`, runs full zero-trust structural and proof
/// verification, writes the sealed byte length to `*out_len`, and returns a
/// thread-local pointer to the signed `.entc` bytes, or NULL on error.
///
/// # Safety
/// `unsigned_data` points to `unsigned_len` bytes; `signature` points to
/// `signature_len` bytes; `out_len` is writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_seal_capsule(
    unsigned_data: *const u8,
    unsigned_len: usize,
    signature: *const u8,
    signature_len: usize,
    out_len: *mut usize,
) -> *const u8 {
    if !out_len.is_null() {
        unsafe { *out_len = 0 };
    }
    let fail = |msg: String| -> *const u8 {
        OPEN_ERROR.with(|slot| *slot.borrow_mut() = c_string(&msg));
        std::ptr::null()
    };
    if out_len.is_null() {
        return fail("out_len pointer is required".to_owned());
    }
    let outcome = catch_unwind(AssertUnwindSafe(|| -> Result<Vec<u8>, String> {
        if unsigned_data.is_null() || unsigned_len == 0 {
            return Err("unsigned capsule bytes are empty".to_owned());
        }
        if signature.is_null() || signature_len == 0 {
            return Err("capsule signature bytes are empty".to_owned());
        }
        let unsigned = unsafe { std::slice::from_raw_parts(unsigned_data, unsigned_len) };
        let sig = unsafe { std::slice::from_raw_parts(signature, signature_len) };
        let sealed = entelechy_session::capsule::Capsule::seal_encoded(unsigned, sig)?;
        let wire = sealed.encode();
        let _ = entelechy_session::capsule::Capsule::verify(&wire)?;
        Ok(wire)
    }));
    match outcome {
        Ok(Ok(bytes)) => CAPSULE_WIRE.with(|slot| {
            let mut buf = slot.borrow_mut();
            *buf = bytes;
            unsafe { *out_len = buf.len() };
            buf.as_ptr()
        }),
        Ok(Err(err)) => fail(err),
        Err(_) => fail("panic while sealing .entc capsule".to_owned()),
    }
}

fn push_json_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                use std::fmt::Write;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}
