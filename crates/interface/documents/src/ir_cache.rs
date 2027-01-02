//! Content-addressed two-tier Kernel IR cache (process memory + persistent disk).
//!
//! Each compiled [`entelechy_ir::Validated`] module is keyed strictly by the
//! SHA-256 digest of `(IR_VERSION, ABI_VERSION, LANGUAGE_VERSION, kernel_id,
//! kernel_text, declarations_key)` — independent of file paths, so repeated
//! runs, `.replay` suites, and multi-branch `trial` shadows reuse validated IR
//! with zero re-lowering or re-optimization.
//!
//! Persistent disk caching follows the same convention as
//! `ENTELECHY_PIPELINE_CACHE`: stored in the OS user cache directory under
//! `entelechy/ir-cache/`, overridable with `ENTELECHY_IR_CACHE=<dir>`, and
//! disabled with `ENTELECHY_IR_CACHE=0`. Every disk payload is re-validated by
//! [`entelechy_ir::binary::decode_module`] before entering a runtime, so stale
//! or corrupt bytes safely fall back to fresh compilation.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{OnceLock, RwLock};

use entelechy_ir::{ABI_VERSION, IR_VERSION, KernelId, Validated};

/// Environment variable overriding or disabling (`0`) the persistent IR cache.
pub const IR_CACHE_ENV: &str = "ENTELECHY_IR_CACHE";

/// Bump whenever compiler lowering or optimizer output semantics change without
/// raising `IR_VERSION` or `ABI_VERSION`.
const CACHE_SALT: &[u8] = b"entelechy-ir-cache-v3";

/// Domain separator for persistent function-check clean verdicts.
const FN_CHECK_SALT: &[u8] = b"entelechy-fn-check-v1";

/// Domain separator for persistent passing replay verdicts.
const REPLAY_VERDICT_SALT: &[u8] = b"entelechy-replay-verdict-v1";

/// Binary magic header for persisted clean function-check verdicts.
#[cfg(not(target_arch = "wasm32"))]
const FN_CHECK_MAGIC: &[u8; 8] = b"ENTFNOK1";

/// Binary magic header for persisted passing replay verdicts.
#[cfg(not(target_arch = "wasm32"))]
const REPLAY_VERDICT_MAGIC: &[u8; 8] = b"ENTRP001";

/// Maximum in-process cached modules before eviction keeps RAM bounded.
const MAX_MEMORY_ENTRIES: usize = 8192;

/// Maximum in-process cached clean function-check and replay verdicts.
const MAX_VERDICT_MEMORY_ENTRIES: usize = 16384;

/// Maximum on-disk entry size accepted (16 MiB) to bound startup reads.
#[cfg(not(target_arch = "wasm32"))]
const MAX_DISK_ENTRY_BYTES: u64 = 16 * 1024 * 1024;

/// Soft ceiling on total disk cache bytes before periodic oldest-first pruning.
#[cfg(not(target_arch = "wasm32"))]
const MAX_DISK_CACHE_BYTES: u64 = 256 * 1024 * 1024;

/// Target byte watermark after periodic disk cache pruning.
#[cfg(not(target_arch = "wasm32"))]
const PRUNE_TARGET_BYTES: u64 = 192 * 1024 * 1024;

/// Run bounded disk pruning once every N persistent cache writes.
#[cfg(not(target_arch = "wasm32"))]
const PRUNE_EVERY_WRITES: u64 = 256;

/// Process-wide incremental cache telemetry snapshot.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IrCacheStats {
    /// Lookups satisfied directly from the shared in-process memory table.
    pub memory_hits: u64,
    /// Lookups satisfied from the persistent on-disk IR cache.
    pub disk_hits: u64,
    /// Lookups that missed both tiers and ran full compilation.
    pub misses: u64,
    /// Clean document function-check verdicts satisfied from memory or disk.
    pub fn_check_hits: u64,
    /// Passing replay verdicts satisfied from the persistent verdict store.
    pub replay_hits: u64,
}

/// Persisted passing replay summary verified by canonical content digest.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReplayVerdict {
    /// Number of frames executed in the passing replay.
    pub frames: usize,
    /// Number of `expect` assertions checked in the passing replay.
    pub checks: usize,
}

static MEMORY_HITS: AtomicU64 = AtomicU64::new(0);
static DISK_HITS: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);
static FN_CHECK_HITS: AtomicU64 = AtomicU64::new(0);
static REPLAY_HITS: AtomicU64 = AtomicU64::new(0);
#[cfg(not(target_arch = "wasm32"))]
static DISK_WRITES: AtomicU64 = AtomicU64::new(0);

fn memory_store() -> &'static RwLock<HashMap<[u8; 32], Validated>> {
    static STORE: OnceLock<RwLock<HashMap<[u8; 32], Validated>>> = OnceLock::new();
    STORE.get_or_init(|| RwLock::new(HashMap::new()))
}

fn fn_check_memory_store() -> &'static RwLock<HashSet<[u8; 32]>> {
    static STORE: OnceLock<RwLock<HashSet<[u8; 32]>>> = OnceLock::new();
    STORE.get_or_init(|| RwLock::new(HashSet::new()))
}

fn replay_memory_store() -> &'static RwLock<HashMap<[u8; 32], ReplayVerdict>> {
    static STORE: OnceLock<RwLock<HashMap<[u8; 32], ReplayVerdict>>> = OnceLock::new();
    STORE.get_or_init(|| RwLock::new(HashMap::new()))
}

/// Returns a snapshot of process-wide IR and verdict cache telemetry.
pub fn stats() -> IrCacheStats {
    IrCacheStats {
        memory_hits: MEMORY_HITS.load(Ordering::Relaxed),
        disk_hits: DISK_HITS.load(Ordering::Relaxed),
        misses: MISSES.load(Ordering::Relaxed),
        fn_check_hits: FN_CHECK_HITS.load(Ordering::Relaxed),
        replay_hits: REPLAY_HITS.load(Ordering::Relaxed),
    }
}

/// Length-framed, domain-separated FIPS 180-4 SHA-256 digest builder shared
/// across Entelechy's persistent incremental store tiers (zero external deps).
pub struct DigestBuilder(Sha256);

impl DigestBuilder {
    /// Begins a new digest scoped to `domain` and the active compiler/IR/ABI versions.
    pub fn new(domain: &[u8]) -> Self {
        let mut h = Sha256::new();
        h.update(&(domain.len() as u64).to_le_bytes());
        h.update(domain);
        let ver = env!("CARGO_PKG_VERSION").as_bytes();
        h.update(&(ver.len() as u64).to_le_bytes());
        h.update(ver);
        h.update(&IR_VERSION.to_le_bytes());
        h.update(&ABI_VERSION.to_le_bytes());
        h.update(&entelechy_language::LANGUAGE_VERSION.to_le_bytes());
        Self(h)
    }

    /// Feeds raw fixed-width bytes into the digest.
    pub fn raw(&mut self, bytes: &[u8]) {
        self.0.update(bytes);
    }

    /// Feeds length-framed bytes into the digest.
    pub fn bytes(&mut self, bytes: &[u8]) {
        self.0.update(&(bytes.len() as u64).to_le_bytes());
        self.0.update(bytes);
    }

    /// Feeds a length-framed UTF-8 string into the digest.
    pub fn str(&mut self, text: &str) {
        self.bytes(text.as_bytes());
    }

    /// Feeds a `u64` in little-endian order.
    pub fn u64(&mut self, value: u64) {
        self.0.update(&value.to_le_bytes());
    }

    /// Feeds a `u32` in little-endian order.
    pub fn u32(&mut self, value: u32) {
        self.0.update(&value.to_le_bytes());
    }

    /// Feeds a `bool` as `0u8` or `1u8`.
    pub fn bool(&mut self, value: bool) {
        self.0.update(&[u8::from(value)]);
    }

    /// Finalizes and returns the 256-bit digest.
    pub fn finish(self) -> [u8; 32] {
        self.0.finalize()
    }
}

/// Begins a canonical digest builder for a replay verdict key.
pub fn replay_digest_builder() -> DigestBuilder {
    DigestBuilder::new(REPLAY_VERDICT_SALT)
}

/// Whether persistent on-disk caching is enabled in the current environment.
pub fn disk_enabled() -> bool {
    #[cfg(not(target_arch = "wasm32"))]
    {
        disk_cache_dir().is_some()
    }
    #[cfg(target_arch = "wasm32")]
    {
        false
    }
}

/// Computes the deterministic, path-independent SHA-256 key for a Kernel's
/// compiled IR module.
pub fn key(id: &KernelId, text: &str, declarations: &str) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(CACHE_SALT);
    h.update(env!("CARGO_PKG_VERSION").as_bytes());
    h.update(&IR_VERSION.to_le_bytes());
    h.update(&ABI_VERSION.to_le_bytes());
    h.update(&entelechy_language::LANGUAGE_VERSION.to_le_bytes());
    let id_str = id.to_string();
    h.update(&(id_str.len() as u64).to_le_bytes());
    h.update(id_str.as_bytes());
    h.update(&(text.len() as u64).to_le_bytes());
    h.update(text.as_bytes());
    h.update(&(declarations.len() as u64).to_le_bytes());
    h.update(declarations.as_bytes());
    h.finalize()
}

/// Looks up a previously validated IR module by content digest in L1 memory,
/// falling back to L2 persistent disk cache on native targets.
pub fn get(digest: &[u8; 32]) -> Option<Validated> {
    {
        let map = memory_store()
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(module) = map.get(digest) {
            MEMORY_HITS.fetch_add(1, Ordering::Relaxed);
            return Some(module.clone());
        }
    }
    #[cfg(not(target_arch = "wasm32"))]
    if let Some(module) = read_disk(digest) {
        DISK_HITS.fetch_add(1, Ordering::Relaxed);
        insert_memory(*digest, module.clone());
        return Some(module);
    }
    MISSES.fetch_add(1, Ordering::Relaxed);
    None
}

/// Computes the deterministic, path-independent SHA-256 key for a clean
/// document function-check verdict.
pub fn fn_check_key(own_decls: &str, inherited_decls: &str) -> [u8; 32] {
    let mut h = DigestBuilder::new(FN_CHECK_SALT);
    h.str(own_decls);
    h.str(inherited_decls);
    h.finish()
}

/// Returns `true` if a clean (zero-error) function-check verdict for `digest`
/// is cached in memory or verified on disk.
pub fn fn_check_hit(digest: &[u8; 32]) -> bool {
    {
        let set = fn_check_memory_store()
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if set.contains(digest) {
            FN_CHECK_HITS.fetch_add(1, Ordering::Relaxed);
            return true;
        }
    }
    #[cfg(not(target_arch = "wasm32"))]
    if read_fn_check_disk(digest) {
        FN_CHECK_HITS.fetch_add(1, Ordering::Relaxed);
        insert_fn_check_memory(*digest);
        return true;
    }
    false
}

/// Records a clean (zero-error) function-check verdict in L1 memory and
/// persists it atomically to L2 disk when enabled.
pub fn fn_check_put(digest: [u8; 32]) {
    insert_fn_check_memory(digest);
    #[cfg(not(target_arch = "wasm32"))]
    write_fn_check_disk(&digest);
}

fn insert_fn_check_memory(digest: [u8; 32]) {
    let mut set = fn_check_memory_store()
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if set.len() >= MAX_VERDICT_MEMORY_ENTRIES {
        set.clear();
    }
    set.insert(digest);
}

/// Looks up a previously verified passing replay verdict in L1 memory or L2
/// persistent disk storage.
pub fn replay_verdict_get(digest: &[u8; 32]) -> Option<ReplayVerdict> {
    {
        let map = replay_memory_store()
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(&verdict) = map.get(digest) {
            REPLAY_HITS.fetch_add(1, Ordering::Relaxed);
            return Some(verdict);
        }
    }
    #[cfg(not(target_arch = "wasm32"))]
    if let Some(verdict) = read_replay_verdict_disk(digest) {
        REPLAY_HITS.fetch_add(1, Ordering::Relaxed);
        insert_replay_memory(*digest, verdict);
        return Some(verdict);
    }
    None
}

/// Records a passing replay verdict in L1 memory and persists a checksummed
/// envelope atomically to L2 disk when enabled.
pub fn replay_verdict_put(digest: [u8; 32], verdict: ReplayVerdict) {
    insert_replay_memory(digest, verdict);
    #[cfg(not(target_arch = "wasm32"))]
    write_replay_verdict_disk(&digest, verdict);
}

fn insert_replay_memory(digest: [u8; 32], verdict: ReplayVerdict) {
    let mut map = replay_memory_store()
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if map.len() >= MAX_VERDICT_MEMORY_ENTRIES {
        map.clear();
    }
    map.insert(digest, verdict);
}

/// Evicts oldest persisted entries in the active disk cache directory until
/// total cached bytes sit at or below `max_bytes`; returns how many files were
/// removed.
#[cfg(not(target_arch = "wasm32"))]
pub fn prune_disk(max_bytes: u64) -> usize {
    let Some(dir) = disk_cache_dir() else {
        return 0;
    };
    prune_disk_in(&dir, max_bytes)
}

/// Stores a newly compiled validated IR module in L1 memory and persists it
/// atomically to the L2 disk cache when enabled.
pub fn put(digest: [u8; 32], module: &Validated) {
    insert_memory(digest, module.clone());
    #[cfg(not(target_arch = "wasm32"))]
    write_disk(&digest, module);
}

/// Number of validated IR modules currently held in the process-wide L1 memory
/// cache.
pub fn memory_len() -> usize {
    memory_store()
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .len()
}

fn insert_memory(digest: [u8; 32], module: Validated) {
    let mut map = memory_store()
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if map.len() >= MAX_MEMORY_ENTRIES {
        map.clear();
    }
    map.insert(digest, module);
}

/// Platform-native cache directory for `entelechy/<leaf>` (`Library/Caches` on
/// macOS, `LOCALAPPDATA`/`APPDATA` on Windows, `XDG_CACHE_HOME` or
/// `$HOME/.cache` on other Unix platforms).
#[cfg(not(target_arch = "wasm32"))]
pub fn platform_cache_dir(leaf: &str) -> Option<std::path::PathBuf> {
    #[cfg(target_os = "macos")]
    {
        std::env::var_os("HOME").map(|h| {
            std::path::PathBuf::from(h)
                .join("Library")
                .join("Caches")
                .join("entelechy")
                .join(leaf)
        })
    }
    #[cfg(target_os = "windows")]
    {
        std::env::var_os("LOCALAPPDATA")
            .or_else(|| std::env::var_os("APPDATA"))
            .map(|d| std::path::PathBuf::from(d).join("entelechy").join(leaf))
    }
    #[cfg(all(not(target_os = "macos"), not(target_os = "windows")))]
    {
        if let Some(xdg) = std::env::var_os("XDG_CACHE_HOME")
            && !xdg.is_empty()
        {
            return Some(std::path::PathBuf::from(xdg).join("entelechy").join(leaf));
        }
        std::env::var_os("HOME").map(|h| {
            std::path::PathBuf::from(h)
                .join(".cache")
                .join("entelechy")
                .join(leaf)
        })
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn disk_cache_dir() -> Option<std::path::PathBuf> {
    if let Some(raw) = std::env::var_os(IR_CACHE_ENV) {
        let text = raw.to_string_lossy();
        let trimmed = text.trim();
        if trimmed.is_empty()
            || trimmed == "0"
            || trimmed.eq_ignore_ascii_case("false")
            || trimmed.eq_ignore_ascii_case("off")
        {
            return None;
        }
        return Some(std::path::PathBuf::from(raw));
    }
    platform_cache_dir("ir-cache")
}

#[cfg(not(target_arch = "wasm32"))]
fn hex_digest(digest: &[u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for &b in digest {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

#[cfg(not(target_arch = "wasm32"))]
fn read_disk_in(dir: &std::path::Path, digest: &[u8; 32]) -> Option<Validated> {
    let hex = hex_digest(digest);
    let path = dir.join(&hex[..2]).join(format!("{hex}.entir"));
    let meta = std::fs::metadata(&path).ok()?;
    if !meta.is_file() || meta.len() == 0 || meta.len() > MAX_DISK_ENTRY_BYTES {
        return None;
    }
    let bytes = std::fs::read(&path).ok()?;
    entelechy_ir::binary::decode_module(&bytes).ok()
}

#[cfg(not(target_arch = "wasm32"))]
fn read_disk(digest: &[u8; 32]) -> Option<Validated> {
    let dir = disk_cache_dir()?;
    read_disk_in(&dir, digest)
}

#[cfg(not(target_arch = "wasm32"))]
fn write_disk_in(dir: &std::path::Path, digest: &[u8; 32], module: &Validated) {
    use crate::store::{Disk, Store};

    let hex = hex_digest(digest);
    let path = dir.join(&hex[..2]).join(format!("{hex}.entir"));
    let bytes = entelechy_ir::binary::encode_module(module);
    // Verify serialized bytes decode cleanly back to the exact semantic hash
    // before committing atomically to disk so corrupt payloads never poison
    // the persistent cache across processes.
    let Ok(roundtrip) = entelechy_ir::binary::decode_module(&bytes) else {
        return;
    };
    if roundtrip.semantic_hash() != module.semantic_hash() {
        return;
    }
    let _ = Disk::default().write(&path, &bytes);
}

#[cfg(not(target_arch = "wasm32"))]
fn write_disk(digest: &[u8; 32], module: &Validated) {
    let Some(dir) = disk_cache_dir() else {
        return;
    };
    write_disk_in(&dir, digest, module);
    note_disk_write(&dir);
}

#[cfg(not(target_arch = "wasm32"))]
fn read_fn_check_disk_in(dir: &std::path::Path, digest: &[u8; 32]) -> bool {
    let hex = hex_digest(digest);
    let path = dir.join("fn").join(&hex[..2]).join(format!("{hex}.ok"));
    let Ok(bytes) = std::fs::read(&path) else {
        return false;
    };
    bytes.len() == 40 && &bytes[..8] == FN_CHECK_MAGIC && &bytes[8..40] == digest
}

#[cfg(not(target_arch = "wasm32"))]
fn read_fn_check_disk(digest: &[u8; 32]) -> bool {
    let Some(dir) = disk_cache_dir() else {
        return false;
    };
    read_fn_check_disk_in(&dir, digest)
}

#[cfg(not(target_arch = "wasm32"))]
fn write_fn_check_disk_in(dir: &std::path::Path, digest: &[u8; 32]) {
    use crate::store::{Disk, Store};

    let hex = hex_digest(digest);
    let path = dir.join("fn").join(&hex[..2]).join(format!("{hex}.ok"));
    let mut payload = [0u8; 40];
    payload[..8].copy_from_slice(FN_CHECK_MAGIC);
    payload[8..40].copy_from_slice(digest);
    let _ = Disk::default().write(&path, &payload);
}

#[cfg(not(target_arch = "wasm32"))]
fn write_fn_check_disk(digest: &[u8; 32]) {
    let Some(dir) = disk_cache_dir() else {
        return;
    };
    write_fn_check_disk_in(&dir, digest);
    note_disk_write(&dir);
}

#[cfg(not(target_arch = "wasm32"))]
fn encode_replay_verdict(digest: &[u8; 32], verdict: ReplayVerdict) -> [u8; 88] {
    let mut buf = [0u8; 88];
    buf[..8].copy_from_slice(REPLAY_VERDICT_MAGIC);
    buf[8..40].copy_from_slice(digest);
    buf[40..48].copy_from_slice(&(verdict.frames as u64).to_le_bytes());
    buf[48..56].copy_from_slice(&(verdict.checks as u64).to_le_bytes());
    let mut h = Sha256::new();
    h.update(&buf[..56]);
    buf[56..88].copy_from_slice(&h.finalize());
    buf
}

#[cfg(not(target_arch = "wasm32"))]
fn decode_replay_verdict(digest: &[u8; 32], bytes: &[u8]) -> Option<ReplayVerdict> {
    if bytes.len() != 88 || &bytes[..8] != REPLAY_VERDICT_MAGIC || &bytes[8..40] != digest {
        return None;
    }
    let mut h = Sha256::new();
    h.update(&bytes[..56]);
    if h.finalize() != bytes[56..88] {
        return None;
    }
    let frames = u64::from_le_bytes(bytes[40..48].try_into().ok()?);
    let checks = u64::from_le_bytes(bytes[48..56].try_into().ok()?);
    Some(ReplayVerdict {
        frames: usize::try_from(frames).ok()?,
        checks: usize::try_from(checks).ok()?,
    })
}

#[cfg(not(target_arch = "wasm32"))]
fn read_replay_verdict_disk_in(dir: &std::path::Path, digest: &[u8; 32]) -> Option<ReplayVerdict> {
    let hex = hex_digest(digest);
    let path = dir.join("replay").join(&hex[..2]).join(format!("{hex}.ok"));
    let bytes = std::fs::read(&path).ok()?;
    decode_replay_verdict(digest, &bytes)
}

#[cfg(not(target_arch = "wasm32"))]
fn read_replay_verdict_disk(digest: &[u8; 32]) -> Option<ReplayVerdict> {
    let dir = disk_cache_dir()?;
    read_replay_verdict_disk_in(&dir, digest)
}

#[cfg(not(target_arch = "wasm32"))]
fn write_replay_verdict_disk_in(dir: &std::path::Path, digest: &[u8; 32], verdict: ReplayVerdict) {
    use crate::store::{Disk, Store};

    let hex = hex_digest(digest);
    let path = dir.join("replay").join(&hex[..2]).join(format!("{hex}.ok"));
    let payload = encode_replay_verdict(digest, verdict);
    let _ = Disk::default().write(&path, &payload);
}

#[cfg(not(target_arch = "wasm32"))]
fn write_replay_verdict_disk(digest: &[u8; 32], verdict: ReplayVerdict) {
    let Some(dir) = disk_cache_dir() else {
        return;
    };
    write_replay_verdict_disk_in(&dir, digest, verdict);
    note_disk_write(&dir);
}

#[cfg(not(target_arch = "wasm32"))]
fn note_disk_write(dir: &std::path::Path) {
    let count = DISK_WRITES.fetch_add(1, Ordering::Relaxed) + 1;
    if count.is_multiple_of(PRUNE_EVERY_WRITES) {
        let _ = prune_disk_over(dir, MAX_DISK_CACHE_BYTES, PRUNE_TARGET_BYTES);
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn collect_cache_files(
    dir: &std::path::Path,
    out: &mut Vec<(std::path::PathBuf, u64, std::time::SystemTime)>,
) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_cache_files(&path, out);
        } else if path.is_file()
            && let Some(ext) = path.extension().and_then(|e| e.to_str())
            && matches!(ext, "entir" | "ok")
            && let Ok(meta) = entry.metadata()
        {
            let mtime = meta.modified().unwrap_or(std::time::UNIX_EPOCH);
            out.push((path, meta.len(), mtime));
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn prune_disk_over(dir: &std::path::Path, trigger_bytes: u64, target_bytes: u64) -> usize {
    use crate::store::{Disk, Store};

    let mut files = Vec::new();
    collect_cache_files(dir, &mut files);
    let mut total: u64 = files.iter().map(|(_, len, _)| *len).sum();
    if total <= trigger_bytes {
        return 0;
    }
    files.sort_by_key(|(_, _, mtime)| *mtime);
    let disk = Disk::default();
    let mut removed = 0usize;
    for (path, len, _) in files {
        if total <= target_bytes {
            break;
        }
        if disk.remove(&path).is_ok() {
            total = total.saturating_sub(len);
            removed += 1;
        }
    }
    removed
}

#[cfg(not(target_arch = "wasm32"))]
fn prune_disk_in(dir: &std::path::Path, max_bytes: u64) -> usize {
    prune_disk_over(dir, max_bytes, max_bytes)
}

/// Pure-Rust FIPS 180-4 SHA-256 hasher (zero external dependencies).
struct Sha256 {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_bits: u64,
}

impl Sha256 {
    fn new() -> Self {
        Self {
            state: [
                0x6a09_e667,
                0xbb67_ae85,
                0x3c6e_f372,
                0xa54f_f53a,
                0x510e_527f,
                0x9b05_688c,
                0x1f83_d9ab,
                0x5be0_cd19,
            ],
            buf: [0u8; 64],
            buf_len: 0,
            total_bits: 0,
        }
    }

    fn update(&mut self, mut data: &[u8]) {
        self.total_bits = self.total_bits.wrapping_add((data.len() as u64) << 3);
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let block = self.buf;
                self.compress(&block);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let block: [u8; 64] = data[..64].try_into().expect("64 bytes");
            self.compress(&block);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    fn finalize(mut self) -> [u8; 32] {
        let bits = self.total_bits;
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            self.buf[self.buf_len..64].fill(0);
            let block = self.buf;
            self.compress(&block);
            self.buf_len = 0;
        }
        self.buf[self.buf_len..56].fill(0);
        self.buf[56..64].copy_from_slice(&bits.to_be_bytes());
        let block = self.buf;
        self.compress(&block);
        let mut out = [0u8; 32];
        for (i, word) in self.state.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }

    fn compress(&mut self, block: &[u8; 64]) {
        const K: [u32; 64] = [
            0x428a_2f98,
            0x7137_4491,
            0xb5c0_fbcf,
            0xe9b5_dba5,
            0x3956_c25b,
            0x59f1_11f1,
            0x923f_82a4,
            0xab1c_5ed5,
            0xd807_aa98,
            0x1283_5b01,
            0x2431_85be,
            0x550c_7dc3,
            0x72be_5d74,
            0x80de_b1fe,
            0x9bdc_06a7,
            0xc19b_f174,
            0xe49b_69c1,
            0xefbe_4786,
            0x0fc1_9dc6,
            0x240c_a1cc,
            0x2de9_2c6f,
            0x4a74_84aa,
            0x5cb0_a9dc,
            0x76f9_88da,
            0x983e_5152,
            0xa831_c66d,
            0xb003_27c8,
            0xbf59_7fc7,
            0xc6e0_0bf3,
            0xd5a7_9147,
            0x06ca_6351,
            0x1429_2967,
            0x27b7_0a85,
            0x2e1b_2138,
            0x4d2c_6dfc,
            0x5338_0d13,
            0x650a_7354,
            0x766a_0abb,
            0x81c2_c92e,
            0x9272_2c85,
            0xa2bf_e8a1,
            0xa81a_664b,
            0xc24b_8b70,
            0xc76c_51a3,
            0xd192_e819,
            0xd699_0624,
            0xf40e_3585,
            0x106a_a070,
            0x19a4_c116,
            0x1e37_6c08,
            0x2748_774c,
            0x34b0_bcb5,
            0x391c_0cb3,
            0x4ed8_aa4a,
            0x5b9c_ca4f,
            0x682e_6ff3,
            0x748f_82ee,
            0x78a5_636f,
            0x84c8_7814,
            0x8cc7_0208,
            0x90be_fffa,
            0xa450_6ceb,
            0xbef9_a3f7,
            0xc671_78f2,
        ];
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes(block[i * 4..i * 4 + 4].try_into().expect("4 bytes"));
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (slot, delta) in self.state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
            *slot = slot.wrapping_add(delta);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_matches_nist_abc_vector() {
        let mut h = Sha256::new();
        h.update(b"abc");
        let got = hex_digest(&h.finalize());
        assert_eq!(
            got,
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn key_changes_with_any_input() {
        let id1 = KernelId::new("a.b", 1).unwrap();
        let id2 = KernelId::new("a.c", 1).unwrap();
        let k1 = key(&id1, "kernel a.b@1 {}", "");
        let k2 = key(&id2, "kernel a.b@1 {}", "");
        let k3 = key(&id1, "kernel a.b@1 { }", "");
        let k4 = key(&id1, "kernel a.b@1 {}", "fn helper()");
        assert_ne!(k1, k2);
        assert_ne!(k1, k3);
        assert_ne!(k1, k4);
    }

    #[test]
    fn disk_round_trip_pack_seed_and_corrupt_recovery() {
        let src = "kernel cache.demo@1 {\n  requires { field.write; }\n  output result: Image;\n  compute {\n    let tint = vec4(1.0, 0.5, 0.25, 1.0);\n    return tint;\n  }\n}\n";
        let doc = entelechy_language::parse_document(src).unwrap();
        let k = &doc.kernels[0];
        let id = KernelId::new("cache.demo", 1).unwrap();
        let module = entelechy_compiler::compile_kernel(k, Some(&id)).unwrap();
        assert!(
            !module.entry.bindings.is_empty(),
            "compiled kernel must retain `let` bindings for trace diagnostics"
        );
        let digest = key(&id, src, "");

        let dir =
            std::env::temp_dir().join(format!("entelechy-ir-cache-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        write_disk_in(&dir, &digest, &module);
        let loaded = read_disk_in(&dir, &digest).expect("cached module loads from disk");
        assert_eq!(*loaded, *module);
        assert_eq!(loaded.entry.bindings, module.entry.bindings);

        // Corrupt the on-disk entry, confirm graceful miss, then verify atomic
        // self-healing when the freshly compiled module is persisted again.
        let hex = hex_digest(&digest);
        let shard_dir = dir.join(&hex[..2]);
        let entry_path = shard_dir.join(format!("{hex}.entir"));
        std::fs::write(&entry_path, b"CORRUPTED_BYTES").unwrap();
        assert!(read_disk_in(&dir, &digest).is_none());
        write_disk_in(&dir, &digest, &module);
        let healed = read_disk_in(&dir, &digest).expect("corrupt entry must self-heal on put");
        assert_eq!(*healed, *module);

        // Concurrent writes for the same digest never collide or leave temp files.
        let handles: Vec<_> = (0..8)
            .map(|_| {
                let dir = dir.clone();
                let module = module.clone();
                std::thread::spawn(move || {
                    for _ in 0..8 {
                        write_disk_in(&dir, &digest, &module);
                    }
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }
        let after_race = read_disk_in(&dir, &digest).expect("valid module after concurrent writes");
        assert_eq!(*after_race, *module);
        let leftovers: Vec<_> = std::fs::read_dir(&shard_dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().ends_with(".writing"))
            .collect();
        assert!(leftovers.is_empty(), "leftover temp files: {leftovers:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn fn_check_and_replay_verdict_disk_roundtrip_tamper_and_prune() {
        let dir = std::env::temp_dir().join(format!(
            "entelechy-verdict-cache-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);

        // 1. Clean function-check verdict roundtrip + corruption rejection.
        let fk1 = fn_check_key("fn a() -> Int { return 1; }", "S0:T0:F0:");
        let fk2 = fn_check_key("fn a() -> Int { return 2; }", "S0:T0:F0:");
        assert_ne!(fk1, fk2);
        assert!(!read_fn_check_disk_in(&dir, &fk1));
        write_fn_check_disk_in(&dir, &fk1);
        assert!(read_fn_check_disk_in(&dir, &fk1));
        assert!(!read_fn_check_disk_in(&dir, &fk2));
        let fhex = hex_digest(&fk1);
        let fpath = dir.join("fn").join(&fhex[..2]).join(format!("{fhex}.ok"));
        std::fs::write(&fpath, b"BAD_HEADER").unwrap();
        assert!(!read_fn_check_disk_in(&dir, &fk1));
        write_fn_check_disk_in(&dir, &fk1);
        assert!(read_fn_check_disk_in(&dir, &fk1));

        // 2. Passing replay verdict envelope roundtrip + tamper checksum rejection.
        let mut rb = replay_digest_builder();
        rb.str("jit");
        rb.str("scene ../scene.esn\nframe 0.0\n");
        let rk = rb.finish();
        let want = ReplayVerdict {
            frames: 38,
            checks: 77,
        };
        assert_eq!(read_replay_verdict_disk_in(&dir, &rk), None);
        write_replay_verdict_disk_in(&dir, &rk, want);
        assert_eq!(read_replay_verdict_disk_in(&dir, &rk), Some(want));
        let rhex = hex_digest(&rk);
        let rpath = dir
            .join("replay")
            .join(&rhex[..2])
            .join(format!("{rhex}.ok"));
        let mut tampered = std::fs::read(&rpath).unwrap();
        tampered[40] ^= 0xff; // flip frames low byte without updating checksum
        std::fs::write(&rpath, &tampered).unwrap();
        assert_eq!(read_replay_verdict_disk_in(&dir, &rk), None);
        write_replay_verdict_disk_in(&dir, &rk, want);
        assert_eq!(read_replay_verdict_disk_in(&dir, &rk), Some(want));

        // 3. Bounded disk pruning evicts files down to target budget.
        let removed = prune_disk_in(&dir, 64);
        assert!(removed >= 1, "expected prune_disk_in to evict entries");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
