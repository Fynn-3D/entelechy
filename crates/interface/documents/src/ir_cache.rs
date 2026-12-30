//! Content-addressed two-tier Kernel IR cache (process memory + persistent disk)
//! and pre-linked Creation Organ IR pack loader.
//!
//! Each compiled [`entelechy_ir::Validated`] module is keyed strictly by the
//! SHA-256 digest of `(IR_VERSION, ABI_VERSION, LANGUAGE_VERSION, kernel_id,
//! kernel_text, declarations_key)` — independent of file paths, so repeated
//! runs, Creation Organ mounts, `.replay` suites, and multi-branch `trial`
//! shadows reuse validated IR with zero re-lowering or re-optimization.
//!
//! Persistent disk caching follows the same convention as
//! `ENTELECHY_PIPELINE_CACHE`: stored in the OS user cache directory under
//! `entelechy/ir-cache/`, overridable with `ENTELECHY_IR_CACHE=<dir>`, and
//! disabled with `ENTELECHY_IR_CACHE=0`. Every disk or organ-pack payload is
//! re-validated by [`entelechy_ir::binary::decode_module`] before entering a
//! runtime, so stale or corrupt bytes safely fall back to fresh compilation.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{OnceLock, RwLock};

use entelechy_ir::{ABI_VERSION, IR_VERSION, KernelId, Validated};

/// Environment variable overriding or disabling (`0`) the persistent IR cache.
pub const IR_CACHE_ENV: &str = "ENTELECHY_IR_CACHE";

/// Bump whenever compiler lowering or optimizer output semantics change without
/// raising `IR_VERSION` or `ABI_VERSION`.
const CACHE_SALT: &[u8] = b"entelechy-ir-cache-v2";

/// Maximum in-process cached modules before eviction keeps RAM bounded.
const MAX_MEMORY_ENTRIES: usize = 8192;

/// Maximum on-disk entry size accepted (16 MiB) to bound startup reads.
#[cfg(not(target_arch = "wasm32"))]
const MAX_DISK_ENTRY_BYTES: u64 = 16 * 1024 * 1024;

/// Process-wide IR cache telemetry snapshot.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IrCacheStats {
    /// Lookups satisfied directly from the shared in-process memory table.
    pub memory_hits: u64,
    /// Lookups satisfied from the persistent on-disk IR cache.
    pub disk_hits: u64,
    /// Lookups that missed both tiers and ran full compilation.
    pub misses: u64,
    /// Modules pre-seeded from pre-linked organ IR packs.
    pub pack_seeded: u64,
}

static MEMORY_HITS: AtomicU64 = AtomicU64::new(0);
static DISK_HITS: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);
static PACK_SEEDED: AtomicU64 = AtomicU64::new(0);

fn memory_store() -> &'static RwLock<HashMap<[u8; 32], Validated>> {
    static STORE: OnceLock<RwLock<HashMap<[u8; 32], Validated>>> = OnceLock::new();
    STORE.get_or_init(|| RwLock::new(HashMap::new()))
}

/// Returns a snapshot of process-wide IR cache telemetry.
pub fn stats() -> IrCacheStats {
    IrCacheStats {
        memory_hits: MEMORY_HITS.load(Ordering::Relaxed),
        disk_hits: DISK_HITS.load(Ordering::Relaxed),
        misses: MISSES.load(Ordering::Relaxed),
        pack_seeded: PACK_SEEDED.load(Ordering::Relaxed),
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

/// Stores a newly compiled validated IR module in L1 memory and persists it
/// atomically to the L2 disk cache when enabled.
pub fn put(digest: [u8; 32], module: &Validated) {
    insert_memory(digest, module.clone());
    #[cfg(not(target_arch = "wasm32"))]
    write_disk(&digest, module);
}

/// Pre-seeds the L1 memory cache from a pre-linked binary IR pack produced by
/// [`entelechy_ir::binary::encode_pack`] (for example embedded in a Creation
/// Organ archive or sibling `organ.ir` file). Returns the number of modules
/// validated and seeded.
pub fn seed_pack(bytes: &[u8]) -> Result<usize, String> {
    let entries = entelechy_ir::binary::decode_pack(bytes)?;
    let count = entries.len();
    if count > 0 {
        let mut map = memory_store()
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if map.len() + count > MAX_MEMORY_ENTRIES {
            map.clear();
        }
        for (digest, module) in entries {
            map.insert(digest, module);
        }
        PACK_SEEDED.fetch_add(count as u64, Ordering::Relaxed);
    }
    Ok(count)
}

/// Encodes every currently cached module matching `digests` into one compact
/// pre-linked binary IR pack.
pub fn export_pack(digests: &[[u8; 32]]) -> Vec<u8> {
    let map = memory_store()
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut entries: Vec<([u8; 32], &Validated)> = Vec::with_capacity(digests.len());
    for digest in digests {
        if let Some(module) = map.get(digest) {
            entries.push((*digest, module));
        }
    }
    entelechy_ir::binary::encode_pack(&entries)
}

/// Encodes every currently memory-cached module whose [`KernelId`] appears in
/// `ids` (or all memory-cached modules when `ids` is `None`) into one
/// deterministic pre-linked binary IR pack, returning `(bytes, module_count)`.
pub fn export_pack_for_ids(ids: Option<&std::collections::BTreeSet<KernelId>>) -> (Vec<u8>, usize) {
    let map = memory_store()
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut entries: Vec<([u8; 32], &Validated)> = map
        .iter()
        .filter(|(_, module)| ids.is_none_or(|wanted| wanted.contains(&module.manifest.id)))
        .map(|(digest, module)| (*digest, module))
        .collect();
    entries.sort_by_key(|(a, _)| *a);
    let count = entries.len();
    let bytes = entelechy_ir::binary::encode_pack(&entries);
    (bytes, count)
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

        // Pre-linked pack round-trip seeds L1 memory directly.
        let pack = entelechy_ir::binary::encode_pack(&[(digest, &module)]);
        let seeded = seed_pack(&pack).unwrap();
        assert_eq!(seeded, 1);
        let hit = get(&digest).expect("seeded module hits L1 memory");
        assert_eq!(*hit, *module);
    }
}
