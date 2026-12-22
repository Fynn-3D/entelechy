//! Host-side capsule transport: local verified `ent://` CAS cache (written
//! through [`entelechy_documents::store::Disk`]), local `.entc` reading,
//! HTTP/HTTPS fetching, and the optional external `ENTELECHY_402_HELPER` hook.
//!
//! Pure URI and HTTP 402 parsing live in `entelechy_capsule::uri`.

#[cfg(not(target_arch = "wasm32"))]
use std::io::{Read, Write};
#[cfg(not(target_arch = "wasm32"))]
use std::net::TcpStream;
use std::path::PathBuf;
#[cfg(not(target_arch = "wasm32"))]
use std::process::{Command, Stdio};
#[cfg(not(target_arch = "wasm32"))]
use std::time::Duration;

#[cfg(not(target_arch = "wasm32"))]
use super::MAX_CAPSULE_BYTES;
use super::{Capsule, PackageArchive, VerifiedCapsule, VerifiedPackage};
use crate::pq::encode_hex;

pub use entelechy_capsule::uri::{
    FetchOutcome, PackageUri, PaymentChallenge, WorldUri, parse_http_402,
};

fn fallback_temp_dir() -> PathBuf {
    #[cfg(not(target_arch = "wasm32"))]
    {
        std::env::temp_dir()
    }
    #[cfg(target_arch = "wasm32")]
    {
        PathBuf::from(".entelechy-cache")
    }
}

fn capsule_cache_dir(env_var: &str, leaf: &str) -> PathBuf {
    if let Ok(explicit) = std::env::var(env_var)
        && !explicit.trim().is_empty()
    {
        return PathBuf::from(explicit);
    }
    // Preserve `$HOME/.cache/entelechy/<leaf>` on Unix so explicit `HOME`
    // overrides work uniformly across macOS and Linux.
    #[cfg(not(target_os = "windows"))]
    if let Ok(home) = std::env::var("HOME")
        && !home.trim().is_empty()
    {
        return PathBuf::from(home)
            .join(".cache")
            .join("entelechy")
            .join(leaf);
    }
    #[cfg(all(
        target_os = "windows",
        feature = "documents",
        not(target_arch = "wasm32")
    ))]
    if let Some(dir) = entelechy_documents::ir_cache::platform_cache_dir(leaf) {
        return dir;
    }
    #[cfg(all(
        target_os = "windows",
        not(feature = "documents"),
        not(target_arch = "wasm32")
    ))]
    if let Ok(local) = std::env::var("LOCALAPPDATA")
        && !local.trim().is_empty()
    {
        return PathBuf::from(local).join("entelechy").join(leaf);
    }
    fallback_temp_dir().join("entelechy").join(leaf)
}

/// Local content-addressed cache directory (`ENTELECHY_WORLD_CACHE`, else
/// `$HOME/.cache/entelechy/worlds` on Unix or `%LOCALAPPDATA%\entelechy\worlds`
/// on Windows, else `<temp>/entelechy/worlds`).
pub fn cache_dir() -> PathBuf {
    capsule_cache_dir("ENTELECHY_WORLD_CACHE", "worlds")
}

/// Cache file path for a 64-character lowercase hex `world_hash`.
pub fn cache_path(world_hash_hex: &str) -> PathBuf {
    cache_dir().join(format!("{world_hash_hex}.entc"))
}

/// Looks up a cached `.entc` capsule by `world_hash`, verifying its signature
/// and content hash before returning the raw bytes.
pub fn cache_get(world_hash: &[u8; 32]) -> Result<Option<Vec<u8>>, String> {
    let hex = encode_hex(world_hash);
    let path = cache_path(&hex);
    if !path.is_file() {
        return Ok(None);
    }
    let bytes = std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let verified = Capsule::verify(&bytes)?;
    if verified.trust.world_hash != *world_hash {
        return Err(format!(
            "cached capsule {} failed hash integrity check (expected {hex}, got {})",
            path.display(),
            verified.trust.world_hash_hex()
        ));
    }
    Ok(Some(bytes))
}

/// Stores a verified capsule into the local content-addressed cache atomically
/// via [`entelechy_documents::store::Disk`].
pub fn cache_put(verified: &VerifiedCapsule, raw_bytes: &[u8]) -> Result<PathBuf, String> {
    use entelechy_documents::store::{Disk, Store};

    let dest = cache_path(&verified.trust.world_hash_hex());
    Disk::default()
        .write(&dest, raw_bytes)
        .map_err(|e| format!("{}: {e}", dest.display()))?;
    Ok(dest)
}

/// Local content-addressed package cache directory (`ENTELECHY_PKG_CACHE`, else
/// `$HOME/.cache/entelechy/packages` on Unix or
/// `%LOCALAPPDATA%\entelechy\packages` on Windows, else
/// `<temp>/entelechy/packages`).
pub fn pkg_cache_dir() -> PathBuf {
    capsule_cache_dir("ENTELECHY_PKG_CACHE", "packages")
}

/// Returns `true` when `ENTELECHY_PKG_CACHE` is explicitly disabled (`"0"`).
pub fn pkg_cache_disabled() -> bool {
    std::env::var("ENTELECHY_PKG_CACHE").is_ok_and(|v| v.trim() == "0")
}

/// Directory holding verified single-file `.entpkg` archives mounted by name
/// (`<pkg_cache_dir>/shelf/<name>.entpkg`), appended after explicit
/// `ENTELECHY_PACKAGES` directories in [`crate::environment_packages`].
pub fn pkg_shelf_dir() -> PathBuf {
    pkg_cache_dir().join("shelf")
}

/// Content-addressed cache file path for a 64-character lowercase hex `pkg_hash`.
pub fn pkg_hash_path(pkg_hash_hex: &str) -> PathBuf {
    pkg_cache_dir()
        .join("by-hash")
        .join(format!("{pkg_hash_hex}.entpkg"))
}

/// Looks up a cached `.entpkg` archive by `pkg_hash`, verifying its hash and
/// optional PQ signature before returning the raw bytes.
pub fn pkg_cache_get(pkg_hash: &[u8; 32]) -> Result<Option<Vec<u8>>, String> {
    let hex = encode_hex(pkg_hash);
    let path = pkg_hash_path(&hex);
    if !path.is_file() {
        return Ok(None);
    }
    let bytes = std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let verified = PackageArchive::verify(&bytes)?;
    if verified.trust.pkg_hash != *pkg_hash {
        return Err(format!(
            "cached package {} failed hash integrity check (expected {hex}, got {})",
            path.display(),
            verified.trust.pkg_hash_hex()
        ));
    }
    Ok(Some(bytes))
}

/// Stores a verified `.entpkg` archive atomically into the local CAS
/// (`by-hash/<pkg_hash>.entpkg`) and, when the archive carries a valid package
/// name, into the local mounted shelf (`shelf/<name>.entpkg`) via
/// [`entelechy_documents::store::Disk`].
pub fn pkg_cache_put(
    verified: &VerifiedPackage,
    raw_bytes: &[u8],
) -> Result<(PathBuf, Option<PathBuf>), String> {
    use entelechy_documents::store::{Disk, Store};

    let disk = Disk::default();
    let by_hash = pkg_hash_path(&verified.trust.pkg_hash_hex());
    disk.write(&by_hash, raw_bytes)
        .map_err(|e| format!("{}: {e}", by_hash.display()))?;
    let shelf = if !verified.trust.name.is_empty() {
        let dest = pkg_shelf_dir().join(format!("{}.entpkg", verified.trust.name));
        disk.write(&dest, raw_bytes)
            .map_err(|e| format!("{}: {e}", dest.display()))?;
        Some(dest)
    } else {
        None
    };
    Ok((by_hash, shelf))
}

/// Fetches an `.entpkg` archive from disk, the local content-addressed package
/// cache (`entpkg://`), or a remote HTTP/HTTPS endpoint (with optional
/// `ENTELECHY_402_HELPER`).
pub fn fetch_package(uri: &PackageUri) -> Result<FetchOutcome, String> {
    match uri {
        PackageUri::Local(path) => {
            let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
            Ok(FetchOutcome::Ready(bytes))
        }
        PackageUri::EntPkg { pkg_hash, hex } => {
            if let Some(bytes) = pkg_cache_get(pkg_hash)? {
                return Ok(FetchOutcome::Ready(bytes));
            }
            if let Ok(gateway) = std::env::var("ENTELECHY_PKG_GATEWAY")
                && !gateway.trim().is_empty()
            {
                let base = gateway.trim().trim_end_matches('/');
                let url = format!("{base}/{hex}.entpkg");
                return fetch_http_with_402(&url);
            }
            Err(format!(
                "package entpkg://{hex} is not in local cache ({}); cache it via `entelechy pack --cache` or set ENTELECHY_PKG_GATEWAY",
                pkg_cache_dir().display()
            ))
        }
        PackageUri::Http(url) => fetch_http_with_402(url),
    }
}

/// Fetches a capsule from disk, the local content-addressed cache (`ent://`),
/// or a remote HTTP/HTTPS endpoint (with optional `ENTELECHY_402_HELPER`).
pub fn fetch_capsule(uri: &WorldUri) -> Result<FetchOutcome, String> {
    match uri {
        WorldUri::Local(path) => {
            let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
            Ok(FetchOutcome::Ready(bytes))
        }
        WorldUri::Ent { world_hash, hex } => {
            if let Some(bytes) = cache_get(world_hash)? {
                return Ok(FetchOutcome::Ready(bytes));
            }
            if let Ok(gateway) = std::env::var("ENTELECHY_WORLD_GATEWAY")
                && !gateway.trim().is_empty()
            {
                let base = gateway.trim().trim_end_matches('/');
                let url = format!("{base}/{hex}.entc");
                return fetch_http_with_402(&url);
            }
            Err(format!(
                "world ent://{hex} is not in local cache ({}); open its .entc file or URL once, or set ENTELECHY_WORLD_GATEWAY",
                cache_dir().display()
            ))
        }
        WorldUri::Http(url) => fetch_http_with_402(url),
    }
}

#[cfg(target_arch = "wasm32")]
fn fetch_http_with_402(url: &str) -> Result<FetchOutcome, String> {
    Err(format!(
        "remote HTTP/HTTPS capsule fetch (`{url}`) is not supported on wasm32/WASI targets"
    ))
}

#[cfg(not(target_arch = "wasm32"))]
fn fetch_http_with_402(url: &str) -> Result<FetchOutcome, String> {
    let resp = http_get(url, None)?;
    if resp.status == 200 {
        return Ok(FetchOutcome::Ready(resp.body));
    }
    if resp.status == 402 {
        let challenge = parse_http_402(url, &resp.headers, &resp.body);
        if let Ok(helper) = std::env::var("ENTELECHY_402_HELPER")
            && !helper.trim().is_empty()
        {
            let proof_header = invoke_402_helper(helper.trim(), &challenge)?;
            let retry = http_get(url, Some(&proof_header))?;
            if retry.status == 200 {
                return Ok(FetchOutcome::Ready(retry.body));
            }
            if retry.status == 402 {
                return Ok(FetchOutcome::PaymentRequired(parse_http_402(
                    url,
                    &retry.headers,
                    &retry.body,
                )));
            }
            return Err(format!(
                "remote capsule retry at {url} returned HTTP {}",
                retry.status
            ));
        }
        return Ok(FetchOutcome::PaymentRequired(challenge));
    }
    Err(format!(
        "remote capsule {url} returned HTTP {}",
        resp.status
    ))
}

#[cfg(not(target_arch = "wasm32"))]
fn invoke_402_helper(helper: &str, challenge: &PaymentChallenge) -> Result<String, String> {
    let mut child = Command::new(helper)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("failed to spawn ENTELECHY_402_HELPER `{helper}`: {e}"))?;
    if let Some(mut stdin) = child.stdin.take() {
        let payload = format!(
            "url: {}\nheader-name: {}\nheader-value: {}\nbody: {}\n",
            challenge.url, challenge.header_name, challenge.raw_header, challenge.body
        );
        let _ = stdin.write_all(payload.as_bytes());
    }
    let output = child
        .wait_with_output()
        .map_err(|e| format!("ENTELECHY_402_HELPER failed: {e}"))?;
    if !output.status.success() {
        let err = String::from_utf8_lossy(&output.stderr);
        return Err(format!(
            "ENTELECHY_402_HELPER exited with {}: {}",
            output.status,
            err.trim()
        ));
    }
    let token = String::from_utf8(output.stdout)
        .map_err(|_| "ENTELECHY_402_HELPER returned non-UTF-8 token".to_owned())?
        .lines()
        .next()
        .unwrap_or("")
        .trim()
        .to_owned();
    if token.is_empty() || token.contains('\r') || token.contains('\n') {
        return Err(
            "ENTELECHY_402_HELPER returned an empty or invalid payment header token".into(),
        );
    }
    Ok(token)
}

#[cfg(not(target_arch = "wasm32"))]
struct HttpResponse {
    status: u16,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

#[cfg(not(target_arch = "wasm32"))]
fn http_get(url: &str, payment_signature: Option<&str>) -> Result<HttpResponse, String> {
    if url.starts_with("http://") {
        return http_get_plain(url, payment_signature);
    }
    if url.starts_with("https://") {
        return http_get_curl(url, payment_signature);
    }
    Err(format!("unsupported capsule URL scheme `{url}`"))
}

#[cfg(not(target_arch = "wasm32"))]
fn http_get_plain(url: &str, payment_signature: Option<&str>) -> Result<HttpResponse, String> {
    let rest = url
        .strip_prefix("http://")
        .ok_or_else(|| format!("invalid http URL `{url}`"))?;
    let (authority, path) = match rest.find('/') {
        Some(idx) => (&rest[..idx], &rest[idx..]),
        None => (rest, "/"),
    };
    if authority.is_empty() {
        return Err(format!("missing host in URL `{url}`"));
    }
    let addr = if authority.contains(':') {
        authority.to_owned()
    } else {
        format!("{authority}:80")
    };
    let mut stream =
        TcpStream::connect(&addr).map_err(|e| format!("connect `{addr}` failed: {e}"))?;
    let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(15)));

    let mut req = format!(
        "GET {path} HTTP/1.1\r\nHost: {authority}\r\nUser-Agent: entelechy-pq-ewp/1\r\nConnection: close\r\n"
    );
    if let Some(sig) = payment_signature {
        req.push_str(&format!("PAYMENT-SIGNATURE: {sig}\r\n"));
    }
    req.push_str("\r\n");
    stream
        .write_all(req.as_bytes())
        .map_err(|e| format!("HTTP request write failed: {e}"))?;

    let mut raw = Vec::new();
    let mut buf = [0u8; 16_384];
    loop {
        match stream.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => {
                if raw.len().saturating_add(n) > MAX_CAPSULE_BYTES + 65_536 {
                    return Err("remote HTTP capsule exceeds maximum allowed size".into());
                }
                raw.extend_from_slice(&buf[..n]);
            }
            Err(e) => return Err(format!("HTTP response read failed: {e}")),
        }
    }
    parse_raw_http_response(&raw)
}

#[cfg(not(target_arch = "wasm32"))]
fn parse_raw_http_response(raw: &[u8]) -> Result<HttpResponse, String> {
    let sep = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .ok_or_else(|| "malformed HTTP response (missing header terminator)".to_owned())?;
    let head = std::str::from_utf8(&raw[..sep])
        .map_err(|_| "malformed HTTP response headers (invalid UTF-8)".to_owned())?;
    let body_raw = &raw[sep + 4..];

    let mut lines = head.split("\r\n");
    let status_line = lines
        .next()
        .ok_or_else(|| "malformed HTTP response (missing status line)".to_owned())?;
    let status = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok())
        .ok_or_else(|| format!("malformed HTTP status line `{status_line}`"))?;

    let mut headers = Vec::new();
    let mut chunked = false;
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            let key = k.trim().to_owned();
            let val = v.trim().to_owned();
            if key.eq_ignore_ascii_case("transfer-encoding")
                && val.to_ascii_lowercase().contains("chunked")
            {
                chunked = true;
            }
            headers.push((key, val));
        }
    }
    let body = if chunked {
        decode_chunked(body_raw)?
    } else {
        body_raw.to_vec()
    };
    Ok(HttpResponse {
        status,
        headers,
        body,
    })
}

#[cfg(not(target_arch = "wasm32"))]
fn decode_chunked(mut data: &[u8]) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    loop {
        let pos = data
            .windows(2)
            .position(|w| w == b"\r\n")
            .ok_or_else(|| "malformed chunked HTTP body".to_owned())?;
        let size_str = std::str::from_utf8(&data[..pos])
            .map_err(|_| "invalid chunk size".to_owned())?
            .split(';')
            .next()
            .unwrap_or("")
            .trim();
        let size = usize::from_str_radix(size_str, 16)
            .map_err(|_| format!("invalid chunk size `{size_str}`"))?;
        data = &data[pos + 2..];
        if size == 0 {
            break;
        }
        if data.len() < size + 2 {
            return Err("truncated chunked HTTP body".into());
        }
        out.extend_from_slice(&data[..size]);
        data = &data[size + 2..];
    }
    Ok(out)
}

#[cfg(not(target_arch = "wasm32"))]
fn http_get_curl(url: &str, payment_signature: Option<&str>) -> Result<HttpResponse, String> {
    let mut cmd = Command::new("curl");
    cmd.args([
        "-sS",
        "-L",
        "-i",
        "--max-time",
        "30",
        "--max-filesize",
        &MAX_CAPSULE_BYTES.to_string(),
        "-A",
        "entelechy-pq-ewp/1",
    ]);
    if let Some(sig) = payment_signature {
        cmd.args(["-H", &format!("PAYMENT-SIGNATURE: {sig}")]);
    }
    cmd.arg("--").arg(url);
    let output = cmd
        .output()
        .map_err(|e| format!("HTTPS capsule fetch requires `curl`: {e}"))?;
    if !output.status.success() {
        let err = String::from_utf8_lossy(&output.stderr);
        return Err(format!("HTTPS fetch failed for `{url}`: {}", err.trim()));
    }
    let raw = &output.stdout;
    let mut slice: &[u8] = raw;
    loop {
        let resp = parse_raw_http_response(slice)?;
        if (300..400).contains(&resp.status) && resp.body.starts_with(b"HTTP/") {
            let sep = slice
                .windows(4)
                .position(|w| w == b"\r\n\r\n")
                .expect("parsed above");
            slice = &slice[sep + 4..];
            continue;
        }
        return Ok(resp);
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use std::net::TcpListener;
    use std::thread;

    use super::*;

    #[test]
    fn plain_http_fetch_handles_200_and_402_cleanly() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let port = listener.local_addr().expect("addr").port();
        let handle = thread::spawn(move || {
            for _ in 0..2 {
                let (mut sock, _) = listener.accept().expect("accept");
                let mut req_buf = [0u8; 1024];
                let n = sock.read(&mut req_buf).unwrap_or(0);
                let req = String::from_utf8_lossy(&req_buf[..n]);
                if req.starts_with("GET /paid.entc") {
                    let resp = "HTTP/1.1 402 Payment Required\r\nPAYMENT-REQUIRED: pq-token-req\r\nContent-Length: 9\r\n\r\npay first";
                    let _ = sock.write_all(resp.as_bytes());
                } else {
                    let resp = "HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\nhello";
                    let _ = sock.write_all(resp.as_bytes());
                }
            }
        });

        let ok = fetch_capsule(&WorldUri::Http(format!("http://127.0.0.1:{port}/ok.entc")))
            .expect("200 fetch");
        assert_eq!(ok, FetchOutcome::Ready(b"hello".to_vec()));

        let gated = fetch_capsule(&WorldUri::Http(format!(
            "http://127.0.0.1:{port}/paid.entc"
        )))
        .expect("402 fetch");
        match gated {
            FetchOutcome::PaymentRequired(ch) => {
                assert_eq!(ch.header_name, "payment-required");
                assert_eq!(ch.raw_header, "pq-token-req");
                assert_eq!(ch.body, "pay first");
            }
            other => panic!("expected PaymentRequired, got {other:?}"),
        }
        handle.join().expect("server thread");
    }

    #[test]
    fn default_capsule_caches_resolve_to_persistent_platform_dir() {
        let worlds = cache_dir();
        let packages = pkg_cache_dir();
        assert_eq!(worlds.file_name().and_then(|n| n.to_str()), Some("worlds"));
        assert_eq!(
            packages.file_name().and_then(|n| n.to_str()),
            Some("packages")
        );
        #[cfg(target_os = "windows")]
        if std::env::var_os("ENTELECHY_WORLD_CACHE").is_none()
            && std::env::var_os("LOCALAPPDATA").is_some()
        {
            assert!(
                !worlds.starts_with(std::env::temp_dir()),
                "Windows world cache should persist under LOCALAPPDATA, not temp: {}",
                worlds.display()
            );
        }
        #[cfg(target_os = "windows")]
        if std::env::var_os("ENTELECHY_PKG_CACHE").is_none()
            && std::env::var_os("LOCALAPPDATA").is_some()
        {
            assert!(
                !packages.starts_with(std::env::temp_dir()),
                "Windows package cache should persist under LOCALAPPDATA, not temp: {}",
                packages.display()
            );
        }
    }
}
