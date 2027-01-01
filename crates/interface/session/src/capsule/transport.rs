//! Host-side capsule transport: local verified `ent://` CAS cache (written
//! through [`entelechy_documents::store::Disk`]), local `.entc` reading, and
//! HTTP/HTTPS fetching.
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
/// cache (`entpkg://`), or a remote HTTP/HTTPS endpoint.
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
                return fetch_http(&url);
            }
            Err(format!(
                "package entpkg://{hex} is not in local cache ({}); cache it via `entelechy pack --cache` or set ENTELECHY_PKG_GATEWAY",
                pkg_cache_dir().display()
            ))
        }
        PackageUri::Http(url) => fetch_http(url),
    }
}

/// Fetches a capsule from disk, the local content-addressed cache (`ent://`),
/// or a remote HTTP/HTTPS endpoint.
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
                return fetch_http(&url);
            }
            Err(format!(
                "world ent://{hex} is not in local cache ({}); open its .entc file or URL once, or set ENTELECHY_WORLD_GATEWAY",
                cache_dir().display()
            ))
        }
        WorldUri::Http(url) => fetch_http(url),
    }
}

#[cfg(target_arch = "wasm32")]
fn fetch_http(url: &str) -> Result<FetchOutcome, String> {
    Err(format!(
        "remote HTTP/HTTPS capsule fetch (`{url}`) is not supported on wasm32/WASI targets"
    ))
}

#[cfg(not(target_arch = "wasm32"))]
fn fetch_http(url: &str) -> Result<FetchOutcome, String> {
    let resp = http_get(url)?;
    if resp.status == 200 {
        return Ok(FetchOutcome::Ready(resp.body));
    }
    if resp.status == 402 {
        return Ok(FetchOutcome::PaymentRequired(parse_http_402(
            url,
            &resp.headers,
            &resp.body,
        )));
    }
    Err(format!(
        "remote capsule {url} returned HTTP {}",
        resp.status
    ))
}

#[cfg(not(target_arch = "wasm32"))]
struct HttpResponse {
    status: u16,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

#[cfg(not(target_arch = "wasm32"))]
fn http_get(url: &str) -> Result<HttpResponse, String> {
    if url.starts_with("http://") {
        return http_get_plain(url);
    }
    if url.starts_with("https://") {
        return http_get_curl(url);
    }
    Err(format!("unsupported capsule URL scheme `{url}`"))
}

#[cfg(not(target_arch = "wasm32"))]
const MAX_HTTP_RAW_BYTES: usize = MAX_CAPSULE_BYTES + 65_536;

/// Validates a remote HTTP/HTTPS URL against CRLF/control/whitespace injection
/// and userinfo spoofing, returning `(authority, request_path)` with any `#fragment`
/// stripped.
#[cfg(not(target_arch = "wasm32"))]
fn parse_validated_url<'a>(
    url: &'a str,
    scheme_prefix: &str,
) -> Result<(&'a str, &'a str), String> {
    if url.bytes().any(|b| b <= 0x20 || b == 0x7F) {
        return Err(format!(
            "refusing remote URL containing whitespace or control characters: `{url}`"
        ));
    }
    let rest = url
        .strip_prefix(scheme_prefix)
        .ok_or_else(|| format!("invalid URL `{url}`"))?;
    let without_fragment = rest.split_once('#').map_or(rest, |(head, _)| head);
    let (authority, path) = match without_fragment.find('/') {
        Some(idx) => (&without_fragment[..idx], &without_fragment[idx..]),
        None => (without_fragment, "/"),
    };
    if authority.is_empty() {
        return Err(format!("missing host in URL `{url}`"));
    }
    if authority.contains('@') || authority.contains('\\') || authority.contains('?') {
        return Err(format!(
            "refusing remote URL with invalid authority `{authority}`"
        ));
    }
    Ok((authority, path))
}

#[cfg(not(target_arch = "wasm32"))]
fn resolve_http_addr(authority: &str, url: &str) -> Result<String, String> {
    if let Some(rest) = authority.strip_prefix('[') {
        let Some((host, after)) = rest.split_once(']') else {
            return Err(format!("malformed IPv6 authority in URL `{url}`"));
        };
        if host.is_empty() {
            return Err(format!("missing IPv6 host in URL `{url}`"));
        }
        if after.is_empty() {
            return Ok(format!("[{host}]:80"));
        }
        let Some(port_s) = after.strip_prefix(':') else {
            return Err(format!("malformed port in URL `{url}`"));
        };
        if port_s.parse::<u16>().is_err() {
            return Err(format!("invalid port `{port_s}` in URL `{url}`"));
        }
        return Ok(authority.to_owned());
    }
    if let Some((host, port_s)) = authority.split_once(':') {
        if host.is_empty() || port_s.parse::<u16>().is_err() {
            return Err(format!("invalid host:port `{authority}` in URL `{url}`"));
        }
        Ok(authority.to_owned())
    } else {
        Ok(format!("{authority}:80"))
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn http_get_plain(url: &str) -> Result<HttpResponse, String> {
    let (authority, path) = parse_validated_url(url, "http://")?;
    let addr = resolve_http_addr(authority, url)?;
    let mut stream =
        TcpStream::connect(&addr).map_err(|e| format!("connect `{addr}` failed: {e}"))?;
    let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(15)));

    let req = format!(
        "GET {path} HTTP/1.1\r\nHost: {authority}\r\nUser-Agent: entelechy-pq-ewp/1\r\nConnection: close\r\n\r\n"
    );
    stream
        .write_all(req.as_bytes())
        .map_err(|e| format!("HTTP request write failed: {e}"))?;

    let mut raw = Vec::new();
    let mut buf = [0u8; 16_384];
    loop {
        match stream.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => {
                if raw.len().saturating_add(n) > MAX_HTTP_RAW_BYTES {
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
        if body_raw.len() > MAX_CAPSULE_BYTES {
            return Err("remote HTTP capsule exceeds maximum allowed size".into());
        }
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
        if out.len().saturating_add(size) > MAX_CAPSULE_BYTES {
            return Err("chunked HTTP body exceeds maximum allowed size".into());
        }
        let end = size
            .checked_add(2)
            .ok_or_else(|| "chunk size overflow in HTTP response".to_owned())?;
        if data.len() < end {
            return Err("truncated chunked HTTP body".into());
        }
        if &data[size..end] != b"\r\n" {
            return Err("malformed chunk terminator in HTTP response".into());
        }
        out.extend_from_slice(&data[..size]);
        data = &data[end..];
    }
    Ok(out)
}

#[cfg(not(target_arch = "wasm32"))]
fn http_get_curl(url: &str) -> Result<HttpResponse, String> {
    let _ = parse_validated_url(url, "https://")?;
    let mut cmd = Command::new("curl");
    cmd.args([
        "-sS",
        "-L",
        "--proto",
        "=https",
        "--proto-redir",
        "=https",
        "--max-redirs",
        "5",
        "-i",
        "--connect-timeout",
        "15",
        "--max-time",
        "30",
        "--max-filesize",
        &MAX_CAPSULE_BYTES.to_string(),
        "-A",
        "entelechy-pq-ewp/1",
    ]);
    cmd.arg("--").arg(url);
    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = cmd
        .spawn()
        .map_err(|e| format!("HTTPS capsule fetch requires `curl`: {e}"))?;
    let mut stdout = child
        .stdout
        .take()
        .ok_or_else(|| "failed to capture curl stdout".to_owned())?;
    let mut stderr = child.stderr.take();
    let mut raw = Vec::new();
    let mut buf = [0u8; 16_384];
    let mut overflow = false;
    loop {
        match stdout.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => {
                if raw.len().saturating_add(n) > MAX_HTTP_RAW_BYTES {
                    overflow = true;
                    break;
                }
                raw.extend_from_slice(&buf[..n]);
            }
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!("HTTPS response read failed: {e}"));
            }
        }
    }
    if overflow {
        let _ = child.kill();
        let _ = child.wait();
        return Err("remote HTTPS capsule exceeds maximum allowed size".into());
    }
    let mut err_buf = Vec::new();
    if let Some(ref mut se) = stderr {
        let _ = se.take(8192).read_to_end(&mut err_buf);
    }
    let status = child
        .wait()
        .map_err(|e| format!("failed waiting for curl: {e}"))?;
    if !status.success() {
        let err = String::from_utf8_lossy(&err_buf);
        return Err(format!("HTTPS fetch failed for `{url}`: {}", err.trim()));
    }
    let mut slice: &[u8] = &raw;
    let mut hops = 0usize;
    loop {
        let resp = parse_raw_http_response(slice)?;
        if (300..400).contains(&resp.status) && resp.body.starts_with(b"HTTP/") {
            hops += 1;
            if hops > 8 {
                return Err("too many HTTP redirect responses".into());
            }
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

    #[test]
    fn rejects_crlf_whitespace_userinfo_and_malformed_authority() {
        for bad in [
            "http://example.com/a\r\nX-Injected: 1",
            "http://example.com\r\nX-Injected: 1/a",
            "http://example.com/a b",
            "http://example.com/a\0b",
            "http://user@example.com/a.entc",
            "http://example.com\\evil/a.entc",
            "http://[::1/a.entc",
            "http://example.com:notaport/a.entc",
            "http:///a.entc",
        ] {
            assert!(
                http_get_plain(bad).is_err(),
                "expected plain HTTP rejection for `{bad:?}`"
            );
        }
        for bad_https in [
            "https://example.com/a\r\nX-Injected: 1",
            "https://example.com/a b",
            "https://user@example.com/a.entc",
            "https:///a.entc",
        ] {
            assert!(
                http_get_curl(bad_https).is_err(),
                "expected HTTPS rejection for `{bad_https:?}`"
            );
        }
        assert_eq!(
            parse_validated_url("http://[::1]:8080/world.entc#frag", "http://").unwrap(),
            ("[::1]:8080", "/world.entc")
        );
        assert_eq!(
            resolve_http_addr("[::1]", "http://[::1]/a").unwrap(),
            "[::1]:80"
        );
        assert_eq!(
            resolve_http_addr("[::1]:8080", "http://[::1]:8080/a").unwrap(),
            "[::1]:8080"
        );
    }

    #[test]
    fn decode_chunked_handles_valid_and_rejects_overflow_and_bad_terminator() {
        let ok = decode_chunked(b"5\r\nhello\r\n6\r\n world\r\n0\r\n\r\n").unwrap();
        assert_eq!(ok, b"hello world");

        // Huge hex chunk size must not overflow `size + 2`.
        assert!(decode_chunked(b"FFFFFFFFFFFFFFFF\r\nabc").is_err());
        assert!(decode_chunked(b"FFFFFFFFFFFFFFFE\r\nabc").is_err());
        // Missing CRLF after chunk payload must fail.
        assert!(decode_chunked(b"5\r\nhelloXX0\r\n\r\n").is_err());
        // Truncated chunk must fail.
        assert!(decode_chunked(b"5\r\nhel").is_err());
    }
}
