//! Content-addressed capsule transport (`ent://<world_hash>`, `http(s)://`,
//! local `.entc` files), local verified cache, and a protocol-agnostic
//! HTTP 402 Payment-Required challenge parser with an optional external helper
//! hook (`ENTELECHY_402_HELPER`).
//!
//! Entelechy never embeds wallets, private keys, tokens, or payment SDKs.
//! If a remote capsule endpoint responds with HTTP 402, the transport surfaces
//! the structured [`PaymentChallenge`] or delegates challenge resolution to an
//! external user-configured process.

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
use super::{Capsule, MAX_CAPSULE_BYTES, VerifiedCapsule};
use crate::pq::decode_hex;
#[cfg(not(target_arch = "wasm32"))]
use crate::pq::encode_hex;

/// Parsed capsule address: content-addressed `ent://`, HTTP(S) URL, or local path.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WorldUri {
    /// Content-addressed world hash reference (`ent://<64-hex>`).
    Ent {
        /// Decoded 32-byte semantic `world_hash`.
        world_hash: [u8; 32],
        /// Lowercase 64-character hex string.
        hex: String,
    },
    /// Remote HTTP or HTTPS capsule URL.
    Http(String),
    /// Local filesystem `.entc` path.
    Local(PathBuf),
}

impl WorldUri {
    /// Parses a capsule URI or local file path.
    pub fn parse(raw: &str) -> Result<Self, String> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err("empty capsule URI".into());
        }
        if let Some(rest) = trimmed.strip_prefix("ent://") {
            let hash_part = rest.split('/').next().unwrap_or(rest).trim();
            let bytes = decode_hex(hash_part)
                .map_err(|e| format!("invalid `ent://` world hash `{hash_part}`: {e}"))?;
            if bytes.len() != 32 {
                return Err(format!(
                    "`ent://` requires a 64-character hex world hash, got {} bytes",
                    bytes.len()
                ));
            }
            let mut world_hash = [0u8; 32];
            world_hash.copy_from_slice(&bytes);
            return Ok(Self::Ent {
                world_hash,
                hex: hash_part.to_ascii_lowercase(),
            });
        }
        if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
            return Ok(Self::Http(trimmed.to_owned()));
        }
        Ok(Self::Local(PathBuf::from(trimmed)))
    }

    /// Returns `true` if `raw` begins with `ent://`, `http://`, or `https://`.
    pub fn is_remote_or_ent(raw: &str) -> bool {
        let t = raw.trim();
        t.starts_with("ent://") || t.starts_with("http://") || t.starts_with("https://")
    }

    /// Returns `true` if `raw` points at a PQ capsule (`ent://`, `http(s)://`,
    /// or a path ending in `.entc`).
    pub fn is_capsule_target(raw: &str) -> bool {
        let t = raw.trim();
        Self::is_remote_or_ent(t)
            || t.rsplit('.')
                .next()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("entc"))
    }
}

/// Protocol-agnostic HTTP 402 Payment Required challenge surfaced by a remote
/// capsule endpoint (compatible with x402, L402, or future PQ payment rails).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PaymentChallenge {
    /// HTTP status code (always 402).
    pub status: u16,
    /// Endpoint URL that issued the challenge.
    pub url: String,
    /// Challenge header name (`payment-required` or `www-authenticate`).
    pub header_name: String,
    /// Raw challenge header value (empty when supplied only in the body).
    pub raw_header: String,
    /// Truncated UTF-8 challenge body (at most 4 KiB).
    pub body: String,
}

impl PaymentChallenge {
    /// Concise human-readable status message explaining the 402 gate and how
    /// an external helper may be configured.
    pub fn summary(&self) -> String {
        let hdr = if self.raw_header.is_empty() {
            "none".to_owned()
        } else {
            let mut s = self.raw_header.clone();
            if s.len() > 80 {
                s.truncate(80);
                s.push_str("...");
            }
            format!("{}: {s}", self.header_name)
        };
        format!(
            "HTTP 402 Payment Required at {} ({hdr}); set ENTELECHY_402_HELPER to resolve externally",
            self.url
        )
    }
}

/// Result of fetching a PQ capsule from local disk, CAS cache, or HTTP(S).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FetchOutcome {
    /// Raw `.entc` capsule bytes ready for [`super::Capsule::verify`].
    Ready(Vec<u8>),
    /// Remote server returned HTTP 402 and no external helper resolved it.
    PaymentRequired(PaymentChallenge),
}

/// Parses an HTTP 402 response's headers and body into a protocol-agnostic
/// [`PaymentChallenge`].
pub fn parse_http_402(url: &str, headers: &[(String, String)], body: &[u8]) -> PaymentChallenge {
    let mut header_name = String::new();
    let mut raw_header = String::new();
    for preferred in ["payment-required", "x-payment-required", "www-authenticate"] {
        if let Some((k, v)) = headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(preferred))
        {
            header_name = k.to_ascii_lowercase();
            raw_header = v.trim().to_owned();
            break;
        }
    }
    let body_slice = &body[..body.len().min(4096)];
    let body_text = String::from_utf8_lossy(body_slice).trim().to_owned();
    PaymentChallenge {
        status: 402,
        url: url.to_owned(),
        header_name,
        raw_header,
        body: body_text,
    }
}

/// Local content-addressed cache directory (`ENTELECHY_WORLD_CACHE`, else
/// `$HOME/.cache/entelechy/worlds`, else `<temp>/entelechy/worlds`).
#[cfg(not(target_arch = "wasm32"))]
pub fn cache_dir() -> PathBuf {
    if let Ok(explicit) = std::env::var("ENTELECHY_WORLD_CACHE")
        && !explicit.trim().is_empty()
    {
        return PathBuf::from(explicit);
    }
    if let Ok(home) = std::env::var("HOME")
        && !home.trim().is_empty()
    {
        return PathBuf::from(home)
            .join(".cache")
            .join("entelechy")
            .join("worlds");
    }
    std::env::temp_dir().join("entelechy").join("worlds")
}

/// Cache file path for a 64-character lowercase hex `world_hash`.
#[cfg(not(target_arch = "wasm32"))]
pub fn cache_path(world_hash_hex: &str) -> PathBuf {
    cache_dir().join(format!("{world_hash_hex}.entc"))
}

/// Looks up a cached `.entc` capsule by `world_hash`, verifying its signature
/// and content hash before returning the raw bytes.
#[cfg(not(target_arch = "wasm32"))]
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

/// Stores a verified capsule into the local content-addressed cache atomically.
#[cfg(not(target_arch = "wasm32"))]
pub fn cache_put(verified: &VerifiedCapsule, raw_bytes: &[u8]) -> Result<PathBuf, String> {
    let dir = cache_dir();
    std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let hex = verified.trust.world_hash_hex();
    let dest = dir.join(format!("{hex}.entc"));
    let tmp = dir.join(format!("{hex}.{}.tmp", std::process::id()));
    std::fs::write(&tmp, raw_bytes).map_err(|e| format!("{}: {e}", tmp.display()))?;
    std::fs::rename(&tmp, &dest).map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        format!("{}: {e}", dest.display())
    })?;
    Ok(dest)
}

/// Fetches a capsule from disk, the local content-addressed cache (`ent://`),
/// or a remote HTTP/HTTPS endpoint (with optional `ENTELECHY_402_HELPER`).
#[cfg(not(target_arch = "wasm32"))]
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

/// Zero-dependency HTTP/1.1 client for `http://` capsule endpoints (and local
/// testing / LAN world servers).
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

/// HTTPS fetch via the system `curl` binary (no TLS crate dependency inside
/// `entelechy-session`, zero shell interpolation).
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
    // With `-L -i`, redirects emit multiple HTTP header blocks; take the final one.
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn world_uri_parses_ent_http_and_local() {
        let hex = "a".repeat(64);
        let parsed = WorldUri::parse(&format!("ent://{hex}")).expect("ent uri");
        assert!(matches!(parsed, WorldUri::Ent { .. }));
        assert!(WorldUri::is_remote_or_ent(&format!("ent://{hex}")));
        assert!(WorldUri::is_capsule_target("world.entc"));
        assert!(!WorldUri::is_capsule_target("scene.esn"));

        assert!(WorldUri::parse("ent://too-short").is_err());
        assert_eq!(
            WorldUri::parse("https://example.org/w.entc").unwrap(),
            WorldUri::Http("https://example.org/w.entc".into())
        );
    }

    #[test]
    fn parse_http_402_extracts_payment_required_header() {
        let headers = vec![
            ("Content-Type".into(), "application/json".into()),
            ("PAYMENT-REQUIRED".into(), "x402-v2-payload-base64".into()),
        ];
        let ch = parse_http_402("https://worlds.example/a.entc", &headers, b"{\"price\":1}");
        assert_eq!(ch.status, 402);
        assert_eq!(ch.header_name, "payment-required");
        assert_eq!(ch.raw_header, "x402-v2-payload-base64");
        assert!(ch.summary().contains("HTTP 402"));
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn plain_http_fetch_handles_200_and_402_cleanly() {
        use std::net::TcpListener;
        use std::thread;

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
}
