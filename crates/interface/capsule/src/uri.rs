//! Pure capsule URI parsing (`ent://<world_hash>`, `http(s)://`, local path)
//! and protocol-agnostic HTTP 402 Payment-Required challenge parsing.
//!
//! This module performs zero network, filesystem, or subprocess IO so it runs
//! identically on native platforms, WASI, and `wasm32-unknown-unknown`.

use std::path::PathBuf;

use entelechy_pq::decode_hex;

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

/// Parsed package archive address: content-addressed `entpkg://`, HTTP(S) URL,
/// or local `.entpkg` path.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PackageUri {
    /// Content-addressed package hash reference (`entpkg://<64-hex>`).
    EntPkg {
        /// Decoded 32-byte canonical `pkg_hash`.
        pkg_hash: [u8; 32],
        /// Lowercase 64-character hex string.
        hex: String,
    },
    /// Remote HTTP or HTTPS package archive URL.
    Http(String),
    /// Local filesystem `.entpkg` path.
    Local(PathBuf),
}

impl PackageUri {
    /// Parses a package URI (`entpkg://<64-hex>`, `http(s)://...`, or local path).
    pub fn parse(raw: &str) -> Result<Self, String> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err("empty package URI".into());
        }
        if let Some(rest) = trimmed.strip_prefix("entpkg://") {
            let hash_part = rest.split('/').next().unwrap_or(rest).trim();
            let bytes = decode_hex(hash_part)
                .map_err(|e| format!("invalid `entpkg://` package hash `{hash_part}`: {e}"))?;
            if bytes.len() != 32 {
                return Err(format!(
                    "`entpkg://` requires a 64-character hex package hash, got {} bytes",
                    bytes.len()
                ));
            }
            let mut pkg_hash = [0u8; 32];
            pkg_hash.copy_from_slice(&bytes);
            return Ok(Self::EntPkg {
                pkg_hash,
                hex: hash_part.to_ascii_lowercase(),
            });
        }
        if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
            return Ok(Self::Http(trimmed.to_owned()));
        }
        Ok(Self::Local(PathBuf::from(trimmed)))
    }

    /// Returns `true` when `raw` starts with `entpkg://`, `http://`, or `https://`.
    pub fn is_remote_or_entpkg(raw: &str) -> bool {
        let t = raw.trim();
        t.starts_with("entpkg://") || t.starts_with("http://") || t.starts_with("https://")
    }

    /// Returns `true` when `raw` explicitly addresses an `.entpkg` package
    /// (`entpkg://` or a path/URL ending with `.entpkg`).
    pub fn is_package_target(raw: &str) -> bool {
        let t = raw.trim();
        if t.starts_with("entpkg://") {
            return true;
        }
        let no_query = t.split('?').next().unwrap_or(t);
        no_query.rsplit('/').next().is_some_and(|seg| {
            seg.len() > 7 && seg[seg.len() - 7..].eq_ignore_ascii_case(".entpkg")
        })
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
    /// Raw `.entc` capsule bytes ready for [`crate::Capsule::verify`].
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

    #[test]
    fn package_uri_parses_entpkg_http_and_local() {
        let hex = "b".repeat(64);
        let parsed = PackageUri::parse(&format!("entpkg://{hex}")).expect("entpkg uri");
        assert!(matches!(parsed, PackageUri::EntPkg { .. }));
        assert!(PackageUri::is_remote_or_entpkg(&format!("entpkg://{hex}")));
        assert!(PackageUri::is_package_target(&format!("entpkg://{hex}")));
        assert!(PackageUri::is_package_target("rt_cinema.entpkg"));
        assert!(PackageUri::is_package_target(
            "https://example.org/rt_cinema.entpkg?v=1"
        ));
        assert!(!PackageUri::is_package_target("world.entc"));
        assert!(PackageUri::parse("entpkg://short").is_err());
    }
}
