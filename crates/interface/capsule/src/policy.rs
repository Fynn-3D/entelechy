//! Zero-trust sandbox policy enforced over verified [`VerifiedCapsule`]s
//! before execution on any runtime backend.

use std::collections::BTreeSet;

use crate::codec::VerifiedCapsule;

/// Host device name for clipboard feeds/outputs (matches `entelechy-documents::devices`).
const CLIPBOARD_DEVICE: &str = "clipboard";

/// Default zero-trust Host memory cap in 32-bit words (512 MiB).
pub const DEFAULT_SANDBOX_WORDS: usize = 512 * (1024 * 1024 / 4);

/// Default zero-trust loop iteration cap per Kernel run (1 billion).
pub const DEFAULT_SANDBOX_WORK: u64 = 1_000_000_000;

/// Zero-trust execution policy enforced before opening an untrusted capsule.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SandboxPolicy {
    /// Maximum Host memory budget in 32-bit words (default: 512 MiB).
    pub max_words: usize,
    /// Maximum loop iterations per Kernel run (default: 1,000,000,000).
    pub max_work: u64,
    /// Capabilities that cause immediate refusal when requested by a capsule.
    pub denied_capabilities: BTreeSet<String>,
    /// Whether persistent save slots (`bundle.saves`) are permitted.
    pub allow_saves: bool,
    /// Whether host clipboard read/write devices are permitted.
    pub allow_clipboard: bool,
}

impl Default for SandboxPolicy {
    fn default() -> Self {
        Self::zero_trust()
    }
}

impl SandboxPolicy {
    /// Default zero-trust world-browser sandbox: 512 MiB Host memory cap, 1B
    /// work-unit cap, no filesystem access, no persistent saves, no clipboard.
    pub fn zero_trust() -> Self {
        let denied = [
            "file.read",
            "file.write",
            "file.delete",
            "clipboard.read",
            "clipboard.write",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect();
        Self {
            max_words: DEFAULT_SANDBOX_WORDS,
            max_work: DEFAULT_SANDBOX_WORK,
            denied_capabilities: denied,
            allow_saves: false,
            allow_clipboard: false,
        }
    }

    /// Allows persistent saves (`file.read`, `file.write`) when `allow` is true.
    pub fn with_saves(mut self, allow: bool) -> Self {
        self.allow_saves = allow;
        if allow {
            self.denied_capabilities.remove("file.read");
            self.denied_capabilities.remove("file.write");
        } else {
            self.denied_capabilities.insert("file.read".to_owned());
            self.denied_capabilities.insert("file.write".to_owned());
        }
        self
    }

    /// Allows clipboard access (`clipboard.read`, `clipboard.write`) when `allow` is true.
    pub fn with_clipboard(mut self, allow: bool) -> Self {
        self.allow_clipboard = allow;
        if allow {
            self.denied_capabilities.remove("clipboard.read");
            self.denied_capabilities.remove("clipboard.write");
        } else {
            self.denied_capabilities.insert("clipboard.read".to_owned());
            self.denied_capabilities
                .insert("clipboard.write".to_owned());
        }
        self
    }

    /// Validates a verified capsule against this sandbox policy, strips
    /// disallowed device hooks, clamps `(requested_words, requested_work)` to
    /// policy limits, and marks `verified.trust.sandboxed = true`.
    pub fn enforce_bounds(
        &self,
        verified: &mut VerifiedCapsule,
        requested_words: usize,
        requested_work: u64,
    ) -> Result<(usize, u64), String> {
        for cap in &verified.trust.capabilities {
            if self.denied_capabilities.contains(cap) {
                return Err(format!(
                    "zero-trust sandbox refused capsule `{}`: disallowed capability `{cap}`",
                    verified.trust.title
                ));
            }
        }
        if !self.allow_saves {
            verified.bundle.saves.clear();
        }
        if !self.allow_clipboard {
            verified
                .bundle
                .feeds
                .retain(|(_, dev)| dev != CLIPBOARD_DEVICE);
            verified
                .bundle
                .presented
                .retain(|(_, dev)| dev != CLIPBOARD_DEVICE);
        }
        verified.trust.sandboxed = true;
        Ok((
            requested_words.min(self.max_words),
            requested_work.min(self.max_work),
        ))
    }
}
