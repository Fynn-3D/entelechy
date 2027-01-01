//! Zero-trust sandbox policy enforced over verified [`VerifiedCapsule`]s
//! before execution on any runtime backend.

use std::collections::BTreeSet;

use entelechy_abi::FieldData;

use crate::bundle::BundledAtlas;
use crate::codec::VerifiedCapsule;

/// Host device name for clipboard feeds/outputs (matches `entelechy-documents::devices`).
const CLIPBOARD_DEVICE: &str = "clipboard";

/// Host device name for Creation Protocol feeds/outputs (matches `entelechy-documents::devices`).
const PROTOCOL_DEVICE: &str = "protocol";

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
    /// Whether Creation Protocol feeds/outputs (`= protocol`, `to protocol`) are permitted.
    pub allow_protocol: bool,
}

impl Default for SandboxPolicy {
    fn default() -> Self {
        Self::zero_trust()
    }
}

impl SandboxPolicy {
    /// Default zero-trust world-browser sandbox: 512 MiB Host memory cap, 1B
    /// work-unit cap, no filesystem access, no persistent saves, no clipboard,
    /// and no Creation Protocol bridge access.
    pub fn zero_trust() -> Self {
        let denied = [
            "file.read",
            "file.write",
            "file.delete",
            "clipboard.read",
            "clipboard.write",
            "device.read.protocol",
            "device.write.protocol",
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
            allow_protocol: false,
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

    /// Allows Creation Protocol device access (`device.read.protocol`,
    /// `device.write.protocol`) when mounting a verified Shell cartridge.
    pub fn with_protocol(mut self, allow: bool) -> Self {
        self.allow_protocol = allow;
        if allow {
            self.denied_capabilities.remove("device.read.protocol");
            self.denied_capabilities.remove("device.write.protocol");
        } else {
            self.denied_capabilities
                .insert("device.read.protocol".to_owned());
            self.denied_capabilities
                .insert("device.write.protocol".to_owned());
        }
        self
    }

    /// Validates a verified capsule against this sandbox policy, checks that
    /// its bundled assets fit within the clamped memory cap, strips disallowed
    /// device hooks, clamps `(requested_words, requested_work)` to policy
    /// limits, and marks `verified.trust.sandboxed = true`.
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
        let clamped_words = requested_words.min(self.max_words);
        let clamped_work = requested_work.min(self.max_work);
        let bundled_words = bundled_asset_words(&verified.bundle);
        if bundled_words > clamped_words {
            return Err(format!(
                "zero-trust sandbox refused capsule `{}`: bundled assets require {bundled_words} words, exceeding sandbox cap of {clamped_words} words",
                verified.trust.title
            ));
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
        if !self.allow_protocol {
            verified
                .bundle
                .feeds
                .retain(|(_, dev)| dev != PROTOCOL_DEVICE);
            verified
                .bundle
                .presented
                .retain(|(_, dev)| dev != PROTOCOL_DEVICE);
        }
        verified.trust.sandboxed = true;
        Ok((clamped_words, clamped_work))
    }
}

fn field_charge_words(data: &FieldData) -> usize {
    if let Some(blocks) = data.blocks() {
        blocks.bytes().len().div_ceil(4)
    } else {
        data.storage().len()
    }
}

fn bundled_asset_words(bundle: &crate::bundle::Bundle) -> usize {
    let mut total = 0usize;
    for (_, field) in &bundle.inputs {
        total = total.saturating_add(field_charge_words(field));
    }
    for font in &bundle.fonts {
        if let BundledAtlas::Fields {
            glyphs,
            segments,
            metrics,
        } = font.atlas.as_ref()
        {
            total = total
                .saturating_add(field_charge_words(glyphs))
                .saturating_add(field_charge_words(segments))
                .saturating_add(field_charge_words(metrics));
        }
    }
    total
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use entelechy_abi::{Domain, FieldData, Scalar, Schema};
    use entelechy_graph::Graph;
    use entelechy_pq::{PqKeyPair, SuiteId};

    use super::*;
    use crate::bundle::Bundle;
    use crate::codec::Capsule;

    #[test]
    fn enforce_bounds_rejects_oversized_bundled_inputs() {
        let field =
            FieldData::new(Schema::new(vec![Scalar::Int]), Domain::Rows(16)).expect("field");
        let bundle = Bundle {
            modules: Vec::new(),
            graph: Graph {
                name: "mem".into(),
                externals: vec!["blob".into()],
                texts: Vec::new(),
                params: Vec::new(),
                requirements: Vec::new(),
                times_params: Vec::new(),
                times_rows: Vec::new(),
                nodes: Vec::new(),
                outputs: Vec::new(),
                fallbacks: Vec::new(),
                placed: Vec::new(),
                repeated: Vec::new(),
                adjoints: BTreeMap::new(),
            },
            params: BTreeMap::new(),
            inputs: vec![("blob".into(), field)],
            dct_sources: BTreeMap::new(),
            presented: Vec::new(),
            feeds: Vec::new(),
            fonts: Vec::new(),
            saves: Vec::new(),
        };
        let kp = PqKeyPair::from_seed(SuiteId::MlDsa65, &[0x77; 48]);
        let cap = Capsule::pack_and_sign(
            bundle,
            "Heavy Assets".into(),
            None,
            Vec::new(),
            Vec::new(),
            &kp,
        )
        .expect("pack");
        let wire = cap.encode();

        let mut verified_too_small = Capsule::verify(&wire).expect("verify");
        let tight = SandboxPolicy {
            max_words: 8,
            ..SandboxPolicy::zero_trust()
        };
        let err = tight
            .enforce_bounds(&mut verified_too_small, 1024, DEFAULT_SANDBOX_WORK)
            .expect_err("oversized bundled inputs must be rejected");
        assert!(
            err.contains("exceeding sandbox cap"),
            "unexpected error: {err}"
        );
        assert!(!verified_too_small.trust.sandboxed);

        let mut verified_exact = Capsule::verify(&wire).expect("verify");
        let exact = SandboxPolicy {
            max_words: 16,
            ..SandboxPolicy::zero_trust()
        };
        let (words, work) = exact
            .enforce_bounds(&mut verified_exact, 1024, DEFAULT_SANDBOX_WORK * 2)
            .expect("exact-fit inputs must pass");
        assert_eq!(words, 16);
        assert_eq!(work, DEFAULT_SANDBOX_WORK);
        assert!(verified_exact.trust.sandboxed);
    }
}
