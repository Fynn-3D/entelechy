//! Semantic `IrHash` diffing, CoW structural sharing telemetry, deterministic
//! world hashing, and branch name validation for the Multiverse Runtime.

use std::collections::BTreeMap;
use std::sync::Arc;

use entelechy_graph::{Binding, DomainSpec, Graph, NodeId, ParamValue, Source};
use entelechy_ir::{IrHash, Sha256};
use entelechy_kernel::{Context, Handle, KernelId, KernelVersion, Value};

use crate::Session;

use super::{
    KernelAlphaEquiv, KernelDiff, MultiverseSharing, StateDivergence, UniverseDiff, WORLD_HASH_TAG,
};

impl Session {
    /// Compares two universes (`from` and `to`), reporting semantic Kernel
    /// `IrHash` changes (including alpha-equivalent republishes), parameter
    /// differences, and exact CoW `<~` state port sharing.
    pub fn universe_diff(
        &mut self,
        from: Option<&str>,
        to: Option<&str>,
    ) -> Result<UniverseDiff, String> {
        self.ensure_multiverse()?;
        self.sync_head_if_dirty()?;
        if let Some(f) = from
            && self.multiverse.branches.contains_key(f)
        {
            self.flush_branch_live_to_dag(f)?;
        }
        if let Some(t) = to
            && self.multiverse.branches.contains_key(t)
        {
            self.flush_branch_live_to_dag(t)?;
        }

        let head_id = self
            .multiverse
            .head_node
            .ok_or_else(|| "multiverse has no active HEAD".to_owned())?;
        let to_id = match to {
            Some(target) => self.multiverse.resolve_target(target)?.1,
            None => head_id,
        };
        let from_id = match from {
            Some(target) => self.multiverse.resolve_target(target)?.1,
            None => self.multiverse.nodes[&to_id].parent.unwrap_or(to_id),
        };

        let a = &self.multiverse.nodes[&from_id];
        let b = &self.multiverse.nodes[&to_id];

        let mut kernels_added = Vec::new();
        let mut kernels_removed = Vec::new();
        let mut kernels_changed = Vec::new();
        let mut kernels_alpha_equivalent = Vec::new();
        let mut kernels_unchanged = 0usize;

        for (id, va) in &a.kernels {
            match b.kernels.get(id) {
                None => kernels_removed.push((id.clone(), va.semantic_hash())),
                Some(vb) => {
                    if Arc::ptr_eq(va, vb) || va.generation() == vb.generation() {
                        kernels_unchanged += 1;
                    } else if va.semantic_hash() == vb.semantic_hash()
                        && let Some(hash) = va.semantic_hash()
                    {
                        kernels_alpha_equivalent.push(KernelAlphaEquiv {
                            id: id.clone(),
                            hash,
                            from_generation: va.generation(),
                            to_generation: vb.generation(),
                        });
                    } else {
                        kernels_changed.push(KernelDiff {
                            id: id.clone(),
                            from_hash: va.semantic_hash(),
                            to_hash: vb.semantic_hash(),
                            from_generation: va.generation(),
                            to_generation: vb.generation(),
                        });
                    }
                }
            }
        }
        for (id, vb) in &b.kernels {
            if !a.kernels.contains_key(id) {
                kernels_added.push((id.clone(), vb.semantic_hash()));
            }
        }

        let mut params_added = BTreeMap::new();
        let mut params_removed = BTreeMap::new();
        let mut params_changed = Vec::new();
        for (k, va) in &a.params {
            match b.params.get(k) {
                None => {
                    params_removed.insert(k.clone(), va.clone());
                }
                Some(vb) if vb != va => {
                    params_changed.push((k.clone(), va.clone(), vb.clone()));
                }
                Some(_) => {}
            }
        }
        for (k, vb) in &b.params {
            if !a.params.contains_key(k) {
                params_added.insert(k.clone(), vb.clone());
            }
        }

        let host = self.runtime.host();
        let mut states_shared = Vec::new();
        let mut states_diverged = Vec::new();
        let mut states_added = Vec::new();
        let mut states_removed = Vec::new();
        let mut cow_shared_bytes = 0u64;

        for ((node, port), &ha) in &a.states {
            let label = format!("{node}.{port}");
            match b.states.get(&(node.clone(), port.clone())) {
                None => states_removed.push(label),
                Some(&hb) if ha == hb => {
                    states_shared.push(label);
                    if let Ok(bytes) = host.field_bytes(ha) {
                        cow_shared_bytes =
                            cow_shared_bytes.saturating_add(bytes.host + bytes.device);
                    }
                }
                Some(&hb) => {
                    let to_bytes = host
                        .field_bytes(hb)
                        .map_or(0, |bytes| bytes.host + bytes.device);
                    states_diverged.push(StateDivergence {
                        port: label,
                        from_handle: ha,
                        to_handle: hb,
                        to_bytes,
                    });
                }
            }
        }
        for (node, port) in b.states.keys() {
            if !a.states.contains_key(&(node.clone(), port.clone())) {
                states_added.push(format!("{node}.{port}"));
            }
        }

        Ok(UniverseDiff {
            from: self.multiverse.summary(a),
            to: self.multiverse.summary(b),
            same_world: a.world_hash == b.world_hash,
            kernels_added,
            kernels_removed,
            kernels_changed,
            kernels_alpha_equivalent,
            kernels_unchanged,
            params_added,
            params_removed,
            params_changed,
            states_shared,
            states_diverged,
            states_added,
            states_removed,
            cow_shared_bytes,
        })
    }

    pub(super) fn current_graph_hash(&self) -> Option<IrHash> {
        self.graph().map(|g| {
            let mut h = Sha256::new();
            hash_graph_topology(&mut h, g);
            IrHash::from_bytes(h.finalize())
        })
    }

    pub(super) fn compute_sharing(&self) -> MultiverseSharing {
        let host = self.runtime.host();
        let mut counts: BTreeMap<Handle, usize> = BTreeMap::new();
        let mut total_handle_refs = 0usize;
        let mut logical_bytes = 0u64;

        for node in self.multiverse.nodes.values() {
            for &handle in node.states.values() {
                total_handle_refs += 1;
                *counts.entry(handle).or_default() += 1;
                if let Ok(bytes) = host.field_bytes(handle) {
                    logical_bytes = logical_bytes.saturating_add(bytes.host + bytes.device);
                }
            }
        }

        let unique_handles = counts.len();
        let shared_handles = counts.values().filter(|&&c| c >= 2).count();
        let mut physical_bytes = 0u64;
        for &handle in counts.keys() {
            if let Ok(bytes) = host.field_bytes(handle) {
                physical_bytes = physical_bytes.saturating_add(bytes.host + bytes.device);
            }
        }
        let saved_bytes = logical_bytes.saturating_sub(physical_bytes);
        let sharing_ratio = if physical_bytes > 0 {
            logical_bytes as f64 / physical_bytes as f64
        } else {
            1.0
        };
        MultiverseSharing {
            unique_handles,
            total_handle_refs,
            shared_handles,
            logical_bytes,
            physical_bytes,
            saved_bytes,
            sharing_ratio,
        }
    }

    pub(super) fn compute_world_hash(
        &self,
        frame: u64,
        context: Context,
        kernels: &BTreeMap<KernelId, Arc<KernelVersion>>,
        params: &BTreeMap<String, Value>,
        states: &BTreeMap<(NodeId, String), Handle>,
    ) -> IrHash {
        let mut h = Sha256::new();
        h.update(WORLD_HASH_TAG);
        h.u64(frame);
        h.u64(context.time.to_bits());

        // 1. Semantic Kernel laws (by KernelId -> IrHash, independent of generation).
        h.u32(kernels.len() as u32);
        for (id, version) in kernels {
            hash_str(&mut h, id.name());
            h.u32(id.version());
            match version.semantic_hash() {
                Some(ir_hash) => {
                    h.u8(1);
                    h.update(ir_hash.as_bytes());
                }
                None => h.u8(0),
            }
        }

        // 2. Parameter overrides.
        h.u32(params.len() as u32);
        for (name, value) in params {
            hash_str(&mut h, name);
            hash_value(&mut h, value);
        }

        // 3. Active graph topology.
        match self.graph() {
            Some(graph) => {
                h.u8(1);
                hash_graph_topology(&mut h, graph);
            }
            None => h.u8(0),
        }

        // 4. Committed `<~` state handles (zero GPU download; CoW-identical handles
        //    produce identical digests in O(1)).
        let host = self.runtime.host();
        h.u32(states.len() as u32);
        for ((node, port), &handle) in states {
            hash_str(&mut h, node.0.as_str());
            hash_str(&mut h, port);
            if let Ok(domain) = host.domain(handle) {
                h.u8(1);
                hash_domain(&mut h, domain);
            } else {
                h.u8(0);
            }
            if let Ok(schema) = host.schema(handle) {
                h.u8(1);
                hash_str(&mut h, &schema.to_string());
            } else {
                h.u8(0);
            }
            if let Ok(ver) = host.version(handle) {
                h.u8(1);
                hash_str(&mut h, &ver.field().to_string());
                hash_str(&mut h, &format!("{ver:?}"));
            } else {
                h.u8(0);
            }
        }

        IrHash::from_bytes(h.finalize())
    }
}

pub(super) fn validate_branch_name(name: &str) -> Result<(), String> {
    if name.is_empty() {
        return Err("branch name cannot be empty".into());
    }
    if name.len() > 64 {
        return Err(format!("branch name `{name}` exceeds 64 characters"));
    }
    if !name
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'/' | b'.'))
    {
        return Err(format!(
            "branch name `{name}` may contain only ASCII letters, digits, `_`, `-`, `/`, and `.`"
        ));
    }
    if let Some(rest) = name.strip_prefix('u')
        && !rest.is_empty()
        && rest.bytes().all(|b| b.is_ascii_digit())
    {
        return Err(format!(
            "branch name `{name}` is reserved for universe node ids (`uN`)"
        ));
    }
    Ok(())
}

fn hash_str(h: &mut Sha256, s: &str) {
    h.u32(s.len() as u32);
    h.update(s.as_bytes());
}

fn hash_domain(h: &mut Sha256, domain: entelechy_kernel::Domain) {
    match domain {
        entelechy_kernel::Domain::Rows(n) => {
            h.u8(0);
            h.u32(n);
        }
        entelechy_kernel::Domain::Grid(w, ht) => {
            h.u8(1);
            h.u32(w);
            h.u32(ht);
        }
        entelechy_kernel::Domain::Volume(w, ht, d) => {
            h.u8(2);
            h.u32(w);
            h.u32(ht);
            h.u32(d);
        }
    }
}

fn hash_source(h: &mut Sha256, source: &Source) {
    match source {
        Source::External(name) => {
            h.u8(0);
            hash_str(h, name);
        }
        Source::Node { node, port } => {
            h.u8(1);
            hash_str(h, node.0.as_str());
            hash_str(h, port);
        }
    }
}

fn hash_graph_topology(h: &mut Sha256, graph: &Graph) {
    h.u32(graph.nodes.len() as u32);
    for node in &graph.nodes {
        hash_str(h, node.id.0.as_str());
        hash_str(h, node.kernel.name());
        h.u32(node.kernel.version());
        h.u8(u8::from(node.is_async));
        h.u32(node.inputs.len() as u32);
        for (port, binding) in &node.inputs {
            hash_str(h, port);
            match binding {
                Binding::Now(src) => {
                    h.u8(0);
                    hash_source(h, src);
                }
                Binding::Previous {
                    source,
                    initial,
                    migration,
                } => {
                    h.u8(1);
                    hash_source(h, source);
                    hash_source(h, initial);
                    match migration {
                        None => h.u8(0),
                        Some(k) => {
                            h.u8(1);
                            hash_str(h, k.name());
                            h.u32(k.version());
                        }
                    }
                }
            }
        }
        h.u32(node.params.len() as u32);
        for (pname, pval) in &node.params {
            hash_str(h, pname);
            match pval {
                ParamValue::Literal(val) => {
                    h.u8(0);
                    hash_value(h, val);
                }
                ParamValue::Graph(gname) => {
                    h.u8(1);
                    hash_str(h, gname);
                }
            }
        }
        match &node.domain {
            None => h.u8(0),
            Some(DomainSpec::Literal(dom)) => {
                h.u8(1);
                hash_domain(h, *dom);
            }
            Some(DomainSpec::Expr(expr)) => {
                h.u8(2);
                hash_str(h, &expr.to_string());
            }
        }
    }
    h.u32(graph.outputs.len() as u32);
    for (name, src) in &graph.outputs {
        hash_str(h, name);
        hash_source(h, src);
    }
}

fn hash_value(h: &mut Sha256, value: &Value) {
    match value {
        Value::Float(v) => {
            h.u8(0);
            h.u32(v.to_bits());
        }
        Value::Int(v) => {
            h.u8(1);
            h.i32(*v);
        }
        Value::Bool(v) => {
            h.u8(2);
            h.u8(u8::from(*v));
        }
        Value::Vec2(v) => {
            h.u8(3);
            for x in v {
                h.u32(x.to_bits());
            }
        }
        Value::Vec3(v) => {
            h.u8(4);
            for x in v {
                h.u32(x.to_bits());
            }
        }
        Value::Vec4(v) => {
            h.u8(5);
            for x in v {
                h.u32(x.to_bits());
            }
        }
        Value::IVec2(v) => {
            h.u8(6);
            for x in v {
                h.i32(*x);
            }
        }
        Value::IVec3(v) => {
            h.u8(7);
            for x in v {
                h.i32(*x);
            }
        }
        Value::IVec4(v) => {
            h.u8(8);
            for x in v {
                h.i32(*x);
            }
        }
        Value::Mat2(v) => {
            h.u8(9);
            for x in v {
                h.u32(x.to_bits());
            }
        }
        Value::Mat3(v) => {
            h.u8(10);
            for x in v.iter() {
                h.u32(x.to_bits());
            }
        }
        Value::Mat4(v) => {
            h.u8(11);
            for x in v.iter() {
                h.u32(x.to_bits());
            }
        }
        Value::Double(v) => {
            h.u8(12);
            h.u64(v.to_bits());
        }
        Value::Long(v) => {
            h.u8(13);
            h.u64(*v as u64);
        }
        Value::DVec2(v) => {
            h.u8(14);
            for x in v {
                h.u64(x.to_bits());
            }
        }
        Value::DVec3(v) => {
            h.u8(15);
            for x in v.iter() {
                h.u64(x.to_bits());
            }
        }
        Value::DVec4(v) => {
            h.u8(16);
            for x in v.iter() {
                h.u64(x.to_bits());
            }
        }
        Value::LVec2(v) => {
            h.u8(17);
            for x in v {
                h.u64(*x as u64);
            }
        }
        Value::LVec3(v) => {
            h.u8(18);
            for x in v.iter() {
                h.u64(*x as u64);
            }
        }
        Value::DMat2(v) => {
            h.u8(19);
            for x in v.iter() {
                h.u64(x.to_bits());
            }
        }
        Value::DMat3(v) => {
            h.u8(20);
            for x in v.iter() {
                h.u64(x.to_bits());
            }
        }
        Value::DMat4(v) => {
            h.u8(21);
            for x in v.iter() {
                h.u64(x.to_bits());
            }
        }
        Value::Record(fields) => {
            h.u8(22);
            h.u32(fields.len() as u32);
            for field in fields {
                hash_value(h, field);
            }
        }
    }
}
