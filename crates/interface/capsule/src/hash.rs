//! Canonical semantic `world_hash`, IR validation, and capability/budget
//! manifest derivation for compiled [`Bundle`]s.

use std::collections::{BTreeMap, BTreeSet};

use entelechy_abi::{Domain, FieldData, Scalar, Value};
use entelechy_graph::{Binding, DomainExpr, DomainOp, DomainSpec, Graph, ParamValue, Source};
use entelechy_ir::{IrHash, Module, Sha256, semantic_hash};

use crate::bundle::{Bundle, BundledAtlas, BundledFont, BundledSave};

/// Host device name for clipboard feeds/outputs (matches `entelechy-documents::devices`).
const CLIPBOARD_DEVICE: &str = "clipboard";

/// Canonical manifest extracted from a compiled [`Bundle`] (or live scene).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BundleManifest {
    /// Canonical 256-bit semantic world hash.
    pub world_hash: [u8; 32],
    /// Sorted `(KernelId, IrHash)` list.
    pub ir_hashes: Vec<(String, IrHash)>,
    /// Sorted union of required Kernel and Host device capabilities.
    pub capabilities: Vec<String>,
    /// Peak Kernel loop budget across all modules.
    pub max_budget: u32,
}

/// Validates every IR module in `bundle` and computes its canonical
/// [`BundleManifest`] (`world_hash`, `ir_hashes`, `capabilities`, `max_budget`).
pub fn compute_bundle_manifest(bundle: &Bundle) -> Result<BundleManifest, String> {
    let mut modules_sorted: Vec<&Module> = bundle.modules.iter().collect();
    // Canonical order matches `compute_world_hash` and `ExecutionAttestation::sign`:
    // lexicographical on the formatted `"name@version"` string so dotted names
    // (such as synthesized AD kernels `foo.grad@1` alongside `foo@1`) never
    // diverge between `KernelId::Ord` and `String::Ord`.
    modules_sorted.sort_by(|a, b| a.manifest.id.to_string().cmp(&b.manifest.id.to_string()));

    let mut ir_hashes = Vec::with_capacity(modules_sorted.len());
    let mut caps = BTreeSet::new();
    let mut max_budget = 0u32;

    for module in &modules_sorted {
        entelechy_ir::validate((*module).clone()).map_err(|e| {
            format!(
                "capsule IR validation failed for `{}`: {e}",
                module.manifest.id
            )
        })?;
        ir_hashes.push((module.manifest.id.to_string(), semantic_hash(module)));
        for cap in module.manifest.requires.iter() {
            caps.insert(cap.name().to_owned());
        }
        max_budget = max_budget.max(module.manifest.budget);
    }

    for (_, device) in &bundle.feeds {
        if device == CLIPBOARD_DEVICE {
            caps.insert("clipboard.read".to_owned());
        } else {
            caps.insert(format!("device.read.{device}"));
        }
    }
    for (_, device) in &bundle.presented {
        if device == CLIPBOARD_DEVICE {
            caps.insert("clipboard.write".to_owned());
        } else {
            caps.insert(format!("device.write.{device}"));
        }
    }
    if !bundle.saves.is_empty() {
        caps.insert("file.write".to_owned());
        if bundle.saves.iter().any(|s| !s.inputs.is_empty()) {
            caps.insert("file.read".to_owned());
        }
    }

    let world_hash = compute_world_hash(
        &ir_hashes,
        &bundle.graph,
        &bundle.params,
        &bundle.inputs,
        &bundle.presented,
        &bundle.feeds,
        &bundle.fonts,
        &bundle.saves,
    );

    Ok(BundleManifest {
        world_hash,
        ir_hashes,
        capabilities: caps.into_iter().collect(),
        max_budget,
    })
}

/// Computes the canonical 256-bit semantic world hash over sorted IR hashes,
/// graph topology, parameter overrides, static Field inputs, device bindings,
/// fonts, and save slots.
#[allow(clippy::too_many_arguments)]
pub fn compute_world_hash(
    ir_hashes: &[(String, IrHash)],
    graph: &Graph,
    params: &BTreeMap<String, Value>,
    inputs: &[(String, FieldData)],
    presented: &[(String, String)],
    feeds: &[(String, String)],
    fonts: &[BundledFont],
    saves: &[BundledSave],
) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"entelechy.world.v1\0");

    // 1. Semantic IR module hashes (sorted by KernelId).
    let mut ir_sorted = ir_hashes.to_vec();
    ir_sorted.sort_by(|a, b| a.0.cmp(&b.0));
    hash_u32(&mut h, ir_sorted.len() as u32);
    for (id, digest) in &ir_sorted {
        hash_str(&mut h, id);
        h.update(digest.as_bytes());
    }

    // 2. Graph topology (independent of node document ordering / source spans).
    hash_str(&mut h, &graph.name);

    let mut exts = graph.externals.clone();
    exts.sort();
    hash_u32(&mut h, exts.len() as u32);
    for ext in &exts {
        hash_str(&mut h, ext);
    }

    let mut texts = graph.texts.clone();
    texts.sort();
    hash_u32(&mut h, texts.len() as u32);
    for (name, text) in &texts {
        hash_str(&mut h, name);
        hash_str(&mut h, text);
    }

    let mut gparams: Vec<&_> = graph.params.iter().collect();
    gparams.sort_by(|a, b| a.name.cmp(&b.name));
    hash_u32(&mut h, gparams.len() as u32);
    for gp in gparams {
        hash_str(&mut h, &gp.name);
        hash_str(&mut h, &gp.ty);
        hash_value(&mut h, &gp.default);
    }

    let mut nodes: Vec<&_> = graph.nodes.iter().collect();
    nodes.sort_by(|a, b| a.id.cmp(&b.id));
    hash_u32(&mut h, nodes.len() as u32);
    for node in nodes {
        hash_str(&mut h, node.id.0.as_str());
        hash_str(&mut h, &node.kernel.to_string());
        hash_u32(&mut h, node.inputs.len() as u32);
        for (port, binding) in &node.inputs {
            hash_str(&mut h, port);
            hash_binding(&mut h, binding);
        }
        hash_u32(&mut h, node.params.len() as u32);
        for (name, pval) in &node.params {
            hash_str(&mut h, name);
            match pval {
                ParamValue::Literal(v) => {
                    h.update(&[0]);
                    hash_value(&mut h, v);
                }
                ParamValue::Graph(g) => {
                    h.update(&[1]);
                    hash_str(&mut h, g);
                }
            }
        }
        match &node.domain {
            None => h.update(&[0]),
            Some(spec) => {
                h.update(&[1]);
                hash_domain_spec(&mut h, spec);
            }
        }
        h.update(&[u8::from(node.is_async)]);
        hash_u32(&mut h, node.awake.len() as u32);
        for awake in &node.awake {
            hash_source(&mut h, &awake.source);
            hash_u32(&mut h, awake.row);
        }
    }

    // Outputs preserve authored presentation order (index 0 is the primary output).
    hash_u32(&mut h, graph.outputs.len() as u32);
    for (name, source) in &graph.outputs {
        hash_str(&mut h, name);
        hash_source(&mut h, source);
    }

    let mut fallbacks = graph.fallbacks.clone();
    fallbacks.sort_by(|a, b| a.0.cmp(&b.0));
    hash_u32(&mut h, fallbacks.len() as u32);
    for (name, source) in &fallbacks {
        hash_str(&mut h, name);
        hash_source(&mut h, source);
    }

    // 3. Active graph parameter overrides.
    hash_u32(&mut h, params.len() as u32);
    for (name, value) in params {
        hash_str(&mut h, name);
        hash_value(&mut h, value);
    }

    // 4. Static external Field inputs (sorted by external name).
    let mut input_refs: Vec<(&str, &FieldData)> =
        inputs.iter().map(|(k, v)| (k.as_str(), v)).collect();
    input_refs.sort_by(|a, b| a.0.cmp(b.0));
    hash_u32(&mut h, input_refs.len() as u32);
    for (name, data) in input_refs {
        hash_str(&mut h, name);
        hash_field_data(&mut h, data);
    }

    // 5. Device bindings (sorted).
    let mut pres = presented.to_vec();
    pres.sort();
    hash_u32(&mut h, pres.len() as u32);
    for (out, dev) in &pres {
        hash_str(&mut h, out);
        hash_str(&mut h, dev);
    }

    let mut fd = feeds.to_vec();
    fd.sort();
    hash_u32(&mut h, fd.len() as u32);
    for (inp, dev) in &fd {
        hash_str(&mut h, inp);
        hash_str(&mut h, dev);
    }

    // 6. Bundled font atlases (sorted by node name).
    let mut font_refs: Vec<&BundledFont> = fonts.iter().collect();
    font_refs.sort_by(|a, b| a.node.cmp(&b.node));
    hash_u32(&mut h, font_refs.len() as u32);
    for font in font_refs {
        hash_str(&mut h, &font.node);
        hash_source(&mut h, &font.codes);
        for out in &font.outputs {
            hash_str(&mut h, out);
        }
        match &*font.atlas {
            BundledAtlas::Compact(compact) => {
                h.update(&[0]);
                let mut buf = Vec::new();
                compact.write_to(&mut buf);
                hash_bytes(&mut h, &buf);
            }
            BundledAtlas::Fields {
                glyphs,
                segments,
                metrics,
            } => {
                h.update(&[1]);
                hash_field_data(&mut h, glyphs);
                hash_field_data(&mut h, segments);
                hash_field_data(&mut h, metrics);
            }
        }
    }

    // 7. Declared save slots (sorted by slot).
    let mut save_refs: Vec<&BundledSave> = saves.iter().collect();
    save_refs.sort_by(|a, b| a.slot.cmp(&b.slot));
    hash_u32(&mut h, save_refs.len() as u32);
    for save in save_refs {
        hash_str(&mut h, &save.slot);
        hash_str(&mut h, &save.output);
        h.update(&[u8::from(save.bytes)]);
        hash_u32(&mut h, save.inputs.len() as u32);
        for (inp, ty) in &save.inputs {
            hash_str(&mut h, inp);
            match ty {
                None => h.update(&[0]),
                Some(t) => {
                    h.update(&[1]);
                    hash_str(&mut h, t);
                }
            }
        }
        hash_u32(&mut h, save.columns.len() as u32);
        for col in &save.columns {
            hash_str(&mut h, col);
        }
    }

    h.finalize()
}

pub(crate) fn hash_u32(h: &mut Sha256, v: u32) {
    h.update(&v.to_le_bytes());
}

pub(crate) fn hash_u64(h: &mut Sha256, v: u64) {
    h.update(&v.to_le_bytes());
}

pub(crate) fn hash_bytes(h: &mut Sha256, bytes: &[u8]) {
    hash_u64(h, bytes.len() as u64);
    h.update(bytes);
}

pub(crate) fn hash_str(h: &mut Sha256, s: &str) {
    hash_bytes(h, s.as_bytes());
}

fn hash_source(h: &mut Sha256, source: &Source) {
    match source {
        Source::External(name) => {
            h.update(&[0]);
            hash_str(h, name);
        }
        Source::Node { node, port } => {
            h.update(&[1]);
            hash_str(h, node.0.as_str());
            hash_str(h, port);
        }
    }
}

fn hash_binding(h: &mut Sha256, binding: &Binding) {
    match binding {
        Binding::Now(src) => {
            h.update(&[0]);
            hash_source(h, src);
        }
        Binding::Previous {
            source,
            initial,
            migration,
        } => {
            h.update(&[1]);
            hash_source(h, source);
            hash_source(h, initial);
            match migration {
                None => h.update(&[0]),
                Some(k) => {
                    h.update(&[1]);
                    hash_str(h, &k.to_string());
                }
            }
        }
    }
}

fn hash_domain_expr(h: &mut Sha256, expr: &DomainExpr) {
    match expr {
        DomainExpr::Int(v) => {
            h.update(&[0]);
            h.update(&v.to_le_bytes());
        }
        DomainExpr::Float(v) => {
            h.update(&[1]);
            h.update(&v.to_bits().to_le_bytes());
        }
        DomainExpr::Name(name) => {
            h.update(&[2]);
            hash_str(h, name);
        }
        DomainExpr::Count(port) => {
            h.update(&[3]);
            hash_str(h, port);
        }
        DomainExpr::Size(port) => {
            h.update(&[4]);
            hash_str(h, port);
        }
        DomainExpr::Value(port, row) => {
            h.update(&[5]);
            hash_str(h, port);
            hash_u32(h, *row);
        }
        DomainExpr::Context(name) => {
            h.update(&[6]);
            hash_str(h, name);
        }
        DomainExpr::Vector(items) => {
            h.update(&[7]);
            hash_u32(h, items.len() as u32);
            for item in items {
                hash_domain_expr(h, item);
            }
        }
        DomainExpr::Call(name, args) => {
            h.update(&[8]);
            hash_str(h, name);
            hash_u32(h, args.len() as u32);
            for arg in args {
                hash_domain_expr(h, arg);
            }
        }
        DomainExpr::Neg(inner) => {
            h.update(&[9]);
            hash_domain_expr(h, inner);
        }
        DomainExpr::Binary(op, left, right) => {
            h.update(&[10]);
            let tag = match op {
                DomainOp::Add => 0u8,
                DomainOp::Sub => 1,
                DomainOp::Mul => 2,
                DomainOp::Div => 3,
                DomainOp::Shl => 4,
            };
            h.update(&[tag]);
            hash_domain_expr(h, left);
            hash_domain_expr(h, right);
        }
    }
}

fn hash_domain_spec(h: &mut Sha256, spec: &DomainSpec) {
    match spec {
        DomainSpec::Literal(domain) => {
            h.update(&[0]);
            hash_domain(h, *domain);
        }
        DomainSpec::Expr(expr) => {
            h.update(&[1]);
            hash_domain_expr(h, expr);
        }
    }
}

/// Feeds a [`Domain`] extent into `h` canonically.
pub fn hash_domain(h: &mut Sha256, domain: Domain) {
    match domain {
        Domain::Rows(n) => {
            h.update(&[0]);
            hash_u32(h, n);
        }
        Domain::Grid(w, ht) => {
            h.update(&[1]);
            hash_u32(h, w);
            hash_u32(h, ht);
        }
        Domain::Volume(w, ht, d) => {
            h.update(&[2]);
            hash_u32(h, w);
            hash_u32(h, ht);
            hash_u32(h, d);
        }
    }
}

/// Feeds a [`FieldData`] schema, domain, and exact storage words (or
/// compressed hardware blocks) into `h` canonically.
pub fn hash_field_data(h: &mut Sha256, data: &FieldData) {
    let scalars = data.schema().scalars();
    hash_u32(h, scalars.len() as u32);
    for scalar in scalars {
        let tag = match scalar {
            Scalar::Float => 0u8,
            Scalar::Int => 1,
            Scalar::Bool => 2,
            Scalar::Double => 3,
            Scalar::Long => 4,
        };
        h.update(&[tag]);
    }
    h.update(&[u8::from(data.schema().is_pixel())]);
    hash_domain(h, data.domain());
    if let Some(blocks) = data.blocks() {
        h.update(&[1]);
        h.update(&[blocks.format() as u8]);
        hash_bytes(h, blocks.bytes());
    } else {
        h.update(&[0]);
        let words = data.storage();
        hash_u64(h, words.len() as u64);
        for &word in words {
            h.update(&word.to_le_bytes());
        }
    }
}

fn hash_value(h: &mut Sha256, value: &Value) {
    match value {
        Value::Float(x) => {
            h.update(&[0]);
            h.update(&x.to_bits().to_le_bytes());
        }
        Value::Int(x) => {
            h.update(&[1]);
            h.update(&x.to_le_bytes());
        }
        Value::Bool(x) => {
            h.update(&[2, u8::from(*x)]);
        }
        Value::Vec2(v) => {
            h.update(&[3]);
            for x in v {
                h.update(&x.to_bits().to_le_bytes());
            }
        }
        Value::Vec3(v) => {
            h.update(&[4]);
            for x in v {
                h.update(&x.to_bits().to_le_bytes());
            }
        }
        Value::Vec4(v) => {
            h.update(&[5]);
            for x in v {
                h.update(&x.to_bits().to_le_bytes());
            }
        }
        Value::IVec2(v) => {
            h.update(&[6]);
            for x in v {
                h.update(&x.to_le_bytes());
            }
        }
        Value::IVec3(v) => {
            h.update(&[7]);
            for x in v {
                h.update(&x.to_le_bytes());
            }
        }
        Value::IVec4(v) => {
            h.update(&[8]);
            for x in v {
                h.update(&x.to_le_bytes());
            }
        }
        Value::Mat2(v) => {
            h.update(&[9]);
            for x in v {
                h.update(&x.to_bits().to_le_bytes());
            }
        }
        Value::Mat3(v) => {
            h.update(&[10]);
            for x in v.iter() {
                h.update(&x.to_bits().to_le_bytes());
            }
        }
        Value::Mat4(v) => {
            h.update(&[11]);
            for x in v.iter() {
                h.update(&x.to_bits().to_le_bytes());
            }
        }
        Value::Double(x) => {
            h.update(&[12]);
            h.update(&x.to_bits().to_le_bytes());
        }
        Value::Long(x) => {
            h.update(&[13]);
            h.update(&x.to_le_bytes());
        }
        Value::DVec2(v) => {
            h.update(&[14]);
            for x in v {
                h.update(&x.to_bits().to_le_bytes());
            }
        }
        Value::DVec3(v) => {
            h.update(&[15]);
            for x in v.iter() {
                h.update(&x.to_bits().to_le_bytes());
            }
        }
        Value::DVec4(v) => {
            h.update(&[16]);
            for x in v.iter() {
                h.update(&x.to_bits().to_le_bytes());
            }
        }
        Value::LVec2(v) => {
            h.update(&[17]);
            for x in v {
                h.update(&x.to_le_bytes());
            }
        }
        Value::LVec3(v) => {
            h.update(&[18]);
            for x in v.iter() {
                h.update(&x.to_le_bytes());
            }
        }
        Value::DMat2(v) => {
            h.update(&[19]);
            for x in v.iter() {
                h.update(&x.to_bits().to_le_bytes());
            }
        }
        Value::DMat3(v) => {
            h.update(&[20]);
            for x in v.iter() {
                h.update(&x.to_bits().to_le_bytes());
            }
        }
        Value::DMat4(v) => {
            h.update(&[21]);
            for x in v.iter() {
                h.update(&x.to_bits().to_le_bytes());
            }
        }
        Value::Record(fields) => {
            h.update(&[22]);
            hash_u32(h, fields.len() as u32);
            for field in fields {
                hash_value(h, field);
            }
        }
    }
}
