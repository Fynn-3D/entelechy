//! Deterministic symbol stripping for closed-source compiled [`Bundle`]s.
//!
//! [`Bundle::strip_symbols`] anonymizes every internal implementation identifier
//! (compiled Kernel IDs, Graph node IDs, internal port names, Kernel parameter
//! names, helper function names, local `let` variable debug bindings, internal
//! struct/field names, internal external Field names, and subgraph placement
//! aliases) while preserving the scene's public interface (`Graph.params`,
//! `Graph.outputs`, Host device names in `feeds`/`presented`, persistent `saves`
//! slots, and `native.*` built-in Kernels) and bit-identical execution across
//! CPU, JIT, and GPU backends.

use std::collections::{HashMap, HashSet};

use entelechy_graph::{Binding, DomainExpr, DomainSpec, NodeId, Source};
use entelechy_ir::{Function, KernelId, Module, Type};

use super::Bundle;

struct ModuleMaps {
    in_ports: HashMap<String, String>,
    out_ports: HashMap<String, String>,
    params: HashMap<String, String>,
}

impl Bundle {
    /// Strips all internal implementation symbols from compiled IR modules,
    /// graph nodes, internal ports/params, helper functions, local variable
    /// debug bindings, internal structs/fields, and internal asset names.
    ///
    /// Preserves:
    /// - public `graph.params` names, `bundle.params`, and `graph.requirements`
    /// - public `graph.outputs` names and `bundle.presented` / `bundle.saves` slots
    /// - Host device names in `bundle.feeds` and `bundle.presented`
    /// - `native.*` built-in Kernel IDs and ports
    /// - bit-identical execution semantics across every backend and full
    ///   `entelechy_ir::validate` + `certify_bundle_proofs` compatibility.
    pub fn strip_symbols(&mut self) {
        let public_graph_params: HashSet<String> = self
            .graph
            .params
            .iter()
            .map(|p| p.name.clone())
            .chain(self.graph.times_params.iter().cloned())
            .collect();
        let public_param_types: HashSet<String> =
            self.graph.params.iter().map(|p| p.ty.clone()).collect();
        let has_struct_shell_io = self
            .feeds
            .iter()
            .any(|(_, dev)| dev.starts_with("__world__/"))
            || self.presented.iter().any(|(_, dev)| dev == "protocol");
        let allow_struct_field_strip = self.graph.adjoints.is_empty()
            && self.saves.iter().all(|s| s.columns.is_empty())
            && !has_struct_shell_io;

        // 1. Strip compiled IR modules and record KernelId + port + param mappings.
        let mut kernel_map: HashMap<KernelId, KernelId> =
            HashMap::with_capacity(self.modules.len());
        let mut module_maps: HashMap<KernelId, ModuleMaps> =
            HashMap::with_capacity(self.modules.len());

        for (idx, module) in self.modules.iter_mut().enumerate() {
            let orig_id = module.manifest.id.clone();
            let new_id = KernelId::new(&format!("k.m{idx}"), 1)
                .expect("generated stripped KernelId is always valid");
            let maps = strip_module(
                module,
                new_id.clone(),
                &public_graph_params,
                &public_param_types,
                allow_struct_field_strip,
            );
            kernel_map.insert(orig_id.clone(), new_id);
            module_maps.insert(orig_id, maps);
        }

        // 2. Snapshot original node -> original kernel before rewriting nodes.
        let node_orig_kernel: HashMap<NodeId, KernelId> = self
            .graph
            .nodes
            .iter()
            .map(|n| (n.id.clone(), n.kernel.clone()))
            .collect();
        let mut node_map: HashMap<NodeId, NodeId> = HashMap::with_capacity(self.graph.nodes.len());
        for (idx, node) in self.graph.nodes.iter().enumerate() {
            node_map.insert(node.id.clone(), NodeId::from(format!("n{idx}")));
        }

        // 3. Collect and map every internal external Field name deterministically.
        let mut ext_map: HashMap<String, String> = HashMap::new();
        let mut intern_ext = |name: &str| {
            if !ext_map.contains_key(name) {
                let id = format!("x{}", ext_map.len());
                ext_map.insert(name.to_owned(), id);
            }
        };
        for name in &self.graph.externals {
            intern_ext(name);
        }
        for (name, _) in &self.graph.texts {
            intern_ext(name);
        }
        for (name, _) in &self.graph.fallbacks {
            intern_ext(name);
        }
        for (name, _) in &self.inputs {
            intern_ext(name);
        }
        for name in self.dct_sources.keys() {
            intern_ext(name);
        }
        for (name, _) in &self.feeds {
            intern_ext(name);
        }
        for font in &self.fonts {
            for out in &font.outputs {
                intern_ext(out);
            }
        }
        for save in &self.saves {
            for (inp, _) in &save.inputs {
                intern_ext(inp);
            }
        }
        let mut intern_src = |src: &Source| {
            if let Source::External(name) = src {
                intern_ext(name);
            }
        };
        for node in &self.graph.nodes {
            for binding in node.inputs.values() {
                match binding {
                    Binding::Now(src) => intern_src(src),
                    Binding::Previous {
                        source, initial, ..
                    } => {
                        intern_src(source);
                        intern_src(initial);
                    }
                }
            }
            for awake in &node.awake {
                intern_src(&awake.source);
            }
        }
        for (_, src) in &self.graph.outputs {
            intern_src(src);
        }
        for font in &self.fonts {
            intern_src(&font.codes);
        }

        let rewrite_source = |src: &mut Source| match src {
            Source::External(name) => {
                if let Some(mapped) = ext_map.get(name.as_str()) {
                    *name = mapped.clone();
                }
            }
            Source::Node { node, port } => {
                if let Some(orig_k) = node_orig_kernel.get(node)
                    && let Some(maps) = module_maps.get(orig_k)
                    && let Some(new_port) = maps.out_ports.get(port.as_str())
                {
                    *port = new_port.clone();
                }
                if let Some(new_node) = node_map.get(node) {
                    *node = new_node.clone();
                }
            }
        };

        // 4. Rewrite Graph nodes, bindings, params, domains, awake predicates, and metadata.
        self.graph.name = "w".to_owned();
        for ext in &mut self.graph.externals {
            if let Some(mapped) = ext_map.get(ext.as_str()) {
                *ext = mapped.clone();
            }
        }
        for (name, _) in &mut self.graph.texts {
            if let Some(mapped) = ext_map.get(name.as_str()) {
                *name = mapped.clone();
            }
        }
        for (name, src) in &mut self.graph.fallbacks {
            if let Some(mapped) = ext_map.get(name.as_str()) {
                *name = mapped.clone();
            }
            rewrite_source(src);
        }
        for (idx, req) in self.graph.requirements.iter_mut().enumerate() {
            req.name = format!("r{idx}");
            req.at = None;
        }
        for (_, src) in &mut self.graph.outputs {
            rewrite_source(src);
        }
        for tr in &mut self.graph.times_rows {
            if let Some(new_n) = node_map.get(&NodeId::from(tr.node.as_str())) {
                tr.node = new_n.to_string();
            }
            let src_node = NodeId::from(tr.source.0.as_str());
            if let Some(orig_k) = node_orig_kernel.get(&src_node)
                && let Some(maps) = module_maps.get(orig_k)
                && let Some(new_port) = maps.out_ports.get(tr.source.1.as_str())
            {
                tr.source.1 = new_port.clone();
            }
            if let Some(new_src) = node_map.get(&src_node) {
                tr.source.0 = new_src.to_string();
            }
        }
        let old_adjoints = std::mem::take(&mut self.graph.adjoints);
        for (nid, adj) in old_adjoints {
            let new_nid = node_map.get(&nid).cloned().unwrap_or(nid);
            self.graph.adjoints.insert(new_nid, adj);
        }
        // Subgraph placement & repetition aliases carry source-level names with no runtime use.
        self.graph.placed.clear();
        self.graph.repeated.clear();

        for node in &mut self.graph.nodes {
            let orig_k = node.kernel.clone();
            let maps = module_maps.get(&orig_k);

            if let Some(new_id) = node_map.get(&node.id) {
                node.id = new_id.clone();
            }
            if let Some(new_k) = kernel_map.get(&orig_k) {
                node.kernel = new_k.clone();
            }
            node.at = None;

            let old_inputs = std::mem::take(&mut node.inputs);
            for (port_name, mut binding) in old_inputs {
                let new_port = maps
                    .and_then(|m| m.in_ports.get(&port_name))
                    .cloned()
                    .unwrap_or(port_name);
                match &mut binding {
                    Binding::Now(src) => rewrite_source(src),
                    Binding::Previous {
                        source,
                        initial,
                        migration,
                    } => {
                        rewrite_source(source);
                        rewrite_source(initial);
                        if let Some(mig) = migration
                            && let Some(new_mig) = kernel_map.get(mig)
                        {
                            *mig = new_mig.clone();
                        }
                    }
                }
                node.inputs.insert(new_port, binding);
            }

            let old_params = std::mem::take(&mut node.params);
            for (param_name, value) in old_params {
                let new_param = maps
                    .and_then(|m| m.params.get(&param_name))
                    .cloned()
                    .unwrap_or(param_name);
                node.params.insert(new_param, value);
            }

            if let Some(DomainSpec::Expr(expr)) = &mut node.domain
                && let Some(m) = maps
            {
                rewrite_domain_expr(expr, &m.in_ports, &m.params);
            }

            for awake in &mut node.awake {
                rewrite_source(&mut awake.source);
            }
        }

        // 5. Rewrite Bundle external containers (inputs, dct_sources, feeds, fonts, saves).
        for (name, _) in &mut self.inputs {
            if let Some(mapped) = ext_map.get(name.as_str()) {
                *name = mapped.clone();
            }
        }
        let old_dct = std::mem::take(&mut self.dct_sources);
        for (name, bytes) in old_dct {
            let new_name = ext_map.get(&name).cloned().unwrap_or(name);
            self.dct_sources.insert(new_name, bytes);
        }
        for (inp, _) in &mut self.feeds {
            if let Some(mapped) = ext_map.get(inp.as_str()) {
                *inp = mapped.clone();
            }
        }
        for (idx, font) in self.fonts.iter_mut().enumerate() {
            font.node = format!("f{idx}");
            rewrite_source(&mut font.codes);
            for out in &mut font.outputs {
                if let Some(mapped) = ext_map.get(out.as_str()) {
                    *out = mapped.clone();
                }
            }
        }
        for save in &mut self.saves {
            for (inp, _) in &mut save.inputs {
                if let Some(mapped) = ext_map.get(inp.as_str()) {
                    *inp = mapped.clone();
                }
            }
        }
    }
}

fn strip_function(func: &mut Function, new_name: String) {
    func.name = new_name;
    func.bindings.clear();
}

fn strip_module(
    module: &mut Module,
    new_id: KernelId,
    public_graph_params: &HashSet<String>,
    public_param_types: &HashSet<String>,
    allow_struct_field_strip: bool,
) -> ModuleMaps {
    module.manifest.id = new_id;

    // Memory ports sit at the tail of both `inputs` and `outputs` in matching order.
    let mem_count = module.manifest.memories.len();
    let mut mem_map: HashMap<String, String> = HashMap::with_capacity(mem_count);
    for (k, mem) in module.manifest.memories.iter_mut().enumerate() {
        let new_name = format!("m{k}");
        mem_map.insert(mem.clone(), new_name.clone());
        *mem = new_name;
    }

    let mut in_ports = HashMap::with_capacity(module.manifest.inputs.len());
    let non_mem_inputs = module.manifest.inputs.len().saturating_sub(mem_count);
    for (i, port) in module.manifest.inputs.iter_mut().enumerate() {
        let new_name = if i >= non_mem_inputs {
            mem_map
                .get(&port.name)
                .cloned()
                .unwrap_or_else(|| format!("m{}", i - non_mem_inputs))
        } else {
            format!("i{i}")
        };
        in_ports.insert(port.name.clone(), new_name.clone());
        port.name = new_name;
    }

    let mut out_ports = HashMap::with_capacity(module.manifest.outputs.len());
    let non_mem_outputs = module.manifest.outputs.len().saturating_sub(mem_count);
    for (i, port) in module.manifest.outputs.iter_mut().enumerate() {
        let new_name = if i >= non_mem_outputs {
            mem_map
                .get(&port.name)
                .cloned()
                .unwrap_or_else(|| format!("m{}", i - non_mem_outputs))
        } else {
            format!("o{i}")
        };
        out_ports.insert(port.name.clone(), new_name.clone());
        port.name = new_name;
    }

    // Pick collision-free parameter names that never shadow public `Graph.params`.
    let mut params = HashMap::with_capacity(module.manifest.params.len());
    let mut next_p = 0usize;
    for param in &mut module.manifest.params {
        let new_name = loop {
            let cand = format!("p{next_p}");
            next_p += 1;
            if !public_graph_params.contains(&cand) {
                break cand;
            }
        };
        params.insert(param.name.clone(), new_name.clone());
        param.name = new_name;
    }

    // Collect every struct transitively referenced by public record `Graph.params`.
    let mut protected_structs: HashSet<usize> = HashSet::new();
    let mut stack: Vec<usize> = module
        .structs
        .iter()
        .enumerate()
        .filter(|(_, def)| public_param_types.contains(&def.name))
        .map(|(i, _)| i)
        .collect();
    while let Some(si) = stack.pop() {
        if !protected_structs.insert(si) {
            continue;
        }
        if let Some(def) = module.structs.get(si) {
            if let Some(Type::Struct(elem)) = def.element {
                stack.push(elem as usize);
            }
            for field in &def.fields {
                if let Type::Struct(inner) = field.ty {
                    stack.push(inner as usize);
                }
            }
        }
    }

    // Strip internal struct, array, and field names (preserving public record param structs).
    for (si, def) in module.structs.iter_mut().enumerate() {
        if protected_structs.contains(&si) {
            continue;
        }
        if def.element.is_some() {
            def.name = format!("a{si}");
            continue;
        }
        def.name = format!("s{si}");
        if allow_struct_field_strip {
            for (fi, field) in def.fields.iter_mut().enumerate() {
                field.name = format!("f{fi}");
            }
        }
    }

    for (fi, func) in module.functions.iter_mut().enumerate() {
        strip_function(func, format!("f{fi}"));
    }
    strip_function(&mut module.entry, "e".to_owned());
    if let Some(merge) = &mut module.merge {
        strip_function(merge, "m".to_owned());
    }
    if let Some(init) = &mut module.init {
        strip_function(init, "i".to_owned());
    }

    ModuleMaps {
        in_ports,
        out_ports,
        params,
    }
}

fn rewrite_domain_expr(
    expr: &mut DomainExpr,
    in_ports: &HashMap<String, String>,
    params: &HashMap<String, String>,
) {
    match expr {
        DomainExpr::Int(_) | DomainExpr::Float(_) | DomainExpr::Context(_) => {}
        DomainExpr::Name(name) => {
            if let Some(mapped) = params.get(name.as_str()) {
                *name = mapped.clone();
            }
        }
        DomainExpr::Count(port) | DomainExpr::Size(port) | DomainExpr::Value(port, _) => {
            if let Some(mapped) = in_ports.get(port.as_str()) {
                *port = mapped.clone();
            }
        }
        DomainExpr::Vector(items) | DomainExpr::Call(_, items) => {
            for item in items {
                rewrite_domain_expr(item, in_ports, params);
            }
        }
        DomainExpr::Neg(inner) => rewrite_domain_expr(inner, in_ports, params),
        DomainExpr::Binary(_, a, b) => {
            rewrite_domain_expr(a, in_ports, params);
            rewrite_domain_expr(b, in_ports, params);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use entelechy_abi::{
        Capabilities, Capability, Domain, FieldData, PortType, Scalar, Schema, Shape, Type, Value,
    };
    use entelechy_graph::{
        Awake, Binding, Compare, DomainExpr, DomainOp, DomainSpec, Graph, GraphParam, Node, NodeId,
        ParamValue, Requirement, Source,
    };
    use entelechy_ir::{
        Field, Function, Instruction, KernelId, Manifest, Mode, Module, Op, Param, Port, StructDef,
        ValueId, validate,
    };
    use entelechy_pq::{PqKeyPair, SuiteId};

    use crate::bundle::{Bundle, BundledSave};
    use crate::{Capsule, certify_bundle_proofs};

    #[test]
    fn strip_symbols_anonymizes_internal_names_and_validates_under_pq_capsule() {
        let mut caps = Capabilities::default();
        caps.insert(Capability::FieldRead);
        caps.insert(Capability::FieldWrite);

        let k_secret = KernelId::new("studio.secret_shader", 1).unwrap();
        let float_rows = || PortType {
            element: Type::Float,
            shape: Shape::Rows,
            schema: Schema::new(vec![Scalar::Float]),
        };
        let helper = Function {
            name: "secret_brdf_helper".into(),
            args: vec![Type::Float],
            body: vec![Instruction {
                id: ValueId(0),
                ty: Type::Float,
                op: Op::Arg(0),
            }],
            results: vec![ValueId(0)],
            bindings: vec![(ValueId(0), "secret_local_roughness".into())],
        };
        let entry = Function {
            name: "compute".into(),
            args: vec![],
            body: vec![
                Instruction {
                    id: ValueId(0),
                    ty: Type::Float,
                    op: Op::Param(0),
                },
                Instruction {
                    id: ValueId(1),
                    ty: Type::Float,
                    op: Op::Call(0, vec![ValueId(0)]),
                },
                Instruction {
                    id: ValueId(2),
                    ty: Type::Struct(0),
                    op: Op::Construct(vec![ValueId(1)]),
                },
                Instruction {
                    id: ValueId(3),
                    ty: Type::Float,
                    op: Op::Extract(ValueId(2), 0),
                },
            ],
            results: vec![ValueId(3)],
            bindings: vec![(ValueId(1), "secret_energy".into())],
        };
        let module = Module {
            manifest: Manifest {
                id: k_secret.clone(),
                mode: Mode::Map,
                requires: caps,
                inputs: vec![Port {
                    name: "secret_albedo_in".into(),
                    ty: float_rows(),
                }],
                params: vec![Param {
                    name: "secret_gain".into(),
                    ty: Type::Float,
                    default: Value::Float(1.0),
                }],
                outputs: vec![Port {
                    name: "secret_radiance_out".into(),
                    ty: float_rows(),
                }],
                memories: Vec::new(),
                budget: 1024,
            },
            structs: vec![
                StructDef {
                    name: "SecretMaterial".into(),
                    fields: vec![Field {
                        name: "secret_albedo".into(),
                        ty: Type::Float,
                    }],
                    element: None,
                },
                StructDef {
                    name: "[SecretMaterial; 2]".into(),
                    fields: vec![
                        Field {
                            name: "0".into(),
                            ty: Type::Struct(0),
                        },
                        Field {
                            name: "1".into(),
                            ty: Type::Struct(0),
                        },
                    ],
                    element: Some(Type::Struct(0)),
                },
            ],
            functions: vec![helper],
            entry,
            merge: None,
            init: None,
        };

        let mut node_inputs = BTreeMap::new();
        node_inputs.insert(
            "secret_albedo_in".into(),
            Binding::Now(Source::External("secret_asset_tex".into())),
        );
        let mut node_params = BTreeMap::new();
        node_params.insert("secret_gain".into(), ParamValue::Graph("exposure".into()));
        let graph = Graph {
            name: "secret_project_title".into(),
            externals: vec!["secret_asset_tex".into()],
            texts: Vec::new(),
            params: vec![
                GraphParam {
                    name: "exposure".into(),
                    ty: "Float".into(),
                    default: Value::Float(1.5),
                },
                // Deliberately include a public param named `p0` to prove collision avoidance!
                GraphParam {
                    name: "p0".into(),
                    ty: "Int".into(),
                    default: Value::Int(4),
                },
            ],
            requirements: vec![Requirement {
                name: "secret_pkg.valid_exposure".into(),
                left: DomainExpr::Name("exposure".into()),
                compare: Compare::Greater,
                right: DomainExpr::Int(0),
                at: Some("secret_dir/scene.esn:5:1".into()),
            }],
            times_params: Vec::new(),
            times_rows: Vec::new(),
            nodes: vec![Node {
                id: NodeId::from("secret_pass_node"),
                kernel: k_secret,
                inputs: node_inputs,
                params: node_params,
                domain: Some(DomainSpec::Expr(DomainExpr::Binary(
                    DomainOp::Add,
                    Box::new(DomainExpr::Count("secret_albedo_in".into())),
                    Box::new(DomainExpr::Name("p0".into())),
                ))),
                is_async: false,
                awake: vec![Awake {
                    source: Source::External("secret_asset_tex".into()),
                    row: 0,
                }],
                at: Some("secret_dir/scene.esn:12:1".into()),
            }],
            outputs: vec![(
                "picture".into(),
                Source::Node {
                    node: NodeId::from("secret_pass_node"),
                    port: "secret_radiance_out".into(),
                },
            )],
            fallbacks: Vec::new(),
            placed: vec![(
                "secret_subgraph".into(),
                vec![(
                    "out".into(),
                    Source::Node {
                        node: NodeId::from("secret_pass_node"),
                        port: "secret_radiance_out".into(),
                    },
                )],
            )],
            repeated: Vec::new(),
            adjoints: BTreeMap::new(),
        };

        let mut bundle = Bundle {
            modules: vec![module],
            graph,
            params: BTreeMap::from([("exposure".into(), Value::Float(2.0))]),
            inputs: vec![(
                "secret_asset_tex".into(),
                FieldData::from_values(Schema::new(vec![Scalar::Float]), Domain::Rows(4), &[0; 4])
                    .unwrap(),
            )],
            dct_sources: BTreeMap::new(),
            presented: vec![("picture".into(), "window".into())],
            feeds: vec![("secret_asset_tex".into(), "keyboard".into())],
            fonts: Vec::new(),
            saves: vec![BundledSave {
                slot: "saves/progress.field".into(),
                output: "picture".into(),
                inputs: vec![("secret_asset_tex".into(), None)],
                bytes: false,
                columns: Vec::new(),
            }],
        };

        bundle.strip_symbols();

        // 1. Every stripped IR module must pass strict `entelechy_ir::validate`.
        for m in &bundle.modules {
            validate(m.clone()).expect("stripped IR module validates");
            assert!(m.entry.bindings.is_empty());
            assert!(m.functions[0].bindings.is_empty());
        }
        // 2. Public interface preserved (`exposure`, `p0`, `picture`, `keyboard`, save slot).
        assert_eq!(bundle.graph.params[0].name, "exposure");
        assert_eq!(bundle.graph.params[1].name, "p0");
        assert_eq!(bundle.graph.outputs[0].0, "picture");
        assert_eq!(bundle.feeds[0].1, "keyboard");
        assert_eq!(bundle.saves[0].slot, "saves/progress.field");
        // Kernel param avoided colliding with public `p0` by choosing `p1`!
        assert_eq!(bundle.modules[0].manifest.params[0].name, "p1");
        assert!(bundle.graph.nodes[0].params.contains_key("p1"));
        assert!(bundle.graph.placed.is_empty());
        assert!(bundle.graph.nodes[0].at.is_none());
        assert_eq!(bundle.graph.requirements[0].name, "r0");
        assert!(bundle.graph.requirements[0].at.is_none());
        assert_eq!(bundle.modules[0].structs[0].name, "s0");
        assert_eq!(bundle.modules[0].structs[1].name, "a1");

        // 3. Encoded wire bytes contain ZERO original internal secret identifiers!
        let wire = bundle.encode();
        let text_lossy = String::from_utf8_lossy(&wire);
        for leaked in [
            "secret_shader",
            "secret_brdf_helper",
            "secret_local_roughness",
            "secret_energy",
            "secret_albedo_in",
            "secret_radiance_out",
            "secret_gain",
            "SecretMaterial",
            "secret_albedo",
            "secret_project_title",
            "secret_asset_tex",
            "secret_pass_node",
            "secret_subgraph",
            "secret_pkg",
            "valid_exposure",
            "secret_dir",
        ] {
            assert!(
                !text_lossy.contains(leaked),
                "stripped bundle leaked internal identifier `{leaked}`"
            );
        }

        // 4. Round-trip decode + certify proofs + ML-DSA-65 PQ capsule seal & verify!
        let decoded = Bundle::decode(&wire).expect("stripped bundle decodes");
        let proofs = certify_bundle_proofs(&decoded).expect("proofs certify");
        let kp = PqKeyPair::from_seed(SuiteId::MlDsa65, &[0x77; 48]);
        let cap = Capsule::pack_and_sign(
            decoded,
            "Commercial World".into(),
            None,
            Vec::new(),
            proofs,
            &kp,
        )
        .expect("pack and sign stripped capsule");
        let verified = Capsule::verify(&cap.encode()).expect("verify stripped capsule");
        assert!(!verified.trust.forkable);
        assert_eq!(verified.trust.source_count, 0);
        assert_eq!(verified.trust.proofs.len(), 1);
    }
}
