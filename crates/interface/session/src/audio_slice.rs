//! Audio-exclusive DAG slicing for independent real-time sound evaluation.
//!
//! Partitions a scene [`Graph`] around its `to sound` output into:
//! - `sound_graph`: the backward cone `P = S \ V` of nodes reached only by the
//!   sound output (never by pictures, gameplay state outside `S`, writes,
//!   fallbacks, `times` rows, or pinned inspection nodes), with reads across
//!   the `V -> P` boundary rewritten to synthetic externals;
//! - `main_graph`: the remaining scene without `P` and without the sound
//!   output, so the frame loop runs zero audio Kernels while a dedicated
//!   real-time sound worker owns `sound_graph`.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use entelechy_abi::{Capability, Value};
use entelechy_graph::{Awake, Binding, Graph, KernelId, Node, NodeId, Source};
use entelechy_ir::{Instruction, Module, Op, Validated};
use entelechy_kernel::{FieldData, Generation, Handle, Runtime};

/// Maximum combined Host byte size of boundary Fields copied from `main_graph`
/// into `sound_graph` on a frame.
pub const MAX_BOUNDARY_BYTES: usize = 256 * 1024;

/// Maximum combined Host byte size of static scene externals copied into an
/// offloaded sound worker.
pub const MAX_EXTERNAL_BYTES: usize = 64 * 1024 * 1024;

/// A compiled Kernel published into an offloaded real-time sound runtime.
#[derive(Clone, Debug)]
pub struct AudioModule {
    /// Stable Kernel identifier.
    pub id: KernelId,
    /// Published generation in the main session; changes trigger atomic swap.
    pub generation: Generation,
    /// Validated IR ready for the sound worker's processor backend.
    pub module: Validated,
    /// Source text kept for diagnostics.
    pub source: String,
}

/// Read-only snapshot of boundary Fields, changed scene externals, and graph
/// parameters handed from the main frame to an offloaded sound worker.
#[derive(Clone, Debug)]
pub struct AudioSnapshot {
    /// Boundary outputs from `main_graph`, keyed by synthetic external name.
    pub boundaries: Vec<(String, FieldData)>,
    /// Scene externals whose Handle changed since the previous capture.
    pub changed_externals: Vec<(String, Handle, FieldData)>,
    /// Current graph parameter overrides.
    pub params: BTreeMap<String, Value>,
}

/// A single output port of `main_graph` read by `sound_graph` through a
/// synthetic external input.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BoundaryPort {
    /// Synthetic external name bound inside [`AudioSlice::sound_graph`].
    pub external: String,
    /// Producing node in [`AudioSlice::main_graph`].
    pub node: NodeId,
    /// Producing port name in [`AudioSlice::main_graph`].
    pub port: String,
}

/// A validated partition of a scene graph into a main graph and a private
/// real-time audio subgraph.
#[derive(Clone, Debug)]
pub struct AudioSlice {
    /// Name of the `to sound` output owned by `sound_graph`.
    pub sound_output: String,
    /// Standalone subgraph containing only the audio-exclusive cone `P`.
    pub sound_graph: Arc<Graph>,
    /// Scene graph with `P` and `sound_output` removed for main-frame runs.
    pub main_graph: Arc<Graph>,
    /// Nodes owned by `sound_graph`.
    pub private_nodes: BTreeSet<NodeId>,
    /// Outputs of `main_graph` mirrored into `sound_graph` after each frame.
    pub boundaries: Vec<BoundaryPort>,
    /// Scene external names (excluding synthetic boundaries) read by `P`.
    pub externals: Vec<String>,
    /// Every Kernel id referenced by `sound_graph`.
    pub kernels: BTreeSet<KernelId>,
    /// Whether any Kernel in `P` requires [`Capability::TimeRead`].
    pub reads_clock: bool,
    /// Whether any Kernel in `P` requires [`Capability::InputRead`].
    pub reads_input: bool,
}

impl AudioSlice {
    /// Extracts an audio-exclusive slice for `sound_output` when `graph` has
    /// at least one other output and a self-clocked, pure-IR private sound
    /// cone. Returns `None` when audio is shared with visuals, stateless,
    /// relies on one-shot inputs (`typed`/`wheel`), or cannot be partitioned
    /// cleanly.
    pub fn extract(
        graph: &Graph,
        sound_output: &str,
        runtime: &Runtime,
        pinned: &[NodeId],
    ) -> Option<Self> {
        if graph.outputs.len() < 2 {
            return None;
        }
        let (_, sound_source) = graph
            .outputs
            .iter()
            .find(|(name, _)| name == sound_output)?;
        let Source::Node {
            node: sound_root,
            port: sound_port,
        } = sound_source
        else {
            return None;
        };

        let index = graph.index();
        let sound_reach = backward_reach(graph, &index, std::iter::once(sound_root.clone()));

        // Seed `V` with every root that must remain on the main frame:
        // non-sound outputs, dynamic `times` rows, fallbacks, pinned nodes,
        // and any `<~` state producer outside the sound cone.
        let mut visual_seeds: Vec<NodeId> = Vec::new();
        for (name, source) in &graph.outputs {
            if name != sound_output
                && let Source::Node { node, .. } = source
            {
                visual_seeds.push(node.clone());
            }
        }
        for row in &graph.times_rows {
            visual_seeds.push(NodeId::from(row.source.0.as_str()));
        }
        for (_, source) in &graph.fallbacks {
            if let Source::Node { node, .. } = source {
                visual_seeds.push(node.clone());
            }
        }
        visual_seeds.extend(pinned.iter().cloned());
        for node in &graph.nodes {
            if sound_reach.contains(&node.id) {
                continue;
            }
            for binding in node.inputs.values() {
                if let Binding::Previous {
                    source, initial, ..
                } = binding
                {
                    if let Source::Node { node: prod, .. } = source {
                        visual_seeds.push(prod.clone());
                    }
                    if let Source::Node { node: init, .. } = initial {
                        visual_seeds.push(init.clone());
                    }
                }
            }
        }
        let visual_reach = backward_reach(graph, &index, visual_seeds);

        // `P = S \ V`: nodes reached exclusively by `sound_output`.
        let private_nodes: BTreeSet<NodeId> = sound_reach
            .into_iter()
            .filter(|id| !visual_reach.contains(id))
            .collect();
        if !private_nodes.contains(sound_root) {
            return None;
        }

        // Verify eligibility of every node in `P`.
        let mut kernels = BTreeSet::new();
        let mut reads_clock = false;
        let mut reads_input = false;
        let mut has_internal_feedback = false;
        for node in &graph.nodes {
            if !private_nodes.contains(&node.id) {
                continue;
            }
            if node.is_async {
                return None;
            }
            let version = runtime.kernel(&node.kernel)?;
            let module = version.module()?;
            let reqs = &version.manifest().requires;
            reads_clock |= reqs.contains(Capability::TimeRead);
            if reqs.contains(Capability::InputRead) {
                if reads_one_shot_input(module) {
                    return None;
                }
                reads_input = true;
            }
            kernels.insert(node.kernel.clone());
            for binding in node.inputs.values() {
                if let Binding::Previous {
                    source, migration, ..
                } = binding
                {
                    let inside =
                        matches!(source, Source::Node { node: p, .. } if private_nodes.contains(p));
                    if inside {
                        has_internal_feedback = true;
                        if let Some(mig) = migration {
                            let mig_version = runtime.kernel(mig)?;
                            mig_version.module()?;
                            kernels.insert(mig.clone());
                        }
                    } else if migration.is_some() {
                        return None;
                    }
                }
            }
        }
        if !has_internal_feedback && !reads_clock {
            return None;
        }

        // Rewrite `P` into a self-contained `sound_graph`, converting reads
        // from `V` into synthetic external inputs.
        let existing_externals: BTreeSet<&str> =
            graph.externals.iter().map(String::as_str).collect();
        let mut boundary_names: BTreeMap<(NodeId, String), String> = BTreeMap::new();
        let mut boundaries: Vec<BoundaryPort> = Vec::new();
        let mut scene_externals: BTreeSet<String> = BTreeSet::new();
        let mut next_boundary = 0usize;

        let mut rewrite_source = |source: &Source| -> Source {
            match source {
                Source::External(name) => {
                    scene_externals.insert(name.clone());
                    Source::External(name.clone())
                }
                Source::Node { node, port } if private_nodes.contains(node) => Source::Node {
                    node: node.clone(),
                    port: port.clone(),
                },
                Source::Node { node, port } => {
                    let key = (node.clone(), port.clone());
                    if let Some(ext) = boundary_names.get(&key) {
                        return Source::External(ext.clone());
                    }
                    let mut candidate = format!("__audio_boundary_{next_boundary}");
                    while existing_externals.contains(candidate.as_str()) {
                        next_boundary += 1;
                        candidate = format!("__audio_boundary_{next_boundary}");
                    }
                    next_boundary += 1;
                    boundary_names.insert(key, candidate.clone());
                    boundaries.push(BoundaryPort {
                        external: candidate.clone(),
                        node: node.clone(),
                        port: port.clone(),
                    });
                    Source::External(candidate)
                }
            }
        };

        let mut sound_nodes = Vec::with_capacity(private_nodes.len());
        for node in &graph.nodes {
            if !private_nodes.contains(&node.id) {
                continue;
            }
            let mut inputs = BTreeMap::new();
            for (port, binding) in &node.inputs {
                let rewritten = match binding {
                    Binding::Now(source) => Binding::Now(rewrite_source(source)),
                    Binding::Previous {
                        source,
                        initial,
                        migration,
                    } => {
                        let inside = matches!(source, Source::Node { node: p, .. } if private_nodes.contains(p));
                        if inside {
                            Binding::Previous {
                                source: source.clone(),
                                initial: rewrite_source(initial),
                                migration: migration.clone(),
                            }
                        } else {
                            // Reading committed `V` state across the boundary:
                            // `V`'s cached output snapshot is its committed value.
                            Binding::Now(rewrite_source(source))
                        }
                    }
                };
                inputs.insert(port.clone(), rewritten);
            }
            let awake: Vec<Awake> = node
                .awake
                .iter()
                .map(|a| Awake {
                    source: rewrite_source(&a.source),
                    row: a.row,
                })
                .collect();
            sound_nodes.push(Node {
                id: node.id.clone(),
                kernel: node.kernel.clone(),
                inputs,
                params: node.params.clone(),
                domain: node.domain.clone(),
                is_async: false,
                awake,
                at: node.at.clone(),
            });
        }

        let mut externals: Vec<String> = scene_externals.iter().cloned().collect();
        let mut all_sound_externals = externals.clone();
        all_sound_externals.extend(boundaries.iter().map(|b| b.external.clone()));
        let sound_texts: Vec<(String, String)> = graph
            .texts
            .iter()
            .filter(|(name, _)| scene_externals.contains(name))
            .cloned()
            .collect();
        externals.retain(|name| !sound_texts.iter().any(|(text_name, _)| text_name == name));

        let sound_graph = Graph {
            name: format!("{}_sound", graph.name),
            externals: all_sound_externals,
            texts: sound_texts,
            params: graph.params.clone(),
            requirements: graph.requirements.clone(),
            times_params: Vec::new(),
            times_rows: Vec::new(),
            nodes: sound_nodes,
            outputs: vec![(
                sound_output.to_owned(),
                Source::Node {
                    node: sound_root.clone(),
                    port: sound_port.clone(),
                },
            )],
            fallbacks: Vec::new(),
            placed: Vec::new(),
            repeated: Vec::new(),
            adjoints: BTreeMap::new(),
        };

        // Build `main_graph` by omitting `P` and `sound_output`.
        let mut main_graph = graph.clone();
        main_graph.nodes.retain(|n| !private_nodes.contains(&n.id));
        main_graph.outputs.retain(|(name, _)| name != sound_output);
        main_graph.placed = main_graph
            .placed
            .into_iter()
            .filter_map(|(group, outs)| {
                let kept: Vec<(String, Source)> = outs
                    .into_iter()
                    .filter(|(_, src)| !matches!(src, Source::Node { node, .. } if private_nodes.contains(node)))
                    .collect();
                (!kept.is_empty()).then_some((group, kept))
            })
            .collect();
        main_graph
            .repeated
            .retain(|(_, id)| !private_nodes.contains(id));

        if sound_graph.order().is_err() || main_graph.order().is_err() {
            return None;
        }

        Some(Self {
            sound_output: sound_output.to_owned(),
            sound_graph: Arc::new(sound_graph),
            main_graph: Arc::new(main_graph),
            private_nodes,
            boundaries,
            externals,
            kernels,
            reads_clock,
            reads_input,
        })
    }
}

/// All nodes reachable backward from `seeds` across inputs and `awake` gates.
fn backward_reach(
    graph: &Graph,
    index: &BTreeMap<&NodeId, usize>,
    seeds: impl IntoIterator<Item = NodeId>,
) -> BTreeSet<NodeId> {
    let mut visited = BTreeSet::new();
    let mut frontier: Vec<NodeId> = Vec::new();
    for seed in seeds {
        if visited.insert(seed.clone()) {
            frontier.push(seed);
        }
    }
    while let Some(id) = frontier.pop() {
        let Some(&at) = index.get(&id) else {
            continue;
        };
        let node = &graph.nodes[at];
        for binding in node.inputs.values() {
            match binding {
                Binding::Now(Source::Node { node: prod, .. }) => {
                    if visited.insert(prod.clone()) {
                        frontier.push(prod.clone());
                    }
                }
                Binding::Previous {
                    source, initial, ..
                } => {
                    if let Source::Node { node: prod, .. } = source
                        && visited.insert(prod.clone())
                    {
                        frontier.push(prod.clone());
                    }
                    if let Source::Node { node: init, .. } = initial
                        && visited.insert(init.clone())
                    {
                        frontier.push(init.clone());
                    }
                }
                Binding::Now(Source::External(_)) => {}
            }
        }
        for awake in &node.awake {
            if let Source::Node { node: prod, .. } = &awake.source
                && visited.insert(prod.clone())
            {
                frontier.push(prod.clone());
            }
        }
    }
    visited
}

fn reads_one_shot_input(module: &Module) -> bool {
    fn scan(instructions: &[Instruction]) -> bool {
        instructions.iter().any(|instruction| {
            matches!(instruction.op, Op::Typed(_) | Op::Wheel)
                || instruction
                    .op
                    .blocks()
                    .iter()
                    .any(|block| scan(&block.body))
        })
    }
    scan(&module.entry.body)
        || module.functions.iter().any(|f| scan(&f.body))
        || module.merge.as_ref().is_some_and(|f| scan(&f.body))
        || module.init.as_ref().is_some_and(|f| scan(&f.body))
}

#[cfg(all(test, feature = "documents"))]
mod tests {
    use super::*;
    use entelechy_abi::{Domain, Scalar, Schema};
    use entelechy_graph::DomainSpec;
    use entelechy_kernel::{Expect, FieldData};

    fn publish(runtime: &mut Runtime, source: &str) {
        let validated = entelechy_compiler::compile(source).expect("compile kernel");
        let candidate = runtime.prepare_module(validated, source).expect("prepare");
        runtime.publish(candidate, Expect::Any).expect("publish");
    }

    fn base_runtime() -> Runtime {
        let mut rt = Runtime::with_backend(1 << 20, Box::new(entelechy_cpu::CpuBackend));
        publish(
            &mut rt,
            "kernel test.seed@1 {
                requires { field.write; }
                output result: Rows<Float>;
                compute { return 0.0; }
            }",
        );
        publish(
            &mut rt,
            "kernel test.game@1 {
                requires { field.read; field.write; }
                input prev: Rows<Float>;
                output result: Rows<Float>;
                compute { return sample(prev) + 1.0; }
            }",
        );
        publish(
            &mut rt,
            "kernel test.draw@1 {
                requires { field.read; field.write; }
                input state: Rows<Float>;
                output result: Grid<Vec4>;
                compute { let v = at(state, 0); return vec4(v, v, v, 1.0); }
            }",
        );
        publish(
            &mut rt,
            "kernel test.audio_clk@1 {
                requires { field.read; field.write; time.read; }
                input prev: Rows<Float>;
                output result: Rows<Float>;
                compute { return sample(prev) + float(queued()) * 0.0 + time(); }
            }",
        );
        publish(
            &mut rt,
            "kernel test.audio_mix@1 {
                requires { field.read; field.write; }
                input clk: Rows<Float>;
                input state: Rows<Float>;
                output result: Rows<Vec2>;
                compute { let s = at(clk, 0) + at(state, 0); return vec2(s, s); }
            }",
        );
        rt
    }

    fn empty_graph(name: &str) -> Graph {
        Graph {
            name: name.into(),
            externals: Vec::new(),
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
        }
    }

    fn node(id: &str, kernel: &str, inputs: Vec<(&str, Binding)>, domain: Option<Domain>) -> Node {
        let (name, ver) = kernel.split_once('@').unwrap();
        Node {
            id: NodeId::from(id),
            kernel: KernelId::new(name, ver.parse().unwrap()).unwrap(),
            inputs: inputs.into_iter().map(|(k, v)| (k.to_owned(), v)).collect(),
            params: BTreeMap::new(),
            domain: domain.map(DomainSpec::Literal),
            is_async: false,
            awake: Vec::new(),
            at: None,
        }
    }

    #[test]
    fn extracts_private_audio_cone_and_rewrites_boundary() {
        let rt = base_runtime();
        let mut g = empty_graph("game_with_audio");
        g.nodes = vec![
            node("seed", "test.seed@1", vec![], Some(Domain::Rows(1))),
            node(
                "game",
                "test.game@1",
                vec![(
                    "prev",
                    Binding::Previous {
                        source: Source::Node {
                            node: "game".into(),
                            port: "result".into(),
                        },
                        initial: Source::Node {
                            node: "seed".into(),
                            port: "result".into(),
                        },
                        migration: None,
                    },
                )],
                Some(Domain::Rows(1)),
            ),
            node(
                "draw",
                "test.draw@1",
                vec![(
                    "state",
                    Binding::Now(Source::Node {
                        node: "game".into(),
                        port: "result".into(),
                    }),
                )],
                Some(Domain::Grid(4, 4)),
            ),
            node("clk0", "test.seed@1", vec![], Some(Domain::Rows(1))),
            node(
                "clk",
                "test.audio_clk@1",
                vec![(
                    "prev",
                    Binding::Previous {
                        source: Source::Node {
                            node: "clk".into(),
                            port: "result".into(),
                        },
                        initial: Source::Node {
                            node: "clk0".into(),
                            port: "result".into(),
                        },
                        migration: None,
                    },
                )],
                Some(Domain::Rows(1)),
            ),
            node(
                "sound",
                "test.audio_mix@1",
                vec![
                    (
                        "clk",
                        Binding::Now(Source::Node {
                            node: "clk".into(),
                            port: "result".into(),
                        }),
                    ),
                    (
                        "state",
                        Binding::Now(Source::Node {
                            node: "game".into(),
                            port: "result".into(),
                        }),
                    ),
                ],
                Some(Domain::Rows(800)),
            ),
        ];
        g.outputs = vec![
            (
                "picture".into(),
                Source::Node {
                    node: "draw".into(),
                    port: "result".into(),
                },
            ),
            (
                "sound".into(),
                Source::Node {
                    node: "sound".into(),
                    port: "result".into(),
                },
            ),
        ];
        g.order().unwrap();

        let slice = AudioSlice::extract(&g, "sound", &rt, &[]).expect("eligible audio slice");
        assert!(slice.reads_clock);
        assert!(!slice.reads_input);
        assert_eq!(
            slice.private_nodes,
            BTreeSet::from([
                NodeId::from("clk0"),
                NodeId::from("clk"),
                NodeId::from("sound")
            ])
        );
        assert_eq!(slice.boundaries.len(), 1);
        assert_eq!(slice.boundaries[0].node, NodeId::from("game"));
        assert_eq!(slice.boundaries[0].port, "result");
        assert_eq!(slice.main_graph.nodes.len(), 3);
        assert_eq!(slice.main_graph.outputs.len(), 1);
        assert_eq!(slice.sound_graph.nodes.len(), 3);
        assert_eq!(slice.sound_graph.outputs.len(), 1);

        // Pinning an audio node cancels offload cleanly so inspection reads live data.
        assert!(AudioSlice::extract(&g, "sound", &rt, &[NodeId::from("sound")]).is_none());

        // Sanity check: both sliced graphs evaluate independently.
        let mut rt_audio = base_runtime();
        let mut eval = entelechy_graph::Evaluator::new();
        let data = FieldData::from_storage(
            Schema::new(vec![Scalar::Float]),
            Domain::Rows(1),
            vec![42.0f32.to_bits()],
        )
        .unwrap();
        let ext_h = rt_audio.host_mut().adopt(data).unwrap();
        let exts = BTreeMap::from([(slice.boundaries[0].external.clone(), ext_h)]);
        let ctx = entelechy_abi::Context {
            time: 1.0,
            ..Default::default()
        };
        let rep = eval
            .evaluate(
                &slice.sound_graph,
                &mut rt_audio,
                &exts,
                &ctx,
                &BTreeMap::new(),
            )
            .unwrap();
        rt_audio.materialize(rep.output).unwrap();
        let out = rt_audio.host().data(rep.output).unwrap();
        assert_eq!(out.domain(), Domain::Rows(800));
        assert_eq!(f32::from_bits(out.values()[0]), 43.0);
    }

    #[test]
    fn declines_when_visual_output_reads_audio_producer() {
        let rt = base_runtime();
        let mut g = empty_graph("oscilloscope");
        g.nodes = vec![
            node("clk0", "test.seed@1", vec![], Some(Domain::Rows(1))),
            node(
                "clk",
                "test.audio_clk@1",
                vec![(
                    "prev",
                    Binding::Previous {
                        source: Source::Node {
                            node: "clk".into(),
                            port: "result".into(),
                        },
                        initial: Source::Node {
                            node: "clk0".into(),
                            port: "result".into(),
                        },
                        migration: None,
                    },
                )],
                Some(Domain::Rows(1)),
            ),
            node(
                "draw",
                "test.draw@1",
                vec![(
                    "state",
                    Binding::Now(Source::Node {
                        node: "clk".into(),
                        port: "result".into(),
                    }),
                )],
                Some(Domain::Grid(4, 4)),
            ),
            node(
                "sound",
                "test.audio_mix@1",
                vec![
                    (
                        "clk",
                        Binding::Now(Source::Node {
                            node: "clk".into(),
                            port: "result".into(),
                        }),
                    ),
                    (
                        "state",
                        Binding::Now(Source::Node {
                            node: "clk".into(),
                            port: "result".into(),
                        }),
                    ),
                ],
                Some(Domain::Rows(800)),
            ),
        ];
        g.outputs = vec![
            (
                "picture".into(),
                Source::Node {
                    node: "draw".into(),
                    port: "result".into(),
                },
            ),
            (
                "sound".into(),
                Source::Node {
                    node: "sound".into(),
                    port: "result".into(),
                },
            ),
        ];
        g.order().unwrap();
        // `clk` is shared with `draw`, leaving `sound` stateless -> must stay on main frame.
        assert!(AudioSlice::extract(&g, "sound", &rt, &[]).is_none());
    }
}
