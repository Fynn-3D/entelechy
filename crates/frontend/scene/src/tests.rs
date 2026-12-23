use super::*;
use entelechy_abi::Domain;
use entelechy_graph::{Binding, DomainSpec, NodeId, ParamValue, Source};
use std::path::Path;

const DOCUMENT: &str = "
// a comment
input photo: Image;
param amount: Float = 0.5;

node gray: image.grayscale@1 {
    source <- photo;
    amount = amount;
}
node blocks: image.pixelate@1 {
    source <- gray.result;
    size = 8;
    tint = vec4(1.0, 0.5, 0.25, 1.0);
    domain = vec2(64, 32);
}
output result <- blocks.result;
";

#[test]
fn a_written_number_keeps_its_digits_until_a_width_is_named() {
    let graph = parse(
        "struct Site { at: DVec2; id: Long; }
param origin: Double = 500000.123456789;
param site: Site = Site { at: dvec2(0.1, -4000000.987654321), id: 5000000000 };
param rows: [Double; 2] = [0.1, 0.2];
param scale: Float = 0.1;
node a: k.a@1 { x = 0.001; }
output result <- a.result;
",
    )
    .unwrap();
    let defaults: Vec<&Value> = graph.params.iter().map(|p| &p.default).collect();
    assert_eq!(defaults[0], &Value::Double(500000.123456789));
    assert_eq!(
        defaults[1],
        &Value::Record(vec![
            Value::DVec2([0.1, -4000000.987654321]),
            Value::Long(5_000_000_000)
        ])
    );
    assert_eq!(
        defaults[2],
        &Value::Record(vec![Value::Double(0.1), Value::Double(0.2)])
    );
    assert_eq!(defaults[3], &Value::Float(0.1));
    // A node's value takes its width from the Kernel's param and
    // reads back as written.
    let value = &graph.nodes[0].params["x"];
    assert_eq!(value, &ParamValue::Literal(Value::Double(0.001)));
    assert!(print(&graph).contains("x = 0.001;"), "{}", print(&graph));
}

#[test]
fn documents_round_trip() {
    let graph = parse(DOCUMENT).unwrap();
    assert_eq!(graph.externals, ["photo"]);
    assert_eq!(graph.params[0].default, Value::Float(0.5));
    assert_eq!(
        graph.nodes[0].inputs["source"],
        Binding::Now(Source::External("photo".into()))
    );
    assert_eq!(
        graph.nodes[0].params["amount"],
        ParamValue::Graph("amount".into())
    );
    assert_eq!(
        graph.nodes[1].params["size"],
        ParamValue::Literal(Value::Int(8))
    );
    assert_eq!(
        graph.nodes[1].domain,
        Some(DomainSpec::Literal(Domain::Grid(64, 32)))
    );
    let text = print(&graph);
    assert_eq!(parse(&text).unwrap(), graph);
}

#[test]
fn inline_kernels_are_reported_with_their_wiring() {
    let source = "input photo: Image;
             param decay: Float = 0.9;
             node trail: kernel {
                 requires { field.read; field.write; }
                 input current: Image <- photo;
                 input previous: Image <~ trail.result from photo;
                 param fade: Float = decay;
                 output result: Image;
                 domain = vec2(4, 4);
                 compute { return sample(current) * fade + sample(previous); }
             }
             node named: kernel fx.glow@2 {
                 requires { field.read; field.write; }
                 input source: Image <- trail.result;
                 output result: Image;
                 compute { return sample(source); }
             }
             output result <- named.result;";
    let document = entelechy_language::parse_document(source).unwrap();
    let mut none =
        |path: &Path| -> Result<(PathBuf, String), String> { Err(path.display().to_string()) };
    let lowered = load(&document, source, "My-Scene", Path::new("."), &mut none).unwrap();
    // The text publishes as is: the node's id written in, its domain
    // removed.
    assert!(
        !lowered.inline[0].text.contains("domain"),
        "{}",
        lowered.inline[0].text
    );
    assert!(
        entelechy_language::parse(&lowered.inline[0].text).is_ok(),
        "{}",
        lowered.inline[0].text
    );
    assert!(
        lowered.inline[0]
            .text
            .starts_with("kernel my_scene.trail@1 {"),
        "{}",
        lowered.inline[0].text
    );
    assert_eq!(lowered.inline.len(), 2);
    assert_eq!(lowered.inline[0].id.to_string(), "my_scene.trail@1");
    assert_eq!(lowered.inline[1].id.to_string(), "fx.glow@2");
    let trail = &lowered.graph.nodes[0];
    assert_eq!(trail.kernel.to_string(), "my_scene.trail@1");
    assert!(matches!(trail.inputs["previous"], Binding::Previous { .. }));
    assert_eq!(trail.domain, Some(DomainSpec::Literal(Domain::Grid(4, 4))));
    assert_eq!(trail.params["fade"], ParamValue::Graph("decay".into()));
    let compiled =
        entelechy_compiler::compile_kernel(&lowered.inline[0].kernel, Some(&lowered.inline[0].id))
            .unwrap();
    assert_eq!(compiled.manifest.params[0].default, Value::Float(0.9));
}

/// A param a placement gives that the graph lacks is refused naming
/// the graph as written and the node placing it, with the nearest
/// param, and never a path the graph was not found at.
#[test]
fn a_placement_lacking_a_param_names_the_node_and_the_nearest() {
    let placed = "input source: Image;
            param strength: Float = 1.0;
            node map: image.tonemap@1 { source <- source; exposure = strength; }
            output result <- map.result;";
    let root = entelechy_language::parse_document(
            "node scene: image.gradient@1 { domain = vec2(8, 8); }
             node look: graph \"fx.entpkg/graphs/look.esn\" { source <- scene.result; strenght = 0.5; }
             output result <- look.result;",
        )
        .unwrap();
    let mut loader = |path: &Path| -> Result<(PathBuf, String), String> {
        Ok((path.to_path_buf(), placed.to_owned()))
    };
    let error = load(&root, "", "main", Path::new("app"), &mut loader).unwrap_err();
    assert_eq!(
        error.message,
        "fx.entpkg/graphs/look.esn: sub-graph `look` has no param `strenght`; did you mean `strength`?; its params are `strength`"
    );
}

/// A sub-graph placed many times is read once: each placement is its
/// own nodes, from the one document.
#[test]
fn a_font_node_in_a_placed_graph_is_three_externals_named_where_it_stands() {
    let text = "node codes: t.codes@1 { domain = 4; }
            node g: font \"fonts/x.ttf\" { codes <- codes.result; }
            node draw: t.draw@1 { glyphs <- g.glyphs; outlines <- g.outlines; domain = 1; }
            output result <- draw.result;";
    let root = entelechy_language::parse_document(
        "node ed: graph \"parts/editor.esn\" {}
             output result <- ed.result;",
    )
    .unwrap();
    let mut loader = |path: &Path| -> Result<(PathBuf, String), String> {
        Ok((path.to_path_buf(), text.to_owned()))
    };
    let lowered = load(&root, "", "main", Path::new("root"), &mut loader).unwrap();
    assert_eq!(
        lowered.graph.externals,
        ["ed.g.glyphs", "ed.g.outlines", "ed.g.metrics"]
    );
    let font = &lowered.files.fonts[0];
    assert_eq!(font.node, "ed.g");
    assert_eq!(font.path, Path::new("root/parts/fonts/x.ttf"));
    assert_eq!(
        font.codes,
        Source::Node {
            node: NodeId("ed.codes".into()),
            port: "result".into()
        }
    );
    let draw = lowered
        .graph
        .nodes
        .iter()
        .find(|n| n.id.0 == "ed.draw")
        .unwrap();
    assert_eq!(
        draw.inputs["glyphs"],
        Binding::Now(Source::External("ed.g.glyphs".into()))
    );
}

#[test]
fn a_sub_graph_placed_many_times_is_read_once() {
    let display = "input source: Image;
            node map: image.tonemap@1 { source <- source; }
            output result <- map.result;";
    let root = entelechy_language::parse_document(
        "node scene: image.gradient@1 { domain = vec2(8, 8); }
             node a: graph \"d.esn\" { source <- scene.result; }
             node b: graph \"d.esn\" { source <- a.result; }
             node c: graph \"d.esn\" { source <- b.result; }
             output result <- c.result;",
    )
    .unwrap();
    let mut reads = 0;
    let mut loader = |path: &Path| -> Result<(PathBuf, String), String> {
        reads += 1;
        Ok((path.to_path_buf(), display.to_owned()))
    };
    let lowered = load(&root, "", "main", Path::new("root"), &mut loader).unwrap();
    let ids: Vec<&str> = lowered
        .graph
        .nodes
        .iter()
        .map(|n| n.id.0.as_str())
        .collect();
    assert_eq!(ids, ["scene", "a.map", "b.map", "c.map"]);
    assert_eq!(reads, 1);
}

#[test]
fn requirements_flatten_named_with_their_place_reading_what_the_parent_passed() {
    let grid = "param columns: Int = 64;
            param bits: Int = 12;
            require cells: columns * 2 <= 1 << bits;
            node n: t.k@1 { domain = columns; }
            output result <- n.result;";
    let root = entelechy_language::parse_document(
        "param wide: Int = 100;
             require positive: wide > 0;
             node a: graph \"grid.esn\" { columns = wide; }
             node b: graph \"grid.esn\" { bits = 7; }
             output result <- a.result;",
    )
    .unwrap();
    let mut loader = |path: &Path| -> Result<(PathBuf, String), String> {
        Ok((path.to_path_buf(), grid.to_owned()))
    };
    let lowered = load(&root, "", "main", Path::new("root"), &mut loader).unwrap();
    let written: Vec<String> = lowered
        .graph
        .requirements
        .iter()
        .map(ToString::to_string)
        .collect();
    assert_eq!(
        written,
        [
            "positive: wide > 0",
            "a.cells: wide * 2 <= 1 << 12",
            "b.cells: 64 * 2 <= 1 << 7"
        ]
    );
    assert!(
        lowered.graph.requirements[2]
            .at
            .as_deref()
            .unwrap()
            .ends_with(":3:21")
    );
    // What holds and what does not, with the root's param as given.
    let param = |wide: i32| move |name: &str| (name == "wide").then_some(Value::Int(wide));
    let none = |_: &str| None;
    assert!(
        lowered.graph.requirements[1]
            .check(&param(100), &none)
            .is_ok()
    );
    let failed = lowered.graph.requirements[1]
        .check(&param(3000), &none)
        .unwrap_err();
    assert!(
        failed
            .message
            .contains("here 6000 <= 4096, with wide = 3000"),
        "{failed}"
    );
    // Broken by the params as given, the document is refused as it loads.
    let broken = entelechy_language::parse_document(
        "node b: graph \"grid.esn\" { bits = 3; } output result <- b.result;",
    )
    .unwrap();
    let refused = load(&broken, "", "main", Path::new("root"), &mut loader).unwrap_err();
    assert!(refused.message.contains("here 128 <= 8"), "{refused}");
    // A root graph's requirement prints and reads back.
    let graph = parse(
            "param wide: Int = 4;\nrequire cells: wide * wide <= 1 << 5;\nnode n: t.k@1 { domain = wide; }\noutput result <- n.result;\n",
        )
        .unwrap();
    assert!(print(&graph).contains("require cells: wide * wide <= 1 << 5;"));
    assert_eq!(parse(&print(&graph)).unwrap(), graph);
    // A name not a param, a port, or no comparison is refused.
    for (text, says) in [
        (
            "param a: Int = 1; require r: a <= b; node n: t.k@1 { domain = 1; } output o <- n.result;",
            "`b`, which is not a param",
        ),
        (
            "param a: Int = 1; require r: count(x) <= a; node n: t.k@1 { domain = 1; } output o <- n.result;",
            "a node's ports",
        ),
        (
            "param a: Int = 1; require r: a + 1; node n: t.k@1 { domain = 1; } output o <- n.result;",
            "compares with",
        ),
    ] {
        let document = entelechy_language::parse_document(text).unwrap();
        let error = load(&document, text, "main", Path::new("root"), &mut loader).unwrap_err();
        assert!(error.message.contains(says), "{error}");
    }
}

#[test]
fn sub_graphs_flatten_with_prefixed_nodes_wired_inputs_and_passed_params() {
    let display = "use \"lib/\";
            input source: Image;
            param exposure: Float = 1.0;
            node map: image.tonemap@1 { source <- source; exposure = exposure; }
            node fade: image.fade@1 { previous <~ fade.result from map.result; }
            output result <- fade.result;";
    let root = entelechy_language::parse_document(
            "param strength: Float = 2.0;
             node scene: image.gradient@1 { domain = vec2(8, 8); }
             node display: graph \"shared/display.esn\" { source <- scene.result; exposure = strength; }
             node again: graph \"shared/display.esn\" { source <- display.result; }
             output result <- again.result;",
        )
        .unwrap();
    let mut loader = |path: &Path| -> Result<(PathBuf, String), String> {
        assert_eq!(path, Path::new("root/shared/display.esn"));
        Ok((path.to_path_buf(), display.to_owned()))
    };
    let lowered = load(&root, "", "main", Path::new("root"), &mut loader).unwrap();
    let graph = &lowered.graph;
    let ids: Vec<&str> = graph.nodes.iter().map(|n| n.id.0.as_str()).collect();
    assert_eq!(
        ids,
        [
            "scene",
            "display.map",
            "display.fade",
            "again.map",
            "again.fade"
        ]
    );
    assert_eq!(
        graph.nodes[1].inputs["source"],
        Binding::Now(Source::Node {
            node: NodeId("scene".into()),
            port: "result".into()
        })
    );
    assert_eq!(
        graph.nodes[1].params["exposure"],
        ParamValue::Graph("strength".into())
    );
    assert_eq!(
        graph.nodes[3].params["exposure"],
        ParamValue::Literal(Value::Float(1.0))
    );
    assert_eq!(
        graph.nodes[3].inputs["source"],
        Binding::Now(Source::Node {
            node: NodeId("display.fade".into()),
            port: "result".into()
        })
    );
    assert!(
        matches!(&graph.nodes[2].inputs["previous"], Binding::Previous { source: Source::Node { node, .. }, .. } if node.0 == "display.fade")
    );
    assert_eq!(
        graph.outputs[0].1,
        Source::Node {
            node: NodeId("again.fade".into()),
            port: "result".into()
        }
    );
    assert_eq!(
        lowered.uses,
        vec![(PathBuf::from("root/shared/lib/"), true); 2]
    );
    assert_eq!(
        lowered.documents,
        vec![PathBuf::from("root/shared/display.esn"); 2]
    );
    assert!(graph.order().is_ok());
}

#[test]
fn a_bare_node_name_and_a_scene_without_output_say_what_to_write() {
    let error =
        parse("node a: t.k@1 { }\nnode b: t.k@1 { x <- a; }\noutput r <- b.r;").unwrap_err();
    assert!(error.message.contains("`a.result`"), "{error}");
    assert_eq!(error.span.line, 2);
    for text in ["node a: t.k@1 { }", ""] {
        let error = parse(text).unwrap_err();
        assert!(
            error.message.contains("output name <- node.port;"),
            "{error}"
        );
    }
    // A document of declarations alone is a library, not a scene.
    for library in [
        "kernel t.k@1 { output result: Image; compute { return vec4(0.0); } }",
        "fn twice(x: Float) -> Float { return x * 2.0; }",
        "struct P { x: Float; }",
        "type Cells = Grid<Int>;",
    ] {
        assert!(parse(library).is_ok(), "{library}");
    }
}

#[test]
fn errors_name_the_position() {
    let error = parse("node a: Bad {\n}\noutput r <- a.r;").unwrap_err();
    assert_eq!(error.span.line, 1);
    let error = parse("node a: t.k@1 { x <- y; x <- z; }\noutput r <- a.r;").unwrap_err();
    assert!(error.message.contains("bound twice"), "{error}");
    let error = parse("node a: t.k@1 { domain = true; }\noutput r <- a.r;").unwrap_err();
    assert!(error.message.contains("`domain` is a count"), "{error}");
    let error = parse("node a: kernel { requires { field.write; } input s: Image; output result: Image; compute { return sample(s); } }\noutput r <- a.result;").unwrap_err();
    assert!(error.message.contains("must be wired"), "{error}");
    let error = parse("node a: t.k@1 { y = 1.0 + 2.0; }\noutput r <- a.r;").unwrap_err();
    assert!(error.message.contains("literal"), "{error}");
    let error = parse("node a: t.k@1 { y = nope; }\noutput r <- a.r;").unwrap_err();
    assert!(error.message.contains("not a param"), "{error}");
    let error = parse("node a: graph \"x.esn\" { }\noutput r <- a.r;").unwrap_err();
    assert!(error.message.contains("cannot load"), "{error}");
}

mod times_tests {
    use super::*;

    const REPEATED: &str = "
param level: Int = 2;
node seed: test.zero@1 { domain = 4; }
node step: test.inc@1 { times = level; carry previous <- result; previous <- seed.result; }
node show: test.show@1 { source <- step.result; }
output result <- show.result;
";

    fn ids(graph: &Graph) -> Vec<String> {
        graph.nodes.iter().map(|n| n.id.0.to_string()).collect()
    }

    #[test]
    fn times_expands_a_node_and_carries_between_times() {
        let graph = parse(REPEATED).unwrap();
        assert_eq!(ids(&graph), ["seed", "step/1", "step/2", "show"]);
        assert_eq!(graph.times_params, ["level"]);
        let first = &graph.nodes[1];
        assert_eq!(
            first.inputs["previous"],
            Binding::Now(Source::Node {
                node: NodeId("seed".into()),
                port: "result".into()
            })
        );
        let second = &graph.nodes[2];
        assert_eq!(
            second.inputs["previous"],
            Binding::Now(Source::Node {
                node: NodeId("step/1".into()),
                port: "result".into()
            })
        );
        assert_eq!(
            graph.nodes[3].inputs["source"],
            Binding::Now(Source::Node {
                node: NodeId("step/2".into()),
                port: "result".into()
            }),
            "the name means the last time"
        );
        // The caller's value sizes the graph; one time keeps the plain name.
        let document = entelechy_language::parse_document(REPEATED).unwrap();
        let mut none: Box<Declare<'_>> =
            Box::new(|_, _, _| Ok(entelechy_language::Declarations::default()));
        let mut loader: Box<Loader<'_>> = Box::new(|_| Err("no files".into()));
        let overrides = BTreeMap::from([("level".to_owned(), Value::Int(4))]);
        let lowered = load_with_params(
            &document,
            REPEATED,
            "g",
            Path::new("."),
            &mut loader,
            &mut none,
            &overrides,
        )
        .unwrap();
        assert_eq!(
            ids(&lowered.graph),
            ["seed", "step/1", "step/2", "step/3", "step/4", "show"]
        );
        let overrides = BTreeMap::from([("level".to_owned(), Value::Int(1))]);
        let lowered = load_with_params(
            &document,
            REPEATED,
            "g",
            Path::new("."),
            &mut loader,
            &mut none,
            &overrides,
        )
        .unwrap();
        assert_eq!(ids(&lowered.graph), ["seed", "step", "show"]);
    }

    /// A root param passed down through placed graphs to a `times` sizes
    /// the graph as one the root reads itself: it is recorded, so changing
    /// it lowers the document again, and the copies follow its value.
    #[test]
    fn a_root_param_sizes_a_times_placed_graphs_down() {
        let root = "param level: Int = 2;
node seed: test.zero@1 { domain = 4; }
node outer: graph \"outer.esn\" { source <- seed.result; level = level; }
output result <- outer.result;
";
        let document = entelechy_language::parse_document(root).unwrap();
        let mut none: Box<Declare<'_>> =
            Box::new(|_, _, _| Ok(entelechy_language::Declarations::default()));
        let mut loader: Box<Loader<'_>> = Box::new(|path: &Path| {
            let text = if path.ends_with("outer.esn") {
                "input source: Rows<Int>;
param level: Int = 5;
node inner: graph \"inner.esn\" { source <- source; level = level; }
output result <- inner.result;
"
            } else {
                "input source: Rows<Int>;
param level: Int = 5;
node step: test.inc@1 { times = level; carry previous <- result; previous <- source; }
output result <- step.result;
"
            };
            Ok((path.to_path_buf(), text.to_owned()))
        });
        for (level, copies) in [(None, 2), (Some(3), 3)] {
            let overrides: BTreeMap<String, Value> = level
                .map(|l| ("level".to_owned(), Value::Int(l)))
                .into_iter()
                .collect();
            let lowered = load_with_params(
                &document,
                root,
                "g",
                Path::new("."),
                &mut loader,
                &mut none,
                &overrides,
            )
            .unwrap();
            assert_eq!(lowered.graph.times_params, ["level"]);
            let steps = ids(&lowered.graph)
                .iter()
                .filter(|id| id.contains("step"))
                .count();
            assert_eq!(steps, copies, "{:?}", ids(&lowered.graph));
        }
    }

    /// `times = 0` places no node: a carried output is what its port is
    /// first bound to, through chains too; an uncarried output, or a
    /// carry started by `<~`, has nothing to pass.
    #[test]
    fn times_zero_passes_carried_outputs_through() {
        let graph =
            parse(&REPEATED.replace("param level: Int = 2;", "param level: Int = 0;")).unwrap();
        assert_eq!(ids(&graph), ["seed", "show"]);
        assert_eq!(
            graph.nodes[1].inputs["source"],
            Binding::Now(Source::Node {
                node: NodeId("seed".into()),
                port: "result".into()
            })
        );
        let chained = parse(
            "node seed: test.zero@1 { domain = 4; }
node a: test.inc@1 { times = 0; carry previous <- result; previous <- seed.result; }
node b: test.inc@1 { times = 0; carry previous <- result; previous <- a.result; }
node c: test.inc@1 { times = 2; carry previous <- result; previous <- b.result; }
output result <- b.result;
output last <- c.result;",
        )
        .unwrap();
        assert_eq!(ids(&chained), ["seed", "c/1", "c/2"]);
        assert_eq!(
            chained.nodes[1].inputs["previous"],
            Binding::Now(Source::Node {
                node: NodeId("seed".into()),
                port: "result".into()
            })
        );
        let uncarried = parse(
            "node seed: test.zero@1 { domain = 4; }
node a: test.two@1 { times = 0; carry previous <- result; previous <- seed.result; }
output result <- a.other;",
        )
        .unwrap_err();
        assert!(
            uncarried
                .message
                .contains("`a.other` has no value at `times = 0`"),
            "{uncarried}"
        );
        let stateful = parse(
            "node seed: test.zero@1 { domain = 4; }
node a: test.inc@1 { times = 0; carry previous <- result; previous <~ a.result from seed.result; }
output result <- a.result;",
        )
        .unwrap_err();
        assert!(stateful.message.contains("bound with `<~`"), "{stateful}");
    }

    /// A file output, and a file input's node fallback: the fallback
    /// follows the node's times to the last, orders before the input's
    /// readers and names a node, and only the root scene writes.
    #[test]
    fn writes_and_fallbacks_lower_into_the_graph() {
        let text = "input saved: Rows<Int> = \"saved.field\" else seed.result;
node seed: test.zero@1 { times = 2; carry previous <- result; previous <- first.result; }
node first: test.zero@1 { domain = 4; }
node show: test.show@1 { source <- saved; }
output result <- show.result;
output kept <- show.result to \"saves/kept.field\";
output raw <- first.result to bytes \"raw.bin\";";
        let lowered =
            from_document(&entelechy_language::parse_document(text).unwrap(), "graph").unwrap();
        let graph = lowered.graph;
        assert_eq!(
            graph.fallback("saved"),
            Some(&Source::Node {
                node: NodeId("seed/2".into()),
                port: "result".into()
            })
        );
        let order: Vec<&str> = graph
            .order()
            .unwrap()
            .into_iter()
            .map(|at| graph.nodes[at].id.0.as_str())
            .collect();
        let at = |name: &str| order.iter().position(|id| *id == name).unwrap();
        assert!(at("seed/2") < at("show"), "{order:?}");
        assert_eq!(
            lowered.files.writes,
            [
                Write {
                    output: "kept".into(),
                    path: PathBuf::from("./saves/kept.field"),
                    bytes: false,
                    files: false,
                },
                Write {
                    output: "raw".into(),
                    path: PathBuf::from("./raw.bin"),
                    bytes: true,
                    files: false,
                },
            ]
        );
        let itself = parse(
            "input saved: Rows<Int> = \"saved.field\" else saved;\nnode show: test.show@1 { source <- saved; }\noutput result <- show.result;",
        )
        .unwrap_err();
        assert!(itself.message.contains("fall back on itself"), "{itself}");
        let twice = parse(
            "node a: test.zero@1 { domain = 1; }\noutput x <- a.result to \"f.field\";\noutput y <- a.result to \"f.field\";",
        )
        .unwrap_err();
        assert!(twice.message.contains("written by two outputs"), "{twice}");
        let placed = entelechy_language::parse_document(
            "node inner: graph \"inner.esn\" { }\noutput result <- inner.result;",
        )
        .unwrap();
        let mut loader = |path: &Path| -> Result<(PathBuf, String), String> {
            Ok((
                path.to_path_buf(),
                "node a: test.zero@1 { domain = 1; }\noutput result <- a.result to \"f.field\";"
                    .into(),
            ))
        };
        let refused = load(&placed, "", "main", Path::new("."), &mut loader).unwrap_err();
        assert!(
            refused.message.contains("only the scene itself writes"),
            "{refused}"
        );
        // `to` and `else` are words of the document, not of any Kernel.
        let error =
            parse("node a: test.zero@1 { domain = 1; }\noutput x <- a.result to 3;").unwrap_err();
        assert!(error.message.contains("goes `to` a quoted path"), "{error}");
        // A bare name is a device, the root's only, one output a device.
        let lowered = from_document(
            &entelechy_language::parse_document(
                "node a: test.zero@1 { domain = 1; }\noutput tone <- a.result to sound;\noutput copied <- a.result to clipboard;",
            )
            .unwrap(),
            "graph",
        )
        .unwrap();
        let devices: Vec<(&str, &str)> = lowered
            .files
            .presented
            .iter()
            .map(|p| (p.output.as_str(), p.device.as_str()))
            .collect();
        assert_eq!(devices, [("tone", "sound"), ("copied", "clipboard")]);
        assert!(lowered.files.writes.is_empty());
        let twice = parse(
            "node a: test.zero@1 { domain = 1; }\noutput x <- a.result to sound;\noutput y <- a.result to sound;",
        );
        assert!(
            twice
                .unwrap_err()
                .message
                .contains("two outputs go `to sound`"),
            "a device takes one output"
        );
        let mut placing = |path: &Path| -> Result<(PathBuf, String), String> {
            Ok((
                path.to_path_buf(),
                "node a: test.zero@1 { domain = 1; }\noutput result <- a.result to sound;".into(),
            ))
        };
        let placing_lowered = load(&placed, "", "main", Path::new("."), &mut placing).unwrap();
        assert!(
            placing_lowered.files.presented.is_empty(),
            "a placed graph's devices are its own only when it is the scene"
        );
    }

    #[test]
    fn times_and_carry_are_checked() {
        let negative = parse("node s: t.z@1 { domain = 1; }\nnode r: t.i@1 { times = -1; previous <- s.result; }\noutput result <- r.result;").unwrap_err();
        assert!(negative.message.contains("at least 0"), "{negative}");
        let unbound = parse("node s: t.z@1 { domain = 1; }\nnode r: t.i@1 { times = 2; carry previous <- result; }\noutput result <- r.result;").unwrap_err();
        assert!(
            unbound
                .message
                .contains("needs a binding for the first time"),
            "{unbound}"
        );
        let orphan = parse("node s: t.z@1 { domain = 1; }\nnode r: t.i@1 { carry previous <- result; previous <- s.result; }\noutput result <- r.result;").unwrap_err();
        assert!(orphan.message.contains("needs `times"), "{orphan}");
        let unknown = parse("node s: t.z@1 { domain = 1; }\nnode r: t.i@1 { times = n; previous <- s.result; }\noutput result <- r.result;").unwrap_err();
        assert!(unknown.message.contains("not a param"), "{unknown}");
        // Counts past the scene's bound, alone or together, are refused
        // before any copy.
        let huge = parse("node s: t.z@1 { domain = 1; }\nnode r: t.i@1 { times = 2000000000; previous <- s.result; }\noutput result <- r.result;").unwrap_err();
        assert!(
            huge.message.contains("places more than 65536 nodes"),
            "{huge}"
        );
        let together = parse("node s: t.z@1 { domain = 1; }\nnode a: t.i@1 { times = 40000; previous <- s.result; }\nnode b: t.i@1 { times = 40000; previous <- s.result; }\noutput result <- b.result;").unwrap_err();
        assert!(together.message.contains("places more than"), "{together}");
    }

    #[test]
    fn placements_nested_in_placements_are_counted_together() {
        // Each document places the one before it twice: 2^18 nodes from
        // nineteen small files.
        let mut files: BTreeMap<PathBuf, String> = BTreeMap::new();
        files.insert(
            PathBuf::from("g0.esn"),
            "input x: Rows<Int>;\nnode n: t.i@1 { previous <- x; }\noutput result <- n.result;\n"
                .into(),
        );
        for k in 1..=18 {
            files.insert(
                PathBuf::from(format!("g{k}.esn")),
                format!(
                    "input x: Rows<Int>;\nnode a: graph \"g{j}.esn\" {{ x <- x; }}\nnode b: graph \"g{j}.esn\" {{ x <- a.result; }}\noutput result <- b.result;\n",
                    j = k - 1
                ),
            );
        }
        let text = "node s: t.z@1 { domain = 1; }\nnode top: graph \"g18.esn\" { x <- s.result; }\noutput result <- top.result;\n";
        let document = entelechy_language::parse_document(text).unwrap();
        let mut loader = |path: &Path| {
            files
                .get(path)
                .map(|text| (path.to_path_buf(), text.clone()))
                .ok_or_else(|| format!("{} is missing", path.display()))
        };
        let refused = load(&document, text, "scene", Path::new(""), &mut loader).unwrap_err();
        assert!(refused.message.contains("places more than"), "{refused}");
    }

    /// The Graph computes structure, never values: a node's values and
    /// `times` are written literals or params. Arithmetic belongs in a
    /// Kernel.
    #[test]
    fn a_scene_writes_values_and_never_computes_them() {
        let graph = "param n: Int = 2;\nnode s: t.z@1 { domain = 1; }\n";
        for member in [
            "gain = 0.5 * 2.0;",
            "gain = n + 1;",
            "gain = -n;",
            "gain = vec2(n, 1);",
            "times = n + 1;",
            "times = 2 * 2;",
        ] {
            let text = format!(
                "{graph}node r: t.i@1 {{ {member} previous <- s.result; }}\noutput result <- r.result;"
            );
            let error = parse(&text).unwrap_err();
            assert!(
                error.message.contains("literal"),
                "`{member}` was accepted or refused for another reason: {error}"
            );
        }
    }
}

mod enum_tests {
    use super::*;

    /// A scene writes an enum's variant where it writes a number: a node's
    /// param and a param of its own, read as the variant's `Int`.
    #[test]
    fn a_scene_names_an_enums_variants() {
        let graph = parse(
            "type Mode = enum { Idle, Walk = 5, Run };
param opening: Mode = Mode.Run;
node a: t.move@1 { domain = 1; mode = Mode.Walk; }
node b: t.move@1 { domain = 1; mode = opening; }
output result <- a.result;
",
        )
        .unwrap_or_else(|error| panic!("{error}"));
        assert_eq!(graph.params[0].default, Value::Int(6));
        assert_eq!(graph.params[0].ty, "Int");
        assert_eq!(
            graph.nodes[0].params["mode"],
            ParamValue::Literal(Value::Int(5))
        );
        assert_eq!(
            graph.nodes[1].params["mode"],
            ParamValue::Graph("opening".into())
        );
        let error = parse(
            "type Mode = enum { Idle, Walk };\nnode a: t.move@1 { domain = 1; mode = Mode.Wlak; }\noutput result <- a.result;\n",
        )
        .unwrap_err();
        assert!(error.message.contains("did you mean `Walk`"), "{error}");
        // Said once, where the variant is written.
        assert!(!error.message.contains("2:"), "{error}");
    }
}
