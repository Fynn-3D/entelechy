//! A node with no `domain` runs over its first input, one element each; a
//! Kernel that compares its element with that input's count (a join of
//! two rows) then never runs the elements past it. A check says so, and a
//! session says so once when the scene loads; with its `domain` written,
//! neither does.

use entelechy_kernel::{Context, Runtime};
use entelechy_session::{Event, Session};

const JOIN: &str = "kernel t.a@1 { requires { field.write; } output result: Rows<Int>; compute { return 1; } }
kernel t.b@1 { requires { field.write; } output result: Rows<Int>; compute { return 2; } }
kernel t.join@1 { requires { field.read; field.write; } input first: Rows<Int>; input second: Rows<Int>; output result: Rows<Int>;
    compute { let n = count(first); return if element() < n { at(first, element()) } else { at(second, element() - n) }; } }
";

fn scene(domain: &str) -> String {
    format!(
        "use \"k.ent\";\nnode a: t.a@1 {{ domain = 2; }}\nnode b: t.b@1 {{ domain = 3; }}\nnode j: t.join@1 {{ first <- a.result; second <- b.result;{domain} }}\noutput result <- j.result;\n"
    )
}

fn said(name: &str, domain: &str) -> (Vec<String>, Vec<String>, usize) {
    let dir = std::env::temp_dir().join(format!("entelechy-unrun-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("k.ent"), JOIN).unwrap();
    std::fs::write(dir.join("scene.esn"), scene(domain)).unwrap();
    let checked = entelechy_session::check_document(
        &entelechy_session::Disk::default(),
        &dir.join("scene.esn"),
        false,
    );
    let notes = checked
        .lines
        .iter()
        .filter(|(_, line)| line.contains("compares `element()`"))
        .map(|(_, line)| line.clone())
        .collect();
    let runtime = Runtime::with_backends(1 << 20, Box::new(entelechy_cpu::CpuBackend), None);
    let mut session = Session::open_with(&dir.join("scene.esn"), None, runtime);
    let mut events: Vec<String> = session
        .sync()
        .iter()
        .filter_map(|event| match event {
            Event::Unrun { node, .. } => Some(node.clone()),
            _ => None,
        })
        .collect();
    let report = session.evaluate(&Context::default()).unwrap();
    let count = session.field(report.output).unwrap().storage().len();
    // Said once: a sync with nothing changed says it no more.
    events.extend(session.sync().iter().filter_map(|event| match event {
        Event::Unrun { node, .. } => Some(node.clone()),
        _ => None,
    }));
    let _ = std::fs::remove_dir_all(&dir);
    (notes, events, count)
}

#[test]
fn a_join_with_no_domain_is_said_to_leave_elements_unrun() {
    let (notes, events, count) = said("bare", "");
    assert_eq!(notes.len(), 1, "{notes:?}");
    assert!(notes[0].contains("node `j` has no `domain`"), "{notes:?}");
    assert!(notes[0].contains("`count(first)`"), "{notes:?}");
    assert_eq!(events, vec!["j".to_string()]);
    assert_eq!(count, 2);
}

#[test]
fn a_join_with_its_domain_is_not() {
    let (notes, events, count) = said("written", " domain = count(first) + count(second);");
    assert!(notes.is_empty(), "{notes:?}");
    assert!(events.is_empty(), "{events:?}");
    assert_eq!(count, 5);
}

#[test]
fn check_warns_when_small_control_node_reads_computed_grid_and_skips_reduce_or_tiny_grid() {
    let dir = std::env::temp_dir().join(format!("entelechy-cross-dev-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(
        dir.join("scene.esn"),
        "kernel t.grid@1 { requires { field.write; } output result: Grid<Vec4>; compute { return vec4(1.0, 1.0, 1.0, 1.0); } }
kernel t.pick@1 { requires { field.read; field.write; } input img: Grid<Vec4>; output result: Rows<Float>; compute { return at(img, vec2(0.0, 0.0)).x; } }
kernel t.follow@1 { requires { field.read; field.write; } input x: Rows<Float>; output result: Rows<Float>; compute { return at(x, 0) + 1.0; } }
kernel t.sum@1 { requires { field.read; field.write; } input img: Grid<Vec4>; output result: Rows<Float>; compute over img { return sample(img).x; } merge(a, b) { return a + b; } }
node big: t.grid@1 { domain = window(); }
node tiny: t.grid@1 { domain = vec2(16, 16); }
node pull: t.pick@1 { img <- big.result; domain = 1; }
node downstream: t.follow@1 { x <- pull.result; domain = 4; }
node reduced: t.sum@1 { img <- big.result; }
node ok_tiny: t.pick@1 { img <- tiny.result; domain = 1; }
output a <- downstream.result;
output b <- reduced.result;
output c <- ok_tiny.result;
",
    )
    .unwrap();
    let checked = entelechy_session::check_document(
        &entelechy_session::Disk::default(),
        &dir.join("scene.esn"),
        false,
    );
    assert_eq!(checked.problems(), 0, "{:?}", checked.lines);
    let warnings: Vec<&str> = checked
        .lines
        .iter()
        .filter(|(problem, line)| !*problem && line.contains("warning: small node"))
        .map(|(_, line)| line.as_str())
        .collect();
    assert_eq!(warnings.len(), 1, "{warnings:?}");
    assert!(warnings[0].contains("`pull`"), "{warnings:?}");
    assert!(warnings[0].contains("`big.result`"), "{warnings:?}");
    assert!(
        warnings[0].contains("1 downstream small node(s)"),
        "{warnings:?}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}
