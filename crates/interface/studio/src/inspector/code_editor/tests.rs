//! Unit tests for [CodeEditor].

use super::*;

#[test]
fn code_editor_typing_auto_indent_diff_undo_redo_and_diag_parse() {
    let mut ed = CodeEditor::open("scene.esn".into(), true, "node a: kernel {\n}");
    assert!(!ed.is_dirty());
    ed.move_end(false);
    ed.newline();
    ed.insert_text("domain = vec2(8, 8);");
    assert!(ed.is_dirty());
    assert_eq!(ed.lines[1], "    domain = vec2(8, 8);");
    assert!(ed.line_is_modified(1));
    assert!(!ed.line_is_modified(0));
    assert!(!ed.line_is_modified(2));
    assert_eq!(ed.diff_counts(), (1, 0));

    assert!(ed.undo());
    assert!(ed.undo());
    assert!(!ed.is_dirty());
    assert!(ed.redo());
    assert!(ed.redo());
    assert!(ed.is_dirty());

    ed.revert();
    assert!(!ed.is_dirty());

    assert_eq!(
        parse_diagnostic_location("scene.esn:14:7: unexpected token"),
        (Some(14), Some(7))
    );
    assert_eq!(
        parse_diagnostic_location("3:11: unknown symbol"),
        (Some(3), Some(11))
    );
    assert_eq!(
        parse_diagnostic_location("error on line 9 near `foo`"),
        (Some(9), None)
    );
    assert_eq!(parse_diagnostic_location("generic error"), (None, None));
}

#[test]
fn code_editor_selection_pairs_comment_duplicate_move_and_brackets() {
    let mut ed = CodeEditor::open(
        "kernels/paint.ent".into(),
        false,
        "kernel paint {\n    let x = 1.0;\n    let y = 2.0;\n}",
    );
    // 1. Matching bracket from line 0 `{` to line 3 `}`.
    ed.cursor_line = 0;
    ed.cursor_col = 13;
    assert_eq!(ed.matching_bracket(), Some(((0, 13), (3, 0))));

    // 2. Smart Home jumps to indent column 4, then 0.
    ed.cursor_line = 1;
    ed.cursor_col = 10;
    ed.move_home(false);
    assert_eq!(ed.cursor_col, 4);
    ed.move_home(false);
    assert_eq!(ed.cursor_col, 0);

    // 3. Select lines 1..2 and toggle comment on & off.
    ed.anchor = Some((1, 0));
    ed.cursor_line = 2;
    ed.cursor_col = 10;
    ed.toggle_comment();
    assert_eq!(ed.lines[1], "    // let x = 1.0;");
    assert_eq!(ed.lines[2], "    // let y = 2.0;");
    ed.toggle_comment();
    assert_eq!(ed.lines[1], "    let x = 1.0;");
    assert_eq!(ed.lines[2], "    let y = 2.0;");

    // 4. Block indent & Shift+Tab dedent.
    ed.indent_tab(false);
    assert_eq!(ed.lines[1], "        let x = 1.0;");
    assert_eq!(ed.lines[2], "        let y = 2.0;");
    ed.indent_tab(true);
    assert_eq!(ed.lines[1], "    let x = 1.0;");
    assert_eq!(ed.lines[2], "    let y = 2.0;");

    // 5. Alt+Down moves line 1 below line 2.
    ed.anchor = None;
    ed.cursor_line = 1;
    ed.move_lines(false);
    assert_eq!(ed.lines[1], "    let y = 2.0;");
    assert_eq!(ed.lines[2], "    let x = 1.0;");
    assert_eq!(ed.cursor_line, 2);

    // 6. Ctrl+D duplicates line below.
    ed.duplicate_selection_or_line();
    assert_eq!(ed.lines[3], "    let x = 1.0;");
    assert_eq!(ed.cursor_line, 3);

    // 7. Auto-close pair + wrap selection + smart `{|}` Enter expansion.
    let mut ed2 = CodeEditor::open("a.ent".into(), false, "abc");
    ed2.select_all();
    ed2.type_text("(");
    assert_eq!(ed2.lines[0], "(abc)");
    assert_eq!(ed2.selected_text().as_deref(), Some("abc"));

    let mut ed3 = CodeEditor::open("b.ent".into(), false, "fn f() ");
    ed3.move_end(false);
    ed3.type_text("{");
    assert_eq!(ed3.lines[0], "fn f() {}");
    ed3.newline();
    assert_eq!(ed3.lines, vec!["fn f() {", "    ", "}"]);
    assert_eq!((ed3.cursor_line, ed3.cursor_col), (1, 4));
}

#[test]
fn code_editor_coalesced_undo_scroll_isolation_and_search() {
    let mut ed = CodeEditor::open("a.ent".into(), false, "line0\nline1\nline2\nline3\nline4");
    // Typing a word coalesces into 1 undo step.
    ed.move_end(false);
    for ch in ["_", "f", "o", "o"] {
        ed.type_text(ch);
    }
    assert_eq!(ed.lines[0], "line0_foo");
    assert!(ed.undo());
    assert_eq!(ed.lines[0], "line0");

    // Scrolling by mouse wheel does NOT re-snap to cursor_line=0.
    assert!(ed.scroll_lines(2, 2));
    assert_eq!(ed.scroll_y, 2);
    assert!(!ed.follow_cursor);

    // In-editor search finds matches and selects target match cleanly.
    let matches = ed.find_all_matches("line");
    assert_eq!(matches.len(), 5);
    ed.jump_to_match(matches[3].0, matches[3].1, matches[3].2);
    assert_eq!(ed.cursor_line, 3);
    assert_eq!(ed.selected_text().as_deref(), Some("line"));
}

#[test]
fn code_editor_boundary_hardening_brackets_quotes_narrow_retina_and_2000_line_perf() {
    // 1. Brackets inside strings and comments never trigger phantom matches;
    //    nested/sibling backward bracket matching finds exact partner with zero allocs.
    let src = "\
fn f() { let a = (1 + (2)); } // open (
let msg = \"hello (\";
";
    let mut ed = CodeEditor::open("k.ent".into(), false, src);
    // Caret on outer `)` at col 25 matches `(` at col 17 (NOT `(` at col 4 or col 22).
    ed.cursor_line = 0;
    ed.cursor_col = 25;
    assert_eq!(ed.matching_bracket(), Some(((0, 17), (0, 25))));
    // Caret on inner `)` at col 24 matches `(` at col 22.
    ed.cursor_col = 24;
    assert_eq!(ed.matching_bracket(), Some(((0, 22), (0, 24))));
    // Caret on `(` inside `// open (` comment produces None.
    ed.cursor_col = 38;
    assert_eq!(ed.matching_bracket(), None);
    // Caret on `(` inside `"hello ("` string literal produces None.
    ed.cursor_line = 1;
    ed.cursor_col = 17;
    assert_eq!(ed.matching_bracket(), None);

    // 2. Odd quote parity inside an open string inserts single `"` instead of `""`.
    let mut qed = CodeEditor::open("s.ent".into(), false, "let s = \"hello ");
    qed.move_end(false);
    qed.type_text("\"");
    assert_eq!(qed.lines[0], "let s = \"hello \"");

    // 3. Narrow viewport (1x & 2x Retina) with error col underline + selection + search
    //    + wide CJK never panics or underflows.
    let mut ned = CodeEditor::open("n.ent".into(), false, "let 光 = vec3(1.0, 2.0, 3.0);");
    ned.set_error("1:24: bad expr".into());
    ned.select_all();
    let pal = crate::theme::InspectorTheme::Soul.palette();
    for s in [1u32, 2u32] {
        let mut panel = hud::Panel::default();
        hud::reset_panel(&mut panel, 80 * s, 60 * s, 0, false, Some((0, 0)));
        let (st, sc) = ned.render(
            &mut panel,
            0,
            0,
            0,
            0,
            36 * s,
            28 * s,
            s,
            pal,
            "vec3",
            0,
            None,
        );
        assert_eq!((st, sc), (1, 1));
    }

    // 4. 2,000-line kernel render at 2x Retina with active `Ctrl+F` search + matching
    //    bracket + LCS diff stays well within steady-frame budget (O(1) cached hits).
    let mut big = String::with_capacity(96_000);
    big.push_str("kernel huge.k@1 {\n");
    for i in 0..1998 {
        big.push_str(&format!(
            "    let v{i} = vec3({i}.0, 0.5, 1.0) * sin(t); // comment {i}\n"
        ));
    }
    big.push_str("}\n");
    let big_hash = fnv_str(&big);
    let mut bed = CodeEditor::open("kernels/huge.ent".into(), false, &big);
    bed.cursor_line = 1;
    bed.cursor_col = 4;
    bed.type_text(" ");
    assert!(!bed.sync_external(&big, big_hash)); // O(1) hash hit!

    let mut panel = hud::Panel::default();
    hud::reset_panel(&mut panel, 1000, 900, 0, false, Some((0, 0)));
    // Warm caches once.
    let (tot, _) = bed.render(&mut panel, 0, 0, 0, 0, 1000, 900, 2, pal, "vec3", 0, None);
    assert_eq!(tot, 1998);

    let t0 = std::time::Instant::now();
    for frame in 0..20 {
        let _ = bed.sync_external(&big, big_hash);
        let _ = bed.render(
            &mut panel,
            0,
            0,
            0,
            0,
            1000,
            900,
            2,
            pal,
            "vec3",
            frame,
            Some((0, 50)),
        );
    }
    let avg_ms = t0.elapsed().as_secs_f64() * 1000.0 / 20.0;
    // Generous debug-mode ceiling (release runs ~0.15ms/frame).
    assert!(
        avg_ms < 25.0,
        "2000-line Retina editor steady frame too slow: {avg_ms:.2} ms"
    );

    // 5. JSON mode auto-closes `{}`/`[]`/`""` and matches brackets while keeping
    //    `Ctrl+/` a safe no-op; CSV and TXT modes never auto-insert stray brackets/quotes.
    let mut jed = CodeEditor::open("data/cfg.json".into(), false, "");
    jed.type_text("{");
    assert_eq!(jed.lines[0], "{}");
    jed.newline();
    assert_eq!(jed.lines, vec!["{", "    ", "}"]);
    jed.toggle_comment();
    assert_eq!(jed.lines[1], "    ");

    let mut ced = CodeEditor::open("data/table.csv".into(), false, "a,b");
    ced.move_end(false);
    ced.type_text("\"");
    assert_eq!(ced.lines[0], "a,b\"");
    ced.toggle_comment();
    assert_eq!(ced.lines[0], "a,b\"");

    let mut ted = CodeEditor::open("data/notes.txt".into(), false, "note (");
    ted.move_end(false);
    ted.newline();
    assert_eq!(ted.lines, vec!["note (", ""]);
}
