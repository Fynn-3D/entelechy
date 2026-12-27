use super::stats::SHOWN_EVERY;
use super::*;
use std::time::Duration;

#[test]
fn a_panel_draws_glyphs_in_cells_and_stamps_clipped() {
    let one = panel("1", 1);
    assert_eq!((one.width, one.height), (7, 9));
    // The `1`'s stem: column 3 of the glyph, rows 1 to 7 of the line.
    assert_eq!(one.pixels[(2 * 7 + 1 + 2) as usize], INK);
    assert_eq!(one.pixels[0], PAPER, "a row of space above");
    let big = panel("Ab", 2);
    assert_eq!((big.width, big.height), (26, 18));
    assert_eq!(
        big.pixels,
        panel("ab", 2).pixels,
        "uppercase draws as lowercase"
    );
    let mut frame = vec![0x00FF_FFFF; 4 * 4];
    stamp(&one, &mut frame, 4, 4);
    assert_eq!(frame[0], PAPER);
    assert_eq!(frame[3 * 4 + 1], PAPER);
    assert_eq!(frame[3 * 4 + 3], INK, "the stem, clipped to the frame");
    let mut stats = Stats::default();
    stats.begin(0.0);
    stats.record(Duration::from_millis(2), None);
    stats.presented(Duration::from_micros(500));
    assert_eq!(
        stats.times(),
        "frame    0.0 ms (  0 fps) | cpu   2.00 ms | present   0.50 ms",
        "a backend with no device has no time of its own"
    );
    // A device with a clock reports its busy time apart from presenting.
    let mut stats = Stats::default();
    stats.begin(0.0);
    stats.record(Duration::from_millis(2), Some(Duration::from_micros(1450)));
    stats.presented(Duration::from_micros(500));
    assert_eq!(
        stats.times(),
        "frame    0.0 ms (  0 fps) | cpu   2.00 ms | wait   0.00 ms | gpu   1.45 ms | present   0.50 ms"
    );
    // Groups flow left to right, as many to a line as fit, none broken.
    let groups = ["aaaa", "bbbb", "cc", "", "dddddd"].map(String::from);
    assert_eq!(flow(&groups, 11), vec!["aaaa | bbbb", "cc | dddddd"]);
    assert_eq!(flow(&groups, 100), vec!["aaaa | bbbb | cc | dddddd"]);
    assert_eq!(flow(&groups, 3), vec!["aaaa", "bbbb", "cc", "dddddd"]);
    // Lines are held a quarter of a second; the panel never narrows.
    let mut made = 0;
    for (now, want) in [(0.0, 1), (0.1, 1), (0.2, 1), (0.3, 2), (0.4, 2), (0.6, 3)] {
        stats.begin(now);
        stats.held(|_| {
            made += 1;
            vec![format!("{made}")]
        });
        assert_eq!(made, want, "at {now}");
    }
    assert_eq!(stats.widest(), 1);
}

#[test]
fn the_waits_name_their_nodes_and_the_frames_end_averaged() {
    let mut stats = Stats::default();
    assert!(stats.waiting(8).is_empty(), "nothing said before a wait");
    let faces = entelechy_graph::NodeId("faces".into());
    for _ in 0..SHOWN_EVERY {
        stats.waited(
            Duration::from_millis(4),
            &[(faces.clone(), Duration::from_millis(3))],
        );
    }
    assert_eq!(
        stats.waiting(8),
        vec![
            "waited for the device: faces   3.00".to_owned(),
            "frame's end   1.00".to_owned()
        ],
        "what no node waited is the frame's end"
    );
    stats.record(Duration::from_millis(2), None);
    assert_eq!(
        stats.times(),
        "frame    0.0 ms (  0 fps) | cpu   2.00 ms | wait   4.00 ms | present   0.00 ms"
    );
}

#[test]
fn the_busiest_nodes_follow_the_line_averaged_and_held_half_a_second() {
    let id = |n: &str| entelechy_graph::NodeId(n.to_owned().into());
    let ms = Duration::from_millis;
    let mut stats = Stats::default();
    assert!(stats.busiest(3).is_empty(), "nothing told, nothing said");
    stats.told(&entelechy_session::DeviceTimes {
        frame: 1,
        busy: ms(7),
        nodes: vec![
            (id("look"), ms(4)),
            (id("raster.drawn"), ms(2)),
            (id("hud_top"), ms(1)),
        ],
        between: Duration::ZERO,
    });
    assert_eq!(
        stats.busiest(3),
        [
            "gpu by node: look   4.00",
            "raster.drawn   2.00",
            "hud_top   1.00",
            "between nodes   0.00"
        ]
        .map(String::from)
    );
    // The same frame told again changes nothing; later ones are held
    // until as many as a shown line averages are told, a frame without
    // a node counting it idle.
    stats.told(&entelechy_session::DeviceTimes {
        frame: 1,
        busy: ms(7),
        nodes: Vec::new(),
        between: Duration::ZERO,
    });
    assert!(stats.busiest(1)[0].ends_with("4.00"));
    for frame in 2..2 + u64::from(SHOWN_EVERY) {
        let look = if frame % 2 == 0 { ms(1) } else { ms(3) };
        stats.told(&entelechy_session::DeviceTimes {
            frame,
            busy: ms(4),
            nodes: vec![(id("look"), look), (id("raster.drawn"), ms(2))],
            between: Duration::ZERO,
        });
        if frame < 1 + u64::from(SHOWN_EVERY) {
            assert!(stats.busiest(1)[0].ends_with("4.00"), "held");
        }
    }
    assert!(stats.busiest(2)[0].ends_with("2.00"));
    // Lines stack, each as wide as the longest, or as asked.
    let two = lines(&["1".to_string(), "_".to_string()], 1);
    assert_eq!((two.width, two.height), (7, 18));
    assert_eq!(lines_at_least(&["1".to_string()], 1, 5).width, 31);
    assert_eq!(
        two.pixels[(16 * 7 + 1) as usize],
        INK,
        "the underscore, on the second line's last row"
    );
}

#[test]
fn draw_stroke_keyed_renders_anti_aliased_ink_and_badge_inside_clip() {
    let mut panel = Panel {
        width: 120,
        height: 80,
        pixels: vec![0u32; 120 * 80],
        centered: false,
        origin: Some((0, 0)),
    };
    let clip = crate::Placement {
        x: 10,
        y: 10,
        width: 100,
        height: 60,
    };
    draw_stroke_keyed(
        &mut panel,
        &[(20.0, 40.0), (90.0, 40.0)],
        false,
        0x00FF_3B30,
        1,
        Some(1),
        Some(clip),
    );
    // Center of line should have solid crimson core ink.
    assert_eq!(panel.pixels[40 * 120 + 55], 0xFFFF_3B30);
    // Outside the clip rectangle must remain completely transparent.
    assert_eq!(panel.pixels[40 * 120 + 5], 0);
    assert_eq!(panel.pixels[5 * 120 + 55], 0);
    // Software-blit alpha compositing blends smoothly onto a background frame.
    let mut frame = vec![0x0020_2020u32; 120 * 80];
    stamp_keyed(&panel, &mut frame, 120, 80);
    assert_eq!(frame[40 * 120 + 55], 0x00FF_3B30);
    assert_eq!(frame[5 * 120 + 55], 0x0020_2020);

    let pill = pen_status_pill("crimson", 0x00FF_3B30, 2, 640, 360, 1);
    assert!(pill.width > 0 && pill.height > 0);
    assert!(pill.origin.unwrap().0 + pill.width <= 640);

    // AI reticle label pill renders cleanly beside reticle and respects clip.
    let mut label_panel = Panel {
        width: 320,
        height: 180,
        pixels: vec![0u32; 320 * 180],
        centered: false,
        origin: Some((0, 0)),
    };
    draw_mark_label_keyed(
        &mut label_panel,
        100.0,
        90.0,
        18.0,
        1.0,
        "Brick House #2",
        1,
        None,
    );
    assert!(
        label_panel
            .pixels
            .iter()
            .any(|&p| (p & 0x00FF_FFFF) == 0x00FF_B000),
        "Solar-Gold label border should be drawn"
    );
    assert!(
        label_panel
            .pixels
            .iter()
            .any(|&p| (p & 0x00FF_FFFF) == 0x00FF_F4D6),
        "Ivory label glyphs should be drawn"
    );
}

#[test]
fn wide_cjk_display_columns_and_text_render_cleanly() {
    assert_eq!(char_display_cols('a'), 1);
    assert_eq!(char_display_cols('·'), 1);
    assert_eq!(char_display_cols('°'), 1);
    assert_eq!(char_display_cols('火'), 2);
    assert_eq!(char_display_cols('，'), 2);
    assert_eq!(str_display_cols("@agent 你好"), 11);

    // Native 5x7 degree glyph must render crisply even without OS font fallback.
    let mut deg_panel = Panel {
        width: 40,
        height: 20,
        pixels: vec![0xFF10_1218; 40 * 20],
        centered: false,
        origin: Some((0, 0)),
    };
    draw_text_argb(&mut deg_panel, "°", 4, 4, 2, 4, 0xFFFF_F4D6);
    let deg_lit = deg_panel
        .pixels
        .iter()
        .filter(|&&p| p != 0xFF10_1218)
        .count();
    assert!(
        deg_lit >= 20,
        "native 5x7 degree glyph must light pixels directly, got {deg_lit}"
    );

    let mut panel = Panel {
        width: 240,
        height: 36,
        pixels: vec![0xFF10_1218; 240 * 36],
        centered: false,
        origin: Some((0, 0)),
    };
    draw_text_argb(&mut panel, "@agent 你好火焰", 6, 8, 2, 20, 0xFFFF_F4D6);
    let lit = panel.pixels.iter().filter(|&&p| p != 0xFF10_1218).count();
    assert!(lit > 40, "expected ASCII + CJK text pixels, got {lit}");

    #[cfg(all(feature = "documents", not(target_arch = "wasm32")))]
    if entelechy_documents::rasterize_ui_glyph('火', 2, 2).is_some() {
        let mut cjk_only = Panel {
            width: 120,
            height: 36,
            pixels: vec![0xFF10_1218; 120 * 36],
            centered: false,
            origin: Some((0, 0)),
        };
        draw_text_argb(&mut cjk_only, "火焰魔法", 6, 8, 2, 20, 0xFFFF_F4D6);
        let cjk_lit = cjk_only
            .pixels
            .iter()
            .filter(|&&p| p != 0xFF10_1218)
            .count();
        assert!(
            cjk_lit > 80,
            "expected crisp CJK-only pixels from system font, got {cjk_lit}"
        );
    }
}
