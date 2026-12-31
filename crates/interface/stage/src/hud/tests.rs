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
fn stamp_keyed_blends_alpha_overlay_pixels() {
    let panel = Panel {
        width: 3,
        height: 1,
        pixels: vec![0x0000_0000, 0x80FF_0000, 0xFFFF_B000],
        centered: false,
        origin: Some((0, 0)),
    };
    let mut frame = vec![0x0000_00FFu32; 3];
    stamp_keyed(&panel, &mut frame, 3, 1);
    assert_eq!(frame[0], 0x0000_00FF, "alpha 0 preserves background");
    assert_eq!(frame[2], 0x00FF_B000, "alpha 255 replaces background");
    let r = (frame[1] >> 16) & 0xFF;
    let b = frame[1] & 0xFF;
    assert!((126..=130).contains(&r) && (125..=129).contains(&b));
}

#[test]
fn stats_exposes_separate_cpu_gpu_wait_and_present_ms() {
    let mut stats = Stats::default();
    stats.begin(0.0);
    stats.waited(Duration::from_micros(350), &[]);
    stats.record(Duration::from_micros(1200), None);
    stats.presented(Duration::from_micros(400));
    assert!((stats.cpu_ms() - 1.2).abs() < 1e-3);
    assert_eq!(stats.gpu_ms(), None);
    assert!((stats.wait_ms() - 0.35).abs() < 1e-3);
    assert!((stats.present_ms() - 0.4).abs() < 1e-3);
    assert!((stats.frame_ms() - 1.2).abs() < 1e-3);

    stats.record(
        Duration::from_micros(1200),
        Some(Duration::from_micros(2800)),
    );
    assert!((stats.gpu_ms().expect("gpu_ms present") - 2.8).abs() < 1e-3);
    assert!((stats.frame_ms() - 2.8).abs() < 1e-3);
}
