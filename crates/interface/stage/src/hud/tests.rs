use super::*;
use std::time::Duration;

#[test]
fn lines_draws_glyphs_in_cells_and_stamps_clipped() {
    let one = lines(&["1".to_owned()], 1);
    assert_eq!((one.width, one.height), (7, 9));
    // The `1`'s stem: column 3 of the glyph, rows 1 to 7 of the line.
    assert_eq!(one.pixels[(2 * 7 + 1 + 2) as usize], INK);
    assert_eq!(one.pixels[0], PAPER, "a row of space above");
    let big = lines(&["Ab".to_owned()], 2);
    assert_eq!((big.width, big.height), (26, 18));
    assert_eq!(
        big.pixels,
        lines(&["ab".to_owned()], 2).pixels,
        "uppercase draws as lowercase"
    );
    let mut frame = vec![0x00FF_FFFF; 4 * 4];
    stamp(&one, &mut frame, 4, 4);
    assert_eq!(frame[0], PAPER);
    assert_eq!(frame[3 * 4 + 1], PAPER);
    assert_eq!(frame[3 * 4 + 3], INK, "the stem, clipped to the frame");
    let two = lines(&["1".to_owned(), "_".to_owned()], 1);
    assert_eq!((two.width, two.height), (7, 18));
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
    stats.waited(Duration::from_micros(350));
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
