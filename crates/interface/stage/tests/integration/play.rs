//! The Player's frame without a window (`entelechy_stage`), shared by
//! every interface that plays a scene: keys, preview, frame-data line,
//! pointer placement, the sound output, failures reported once, and
//! replays played to their end.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use entelechy_session::Session;
use entelechy_stage::{Frame, Placement, Play, STEP, View};

const KERNELS: &str = "
kernel t.zero@1 { requires { field.write; } output result: Rows<Int>; compute { return 0; } }
kernel t.count@1 { requires { field.read; field.write; } input last: Rows<Int>; output result: Rows<Int>; compute { return sample(last) + 1; } }
kernel t.picture@1 { requires { field.read; field.write; input.read; } input count: Rows<Int>; output result: Image; compute { let n = float(at(count, 0)); let a = if key(65) { 1.0 } else { 0.0 }; return vec4(n / 100.0, a, 0.0, 1.0); } }
kernel t.tone@1 { requires { field.write; } output result: Rows<Float>; compute { return 0.25; } }
";

const SCENE: &str = "
use \"k.ent\";
node zero: t.zero@1 { domain = 1; }
node count: t.count@1 { last <~ count.result from zero.result; domain = 1; }
node picture: t.picture@1 { count <- count.result; domain = vec2(4, 2); }
node tone: t.tone@1 { domain = 16; }
output view <- picture.result;
output sound <- tone.result to sound;
";

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("entelechy-play-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("k.ent"), KERNELS).unwrap();
    std::fs::write(dir.join("scene.esn"), SCENE).unwrap();
    dir
}

fn open(dir: &Path) -> Session {
    let mut session = Session::open(&dir.join("scene.esn"), None, 1 << 20);
    let events = session.sync();
    assert!(session.graph().is_some(), "{events:?}");
    session
}

/// A clock that advances a second per read, so a replay's times come at
/// once.
fn racing() -> f64 {
    static TICKS: AtomicU64 = AtomicU64::new(0);
    TICKS.fetch_add(1, Ordering::Relaxed) as f64
}

fn still() -> f64 {
    0.0
}

const VIEW: View = View {
    window: [8.0, 4.0],
    scale: 1.0,
    rate: 0.0,
    queued: 0,
};

fn shown(play: &mut Play, session: &mut Session) -> Box<entelechy_stage::Shown> {
    match play.frame(session, VIEW) {
        Frame::Shown(shown) => shown,
        Frame::Wait => panic!("a frame waited"),
        Frame::Failed => panic!("a frame failed: {}", play.status()),
    }
}

/// The red of the picture's first pixel: the count over a hundred.
fn red(session: &mut Session, picture: entelechy_kernel::Handle) -> f32 {
    session.field(picture).unwrap();
    f32::from_bits(session.runtime().host().element(picture, 0).unwrap()[0])
}

/// The picture is the first pixel grid and the sound the first float
/// rows; F5 restarts the state; a letter, Tab and Escape reach the
/// scene's `key`; F6 cycles the nodes and back to the picture; F10 shows
/// the frame-data line, naming the port shown.
#[test]
fn the_keys_mean_what_they_mean_in_every_interface() {
    let dir = scratch("keys");
    let mut session = open(&dir);
    let mut play = Play::new(still);
    let first = shown(&mut play, &mut session);
    assert!(first.sound.is_some(), "rows of floats are the sound");
    assert!((red(&mut session, first.picture) - 0.01).abs() < 1e-6);
    shown(&mut play, &mut session);
    let third = shown(&mut play, &mut session);
    assert!((red(&mut session, third.picture) - 0.03).abs() < 1e-6);
    play.key(&mut session, "F5", true);
    assert!(play.said().iter().any(|line| line == "state reset"));
    let again = shown(&mut play, &mut session);
    assert!(
        (red(&mut session, again.picture) - 0.01).abs() < 1e-6,
        "F5 starts over"
    );

    play.key(&mut session, "a", true);
    let pressed = shown(&mut play, &mut session);
    session.field(pressed.picture).unwrap();
    let green = f32::from_bits(
        session
            .runtime()
            .host()
            .element(pressed.picture, 0)
            .unwrap()[1],
    );
    assert_eq!(green, 1.0, "the letter reached the scene");
    play.key(&mut session, "a", false);

    play.key(&mut session, "F6", true);
    assert!(play.said().iter().any(|line| line == "previewing zero"));
    let previewed = shown(&mut play, &mut session);
    let zero = session.cached(&entelechy_graph::NodeId("zero".into()), "result");
    assert_eq!(Some(previewed.picture), zero, "F6 shows the first node");
    assert_eq!(
        play.showing(&previewed.report, previewed.picture),
        "view zero.result"
    );
    for _ in 0..4 {
        play.key(&mut session, "F6", true);
    }
    assert!(play.said().iter().any(|line| line == "previewing output"));
    let back = shown(&mut play, &mut session);
    assert_eq!(
        back.picture, back.report.outputs[0].1,
        "and then the picture"
    );
    assert_eq!(play.showing(&back.report, back.picture), "output view");

    // F10 no longer toggles any built-in software HUD (telemetry lives in self-hosted Shells).
    assert!(play.panel().is_none());
    play.key(&mut session, "F10", true);
    shown(&mut play, &mut session);
    assert!(play.panel().is_none());
    // Tab and Escape are the scene's: neither previews nor stops.
    play.key(&mut session, "Tab", true);
    play.key(&mut session, "Escape", true);
    let held = play.context(VIEW).input;
    assert!(
        held.key(9) && held.key(27),
        "Tab and Escape reach the scene"
    );
}

/// The pointer is placed in the picture from where the device says it
/// landed, clamped to its edges.
#[test]
fn the_pointer_is_found_in_the_picture_where_it_landed() {
    let dir = scratch("pointer");
    let mut session = open(&dir);
    let mut play = Play::new(still);
    shown(&mut play, &mut session);
    let landed = Placement {
        x: 10,
        y: 0,
        width: 100,
        height: 50,
    };
    play.placed(Some(landed), (4, 2), "presented on the device", false, 0.0);
    play.pointer(60.0, 25.0);
    assert_eq!(play.context(VIEW).input.pointer, [2.0, 1.0]);
    play.pointer(0.0, 0.0);
    assert_eq!(
        play.context(VIEW).input.pointer,
        [0.0, 0.0],
        "the letterbox clamps"
    );
    // The last place, when the device cannot say this frame.
    play.placed(None, (4, 2), "window not ready", false, 0.0);
    play.pointer(60.0, 25.0);
    assert_eq!(play.context(VIEW).input.pointer, [2.0, 1.0]);
    play.button(1, true);
    play.wheel(0.0, 2.0);
    let context = play.context(VIEW);
    assert!(context.input.pointer_right);
    assert_eq!(context.input.wheel, [0.0, 2.0]);
}

/// A clock a second on at each look: every frame looks at the disk.
fn ticking() -> f64 {
    static SECONDS: AtomicU64 = AtomicU64::new(0);
    SECONDS.fetch_add(1, Ordering::Relaxed) as f64
}

/// A failure every frame is reported once, and recovery is reported.
#[test]
fn a_failure_is_said_once() {
    let dir = scratch("failure");
    let mut session = open(&dir);
    let mut play = Play::new(ticking);
    shown(&mut play, &mut session);
    let broken = SCENE.replace("domain = vec2(4, 2);", "domain = window() / 0.0;");
    std::fs::write(dir.join("scene.esn"), broken).unwrap();
    let mut failures = 0;
    for _ in 0..3 {
        if matches!(play.frame(&mut session, VIEW), Frame::Failed) {
            failures += 1;
        }
    }
    assert_eq!(failures, 3);
    let said: Vec<String> = play.said();
    let failed: Vec<&String> = said
        .iter()
        .filter(|line| line.contains("evaluation failed"))
        .collect();
    assert_eq!(failed.len(), 1, "{said:?}");
    std::fs::write(dir.join("scene.esn"), SCENE).unwrap();
    shown(&mut play, &mut session);
    assert!(play.said().iter().any(|line| line == "evaluating again"));
}

/// A replay runs its checks as they come; at its end its observations are
/// reported and the person has the scene.
#[test]
fn a_replay_plays_to_its_end_and_says_what_it_saw() {
    let dir = scratch("replay");
    // The count goes on from frame to frame; the picture's red is its
    // hundredth.
    let text = "scene scene.esn
frame 0.0
expect count.result[0] = 1
expect 0 0 = 0.01 0 0 0.001
frame 0.05
expect count.result[0] = 2
expect 0 0 = 0.02 0 0 0.001
";
    let replay = entelechy_session::replay::parse(text, &dir).unwrap();
    let mut session = Session::open(&replay.scene, replay.kernels.as_deref(), 1 << 22);
    session.sync();
    let mut play = Play::new(racing);
    play.replay(&replay, &mut session);
    let mut said = play.said();
    for _ in 0..100 {
        if !play.replaying() {
            break;
        }
        let _ = play.frame(&mut session, VIEW);
        said.extend(play.said());
    }
    assert!(!play.replaying(), "the replay ended");
    assert!(
        said.iter()
            .any(|line| line.starts_with("replay: ok (2 frames, 4 checks)")),
        "{said:?}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// A press shorter than a frame is seen by the next frame and released
/// after it.
#[test]
fn a_press_lasts_a_frame_however_quick() {
    let dir = scratch("quick");
    let mut session = open(&dir);
    let mut play = Play::new(still);
    shown(&mut play, &mut session);
    play.button(0, true);
    play.button(0, false);
    play.key(&mut session, "a", true);
    play.key(&mut session, "a", false);
    let pressed = shown(&mut play, &mut session);
    session.field(pressed.picture).unwrap();
    let green = f32::from_bits(
        session
            .runtime()
            .host()
            .element(pressed.picture, 0)
            .unwrap()[1],
    );
    assert_eq!(green, 1.0, "the frame after a quick tap saw the key");
    let after = play.context(VIEW).input;
    assert!(
        !after.pointer_down && !after.key(65),
        "and the next one sees it let go"
    );
    // A press held across frames is released when let go.
    play.button(0, true);
    shown(&mut play, &mut session);
    play.button(0, false);
    assert!(!play.context(VIEW).input.pointer_down);
}

#[test]
fn keys_whose_release_went_elsewhere_are_let_go() {
    let dir = scratch("released");
    let mut session = open(&dir);
    let mut play = Play::new(still);
    shown(&mut play, &mut session);
    // Shift and Command pressed here, then the focus gone with their
    // releases: the window let go of every key.
    play.key(&mut session, "Shift", true);
    play.key(&mut session, "Super", true);
    play.key(&mut session, "a", true);
    shown(&mut play, &mut session);
    play.release_keys();
    let input = play.context(VIEW).input;
    assert!(!input.key(16) && !input.key(91) && !input.key(65));
    // The system saying Command is no longer held lets it go too.
    play.key(&mut session, "Super", true);
    play.key(&mut session, "Shift", true);
    shown(&mut play, &mut session);
    play.modifiers(true, false, false, false);
    let input = play.context(VIEW).input;
    assert!(input.key(16) && !input.key(91));
}

/// A placed graph's node id carries its place (`fx.gray`), so every
/// replay step naming a port takes it after the last dot.
#[test]
fn a_placed_nodes_port_is_what_follows_the_last_dot() {
    use entelechy_session::FieldTarget;
    use entelechy_session::replay::{Step, parse};
    let text = "scene scene.esn\nframe 0.0\nreset fx.gray.result\nexpect count fx.gray.result = 4\nexpect fx.gray.result[0].size = 1\n";
    let replay = parse(text, Path::new(".")).unwrap();
    let named: Vec<(String, String)> = replay
        .steps
        .iter()
        .filter_map(|step| match step {
            Step::ResetPort { node, port }
            | Step::ExpectCount {
                target: FieldTarget::Port { node, port },
                ..
            } => Some((node.clone(), port.clone())),
            Step::ExpectElement {
                target: FieldTarget::Port { node, port },
                ..
            } => Some((node.clone(), port.clone())),
            _ => None,
        })
        .collect();
    let placed = ("fx.gray".to_owned(), "result".to_owned());
    assert_eq!(named, vec![placed.clone(), placed.clone(), placed]);
    // A name with no port is refused where a port is needed.
    assert!(parse("scene scene.esn\nreset gray\n", Path::new(".")).is_err());
}

/// The text a device types (a key's, or an input method's commit) reaches
/// `typed()` on the next frame and that frame alone; control characters
/// and the private codes some systems give arrows are keys, not text.
#[test]
fn text_typed_reaches_the_next_frame_alone() {
    let dir = scratch("typed");
    std::fs::write(
        dir.join("k.ent"),
        "kernel t.chars@1 { requires { field.write; input.read; } output result: Rows<Int>; compute { return typed(element()); } }
kernel t.blank@1 { requires { field.write; } output result: Image; compute { return vec4(0.0, 0.0, 0.0, 1.0); } }
",
    )
    .unwrap();
    std::fs::write(
        dir.join("scene.esn"),
        "use \"k.ent\";\nnode blank: t.blank@1 { domain = vec2(1, 1); }\nnode chars: t.chars@1 { domain = 3; }\noutput view <- blank.result;\noutput chars <- chars.result;\n",
    )
    .unwrap();
    let mut session = open(&dir);
    let mut play = Play::new(still);
    let read = |session: &mut Session| -> Vec<u32> {
        let handle = session.output(Some("chars")).unwrap();
        session.field(handle).unwrap().values().to_vec()
    };
    play.typed("a\r\t\u{8}\u{F700}");
    play.typed("你");
    shown(&mut play, &mut session);
    assert_eq!(read(&mut session), [97, 20320, 0]);
    shown(&mut play, &mut session);
    assert_eq!(read(&mut session), [0, 0, 0]);
    let _ = std::fs::remove_dir_all(&dir);
}

// The host's clock for the pause test: what it reads is set by the test,
// in thousandths of a second.
thread_local! {
    static NOW: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

fn set_now(seconds: f64) {
    NOW.with(|c| c.set((seconds * 1000.0).round() as u64));
}

fn now() -> f64 {
    NOW.with(|c| c.get()) as f64 / 1000.0
}

/// F8 holds the scene's time still and lets it run on from there; F9
/// and F7 step it a frame on and back, never before the start, pausing
/// first; those keys are the Player's, not the scene's; frames go on while
/// it is held.
#[test]
fn f8_holds_the_time_and_f9_and_f7_step_it() {
    let dir = scratch("pause");
    let mut session = open(&dir);
    set_now(10.0);
    let mut play = Play::new(now);
    set_now(12.5);
    assert!((play.time() - 2.5).abs() < 1e-9);

    play.key(&mut session, "F8", true);
    play.key(&mut session, "F8", false);
    assert!(play.paused());
    set_now(20.0);
    assert!((play.time() - 2.5).abs() < 1e-9, "the time is held");
    shown(&mut play, &mut session);
    shown(&mut play, &mut session);
    assert!(
        (play.context(VIEW).time - 2.5).abs() < 1e-9,
        "frames go on under the held time"
    );

    play.key(&mut session, "F9", true);
    assert!((play.time() - (2.5 + STEP)).abs() < 1e-9);
    play.key(&mut session, "F7", true);
    play.key(&mut session, "F7", true);
    assert!((play.time() - (2.5 - STEP)).abs() < 1e-9);

    play.key(&mut session, "F8", true);
    assert!(!play.paused());
    set_now(21.0);
    assert!(
        (play.time() - (2.5 - STEP + 1.0)).abs() < 1e-9,
        "it runs on from where it was held"
    );

    // A step from running pauses there first; a step back stops at 0.
    play.step(1);
    assert!(play.paused());
    play.step(-1_000_000);
    assert_eq!(play.time(), 0.0);
    let _ = std::fs::remove_dir_all(&dir);
}

/// A locked pointer moved by deltas turns past the picture's edges without
/// clamping (even after frames land), while `pointer` returns to clamped
/// coordinates and `release_all` lets go of buttons as well as keys.
#[test]
fn a_locked_pointer_moves_past_the_edges_and_release_all_lets_buttons_go() {
    let dir = scratch("locked_pointer");
    let mut session = open(&dir);
    let mut play = Play::new(still);
    shown(&mut play, &mut session);
    play.landed(
        Some(entelechy_stage::Placement {
            x: 0,
            y: 0,
            width: 8,
            height: 8,
        }),
        (4, 4),
    );
    play.pointer(4.0, 4.0);
    assert_eq!(play.context(VIEW).input.pointer, [2.0, 2.0]);
    play.move_pointer(20.0, -12.0);
    assert_eq!(play.context(VIEW).input.pointer, [12.0, -4.0]);
    // Presenting the next frame keeps the unbounded coordinates intact.
    play.landed(None, (4, 4));
    assert_eq!(play.context(VIEW).input.pointer, [12.0, -4.0]);
    // A positioned cursor clamps again.
    play.pointer(100.0, -10.0);
    assert_eq!(play.context(VIEW).input.pointer, [3.0, 0.0]);

    play.key(&mut session, "w", true);
    play.button(0, true);
    play.button(1, true);
    shown(&mut play, &mut session);
    play.release_all();
    let input = play.context(VIEW).input;
    assert!(!input.key(87) && !input.pointer_down && !input.pointer_right);
    let _ = std::fs::remove_dir_all(&dir);
}

/// A scene without `time.read`, sound or changing state settles to a `0 Hz`
/// resting snapshot after confirming its first frame, wakes on any input,
/// and a `time.read` scene rests only while paused.
#[test]
fn settled_scenes_rest_at_zero_hz_and_wake_on_input_or_clock() {
    let dir = std::env::temp_dir().join(format!("entelechy-play-rest-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(
        dir.join("scene.esn"),
        "\
kernel r.still@1 {
    requires { field.write; input.read; }
    output result: Image;
    compute {
        let p = pointer();
        return vec4(p.x / 8.0, p.y / 4.0, 0.25, 1.0);
    }
}
node pic: r.still@1 { domain = vec2(4, 2); }
output view <- pic.result;
",
    )
    .unwrap();
    let mut session = open(&dir);
    let mut play = Play::new(racing);

    // Frame 1 executes `pic` -> not resting yet.
    let f1 = shown(&mut play, &mut session);
    assert!(!f1.report.executed.is_empty());
    assert!(!play.resting());

    // Frame 2 confirms Frame 1 and executes 0 nodes -> settles to 0 Hz!
    let f2 = shown(&mut play, &mut session);
    assert!(f2.report.executed.is_empty());
    assert!(play.resting());

    // Moving the pointer wakes it immediately.
    play.pointer(3.0, 1.0);
    assert!(!play.resting());

    // A scene with `time.read` stays awake while playing, and rests once paused.
    std::fs::write(
        dir.join("scene.esn"),
        "\
kernel r.clocked@1 {
    requires { field.write; time.read; }
    output result: Image;
    compute { return vec4(sin(time()) * 0.5 + 0.5, 0.0, 0.0, 1.0); }
}
node pic: r.clocked@1 { domain = vec2(4, 2); }
output view <- pic.result;
",
    )
    .unwrap();
    session.sync();
    shown(&mut play, &mut session);
    shown(&mut play, &mut session);
    assert!(!play.resting(), "time.read keeps live frames running");

    play.pause(true);
    shown(&mut play, &mut session);
    shown(&mut play, &mut session);
    assert!(
        play.resting(),
        "pausing holds time still and lets the frame rest"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

/// Pausing truly freezes stateful `<~` scenes (stopping ticks and state
/// mutations), `step(1)` advances by exactly one tick and freezes again, and
/// `pause(false)` resumes live ticks cleanly.
#[test]
fn pause_freezes_stateful_ticks_and_step_advances_one_tick() {
    let dir = scratch("pause_stateful");
    let mut session = open(&dir);
    set_now(1.0);
    let mut play = Play::new(now);

    // Frame 1 & Frame 2 advance stateful `count` (`<~`).
    shown(&mut play, &mut session);
    shown(&mut play, &mut session);
    assert_eq!(session.eval_frames(), 2);

    // Pause: subsequent frames MUST NOT evaluate or advance `eval_frames`.
    play.pause(true);
    set_now(5.0);
    let f_frozen1 = shown(&mut play, &mut session);
    let f_frozen2 = shown(&mut play, &mut session);
    assert_eq!(session.eval_frames(), 2, "paused frames must not tick");
    assert!(f_frozen1.report.executed.is_empty());
    assert!(f_frozen2.report.committed.is_empty());
    assert!(play.resting(), "paused stateful scene rests at 0 Hz");

    // Single-step advances by exactly 1 tick, then freezes again.
    play.step(1);
    let f_step = shown(&mut play, &mut session);
    assert_eq!(
        session.eval_frames(),
        3,
        "step(1) advances exactly one tick"
    );
    assert!(!f_step.report.committed.is_empty());
    let f_after = shown(&mut play, &mut session);
    assert_eq!(
        session.eval_frames(),
        3,
        "freezes immediately after single step"
    );
    assert!(f_after.report.executed.is_empty());

    // Resuming runs live ticks again.
    play.pause(false);
    shown(&mut play, &mut session);
    assert_eq!(session.eval_frames(), 4);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn seek_moves_paused_and_running_clock() {
    let dir = scratch("seek_clock");
    let mut session = open(&dir);
    set_now(1.0);
    let mut play = Play::new(now);

    shown(&mut play, &mut session);
    play.pause(true);
    play.seek(4.25);
    assert!(play.paused());
    assert!((play.time() - 4.25).abs() < 1e-9);
    let stepped = shown(&mut play, &mut session);
    assert!(!stepped.report.executed.is_empty());

    // Negative seek clamps cleanly at zero.
    play.seek(-2.0);
    assert_eq!(play.time(), 0.0);

    // Seeking while running rebases the live clock without pausing.
    play.pause(false);
    set_now(10.0);
    play.seek(7.5);
    assert!(!play.paused());
    assert!((play.time() - 7.5).abs() < 1e-9);
    set_now(11.0);
    assert!((play.time() - 8.5).abs() < 1e-9);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn paused_play_stays_idle_until_override_or_seek() {
    let dir = scratch("paused_reactive");
    let mut session = open(&dir);
    set_now(1.0);
    let mut play = Play::new(now);

    shown(&mut play, &mut session);
    play.pause(true);
    let idle1 = shown(&mut play, &mut session);
    assert!(
        idle1.report.executed.is_empty(),
        "paused idle must execute 0 nodes"
    );

    // Transient port override bumps override_epoch -> triggers exactly 1 reactive evaluation!
    let zero_id = entelechy_graph::NodeId("zero".into());
    session
        .override_port_values(&zero_id, "result", &[0.5])
        .expect("override");
    let react = shown(&mut play, &mut session);
    assert!(
        !react.report.executed.is_empty(),
        "override must trigger 1 reactive eval"
    );
    let idle2 = shown(&mut play, &mut session);
    assert!(
        idle2.report.executed.is_empty(),
        "returns to 0-eval idle immediately"
    );

    session.clear_port_override(&zero_id, "result");
    let restored = shown(&mut play, &mut session);
    assert!(
        !restored.report.executed.is_empty(),
        "clearing override triggers 1 reactive eval"
    );

    let _ = std::fs::remove_dir_all(&dir);
}
