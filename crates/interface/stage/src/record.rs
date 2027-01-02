//! Live declarative `.replay` recorder for [`crate::Play`].
//!
//! Captures live window, pointer, mouse/gamepad button, stick, wheel, keyboard,
//! UTF-8 text typing, state reset, and explicit pixel assertion (`expect`)
//! events into a canonical, zero-new-syntax `.replay` document that parses and
//! executes deterministically through `entelechy replay` and `entelechy-player`.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::{Component, Path, PathBuf};

use entelechy_abi::{Context, InputState, Value};
use entelechy_kernel::pad;

/// Summary returned after saving a recorded `.replay` file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RecordSummary {
    /// Destination path written on disk.
    pub path: PathBuf,
    /// Total frames recorded.
    pub frames: usize,
    /// Total `expect` assertions recorded.
    pub checks: usize,
}

/// Non-left mouse and gamepad button codes tracked in `.replay` scripts.
const EXTRA_BUTTONS: &[(i32, &str)] = &[
    (1, "right"),
    (2, "middle"),
    (pad::SOUTH, "south"),
    (pad::EAST, "east"),
    (pad::WEST, "west"),
    (pad::NORTH, "north"),
    (pad::LEFT_SHOULDER, "l1"),
    (pad::RIGHT_SHOULDER, "r1"),
    (pad::LEFT_THUMB, "l3"),
    (pad::RIGHT_THUMB, "r3"),
    (pad::START, "start"),
    (pad::SELECT, "select"),
];

const STICK_NAMES: [&str; 3] = ["left", "right", "triggers"];

/// Stateful delta recorder emitting minimal canonical `.replay` lines.
pub struct Recorder {
    scene_path: PathBuf,
    output_path: PathBuf,
    header_params: Vec<(String, String)>,
    lines: Vec<String>,
    frames: usize,
    checks: usize,
    last_window: Option<([f32; 2], f32)>,
    last_pointer: Option<([f32; 2], bool)>,
    last_buttons: u32,
    last_sticks: [[f32; 2]; 3],
    last_pads: u32,
    last_keys: [u32; 8],
    last_time: Option<f64>,
    pending_reset: bool,
}

impl Recorder {
    /// Starts a new recording targeting `output_path` against `scene_path`.
    pub fn start(
        scene_path: PathBuf,
        output_path: PathBuf,
        params: &BTreeMap<String, Value>,
    ) -> Self {
        let mut header_params = Vec::new();
        for (name, val) in params {
            if let Some(lit) = format_value_literal(val) {
                header_params.push((name.clone(), lit));
            }
        }
        Self {
            scene_path,
            output_path,
            header_params,
            lines: Vec::new(),
            frames: 0,
            checks: 0,
            last_window: None,
            last_pointer: None,
            last_buttons: 0,
            last_sticks: [[0.0; 2]; 3],
            last_pads: 0,
            last_keys: [0; 8],
            last_time: None,
            pending_reset: false,
        }
    }

    /// Output path where this recording will be saved.
    pub fn output_path(&self) -> &Path {
        &self.output_path
    }

    /// Number of recorded frames so far.
    pub fn frames(&self) -> usize {
        self.frames
    }

    /// Number of recorded `expect` checks so far.
    pub fn checks(&self) -> usize {
        self.checks
    }

    /// Records a state reset (`F5`) prior to the next frame.
    pub fn record_reset(&mut self) {
        self.pending_reset = true;
    }

    /// Records one evaluated frame from `context`, emitting minimal input deltas.
    pub fn record_frame(&mut self, context: &Context) {
        let mut changed = false;

        if self.pending_reset {
            self.lines.push("reset".to_owned());
            self.pending_reset = false;
            changed = true;
        }

        // Window dimensions and DPI scale.
        let win = (context.window, context.scale);
        if self.last_window != Some(win) && context.window[0] > 0.0 && context.window[1] > 0.0 {
            let w = fmt_num(context.window[0]);
            let h = fmt_num(context.window[1]);
            if (context.scale - 1.0).abs() > 1e-4 {
                self.lines
                    .push(format!("window {w} {h} {}", fmt_num(context.scale)));
            } else {
                self.lines.push(format!("window {w} {h}"));
            }
            self.last_window = Some(win);
            changed = true;
        }

        let input = &context.input;

        // Pointer position & primary button (`pointer x y [down]`).
        let ptr_state = (input.pointer, input.pointer_down);
        if self.last_pointer != Some(ptr_state) {
            let px = fmt_num(input.pointer[0]);
            let py = fmt_num(input.pointer[1]);
            if input.pointer_down {
                self.lines.push(format!("pointer {px} {py} down"));
            } else {
                self.lines.push(format!("pointer {px} {py}"));
            }
            self.last_pointer = Some(ptr_state);
            changed = true;
        }

        // Secondary mouse buttons and gamepad buttons.
        let bits = input.button_bits();
        if bits != self.last_buttons {
            for &(code, name) in EXTRA_BUTTONS {
                let now_down = input.button(code);
                let was_down = ((self.last_buttons >> code) & 1) != 0;
                if now_down != was_down {
                    let state = if now_down { "down" } else { "up" };
                    self.lines.push(format!("button {name} {state}"));
                    changed = true;
                }
            }
            self.last_buttons = bits;
        }

        // Gamepad count & analog sticks.
        if input.pads != self.last_pads {
            self.lines.push(format!("pads {}", input.pads));
            self.last_pads = input.pads;
            changed = true;
        }
        for (i, &name) in STICK_NAMES.iter().enumerate() {
            if input.sticks[i] != self.last_sticks[i] {
                self.lines.push(format!(
                    "stick {name} {} {}",
                    fmt_num(input.sticks[i][0]),
                    fmt_num(input.sticks[i][1])
                ));
                self.last_sticks[i] = input.sticks[i];
                changed = true;
            }
        }

        // One-shot scroll wheel impulse.
        if input.wheel[0] != 0.0 || input.wheel[1] != 0.0 {
            self.lines.push(format!(
                "wheel {} {}",
                fmt_num(input.wheel[0]),
                fmt_num(input.wheel[1])
            ));
            changed = true;
        }

        // Keyboard state transitions (`0..256`).
        let key_words = input.key_words();
        if key_words != self.last_keys {
            for (word_idx, (&cur, &prev)) in key_words.iter().zip(self.last_keys.iter()).enumerate()
            {
                let diff = cur ^ prev;
                if diff == 0 {
                    continue;
                }
                for bit in 0..32usize {
                    if ((diff >> bit) & 1) != 0 {
                        let code = (word_idx * 32 + bit) as i32;
                        let state = if input.key(code) { "down" } else { "up" };
                        self.lines.push(format!("key {code} {state}"));
                        changed = true;
                    }
                }
            }
            self.last_keys = key_words;
        }

        // One-shot UTF-8 typed text.
        if let Some(text) = decode_typed(input) {
            self.lines
                .push(format!("type \"{}\"", escape_replay_text(&text)));
            changed = true;
        }

        // Skip duplicate identical frames at identical timestamps when nothing changed.
        let t = context.time.max(0.0);
        if self.frames > 0 && !changed && self.last_time.is_some_and(|prev| (t - prev).abs() < 1e-6)
        {
            return;
        }

        self.lines.push(format!("frame {:.4}", t));
        self.last_time = Some(t);
        self.frames += 1;
    }

    /// Appends a pixel color assertion right after the most recent frame.
    pub fn record_expect_pixel(&mut self, x: u32, y: u32, rgb: [f32; 3], tolerance: f32) {
        self.lines.push(format!(
            "expect {x} {y} = {:.4} {:.4} {:.4} {:.3}",
            rgb[0].clamp(0.0, 1.0),
            rgb[1].clamp(0.0, 1.0),
            rgb[2].clamp(0.0, 1.0),
            tolerance
        ));
        self.checks += 1;
    }

    /// Renders the complete declarative `.replay` script text.
    pub fn render(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(out, "# Recorded live in Entelechy Player");
        let rel = relative_scene_path(&self.output_path, &self.scene_path);
        let _ = writeln!(out, "scene {rel}");
        for (name, lit) in &self.header_params {
            let _ = writeln!(out, "param {name} {lit}");
        }
        if !self.lines.is_empty() {
            out.push('\n');
            for line in &self.lines {
                out.push_str(line);
                out.push('\n');
            }
        }
        out
    }

    /// Consumes the recorder and returns its metadata summary plus the rendered
    /// `.replay` script text (writing bytes belongs to the caller's [`Session`]).
    pub fn finish(self) -> (RecordSummary, String) {
        let text = self.render();
        let summary = RecordSummary {
            path: self.output_path,
            frames: self.frames,
            checks: self.checks,
        };
        (summary, text)
    }
}

/// Picks a non-clobbering default `.replay` output path next to `scene_path`
/// (preferring `<scene_dir>/tests/recorded.replay` when `tests/` exists),
/// querying path state solely through `is_dir` and `exists` (e.g. `Session`'s
/// store) so recording stays hardware- and filesystem-independent.
pub fn default_replay_path_with(
    scene_path: &Path,
    is_dir: impl Fn(&Path) -> bool,
    exists: impl Fn(&Path) -> bool,
) -> PathBuf {
    let scene_dir = scene_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let tests_dir = scene_dir.join("tests");
    let target_dir = if is_dir(&tests_dir) {
        tests_dir
    } else {
        scene_dir.to_path_buf()
    };
    let first = target_dir.join("recorded.replay");
    if !exists(&first) {
        return first;
    }
    for n in 2..=9999 {
        let candidate = target_dir.join(format!("recorded_{n}.replay"));
        if !exists(&candidate) {
            return candidate;
        }
    }
    first
}

/// Computes a clean `/`-separated relative path from `replay_path`'s parent
/// directory to `scene_path`.
pub fn relative_scene_path(replay_path: &Path, scene_path: &Path) -> String {
    let base_raw = replay_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let base = normalize_abs(base_raw);
    let target = normalize_abs(scene_path);

    let base_parts: Vec<Component<'_>> = base.components().collect();
    let target_parts: Vec<Component<'_>> = target.components().collect();

    let mut common = 0usize;
    while common < base_parts.len()
        && common < target_parts.len()
        && base_parts[common] == target_parts[common]
    {
        common += 1;
    }
    if common == 0 {
        return target.to_string_lossy().replace('\\', "/");
    }

    let mut rel = Vec::new();
    for _ in common..base_parts.len() {
        rel.push("..".to_owned());
    }
    for comp in &target_parts[common..] {
        rel.push(comp.as_os_str().to_string_lossy().into_owned());
    }
    if rel.is_empty() {
        scene_path.file_name().map_or_else(
            || "scene.esn".to_owned(),
            |n| n.to_string_lossy().into_owned(),
        )
    } else {
        rel.join("/")
    }
}

fn normalize_abs(path: &Path) -> PathBuf {
    let joined = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .map(|cwd| cwd.join(path))
            .unwrap_or_else(|_| path.to_path_buf())
    };
    let mut out = PathBuf::new();
    for comp in joined.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other),
        }
    }
    out
}

fn decode_typed(input: &InputState) -> Option<String> {
    let words = input.typed_words();
    let mut text = String::new();
    for &cp in &words {
        if cp == 0 {
            break;
        }
        if let Some(ch) = char::from_u32(cp) {
            text.push(ch);
        }
    }
    (!text.is_empty()).then_some(text)
}

fn escape_replay_text(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\t' => out.push_str("\\t"),
            // Strip CR and other control characters so recorded `type "..."`
            // directives never split lines or emit unparseable bytes.
            '\r' => {}
            other if other.is_control() => {}
            other => out.push(other),
        }
    }
    out
}

fn fmt_num(v: f32) -> String {
    if !v.is_finite() {
        return "0".to_owned();
    }
    let rounded = v.round();
    if (v - rounded).abs() < 1e-4 && rounded.abs() < 1e7 {
        format!("{}", rounded as i64)
    } else {
        let s = format!("{v:.3}");
        let trimmed = s.trim_end_matches('0').trim_end_matches('.');
        if trimmed == "-0" || trimmed.is_empty() {
            "0".to_owned()
        } else {
            trimmed.to_owned()
        }
    }
}

fn format_value_literal(value: &Value) -> Option<String> {
    Some(match value {
        Value::Float(f) => format_f32_lit(*f),
        Value::Double(d) => format!("{d}d"),
        Value::Int(i) => i.to_string(),
        Value::Long(l) => format!("{l}l"),
        Value::Bool(b) => b.to_string(),
        Value::Vec2(v) => format!("vec2({}, {})", format_f32_lit(v[0]), format_f32_lit(v[1])),
        Value::Vec3(v) => format!(
            "vec3({}, {}, {})",
            format_f32_lit(v[0]),
            format_f32_lit(v[1]),
            format_f32_lit(v[2])
        ),
        Value::Vec4(v) => format!(
            "vec4({}, {}, {}, {})",
            format_f32_lit(v[0]),
            format_f32_lit(v[1]),
            format_f32_lit(v[2]),
            format_f32_lit(v[3])
        ),
        Value::IVec2(v) => format!("ivec2({}, {})", v[0], v[1]),
        Value::IVec3(v) => format!("ivec3({}, {}, {})", v[0], v[1], v[2]),
        _ => return None,
    })
}

fn format_f32_lit(f: f32) -> String {
    if !f.is_finite() {
        return "0.0".to_owned();
    }
    let s = format!("{f}");
    if s.contains('.') || s.contains('e') || s.contains('E') {
        s
    } else {
        format!("{s}.0")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn relative_scene_path_handles_nested_and_sibling_layouts() {
        assert_eq!(
            relative_scene_path(
                Path::new("/a/b/tests/rec.replay"),
                Path::new("/a/b/scene.esn")
            ),
            "../scene.esn"
        );
        assert_eq!(
            relative_scene_path(Path::new("/a/b/rec.replay"), Path::new("/a/b/scene.esn")),
            "scene.esn"
        );
        assert_eq!(
            relative_scene_path(
                Path::new("/a/x/y/rec.replay"),
                Path::new("/a/b/c/scene.esn")
            ),
            "../../b/c/scene.esn"
        );
    }

    #[test]
    fn default_replay_path_and_escape_handle_virtual_stores_and_control_chars() {
        let p = default_replay_path_with(
            Path::new("/proj/scene.esn"),
            |d| d == Path::new("/proj/tests"),
            |f| f == Path::new("/proj/tests/recorded.replay"),
        );
        assert_eq!(p, PathBuf::from("/proj/tests/recorded_2.replay"));

        let escaped = escape_replay_text("a\r\nb\tc\"\\🎨\x1b\x07中");
        assert_eq!(escaped, "a\\nb\\tc\\\"\\\\🎨中");
        assert!(!escaped.contains('\r'));
        assert!(!escaped.contains('\x1b'));
    }

    #[cfg(feature = "documents")]
    #[test]
    fn recorded_live_session_round_trips_and_passes_replay_runner() {
        use crate::{Play, View};
        use entelechy_session::{Session, replay};
        static TICK: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        fn fake_clock() -> f64 {
            f64::from_bits(TICK.load(std::sync::atomic::Ordering::Relaxed))
        }
        let set_time = |t: f64| {
            TICK.store(t.to_bits(), std::sync::atomic::Ordering::Relaxed);
        };

        let tmp = std::env::temp_dir().join(format!(
            "entelechy_stage_record_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(tmp.join("tests")).unwrap();
        let scene_path = tmp.join("scene.esn");
        let replay_path = tmp.join("tests/live.replay");
        std::fs::write(
            &scene_path,
            r#"
node paint: kernel {
    requires { input.read; field.write; }
    output result: Image;
    domain = vec2(32, 32);
    compute {
        let p = pointer();
        let hit = pointer_down() && abs(coord().x - p.x) < 3.0 && abs(coord().y - p.y) < 3.0;
        let k = if key(65) { 0.5 } else { 0.0 };
        let t = if typed(0) == 104 { 0.25 } else { 0.0 };
        return vec4(if hit { 1.0 } else { 0.0 }, k, t, 1.0);
    }
}
output result <- paint.result;
"#,
        )
        .unwrap();

        set_time(0.0);
        let mut session = Session::open(&scene_path, None, 1 << 20);
        let mut play = Play::new(fake_clock);
        let view = View {
            window: [32.0, 32.0],
            scale: 1.0,
            rate: 0.0,
            queued: 0,
        };
        // Prime initial frame so placement maps 1:1.
        let _ = play.frame(&mut session, view);
        play.landed(
            Some(crate::Placement {
                x: 0,
                y: 0,
                width: 32,
                height: 32,
            }),
            (32, 32),
        );

        play.start_recording(&mut session, replay_path.clone())
            .unwrap();

        // Frame 0: idle baseline
        set_time(0.0);
        let _ = play.frame(&mut session, view);
        play.record_expect(&mut session).unwrap();

        // Frame 1: pointer down at (10, 12) + key 'A' + typed "hi"
        set_time(0.05);
        play.pointer(10.0, 12.0);
        play.button(0, true);
        play.key(&mut session, "a", true);
        play.typed("hi \"ok\"");
        let _ = play.frame(&mut session, view);
        play.record_expect(&mut session).unwrap();

        // Frame 2: release pointer & key
        set_time(0.10);
        play.button(0, false);
        play.key(&mut session, "a", false);
        let _ = play.frame(&mut session, view);
        play.record_expect(&mut session).unwrap();

        let summary = play.stop_recording(&session).unwrap().unwrap();
        assert_eq!(summary.frames, 3);
        assert_eq!(summary.checks, 3);

        let text = std::fs::read_to_string(&replay_path).unwrap();
        assert!(text.contains("scene ../scene.esn"), "{text}");
        assert!(text.contains("pointer 10 12 down"), "{text}");
        assert!(text.contains("key 65 down"), "{text}");
        assert!(text.contains("type \"hi \\\"ok\\\"\""), "{text}");

        // Parse & run the recorded replay through the real replay engine!
        let parsed = replay::parse(&text, replay_path.parent().unwrap()).unwrap();
        let runtime =
            entelechy_kernel::Runtime::with_backend(1 << 20, Box::new(entelechy_cpu::CpuBackend));
        let outcome = replay::run(&parsed, runtime).unwrap();
        assert!(
            outcome.failures.is_empty(),
            "replay failures: {:?}",
            outcome.failures
        );
        assert_eq!(outcome.checks, 3);

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
