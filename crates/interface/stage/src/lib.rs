//! The Player's frame, device-free. Every interface that plays a scene
//! hands its keys, pointer, wheel and pads here, asks for a frame, and
//! shows the picture and plays the sound it names. This module owns the
//! meaning of F5, Tab and F10, of F7, F8 and F9 (the scene's clock held
//! still and stepped a frame at a time), the pad
//! mapping, the picture and sound choice, replay driving and the
//! frame-data line.

#![warn(missing_docs)]

pub mod attention;
pub mod hud;
pub mod pad;

use entelechy_graph::{NodeId, Report};
use entelechy_ir::{Shape, Type};
use entelechy_kernel::{Context, Handle, InputState};

/// Visual classification of a graph node's primary previewable output port.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PreviewKind {
    /// 2D RGBA pixel image (`Image` / `Grid<Vec4>`).
    Image,
    /// 2D non-pixel grid (e.g. `Grid<Float>` heightmap, depth, or mask).
    Grid,
    /// 3D voxel/SDF volume (`Volume<T>`).
    Volume,
    /// 1D buffer (`Line<T>`).
    Line,
    /// Unknown or unresolved kernel output.
    Other,
}

impl PreviewKind {
    /// Short lowercase badge shown beside a node in the Inspector `DEBUG` picker.
    pub fn tag(self) -> &'static str {
        match self {
            Self::Image => "img",
            Self::Grid => "2d",
            Self::Volume => "3d",
            Self::Line => "1d",
            Self::Other => "",
        }
    }
}

/// Resolves the best output port name and [`PreviewKind`] for previewing `node`
/// inside `session`, preferring any 2D `Image` output port over a hardcoded
/// `"result"` fallback.
pub fn preview_port_and_kind(session: &Session, node: &NodeId) -> (String, PreviewKind) {
    let Some(graph) = session.graph() else {
        return ("result".to_owned(), PreviewKind::Other);
    };
    let Some(n) = graph.nodes.iter().find(|n| &n.id == node) else {
        return ("result".to_owned(), PreviewKind::Other);
    };
    let Some(kv) = session.runtime().kernel(&n.kernel) else {
        if let Some(handle) = session.cached(node, "result")
            && let (Ok(domain), Ok(schema)) = (
                session.runtime().host().domain(handle),
                session.runtime().host().schema(handle),
            )
        {
            let kind = match domain.shape() {
                Shape::Grid if schema.is_pixel() => PreviewKind::Image,
                Shape::Grid => PreviewKind::Grid,
                Shape::Volume => PreviewKind::Volume,
                Shape::Rows => PreviewKind::Line,
            };
            return ("result".to_owned(), kind);
        }
        return ("result".to_owned(), PreviewKind::Other);
    };
    let ports = &kv.manifest().outputs;
    if let Some(p) = ports
        .iter()
        .find(|p| p.shape() == Shape::Grid && p.element() == Type::Vec4)
    {
        return (p.name.clone(), PreviewKind::Image);
    }
    if let Some(p) = ports.iter().find(|p| p.shape() == Shape::Grid) {
        return (p.name.clone(), PreviewKind::Grid);
    }
    if let Some(p) = ports.iter().find(|p| p.shape() == Shape::Volume) {
        return (p.name.clone(), PreviewKind::Volume);
    }
    if let Some(p) = ports.iter().find(|p| p.shape() == Shape::Rows) {
        return (p.name.clone(), PreviewKind::Line);
    }
    if let Some(p) = ports.first() {
        return (p.name.clone(), PreviewKind::Other);
    }
    ("result".to_owned(), PreviewKind::Other)
}

pub use entelechy_rules::placement::{
    BackdropTransform, MAX_BACKDROP_ZOOM, MIN_BACKDROP_ZOOM, PlacedRect, Placement,
    place_in_viewport, placement, zoom_for_native_1_to_1,
};
pub use pad::{Pad, PadAxis, PadButton};

use entelechy_session::Session;
#[cfg(feature = "documents")]
use entelechy_session::replay::{Replay, Replayer};

/// Deduplicates a run of failures: the first frame of a failure is
/// reported, repeats that differ only in numbers are quiet, and the
/// first working frame after them is reported.
#[derive(Default)]
pub struct Reporting {
    shape: String,
}

impl Reporting {
    /// Whether this failure is new: its shape differs from the current.
    pub fn failed(&mut self, message: &str) -> bool {
        let shape = failure_shape(message);
        if self.shape == shape {
            return false;
        }
        self.shape = shape;
        true
    }

    /// Whether a working frame ends a run of failures.
    pub fn worked(&mut self) -> bool {
        let was_failing = !self.shape.is_empty();
        self.shape.clear();
        was_failing
    }
}

/// A failure's message with each number replaced by `#`.
fn failure_shape(message: &str) -> String {
    let mut shape = String::with_capacity(message.len());
    let mut inside = false;
    for character in message.chars() {
        let digit =
            character.is_ascii_digit() || (inside && (character == '.' || character == ','));
        if digit {
            if !inside {
                shape.push('#');
                inside = true;
            }
        } else {
            inside = false;
            shape.push(character);
        }
    }
    shape
}

/// Maps a window position to output pixel coordinates without clamping to
/// the output's edges, for a locked pointer that turns without bound.
pub fn to_output_unbounded(
    placement: &Placement,
    window_x: f32,
    window_y: f32,
    width: u32,
    height: u32,
) -> [f32; 2] {
    if placement.width == 0 || placement.height == 0 {
        return [window_x, window_y];
    }
    [
        (window_x - placement.x as f32) * width as f32 / placement.width as f32,
        (window_y - placement.y as f32) * height as f32 / placement.height as f32,
    ]
}

/// Maps a window position through a signed [`PlacedRect`] (supporting Backdrop
/// pan/zoom) to unbounded output pixel coordinates.
pub fn to_output_rect_unbounded(
    rect: PlacedRect,
    window_x: f32,
    window_y: f32,
    width: u32,
    height: u32,
) -> [f32; 2] {
    if rect.width <= 0.0 || rect.height <= 0.0 {
        return [window_x, window_y];
    }
    [
        (window_x - rect.x) * width as f32 / rect.width,
        (window_y - rect.y) * height as f32 / rect.height,
    ]
}

/// Maps a window position through a signed [`PlacedRect`] to clamped output
/// pixel coordinates.
pub fn to_output_rect(
    rect: PlacedRect,
    window_x: f32,
    window_y: f32,
    width: u32,
    height: u32,
) -> [f32; 2] {
    if rect.width <= 0.0 || rect.height <= 0.0 {
        return [0.0, 0.0];
    }
    let [x, y] = to_output_rect_unbounded(rect, window_x, window_y, width, height);
    [
        x.clamp(0.0, width.saturating_sub(1) as f32),
        y.clamp(0.0, height.saturating_sub(1) as f32),
    ]
}

/// Maps a window position to output pixel coordinates; positions in the
/// letterbox clamp to the nearest edge.
pub fn to_output(
    placement: &Placement,
    window_x: f32,
    window_y: f32,
    width: u32,
    height: u32,
) -> [f32; 2] {
    if placement.width == 0 || placement.height == 0 {
        return [0.0, 0.0];
    }
    let [x, y] = to_output_unbounded(placement, window_x, window_y, width, height);
    [
        x.clamp(0.0, width.saturating_sub(1) as f32),
        y.clamp(0.0, height.saturating_sub(1) as f32),
    ]
}

/// CPU presentation: converts linear float pixels to `0x00RRGGBB`,
/// scales them nearest-neighbor into the target frame at their aspect
/// ratio, letterboxes with black, and returns the placement.
pub fn present(
    pixels: &[[f32; 4]],
    width: u32,
    height: u32,
    target_width: u32,
    target_height: u32,
    frame: &mut [u32],
) -> Placement {
    frame.fill(0);
    let placed = placement(width, height, target_width, target_height);
    if placed.width == 0 || placed.height == 0 {
        return placed;
    }
    for ty in 0..placed.height {
        let sy = (ty as u64 * height as u64 / placed.height as u64) as usize;
        let row = &pixels[sy * width as usize..(sy + 1) * width as usize];
        let target_row = (placed.y + ty) as usize * target_width as usize;
        for tx in 0..placed.width {
            let sx = (tx as u64 * width as u64 / placed.width as u64) as usize;
            let [r, g, b, _] = row[sx];
            let channel = |v: f32| u32::from(entelechy_formats::byte(v));
            frame[target_row + (placed.x + tx) as usize] =
                (channel(r) << 16) | (channel(g) << 8) | channel(b);
        }
    }
    placed
}

/// CPU presentation into a target sub-rectangle `cell` inside a framebuffer of
/// `(target_width, target_height)` without clearing pixels outside `cell`.
pub fn present_into(
    pixels: &[[f32; 4]],
    width: u32,
    height: u32,
    cell: Placement,
    target_width: u32,
    target_height: u32,
    frame: &mut [u32],
) -> Placement {
    if width == 0 || height == 0 || cell.width == 0 || cell.height == 0 {
        return Placement::default();
    }
    let inner = placement(width, height, cell.width, cell.height);
    let placed = Placement {
        x: cell.x.saturating_add(inner.x),
        y: cell.y.saturating_add(inner.y),
        width: inner.width,
        height: inner.height,
    };
    if placed.width == 0 || placed.height == 0 {
        return placed;
    }
    let max_y = placed.y.saturating_add(placed.height).min(target_height);
    let max_x = placed.x.saturating_add(placed.width).min(target_width);
    for dy in 0..(max_y.saturating_sub(placed.y)) {
        let sy =
            ((dy as u64 * height as u64) / placed.height as u64).min(height as u64 - 1) as usize;
        let row = &pixels[sy * width as usize..(sy + 1) * width as usize];
        let target_row = (placed.y + dy) as usize * target_width as usize;
        for dx in 0..(max_x.saturating_sub(placed.x)) {
            let sx =
                ((dx as u64 * width as u64) / placed.width as u64).min(width as u64 - 1) as usize;
            let [r, g, b, _] = row[sx];
            let channel = |v: f32| u32::from(entelechy_formats::byte(v));
            frame[target_row + (placed.x + dx) as usize] =
                (channel(r) << 16) | (channel(g) << 8) | channel(b);
        }
    }
    placed
}

/// CPU presentation into `clip` with an explicit signed [`PlacedRect`]
/// (supporting Blender-style Backdrop pan/zoom), clipping strictly to `clip`
/// without touching pixels outside it.
#[allow(clippy::too_many_arguments)]
pub fn present_into_transformed(
    pixels: &[[f32; 4]],
    width: u32,
    height: u32,
    clip: Placement,
    rect: PlacedRect,
    target_width: u32,
    target_height: u32,
    frame: &mut [u32],
) -> PlacedRect {
    if width == 0
        || height == 0
        || clip.width == 0
        || clip.height == 0
        || rect.width <= 0.0
        || rect.height <= 0.0
        || pixels.is_empty()
    {
        return PlacedRect::default();
    }
    let cx0 = clip.x.min(target_width);
    let cy0 = clip.y.min(target_height);
    let cx1 = clip.x.saturating_add(clip.width).min(target_width);
    let cy1 = clip.y.saturating_add(clip.height).min(target_height);
    let x0 = (rect.x.floor() as i32).max(cx0 as i32) as u32;
    let y0 = (rect.y.floor() as i32).max(cy0 as i32) as u32;
    let x1 = ((rect.x + rect.width).ceil() as i32)
        .min(cx1 as i32)
        .max(x0 as i32) as u32;
    let y1 = ((rect.y + rect.height).ceil() as i32)
        .min(cy1 as i32)
        .max(y0 as i32) as u32;
    let inv_w = width as f32 / rect.width;
    let inv_h = height as f32 / rect.height;
    let max_sx = width.saturating_sub(1);
    let max_sy = height.saturating_sub(1);
    for py in y0..y1 {
        let sy = ((((py as f32 + 0.5) - rect.y) * inv_h).floor() as i32).clamp(0, max_sy as i32)
            as usize;
        let row = &pixels[sy * width as usize..(sy + 1) * width as usize];
        let target_row = py as usize * target_width as usize;
        for px in x0..x1 {
            let sx = ((((px as f32 + 0.5) - rect.x) * inv_w).floor() as i32).clamp(0, max_sx as i32)
                as usize;
            let [r, g, b, _] = row[sx];
            let channel = |v: f32| u32::from(entelechy_formats::byte(v));
            frame[target_row + px as usize] = (channel(r) << 16) | (channel(g) << 8) | channel(b);
        }
    }
    rect
}

/// The browser's code for a key, by the key's name or the character it
/// typed (`key()` reads these; its help lists them): a letter or a digit
/// by its ASCII uppercase, a character typed with shift by the key under
/// it on a US keyboard, or a listed named key.
pub fn key_code(name: &str) -> Option<i32> {
    let mut chars = name.chars();
    if let (Some(c), None) = (chars.next(), chars.next()) {
        let upper = c.to_ascii_uppercase();
        return match upper {
            'A'..='Z' | '0'..='9' => Some(upper as i32),
            ' ' => Some(32),
            ')' => Some(48),
            '!' => Some(49),
            '@' => Some(50),
            '#' => Some(51),
            '$' => Some(52),
            '%' => Some(53),
            '^' => Some(54),
            '&' => Some(55),
            '*' => Some(56),
            '(' => Some(57),
            ';' | ':' => Some(186),
            '=' | '+' => Some(187),
            ',' | '<' => Some(188),
            '-' | '_' => Some(189),
            '.' | '>' => Some(190),
            '/' | '?' => Some(191),
            '`' | '~' => Some(192),
            '[' | '{' => Some(219),
            '\\' | '|' => Some(220),
            ']' | '}' => Some(221),
            '\'' | '"' => Some(222),
            _ => None,
        };
    }
    Some(match name {
        "Space" => 32,
        "Enter" => 13,
        "Escape" => 27,
        "Backspace" => 8,
        "Tab" => 9,
        "Shift" => 16,
        "Control" => 17,
        "Alt" => 18,
        "PageUp" => 33,
        "PageDown" => 34,
        "End" => 35,
        "Home" => 36,
        "ArrowLeft" => 37,
        "ArrowUp" => 38,
        "ArrowRight" => 39,
        "ArrowDown" => 40,
        "Delete" => 46,
        "Super" | "Meta" => 91,
        _ => return None,
    })
}

/// The showing device's state this frame.
#[derive(Clone, Copy, Debug)]
pub struct View {
    /// Window size in physical pixels; zero before a window exists.
    pub window: [f32; 2],
    /// Scale factor.
    pub scale: f32,
    /// Sound sample rate; zero without a sound device.
    pub rate: f32,
    /// The samples (per channel) the sound device holds and has not yet
    /// played (`queued()`); zero without one.
    pub queued: u32,
}

/// A frame to show.
pub struct Shown {
    /// The evaluation's report.
    pub report: Report,
    /// The picture: the graph's, or the node F6 previews.
    pub picture: Handle,
    /// The sound output, if any.
    pub sound: Option<Handle>,
}

/// What the pointer looks like over the window.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PointerLook {
    /// The system's own pointer.
    System,
    /// The picture the scene gives `to pointer`: its size, its pixels as
    /// 8-bit RGBA from the top row down, and the point it points with
    /// (what it gives `to pointer_tip`, else its middle).
    Picture {
        /// Pixels across.
        width: u32,
        /// Pixels down.
        height: u32,
        /// Four bytes a pixel, not premultiplied.
        rgba: Vec<u8>,
        /// The pixel it points with.
        hotspot: (u32, u32),
    },
}

impl PointerLook {
    /// The pointer `image` is, pointing with `hotspot` (pixels across and
    /// down from its top left, held inside it; its middle when `None`), or
    /// why it cannot be one.
    pub fn of(image: &entelechy_kernel::Image, hotspot: Option<[f32; 2]>) -> Result<Self, String> {
        let (width, height) = (image.width(), image.height());
        if width > entelechy_session::POINTER_MOST || height > entelechy_session::POINTER_MOST {
            return Err(format!(
                "the picture `to pointer` is {width}x{height} pixels; a pointer is at most {most}x{most}",
                most = entelechy_session::POINTER_MOST
            ));
        }
        let rgba = image
            .pixels()
            .iter()
            .flat_map(|pixel| pixel.map(entelechy_formats::byte))
            .collect();
        let within = |at: f32, side: u32| {
            let most = side.saturating_sub(1) as f32;
            if at.is_finite() {
                at.floor().clamp(0.0, most) as u32
            } else {
                side / 2
            }
        };
        let hotspot = match hotspot {
            Some([x, y]) => (within(x, width), within(y, height)),
            None => (width / 2, height / 2),
        };
        Ok(Self::Picture {
            width,
            height,
            rgba,
            hotspot,
        })
    }
}

/// The pixel the first row of a hotspot output names, as two numbers
/// ([`Session::hotspot_of`]).
fn hotspot_in(data: &entelechy_kernel::FieldData) -> Option<[f32; 2]> {
    let words = data.storage();
    let scalars = data.schema().scalars();
    let number = |at: usize| match scalars.get(at)? {
        entelechy_kernel::Scalar::Float => Some(f32::from_bits(*words.get(at)?)),
        entelechy_kernel::Scalar::Int => Some(*words.get(at)? as i32 as f32),
        _ => None,
    };
    Some([number(0)?, number(1)?])
}

/// A frame's result.
pub enum Frame {
    /// A replay's next frame is not due; nothing was evaluated.
    Wait,
    /// A frame to show.
    Shown(Box<Shown>),
    /// The evaluation failed; the last picture stays, and
    /// [`Play::status`] says why.
    Failed,
}

/// A scene being played: input, preview, frame-data line, replay, and
/// the last picture placement, which maps the pointer.
pub struct Play {
    /// The host's clock, in seconds.
    clock: fn() -> f64,
    began: f64,
    /// The scene's time held still at this, while paused; frames go on
    /// under it, so the scene still takes the person's input.
    held: Option<f64>,
    input: InputState,
    pad: Pad,
    /// Presses since the last frame, and releases a frame has not seen
    /// pressed yet: every press lasts at least one frame.
    pressed: Vec<Held>,
    late: Vec<Held>,
    /// Characters typed and not yet read by a frame.
    typing: String,
    /// Pad buttons let go of, and when: a button pressed again within
    /// [`PAD_SETTLE`] was held all along.
    pad_released: Vec<(PadButton, f64)>,
    /// The pointer in window pixels, and whether a locked pointer is moving
    /// without clamping to the picture's edges.
    cursor: (f32, f32),
    pointer_roaming: bool,
    placement: Placement,
    placed_rect: PlacedRect,
    shown_size: (u32, u32),
    /// The node shown instead of the graph's picture.
    preview: Option<NodeId>,
    /// Whether developer hotkeys (F5–F10) are turned off, as in a standalone
    /// exported app where every key belongs to the scene.
    standalone: bool,
    hud: bool,
    /// Optional centered Entelechy boot or empty-stage card shown before a scene
    /// finishes loading or on an empty startup stage.
    stage_card: Option<hud::StageCard>,
    /// Source location of the active failure, when traced.
    fault_place: Option<String>,
    stats: hud::Stats,
    panel: Option<hud::Panel>,
    /// Key `(lines, scale, min_columns)` for the currently rasterized F10 HUD
    /// `panel`, avoiding per-frame CPU bitmap rasterization between 4 Hz updates.
    panel_cache: Option<(Vec<String>, u32, usize)>,
    reported: Reporting,
    /// A replay and when its first frame was shown.
    #[cfg(feature = "documents")]
    replaying: Option<(Replayer, Option<f64>)>,
    /// How the last picture reached the window.
    path: String,
    downloads: u64,
    /// The open sound device's description.
    sound: Option<String>,
    status: String,
    /// Lines for the device to print or show.
    said: Vec<String>,
    /// When the disk was last looked at, `None` before the first frame.
    synced: Option<f64>,
    /// Whether a frame has been shown: before the first, a scene still
    /// waiting for its Kernels (prepared in turns, in a page) is waited for.
    shown: bool,
    /// Whether the play has settled to a fixed-point `0 Hz` snapshot until
    /// an input event, window change or protocol mutation wakes it.
    resting: bool,
    /// The sound fetched behind the frame in flight, heard the frame after
    /// ([`Play::heard`]); a frame found failed lets it go unheard.
    sound_behind: Option<entelechy_kernel::Fetch>,
    /// The pointer's picture and hotspot last asked for, and the ones
    /// fetched behind the frame in flight ([`Play::pointer_look`]).
    pointer_wanted: Option<(Handle, Option<Handle>)>,
    pointer_behind: Option<(entelechy_kernel::Fetch, Option<entelechy_kernel::Fetch>)>,
    /// The look an interface was last told, and why the picture asked for
    /// cannot be one, said once.
    pointer_shown: PointerLook,
    pointer_refused: Option<String>,
    /// Passive human interaction state and active AI co-creation reticle.
    attention: attention::Attention,
    /// Keep asynchronous GPU frame clocking active even when the F10 HUD is hidden
    /// (for example in `--serve` sessions attached by an AI agent).
    keep_clocked: bool,
    /// Collects full per-node GPU/wait telemetry into [`Self::stats`] without
    /// rendering the legacy top-left F10 text panel (used by the unified
    /// Studio Inspector `DEBUG` tab).
    telemetry_active: bool,
    /// Latest per-frame execution, resolution, clock/tick, offload, and budget
    /// telemetry captured when `hud || telemetry_active`.
    last_telemetry: hud::FrameTelemetry,
    /// Monotonic counter advanced whenever a rendered frame actually changes
    /// visually (new evaluation work, state commit, scene/kernel edit, or input).
    visual_seq: u64,
    /// Short cause of the latest [`Self::visual_seq`] increment.
    visual_reason: &'static str,
}

/// How long a pad button's release waits, in seconds: a press within it
/// is the contacts chattering, the button still held.
const PAD_SETTLE: f64 = 0.04;

/// How often the disk is looked at, in seconds: changes to documents and
/// input files are found within it, and frames between do not stat them.
const SYNC_EVERY: f64 = 0.25;

/// How far one step moves the scene's held time, in seconds: a frame at
/// sixty a second.
pub const STEP: f64 = 1.0 / 60.0;

impl Play {
    /// A play timed by `clock`, the host's clock in seconds.
    pub fn new(clock: fn() -> f64) -> Self {
        let now = clock();
        Self {
            clock,
            began: now,
            held: None,
            input: InputState::default(),
            pad: Pad::default(),
            pressed: Vec::new(),
            late: Vec::new(),
            typing: String::new(),
            pad_released: Vec::new(),
            cursor: (0.0, 0.0),
            pointer_roaming: false,
            placement: Placement::default(),
            placed_rect: PlacedRect::default(),
            shown_size: (0, 0),
            preview: None,
            standalone: false,
            hud: false,
            stage_card: None,
            fault_place: None,
            stats: hud::Stats::default(),
            panel: None,
            panel_cache: None,
            reported: Reporting::default(),
            #[cfg(feature = "documents")]
            replaying: None,
            path: String::new(),
            downloads: 0,
            sound: None,
            status: "starting".into(),
            said: Vec::new(),
            synced: None,
            shown: false,
            resting: false,
            sound_behind: None,
            pointer_wanted: None,
            pointer_behind: None,
            pointer_shown: PointerLook::System,
            pointer_refused: None,
            attention: attention::Attention::new(now),
            keep_clocked: false,
            telemetry_active: false,
            last_telemetry: hud::FrameTelemetry::default(),
            visual_seq: 0,
            visual_reason: "init",
        }
    }

    /// Plays `replay`: its inputs drive the scene at its times until it
    /// ends; then the person does.
    #[cfg(feature = "documents")]
    pub fn replay(&mut self, replay: &Replay, session: &mut Session) {
        self.resting = false;
        self.replaying = Some((Replayer::start(replay, session), None));
        self.said
            .push("playing the replay: its inputs drive the scene until it ends".into());
    }

    /// Whether the play is settled at a fixed-point `0 Hz` snapshot where
    /// subsequent frames with no new input, resize or protocol mutation
    /// would evaluate nothing.
    pub fn resting(&self) -> bool {
        self.resting
    }

    /// Wakes the play from a `0 Hz` resting snapshot after an external
    /// mutation or resize.
    pub fn wake(&mut self) {
        self.resting = false;
    }

    /// Advances the play's scene clock by `seconds` (as after a `warp` on a
    /// served window), waking it to show the new state.
    pub fn advance_clock(&mut self, seconds: f64) {
        self.resting = false;
        if seconds <= 0.0 || !seconds.is_finite() {
            return;
        }
        match &mut self.held {
            Some(at) => *at += seconds,
            None => self.began -= seconds,
        }
    }

    /// Whether a replay is playing.
    pub fn replaying(&self) -> bool {
        #[cfg(feature = "documents")]
        {
            self.replaying.is_some()
        }
        #[cfg(not(feature = "documents"))]
        {
            false
        }
    }

    /// The scene's time: seconds since the play began, less the time it
    /// was paused; while paused, the time it is held at.
    pub fn time(&self) -> f64 {
        self.held.unwrap_or_else(|| (self.clock)() - self.began)
    }

    /// Whether the scene's time is held still.
    pub fn paused(&self) -> bool {
        self.held.is_some()
    }

    /// Holds the scene's time still, or lets it run on from where it was
    /// held. Frames go on while it is held: what the scene draws from its
    /// time stands still, and it still takes the person's input; a scene
    /// that steps every frame without reading its time steps on.
    pub fn pause(&mut self, paused: bool) {
        self.resting = false;
        let now = (self.clock)();
        match (paused, self.held) {
            (true, None) => {
                let at = self.time();
                self.held = Some(at);
                self.said.push(format!("paused at {at:.3} s"));
                self.attention.on_pause(true, now);
            }
            (false, Some(at)) => {
                self.began = now - at;
                self.held = None;
                self.said.push(format!("playing on from {at:.3} s"));
                self.attention.on_pause(false, now);
            }
            _ => {}
        }
    }

    /// Moves the held time `frames` steps of [`STEP`] (back when below
    /// zero, never before the start), pausing first if it was running.
    pub fn step(&mut self, frames: i32) {
        self.resting = false;
        let at = (self.time() + f64::from(frames) * STEP).max(0.0);
        self.held = Some(at);
        self.said.push(format!("paused at {at:.3} s"));
    }

    /// The currently previewed node (F6), if any.
    pub fn preview_node(&self) -> Option<&entelechy_graph::NodeId> {
        self.preview.as_ref()
    }

    /// Directly selects a specific graph node to preview, or `None` to return
    /// to the scene's final output (superseding blind F6 stepping).
    pub fn set_preview_node(&mut self, session: &mut Session, target: Option<NodeId>) {
        self.resting = false;
        if self.preview == target {
            return;
        }
        if let Some(old) = self.preview.take() {
            session.unpin(&old);
        }
        if let Some(next) = target {
            session.pin(next.clone());
            self.preview = Some(next);
        }
        let view = self
            .preview
            .as_ref()
            .map_or("output".to_string(), ToString::to_string);
        self.said.push(format!("previewing {view}"));
        self.attention.on_preview(
            self.preview.as_ref().map(ToString::to_string),
            (self.clock)(),
        );
    }

    /// Structured timing and per-node GPU/wait telemetry snapshot for the
    /// unified Studio Inspector `DEBUG` tab.
    pub fn stats_snapshot(&self) -> hud::StatsSnapshot {
        let mut snap = self.stats.snapshot();
        let mut frame = self.last_telemetry.clone();
        frame.scene_time_s = self.time();
        frame.downloads = self.downloads;
        frame.present_path = self.path.clone();
        frame.sound_desc = self.sound.clone();
        snap.frame = frame;
        snap
    }

    /// Snapshot of currently held pointer, keyboard, and gamepad inputs
    /// without one-shot wheel or text-typing impulses, for an offloaded
    /// real-time sound worker.
    pub fn held_input(&self) -> entelechy_abi::InputState {
        let mut input = self.input;
        input.wheel = [0.0, 0.0];
        input
    }

    /// The context of the person's frame on `view`.
    pub fn context(&self, view: View) -> Context {
        Context {
            time: self.time(),
            rate: view.rate,
            queued: view.queued,
            input: self.input,
            window: view.window,
            scale: view.scale,
        }
    }

    /// Turns developer hotkeys (F5–F10) off when `standalone` is true, so every
    /// key reaches a shipped application's scene untouched.
    pub fn set_standalone(&mut self, standalone: bool) {
        self.standalone = standalone;
    }

    /// Sets or clears the centered Entelechy boot / empty-stage card.
    pub fn set_stage_card(&mut self, card: Option<hud::StageCard>) {
        if self.stage_card != card {
            self.stage_card = card;
            self.resting = false;
        }
    }

    /// Whether the F10 frame-data overlay is currently shown.
    pub fn hud(&self) -> bool {
        self.hud
    }

    /// Sets whether the F10 frame-data overlay is shown, syncing device clocking.
    pub fn set_hud(&mut self, session: &mut Session, on: bool) {
        self.hud = on;
        self.panel = None;
        self.panel_cache = None;
        self.resting = false;
        session.set_clocked(on || self.keep_clocked || self.telemetry_active);
    }

    /// Keeps asynchronous GPU hardware timestamp clocking enabled even while
    /// the F10 HUD overlay is hidden (e.g. for live `--serve` AI telemetry).
    pub fn set_always_clocked(&mut self, session: &mut Session, on: bool) {
        self.keep_clocked = on;
        session.set_clocked(self.hud || self.keep_clocked || self.telemetry_active);
    }

    /// Enables or disables live per-node GPU telemetry collection into
    /// [`Self::stats_snapshot`] without showing the legacy top-left F10 HUD.
    pub fn set_telemetry_active(&mut self, session: &mut Session, on: bool) {
        if self.telemetry_active == on {
            return;
        }
        self.telemetry_active = on;
        if on {
            self.resting = false;
        }
        session.set_clocked(self.hud || self.keep_clocked || self.telemetry_active);
    }

    /// Monotonic visual-change sequence number; stays constant while resting.
    pub fn visual_seq(&self) -> u64 {
        self.visual_seq
    }

    /// Short cause of the latest visual change (`"init"`, `"first_frame"`,
    /// `"eval"`, `"state"`, `"input"`, `"stroke"`, etc.).
    pub fn visual_reason(&self) -> &'static str {
        self.visual_reason
    }

    /// Marks an external visual change (e.g. Atom Pen stroke or protocol edit).
    pub fn mark_visual_change(&mut self, reason: &'static str) {
        self.visual_seq = self.visual_seq.wrapping_add(1);
        self.visual_reason = reason;
    }

    /// A key by name (`a`, `ArrowLeft`, `F5`). F5 resets state, F6
    /// moves the preview, F10 toggles the frame-data line; F8 holds the
    /// scene's time still or lets it run, F9 steps it a frame on and F7 a
    /// frame back (while a replay plays, its inputs keep the time). Every
    /// other key goes to the scene, Tab and Escape among them; in standalone
    /// mode every key goes to the scene.
    pub fn key(&mut self, session: &mut Session, name: &str, down: bool) {
        if self.standalone {
            if let Some(code) = key_code(name) {
                self.hold(Held::Key(code), down);
            }
            return;
        }
        match name {
            "F7" | "F8" | "F9" => {
                if down && !self.replaying() {
                    match name {
                        "F8" => self.pause(!self.paused()),
                        "F9" => self.step(1),
                        _ => self.step(-1),
                    }
                }
                return;
            }
            _ => {}
        }
        match name {
            "F5" => {
                if down {
                    self.resting = false;
                    session.reset_state();
                    self.said.push("state reset".into());
                }
            }
            "F6" => {
                if down {
                    self.resting = false;
                    self.cycle_preview(session);
                }
            }
            "F10" => {
                if down {
                    self.resting = false;
                    self.hud = !self.hud;
                    self.panel = None;
                    self.panel_cache = None;
                    // Keep device clocking active while either the HUD shows or `--serve` asks for it.
                    session.set_clocked(self.hud || self.keep_clocked);
                }
            }
            _ => {
                let code = key_code(name);
                if down {
                    self.attention.on_key(name, code, (self.clock)());
                }
                if let Some(code) = code {
                    self.hold(Held::Key(code), down);
                }
            }
        }
    }

    /// A press or release; a release before any frame saw the press
    /// takes effect after the next frame.
    fn hold(&mut self, held: Held, down: bool) {
        self.resting = false;
        if down {
            self.late.retain(|late| *late != held);
            if !self.pressed.contains(&held) {
                self.pressed.push(held);
            }
            self.set(held, true);
        } else if self.pressed.contains(&held) {
            if !self.late.contains(&held) {
                self.late.push(held);
            }
        } else {
            self.set(held, false);
        }
    }

    fn set(&mut self, held: Held, down: bool) {
        match held {
            Held::Key(code) => self.input.set_key(code, down),
            Held::Button(0) => self.input.pointer_down = down,
            Held::Button(1) => self.input.pointer_right = down,
            Held::Button(2) => self.input.pointer_middle = down,
            Held::Button(_) => {}
        }
    }

    /// Every key let go: the window lost the focus, and the releases of
    /// the keys held go to whatever has it.
    pub fn release_keys(&mut self) {
        let keys: Vec<Held> = self
            .pressed
            .iter()
            .copied()
            .filter(|held| matches!(held, Held::Key(_)))
            .collect();
        self.pressed.retain(|held| !matches!(held, Held::Key(_)));
        self.late.retain(|held| !matches!(held, Held::Key(_)));
        for held in keys {
            self.set(held, false);
        }
        for code in 0..256 {
            self.input.set_key(code, false);
        }
    }

    /// Every key and pointer button let go: the window or page lost focus
    /// or pointer lock, and the releases go to whatever took it.
    pub fn release_all(&mut self) {
        self.resting = false;
        self.release_keys();
        self.pressed.retain(|held| !matches!(held, Held::Button(_)));
        self.late.retain(|held| !matches!(held, Held::Button(_)));
        self.input.pointer_down = false;
        self.input.pointer_right = false;
        self.input.pointer_middle = false;
    }

    /// The modifier keys the system says are held: Shift, Control, Alt
    /// and Command (or Windows) that are not are let go, whichever
    /// window their release went to.
    pub fn modifiers(&mut self, shift: bool, control: bool, alt: bool, command: bool) {
        for (code, held) in [(16, shift), (17, control), (18, alt), (91, command)] {
            if !held {
                self.pressed.retain(|h| *h != Held::Key(code));
                self.late.retain(|h| *h != Held::Key(code));
                self.input.set_key(code, false);
            }
        }
    }

    /// The pointer at `(x, y)` in window pixels.
    pub fn pointer(&mut self, x: f32, y: f32) {
        if self.cursor != (x, y) || self.pointer_roaming {
            self.resting = false;
        }
        self.cursor = (x, y);
        self.pointer_roaming = false;
        self.update_pointer();
        let pt = self.attention_point();
        self.attention.on_pointer(pt, (self.clock)());
    }

    /// Moves the pointer by `(dx, dy)` window pixels without clamping to
    /// the picture's edges, for a locked pointer turning without bound.
    pub fn move_pointer(&mut self, dx: f32, dy: f32) {
        if dx != 0.0 || dy != 0.0 || !self.pointer_roaming {
            self.resting = false;
        }
        self.cursor = (self.cursor.0 + dx, self.cursor.1 + dy);
        self.pointer_roaming = true;
        self.update_pointer();
        let pt = self.attention_point();
        self.attention.on_pointer(pt, (self.clock)());
    }

    /// A pointer button, 0 left, 1 right, 2 middle.
    pub fn button(&mut self, which: u8, down: bool) {
        self.resting = false;
        self.hold(Held::Button(which), down);
        self.update_pointer();
        let pt = self.attention_point();
        self.attention.on_button(which, down, pt, (self.clock)());
    }

    /// Records a window focus change for shared human-AI attention.
    pub fn focused(&mut self, focused: bool) {
        self.attention.on_focus(focused, (self.clock)());
    }

    /// Records the active pointer capture mode (`"free"`, `"hold"`, `"lock"`).
    pub fn set_pointer_mode(&mut self, mode: &'static str) {
        self.attention.set_pointer_mode(mode);
    }

    /// Current host clock reading in seconds.
    pub fn now(&self) -> f64 {
        (self.clock)()
    }

    /// Passive human interaction state and active AI reticle.
    pub fn attention(&self) -> &attention::Attention {
        &self.attention
    }

    /// Mutable access to passive attention, Atom Pen, and shared `@agent` memory.
    pub fn attention_mut(&mut self) -> &mut attention::Attention {
        &mut self.attention
    }

    /// Mirrors the active Graph node selected in the Studio Inspector.
    pub fn set_selected_node(&mut self, node: Option<String>) {
        self.attention.set_selected_node(node);
    }

    /// Pushes a human `@agent` mention into shared session memory with automatic
    /// context capture (selected Graph node, active preview node, and timestamp).
    pub fn push_human_mention(
        &mut self,
        target: &str,
        text: &str,
        stroke_ids: Vec<u64>,
        universe: Option<String>,
    ) -> attention::MentionRecord {
        let now = (self.clock)();
        let selected = self.attention.selected_node().map(str::to_owned);
        let preview = self.preview.as_ref().map(ToString::to_string);
        let record = self
            .attention
            .push_human_mention(target, text, stroke_ids, selected, preview, universe, now);
        self.resting = false;
        record
    }

    /// Monotonic revision bumped when `@agent` mentions, statuses, or online
    /// agent presence changes.
    pub fn mentions_revision(&self) -> u64 {
        self.attention.mentions_revision()
    }

    /// Cancels active (`Pending` or `Working`) human `@agent` mentions across
    /// all universes, waking waiting protocol listeners immediately so in-flight
    /// AI turns abort.
    pub fn cancel_active_mentions(&mut self, target_filter: Option<&str>) -> Vec<u64> {
        self.cancel_active_mentions_in_universe(target_filter, None)
    }

    /// Cancels active (`Pending` or `Working`) human `@agent` mentions filtered
    /// by optional agent target and optional universe branch.
    pub fn cancel_active_mentions_in_universe(
        &mut self,
        target_filter: Option<&str>,
        universe_filter: Option<&str>,
    ) -> Vec<u64> {
        let ids = self.attention.cancel_active_mentions_in_universe(
            target_filter,
            universe_filter,
            (self.clock)(),
        );
        if !ids.is_empty() {
            self.resting = false;
        }
        ids
    }

    /// Cancels any active mentions on dropped universe `branch` and wakes
    /// waiting protocol listeners so resident workers reclaim its session.
    pub fn note_universe_dropped(&mut self, branch: &str) -> Vec<u64> {
        let ids = self.attention.note_universe_dropped(branch, (self.clock)());
        self.resting = false;
        ids
    }

    /// Connected AI partners seen within [`attention::AGENT_ONLINE_TTL_S`].
    pub fn online_agents(&self) -> Vec<&attention::AgentPresence> {
        self.attention.online_agents((self.clock)())
    }

    /// Active AI reticle geometry mapped to physical window pixels, if any.
    pub fn active_reticle(&self) -> Option<attention::ActiveMark> {
        self.attention
            .active_mark_rect(&self.placed_rect, self.shown_size, (self.clock)())
    }

    /// Places a live visual AI attention reticle (with optional short label and
    /// lifetime in seconds) onto the viewport overlay without mutating the scene.
    pub fn set_attention_mark(
        &mut self,
        point: attention::AttentionPoint,
        label: Option<String>,
        ttl_s: Option<f64>,
    ) {
        self.attention.set_mark(point, label, ttl_s, (self.clock)());
        self.resting = false;
    }

    /// Clears any active visual AI attention reticle.
    pub fn clear_attention_mark(&mut self) {
        self.attention.clear_mark();
        self.resting = false;
    }

    /// Whether the native Atom Pen annotation mode (`F4`) is armed.
    pub fn pen_active(&self) -> bool {
        self.attention.pen_active()
    }

    /// Arms or disarms the native Atom Pen annotation mode.
    pub fn set_pen_active(&mut self, active: bool) {
        self.attention.set_pen_active(active, (self.clock)());
        self.resting = false;
    }

    /// Toggles the native Atom Pen annotation mode and returns the new state.
    pub fn toggle_pen(&mut self) -> bool {
        let next = !self.attention.pen_active();
        self.set_pen_active(next);
        next
    }

    /// Active Atom Pen ink color.
    pub fn pen_color(&self) -> attention::PenColor {
        self.attention.pen_color()
    }

    /// Sets the Atom Pen ink color.
    pub fn set_pen_color(&mut self, color: attention::PenColor) {
        self.attention.set_pen_color(color);
        self.resting = false;
    }

    /// Cycles to the next Atom Pen ink color and returns it.
    pub fn cycle_pen_color(&mut self) -> attention::PenColor {
        let next = self.attention.cycle_pen_color();
        self.resting = false;
        next
    }

    /// Monotonic revision bumped whenever Atom Pen state or strokes change.
    pub fn pen_revision(&self) -> u64 {
        self.attention.pen_revision()
    }

    /// Begins a new live Atom Pen stroke at `point` on `universe`.
    pub fn pen_begin_at(&mut self, point: attention::AttentionPoint, universe: Option<String>) {
        self.attention.pen_begin(point, universe, (self.clock)());
        self.resting = false;
    }

    /// Appends a sample to the active Atom Pen stroke.
    pub fn pen_move_at(&mut self, point: attention::AttentionPoint) {
        self.attention.pen_move(point, (self.clock)());
        self.resting = false;
    }

    /// Commits the active Atom Pen stroke, if any.
    pub fn pen_end(&mut self) -> Option<&attention::StrokeRecord> {
        self.resting = false;
        let committed = self.attention.pen_end((self.clock)()).is_some();
        if committed {
            self.mark_visual_change("stroke");
            self.attention.latest_stroke(None)
        } else {
            None
        }
    }

    /// Removes the latest committed Atom Pen stroke on `universe` (or overall
    /// when `None`).
    pub fn pen_undo(&mut self, universe: Option<&str>) -> bool {
        let removed = self.attention.pen_undo(universe);
        if removed {
            self.resting = false;
            self.mark_visual_change("stroke");
        }
        removed
    }

    /// Clears committed Atom Pen strokes on `universe` (or across all universes
    /// when `None`), returning how many were removed.
    pub fn pen_clear(&mut self, universe: Option<&str>) -> usize {
        let removed = self.attention.pen_clear(universe);
        if removed > 0 {
            self.resting = false;
            self.mark_visual_change("stroke");
        }
        removed
    }

    /// Currently held pointer button indices (`0` left, `1` right, `2` middle).
    pub fn held_buttons(&self) -> Vec<u8> {
        let mut out = Vec::new();
        if self.input.pointer_down {
            out.push(0);
        }
        if self.input.pointer_right {
            out.push(1);
        }
        if self.input.pointer_middle {
            out.push(2);
        }
        out
    }

    /// Currently held keyboard key codes.
    pub fn held_keys(&self) -> Vec<i32> {
        (0..256).filter(|&code| self.input.key(code)).collect()
    }

    /// Last shown picture dimensions `(width, height)` in pixels.
    pub fn output_size(&self) -> (u32, u32) {
        self.shown_size
    }

    /// Last presented picture placement in physical window pixels.
    pub fn placement(&self) -> Placement {
        self.placement
    }

    /// Last presented signed floating-point picture rectangle (including Backdrop pan/zoom).
    pub fn placed_rect(&self) -> PlacedRect {
        self.placed_rect
    }

    fn attention_point(&self) -> attention::AttentionPoint {
        let p = self.placement;
        let inside = !self.pointer_roaming
            && p.width > 0
            && p.height > 0
            && self.cursor.0 >= p.x as f32
            && self.cursor.1 >= p.y as f32
            && self.cursor.0 < (p.x + p.width) as f32
            && self.cursor.1 < (p.y + p.height) as f32;
        attention::AttentionPoint::from_output(
            self.input.pointer[0],
            self.input.pointer[1],
            self.shown_size,
            inside,
        )
    }

    /// Characters typed (a key's text, or what an input method commits),
    /// what `typed()` reads: the next frame takes as many as it holds,
    /// the frames after the rest. Control characters (Enter, Tab,
    /// Backspace) and the private codes some systems give arrows and
    /// function keys are keys, which `key()` reads, not characters.
    pub fn typed(&mut self, text: &str) {
        let before = self.typing.len();
        self.typing.extend(
            text.chars()
                .filter(|c| !c.is_control() && !('\u{F700}'..='\u{F8FF}').contains(c)),
        );
        if self.typing.len() != before {
            self.resting = false;
        }
    }

    /// Wheel lines, y positive away from the person; accumulated until
    /// the next frame.
    pub fn wheel(&mut self, x: f32, y: f32) {
        if x != 0.0 || y != 0.0 {
            self.resting = false;
            self.attention.on_wheel(x, y, (self.clock)());
        }
        self.input.wheel[0] += x;
        self.input.wheel[1] += y;
    }

    /// A pad's button. A pad's contacts chatter: a release is held back
    /// [`PAD_SETTLE`], and a press within it was the button held.
    pub fn pad_button(&mut self, button: PadButton, down: bool) {
        self.resting = false;
        self.pad_released
            .retain(|(released, _)| *released != button);
        if down {
            self.pad.button(&mut self.input, button, true);
        } else {
            self.pad_released.push((button, (self.clock)()));
        }
    }

    /// Lets go of the pad buttons released [`PAD_SETTLE`] ago and not
    /// pressed since.
    fn settle_pad(&mut self) {
        let now = (self.clock)();
        let (gone, held): (Vec<_>, Vec<_>) = std::mem::take(&mut self.pad_released)
            .into_iter()
            .partition(|(_, at)| now - at >= PAD_SETTLE);
        self.pad_released = held;
        for (button, _) in gone {
            self.pad.button(&mut self.input, button, false);
        }
    }

    /// A pad's axis.
    pub fn pad_axis(&mut self, axis: PadAxis, value: f32) {
        let before = self.input.sticks;
        self.pad.axis(&mut self.input, axis, value);
        if self.input.sticks != before {
            self.resting = false;
        }
    }

    /// How many pads are connected, what `pads()` reads.
    pub fn pads_connected(&mut self, count: u32) {
        if self.input.pads != count {
            self.resting = false;
        }
        self.input.pads = count;
    }

    /// Records the opened sound device's description.
    pub fn sound_opened(&mut self, description: impl Into<String>) {
        self.sound = Some(description.into());
    }

    /// Whether developer hotkeys (F2/F3/F5–F10) are turned off (standalone app).
    pub fn is_standalone(&self) -> bool {
        self.standalone
    }

    /// Builds the focused and neutral [`Context`] pair for a live Multiverse
    /// Stage tick, settling pad chatter, consuming one-frame wheel/typing/press
    /// state, and reporting whether the 4 Hz disk hot-reload check is due.
    pub fn take_stage_contexts(&mut self, view: View) -> (Context, Context, bool) {
        let now = (self.clock)();
        let sync_due = self.synced.is_none_or(|at| now - at >= SYNC_EVERY);
        if sync_due {
            self.synced = Some(now);
        }
        self.stats.begin(now);
        self.settle_pad();
        let mut focused = self.context(view);
        self.typing = focused.input.type_text(&self.typing).to_owned();
        self.input.wheel = [0.0, 0.0];
        self.pressed.clear();
        for held in std::mem::take(&mut self.late) {
            self.set(held, false);
        }
        let base = Context {
            time: focused.time,
            window: focused.window,
            scale: focused.scale,
            ..Context::default()
        };
        self.shown = true;
        self.resting = false;
        (focused, base, sync_due)
    }

    /// One frame: syncs disk changes (every [`SYNC_EVERY`] seconds, every
    /// frame while a replay plays), takes a due replay frame, evaluates,
    /// and names the picture and sound.
    pub fn frame(&mut self, session: &mut Session, view: View) -> Frame {
        let begun = (self.clock)();
        let waited_before = session.device_waited();
        // When an explicit stage card is shown on an empty or background-loading
        // stage (where Kernels are not preparing in turns on `session` itself),
        // present the card directly on a blank stage without evaluating a dummy
        // scene Kernel.
        if !self.shown
            && session.preparing_left() == 0
            && !session.scene_waiting()
            && let Some(card) = &self.stage_card
        {
            let scale = view.scale.round().max(1.0) as u32;
            self.panel_cache = None;
            self.panel = Some(hud::stage_card(card, scale));
            self.resting = !self.hud && card.progress.is_none();
            return Frame::Wait;
        }
        // Kernels waiting their turn (a page) are prepared by syncs: every
        // frame then, so the turns go on.
        let due = self.replaying()
            || session.preparing_left() > 0
            || self.synced.is_none_or(|at| begun - at >= SYNC_EVERY);
        if due {
            self.synced = Some(begun);
            self.said.extend(session.sync_lines());
        }
        // A first load still waiting for its Kernels has nothing to run
        // yet; once a frame is shown, a replacement waits behind the
        // version running.
        if !self.shown
            && (session.scene_waiting()
                || (self.stage_card.is_some() && session.preparing_left() > 0))
        {
            if let Some(card) = &self.stage_card {
                let scale = view.scale.round().max(1.0) as u32;
                self.panel_cache = None;
                self.panel = Some(hud::stage_card(card, scale));
            }
            return Frame::Wait;
        }
        #[cfg(feature = "documents")]
        if !session.is_bundled()
            && let Some(why) = session.why_no_scene()
        {
            self.failed(&format!("scene not loaded: {why}"), || None);
            self.panel_cache = None;
            self.panel = Some(self.failure_overlay(session, &view));
            self.resting = session.is_quiescent();
            return Frame::Failed;
        }
        // A window's frames overlap the device's: the next is made while
        // the device draws this one.
        if !session.overlaps()
            && let Err(error) = session.set_overlap(true)
        {
            self.failed(&session.told(&error), || None);
            return Frame::Failed;
        }
        // While a replay plays, it is the whole input.
        let replayed = match self.replay_frame(session) {
            Replayed::Wait => return Frame::Wait,
            Replayed::Frame(context) => Some(*context),
            Replayed::Not => None,
        };
        self.stats.begin(begun);
        self.settle_pad();
        let mut context = replayed.unwrap_or_else(|| self.context(view));
        if replayed.is_none() {
            self.typing = context.input.type_text(&self.typing).to_owned();
        }
        self.input.wheel = [0.0, 0.0];
        // Presses are seen; late releases apply from the next frame.
        self.pressed.clear();
        for held in std::mem::take(&mut self.late) {
            self.set(held, false);
        }
        // A replay reads what each frame left, so its frames are confirmed.
        let evaluated = session.evaluate(&context).and_then(|report| {
            if replayed.is_some() {
                session.confirm()?;
            }
            Ok(report)
        });
        match evaluated {
            Ok(report) => {
                #[cfg(feature = "documents")]
                if replayed.is_some()
                    && let Some((replayer, _)) = &mut self.replaying
                {
                    replayer.evaluated(report.clone());
                } else {
                    // A replay says its refusals with its outcome.
                    self.said
                        .extend(report.refused.iter().map(ToString::to_string));
                }
                #[cfg(not(feature = "documents"))]
                self.said
                    .extend(report.refused.iter().map(ToString::to_string));
                // A preview let go cold is made again to be shown.
                let preview_port = self
                    .preview
                    .as_ref()
                    .map(|node| preview_port_and_kind(session, node).0);
                if let (Some(node), Some(port)) = (&self.preview, &preview_port) {
                    let _ = session.warm(node, port);
                }
                let picture = self
                    .preview
                    .as_ref()
                    .zip(preview_port.as_deref())
                    .and_then(|(node, port)| session.cached(node, port))
                    .unwrap_or_else(|| displayed(session, &report));
                let sound = sound(session, &report);
                self.fault_place = None;
                let frame_index = session.eval_frames();
                self.last_telemetry.frame_count = frame_index;
                if self.hud || self.telemetry_active {
                    self.capture_frame_telemetry(session, &report, picture, &context, frame_index);
                }
                self.attention
                    .sync_frame(frame_index, view.window, view.scale, self.shown_size);
                let mark_alive = self.attention.expire_mark(begun);
                if self.hud {
                    self.update_hud_panel(session, &report, picture, &context);
                } else if let Some(card) = &self.stage_card {
                    self.panel_cache = None;
                    self.panel = Some(hud::stage_card(card, view.scale.round().max(1.0) as u32));
                } else if mark_alive
                    && let Some(active) =
                        self.attention
                            .active_mark_rect(&self.placed_rect, self.shown_size, begun)
                    && let Some(label) = self.attention.mark(begun).and_then(|m| m.label.as_deref())
                {
                    let scale = view.scale.round().max(1.0) as u32;
                    let pill = hud::attention_pill(label, scale, (0, 0));
                    let win_w = view.window[0].max(1.0) as u32;
                    let win_h = view.window[1].max(1.0) as u32;
                    let gap = (active.radius + 8.0 * scale as f32).round() as i32;
                    let right_x = active.x.round() as i32 + gap;
                    let px = if right_x + pill.width as i32 <= win_w as i32 {
                        right_x.max(0) as u32
                    } else {
                        (active.x.round() as i32 - gap - pill.width as i32)
                            .clamp(0, win_w.saturating_sub(pill.width) as i32)
                            as u32
                    };
                    let py = (active.y.round() as i32 - (pill.height as i32) / 2)
                        .clamp(0, win_h.saturating_sub(pill.height) as i32)
                        as u32;
                    let mut pill = pill;
                    pill.origin = Some((px, py));
                    self.panel_cache = None;
                    self.panel = Some(pill);
                } else {
                    self.panel_cache = None;
                    self.panel = None;
                }
                // The frame's own work on the processor: all of it but its
                // waits for the device, which are the device's time, not
                // its. The device's own time is its clock's, read for a
                // frame it has done (`set_clocked`).
                let waited = session
                    .device_waited()
                    .saturating_sub(waited_before)
                    .as_secs_f64();
                let working = (self.clock)() - begun - waited;
                self.stats.waited(
                    std::time::Duration::from_secs_f64(waited.max(0.0)),
                    &report.waits,
                );
                self.stats.record(
                    std::time::Duration::from_secs_f64(working.max(0.0)),
                    if self.hud || self.telemetry_active {
                        session.frame_device_time()
                    } else {
                        None
                    },
                );
                if (self.hud || self.telemetry_active)
                    && let Some(times) = session.device_times()
                {
                    self.stats.told(&times);
                }
                if self.reported.worked() {
                    self.said.push("evaluating again".into());
                }
                self.status = "running".into();
                let first_frame = !self.shown;
                self.shown = true;
                let input_settled = self.pressed.is_empty()
                    && self.late.is_empty()
                    && self.typing.is_empty()
                    && self.pad_released.is_empty()
                    && self.input.wheel == [0.0, 0.0];
                if first_frame || !report.executed.is_empty() || !report.committed.is_empty() {
                    let reason = if first_frame {
                        "first_frame"
                    } else if !input_settled {
                        "input"
                    } else if !report.committed.is_empty() {
                        "state"
                    } else {
                        "eval"
                    };
                    self.mark_visual_change(reason);
                }
                let clock_settled = self.paused() || !session.reads_clock_for(None);
                self.resting = !self.hud
                    && !mark_alive
                    && !self.replaying()
                    && self
                        .stage_card
                        .as_ref()
                        .is_none_or(|c| c.progress.is_none())
                    && sound.is_none()
                    && self.pointer_behind.is_none()
                    && input_settled
                    && clock_settled
                    && session.is_quiescent()
                    && report.executed.is_empty()
                    && report.committed.is_empty()
                    && report.pending.is_empty();
                Frame::Shown(Box::new(Shown {
                    report,
                    picture,
                    sound,
                }))
            }
            Err(error) => {
                self.resting = false;
                // Where in a Kernel it failed, traced again only when the
                // failure is news: a scene failing every frame is traced once.
                let told = session.told(&error);
                #[cfg(feature = "documents")]
                self.failed(&told, || {
                    session
                        .failure_place(&error, &context)
                        .map(|place| place.to_string())
                });
                #[cfg(not(feature = "documents"))]
                self.failed(&told, || None);
                self.panel_cache = None;
                self.panel = Some(self.failure_overlay(session, &view));
                Frame::Failed
            }
        }
    }

    /// Confirms the frame in flight before something other than the next
    /// frame reads the session (a request); a failed one is said as a
    /// failed frame is. Whether it was confirmed.
    pub fn confirm(&mut self, session: &mut Session) -> bool {
        match session.confirm() {
            Ok(()) => true,
            Err(error) => {
                self.failed(&session.told(&error), || None);
                false
            }
        }
    }

    /// The sound to hear now, as words, `sound` being the frame's sound
    /// output ([`Shown::sound`]). Overlapping, a sound already resident in
    /// Host memory (such as an ordered/JIT synthesis node) is returned
    /// immediately after draining any prior device fetch, avoiding an extra
    /// frame of latency and an empty first block; a device-resident sound is
    /// fetched behind its own frame so hearing never stalls rendering.
    pub fn heard(
        &mut self,
        session: &mut Session,
        sound: entelechy_kernel::Handle,
    ) -> Option<Vec<u32>> {
        if session.overlaps() {
            let fetch = session.fetch(sound).ok()?;
            if session.runtime().host().data(sound).is_ok() {
                let mut words = match self.sound_behind.take().map(entelechy_kernel::Fetch::take) {
                    Some(Ok(data)) => data.values().to_vec(),
                    _ => Vec::new(),
                };
                if let Ok(data) = fetch.take() {
                    words.extend_from_slice(&data.values());
                }
                return (!words.is_empty()).then_some(words);
            }
            return match self
                .sound_behind
                .replace(fetch)
                .map(entelechy_kernel::Fetch::take)
            {
                Some(Ok(data)) => Some(data.values().to_vec()),
                _ => None,
            };
        }
        session.field(sound).ok().map(|data| data.values().to_vec())
    }

    /// The pointer's look when it differs from the one an interface was
    /// last told, `report` being the frame's ([`Shown::report`]); `None`
    /// when it is the same. The scene's picture and hotspot are read only
    /// when one of their Fields is a new one: overlapping, they are fetched
    /// behind the frame's own work and looked at the frame after, as the
    /// sound is heard.
    pub fn pointer_look(&mut self, session: &mut Session, report: &Report) -> Option<PointerLook> {
        let wanted = session
            .pointer_of(report)
            .map(|picture| (picture, session.hotspot_of(report)));
        let fetched = self.pointer_behind.take().and_then(|(picture, hotspot)| {
            let picture = picture.take().ok()?;
            let hotspot = hotspot.and_then(|fetch| fetch.take().ok());
            Some((picture, hotspot))
        });
        let mut seen = match (wanted, fetched) {
            (None, _) => Some(PointerLook::System),
            (Some(_), Some((picture, hotspot))) => self.looked(
                picture.to_image().ok(),
                hotspot.as_ref().and_then(hotspot_in),
            ),
            (Some(_), None) => None,
        };
        if let Some((picture, hotspot)) = wanted
            && wanted != self.pointer_wanted
        {
            if session.overlaps() {
                self.pointer_behind = session
                    .fetch(picture)
                    .ok()
                    .map(|fetch| (fetch, hotspot.and_then(|handle| session.fetch(handle).ok())));
            } else {
                let point = hotspot
                    .and_then(|handle| session.field(handle).ok())
                    .and_then(hotspot_in);
                seen = self.looked(session.picture(picture).ok(), point);
            }
        }
        self.pointer_wanted = wanted;
        let seen = seen?;
        if seen == self.pointer_shown {
            return None;
        }
        self.pointer_shown = seen.clone();
        Some(seen)
    }

    /// The look a fetched picture gives the pointer, pointing with
    /// `hotspot`; one that cannot be one is said once and leaves the
    /// system's.
    fn looked(
        &mut self,
        image: Option<entelechy_kernel::Image>,
        hotspot: Option<[f32; 2]>,
    ) -> Option<PointerLook> {
        match PointerLook::of(&image?, hotspot) {
            Ok(look) => {
                self.pointer_refused = None;
                Some(look)
            }
            Err(why) => {
                if self.pointer_refused.as_ref() != Some(&why) {
                    self.said.push(why.clone());
                    self.pointer_refused = Some(why);
                }
                Some(PointerLook::System)
            }
        }
    }

    /// Says a failed evaluation once, and keeps it as the status. The
    /// sound and the pointer fetched behind the frame before are not
    /// taken: that frame is taken back with them.
    fn failed(&mut self, told: &str, place: impl FnOnce() -> Option<String>) {
        self.sound_behind = None;
        self.pointer_behind = None;
        self.pointer_wanted = None;
        let message = format!("evaluation failed: {told}");
        if self.reported.failed(&message) {
            self.said.push(format!("{message}; last frame is kept"));
            self.fault_place = place();
            if let Some(place) = &self.fault_place {
                self.said
                    .push(format!("  the failing operation is written at {place}"));
            }
        }
        self.status = message;
    }

    fn failure_overlay(&self, session: &Session, view: &View) -> hud::Panel {
        let scale = view.scale.round().max(1.0) as u32;
        if !self.shown && !self.standalone {
            let detail = match &self.fault_place {
                Some(place) => format!("{}\nat {place}", self.status),
                None => self.status.clone(),
            };
            return hud::stage_card(
                &hud::StageCard {
                    badge: format!("native · {}", session.runtime().backend_name()),
                    title: session.graph().map(|g| g.name.clone()),
                    progress: Some(1.0),
                    failed: true,
                    detail,
                },
                scale,
            );
        }
        let columns = ((view.window[0] / (6 * scale) as f32) as usize).max(40);
        let mut wrapped = wrap_text(&self.status, columns, 4);
        if let Some(place) = &self.fault_place {
            wrapped.extend(wrap_text(&format!("at {place}"), columns, 2));
        }
        hud::lines(&wrapped, scale)
    }

    /// Records how the device showed the picture: placement (`None`:
    /// unchanged), size, path (`presented on the device`, `downloaded
    /// and blitted`), whether it downloaded, and seconds taken.
    pub fn placed(
        &mut self,
        placement: Option<Placement>,
        size: (u32, u32),
        path: &str,
        downloaded: bool,
        presenting: f64,
    ) {
        self.landed(placement, size);
        path.clone_into(&mut self.path);
        if downloaded {
            self.downloads += 1;
        }
        self.stats
            .presented(std::time::Duration::from_secs_f64(presenting.max(0.0)));
    }

    /// Records how the device showed the picture using a signed [`PlacedRect`]
    /// (supporting Backdrop pan/zoom).
    pub fn placed_in(
        &mut self,
        rect: Option<PlacedRect>,
        size: (u32, u32),
        path: &str,
        downloaded: bool,
        presenting: f64,
    ) {
        self.landed_rect(rect, size);
        path.clone_into(&mut self.path);
        if downloaded {
            self.downloads += 1;
        }
        self.stats
            .presented(std::time::Duration::from_secs_f64(presenting.max(0.0)));
    }

    /// Records the picture's placement (`None`: unchanged) and size,
    /// which map the pointer.
    pub fn landed(&mut self, placement: Option<Placement>, size: (u32, u32)) {
        if let Some(placement) = placement {
            self.placement = placement;
            self.placed_rect = PlacedRect::from(placement);
        }
        self.shown_size = size;
        self.update_pointer();
    }

    /// Records a signed floating-point [`PlacedRect`] (including Backdrop pan/zoom)
    /// and updates pointer mapping accordingly.
    pub fn landed_rect(&mut self, rect: Option<PlacedRect>, size: (u32, u32)) {
        if let Some(rect) = rect {
            self.placed_rect = rect;
            self.placement = rect.to_placement();
        }
        self.shown_size = size;
        self.update_pointer();
    }

    /// The frame-data line, when F10 shows it.
    pub fn panel(&self) -> Option<&hud::Panel> {
        self.panel.as_ref()
    }

    /// `running`, a replay's time, or the failure that kept the last
    /// picture.
    pub fn status(&self) -> &str {
        &self.status
    }

    /// Adds a line from the interface, such as a skipped backend.
    pub fn say(&mut self, line: String) {
        self.said.push(line);
    }

    /// Lines since the last call: events, failures, the preview, a
    /// replay's outcome.
    pub fn said(&mut self) -> Vec<String> {
        std::mem::take(&mut self.said)
    }

    fn update_pointer(&mut self) {
        let map = if self.pointer_roaming {
            to_output_rect_unbounded
        } else {
            to_output_rect
        };
        self.input.pointer = map(
            self.placed_rect,
            self.cursor.0,
            self.cursor.1,
            self.shown_size.0,
            self.shown_size.1,
        );
    }

    /// What the window shows, as the line of frame data names it: the
    /// previewed node's port, or the scene output `shown` is.
    pub fn showing(&self, report: &Report, shown: Handle) -> String {
        match &self.preview {
            Some(node) => format!("view {node}.result"),
            None => match report.outputs.iter().find(|(_, handle)| *handle == shown) {
                Some((name, _)) => format!("output {name}"),
                None => "output".to_string(),
            },
        }
    }

    /// Moves the preview to the next node, or to the graph output after
    /// the last. A previewed node is pinned, so fusion keeps it.
    fn cycle_preview(&mut self, session: &mut Session) {
        let nodes: Vec<NodeId> = session
            .graph()
            .map(|graph| graph.nodes.iter().map(|node| node.id.clone()).collect())
            .unwrap_or_default();
        if let Some(current) = self.preview.take() {
            session.unpin(&current);
            let position = nodes.iter().position(|node| *node == current);
            if let Some(next) = position.and_then(|p| nodes.get(p + 1)) {
                self.preview = Some(next.clone());
            }
        } else {
            self.preview = nodes.first().cloned();
        }
        if let Some(node) = &self.preview {
            session.pin(node.clone());
        }
        let view = self
            .preview
            .as_ref()
            .map_or("output".to_string(), ToString::to_string);
        self.attention.on_preview(
            self.preview.as_ref().map(ToString::to_string),
            (self.clock)(),
        );
        self.said.push(format!("previewing {view}"));
    }

    /// The replay's next due frame. After the last, the outcome is said
    /// and the person has the scene.
    #[cfg(feature = "documents")]
    fn replay_frame(&mut self, session: &mut Session) -> Replayed {
        let now = (self.clock)();
        let Some((replayer, since)) = &mut self.replaying else {
            return Replayed::Not;
        };
        let clock = now - *since.get_or_insert(now);
        if replayer.next_time().is_some_and(|time| time > clock) {
            return Replayed::Wait;
        }
        match replayer.next_frame(session) {
            Ok(Some(frame)) => {
                self.status = format!("replaying, {:.2} s", frame.context.time);
                Replayed::Frame(Box::new(frame.context))
            }
            Ok(None) => {
                let outcome = &replayer.outcome;
                let head = if outcome.failures.is_empty() {
                    format!(
                        "replay: ok ({} frames, {} checks)",
                        outcome.frames, outcome.checks
                    )
                } else {
                    format!(
                        "replay: {} of {} checks failed",
                        outcome.failures.len(),
                        outcome.checks
                    )
                };
                let said = std::iter::once(head)
                    .chain(outcome.lines())
                    .collect::<Vec<_>>()
                    .join("\n  ");
                self.said.push(format!("{said}; the scene is yours"));
                self.replaying = None;
                Replayed::Not
            }
            Err(error) => {
                self.said
                    .push(format!("replay stopped: {error}; the scene is yours"));
                self.replaying = None;
                Replayed::Not
            }
        }
    }

    #[cfg(not(feature = "documents"))]
    fn replay_frame(&mut self, _session: &mut Session) -> Replayed {
        Replayed::Not
    }

    fn capture_frame_telemetry(
        &mut self,
        session: &Session,
        report: &Report,
        shown: Handle,
        context: &Context,
        frame_count: u64,
    ) {
        let host = session.runtime().host();
        let output_size = host.image_size(shown).unwrap_or((0, 0));
        let fused_nodes: usize = report
            .fused
            .iter()
            .map(|(_, absorbed)| absorbed.len())
            .sum();
        let mut routed_count = 0usize;
        let mut routed_backend = String::new();
        let mut routed_bytes = 0u64;
        for placed in &report.placements {
            if placed.routed.is_some() {
                if routed_count == 0 {
                    routed_backend = placed.backend.to_owned();
                }
                routed_count += 1;
                routed_bytes += placed.uploaded + placed.downloaded;
            } else {
                routed_bytes += placed.uploaded;
            }
        }
        if routed_count == 0 {
            routed_bytes = 0;
        }
        self.last_telemetry = hud::FrameTelemetry {
            scene_time_s: context.time,
            frame_count,
            window_size: (
                context.window[0].round().max(0.0) as u32,
                context.window[1].round().max(0.0) as u32,
            ),
            window_scale: context.scale.round().max(1.0) as u32,
            output_size,
            ran_nodes: report.executed.len(),
            reused_nodes: report.reused.len(),
            fused_nodes,
            async_pending: report.pending.len(),
            let_go: report.let_go,
            routed_count,
            routed_backend,
            routed_bytes,
            mem_used_bytes: host.used_words() as u64 * 4,
            mem_budget_bytes: host.budget_words() as u64 * 4,
            downloads: self.downloads,
            present_path: self.path.clone(),
            sound_desc: self.sound.clone(),
        };
    }

    /// Updates the F10 panel: groups laid left to right as the window has room,
    /// each number in a fixed width, made again four times a second
    /// (`hud::Stats::held`), the panel never narrowing past its widest line
    /// within the window: the smoothed times; backend, window and the image
    /// shown; what ran; the Host's memory and what a frame let go to make room;
    /// presenting; then the nodes that kept the device busiest.
    fn update_hud_panel(
        &mut self,
        session: &Session,
        report: &Report,
        shown: Handle,
        context: &Context,
    ) {
        let host = session.runtime().host();
        let (width, height) = host.image_size(shown).unwrap_or((0, 0));
        let fused: usize = report
            .fused
            .iter()
            .map(|(_, absorbed)| absorbed.len())
            .sum();
        let view = self.showing(report, shown);
        let sound = match &self.sound {
            Some(sound) => format!(" | sound {sound}"),
            None => String::new(),
        };
        // Nodes routed off the main backend, and the bytes carried.
        let routed: Vec<&entelechy_graph::Placed> = report
            .placements
            .iter()
            .filter(|placed| placed.routed.is_some())
            .collect();
        let off = if routed.is_empty() {
            String::new()
        } else {
            let carried: u64 = routed.iter().map(|p| p.uploaded + p.downloaded).sum();
            let carried = carried
                + report
                    .placements
                    .iter()
                    .filter(|placed| placed.routed.is_none())
                    .map(|p| p.uploaded)
                    .sum::<u64>();
            let named: Vec<String> = routed.iter().take(4).map(|p| p.node.to_string()).collect();
            let more = if routed.len() > 4 {
                format!(" +{}", routed.len() - 4)
            } else {
                String::new()
            };
            format!(
                " | off {} {:>3}: {}{more} ({})",
                routed[0].backend,
                routed.len(),
                named.join(", "),
                entelechy_session::bench::bytes_text(carried)
            )
        };
        let mib = |bytes: u64| format!("{:>6.1} MiB", bytes as f64 / (1024.0 * 1024.0));
        let used = host.used_words() as u64 * 4;
        let budget = host.budget_words() as u64 * 4;
        let share = (used * 100).checked_div(budget).unwrap_or(0);
        let groups = [
            format!(
                "{}{off} | window {}x{} x{:.0} | {view} {width}x{height}",
                session.runtime().backend_name(),
                context.window[0],
                context.window[1],
                context.scale,
            ),
            format!(
                "ran {:>4} reused {:>4} fused {fused:>3} | async {:>2}",
                report.executed.len(),
                report.reused.len(),
                report.pending.len(),
            ),
            format!(
                "mem {} / {} ({share:>3}%){}",
                mib(used),
                mib(budget),
                if report.let_go > 0 {
                    format!(" let go {:>3} past the budget", report.let_go)
                } else {
                    String::new()
                }
            ),
            format!("{} | downloads {:>5}{sound}", self.path, self.downloads),
            format!(
                "t {:>8.1} s{}",
                context.time,
                if self.paused() { " paused" } else { "" }
            ),
        ];
        // As many groups to a line as the physical window width has room for
        // (`context.window` is already in physical pixels on native and web).
        let scale = context.scale.round().max(1.0) as u32;
        let columns =
            ((context.window[0] as u32).saturating_sub(scale) / (6 * scale)).max(40) as usize;
        let said = self.stats.held(|stats| {
            let mut first = vec![stats.times()];
            first.extend(groups);
            let mut said = hud::flow(&first, columns);
            said.extend(hud::flow(&stats.waiting(8), columns));
            said.extend(hud::flow(&stats.busiest(12), columns));
            said
        });
        let min_cols = self.stats.widest().min(columns);
        if self.panel.is_some()
            && self
                .panel_cache
                .as_ref()
                .is_some_and(|(prev, prev_scale, prev_cols)| {
                    *prev_scale == scale && *prev_cols == min_cols && prev == &said
                })
        {
            return;
        }
        self.panel = Some(hud::lines_at_least(&said, scale, min_cols));
        self.panel_cache = Some((said, scale, min_cols));
    }
}

/// A button (0 left, 1 right, 2 middle) or a key, by its code.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Held {
    Button(u8),
    Key(i32),
}

/// A replay's answer for the next frame.
#[cfg_attr(not(feature = "documents"), allow(dead_code))]
enum Replayed {
    Wait,
    Frame(Box<Context>),
    Not,
}

/// The scene's picture ([`Session::picture_of`]), else the graph's
/// first output.
fn displayed(session: &Session, report: &Report) -> Handle {
    session.picture_of(report).unwrap_or(report.output)
}

/// The output a sound device plays ([`Session::sound_of`]).
fn sound(session: &Session, report: &Report) -> Option<Handle> {
    session.sound_of(report).map(|(handle, _)| handle)
}

fn wrap_text(text: &str, columns: usize, max_lines: usize) -> Vec<String> {
    let columns = columns.max(20);
    let mut lines = Vec::new();
    for raw in text.lines() {
        let mut current = String::new();
        for word in raw.split_whitespace() {
            let needed = if current.is_empty() {
                word.chars().count()
            } else {
                current.chars().count() + 1 + word.chars().count()
            };
            if needed <= columns {
                if !current.is_empty() {
                    current.push(' ');
                }
                current.push_str(word);
            } else {
                if !current.is_empty() {
                    lines.push(std::mem::take(&mut current));
                    if lines.len() >= max_lines {
                        return lines;
                    }
                }
                let mut rest = word;
                while rest.chars().count() > columns {
                    let split = rest
                        .char_indices()
                        .nth(columns)
                        .map_or(rest.len(), |(idx, _)| idx);
                    lines.push(rest[..split].to_owned());
                    if lines.len() >= max_lines {
                        return lines;
                    }
                    rest = &rest[split..];
                }
                current.push_str(rest);
            }
        }
        if !current.is_empty() {
            lines.push(current);
            if lines.len() >= max_lines {
                return lines;
            }
        }
    }
    if lines.is_empty() {
        lines.push(String::new());
    }
    lines
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU64, Ordering};

    static NOW: AtomicU64 = AtomicU64::new(0);

    fn clock() -> f64 {
        f64::from_bits(NOW.load(Ordering::SeqCst))
    }

    fn at(seconds: f64) {
        NOW.store(seconds.to_bits(), Ordering::SeqCst);
    }

    /// A button's contacts chattering, released and pressed again within
    /// the settling time, is the button held; a release that settles lets
    /// go of it.
    #[test]
    fn a_chattering_pad_button_is_held_once() {
        use super::{PAD_SETTLE, PadButton, Play};
        let select = entelechy_kernel::pad::SELECT;
        at(10.0);
        let mut play = Play::new(clock);
        play.pad_button(PadButton::Select, true);
        play.settle_pad();
        assert!(play.input.button(select));
        at(10.016);
        play.pad_button(PadButton::Select, false);
        at(10.020);
        play.settle_pad();
        assert!(play.input.button(select), "a release not yet settled");
        play.pad_button(PadButton::Select, true);
        at(10.024);
        play.pad_button(PadButton::Select, false);
        at(10.024 + PAD_SETTLE * 0.5);
        play.settle_pad();
        assert!(
            play.input.button(select),
            "pressed again within the settling time"
        );
        at(10.024 + PAD_SETTLE + 0.001);
        play.settle_pad();
        assert!(!play.input.button(select), "a release settled lets go");
    }

    /// Failures differing only in numbers are one run, reported once.
    #[test]
    fn a_run_of_one_failure_is_printed_once() {
        let side = |v: &str| {
            format!(
                "evaluation failed: node `canvas`: `domain` resolves to window() / 2, whose sides must be positive whole numbers, found {v}"
            )
        };
        let mut reporting = super::Reporting::default();
        assert!(reporting.failed(&side("953.5")), "the first one is news");
        for size in ["945.5", "939.5", "937.5", "933.5"] {
            assert!(!reporting.failed(&side(size)), "{size} is the same failure");
        }
        // Another node, or another fault, is another failure.
        assert!(reporting.failed(&side("933.5").replace("canvas", "heat")));
        assert!(reporting.failed("evaluation failed: node `bodies`: integer overflow"));

        // A working frame ends the run once; the failure is then new.
        assert!(reporting.worked());
        assert!(!reporting.worked(), "nothing was failing");
        assert!(reporting.failed(&side("953.5")));
    }

    use super::*;

    #[test]
    fn letterboxes_and_scales_without_distortion() {
        let pixels = vec![[1.0, 0.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0]];
        let mut frame = vec![0xFFFF_FFFF; 8 * 2];
        let placed = present(&pixels, 2, 1, 8, 2, &mut frame);
        assert_eq!(
            placed,
            Placement {
                x: 2,
                y: 0,
                width: 4,
                height: 2
            }
        );
        assert_eq!(frame[0], 0, "left letterbox column is black");
        assert_eq!(frame[2], 0x00FF_0000);
        assert_eq!(frame[4], 0x0000_00FF);
        assert_eq!(frame[10], 0x00FF_0000, "second row is a scaled copy");
        let mut frame = vec![0xFFFF_FFFF; 4 * 4];
        present(&pixels, 2, 1, 4, 4, &mut frame);
        assert_eq!(frame[0], 0, "top letterbox row is black");
        assert_eq!(frame[4], 0x00FF_0000);
        assert_eq!(frame[7], 0x0000_00FF);
        assert_eq!(frame[12], 0, "bottom letterbox row is black");
    }

    #[test]
    fn window_positions_map_to_output_pixels() {
        let placed = Placement {
            x: 2,
            y: 0,
            width: 4,
            height: 2,
        };
        assert_eq!(to_output(&placed, 2.0, 0.0, 2, 1), [0.0, 0.0]);
        assert_eq!(to_output(&placed, 4.0, 1.0, 2, 1), [1.0, 0.0]);
        assert_eq!(
            to_output(&placed, 0.0, 5.0, 2, 1),
            [0.0, 0.0],
            "letterbox clamps"
        );
        assert_eq!(key_code("a"), Some(65));
        assert_eq!(key_code("ArrowLeft"), Some(37));
        assert_eq!(key_code("F5"), None);
        // A character typed with shift is the key under it.
        assert_eq!(key_code(";"), Some(186));
        assert_eq!(key_code(":"), Some(186));
        assert_eq!(key_code("("), Some(57));
        assert_eq!(key_code("{"), key_code("["));
        assert_eq!(key_code("\""), Some(222));
        assert_eq!(key_code("\\"), Some(220));
        assert_eq!(key_code("Delete"), Some(46));
        assert_eq!(key_code("Super"), Some(91));
    }

    #[cfg(feature = "documents")]
    #[test]
    fn broken_scene_shows_on_canvas_fault_panel_until_repaired() {
        fn zero_clock() -> f64 {
            0.0
        }
        let store = std::sync::Arc::new(entelechy_session::Memory::default());
        let scene = std::path::Path::new("scene.esn");
        store.put(scene, b"output result <- missing.result;\n".to_vec());
        let runtime =
            entelechy_session::Session::runtime_for("cpu", entelechy_session::Limits::default())
                .unwrap();
        let mut session = entelechy_session::Session::open_in(store.clone(), scene, None, runtime);
        let _ = session.sync();
        let mut play = Play::new(zero_clock);
        let view = View {
            window: [960.0, 540.0],
            scale: 1.0,
            rate: 0.0,
            queued: 0,
        };
        assert!(matches!(play.frame(&mut session, view), Frame::Failed));
        assert!(
            play.panel().is_some(),
            "fault banner renders on canvas even with F10 off"
        );

        store.put(
            scene,
            b"node k: kernel { requires { field.write; } output result: Image; domain = vec2(4, 4); compute { return vec4(0.0, 0.0, 0.0, 1.0); } }\noutput result <- k.result;\n"
                .to_vec(),
        );
        let _ = session.sync();
        assert!(matches!(play.frame(&mut session, view), Frame::Shown(_)));
        assert!(
            play.panel().is_none(),
            "fault banner vanishes to zero pixels once a frame succeeds"
        );
    }

    #[cfg(feature = "documents")]
    #[test]
    fn host_resident_sound_is_heard_immediately_when_overlapping() {
        use entelechy_abi::{Handle, Invocation, Scope};
        use entelechy_kernel::{Backend, Check, ExecutionError, Prepared, Runtime};
        use entelechy_rules::backend::Checked;

        struct OverlappingCpu(entelechy_cpu::CpuBackend);
        struct OkCheck;
        impl Check for OkCheck {
            fn wait(self: Box<Self>) -> Result<(), ExecutionError> {
                Ok(())
            }
        }
        impl Backend for OverlappingCpu {
            fn name(&self) -> &'static str {
                "overlap-cpu"
            }
            fn has_device(&self) -> bool {
                true
            }
            fn submitted(&self) -> Option<Box<dyn Check>> {
                Some(Box::new(OkCheck))
            }
            fn prepare(
                &self,
                module: &entelechy_ir::Validated,
            ) -> Result<Box<dyn Prepared>, String> {
                self.0.prepare(module)
            }
            fn execute(
                &self,
                prepared: &dyn Prepared,
                module: &entelechy_ir::Validated,
                invocation: &Invocation,
                scope: &mut Scope<'_>,
            ) -> Result<Vec<Handle>, ExecutionError> {
                Backend::execute(&self.0, prepared, module, invocation, scope)
            }
            fn execute_checked(
                &self,
                prepared: &dyn Prepared,
                module: &entelechy_ir::Validated,
                invocation: &Invocation,
                scope: &mut Scope<'_>,
            ) -> Result<Checked, ExecutionError> {
                let outs = Backend::execute(&self.0, prepared, module, invocation, scope)?;
                Ok((outs, Some(Box::new(OkCheck))))
            }
        }

        fn zero_clock() -> f64 {
            0.0
        }
        let store = std::sync::Arc::new(entelechy_session::Memory::default());
        let scene = std::path::Path::new("scene.esn");
        store.put(
            scene,
            b"node pic: kernel { requires { field.write; } output result: Image; domain = vec2(2, 2); compute { return vec4(0.0, 0.0, 0.0, 1.0); } }
node snd: kernel { requires { field.write; } output result: Rows<Vec2>; domain = 4; compute { return vec2(0.25, -0.25); } }
output picture <- pic.result;
output sound <- snd.result to sound;
"
            .to_vec(),
        );
        let runtime = Runtime::with_backends(
            1 << 20,
            Box::new(OverlappingCpu(entelechy_cpu::CpuBackend)),
            None,
        );
        let mut session = entelechy_session::Session::open_in(store, scene, None, runtime);
        let _ = session.sync();
        let mut play = Play::new(zero_clock);
        let view = View {
            window: [4.0, 4.0],
            scale: 1.0,
            rate: 48_000.0,
            queued: 0,
        };
        let Frame::Shown(shown) = play.frame(&mut session, view) else {
            panic!("expected Frame::Shown");
        };
        assert!(session.overlaps());
        let sound = shown.sound.expect("sound handle");
        let words = play
            .heard(&mut session, sound)
            .expect("host-resident sound returns immediately on frame 0");
        assert_eq!(words.len(), 8);
        assert_eq!(f32::from_bits(words[0]), 0.25);
        assert_eq!(f32::from_bits(words[1]), -0.25);
    }

    #[cfg(feature = "documents")]
    #[test]
    fn f10_panel_fits_physical_window_on_hidpi() {
        fn zero_clock() -> f64 {
            0.0
        }
        let store = std::sync::Arc::new(entelechy_session::Memory::default());
        let scene = std::path::Path::new("scene.esn");
        store.put(
            scene,
            b"node k: kernel { requires { field.write; } output result: Image; domain = vec2(4, 4); compute { return vec4(0.0, 0.0, 0.0, 1.0); } }\noutput result <- k.result;\n"
                .to_vec(),
        );
        let runtime =
            entelechy_session::Session::runtime_for("cpu", entelechy_session::Limits::default())
                .unwrap();
        let mut session = entelechy_session::Session::open_in(store, scene, None, runtime);
        let _ = session.sync();
        let mut play = Play::new(zero_clock);
        play.key(&mut session, "F10", true);
        // 1440x900 @ 2x Retina passes physical pixels [2880, 1800] and scale 2.0.
        let view = View {
            window: [2880.0, 1800.0],
            scale: 2.0,
            rate: 0.0,
            queued: 0,
        };
        assert!(matches!(play.frame(&mut session, view), Frame::Shown(_)));
        let panel = play.panel().expect("F10 panel rendered");
        assert!(
            panel.width <= 2880,
            "F10 panel width {} must fit inside physical 2880px Retina window",
            panel.width
        );
    }
}
