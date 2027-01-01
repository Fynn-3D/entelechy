//! Reusable bridge for mounting a self-hosted Shell scene (`S`) over any live
//! target world (`W`) sharing one [`Warm`] backend.
//!
//! Host stays minimal and product-agnostic: it exposes only general IO
//! primitives (`= stage` / `to stage`, `= protocol` / `to protocol`) and direct
//! native Typed-Field (`FieldData` / `Image`) projections into the Shell's
//! declared `__world__/*` inputs — zero JSON round-trip on the `W -> S` data
//! plane. All UI, layout, widgets, and editing workflows live inside `S`'s
//! `.ent` Kernels and `.esn` Graph.

mod dispatch;
mod fields;
mod meta;
mod project;
#[cfg(test)]
mod tests;

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use entelechy_graph::Report;
use entelechy_kernel::{
    Context, Handle,
    clock::{self, Moment},
};
use entelechy_session::capsule::{Capsule, SandboxPolicy, VerifiedCapsule, enforce_limits};
use entelechy_session::{
    Change, Kept, Origin, ProtocolOutput, Session, ShellRoute, Store, TableElement, Warm,
};
use entelechy_stage::{Play, View};
use serde_json::{Value as Json, json};

use self::dispatch::{
    ComposeDragKey, UndoEntry, execute_protocol_line_with_state, extract_reply_error,
};
use self::fields::{
    Row, SEED_PNG_1X1, ThumbAtlasState, decode_protocol_requests, empty_thumbs_image,
    pack_rows_for_table,
};
use self::meta::{CachedGraphMeta, GraphStamp, params_signature};
use self::project::{
    StatusSnapshot, WorldTable, build_edges_rows, build_kernels_rows, build_nodes_rows,
    build_params_rows, build_ports_rows, build_proto_log_rows, build_status_rows,
    build_swatches_rows, build_timings_rows, compact_wire_snippet,
};

/// One declared `__world__/*` Shell input resolved once per Shell reload into
/// its canonical [`WorldTable`] tag and compiled [`TableElement`] layout.
struct BoundWorldInput {
    table: WorldTable,
    input_name: String,
    layout: Option<TableElement>,
}

/// How often `ShellBridge` refreshes live telemetry (`status` / `timings` / `nodes`).
const SHELL_POLL_INTERVAL: Duration = Duration::from_millis(250);

/// How often `ShellBridge` polls disk for Shell `.ent`/`.esn` hot-reloads (2 Hz).
const SHELL_DISK_SYNC_INTERVAL: Duration = Duration::from_millis(500);

/// How often live node thumbnail previews refresh while toggled ON (~8 Hz).
const SHELL_THUMB_INTERVAL: Duration = Duration::from_millis(120);

/// Hard per-tick wall-clock budget for incremental GPU thumbnail readbacks so
/// heavy 3A scenes with dozens of 1024p/4K textures never stall the UI loop.
const SHELL_THUMB_BUDGET: Duration = Duration::from_millis(4);

/// Maximum number of pre-`compose` world snapshots retained in the Shell Undo stack.
const SHELL_UNDO_LIMIT: usize = 32;

/// Maximum number of recent raw protocol / hot-reload events projected to `__world__/proto_log.json`.
const SHELL_PROTO_LOG_LIMIT: usize = 32;

/// Coalescing window for continuous slider drags (`param` log entries and
/// `compose` node-local Undo snapshots) so dragging at 60-120 Hz stays smooth
/// without flooding the 32-entry protocol timeline or taking 60 GPU snapshots/s.
const SHELL_DRAG_COALESCE_WINDOW: Duration = Duration::from_millis(450);

fn elapsed_since(earlier: Option<Moment>, now: Option<Moment>) -> Duration {
    match (earlier, now) {
        (Some(a), Some(b)) => b.since(a),
        _ => Duration::ZERO,
    }
}

/// Checks whether a Creation Protocol request emitted by a sandboxed `.entc`
/// Shell cartridge attempts to escape the in-memory session boundary into host
/// storage, scene source files, or outbound network fetches.
fn capsule_shell_op_denial(req: &Json) -> Option<String> {
    let op = req.get("op").and_then(Json::as_str)?;
    match op {
        "save" | "document" | "verify" | "open" => Some(format!(
            "sandboxed `.entc` Shell cartridge is not permitted to invoke `{op}`"
        )),
        "snapshot" if req.get("to").is_some() => Some(
            "sandboxed `.entc` Shell cartridge may use in-memory `snapshot` `slot`s, not file `to`"
                .to_owned(),
        ),
        "restore" if req.get("from").is_some() => Some(
            "sandboxed `.entc` Shell cartridge may use in-memory `restore` `slot`s, not file `from`"
                .to_owned(),
        ),
        "universe" => match req.get("action").and_then(Json::as_str) {
            Some("spawn") | Some("save") => Some(format!(
                "sandboxed `.entc` Shell cartridge is not permitted to invoke `universe` action `{}`",
                req.get("action").and_then(Json::as_str).unwrap_or("")
            )),
            _ => None,
        },
        _ => None,
    }
}

/// One raw protocol or disk hot-reload event recorded by the Host bridge.
#[derive(Clone, Debug)]
struct ProtoLogEntry {
    seq: u64,
    origin: i32, // 0 = shell, 1 = agent (external protocol), 2 = disk (file hot-reload)
    op: String,
    channel: String,
    ok: bool,
    ms: f32,
    req: String,
    rep: String,
    target_key: Option<String>,
    recorded_at: Option<Moment>,
}

/// Host-side telemetry snapshot passed from the presentation loop into
/// [`ShellBridge::step`].
#[derive(Clone, Debug, Default)]
pub struct TargetMeta {
    /// Whether the target world's clock is currently paused.
    pub paused: bool,
    /// Target world's scene clock in seconds (`Play::time`).
    pub time: f32,
    /// Smoothed presentation frame rate in frames per second.
    pub fps: f32,
    /// Last frame evaluation time in milliseconds (GPU when clocked, else CPU).
    pub frame_ms: f32,
    /// Smoothed target CPU evaluation time in milliseconds (waits excluded).
    pub cpu_ms: f32,
    /// Smoothed target GPU hardware busy time in milliseconds when clocked.
    pub gpu_ms: Option<f32>,
    /// Smoothed target CPU-waiting-on-device stall time in milliseconds.
    pub wait_ms: f32,
    /// Smoothed swapchain presentation time in milliseconds.
    pub present_ms: f32,
    /// Target world's last rendered picture size in pixels.
    pub world_size: (u32, u32),
    /// Short status or error summary from the target world, if any.
    pub status_line: String,
}

/// Outcome of one [`ShellBridge::step`] evaluation over a target world frame.
pub enum ShellStepOutcome {
    /// The Shell is mounted but toggled off (`F12`): present target directly.
    Inactive,
    /// The Shell evaluated cleanly and produced a picture to present.
    Rendered {
        /// Output picture handle inside [`ShellBridge::session`].
        picture: Handle,
        /// Full evaluation report of the Shell graph.
        report: Box<Report>,
        /// Whether a `to protocol` command mutated the target world this frame.
        mutated: bool,
    },
    /// The Shell failed to load, evaluate, or emit a picture; routing has been
    /// reset to passthrough so the Host falls back atomically to the target world.
    Fallback {
        /// Newly reported fault message (`None` if identical to the previous frame).
        new_error: Option<String>,
    },
}

/// Live coordinator mounting a Shell [`Session`] over any target world on a
/// shared [`Warm`] backend.
pub struct ShellBridge {
    session: Session,
    overlay: Option<Arc<Kept>>,
    virtual_dir: Option<PathBuf>,
    active: bool,
    route: ShellRoute,
    last_cmd: Option<String>,
    last_target_root: Option<PathBuf>,
    last_target_stamp: GraphStamp,
    last_shell_stamp: GraphStamp,
    bound_inputs: Vec<BoundWorldInput>,
    wanted_tables: u16,
    graph_meta: CachedGraphMeta,
    last_param_sig: u64,
    last_paused: Option<bool>,
    last_dirty: Option<bool>,
    last_preview_node: Option<String>,
    thumbs_enabled: bool,
    last_thumbs_enabled: Option<bool>,
    thumb_atlas: ThumbAtlasState,
    last_thumb_tick: Option<Moment>,
    last_failing: Option<String>,
    last_proto_error: Option<String>,
    proto_log: VecDeque<ProtoLogEntry>,
    proto_log_seq: u64,
    last_proto_log_seq: u64,
    last_history_rev: u64,
    last_attempt_count: usize,
    history_synced: bool,
    undo_stack: Vec<UndoEntry>,
    redo_stack: Vec<UndoEntry>,
    last_compose_drag: Option<ComposeDragKey>,
    last_status_tick: Option<Moment>,
    last_sync: Option<Moment>,
    last_error: Option<String>,
    /// True when mounted from a sealed `.entc` capsule cartridge rather than a
    /// local trusted source Shell. Sandboxed cartridges are denied host-disk
    /// and source-exfiltration protocol ops unless explicitly opted in.
    capsule_sandboxed: bool,
    /// Explicit host opt-in allowing a mounted `.entc` Shell cartridge to
    /// issue disk-persisting or source-reading protocol ops (`save`,
    /// `document`, etc.). Defaults to `false`.
    allow_capsule_disk_access: bool,
}

impl ShellBridge {
    /// True when a verified `.entc` capsule declares `device.read.stage`
    /// (`input ... = stage;`), identifying it as a self-hosted Shell cartridge
    /// that mounts over a live world rather than replacing it.
    pub fn is_shell_capsule(verified: &VerifiedCapsule) -> bool {
        verified
            .trust
            .capabilities
            .iter()
            .any(|cap| cap == "device.read.stage")
    }

    /// Opens a signed Post-Quantum World Capsule (`.entc`) as a zero-dependency
    /// Shell over `warm`, verifying its cryptographic signature and IR proofs
    /// and enforcing `policy` before mounting.
    pub fn open_capsule_on_warm(
        warm: &Warm,
        bytes: &[u8],
        policy: &SandboxPolicy,
    ) -> Result<Self, String> {
        Self::open_capsule_on_warm_with_turns(warm, bytes, policy, false)
    }

    /// Opens an already-verified `.entc` capsule as a Shell over `warm`,
    /// enforcing `policy` before mounting (avoids re-verifying when the caller
    /// already inspected [`Self::is_shell_capsule`]).
    pub fn open_verified_capsule_on_warm(
        warm: &Warm,
        verified: VerifiedCapsule,
        policy: &SandboxPolicy,
    ) -> Result<Self, String> {
        Self::open_verified_capsule_on_warm_with_turns(warm, verified, policy, false)
    }

    /// Opens a signed `.entc` World Capsule as a Shell over `warm`. When
    /// `turns` is true (browser pages on `wasm32-unknown-unknown`), Kernels
    /// prepare incrementally across [`Self::sync_turn`] calls.
    pub fn open_capsule_on_warm_with_turns(
        warm: &Warm,
        bytes: &[u8],
        policy: &SandboxPolicy,
        turns: bool,
    ) -> Result<Self, String> {
        let verified = Capsule::verify(bytes)?;
        Self::open_verified_capsule_on_warm_with_turns(warm, verified, policy, turns)
    }

    /// Opens an already-verified `.entc` capsule as a Shell over `warm`,
    /// optionally preparing Kernels incrementally across [`Self::sync_turn`].
    ///
    /// Refuses non-Shell capsules (missing `device.read.stage`), enforces
    /// `policy` with explicit protocol device access for the Shell boundary,
    /// and confines the mounted cartridge's `to protocol` output to safe
    /// interactive operations unless [`Self::set_capsule_disk_access`] is enabled.
    pub fn open_verified_capsule_on_warm_with_turns(
        warm: &Warm,
        mut verified: VerifiedCapsule,
        policy: &SandboxPolicy,
        turns: bool,
    ) -> Result<Self, String> {
        if !Self::is_shell_capsule(&verified) {
            return Err(format!(
                "capsule `{}` is not a Shell cartridge (missing `device.read.stage` capability)",
                verified.trust.title
            ));
        }
        let shell_policy = policy.clone().with_protocol(true);
        let clamped = enforce_limits(&shell_policy, &mut verified, warm.limits())?;
        let runtime = warm.runtime_with_limits(clamped);
        let (session, _said) = Session::open_capsule_on(runtime, verified, turns)?;
        let mut bridge = Self::from_session(session, None, None);
        bridge.capsule_sandboxed = true;
        if !turns && bridge.session.graph().is_none() {
            bridge.last_error = Some("shell capsule did not load a graph".to_owned());
        }
        bridge.last_sync = clock::now();
        Ok(bridge)
    }

    /// Grants or revokes host-disk and source-read protocol operations (`save`,
    /// `document`, file-backed `snapshot`/`restore`, `universe save`/`spawn`,
    /// `verify`, `open`) for a mounted `.entc` Shell cartridge.
    pub fn set_capsule_disk_access(&mut self, allow: bool) {
        self.allow_capsule_disk_access = allow;
    }

    /// Opens a source-backed Shell scene on `warm` over `base_store`, layering
    /// an in-memory [`Kept`] overlay for virtual `__world__/*.json` tables while
    /// preserving live disk hot-reload for the Shell's own `.esn` and `.ent` files.
    pub fn open_on_warm(
        warm: &Warm,
        base_store: Arc<dyn Store>,
        scene: &Path,
        library: Option<&Path>,
    ) -> Result<Self, String> {
        Self::open_on_warm_with_turns(warm, base_store, scene, library, false)
    }

    /// Opens a source-backed Shell scene on `warm` over `base_store`. When
    /// `turns` is true (browser pages on `wasm32-unknown-unknown` where no
    /// worker threads exist), Kernels prepare incrementally across
    /// [`Self::sync_turn`] calls instead of blocking on open.
    pub fn open_on_warm_with_turns(
        warm: &Warm,
        base_store: Arc<dyn Store>,
        scene: &Path,
        library: Option<&Path>,
        turns: bool,
    ) -> Result<Self, String> {
        let overlay = Arc::new(Kept::new(base_store));
        let virtual_dir = scene
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .join("__world__");

        let mut session = Session::open_in(
            Arc::clone(&overlay) as Arc<dyn Store>,
            scene,
            library,
            warm.runtime(),
        );
        if turns {
            session.set_background(true);
        }

        let mut bridge = Self::from_session(session, Some(overlay), Some(virtual_dir));
        bridge.seed_initial_virtual_tables();
        let events = if turns {
            bridge.session.sync_a_turn()
        } else {
            bridge.session.sync()
        };
        if bridge.session.graph().is_none() {
            let reason: Vec<String> = events
                .iter()
                .filter_map(|ev| match ev {
                    entelechy_session::Event::Rejected { path, error } => {
                        Some(format!("{}: {error}", path.display()))
                    }
                    entelechy_session::Event::SceneRejected(error) => Some(error.to_string()),
                    _ => None,
                })
                .collect();
            if !reason.is_empty() {
                bridge.last_error = Some(reason.join("; "));
            }
        }
        bridge.last_sync = clock::now();
        Ok(bridge)
    }

    fn from_session(
        session: Session,
        overlay: Option<Arc<Kept>>,
        virtual_dir: Option<PathBuf>,
    ) -> Self {
        Self {
            session,
            overlay,
            virtual_dir,
            active: true,
            route: ShellRoute::default(),
            last_cmd: None,
            last_target_root: None,
            last_target_stamp: GraphStamp::default(),
            last_shell_stamp: GraphStamp::default(),
            bound_inputs: Vec::new(),
            wanted_tables: 0,
            graph_meta: CachedGraphMeta::default(),
            last_param_sig: 0,
            last_paused: None,
            last_dirty: None,
            last_preview_node: None,
            thumbs_enabled: false,
            last_thumbs_enabled: None,
            thumb_atlas: ThumbAtlasState::default(),
            last_thumb_tick: None,
            last_failing: None,
            last_proto_error: None,
            proto_log: VecDeque::with_capacity(SHELL_PROTO_LOG_LIMIT),
            proto_log_seq: 0,
            last_proto_log_seq: 0,
            last_history_rev: 0,
            last_attempt_count: 0,
            history_synced: false,
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
            last_compose_drag: None,
            last_status_tick: None,
            last_sync: clock::now(),
            last_error: None,
            capsule_sandboxed: false,
            allow_capsule_disk_access: false,
        }
    }

    /// Number of Shell Kernels still waiting to prepare in turn-based hosts.
    pub fn preparing_left(&self) -> usize {
        self.session.preparing_left()
    }

    /// Advances turn-based Kernel preparation for the Shell session.
    pub fn sync_turn(&mut self) -> Result<Vec<String>, String> {
        self.session.sync_turn_checked()
    }

    /// Whether the Shell is currently active (`true`) or bypassed (`false`).
    pub fn is_active(&self) -> bool {
        self.active
    }

    /// Enables or disables the Shell overlay. Disabling immediately resets
    /// input/viewport routing to passthrough so the target world owns the window.
    pub fn set_active(&mut self, active: bool) {
        self.active = active;
        if !active {
            self.route = ShellRoute::default();
        }
    }

    /// Toggles the Shell active state (`F12`) and returns the new active flag.
    pub fn toggle(&mut self) -> bool {
        let next = !self.active;
        self.set_active(next);
        next
    }

    /// Current input/viewport routing emitted by the Shell, or passthrough when
    /// inactive or faulted.
    pub fn route(&self) -> ShellRoute {
        if self.active {
            self.route
        } else {
            ShellRoute::default()
        }
    }

    /// Computes the [`View`] that the target world should evaluate under given
    /// the full window view and the Shell's current `to stage` viewport route.
    /// Dimensions are floored to positive whole pixels because target scenes
    /// with `domain = window()` require whole-number domain extents.
    pub fn target_view(&self, full_view: View) -> View {
        if !self.active {
            return full_view;
        }
        if let Some([_, _, w, h]) = self.route.viewport {
            View {
                window: [w.floor().max(1.0), h.floor().max(1.0)],
                ..full_view
            }
        } else {
            full_view
        }
    }

    /// Maps window pixel coordinates `(x, y)` into the target world's
    /// sub-viewport coordinate space.
    pub fn map_target_pointer(&self, x: f32, y: f32) -> (f32, f32) {
        if !self.active {
            return (x, y);
        }
        if let Some([vx, vy, _, _]) = self.route.viewport {
            (x - vx.floor(), y - vy.floor())
        } else {
            (x, y)
        }
    }

    /// Borrows the Shell [`Session`] (for zero-copy GPU swapchain presentation).
    pub fn session(&self) -> &Session {
        &self.session
    }

    /// Mutably borrows the Shell [`Session`] (for picture download fallback).
    pub fn session_mut(&mut self) -> &mut Session {
        &mut self.session
    }

    /// Marks the target projection dirty so `__world__/*.json` refreshes on the
    /// next [`Self::step`] (for example after switching target scenes).
    pub fn invalidate_projection(&mut self) {
        self.last_target_root = None;
        self.last_target_stamp.clear();
        self.graph_meta.clear();
        self.last_param_sig = 0;
        self.last_paused = None;
        self.last_dirty = None;
        self.last_preview_node = None;
        self.last_thumbs_enabled = None;
        self.last_thumb_tick = None;
        self.thumb_atlas.clear();
        self.last_failing = None;
        self.last_proto_error = None;
        self.history_synced = false;
        self.last_history_rev = 0;
        self.last_attempt_count = 0;
        self.undo_stack.clear();
        self.redo_stack.clear();
        self.last_compose_drag = None;
        self.last_status_tick = None;
    }

    /// Records one raw Creation Protocol or file hot-reload event into the
    /// Shell's ring buffer (`__world__/proto_log.json`, policy-free facts only)
    /// and forwards the live response into `= protocol`.
    ///
    /// `origin`: `0` = Shell UI, `1` = external Agent (`--serve`/WebSocket/MCP/stdin),
    /// `2` = disk hot-reload (`Origin::Document`).
    pub fn record_protocol_event(
        &mut self,
        origin: i32,
        channel: &str,
        op: &str,
        request: &str,
        response: &str,
        elapsed_ms: f32,
    ) {
        let now = clock::now();
        let target_key = (origin == 0)
            .then(|| match op {
                "param" => crate::parse_request(request)
                    .ok()
                    .and_then(|(_, req)| req.get("name").and_then(Json::as_str).map(str::to_owned)),
                "read" | "write" => crate::parse_request(request).ok().and_then(|(_, req)| {
                    req.get("node")
                        .or_else(|| req.get("output"))
                        .or_else(|| req.get("input"))
                        .and_then(Json::as_str)
                        .map(str::to_owned)
                }),
                "pause" => Some("pause".to_owned()),
                _ => None,
            })
            .flatten();
        let ok = extract_reply_error(response).is_none();
        if !ok {
            self.last_proto_error = extract_reply_error(response);
        } else if origin != 2 {
            self.last_proto_error = None;
        }
        let ms = if elapsed_ms.is_finite() {
            elapsed_ms.max(0.0)
        } else {
            0.0
        };
        let req_snip = compact_wire_snippet(request, 96);
        let rep_snip = compact_wire_snippet(response, 96);
        let coalesced = if let (Some(key), Some(last)) =
            (target_key.as_ref(), self.proto_log.back_mut())
            && last.origin == 0
            && last.op == op
            && last.target_key.as_deref() == Some(key.as_str())
            && matches!((last.recorded_at, now), (Some(a), Some(b)) if b.since(a) <= SHELL_DRAG_COALESCE_WINDOW)
        {
            self.proto_log_seq = self.proto_log_seq.saturating_add(1);
            last.seq = self.proto_log_seq;
            last.ok = ok;
            last.ms = ms;
            last.req = req_snip.clone();
            last.rep = rep_snip.clone();
            last.recorded_at = now;
            true
        } else {
            false
        };
        if !coalesced {
            self.proto_log_seq = self.proto_log_seq.saturating_add(1);
            let entry = ProtoLogEntry {
                seq: self.proto_log_seq,
                origin,
                op: compact_wire_snippet(op, 16),
                channel: compact_wire_snippet(channel, 16),
                ok,
                ms,
                req: req_snip,
                rep: rep_snip,
                target_key,
                recorded_at: now,
            };
            if self.proto_log.len() >= SHELL_PROTO_LOG_LIMIT {
                self.proto_log.pop_front();
            }
            self.proto_log.push_back(entry);
        }
        if !response.is_empty() && origin != 2 {
            let _ = self.session.feed_protocol_reply(response);
        }
        if !coalesced {
            self.last_status_tick = None;
        }
    }

    /// Number of recent protocol/reload events currently retained in the ring buffer.
    pub fn proto_log_len(&self) -> usize {
        self.proto_log.len()
    }

    /// Evaluates one Shell frame over `target`'s picture and state, returning
    /// the Shell's rendered picture or an atomic fallback signal.
    pub fn step(
        &mut self,
        target: &mut Session,
        mut target_play: Option<&mut Play>,
        target_view: View,
        target_picture: Option<Handle>,
        shell_ctx: &Context,
        meta: TargetMeta,
    ) -> ShellStepOutcome {
        if !self.active {
            return ShellStepOutcome::Inactive;
        }

        // Detect target scene switches (e.g. `Ctrl+O` / drag-drop) without
        // allocating a `PathBuf` on steady-state frames, and keep interactive
        // edits safely inside an in-memory working buffer until explicit `save`.
        if self.last_target_root.as_deref() != Some(target.root()) {
            self.last_target_root = Some(target.root().to_path_buf());
            self.undo_stack.clear();
            self.redo_stack.clear();
            self.last_proto_error = None;
            self.last_dirty = None;
            self.history_synced = false;
            self.last_history_rev = 0;
            self.last_attempt_count = 0;
        }
        target.enable_working_buffer();
        self.sync_disk_history(target);

        // Keep asynchronous GPU hardware timestamp clocking enabled on the
        // target world while the Shell overlay is visible so live profilers
        // display real hardware GPU + CPU + wait + present breakdowns. Never
        // toggle `self.session.set_clocked` because both sessions share the
        // same `Warm` GPU backend.
        if let Some(play) = target_play.as_deref_mut() {
            if !play.always_clocked() {
                play.set_always_clocked(target, true);
            }
        } else {
            target.set_clocked(true);
        }

        // 1. Poll disk for source-backed Shell `.ent`/`.esn` hot-reloads first
        //    (skipped for sealed `.entc` capsule Shells; never triggered by live
        //    world data updates since `W -> S` feeds native Typed Fields!).
        if self.overlay.is_some() {
            let now = clock::now();
            let disk_due = elapsed_since(self.last_sync, now) >= SHELL_DISK_SYNC_INTERVAL;
            if disk_due {
                let _ = self.session.sync_on_frame();
                self.last_sync = now;
            }
        }

        // 2. Project target world metadata & optional live node thumbnail atlas
        //    directly as native Typed Fields (`FieldData` / `Image`, zero JSON!).
        let preview_name = target_play
            .as_deref()
            .and_then(|p| p.preview_node().map(|n| n.0.as_str()));
        self.project_target(target, preview_name, &meta);

        // 3. Feed target world's picture zero-copy into `= stage` (when available).
        if let Some(picture) = target_picture
            && let Err(why) = self.session.feed_stage_image(target, picture)
        {
            return self.fallback(format!("shell stage feed: {why}"));
        }

        // 4. Evaluate Shell scene with full window dimensions and human input.
        //    Keep asynchronous device overlap enabled (matching `Play::frame`)
        //    so Shell evaluation never calls `settle_device()` and drains the
        //    target world's in-flight GPU work on the shared `Warm` device.
        if !self.session.overlaps() {
            let _ = self.session.set_overlap(true);
        }
        self.session
            .set_window(Some((shell_ctx.window, shell_ctx.scale)));
        let report = match self.session.evaluate(shell_ctx) {
            Ok(report) => report,
            Err(error) => {
                let msg = self
                    .session
                    .why_no_scene()
                    .map(|why| format!("shell scene rejected: {why}"))
                    .unwrap_or_else(|| format!("shell evaluation failed: {error}"));
                return self.fallback(msg);
            }
        };

        let Some(picture) = self.session.picture_of(&report) else {
            return self.fallback("shell produced no picture output".to_owned());
        };

        // 5. Read `to stage` input/viewport routing for the next frame.
        self.route = self.session.stage_route_of(&report).unwrap_or_default();

        // 6. Execute any newly changed `to protocol` request(s) (typed `Rows<Struct>` or legacy `Rows<Int>` text).
        let mut mutated = false;
        let mut fast_param_only = true;
        let mut any_write = false;
        if let Some(proto_out) = self.session.protocol_output_of(&report) {
            let lines: Vec<String> = match proto_out {
                ProtocolOutput::Text(raw) => raw
                    .lines()
                    .map(str::trim)
                    .filter(|l| !l.is_empty())
                    .map(str::to_owned)
                    .collect(),
                ProtocolOutput::Table { data, names } => decode_protocol_requests(&data, &names),
            };
            if lines.is_empty() {
                self.last_cmd = None;
            } else {
                let joined = lines.join("\n");
                if self.last_cmd.as_deref() != Some(joined.as_str()) {
                    self.last_cmd = Some(joined);
                    let mut last_reply = String::new();
                    for line in &lines {
                        let parsed_req = crate::parse_request(line).ok();
                        let op_name = parsed_req
                            .as_ref()
                            .and_then(|(_, req)| {
                                req.get("op").and_then(Json::as_str).map(str::to_owned)
                            })
                            .unwrap_or_else(|| "raw".to_owned());
                        let is_read_only = op_name == "read";
                        let is_port_override = op_name == "write"
                            && parsed_req
                                .as_ref()
                                .and_then(|(_, req)| req.get("override"))
                                .is_some();
                        if !is_read_only && !is_port_override {
                            any_write = true;
                        }
                        if op_name != "param" && !is_read_only && !is_port_override {
                            fast_param_only = false;
                        }
                        let t0 = clock::now();
                        let denied = if self.capsule_sandboxed && !self.allow_capsule_disk_access {
                            parsed_req
                                .as_ref()
                                .and_then(|(_, req)| capsule_shell_op_denial(req))
                        } else {
                            None
                        };
                        let reply = if let Some(ref reason) = denied {
                            let id = parsed_req
                                .as_ref()
                                .map(|(id, _)| id.clone())
                                .unwrap_or(Json::Null);
                            crate::envelope(&id, Err(crate::wire::failure(reason.clone())))
                        } else {
                            execute_protocol_line_with_state(
                                target,
                                target_play.as_deref_mut(),
                                target_view,
                                target_picture,
                                line,
                                &mut self.undo_stack,
                                &mut self.redo_stack,
                                &mut self.thumbs_enabled,
                                Some(&mut self.last_compose_drag),
                            )
                        };
                        let ms = clock::since(t0).as_secs_f32() * 1000.0;
                        self.record_protocol_event(0, "shell", &op_name, line, &reply, ms);
                        last_reply = reply;
                        if !is_read_only && denied.is_none() {
                            mutated = true;
                        }
                    }
                    if !last_reply.is_empty() {
                        self.last_proto_error = extract_reply_error(&last_reply);
                        let _ = self.session.feed_protocol_reply(&last_reply);
                    }
                    if any_write {
                        // Refresh projected Typed Fields promptly on the next step,
                        // without forcing 60 Hz thumbnail readbacks or full timing
                        // repacks during continuous scalar/color slider drags.
                        self.last_param_sig = 0;
                        self.last_dirty = None;
                        if !fast_param_only {
                            self.last_status_tick = None;
                            self.last_thumb_tick = None;
                        }
                    }
                }
            }
        }

        self.last_error = None;
        ShellStepOutcome::Rendered {
            picture,
            report: Box::new(report),
            mutated,
        }
    }

    fn fallback(&mut self, message: String) -> ShellStepOutcome {
        self.route = ShellRoute::default();
        let new_error = if self.last_error.as_deref() == Some(message.as_str()) {
            None
        } else {
            self.last_error = Some(message.clone());
            Some(message)
        };
        ShellStepOutcome::Fallback { new_error }
    }

    fn sync_disk_history(&mut self, target: &Session) {
        let (cur_rev, _) = target.position();
        let cur_attempt_count = target.attempt_count();
        if !self.history_synced {
            self.last_history_rev = cur_rev;
            self.last_attempt_count = cur_attempt_count;
            self.history_synced = true;
            return;
        }
        if cur_rev > self.last_history_rev {
            let mut max_rev = self.last_history_rev;
            for record in target.changes_since(self.last_history_rev) {
                max_rev = max_rev.max(record.revision);
                if let Origin::Document(path) = &record.origin {
                    let fname = path
                        .file_name()
                        .and_then(|n| n.to_str())
                        .unwrap_or("document");
                    let (op, req, rep) = match &record.change {
                        Change::Published { id, to, .. } => (
                            "publish",
                            format!("{fname} -> {id}"),
                            format!(r#"{{"ok":true,"kernel":"{id}","gen":{}}}"#, to.0),
                        ),
                        Change::Retired { id, .. } => (
                            "retire",
                            format!("{fname} -> {id}"),
                            format!(r#"{{"ok":true,"retired":"{id}"}}"#),
                        ),
                        Change::Scene { document, .. } => (
                            "reload",
                            fname.to_owned(),
                            format!(r#"{{"ok":true,"scene":"{fname}","ver":"{document:016x}"}}"#),
                        ),
                        Change::Documents { written } => (
                            "reload",
                            fname.to_owned(),
                            format!(r#"{{"ok":true,"documents":{}}}"#, written.len()),
                        ),
                        _ => (
                            "sync",
                            fname.to_owned(),
                            format!(r#"{{"ok":true,"rev":{}}}"#, record.revision),
                        ),
                    };
                    self.record_protocol_event(2, "disk", op, &req, &rep, 0.0);
                }
            }
            self.last_history_rev = max_rev.max(cur_rev);
        }
        if cur_attempt_count > self.last_attempt_count {
            let all_attempts = target.attempts_since(0);
            let start = self.last_attempt_count.min(all_attempts.len());
            for attempt in &all_attempts[start..] {
                if let Origin::Document(path) = &attempt.origin {
                    let fname = path
                        .file_name()
                        .and_then(|n| n.to_str())
                        .unwrap_or("document");
                    let req = format!("{fname}: {}", attempt.subject);
                    let rep = format!(r#"{{"ok":false,"error":{{"message":{:?}}}}}"#, attempt.why);
                    self.record_protocol_event(2, "disk", "refused", &req, &rep, 0.0);
                }
            }
            self.last_attempt_count = all_attempts.len();
        }
    }

    /// Seeds initial virtual `__world__/*.json` tables and a 1x1 placeholder
    /// `thumbs.png` in `Kept` so the Shell scene can compile its `input`s on open.
    /// Live frame updates bypass `Kept` and JSON completely, injecting native
    /// `FieldData` / `Image` handles directly via [`Session::feed_input_field`].
    fn seed_initial_virtual_tables(&mut self) {
        let (Some(overlay), Some(virtual_dir)) = (&self.overlay, &self.virtual_dir) else {
            return;
        };
        for table in WorldTable::TABLES {
            let path = virtual_dir.join(table.file_name());
            let payload = json!([table.sentinel_row().to_json()]);
            if let Ok(bytes) = serde_json::to_vec(&payload) {
                let _ = overlay.write(&path, &bytes);
            }
        }
        let thumbs_path = virtual_dir.join(WorldTable::Thumbs.file_name());
        let _ = overlay.write(&thumbs_path, SEED_PNG_1X1);
    }

    fn refresh_bound_inputs(&mut self) {
        self.bound_inputs.clear();
        self.wanted_tables = 0;
        for inp in self.session.virtual_world_inputs() {
            if let Some(table) = WorldTable::from_file_name(&inp.file_name) {
                self.wanted_tables |= table.bit();
                self.bound_inputs.push(BoundWorldInput {
                    table,
                    input_name: inp.input_name,
                    layout: inp.table,
                });
            }
        }
    }

    fn project_target(
        &mut self,
        target: &mut Session,
        preview_node: Option<&str>,
        meta: &TargetMeta,
    ) {
        let shell_reloaded = !self.last_shell_stamp.matches(&self.session);
        if shell_reloaded || self.bound_inputs.is_empty() {
            self.refresh_bound_inputs();
        }
        if self.bound_inputs.is_empty() {
            return;
        }

        let param_sig = params_signature(target);
        let failing = target
            .failing()
            .map(str::to_owned)
            .or_else(|| target.why_no_scene());
        let now = clock::now();
        let target_graph_changed = !self.last_target_stamp.matches(target);
        let graph_changed = shell_reloaded || target_graph_changed;
        let param_changed = graph_changed || param_sig != self.last_param_sig;
        let preview_changed = self.last_preview_node.as_deref() != preview_node;
        let thumbs_changed = self.last_thumbs_enabled != Some(self.thumbs_enabled);
        let dirty = target.is_dirty();
        let dirty_changed = self.last_dirty != Some(dirty);
        let proto_log_changed = graph_changed || self.proto_log_seq != self.last_proto_log_seq;
        let state_changed = graph_changed
            || param_changed
            || preview_changed
            || thumbs_changed
            || dirty_changed
            || proto_log_changed
            || self.last_paused != Some(meta.paused)
            || self.last_failing != failing;
        let tick_due = self
            .last_status_tick
            .is_none_or(|t| elapsed_since(Some(t), now) >= SHELL_POLL_INTERVAL);
        let thumb_tick_due = self.thumbs_enabled
            && self
                .last_thumb_tick
                .is_none_or(|t| elapsed_since(Some(t), now) >= SHELL_THUMB_INTERVAL);

        if !state_changed && !tick_due && !thumb_tick_due {
            return;
        }

        // Rebuild cached Kernel UI annotations & structural counts strictly once per graph/revision.
        if target_graph_changed || !self.graph_meta.matches(target) {
            self.graph_meta.rebuild(target);
        }

        // Optional live node thumbnail atlas (0.00 ms when OFF; handle-cached & budgeted when ON).
        let mut thumbs_slots_changed = thumbs_changed;
        if (self.wanted_tables & WorldTable::Thumbs.bit()) != 0 {
            if self.thumbs_enabled && (graph_changed || thumbs_changed || thumb_tick_due) {
                if target_graph_changed {
                    self.thumb_atlas.clear();
                }
                let (maybe_atlas, slots_changed) =
                    self.thumb_atlas.refresh(target, SHELL_THUMB_BUDGET);
                if slots_changed {
                    thumbs_slots_changed = true;
                }
                if let Some(atlas) = maybe_atlas {
                    for inp in &self.bound_inputs {
                        if inp.table == WorldTable::Thumbs {
                            let _ = self
                                .session
                                .feed_input_image(&inp.input_name, atlas.clone());
                        }
                    }
                }
                self.last_thumb_tick = now;
            } else if !self.thumbs_enabled && (thumbs_changed || shell_reloaded) {
                if self.thumb_atlas.clear() {
                    thumbs_slots_changed = true;
                }
                let empty = empty_thumbs_image();
                for inp in &self.bound_inputs {
                    if inp.table == WorldTable::Thumbs {
                        let _ = self
                            .session
                            .feed_input_image(&inp.input_name, empty.clone());
                    }
                }
                self.last_thumb_tick = None;
            }
        }

        // Refresh live `@palette` / `@toolbox` swatches ONLY if declared and changed.
        let mut swatches_built: Option<Vec<Row>> = None;
        let mut swatches_changed = false;
        if (self.wanted_tables & WorldTable::Swatches.bit()) != 0 {
            if self.graph_meta.swatch_specs.is_empty() {
                if graph_changed {
                    self.graph_meta.last_swatch_count = 0;
                    swatches_built = Some(vec![WorldTable::Swatches.sentinel_row()]);
                }
            } else {
                let cur_handles: Vec<Option<Handle>> = self
                    .graph_meta
                    .swatch_specs
                    .iter()
                    .map(|(_, _, sn, sp)| target.cached(sn, sp))
                    .collect();
                if graph_changed || cur_handles != self.graph_meta.last_swatch_handles {
                    let (rows, valid_n) =
                        build_swatches_rows(target, &self.graph_meta.swatch_specs);
                    self.graph_meta.last_swatch_handles = cur_handles;
                    self.graph_meta.last_swatch_count = valid_n;
                    swatches_built = Some(rows);
                    swatches_changed = true;
                }
            }
        }

        let status_snap = StatusSnapshot {
            graph_meta: &self.graph_meta,
            meta,
            preview_node,
            dirty,
            can_undo: !self.undo_stack.is_empty(),
            can_redo: !self.redo_stack.is_empty(),
            thumbs_enabled: self.thumbs_enabled,
            swatch_count: self.graph_meta.last_swatch_count,
            proto_log_count: self.proto_log.len() as i32,
            proto_error: self.last_proto_error.as_deref(),
        };
        for inp in &self.bound_inputs {
            let Some(layout) = inp.layout.as_ref() else {
                continue;
            };
            let rows_opt: Option<Vec<Row>> = match inp.table {
                WorldTable::Status
                    if state_changed || tick_due || thumbs_slots_changed || swatches_changed =>
                {
                    Some(build_status_rows(target, &status_snap))
                }
                WorldTable::Params if param_changed || swatches_changed => {
                    Some(build_params_rows(target, &self.graph_meta))
                }
                WorldTable::Nodes if graph_changed || thumbs_slots_changed => {
                    Some(build_nodes_rows(target, self.thumb_atlas.slots()))
                }
                WorldTable::Edges if graph_changed => Some(build_edges_rows(target)),
                WorldTable::Timings if graph_changed || tick_due => {
                    Some(build_timings_rows(target))
                }
                WorldTable::Ports if graph_changed => Some(build_ports_rows(target)),
                WorldTable::Kernels if graph_changed => {
                    Some(build_kernels_rows(target, &self.graph_meta))
                }
                WorldTable::Swatches if swatches_built.is_some() => swatches_built.clone(),
                WorldTable::ProtoLog if proto_log_changed => {
                    Some(build_proto_log_rows(&self.proto_log))
                }
                _ => None,
            };
            if let Some(rows) = rows_opt
                && let Ok(field_data) = pack_rows_for_table(layout, &rows)
            {
                let _ = self.session.feed_input_field(&inp.input_name, field_data);
            }
        }

        self.last_shell_stamp = GraphStamp::capture(&self.session);
        self.last_target_stamp = GraphStamp::capture(target);
        self.last_param_sig = param_sig;
        self.last_paused = Some(meta.paused);
        self.last_dirty = Some(dirty);
        self.last_preview_node = preview_node.map(str::to_owned);
        self.last_thumbs_enabled = Some(self.thumbs_enabled);
        self.last_failing = failing;
        self.last_proto_log_seq = self.proto_log_seq;
        if state_changed || tick_due {
            self.last_status_tick = now;
        }
    }
}
