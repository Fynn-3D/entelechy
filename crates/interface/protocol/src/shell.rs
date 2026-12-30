//! Reusable bridge for mounting a self-hosted Shell scene (`S`) over any live
//! target world (`W`) sharing one [`Warm`] backend.
//!
//! Host stays minimal and product-agnostic: it exposes only general IO
//! primitives (`= stage` / `to stage`, `= protocol` / `to protocol`) and direct
//! native Typed-Field (`FieldData` / `Image`) projections into the Shell's
//! declared `__world__/*` inputs — zero JSON round-trip on the `W -> S` data
//! plane. All UI, layout, widgets, and editing workflows live inside `S`'s
//! `.ent` Kernels and `.esn` Graph.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use entelechy_graph::{Binding, Compare, DomainExpr, NodeId, ParamValue, Report, Source};
use entelechy_kernel::{Context, Handle, KernelId, Value};
use entelechy_session::{
    Change, Kept, KernelUiMeta, Laws, Origin, Session, ShellRoute, Snapshot, Store, Structure,
    VirtualWorldInput, Warm,
};
use entelechy_stage::{Play, View};
use serde_json::{Value as Json, json};

use crate::shell_fields::{
    Row, SEED_PNG_1X1, ThumbAtlasState, empty_thumbs_image, pack_rows_for_table,
};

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

/// One raw protocol or disk hot-reload event recorded by the Host dumb bridge.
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
    recorded_at: Instant,
}

/// Cached per-graph structural metadata & parsed [`KernelUiMeta`] map.
///
/// Rebuilt strictly once per `graph_ptr` change (scene open / `compose` edit) so
/// live frames and 250ms telemetry ticks never re-parse `.ent` source files.
#[derive(Default)]
struct CachedGraphMeta {
    graph_ptr: usize,
    ui_meta: HashMap<KernelId, KernelUiMeta>,
    edge_count: i32,
    port_count: i32,
    kernel_count: i32,
    node_param_count: i32,
    has_graph_bound_node_params: bool,
    swatch_specs: Vec<(i32, i32, NodeId, String)>,
    last_swatch_handles: Vec<Option<Handle>>,
    last_swatch_count: i32,
}

impl CachedGraphMeta {
    fn clear(&mut self) {
        self.graph_ptr = 0;
        self.ui_meta.clear();
        self.edge_count = 0;
        self.port_count = 0;
        self.kernel_count = 0;
        self.node_param_count = 0;
        self.has_graph_bound_node_params = false;
        self.swatch_specs.clear();
        self.last_swatch_handles.clear();
        self.last_swatch_count = 0;
    }

    fn rebuild(&mut self, target: &Session, graph_ptr: usize) {
        self.clear();
        self.graph_ptr = graph_ptr;

        // Parse each distinct registered Kernel's UI annotations AT MOST ONCE!
        let mut kernel_count = 0i32;
        for kv in target.runtime().kernels() {
            if kv.native().is_some() {
                continue;
            }
            let id = kv.manifest().id.clone();
            let meta = self
                .ui_meta
                .entry(id.clone())
                .or_insert_with(|| target.kernel_ui_meta(&id));
            if !meta.is_internal {
                kernel_count += 1;
            }
        }
        self.kernel_count = kernel_count;

        let Some(graph) = target.graph() else {
            return;
        };
        for node in &graph.nodes {
            if !self.ui_meta.contains_key(&node.kernel) {
                self.ui_meta
                    .insert(node.kernel.clone(), target.kernel_ui_meta(&node.kernel));
            }
        }
        self.edge_count = count_edges(graph) as i32;
        self.port_count = count_ports(target) as i32;
        self.node_param_count = count_node_params(target) as i32;
        self.has_graph_bound_node_params = graph.nodes.iter().any(|n| {
            n.params
                .values()
                .any(|pv| matches!(pv, ParamValue::Graph(_)))
        });

        // Pre-resolve any `@palette` / `@toolbox` live swatch bindings once per graph.
        let scene_param_idx: HashMap<&str, i32> = graph
            .params
            .iter()
            .enumerate()
            .map(|(i, p)| (p.name.as_str(), i as i32))
            .collect();
        for node in &graph.nodes {
            let Some(ui) = self.ui_meta.get(&node.kernel) else {
                continue;
            };
            let resolve = |in_port: &str, kp_name: &str| -> Option<(i32, NodeId, String)> {
                let sp_idx = match node.params.get(kp_name) {
                    Some(ParamValue::Graph(gname)) => *scene_param_idx.get(gname.as_str())?,
                    _ => -1,
                };
                let binding = node.inputs.get(in_port)?;
                let (src_node, src_port) = match binding {
                    Binding::Now(Source::Node { node, port })
                    | Binding::Previous {
                        source: Source::Node { node, port },
                        ..
                    } => (node.clone(), port.clone()),
                    _ => return None,
                };
                Some((sp_idx, src_node, src_port))
            };
            if let Some((in_port, kp_name)) = &ui.palette_input
                && let Some((sp_idx, sn, sp)) = resolve(in_port, kp_name)
            {
                self.swatch_specs.push((0, sp_idx, sn, sp));
            }
            if let Some((in_port, kp_name)) = &ui.toolbox_input
                && let Some((sp_idx, sn, sp)) = resolve(in_port, kp_name)
            {
                self.swatch_specs.push((1, sp_idx, sn, sp));
            }
        }
    }

    fn ui(&self, id: &KernelId) -> Option<&KernelUiMeta> {
        self.ui_meta.get(id)
    }
}

/// Host-side telemetry snapshot passed from the presentation loop into
/// [`ShellBridge::step`].
#[derive(Clone, Debug, Default)]
pub struct TargetMeta {
    /// Whether the target world's clock is currently paused.
    pub paused: bool,
    /// Smoothed presentation frame rate in frames per second.
    pub fps: f32,
    /// Last frame evaluation time in milliseconds.
    pub frame_ms: f32,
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

/// One atomic undo/redo checkpoint capturing both the exact `.esn` working text
/// and the live runtime [`Snapshot`] so Undo rescues cleanly even from a broken
/// or unwired frame without touching disk.
struct UndoEntry {
    scene_text: Option<String>,
    snapshot: Option<Snapshot>,
}

/// Live coordinator mounting a Shell [`Session`] over any target world on a
/// shared [`Warm`] backend.
pub struct ShellBridge {
    session: Session,
    overlay: Arc<Kept>,
    virtual_dir: PathBuf,
    active: bool,
    route: ShellRoute,
    last_cmd: Option<String>,
    last_written: BTreeMap<PathBuf, Vec<u8>>,
    last_target_root: Option<PathBuf>,
    last_graph_ptr: usize,
    last_shell_graph_ptr: usize,
    cached_shell_inputs: Vec<VirtualWorldInput>,
    graph_meta: CachedGraphMeta,
    last_param_sig: u64,
    last_paused: Option<bool>,
    last_dirty: Option<bool>,
    last_preview_node: Option<String>,
    thumbs_enabled: bool,
    last_thumbs_enabled: Option<bool>,
    thumb_atlas: ThumbAtlasState,
    last_thumb_tick: Option<Instant>,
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
    last_compose_drag: Option<(String, String, Instant)>,
    last_status_tick: Option<Instant>,
    last_sync: Instant,
    last_error: Option<String>,
}

impl ShellBridge {
    /// Opens a source-backed Shell scene on `warm` over `base_store`, layering
    /// an in-memory [`Kept`] overlay for virtual `__world__/*.json` tables while
    /// preserving live disk hot-reload for the Shell's own `.esn` and `.ent` files.
    pub fn open_on_warm(
        warm: &Warm,
        base_store: Arc<dyn Store>,
        scene: &Path,
        library: Option<&Path>,
    ) -> Result<Self, String> {
        let overlay = Arc::new(Kept::new(base_store));
        let virtual_dir = scene
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .join("__world__");

        let mut bridge = Self {
            session: Session::open_in(
                Arc::clone(&overlay) as Arc<dyn Store>,
                scene,
                library,
                warm.runtime(),
            ),
            overlay,
            virtual_dir,
            active: true,
            route: ShellRoute::default(),
            last_cmd: None,
            last_written: BTreeMap::new(),
            last_target_root: None,
            last_graph_ptr: 0,
            last_shell_graph_ptr: 0,
            cached_shell_inputs: Vec::new(),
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
            last_sync: Instant::now(),
            last_error: None,
        };
        bridge.seed_initial_virtual_tables();
        let events = bridge.session.sync();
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
        bridge.last_sync = Instant::now();
        Ok(bridge)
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
        self.last_graph_ptr = 0;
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
        let now = Instant::now();
        let target_key = (origin == 0 && op == "param")
            .then(|| {
                crate::parse_request(request)
                    .ok()
                    .and_then(|(_, req)| req.get("name").and_then(Json::as_str).map(str::to_owned))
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
            && last.op == "param"
            && last.target_key.as_deref() == Some(key.as_str())
            && now.duration_since(last.recorded_at) <= SHELL_DRAG_COALESCE_WINDOW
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

        // Detect target scene switches (e.g. `Ctrl+O` / drag-drop) so Undo history
        // never leaks across scenes, and keep all interactive edits safely inside
        // an in-memory working buffer until explicit `save`.
        let cur_root = target.root().to_path_buf();
        if self.last_target_root.as_deref() != Some(cur_root.as_path()) {
            self.last_target_root = Some(cur_root);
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

        // 1. Poll disk for Shell `.ent`/`.esn` hot-reloads first (never triggered
        //    by live world data updates since `W -> S` feeds native Typed Fields!).
        let now = Instant::now();
        let disk_due = now.duration_since(self.last_sync) >= SHELL_DISK_SYNC_INTERVAL;
        if disk_due {
            let _ = self.session.sync_on_frame();
            self.last_sync = now;
        }

        // 2. Project target world metadata & optional live node thumbnail atlas
        //    directly as native Typed Fields (`FieldData` / `Image`, zero JSON!).
        let preview_name = target_play
            .as_deref()
            .and_then(|p| p.preview_node().map(ToString::to_string));
        self.project_target(target, preview_name.as_deref(), &meta);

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

        // 6. Execute any newly changed `to protocol` JSON request line(s).
        let mut mutated = false;
        let mut fast_param_only = true;
        if let Some(raw_cmd) = self.session.protocol_request_of(&report) {
            let trimmed = raw_cmd.trim();
            if trimmed.is_empty() {
                self.last_cmd = None;
            } else if self.last_cmd.as_deref() != Some(trimmed) {
                self.last_cmd = Some(trimmed.to_owned());
                let mut last_reply = String::new();
                for line in trimmed.lines() {
                    let line = line.trim();
                    if line.is_empty() {
                        continue;
                    }
                    let op_name = crate::parse_request(line)
                        .ok()
                        .and_then(|(_, req)| {
                            req.get("op").and_then(Json::as_str).map(str::to_owned)
                        })
                        .unwrap_or_else(|| "raw".to_owned());
                    if op_name != "param" {
                        fast_param_only = false;
                    }
                    let t0 = Instant::now();
                    let reply = execute_protocol_line_with_state(
                        target,
                        target_play.as_deref_mut(),
                        target_view,
                        target_picture,
                        line,
                        &mut self.undo_stack,
                        &mut self.redo_stack,
                        &mut self.thumbs_enabled,
                        Some(&mut self.last_compose_drag),
                    );
                    let ms = t0.elapsed().as_secs_f32() * 1000.0;
                    self.record_protocol_event(0, "shell", &op_name, line, &reply, ms);
                    last_reply = reply;
                    mutated = true;
                }
                if !last_reply.is_empty() {
                    self.last_proto_error = extract_reply_error(&last_reply);
                    let _ = self.session.feed_protocol_reply(&last_reply);
                }
                if mutated {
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

    /// Seeds minimal neutral startup placeholders once before the Shell's first
    /// `sync()` so memory-backed Shells without disk fixtures load cleanly.
    fn sync_disk_history(&mut self, target: &Session) {
        let (cur_rev, _) = target.position();
        let all_attempts = target.attempts_since(0);
        if !self.history_synced {
            self.last_history_rev = cur_rev;
            self.last_attempt_count = all_attempts.len();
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
        if all_attempts.len() > self.last_attempt_count {
            for attempt in &all_attempts[self.last_attempt_count..] {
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
        let initial: [(&str, Json); 10] = [
            ("status.json", json!([empty_status_seed()])),
            ("params.json", json!([sentinel_param_seed()])),
            ("nodes.json", json!([sentinel_node_seed()])),
            ("edges.json", json!([sentinel_edge_seed()])),
            ("timings.json", json!([sentinel_timing_seed()])),
            ("ports.json", json!([sentinel_port_seed()])),
            ("kernels.json", json!([sentinel_kernel_seed()])),
            ("node_params.json", json!([sentinel_node_param_seed()])),
            ("swatches.json", json!([sentinel_swatch_seed()])),
            ("proto_log.json", json!([sentinel_proto_log_seed()])),
        ];
        for (file, value) in initial {
            let path = self.virtual_dir.join(file);
            if let Ok(bytes) = serde_json::to_vec(&value) {
                self.write_virtual_seed(&path, bytes);
            }
        }
        let thumbs_path = self.virtual_dir.join("thumbs.png");
        self.write_virtual_seed(&thumbs_path, SEED_PNG_1X1.to_vec());
    }

    fn write_virtual_seed(&mut self, path: &Path, bytes: Vec<u8>) {
        if self.last_written.get(path).map(Vec::as_slice) == Some(bytes.as_slice()) {
            return;
        }
        if self.overlay.write(path, &bytes).is_ok() {
            self.last_written.insert(path.to_path_buf(), bytes);
        }
    }

    fn project_target(
        &mut self,
        target: &mut Session,
        preview_node: Option<&str>,
        meta: &TargetMeta,
    ) {
        let shell_graph_ptr = self
            .session
            .shared_graph()
            .map_or(0usize, |g| Arc::as_ptr(&g) as usize);
        let shell_reloaded = shell_graph_ptr != self.last_shell_graph_ptr;
        if shell_reloaded || self.cached_shell_inputs.is_empty() {
            self.cached_shell_inputs = self.session.virtual_world_inputs();
        }
        if self.cached_shell_inputs.is_empty() {
            return;
        }

        let graph_ptr = target
            .shared_graph()
            .map_or(0usize, |g| Arc::as_ptr(&g) as usize);
        let param_sig = params_signature(target);
        let failing = target
            .failing()
            .map(str::to_owned)
            .or_else(|| target.why_no_scene());
        let now = Instant::now();
        let target_graph_changed = graph_ptr != self.last_graph_ptr;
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
            .is_none_or(|t| now.duration_since(t) >= SHELL_POLL_INTERVAL);
        let thumb_tick_due = self.thumbs_enabled
            && self
                .last_thumb_tick
                .is_none_or(|t| now.duration_since(t) >= SHELL_THUMB_INTERVAL);

        if !state_changed && !tick_due && !thumb_tick_due {
            return;
        }

        // Rebuild cached Kernel UI annotations & structural counts strictly once per graph!
        if target_graph_changed || self.graph_meta.graph_ptr != graph_ptr {
            self.graph_meta.rebuild(target, graph_ptr);
        }

        // Optional live node thumbnail atlas (0.00 ms when OFF; handle-cached & budgeted when ON).
        let has_thumbs_input = self
            .cached_shell_inputs
            .iter()
            .any(|i| i.file_name.starts_with("thumbs."));
        let mut thumbs_slots_changed = thumbs_changed;
        if has_thumbs_input {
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
                    for inp in &self.cached_shell_inputs {
                        if inp.file_name.starts_with("thumbs.") {
                            let _ = self
                                .session
                                .feed_input_image(&inp.input_name, atlas.clone());
                        }
                    }
                }
                self.last_thumb_tick = Some(now);
            } else if !self.thumbs_enabled && (thumbs_changed || shell_reloaded) {
                if self.thumb_atlas.clear() {
                    thumbs_slots_changed = true;
                }
                let empty = empty_thumbs_image();
                for inp in &self.cached_shell_inputs {
                    if inp.file_name.starts_with("thumbs.") {
                        let _ = self
                            .session
                            .feed_input_image(&inp.input_name, empty.clone());
                    }
                }
                self.last_thumb_tick = None;
            }
        }

        // Refresh live `@palette` / `@toolbox` swatches ONLY if the scene actually declares
        // them and at least one bound swatch Field handle changed (`0.00 ms` on scenes without).
        let need_swatches = self
            .cached_shell_inputs
            .iter()
            .any(|i| i.file_name == "swatches.json");
        let mut swatches_built: Option<Vec<Row>> = None;
        let mut swatches_changed = false;
        if need_swatches {
            if self.graph_meta.swatch_specs.is_empty() {
                if graph_changed {
                    self.graph_meta.last_swatch_count = 0;
                    swatches_built = Some(vec![sentinel_swatch_row()]);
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

        let swatch_count = self.graph_meta.last_swatch_count;
        for inp in &self.cached_shell_inputs {
            let Some(table) = inp.table.as_ref() else {
                continue;
            };
            let rows_opt: Option<Vec<Row>> = match inp.file_name.as_str() {
                "status.json"
                    if state_changed || tick_due || thumbs_slots_changed || swatches_changed =>
                {
                    Some(build_status_rows(
                        target,
                        &self.graph_meta,
                        meta,
                        preview_node,
                        dirty,
                        !self.undo_stack.is_empty(),
                        !self.redo_stack.is_empty(),
                        self.thumbs_enabled,
                        swatch_count,
                        self.proto_log.len() as i32,
                        self.last_proto_error.as_deref(),
                    ))
                }
                "params.json" if param_changed || swatches_changed => {
                    Some(build_params_rows(target, &self.graph_meta))
                }
                "nodes.json" if graph_changed || thumbs_slots_changed => {
                    Some(build_nodes_rows(target, self.thumb_atlas.slots()))
                }
                "edges.json" if graph_changed => Some(build_edges_rows(target)),
                "timings.json" if graph_changed || tick_due => Some(build_timings_rows(target)),
                "ports.json" if graph_changed => Some(build_ports_rows(target)),
                "kernels.json" if graph_changed => {
                    Some(build_kernels_rows(target, &self.graph_meta))
                }
                "node_params.json"
                    if graph_changed
                        || (param_changed && self.graph_meta.has_graph_bound_node_params) =>
                {
                    Some(build_node_params_rows(target, &self.graph_meta))
                }
                "swatches.json" if swatches_built.is_some() => swatches_built.clone(),
                "proto_log.json" if proto_log_changed => {
                    Some(build_proto_log_rows(&self.proto_log))
                }
                _ => None,
            };
            if let Some(rows) = rows_opt
                && let Ok(field_data) = pack_rows_for_table(table, &rows)
            {
                let _ = self.session.feed_input_field(&inp.input_name, field_data);
            }
        }

        self.last_shell_graph_ptr = shell_graph_ptr;
        self.last_graph_ptr = graph_ptr;
        self.last_param_sig = param_sig;
        self.last_paused = Some(meta.paused);
        self.last_dirty = Some(dirty);
        self.last_preview_node = preview_node.map(str::to_owned);
        self.last_thumbs_enabled = Some(self.thumbs_enabled);
        self.last_failing = failing;
        self.last_proto_log_seq = self.proto_log_seq;
        if state_changed || tick_due {
            self.last_status_tick = Some(now);
        }
    }
}

#[cfg(test)]
fn execute_protocol_line(
    target: &mut Session,
    target_play: Option<&mut Play>,
    target_view: View,
    target_picture: Option<Handle>,
    line: &str,
) -> String {
    let mut u = Vec::new();
    let mut r = Vec::new();
    let mut t = false;
    execute_protocol_line_with_history(
        target,
        target_play,
        target_view,
        target_picture,
        line,
        &mut u,
        &mut r,
        &mut t,
    )
}

/// Executes one Creation Protocol JSON line emitted by a Shell against `target`,
/// handling live window `pause`, non-destructive `preview`, toggleable `thumbs`,
/// and atomic `undo`/`redo`.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn execute_protocol_line_with_history(
    target: &mut Session,
    target_play: Option<&mut Play>,
    target_view: View,
    target_picture: Option<Handle>,
    line: &str,
    undo_stack: &mut Vec<UndoEntry>,
    redo_stack: &mut Vec<UndoEntry>,
    thumbs_enabled: &mut bool,
) -> String {
    execute_protocol_line_with_state(
        target,
        target_play,
        target_view,
        target_picture,
        line,
        undo_stack,
        redo_stack,
        thumbs_enabled,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn execute_protocol_line_with_state(
    target: &mut Session,
    mut target_play: Option<&mut Play>,
    target_view: View,
    target_picture: Option<Handle>,
    line: &str,
    undo_stack: &mut Vec<UndoEntry>,
    redo_stack: &mut Vec<UndoEntry>,
    thumbs_enabled: &mut bool,
    mut last_compose_drag: Option<&mut Option<(String, String, Instant)>>,
) -> String {
    if let Ok((id, req)) = crate::parse_request(line) {
        let op = req.get("op").and_then(Json::as_str);
        if op == Some("save") {
            return match target.save_working_buffer() {
                Ok(paths) => {
                    if let Some(play) = target_play.as_deref_mut() {
                        play.wake();
                    }
                    crate::envelope(
                        &id,
                        Ok(json!({
                            "saved": true,
                            "dirty": target.is_dirty(),
                            "count": paths.len(),
                        })),
                    )
                }
                Err(why) => crate::envelope(&id, Err(crate::wire::failure(why))),
            };
        }
        if op == Some("revert") {
            let _ = target.revert_working_buffer();
            undo_stack.clear();
            redo_stack.clear();
            if let Some(play) = target_play.as_deref_mut() {
                play.wake();
            }
            return crate::envelope(
                &id,
                Ok(json!({
                    "reverted": true,
                    "dirty": target.is_dirty(),
                    "can_undo": false,
                    "can_redo": false,
                })),
            );
        }
        if op == Some("thumbs") {
            *thumbs_enabled = match req.get("enabled").and_then(Json::as_bool) {
                Some(v) => v,
                None => !*thumbs_enabled,
            };
            return crate::envelope(
                &id,
                Ok(json!({
                    "thumbs_enabled": *thumbs_enabled,
                })),
            );
        }
        if op == Some("pause")
            && let Some(play) = target_play.as_deref_mut()
        {
            if let Err(err) = crate::ops::check(&req) {
                return crate::envelope(&id, Err(err));
            }
            if let Some(step) = req.get("step").and_then(Json::as_i64) {
                play.step(step.clamp(-600, 600) as i32);
            } else if let Some(paused) = req.get("paused").and_then(Json::as_bool) {
                play.pause(paused);
            } else {
                play.pause(!play.paused());
            }
            return crate::envelope(
                &id,
                Ok(json!({
                    "paused": play.paused(),
                    "time": play.time(),
                })),
            );
        }
        if op == Some("preview") {
            let req_node = req
                .get("node")
                .and_then(Json::as_str)
                .filter(|s| !s.is_empty());
            if let Some(play) = target_play.as_deref_mut() {
                let next = match req_node {
                    None => None,
                    Some(name) if play.preview_node().map(|n| n.0.as_str()) == Some(name) => None,
                    Some(name) => Some(NodeId::from(name)),
                };
                play.set_preview_node(target, next);
                play.wake();
                return crate::envelope(
                    &id,
                    Ok(json!({
                        "preview": play.preview_node().map(ToString::to_string),
                    })),
                );
            }
            return crate::envelope(
                &id,
                Ok(json!({
                    "preview": Json::Null,
                })),
            );
        }
        if op == Some("undo") || op == Some("redo") {
            let is_undo = op == Some("undo");
            let stack_pop = if is_undo {
                undo_stack.pop()
            } else {
                redo_stack.pop()
            };
            let Some(entry) = stack_pop else {
                return crate::envelope(
                    &id,
                    Ok(json!({
                        "undone": false,
                        "dirty": target.is_dirty(),
                        "can_undo": !undo_stack.is_empty(),
                        "can_redo": !redo_stack.is_empty(),
                    })),
                );
            };
            let current_entry = UndoEntry {
                scene_text: target.scene_text().ok(),
                snapshot: target.snapshot().ok(),
            };
            let ctx = target_play
                .as_deref()
                .map(|p| p.context(target_view))
                .unwrap_or_default();
            let mut restored: Result<(), String> = match entry.snapshot.as_ref() {
                Some(snap) => target
                    .restore(snap, Laws::Current, Structure::Snapshot, &ctx)
                    .map(|_| ()),
                None => Err("no runtime snapshot in undo entry".to_owned()),
            };
            // Fallback to exact in-memory `.esn` text restore so Undo rescues
            // reliably even when stepping through a temporarily broken/unwired state.
            if restored.is_err()
                && let Some(text) = entry.scene_text.as_deref()
            {
                match target.write_scene(text) {
                    Ok(Ok(())) => {
                        let _ = target.sync_settled();
                        restored = Ok(());
                    }
                    Ok(Err(diag)) => restored = Err(diag.to_string()),
                    Err(err) => restored = Err(err.to_string()),
                }
            }
            match restored {
                Ok(()) => {
                    if current_entry.scene_text.is_some() || current_entry.snapshot.is_some() {
                        let dest: &mut Vec<UndoEntry> = if is_undo {
                            &mut *redo_stack
                        } else {
                            &mut *undo_stack
                        };
                        dest.push(current_entry);
                        if dest.len() > SHELL_UNDO_LIMIT {
                            dest.remove(0);
                        }
                    }
                    if let Some(play) = target_play.as_deref_mut() {
                        play.wake();
                    }
                    return crate::envelope(
                        &id,
                        Ok(json!({
                            "undone": is_undo,
                            "dirty": target.is_dirty(),
                            "can_undo": !undo_stack.is_empty(),
                            "can_redo": !redo_stack.is_empty(),
                        })),
                    );
                }
                Err(why) => {
                    if is_undo {
                        undo_stack.push(entry);
                    } else {
                        redo_stack.push(entry);
                    }
                    return crate::envelope(&id, Err(crate::wire::failure(why)));
                }
            }
        }
        if op == Some("compose") {
            let member_drag_key = req
                .get("edits")
                .and_then(Json::as_array)
                .filter(|arr| arr.len() == 1)
                .and_then(|arr| arr.first())
                .and_then(|edit| {
                    let node = edit.get("node").and_then(Json::as_str)?;
                    let member = edit.get("member").and_then(Json::as_str)?;
                    let text = edit.get("text").and_then(Json::as_str)?;
                    // Only coalesce scalar/color member assignment drags (`name = val;`).
                    (!text.contains("<-") && text.contains('='))
                        .then(|| (node.to_owned(), member.to_owned()))
                });
            let now = Instant::now();
            let skip_snapshot = if let (Some(slot), Some((node, member))) =
                (last_compose_drag.as_deref_mut(), member_drag_key.as_ref())
            {
                let same_drag = !undo_stack.is_empty()
                    && slot.as_ref().is_some_and(|(pn, pm, at)| {
                        pn == node
                            && pm == member
                            && now.duration_since(*at) <= SHELL_DRAG_COALESCE_WINDOW
                    });
                *slot = Some((node.clone(), member.clone(), now));
                same_drag
            } else {
                if let Some(slot) = last_compose_drag {
                    *slot = None;
                }
                false
            };
            let pre_entry = (!skip_snapshot).then(|| UndoEntry {
                scene_text: target.scene_text().ok(),
                snapshot: target.snapshot().ok(),
            });
            let reply = if let Some(play) = target_play.as_deref_mut() {
                let (r, _) =
                    crate::respond_line_with_play(target, play, target_view, target_picture, line);
                play.wake();
                r
            } else {
                crate::respond_line(target, line).0
            };
            if let Some(pre_entry) = pre_entry
                && extract_reply_error(&reply).is_none()
                && (pre_entry.scene_text.is_some() || pre_entry.snapshot.is_some())
            {
                undo_stack.push(pre_entry);
                if undo_stack.len() > SHELL_UNDO_LIMIT {
                    undo_stack.remove(0);
                }
                redo_stack.clear();
            }
            return reply;
        }
    }
    if let Some(play) = target_play {
        let (reply, _) =
            crate::respond_line_with_play(target, play, target_view, target_picture, line);
        play.wake();
        return reply;
    }
    let (reply, _) = crate::respond_line(target, line);
    reply
}

fn hash_value(val: &Value, h: &mut impl Hasher) {
    match val {
        Value::Bool(b) => {
            0u8.hash(h);
            b.hash(h);
        }
        Value::Int(i) => {
            1u8.hash(h);
            i.hash(h);
        }
        Value::Long(l) => {
            2u8.hash(h);
            l.hash(h);
        }
        Value::Float(f) => {
            3u8.hash(h);
            f.to_bits().hash(h);
        }
        Value::Double(d) => {
            4u8.hash(h);
            d.to_bits().hash(h);
        }
        Value::Vec2(v) => {
            5u8.hash(h);
            for x in v {
                x.to_bits().hash(h);
            }
        }
        Value::Vec3(v) => {
            6u8.hash(h);
            for x in v {
                x.to_bits().hash(h);
            }
        }
        Value::Vec4(v) => {
            7u8.hash(h);
            for x in v {
                x.to_bits().hash(h);
            }
        }
        Value::IVec2(v) => {
            8u8.hash(h);
            v.hash(h);
        }
        Value::IVec3(v) => {
            9u8.hash(h);
            v.hash(h);
        }
        Value::IVec4(v) => {
            10u8.hash(h);
            v.hash(h);
        }
        Value::DVec2(v) => {
            11u8.hash(h);
            for x in v {
                x.to_bits().hash(h);
            }
        }
        Value::DVec3(v) => {
            12u8.hash(h);
            for x in v {
                x.to_bits().hash(h);
            }
        }
        Value::DVec4(v) => {
            13u8.hash(h);
            for x in v {
                x.to_bits().hash(h);
            }
        }
        other => {
            14u8.hash(h);
            other.to_string().hash(h);
        }
    }
}

fn params_signature(target: &Session) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    let overrides = target.params();
    overrides.len().hash(&mut h);
    for (name, val) in overrides {
        name.hash(&mut h);
        hash_value(val, &mut h);
    }
    if let Some(graph) = target.graph() {
        graph.params.len().hash(&mut h);
        for p in &graph.params {
            p.name.hash(&mut h);
            hash_value(&p.default, &mut h);
        }
    }
    h.finish()
}

fn extract_reply_error(reply: &str) -> Option<String> {
    let val: Json = serde_json::from_str(reply).ok()?;
    let msg = val.get("error")?.get("message")?.as_str()?;
    Some(msg.to_owned())
}

fn empty_status_seed() -> Json {
    json!({
        "loaded": false,
        "editable": false,
        "paused": false,
        "dirty": false,
        "can_undo": false,
        "can_redo": false,
        "thumbs_enabled": false,
        "preview_node": -1,
        "frame": 0,
        "fps": 0.0,
        "frame_ms": 0.0,
        "node_count": 0,
        "edge_count": 0,
        "param_count": 0,
        "port_count": 0,
        "kernel_count": 0,
        "node_param_count": 0,
        "swatch_count": 0,
        "proto_log_count": 0,
        "world_w": 0,
        "world_h": 0,
        "scene": "",
        "backend": "",
        "status": "",
    })
}

#[allow(clippy::too_many_arguments)]
fn build_status_rows(
    target: &Session,
    graph_meta: &CachedGraphMeta,
    meta: &TargetMeta,
    preview_node: Option<&str>,
    dirty: bool,
    can_undo: bool,
    can_redo: bool,
    thumbs_enabled: bool,
    swatch_count: i32,
    proto_log_count: i32,
    proto_error: Option<&str>,
) -> Vec<Row> {
    let graph = target.graph();
    let node_count = graph.map_or(0, |g| g.nodes.len()) as i32;
    let param_count = graph.map_or(0, |g| g.params.len()) as i32;
    let edge_count = graph_meta.edge_count;
    let port_count = graph_meta.port_count;
    let kernel_count = graph_meta.kernel_count;
    let node_param_count = graph_meta.node_param_count;
    let preview_idx = match (graph, preview_node) {
        (Some(g), Some(name)) => g
            .nodes
            .iter()
            .position(|n| n.id.0.as_str() == name)
            .map_or(-1, |i| i as i32),
        _ => -1,
    };
    let scene_name = graph
        .map(|g| g.name.clone())
        .unwrap_or_else(|| target.scene_display_uri());
    let status_text = if let Some(err) = proto_error {
        err.to_owned()
    } else if let Some(err) = target
        .failing()
        .map(str::to_owned)
        .or_else(|| target.why_no_scene())
    {
        err
    } else if meta.status_line.starts_with("open failed")
        || meta.status_line.starts_with("error")
        || meta.status_line.starts_with("shell ")
    {
        meta.status_line.clone()
    } else {
        "ok".to_owned()
    };
    let (_, frame) = target.position();
    vec![
        Row::new()
            .bool("loaded", graph.is_some())
            .bool("editable", !target.is_bundled())
            .bool("paused", meta.paused)
            .bool("dirty", dirty)
            .bool("can_undo", can_undo)
            .bool("can_redo", can_redo)
            .bool("thumbs_enabled", thumbs_enabled)
            .int("preview_node", preview_idx)
            .int("frame", (frame.min(i32::MAX as u64)) as i32)
            .float("fps", meta.fps)
            .float("frame_ms", meta.frame_ms)
            .int("node_count", node_count)
            .int("edge_count", edge_count)
            .int("param_count", param_count)
            .int("port_count", port_count)
            .int("kernel_count", kernel_count)
            .int("node_param_count", node_param_count)
            .int("swatch_count", swatch_count)
            .int("proto_log_count", proto_log_count)
            .int("world_w", meta.world_size.0 as i32)
            .int("world_h", meta.world_size.1 as i32)
            .str("scene", scene_name)
            .str("backend", target.runtime().backend_name())
            .str("status", status_text),
    ]
}

fn sentinel_param_seed() -> Json {
    json!({
        "index": -1,
        "valid": false,
        "name": "",
        "kind": 0,
        "widget": 0,
        "value": 0.0,
        "x": 0.0,
        "y": 0.0,
        "z": 0.0,
        "w": 0.0,
        "min": 0.0,
        "max": 1.0,
        "step": 0.01,
        "overridden": false,
    })
}

fn sentinel_param_row() -> Row {
    Row::new()
        .int("index", -1)
        .bool("valid", false)
        .float("max", 1.0)
        .float("step", 0.01)
}

fn domain_expr_number(expr: &DomainExpr) -> Option<f32> {
    match expr {
        DomainExpr::Int(v) => Some(*v as f32),
        DomainExpr::Float(v) => Some(*v as f32),
        DomainExpr::Neg(inner) => domain_expr_number(inner).map(|v| -v),
        _ => None,
    }
}

/// Extracts explicit numeric `(min, max)` bounds declared via `require` clauses for `param_name`.
fn requirement_bounds(
    graph: &entelechy_graph::Graph,
    param_name: &str,
) -> (Option<f32>, Option<f32>) {
    let mut lo: Option<f32> = None;
    let mut hi: Option<f32> = None;
    for req in &graph.requirements {
        if let (DomainExpr::Name(n), Some(v)) = (&req.left, domain_expr_number(&req.right))
            && n == param_name
        {
            match req.compare {
                Compare::AtLeast => lo = Some(lo.map_or(v, |c| c.max(v))),
                Compare::Greater => lo = Some(lo.map_or(v + 1.0, |c| c.max(v + 1.0))),
                Compare::AtMost => hi = Some(hi.map_or(v, |c| c.min(v))),
                Compare::Less => hi = Some(hi.map_or(v - 1.0, |c| c.min(v - 1.0))),
                _ => {}
            }
        } else if let (Some(v), DomainExpr::Name(n)) = (domain_expr_number(&req.left), &req.right)
            && n == param_name
        {
            match req.compare {
                Compare::AtMost => lo = Some(lo.map_or(v, |c| c.max(v))),
                Compare::Less => lo = Some(lo.map_or(v + 1.0, |c| c.max(v + 1.0))),
                Compare::AtLeast => hi = Some(hi.map_or(v, |c| c.min(v))),
                Compare::Greater => hi = Some(hi.map_or(v - 1.0, |c| c.min(v - 1.0))),
                _ => {}
            }
        }
    }
    (lo, hi)
}

fn bound_input_element_count(
    target: &Session,
    node: &entelechy_graph::Node,
    port_name: &str,
) -> Option<usize> {
    let binding = node.inputs.get(port_name)?;
    let (src_node, src_port) = match binding {
        Binding::Now(Source::Node { node, port })
        | Binding::Previous {
            source: Source::Node { node, port },
            ..
        } => (node, port.as_str()),
        _ => return None,
    };
    let handle = target.cached(src_node, src_port)?;
    let domain = target.runtime().host().domain(handle).ok()?;
    Some(domain.count())
}

fn apply_param_ui_meta(
    meta: &entelechy_session::ParamUiMeta,
    min: &mut f32,
    max: &mut f32,
    step: &mut f32,
    widget: &mut i32,
) {
    if let Some(lo) = meta.min {
        *min = lo as f32;
    }
    if let Some(hi) = meta.max {
        *max = hi as f32;
    }
    if let Some(st) = meta.step
        && st > 0.0
    {
        *step = st as f32;
    }
    if meta.widget.as_deref() == Some("color") {
        *widget = 3;
        *min = 0.0;
        *max = 1.0;
        *step = 0.01;
    } else if !meta.enum_variants.is_empty() {
        *widget = 4;
        *min = 0.0;
        *max = (meta.enum_variants.len().saturating_sub(1)) as f32;
        *step = 1.0;
    }
    if *max <= *min {
        *max = *min + 1.0;
    }
}

fn build_params_rows(target: &Session, graph_meta: &CachedGraphMeta) -> Vec<Row> {
    let Some(graph) = target.graph() else {
        return vec![sentinel_param_row()];
    };
    if graph.params.is_empty() {
        return vec![sentinel_param_row()];
    }
    let overrides = target.params();
    graph
        .params
        .iter()
        .enumerate()
        .map(|(index, decl)| {
            let overridden = overrides.contains_key(&decl.name);
            let current = overrides.get(&decl.name).unwrap_or(&decl.default);
            let (kind, value, lanes) = unpack_value(current);
            let (_, def_val, def_lanes) = unpack_value(&decl.default);
            let (mut min, mut max, mut step) = infer_range(kind, def_val, value, lanes, def_lanes);
            let mut widget: i32 = 0;

            let (req_lo, req_hi) = requirement_bounds(graph, &decl.name);
            if let Some(lo) = req_lo {
                min = lo;
            }
            if let Some(hi) = req_hi {
                max = hi;
            }

            // Pull declarative `@param(...)`, `@palette`, `@toolbox`, and `enum` metadata
            // from the cached per-graph UI metadata map (O(1), zero `.ent` re-parsing!).
            for node in &graph.nodes {
                let Some(ui) = graph_meta.ui(&node.kernel) else {
                    continue;
                };
                for (kp_name, pv) in &node.params {
                    if let ParamValue::Graph(gname) = pv
                        && gname == &decl.name
                    {
                        if let Some(pm) = ui.params.get(kp_name) {
                            apply_param_ui_meta(pm, &mut min, &mut max, &mut step, &mut widget);
                        }
                        if let Some((in_port, p_name)) = &ui.palette_input
                            && p_name == kp_name
                        {
                            widget = 1;
                            min = 0.0;
                            step = 1.0;
                            if let Some(cnt) = bound_input_element_count(target, node, in_port) {
                                max = cnt.saturating_sub(1).max(1) as f32;
                            }
                        }
                        if let Some((in_port, p_name)) = &ui.toolbox_input
                            && p_name == kp_name
                        {
                            widget = 2;
                            min = 0.0;
                            step = 1.0;
                            if let Some(cnt) = bound_input_element_count(target, node, in_port) {
                                max = cnt.saturating_sub(1).max(1) as f32;
                            }
                        }
                    }
                }
            }
            if max <= min {
                max = min + 1.0;
            }

            Row::new()
                .int("index", index as i32)
                .bool("valid", true)
                .str("name", decl.name.clone())
                .int("kind", kind)
                .int("widget", widget)
                .float("value", value)
                .float("x", lanes[0])
                .float("y", lanes[1])
                .float("z", lanes[2])
                .float("w", lanes[3])
                .float("min", min)
                .float("max", max)
                .float("step", step)
                .bool("overridden", overridden)
        })
        .collect()
}

fn unpack_value(val: &Value) -> (i32, f32, [f32; 4]) {
    match val {
        Value::Float(v) => (0, *v, [*v, 0.0, 0.0, 0.0]),
        Value::Double(v) => (0, *v as f32, [*v as f32, 0.0, 0.0, 0.0]),
        Value::Int(v) => (1, *v as f32, [*v as f32, 0.0, 0.0, 0.0]),
        Value::Long(v) => (1, *v as f32, [*v as f32, 0.0, 0.0, 0.0]),
        Value::Bool(v) => {
            let f = if *v { 1.0 } else { 0.0 };
            (2, f, [f, 0.0, 0.0, 0.0])
        }
        Value::Vec2(v) => (3, v[0], [v[0], v[1], 0.0, 0.0]),
        Value::DVec2(v) => (3, v[0] as f32, [v[0] as f32, v[1] as f32, 0.0, 0.0]),
        Value::IVec2(v) => (3, v[0] as f32, [v[0] as f32, v[1] as f32, 0.0, 0.0]),
        Value::Vec3(v) => (4, v[0], [v[0], v[1], v[2], 0.0]),
        Value::DVec3(v) => (4, v[0] as f32, [v[0] as f32, v[1] as f32, v[2] as f32, 0.0]),
        Value::IVec3(v) => (4, v[0] as f32, [v[0] as f32, v[1] as f32, v[2] as f32, 0.0]),
        Value::Vec4(v) => (5, v[0], *v),
        Value::DVec4(v) => (
            5,
            v[0] as f32,
            [v[0] as f32, v[1] as f32, v[2] as f32, v[3] as f32],
        ),
        Value::IVec4(v) => (
            5,
            v[0] as f32,
            [v[0] as f32, v[1] as f32, v[2] as f32, v[3] as f32],
        ),
        _ => (6, 0.0, [0.0; 4]),
    }
}

fn infer_range(
    kind: i32,
    def_val: f32,
    cur_val: f32,
    cur_lanes: [f32; 4],
    def_lanes: [f32; 4],
) -> (f32, f32, f32) {
    match kind {
        2 => (0.0, 1.0, 1.0),
        1 => {
            let (mut lo, mut hi) = if def_val < 0.0 {
                let m = def_val.abs().max(10.0) * 2.0;
                (-m, m)
            } else {
                (0.0, (def_val * 2.0).max(10.0))
            };
            lo = lo.min(cur_val.floor());
            hi = hi.max(cur_val.ceil());
            if (hi - lo) < 1.0 {
                hi = lo + 1.0;
            }
            (lo, hi, 1.0)
        }
        3..=5 => {
            let n = (kind - 1) as usize;
            let mut max_abs = 1.0f32;
            let mut has_neg = false;
            for i in 0..n {
                max_abs = max_abs.max(def_lanes[i].abs()).max(cur_lanes[i].abs());
                if def_lanes[i] < 0.0 || cur_lanes[i] < 0.0 {
                    has_neg = true;
                }
            }
            let hi = if max_abs <= 1.0 { 1.0 } else { max_abs * 2.0 };
            let lo = if has_neg { -hi } else { 0.0 };
            (lo, hi, ((hi - lo) / 100.0).max(0.001))
        }
        _ => {
            let (mut lo, mut hi) = if (0.0..=1.0).contains(&def_val) {
                (0.0, 1.0)
            } else if def_val < 0.0 {
                let m = def_val.abs().max(1.0) * 2.0;
                (-m, m)
            } else {
                (0.0, (def_val * 2.0).max(1.0))
            };
            if cur_val.is_finite() {
                lo = lo.min(cur_val);
                hi = hi.max(cur_val);
            }
            if (hi - lo) < 1e-4 {
                hi = lo + 1.0;
            }
            (lo, hi, ((hi - lo) / 100.0).max(0.001))
        }
    }
}

fn sentinel_node_seed() -> Json {
    json!({
        "index": -1,
        "valid": false,
        "id": "",
        "kernel": "",
        "inputs": 0,
        "outputs": 0,
        "first_port": -1,
        "port_span": 0,
        "out_type": "",
        "is_stateful": false,
        "is_output": false,
        "thumb_slot": -1,
        "ms": 0.0,
    })
}

fn sentinel_node_row() -> Row {
    Row::new()
        .int("index", -1)
        .bool("valid", false)
        .int("first_port", -1)
        .int("port_span", 0)
        .int("thumb_slot", -1)
}

/// Raw Entelechy IR type name of a node's primary output port (e.g. `"Image"`,
/// `"Rows<Vec4>"`, `"Grid<Float>"`, `"Float"`). Policy-free reflection fact;
/// Shells classify or style output kinds entirely in `.ent`.
fn node_primary_out_type(target: &Session, node: &entelechy_graph::Node) -> String {
    target
        .runtime()
        .kernel(&node.kernel)
        .and_then(|kv| {
            let structs = kv.module().map(|m| m.structs.as_slice()).unwrap_or(&[]);
            kv.manifest()
                .outputs
                .first()
                .map(|p| entelechy_ir::port_type_name(&p.ty, structs))
        })
        .unwrap_or_default()
}

/// Exact declared `(inputs, outputs)` port counts emitted by [`build_ports_rows`].
/// Using manifest counts guarantees unwired / disconnected input sockets stay
/// visible and positioned accurately on the node card instead of disappearing.
fn node_port_counts(target: &Session, node: &entelechy_graph::Node) -> (usize, usize) {
    if let Some(kv) = target.runtime().kernel(&node.kernel) {
        (kv.manifest().inputs.len(), kv.manifest().outputs.len())
    } else {
        (node.inputs.len(), 1)
    }
}

fn node_timings_map(target: &Session) -> HashMap<String, f32> {
    let mut map = HashMap::new();
    if let Some(device) = target.device_times() {
        for (node, dur) in &device.nodes {
            map.insert(node.to_string(), (dur.as_secs_f64() * 1000.0) as f32);
        }
    }
    if let Some(rep) = target.last_report() {
        for (node, dur) in &rep.timings {
            map.entry(node.to_string())
                .or_insert_with(|| (dur.as_secs_f64() * 1000.0) as f32);
        }
    }
    map
}

fn build_nodes_rows(target: &Session, thumb_slots: &HashMap<usize, i32>) -> Vec<Row> {
    let Some(graph) = target.graph() else {
        return vec![sentinel_node_row()];
    };
    if graph.nodes.is_empty() {
        return vec![sentinel_node_row()];
    }
    let timings = node_timings_map(target);
    let output_nodes: std::collections::HashSet<&str> = graph
        .outputs
        .iter()
        .filter_map(|(_, src)| match src {
            Source::Node { node, .. } => Some(node.0.as_str()),
            Source::External(_) => None,
        })
        .collect();
    let mut port_cursor: i32 = 0;
    graph
        .nodes
        .iter()
        .enumerate()
        .map(|(index, node)| {
            let id = node.id.to_string();
            let kernel = if graph.adjoint(&node.id).is_some() {
                "grad".to_owned()
            } else {
                node.kernel.to_string()
            };
            let (inputs, outputs) = node_port_counts(target, node);
            let port_span = (inputs + outputs) as i32;
            let first_port = if port_span > 0 { port_cursor } else { -1 };
            port_cursor += port_span;
            let is_stateful = node
                .inputs
                .values()
                .any(|binding| matches!(binding, Binding::Previous { .. }));
            let out_type = node_primary_out_type(target, node);
            let ms = timings.get(&id).copied().unwrap_or(0.0);
            let thumb_slot = thumb_slots.get(&index).copied().unwrap_or(-1);
            Row::new()
                .int("index", index as i32)
                .bool("valid", true)
                .str("id", id)
                .str("kernel", kernel)
                .int("inputs", inputs as i32)
                .int("outputs", outputs as i32)
                .int("first_port", first_port)
                .int("port_span", port_span)
                .str("out_type", out_type)
                .bool("is_stateful", is_stateful)
                .bool("is_output", output_nodes.contains(node.id.0.as_str()))
                .int("thumb_slot", thumb_slot)
                .float("ms", ms)
        })
        .collect()
}

fn sentinel_edge_seed() -> Json {
    json!({
        "index": -1,
        "valid": false,
        "from": -1,
        "to": -1,
        "previous": false,
        "from_port": "",
        "to_port": "",
    })
}

fn sentinel_edge_row() -> Row {
    Row::new()
        .int("index", -1)
        .bool("valid", false)
        .int("from", -1)
        .int("to", -1)
}

fn count_edges(graph: &entelechy_graph::Graph) -> usize {
    graph
        .nodes
        .iter()
        .flat_map(|n| n.inputs.values())
        .filter(|b| {
            matches!(
                b,
                Binding::Now(Source::Node { .. })
                    | Binding::Previous {
                        source: Source::Node { .. },
                        ..
                    }
            )
        })
        .count()
}

fn build_edges_rows(target: &Session) -> Vec<Row> {
    let Some(graph) = target.graph() else {
        return vec![sentinel_edge_row()];
    };
    let index_of: HashMap<&str, i32> = graph
        .nodes
        .iter()
        .enumerate()
        .map(|(i, n)| (n.id.0.as_str(), i as i32))
        .collect();
    let mut rows = Vec::new();
    for (to_idx, node) in graph.nodes.iter().enumerate() {
        for (to_port, binding) in &node.inputs {
            let (source, previous) = match binding {
                Binding::Now(src) => (src, false),
                Binding::Previous { source, .. } => (source, true),
            };
            if let Source::Node {
                node: from_node,
                port: from_port,
            } = source
                && let Some(&from_idx) = index_of.get(from_node.0.as_str())
            {
                let edge_index = rows.len() as i32;
                rows.push(
                    Row::new()
                        .int("index", edge_index)
                        .bool("valid", true)
                        .int("from", from_idx)
                        .int("to", to_idx as i32)
                        .bool("previous", previous)
                        .str("from_port", from_port.clone())
                        .str("to_port", to_port.clone()),
                );
            }
        }
    }
    if rows.is_empty() {
        return vec![sentinel_edge_row()];
    }
    rows
}

fn sentinel_timing_seed() -> Json {
    json!({
        "index": -1,
        "valid": false,
        "node_index": -1,
        "id": "",
        "ms": 0.0,
        "pct": 0.0,
    })
}

fn sentinel_timing_row() -> Row {
    Row::new()
        .int("index", -1)
        .bool("valid", false)
        .int("node_index", -1)
}

fn build_timings_rows(target: &Session) -> Vec<Row> {
    let Some(graph) = target.graph() else {
        return vec![sentinel_timing_row()];
    };
    if graph.nodes.is_empty() {
        return vec![sentinel_timing_row()];
    }
    let timings = node_timings_map(target);
    let total: f32 = graph
        .nodes
        .iter()
        .map(|n| timings.get(n.id.0.as_str()).copied().unwrap_or(0.0))
        .sum();
    // Canonical `node_index` order (`0..nodes.len()`) so Shells read live
    // per-node `ms` in O(1) (`at(timings, node_idx).ms`) without repacking
    // static topology (`nodes.json`) on every 250ms telemetry tick!
    graph
        .nodes
        .iter()
        .enumerate()
        .map(|(node_index, n)| {
            let id = n.id.to_string();
            let ms = timings.get(id.as_str()).copied().unwrap_or(0.0);
            let pct = if total > 1e-6 {
                (ms / total) * 100.0
            } else {
                0.0
            };
            Row::new()
                .int("index", node_index as i32)
                .bool("valid", true)
                .int("node_index", node_index as i32)
                .str("id", id)
                .float("ms", ms)
                .float("pct", pct)
        })
        .collect()
}

fn sentinel_port_seed() -> Json {
    json!({
        "index": -1,
        "valid": false,
        "node": -1,
        "slot": 0,
        "is_output": false,
        "previous": false,
        "wired_from": -1,
        "name": "",
        "type_name": "",
    })
}

fn sentinel_port_row() -> Row {
    Row::new()
        .int("index", -1)
        .bool("valid", false)
        .int("node", -1)
        .int("wired_from", -1)
}

fn count_ports(target: &Session) -> usize {
    let Some(graph) = target.graph() else {
        return 0;
    };
    graph
        .nodes
        .iter()
        .map(|node| {
            let (ins, outs) = node_port_counts(target, node);
            ins + outs
        })
        .sum()
}

fn build_ports_rows(target: &Session) -> Vec<Row> {
    let Some(graph) = target.graph() else {
        return vec![sentinel_port_row()];
    };
    let index_of: HashMap<&str, i32> = graph
        .nodes
        .iter()
        .enumerate()
        .map(|(i, n)| (n.id.0.as_str(), i as i32))
        .collect();
    let mut rows = Vec::new();
    for (node_idx, node) in graph.nodes.iter().enumerate() {
        if let Some(kv) = target.runtime().kernel(&node.kernel) {
            let structs = kv.module().map(|m| m.structs.as_slice()).unwrap_or(&[]);
            for (slot, port) in kv.manifest().inputs.iter().enumerate() {
                let (wired_from, previous) = match node.inputs.get(&port.name) {
                    Some(Binding::Now(Source::Node { node: src, .. })) => {
                        (index_of.get(src.0.as_str()).copied().unwrap_or(-1), false)
                    }
                    Some(Binding::Previous {
                        source: Source::Node { node: src, .. },
                        ..
                    }) => (index_of.get(src.0.as_str()).copied().unwrap_or(-1), true),
                    Some(Binding::Previous { .. }) => (-1, true),
                    _ => (-1, false),
                };
                let idx = rows.len() as i32;
                rows.push(
                    Row::new()
                        .int("index", idx)
                        .bool("valid", true)
                        .int("node", node_idx as i32)
                        .int("slot", slot as i32)
                        .bool("is_output", false)
                        .bool("previous", previous)
                        .int("wired_from", wired_from)
                        .str("name", port.name.clone())
                        .str("type_name", entelechy_ir::port_type_name(&port.ty, structs)),
                );
            }
            for (slot, port) in kv.manifest().outputs.iter().enumerate() {
                let idx = rows.len() as i32;
                rows.push(
                    Row::new()
                        .int("index", idx)
                        .bool("valid", true)
                        .int("node", node_idx as i32)
                        .int("slot", slot as i32)
                        .bool("is_output", true)
                        .bool("previous", false)
                        .int("wired_from", -1)
                        .str("name", port.name.clone())
                        .str("type_name", entelechy_ir::port_type_name(&port.ty, structs)),
                );
            }
        } else {
            for (slot, (name, binding)) in node.inputs.iter().enumerate() {
                let (wired_from, previous) = match binding {
                    Binding::Now(Source::Node { node: src, .. }) => {
                        (index_of.get(src.0.as_str()).copied().unwrap_or(-1), false)
                    }
                    Binding::Previous {
                        source: Source::Node { node: src, .. },
                        ..
                    } => (index_of.get(src.0.as_str()).copied().unwrap_or(-1), true),
                    Binding::Previous { .. } => (-1, true),
                    _ => (-1, false),
                };
                let idx = rows.len() as i32;
                rows.push(
                    Row::new()
                        .int("index", idx)
                        .bool("valid", true)
                        .int("node", node_idx as i32)
                        .int("slot", slot as i32)
                        .bool("is_output", false)
                        .bool("previous", previous)
                        .int("wired_from", wired_from)
                        .str("name", name.clone())
                        .str("type_name", "Field"),
                );
            }
            let idx = rows.len() as i32;
            rows.push(
                Row::new()
                    .int("index", idx)
                    .bool("valid", true)
                    .int("node", node_idx as i32)
                    .int("slot", 0)
                    .bool("is_output", true)
                    .bool("previous", false)
                    .int("wired_from", -1)
                    .str("name", "result")
                    .str("type_name", "Field"),
            );
        }
    }
    if rows.is_empty() {
        return vec![sentinel_port_row()];
    }
    rows
}

fn sentinel_kernel_seed() -> Json {
    json!({
        "index": -1,
        "valid": false,
        "id": "",
        "category": "",
        "domain_expr": "",
        "inputs": 0,
        "outputs": 0,
        "out_is_image": false,
        "in0": "",
        "in0_type": "",
        "in1": "",
        "in1_type": "",
        "in2": "",
        "in2_type": "",
        "in3": "",
        "in3_type": "",
        "in4": "",
        "in4_type": "",
        "in5": "",
        "in5_type": "",
        "out0": "",
        "out0_type": "",
    })
}

fn sentinel_kernel_row() -> Row {
    Row::new().int("index", -1).bool("valid", false)
}

fn kernel_category(id_str: &str, ui: &entelechy_session::KernelUiMeta) -> String {
    if let Some(cat) = &ui.tool_category
        && !cat.is_empty()
    {
        return cat.clone();
    }
    id_str
        .find('.')
        .map_or("core", |pos| &id_str[..pos])
        .to_owned()
}

fn build_kernels_rows(target: &Session, graph_meta: &CachedGraphMeta) -> Vec<Row> {
    let empty_ui = KernelUiMeta::default();
    let mut entries: Vec<_> = target
        .runtime()
        .kernels()
        .filter(|v| {
            v.native().is_none()
                && !graph_meta
                    .ui(&v.manifest().id)
                    .is_some_and(|u| u.is_internal)
        })
        .collect();
    entries.sort_by(|a, b| {
        a.manifest()
            .id
            .to_string()
            .cmp(&b.manifest().id.to_string())
    });
    entries.dedup_by(|a, b| a.manifest().id == b.manifest().id);
    if entries.is_empty() {
        return vec![sentinel_kernel_row()];
    }
    entries
        .into_iter()
        .enumerate()
        .map(|(index, kv)| {
            let m = kv.manifest();
            let ui = graph_meta.ui(&m.id).unwrap_or(&empty_ui);
            let id_str = m.id.to_string();
            let category = kernel_category(&id_str, ui);
            let domain_expr = ui.default_domain.clone().unwrap_or_default();
            let structs = kv.module().map(|md| md.structs.as_slice()).unwrap_or(&[]);
            let in_spec = |i: usize| -> (String, String) {
                m.inputs.get(i).map_or_else(
                    || (String::new(), String::new()),
                    |p| (p.name.clone(), entelechy_ir::port_type_name(&p.ty, structs)),
                )
            };
            let (in0, in0_type) = in_spec(0);
            let (in1, in1_type) = in_spec(1);
            let (in2, in2_type) = in_spec(2);
            let (in3, in3_type) = in_spec(3);
            let (in4, in4_type) = in_spec(4);
            let (in5, in5_type) = in_spec(5);
            let (out0, out0_type) = match m.outputs.as_slice() {
                [p, ..] => (p.name.clone(), entelechy_ir::port_type_name(&p.ty, structs)),
                [] => (String::new(), String::new()),
            };
            let out_is_image = out0_type == "Image";
            Row::new()
                .int("index", index as i32)
                .bool("valid", true)
                .str("id", id_str)
                .str("category", category)
                .str("domain_expr", domain_expr)
                .int("inputs", m.inputs.len() as i32)
                .int("outputs", m.outputs.len() as i32)
                .bool("out_is_image", out_is_image)
                .str("in0", in0)
                .str("in0_type", in0_type)
                .str("in1", in1)
                .str("in1_type", in1_type)
                .str("in2", in2)
                .str("in2_type", in2_type)
                .str("in3", in3)
                .str("in3_type", in3_type)
                .str("in4", in4)
                .str("in4_type", in4_type)
                .str("in5", in5)
                .str("in5_type", in5_type)
                .str("out0", out0)
                .str("out0_type", out0_type)
        })
        .collect()
}

fn sentinel_node_param_seed() -> Json {
    json!({
        "index": -1,
        "valid": false,
        "node": -1,
        "scene_param": -1,
        "name": "",
        "kind": 0,
        "widget": 0,
        "value": 0.0,
        "x": 0.0,
        "y": 0.0,
        "z": 0.0,
        "w": 0.0,
        "min": 0.0,
        "max": 1.0,
        "step": 0.01,
    })
}

fn sentinel_node_param_row() -> Row {
    Row::new()
        .int("index", -1)
        .bool("valid", false)
        .int("node", -1)
        .int("scene_param", -1)
        .float("max", 1.0)
        .float("step", 0.01)
}

fn count_node_params(target: &Session) -> usize {
    let Some(graph) = target.graph() else {
        return 0;
    };
    graph
        .nodes
        .iter()
        .map(|node| {
            target
                .runtime()
                .kernel(&node.kernel)
                .map_or(0, |kv| kv.manifest().params.len())
        })
        .sum()
}

fn build_node_params_rows(target: &Session, graph_meta: &CachedGraphMeta) -> Vec<Row> {
    let Some(graph) = target.graph() else {
        return vec![sentinel_node_param_row()];
    };
    let empty_ui = KernelUiMeta::default();
    let scene_param_idx: HashMap<&str, (i32, &Value)> = graph
        .params
        .iter()
        .enumerate()
        .map(|(i, p)| (p.name.as_str(), (i as i32, &p.default)))
        .collect();
    let overrides = target.params();
    let mut rows = Vec::new();
    for (node_idx, node) in graph.nodes.iter().enumerate() {
        let Some(kv) = target.runtime().kernel(&node.kernel) else {
            continue;
        };
        let ui = graph_meta.ui(&node.kernel).unwrap_or(&empty_ui);
        for decl in &kv.manifest().params {
            let (current, sp_idx) = match node.params.get(&decl.name) {
                Some(ParamValue::Literal(v)) => (v.clone(), -1),
                Some(ParamValue::Graph(gname)) => {
                    let (idx, def) = scene_param_idx
                        .get(gname.as_str())
                        .copied()
                        .unwrap_or((-1, &decl.default));
                    let cur = overrides.get(gname).unwrap_or(def).clone();
                    (cur, idx)
                }
                None => (decl.default.clone(), -1),
            };
            let (kind, value, lanes) = unpack_value(&current);
            if kind > 5 {
                continue;
            }
            let (_, def_val, def_lanes) = unpack_value(&decl.default);
            let (mut min, mut max, mut step) = infer_range(kind, def_val, value, lanes, def_lanes);
            let mut widget: i32 = 0;
            if let Some(pm) = ui.params.get(&decl.name) {
                apply_param_ui_meta(pm, &mut min, &mut max, &mut step, &mut widget);
            }
            let idx = rows.len() as i32;
            rows.push(
                Row::new()
                    .int("index", idx)
                    .bool("valid", true)
                    .int("node", node_idx as i32)
                    .int("scene_param", sp_idx)
                    .str("name", decl.name.clone())
                    .int("kind", kind)
                    .int("widget", widget)
                    .float("value", value)
                    .float("x", lanes[0])
                    .float("y", lanes[1])
                    .float("z", lanes[2])
                    .float("w", lanes[3])
                    .float("min", min)
                    .float("max", max)
                    .float("step", step),
            );
        }
    }
    if rows.is_empty() {
        return vec![sentinel_node_param_row()];
    }
    rows
}

fn sentinel_swatch_seed() -> Json {
    json!({
        "index": -1,
        "valid": false,
        "kind": 0,
        "param_index": -1,
        "slot": 0,
        "r": 0.0,
        "g": 0.0,
        "b": 0.0,
        "a": 1.0,
        "icon": 0,
    })
}

fn sentinel_swatch_row() -> Row {
    Row::new()
        .int("index", -1)
        .bool("valid", false)
        .int("param_index", -1)
        .float("a", 1.0)
}

fn compact_wire_snippet(text: &str, max_chars: usize) -> String {
    let mut out = String::with_capacity(text.len().min(max_chars));
    let mut prev_ws = false;
    for ch in text.trim().chars() {
        let mapped = if ch.is_control() { ' ' } else { ch };
        if mapped == ' ' {
            if prev_ws {
                continue;
            }
            prev_ws = true;
        } else {
            prev_ws = false;
        }
        if out.chars().count() >= max_chars {
            break;
        }
        out.push(mapped);
    }
    out
}

fn sentinel_proto_log_seed() -> Json {
    json!({
        "index": -1,
        "valid": false,
        "seq": 0,
        "origin": 0,
        "ok": true,
        "ms": 0.0,
        "op": "",
        "channel": "",
        "req": "",
        "rep": "",
    })
}

fn sentinel_proto_log_row() -> Row {
    Row::new()
        .int("index", -1)
        .bool("valid", false)
        .int("seq", 0)
        .int("origin", 0)
        .bool("ok", true)
        .float("ms", 0.0)
        .str("op", "")
        .str("channel", "")
        .str("req", "")
        .str("rep", "")
}

/// Projects recent protocol & disk hot-reload events newest-first (`index = 0` is latest).
fn build_proto_log_rows(entries: &VecDeque<ProtoLogEntry>) -> Vec<Row> {
    if entries.is_empty() {
        return vec![sentinel_proto_log_row()];
    }
    entries
        .iter()
        .rev()
        .enumerate()
        .map(|(idx, e)| {
            Row::new()
                .int("index", idx as i32)
                .bool("valid", true)
                .int("seq", (e.seq.min(i32::MAX as u64)) as i32)
                .int("origin", e.origin)
                .bool("ok", e.ok)
                .float("ms", e.ms)
                .str("op", e.op.clone())
                .str("channel", e.channel.clone())
                .str("req", e.req.clone())
                .str("rep", e.rep.clone())
        })
        .collect()
}

fn build_swatches_rows(
    target: &mut Session,
    specs: &[(i32, i32, NodeId, String)],
) -> (Vec<Row>, i32) {
    if specs.is_empty() {
        return (vec![sentinel_swatch_row()], 0);
    }

    let mut rows = Vec::new();
    for (kind, param_index, src_node, src_port) in specs {
        let kind = *kind;
        let param_index = *param_index;
        let Some(handle) = target.cached(src_node, src_port) else {
            continue;
        };
        let Ok(data) = target.field(handle) else {
            continue;
        };
        let limit = if kind == 0 { 32u32 } else { 16u32 };
        let count = data.count().min(limit);
        for slot in 0..count {
            let Ok(words) = data.element(slot) else {
                continue;
            };
            let idx = rows.len() as i32;
            if kind == 0 {
                let r = words.first().copied().map(f32::from_bits).unwrap_or(0.0);
                let g = words.get(1).copied().map(f32::from_bits).unwrap_or(0.0);
                let b = words.get(2).copied().map(f32::from_bits).unwrap_or(0.0);
                let a = words.get(3).copied().map(f32::from_bits).unwrap_or(1.0);
                rows.push(
                    Row::new()
                        .int("index", idx)
                        .bool("valid", true)
                        .int("kind", 0)
                        .int("param_index", param_index)
                        .int("slot", slot as i32)
                        .float("r", r.clamp(0.0, 1.0))
                        .float("g", g.clamp(0.0, 1.0))
                        .float("b", b.clamp(0.0, 1.0))
                        .float("a", a.clamp(0.0, 1.0))
                        .int("icon", 0),
                );
            } else {
                let tool_kind = words.first().copied().unwrap_or(0) as i32;
                let tool_icon = words.get(1).copied().unwrap_or(tool_kind as u32) as i32;
                rows.push(
                    Row::new()
                        .int("index", idx)
                        .bool("valid", true)
                        .int("kind", 1)
                        .int("param_index", param_index)
                        .int("slot", slot as i32)
                        .float("a", 1.0)
                        .int("icon", if tool_icon > 0 { tool_icon } else { tool_kind }),
                );
            }
        }
    }
    let valid_count = rows.len() as i32;
    if rows.is_empty() {
        return (vec![sentinel_swatch_row()], 0);
    }
    (rows, valid_count)
}

#[cfg(test)]
mod tests {
    use super::*;
    use entelechy_session::{Limits, Memory};

    const TARGET_SCENE: &str = r#"
param gain: Float = 0.25;

node main: kernel {
    requires { field.write; }
    param gain: Float = gain;
    output result: Image;
    domain = vec2(8, 8);
    compute {
        return vec4(gain, 0.5, 0.75, 1.0);
    }
}
output result <- main.result;
"#;

    const SHELL_SCENE: &str = r#"
struct ParamRow {
    index: Int;
    valid: Bool;
    value: Float;
}

struct StatusRow {
    loaded: Bool;
    param_count: Int;
    node_count: Int;
}

input world: Image = stage;
input params: Rows<ParamRow> = "__world__/params.json";
input status: Rows<StatusRow> = "__world__/status.json";
input reply: Rows<Int> = protocol;
input cmd_text: Rows<Int> = text "{\"id\":1,\"op\":\"param\",\"name\":\"gain\",\"value\":0.75}";

node c: kernel {
    requires { field.read; field.write; }
    input world: Image <- world;
    input params: Rows<ParamRow> <- params;
    input status: Rows<StatusRow> <- status;
    output result: Image;
    domain = vec2(8, 8);
    compute {
        let p = sample(world);
        let first_val = at(params, 0).value;
        let pcount = float(at(status, 0).param_count);
        let xy = coord();
        if xy.x < 0.5 && xy.y < 0.5 {
            return vec4(p.x, first_val, pcount, 1.0);
        }
        return p;
    }
}

node r: kernel {
    requires { field.write; }
    output result: Rows<Float>;
    domain = 6;
    compute {
        let i = element();
        if i == 0 { return 1.0; }
        if i == 1 { return 0.0; }
        if i == 2 { return 10.0; }
        if i == 3 { return 20.0; }
        if i == 4 { return 640.0; }
        return 480.0;
    }
}

node cmd: kernel {
    requires { field.read; field.write; }
    input reply: Rows<Int> <- reply;
    input payload: Rows<Int> <- cmd_text;
    output result: Rows<Int>;
    domain = count(payload) + 1;
    compute {
        let i = element();
        if at(reply, 0) != 0 || i >= size(payload) {
            return 0;
        }
        return at(payload, i);
    }
}

output result <- c.result;
output route <- r.result to stage;
output protocol_cmd <- cmd.result to protocol;
"#;

    fn make_memory_scene(path: &str, text: &str) -> Arc<Memory> {
        let mem = Arc::new(Memory::default());
        mem.put(Path::new(path), text.as_bytes().to_vec());
        mem
    }

    #[test]
    fn shell_bridges_picture_virtual_tables_routing_and_protocol_mutation() {
        let warm = Warm::open("cpu", Limits::default()).expect("open cpu warm");
        let target_store = make_memory_scene("/target/scene.esn", TARGET_SCENE);
        let mut target = Session::open_in(
            target_store,
            Path::new("/target/scene.esn"),
            None,
            warm.runtime(),
        );
        let _ = target.sync();
        assert!(target.graph().is_some(), "target scene must load");

        let shell_store = make_memory_scene("/shell/scene.esn", SHELL_SCENE);
        let mut bridge =
            ShellBridge::open_on_warm(&warm, shell_store, Path::new("/shell/scene.esn"), None)
                .expect("open shell");
        assert!(
            bridge.session().graph().is_some(),
            "shell scene must load: {:?} / {:?}",
            bridge.session().why_no_scene(),
            bridge.last_error
        );

        let ctx = Context::default();
        let view = View {
            window: [800.0, 600.0],
            scale: 1.0,
            rate: 0.0,
            queued: 0,
        };

        // Frame 1: target renders gain=0.25 -> Shell sees 0.25 + params.json + status.json,
        // emits route, and emits `param` mutation setting gain=0.75.
        let r1 = target.evaluate(&ctx).expect("target frame 1");
        let p1 = target.picture_of(&r1).expect("target picture 1");
        let step1 = bridge.step(
            &mut target,
            None,
            view,
            Some(p1),
            &ctx,
            TargetMeta {
                world_size: (8, 8),
                ..Default::default()
            },
        );
        match step1 {
            ShellStepOutcome::Rendered {
                picture, mutated, ..
            } => {
                assert!(mutated, "shell must have mutated target param");
                let img = bridge.session_mut().picture(picture).expect("shell img 1");
                let px = img.pixels()[0];
                assert!((px[0] - 0.25).abs() < 1e-4, "stage image red = {}", px[0]);
                assert!((px[1] - 0.25).abs() < 1e-4, "params.json value = {}", px[1]);
                assert!(
                    (px[2] - 1.0).abs() < 1e-4,
                    "status.json param_count = {}",
                    px[2]
                );
            }
            ShellStepOutcome::Fallback { new_error } => {
                panic!("unexpected fallback on frame 1: {new_error:?}")
            }
            ShellStepOutcome::Inactive => panic!("unexpected inactive"),
        }

        // Verify `to stage` routing and coordinate remapping.
        let route = bridge.route();
        assert!(route.capture_pointer);
        assert!(!route.capture_keyboard);
        assert_eq!(route.viewport, Some([10.0, 20.0, 640.0, 480.0]));
        assert_eq!(bridge.map_target_pointer(110.0, 120.0), (100.0, 100.0));
        assert_eq!(bridge.target_view(view).window, [640.0, 480.0]);

        // Frame 2: target now evaluates with gain=0.75! Shell receives updated stage image
        // AND updated `__world__/params.json`, and stops emitting command since reply arrived.
        let r2 = target.evaluate(&ctx).expect("target frame 2");
        let p2 = target.picture_of(&r2).expect("target picture 2");
        let step2 = bridge.step(
            &mut target,
            None,
            view,
            Some(p2),
            &ctx,
            TargetMeta {
                world_size: (8, 8),
                ..Default::default()
            },
        );
        match step2 {
            ShellStepOutcome::Rendered {
                picture, mutated, ..
            } => {
                assert!(!mutated, "reply arrived so commander must stop emitting");
                let img = bridge.session_mut().picture(picture).expect("shell img 2");
                let px = img.pixels()[0];
                assert!((px[0] - 0.75).abs() < 1e-4, "updated stage red = {}", px[0]);
                assert!(
                    (px[1] - 0.75).abs() < 1e-4,
                    "updated params.json = {}",
                    px[1]
                );
            }
            other => panic!(
                "expected rendered frame 2, got {}",
                matches!(other, ShellStepOutcome::Inactive)
            ),
        }
    }

    #[test]
    fn shell_fault_falls_back_atomically_and_releases_routing() {
        let warm = Warm::open("cpu", Limits::default()).expect("open cpu warm");
        let target_store = make_memory_scene("/target/scene.esn", TARGET_SCENE);
        let mut target = Session::open_in(
            target_store,
            Path::new("/target/scene.esn"),
            None,
            warm.runtime(),
        );
        let _ = target.sync();

        let broken_store = make_memory_scene("/broken/scene.esn", "this is not valid esn {{{");
        let mut bridge =
            ShellBridge::open_on_warm(&warm, broken_store, Path::new("/broken/scene.esn"), None)
                .expect("open broken shell");
        // Seed a non-default route to ensure fallback resets it cleanly.
        bridge.route = ShellRoute {
            capture_pointer: true,
            capture_keyboard: true,
            viewport: Some([0.0, 0.0, 320.0, 240.0]),
            cursor: 4,
        };

        let ctx = Context::default();
        let view = View {
            window: [800.0, 600.0],
            scale: 1.0,
            rate: 0.0,
            queued: 0,
        };
        let r = target.evaluate(&ctx).expect("target frame");
        let p = target.picture_of(&r).expect("target picture");
        let outcome = bridge.step(
            &mut target,
            None,
            view,
            Some(p),
            &ctx,
            TargetMeta::default(),
        );
        assert!(matches!(
            outcome,
            ShellStepOutcome::Fallback { new_error: Some(_) }
        ));
        assert_eq!(bridge.route(), ShellRoute::default());
    }

    #[test]
    fn shell_gpu_stage_image_transfers_zero_copy_without_host_readback() {
        let limits = Limits {
            small: 0,
            ..Limits::default()
        };
        let Ok(warm) = Warm::open("gpu", limits) else {
            return;
        };
        const GPU_TARGET: &str = r#"
param gain: Float = 0.25;

node main: kernel {
    requires { field.write; }
    param gain: Float = gain;
    output result: Image;
    domain = vec2(256, 256);
    compute {
        return vec4(gain, 0.5, 0.75, 1.0);
    }
}
output result <- main.result;
"#;
        let target_store = make_memory_scene("/target/scene.esn", GPU_TARGET);
        let mut target = Session::open_in(
            target_store,
            Path::new("/target/scene.esn"),
            None,
            warm.runtime(),
        );
        let _ = target.sync();

        const GPU_SHELL: &str = r#"
input world: Image = stage;
node inv: kernel {
    requires { field.read; field.write; }
    input world: Image <- world;
    output result: Image;
    domain = vec2(256, 256);
    compute {
        let p = sample(world);
        return vec4(1.0 - p.x, p.y, p.z, 1.0);
    }
}
output result <- inv.result;
"#;
        let shell_store = make_memory_scene("/gpu_shell/scene.esn", GPU_SHELL);
        let mut bridge =
            ShellBridge::open_on_warm(&warm, shell_store, Path::new("/gpu_shell/scene.esn"), None)
                .expect("open gpu shell");

        let ctx = Context::default();
        let view = View {
            window: [64.0, 64.0],
            scale: 1.0,
            rate: 0.0,
            queued: 0,
        };
        let r = target.evaluate(&ctx).expect("gpu target frame");
        let p = target.picture_of(&r).expect("gpu target picture");

        // Confirm target picture is resident on GPU (not in Host RAM).
        assert!(
            target.on_device(p).is_some(),
            "target output must live on GPU"
        );
        assert!(
            target.runtime().host().data(p).is_err(),
            "target output must not be downloaded to Host RAM before shell step"
        );

        let step = bridge.step(
            &mut target,
            None,
            view,
            Some(p),
            &ctx,
            TargetMeta::default(),
        );
        let shell_pic = match step {
            ShellStepOutcome::Rendered { picture, .. } => picture,
            ShellStepOutcome::Fallback { new_error } => {
                panic!("unexpected gpu shell fallback: {new_error:?}")
            }
            ShellStepOutcome::Inactive => panic!("unexpected inactive"),
        };

        // Target output STILL must NOT have been downloaded to Host RAM!
        assert!(
            target.runtime().host().data(p).is_err(),
            "zero-copy GPU stage handoff must NOT trigger Host readback on target"
        );
        // Shell output should also be GPU-resident and contain inverted target pixel!
        assert!(
            bridge.session().on_device(shell_pic).is_some(),
            "shell output must stay GPU-resident"
        );
        let img = bridge
            .session_mut()
            .picture(shell_pic)
            .expect("read shell output for assertion");
        let px = img.pixels()[0];
        assert!(
            (px[0] - 0.75).abs() < 1e-4,
            "expected 1.0 - 0.25, got {}",
            px[0]
        );
        assert!((px[1] - 0.5).abs() < 1e-4, "expected 0.5, got {}", px[1]);
    }

    #[test]
    fn shell_pause_protocol_command_controls_live_play_clock() {
        let warm = Warm::open("cpu", Limits::default()).expect("open cpu warm");
        let target_store = make_memory_scene("/target/scene.esn", TARGET_SCENE);
        let mut target = Session::open_in(
            target_store,
            Path::new("/target/scene.esn"),
            None,
            warm.runtime(),
        );
        let _ = target.sync();

        let mut play = Play::new(|| 1.0);
        assert!(!play.paused());
        let view = View {
            window: [640.0, 360.0],
            scale: 1.0,
            rate: 0.0,
            queued: 0,
        };

        let reply1 = execute_protocol_line(
            &mut target,
            Some(&mut play),
            view,
            None,
            r#"{"id":1,"op":"pause"}"#,
        );
        assert!(reply1.contains(r#""paused":true"#), "reply1 = {reply1}");
        assert!(play.paused());

        let t0 = play.time();
        let reply2 = execute_protocol_line(
            &mut target,
            Some(&mut play),
            view,
            None,
            r#"{"id":2,"op":"pause","step":2}"#,
        );
        assert!(reply2.contains(r#""paused":true"#), "reply2 = {reply2}");
        assert!(
            (play.time() - (t0 + 2.0 * entelechy_stage::STEP)).abs() < 1e-6,
            "expected +2 steps, got {} vs {}",
            play.time(),
            t0
        );
    }

    #[test]
    fn shell_mutates_bundled_capsule_params_without_panicking() {
        let warm = Warm::open("cpu", Limits::default()).expect("open cpu warm");
        let source_store = make_memory_scene("/target/scene.esn", TARGET_SCENE);
        let mut source = Session::open_in(
            source_store,
            Path::new("/target/scene.esn"),
            None,
            warm.runtime(),
        );
        let _ = source.sync();
        let bundle = source.bundle_default_fonts().expect("compile bundle");
        let (mut bundled, _) =
            Session::open_bundle_on(warm.runtime(), bundle, false).expect("open bundle");

        let shell_store = make_memory_scene("/shell/scene.esn", SHELL_SCENE);
        let mut bridge =
            ShellBridge::open_on_warm(&warm, shell_store, Path::new("/shell/scene.esn"), None)
                .expect("open shell");

        let ctx = Context::default();
        let view = View {
            window: [640.0, 360.0],
            scale: 1.0,
            rate: 0.0,
            queued: 0,
        };

        // Frame 1: Shell reads bundled world's picture + params.json and sends `param` op.
        let r1 = bundled.evaluate(&ctx).expect("bundled frame 1");
        let p1 = bundled.picture_of(&r1).expect("bundled pic 1");
        let step1 = bridge.step(
            &mut bundled,
            None,
            view,
            Some(p1),
            &ctx,
            TargetMeta::default(),
        );
        assert!(matches!(
            step1,
            ShellStepOutcome::Rendered { mutated: true, .. }
        ));

        // Frame 2: Bundled world must now reflect updated gain=0.75!
        let r2 = bundled.evaluate(&ctx).expect("bundled frame 2");
        let p2 = bundled.picture_of(&r2).expect("bundled pic 2");
        let img = bundled.picture(p2).expect("bundled img 2");
        assert!(
            (img.pixels()[0][0] - 0.75).abs() < 1e-4,
            "expected bundled gain=0.75, got {}",
            img.pixels()[0][0]
        );
    }

    #[test]
    fn target_view_floors_fractional_shell_viewport_for_window_domain() {
        const FRACTIONAL_SHELL: &str = r#"
input world: Image = stage;
node route: test.frac_route@1 { domain = 6; }
output result <- world;
output stage_route <- route.result to stage;

kernel test.frac_route@1 {
    requires { field.write; }
    output result: Rows<Float>;
    compute {
        let i = element();
        return match i {
            0 => 0.0,
            1 => 0.0,
            2 => 10.7,
            3 => 0.0,
            4 => 793.6,
            _ => 388.8
        };
    }
}
"#;
        const WINDOW_TARGET: &str = r#"
node view: test.win_view@1 { domain = window(); }
output result <- view.result;

kernel test.win_view@1 {
    requires { field.write; }
    output result: Image;
    compute { return vec4(0.2, 0.4, 0.6, 1.0); }
}
"#;
        let warm = Warm::open("cpu", Limits::default()).expect("open cpu warm");
        let target_store = make_memory_scene("/target/scene.esn", WINDOW_TARGET);
        let mut target = Session::open_in(
            target_store,
            Path::new("/target/scene.esn"),
            None,
            warm.runtime(),
        );
        let _ = target.sync();

        let shell_store = make_memory_scene("/shell/scene.esn", FRACTIONAL_SHELL);
        let mut bridge =
            ShellBridge::open_on_warm(&warm, shell_store, Path::new("/shell/scene.esn"), None)
                .expect("open shell");

        let full_view = View {
            window: [1280.0, 720.0],
            scale: 1.0,
            rate: 0.0,
            queued: 0,
        };
        let mut ctx = Context {
            window: full_view.window,
            ..Context::default()
        };
        let r0 = target.evaluate(&ctx).expect("target initial frame");
        let p0 = target.picture_of(&r0).expect("target initial pic");
        let _ = bridge.step(
            &mut target,
            None,
            full_view,
            Some(p0),
            &ctx,
            TargetMeta::default(),
        );

        let docked = bridge.target_view(full_view);
        assert_eq!(docked.window, [793.0, 388.0]);
        assert_eq!(bridge.map_target_pointer(20.0, 15.0), (10.0, 15.0));

        // Target world with `domain = window()` must evaluate cleanly at the floored size.
        ctx.window = docked.window;
        let r1 = target
            .evaluate(&ctx)
            .expect("target evaluates with floored integer window");
        assert!(target.picture_of(&r1).is_some());
    }

    #[test]
    fn shell_projects_ports_and_kernels_and_composes_graph_live() {
        const TWO_NODE_TARGET: &str = r#"
kernel demo.gen@1 {
    requires { field.write; }
    output result: Image;
    compute { return vec4(0.2, 0.3, 0.4, 1.0); }
}

kernel demo.tint@1 {
    requires { field.read; field.write; }
    input src: Image;
    output result: Image;
    compute {
        let c = at(src, icoord());
        return vec4(c.rgb * 2.0, 1.0);
    }
}

node a: demo.gen@1 { domain = vec2(8, 8); }
node b: demo.tint@1 { src <- a.result; domain = vec2(8, 8); }
output result <- b.result;
"#;

        const COMPOSE_SHELL: &str = r#"
struct PortRow {
    index: Int;
    valid: Bool;
    node: Int;
    slot: Int;
    is_output: Bool;
    previous: Bool;
    wired_from: Int;
    name: [Int; 16];
    type_name: [Int; 24];
}

struct KernelRow {
    index: Int;
    valid: Bool;
    id: [Int; 24];
    inputs: Int;
    outputs: Int;
    out_is_image: Bool;
    in0: [Int; 16];
    in0_type: [Int; 24];
    out0: [Int; 16];
}

input world: Image = stage;
input ports: Rows<PortRow> = "__world__/ports.json";
input kernels: Rows<KernelRow> = "__world__/kernels.json";
input add_cmd: Rows<Int> = text "{\"id\":7,\"op\":\"compose\",\"edits\":[{\"text\":\"node c: demo.tint@1 { src <- b.result; domain = vec2(8, 8); }\"},{\"output\":\"result\",\"text\":\"output result <- c.result;\"}]}";

node probe: test.port_probe@1 {
    ports <- ports;
    kernels <- kernels;
    domain = 2;
}
node emit: test.emit_add@1 {
    ports <- ports;
    add_cmd <- add_cmd;
    domain = 256;
}
output result <- world;
output probe_out <- probe.result;
output proto_cmd <- emit.result to protocol;

kernel test.port_probe@1 {
    requires { field.read; field.write; }
    input ports: Rows<PortRow>;
    input kernels: Rows<KernelRow>;
    output result: Rows<Int>;
    compute {
        return if element() == 0 { size(ports) } else { size(kernels) };
    }
}

kernel test.emit_add@1 {
    requires { field.read; field.write; }
    input ports: Rows<PortRow>;
    input add_cmd: Rows<Int>;
    output result: Rows<Int>;
    compute {
        let i = element();
        if size(ports) == 3 && i < size(add_cmd) {
            return at(add_cmd, i);
        }
        return 0;
    }
}
"#;

        let warm = Warm::open("cpu", Limits::default()).expect("open cpu warm");
        let target_store = make_memory_scene("/target/scene.esn", TWO_NODE_TARGET);
        let mut target = Session::open_in(
            target_store,
            Path::new("/target/scene.esn"),
            None,
            warm.runtime(),
        );
        let _ = target.sync();

        let shell_store = make_memory_scene("/shell/scene.esn", COMPOSE_SHELL);
        let mut bridge =
            ShellBridge::open_on_warm(&warm, shell_store, Path::new("/shell/scene.esn"), None)
                .expect("open compose shell");

        let ctx = Context::default();
        let view = View {
            window: [8.0, 8.0],
            scale: 1.0,
            rate: 0.0,
            queued: 0,
        };

        // Frame 1: Shell sees 3 ports (`a.result`, `b.src`, `b.result`) & 2 kernels (`demo.gen@1`, `demo.tint@1`)
        // and emits a `compose` edit adding node `c` + rewiring `output result <- c.result`.
        let r0 = target.evaluate(&ctx).expect("target frame 1");
        let p0 = target.picture_of(&r0).expect("target pic 1");
        let step1 = bridge.step(
            &mut target,
            None,
            view,
            Some(p0),
            &ctx,
            TargetMeta::default(),
        );
        assert!(matches!(
            step1,
            ShellStepOutcome::Rendered { mutated: true, .. }
        ));
        assert_eq!(target.graph().expect("graph").nodes.len(), 3);

        // Frame 2: Target evaluates with node `c` (double tint: 0.2 * 2 * 2 = 0.8) and ports.json updates to 5 ports!
        let r1 = target.evaluate(&ctx).expect("target frame 2");
        let p1 = target.picture_of(&r1).expect("target pic 2");
        let img = target.picture(p1).expect("target img 2");
        assert!((img.pixels()[0][0] - 0.8).abs() < 1e-4);

        let step2 = bridge.step(
            &mut target,
            None,
            view,
            Some(p1),
            &ctx,
            TargetMeta::default(),
        );
        let ShellStepOutcome::Rendered { report, .. } = step2 else {
            panic!("expected Rendered on frame 2");
        };
        let probe_h = report
            .outputs
            .iter()
            .find(|(name, _)| name == "probe_out")
            .map(|(_, h)| *h)
            .expect("probe handle");
        let probe_f = bridge.session_mut().field(probe_h).expect("probe field");
        assert_eq!(probe_f.storage()[0] as i32, 5); // a.result + b.(src,result) + c.(src,result)
        assert_eq!(probe_f.storage()[1] as i32, 2); // demo.gen@1, demo.tint@1
    }

    #[test]
    fn shell_projects_annotations_node_params_swatches_preview_and_undo() {
        const RICH_WORLD: &str = r#"
param size_px: Int = 64;
param color_idx: Int = 0;
param brush_px: Int = 2;

require min_sz: size_px >= 8;
require max_sz: size_px <= 256;

@domain(2)
kernel rich.pal@1 {
    requires { field.write; }
    @color
    param tint: Vec3 = vec3(0.25, 0.50, 0.75);
    output result: Rows<Vec4>;
    compute {
        if element() == 0 { return vec4(tint, 1.0); }
        return vec4(1.0, 0.8, 0.2, 1.0);
    }
}

@tool(category = "paint")
kernel rich.draw@1 {
    requires { field.read; field.write; }
    @palette(param = "color_idx")
    input pal: Rows<Vec4>;
    param color_idx: Int = 0;
    @param(min = 1, max = 8, step = 1)
    param brush_px: Int = 2;
    output result: Image;
    compute {
        let c = at(pal, clamp(color_idx, 0, count(pal) - 1));
        return c;
    }
}

node pal: rich.pal@1 { domain = 2; tint = vec3(0.25, 0.50, 0.75); }
node draw: rich.draw@1 {
    domain = vec2(8, 8);
    pal <- pal.result;
    color_idx = color_idx;
    brush_px = brush_px;
}
output picture <- draw.result;
"#;

        const WORKBENCH_SHELL: &str = r#"
struct StatusRow {
    loaded: Bool;
    editable: Bool;
    can_undo: Bool;
    can_redo: Bool;
    preview_node: Int;
    node_count: Int;
    node_param_count: Int;
    swatch_count: Int;
}
struct ParamRow {
    index: Int;
    valid: Bool;
    name: [Int; 16];
    kind: Int;
    widget: Int;
    min: Float;
    max: Float;
}
struct NodeParamRow {
    index: Int;
    valid: Bool;
    node: Int;
    scene_param: Int;
    kind: Int;
    widget: Int;
    x: Float;
    y: Float;
    z: Float;
}
struct SwatchRow {
    index: Int;
    valid: Bool;
    kind: Int;
    param_index: Int;
    slot: Int;
    r: Float;
    g: Float;
    b: Float;
}
struct KernelRow {
    index: Int;
    valid: Bool;
    category: [Int; 12];
    domain_expr: [Int; 32];
}
input world: Image = stage;
input status: Rows<StatusRow> = "__world__/status.json";
input params: Rows<ParamRow> = "__world__/params.json";
input node_params: Rows<NodeParamRow> = "__world__/node_params.json";
input swatches: Rows<SwatchRow> = "__world__/swatches.json";
input kernels: Rows<KernelRow> = "__world__/kernels.json";
input cmd_preview: Rows<Int> = text "{\"id\":1,\"op\":\"preview\",\"node\":\"pal\"}";
input cmd_add: Rows<Int> = text "{\"id\":2,\"op\":\"compose\",\"edits\":[{\"text\":\"node extra: rich.pal@1 { domain = 2; }\"}]}";
input cmd_undo: Rows<Int> = text "{\"id\":3,\"op\":\"undo\"}";
input cmd_redo: Rows<Int> = text "{\"id\":4,\"op\":\"redo\"}";

kernel wb.step@1 {
    requires { field.read; field.write; }
    input prev: Rows<Int>;
    output result: Rows<Int>;
    compute { return sample(prev) + 1; }
}
kernel wb.cmd@1 {
    requires { field.read; field.write; }
    input step: Rows<Int>;
    input c1: Rows<Int>;
    input c2: Rows<Int>;
    input c3: Rows<Int>;
    input c4: Rows<Int>;
    output result: Rows<Int>;
    compute {
        let s = at(step, 0);
        let i = element();
        if s == 1 { return if i < size(c1) { at(c1, i) } else { 0 }; }
        if s == 2 { return if i < size(c2) { at(c2, i) } else { 0 }; }
        if s == 3 { return if i < size(c3) { at(c3, i) } else { 0 }; }
        if s == 4 { return if i < size(c4) { at(c4, i) } else { 0 }; }
        return 0;
    }
}
kernel wb.probe@1 {
    requires { field.read; field.write; }
    input st: Rows<StatusRow>;
    input ps: Rows<ParamRow>;
    input nps: Rows<NodeParamRow>;
    input sw: Rows<SwatchRow>;
    output result: Rows<Float>;
    compute {
        let i = element();
        let s = at(st, 0);
        if i == 0 { return at(ps, 0).min; }             // size_px min = 8
        if i == 1 { return at(ps, 0).max; }             // size_px max = 256
        if i == 2 { return float(at(ps, 1).widget); }   // color_idx widget = 1 (palette)
        if i == 3 { return at(ps, 2).max; }             // brush_px max = 8
        if i == 4 { return float(at(nps, 0).widget); }  // pal.tint widget = 3 (color)
        if i == 5 { return at(sw, 0).r; }               // live swatch[0].r = 0.25
        if i == 6 { return float(s.preview_node); }     // preview_node idx
        if i == 7 { return float(s.node_count); }       // node_count
        if i == 8 { return if s.can_undo { 1.0 } else { 0.0 }; }
        return if s.can_redo { 1.0 } else { 0.0 };
    }
}
kernel wb.view@1 {
    requires { field.read; field.write; }
    input world: Image;
    output result: Image;
    compute { return sample(world); }
}

node z: Rows<Int> { domain = 1; value = 0; }
node step: wb.step@1 { prev <~ step.result from z.result; domain = 1; }
node cmd: wb.cmd@1 {
    step <- step.result;
    c1 <- cmd_preview;
    c2 <- cmd_add;
    c3 <- cmd_undo;
    c4 <- cmd_redo;
    domain = 128;
}
node probe: wb.probe@1 {
    st <- status;
    ps <- params;
    nps <- node_params;
    sw <- swatches;
    domain = 10;
}
node view: wb.view@1 { world <- world; domain = vec2(8, 8); }
output result <- view.result;
output proto <- cmd.result to protocol;
output probe_out <- probe.result;
"#;

        let warm = Warm::open("cpu", Limits::default()).expect("warm cpu");
        let target_store = make_memory_scene("/world/scene.esn", RICH_WORLD);
        let mut target = Session::open_in(
            target_store,
            Path::new("/world/scene.esn"),
            None,
            warm.runtime(),
        );
        target.sync();
        assert!(target.graph().is_some(), "rich world loaded");
        let mut play = Play::new(|| 0.0);

        let shell_store = make_memory_scene("/shell/scene.esn", WORKBENCH_SHELL);
        let mut bridge =
            ShellBridge::open_on_warm(&warm, shell_store, Path::new("/shell/scene.esn"), None)
                .expect("open workbench shell");

        let ctx = Context::default();
        let view = View {
            window: [8.0, 8.0],
            scale: 1.0,
            rate: 0.0,
            queued: 0,
        };

        let run_step =
            |bridge: &mut ShellBridge, target: &mut Session, play: &mut Play| -> Vec<f32> {
                let r = target.evaluate(&ctx).expect("target eval");
                let p = target.picture_of(&r).expect("target pic");
                let ShellStepOutcome::Rendered { report, .. } = bridge.step(
                    target,
                    Some(play),
                    view,
                    Some(p),
                    &ctx,
                    TargetMeta::default(),
                ) else {
                    panic!("expected Rendered");
                };
                let h = report
                    .outputs
                    .iter()
                    .find(|(n, _)| n == "probe_out")
                    .map(|(_, h)| *h)
                    .expect("probe_out");
                let f = bridge.session_mut().field(h).expect("probe field");
                f.storage()
                    .iter()
                    .take(10)
                    .copied()
                    .map(f32::from_bits)
                    .collect()
            };

        // Step 1: verifies annotations/bounds/node_params/swatches AND triggers non-destructive `preview`!
        let p1 = run_step(&mut bridge, &mut target, &mut play);
        assert_eq!(p1[0], 8.0); // require min_sz
        assert_eq!(p1[1], 256.0); // require max_sz
        assert_eq!(p1[2], 1.0); // @palette widget
        assert_eq!(p1[3], 8.0); // @param(max = 8)
        assert_eq!(p1[4], 3.0); // @color widget on pal.tint
        assert!((p1[5] - 0.25).abs() < 1e-4); // live evaluated swatch[0].r
        assert_eq!(play.preview_node().map(|n| n.0.as_str()), Some("pal"));

        // Step 2: observes `preview_node == 0` AND emits `compose` adding node `extra` (3 nodes)!
        let p2 = run_step(&mut bridge, &mut target, &mut play);
        assert_eq!(p2[6], 0.0); // preview_node projected as index 0
        assert_eq!(target.graph().expect("g").nodes.len(), 3);

        // Step 3: observes `can_undo == 1` & `node_count == 3`, AND triggers `undo` -> back to 2 nodes!
        let p3 = run_step(&mut bridge, &mut target, &mut play);
        assert_eq!(p3[7], 3.0);
        assert_eq!(p3[8], 1.0);
        assert_eq!(target.graph().expect("g").nodes.len(), 2);

        // Step 4: observes `can_redo == 1` & `node_count == 2`, AND triggers `redo` -> back to 3 nodes!
        let p4 = run_step(&mut bridge, &mut target, &mut play);
        assert_eq!(p4[7], 2.0);
        assert_eq!(p4[9], 1.0);
        assert_eq!(target.graph().expect("g").nodes.len(), 3);
    }

    #[test]
    fn shell_projects_zero_json_typed_fields_and_toggleable_thumbs() {
        const IMG_WORLD: &str = r#"
kernel img.gold@1 {
    requires { field.write; }
    output result: Image;
    compute { return vec4(0.95, 0.72, 0.20, 1.0); }
}
node gold: img.gold@1 { domain = vec2(16, 16); }
output picture <- gold.result;
"#;

        const THUMB_SHELL: &str = r#"
struct StatusRow {
    loaded: Bool;
    thumbs_enabled: Bool;
    node_count: Int;
}
struct NodeRow {
    index: Int;
    valid: Bool;
    thumb_slot: Int;
}
input world: Image = stage;
input status: Rows<StatusRow> = "__world__/status.json";
input nodes: Rows<NodeRow> = "__world__/nodes.json";
input thumbs: Image = "__world__/thumbs.png";
input cmd_on: Rows<Int> = text "{\"id\":1,\"op\":\"thumbs\",\"enabled\":true}";
input cmd_off: Rows<Int> = text "{\"id\":2,\"op\":\"thumbs\",\"enabled\":false}";

kernel th.step@1 {
    requires { field.read; field.write; }
    input prev: Rows<Int>;
    output result: Rows<Int>;
    compute { return sample(prev) + 1; }
}
kernel th.cmd@1 {
    requires { field.read; field.write; }
    input step: Rows<Int>;
    input c_on: Rows<Int>;
    input c_off: Rows<Int>;
    output result: Rows<Int>;
    compute {
        let s = at(step, 0);
        let i = element();
        if s == 1 { return if i < size(c_on) { at(c_on, i) } else { 0 }; }
        if s == 2 { return if i < size(c_off) { at(c_off, i) } else { 0 }; }
        return 0;
    }
}
kernel th.probe@1 {
    requires { field.read; field.write; }
    input st: Rows<StatusRow>;
    input nd: Rows<NodeRow>;
    input th: Image;
    output result: Rows<Float>;
    compute {
        let i = element();
        let s = at(st, 0);
        let n = at(nd, 0);
        let px = at(th, ivec2(32, 24));
        if i == 0 { return if s.thumbs_enabled { 1.0 } else { 0.0 }; }
        if i == 1 { return float(n.thumb_slot); }
        if i == 2 { return px.x; }
        return px.y;
    }
}
kernel th.view@1 {
    requires { field.read; field.write; }
    input world: Image;
    output result: Image;
    compute { return sample(world); }
}

node z: Rows<Int> { domain = 1; value = 0; }
node step: th.step@1 { prev <~ step.result from z.result; domain = 1; }
node cmd: th.cmd@1 { step <- step.result; c_on <- cmd_on; c_off <- cmd_off; domain = 64; }
node probe: th.probe@1 { st <- status; nd <- nodes; th <- thumbs; domain = 4; }
node view: th.view@1 { world <- world; domain = vec2(8, 8); }
output result <- view.result;
output proto <- cmd.result to protocol;
output probe_out <- probe.result;
"#;

        let warm = Warm::open("cpu", Limits::default()).expect("warm cpu");
        let target_store = make_memory_scene("/world/scene.esn", IMG_WORLD);
        let mut target = Session::open_in(
            target_store,
            Path::new("/world/scene.esn"),
            None,
            warm.runtime(),
        );
        target.sync();

        let shell_store = make_memory_scene("/shell/scene.esn", THUMB_SHELL);
        let mut bridge =
            ShellBridge::open_on_warm(&warm, shell_store, Path::new("/shell/scene.esn"), None)
                .expect("open thumb shell");
        // Snapshot the startup seed map — live steps must NEVER rewrite `Kept` JSON files!
        let seed_snapshot = bridge.last_written.clone();

        let ctx = Context::default();
        let view = View {
            window: [8.0, 8.0],
            scale: 1.0,
            rate: 0.0,
            queued: 0,
        };

        let run_step = |bridge: &mut ShellBridge, target: &mut Session| -> Vec<f32> {
            let r = target.evaluate(&ctx).expect("target eval");
            let p = target.picture_of(&r).expect("target pic");
            let ShellStepOutcome::Rendered { report, .. } =
                bridge.step(target, None, view, Some(p), &ctx, TargetMeta::default())
            else {
                panic!("expected Rendered");
            };
            let h = report
                .outputs
                .iter()
                .find(|(n, _)| n == "probe_out")
                .map(|(_, h)| *h)
                .expect("probe_out");
            let f = bridge.session_mut().field(h).expect("probe field");
            f.storage()
                .iter()
                .take(4)
                .copied()
                .map(f32::from_bits)
                .collect()
        };

        // Frame 1: thumbs start OFF (`thumb_slot == -1`), command turns them ON!
        let f1 = run_step(&mut bridge, &mut target);
        assert_eq!(f1[0], 0.0);
        assert_eq!(f1[1], -1.0);
        assert_eq!(
            bridge.last_written, seed_snapshot,
            "zero Kept JSON writes on live frames"
        );

        // Frame 2: thumbs are ON (`thumb_slot == 0`), slot 0 holds live golden pixels `(0.95, 0.72)`!
        let f2 = run_step(&mut bridge, &mut target);
        assert_eq!(f2[0], 1.0);
        assert_eq!(f2[1], 0.0);
        assert!(
            (f2[2] - 0.95).abs() < 0.03,
            "expected golden thumb R ~0.95, got {}",
            f2[2]
        );
        assert!(
            (f2[3] - 0.72).abs() < 0.03,
            "expected golden thumb G ~0.72, got {}",
            f2[3]
        );
        assert_eq!(
            bridge.last_written, seed_snapshot,
            "zero Kept JSON writes on live frames"
        );

        // Frame 3: thumbs toggled back OFF -> `thumb_slot == -1` and atlas cleared!
        let f3 = run_step(&mut bridge, &mut target);
        assert_eq!(f3[0], 0.0);
        assert_eq!(f3[1], -1.0);
    }

    #[test]
    fn shell_route_reads_optional_seventh_cursor_hint_slot() {
        let warm = Warm::open("cpu", Limits::default()).expect("cpu warm");
        let target_store = Arc::new(Memory::default());
        target_store.put(
            Path::new("/w/scene.esn"),
            br#"
                kernel w.pic@1 {
                    requires { field.write; }
                    output result: Image;
                    compute { return vec4(0.1, 0.2, 0.3, 1.0); }
                }
                node p: w.pic@1 { domain = vec2(4, 4); }
                output result <- p.result;
            "#
            .to_vec(),
        );
        let mut target = Session::open_in(
            Arc::clone(&target_store) as Arc<dyn Store>,
            Path::new("/w/scene.esn"),
            None,
            warm.runtime(),
        );
        let _ = target.sync();

        let shell_store = Arc::new(Memory::default());
        shell_store.put(
            Path::new("/s/scene.esn"),
            br#"
                input world: Image = stage;
                kernel s.view@1 {
                    requires { field.read; field.write; }
                    input world: Image;
                    output result: Image;
                    compute { return at(world, ivec2(0, 0)); }
                }
                kernel s.route@1 {
                    requires { field.write; }
                    output result: Rows<Float>;
                    compute {
                        return match element() {
                            0 => 1.0,
                            1 => 1.0,
                            2 => 0.0,
                            3 => 0.0,
                            4 => 4.0,
                            5 => 4.0,
                            _ => 4.0
                        };
                    }
                }
                node v: s.view@1 { world <- world; domain = vec2(4, 4); }
                node r: s.route@1 { domain = 7; }
                output result <- v.result;
                output stage_route <- r.result to stage;
            "#
            .to_vec(),
        );
        let mut bridge = ShellBridge::open_on_warm(
            &warm,
            Arc::clone(&shell_store) as Arc<dyn Store>,
            Path::new("/s/scene.esn"),
            None,
        )
        .expect("shell");
        let ctx = Context::default();
        let view = View {
            window: [4.0, 4.0],
            scale: 1.0,
            rate: 0.0,
            queued: 0,
        };
        let tr = target.evaluate(&ctx).expect("target");
        let tp = target.picture_of(&tr).expect("pic");
        let _ = bridge.step(
            &mut target,
            None,
            view,
            Some(tp),
            &ctx,
            TargetMeta::default(),
        );
        let route = bridge.route();
        assert!(route.capture_pointer);
        assert!(route.capture_keyboard);
        assert_eq!(route.viewport, Some([0.0, 0.0, 4.0, 4.0]));
        assert_eq!(route.cursor, 4);
    }

    #[test]
    fn shell_working_buffer_isolates_edits_until_save_and_supports_undo_revert() {
        let warm = Warm::open("cpu", Limits::default()).expect("cpu warm");
        let base_store = Arc::new(Memory::default());
        let orig_scene = r#"
            kernel demo.gen@1 {
                requires { field.write; }
                param v: Float = 0.25;
                output result: Image;
                compute { return vec4(v, 0.2, 0.3, 1.0); }
            }
            node a: demo.gen@1 { domain = vec2(4, 4); }
            output result <- a.result;
        "#;
        let scene_path = PathBuf::from("/wb/scene.esn");
        base_store
            .write(&scene_path, orig_scene.as_bytes())
            .expect("seed base scene");

        let mut target = Session::open_in(
            Arc::clone(&base_store) as Arc<dyn Store>,
            &scene_path,
            None,
            warm.runtime(),
        );
        let _ = target.sync_settled();
        let mut play = Play::new(|| 0.0);
        let ctx = Context::default();
        let view = View {
            window: [4.0, 4.0],
            scale: 1.0,
            rate: 0.0,
            queued: 0,
        };
        assert!(target.enable_working_buffer());
        assert!(!target.is_dirty());

        let mut undo_stack = Vec::new();
        let mut redo_stack = Vec::new();
        let mut thumbs = false;

        // 1. Compose adds a node in memory ONLY: base_store stays completely untouched!
        let add_req = r#"{"id":1,"op":"compose","edits":[{"text":"node b: demo.gen@1 { domain = vec2(4, 4); }"}]}"#;
        let r1 = execute_protocol_line_with_history(
            &mut target,
            Some(&mut play),
            view,
            None,
            add_req,
            &mut undo_stack,
            &mut redo_stack,
            &mut thumbs,
        );
        assert!(extract_reply_error(&r1).is_none(), "add reply: {r1}");
        assert_eq!(target.graph().expect("g").nodes.len(), 2);
        assert!(target.is_dirty(), "working buffer must be marked dirty");
        assert_eq!(
            String::from_utf8(base_store.read(&scene_path).expect("base unchanged")).unwrap(),
            orig_scene,
            "base store must NEVER be mutated before explicit save"
        );

        // 2. Undo restores 1 node AND clears dirty because working text matches base again!
        let r2 = execute_protocol_line_with_history(
            &mut target,
            Some(&mut play),
            view,
            None,
            r#"{"id":2,"op":"undo"}"#,
            &mut undo_stack,
            &mut redo_stack,
            &mut thumbs,
        );
        assert!(extract_reply_error(&r2).is_none(), "undo reply: {r2}");
        assert_eq!(target.graph().expect("g").nodes.len(), 1);
        assert!(
            !target.is_dirty(),
            "undoing back to disk bytes must clear dirty flag"
        );

        // 3. Redo restores 2 nodes + dirty; explicit Save flushes to base_store and clears dirty!
        let r3 = execute_protocol_line_with_history(
            &mut target,
            Some(&mut play),
            view,
            None,
            r#"{"id":3,"op":"redo"}"#,
            &mut undo_stack,
            &mut redo_stack,
            &mut thumbs,
        );
        assert!(extract_reply_error(&r3).is_none(), "redo reply: {r3}");
        assert_eq!(target.graph().expect("g").nodes.len(), 2);
        assert!(target.is_dirty());

        let r4 = execute_protocol_line_with_history(
            &mut target,
            Some(&mut play),
            view,
            None,
            r#"{"id":4,"op":"save"}"#,
            &mut undo_stack,
            &mut redo_stack,
            &mut thumbs,
        );
        assert!(extract_reply_error(&r4).is_none(), "save reply: {r4}");
        assert!(!target.is_dirty(), "save must clear dirty flag");
        assert!(
            String::from_utf8(base_store.read(&scene_path).expect("base saved"))
                .unwrap()
                .contains("node b:"),
            "explicit save must persist edits to base store"
        );

        // 4. Another unsaved edit + Revert discards back to last saved state cleanly!
        let r5 = execute_protocol_line_with_history(
            &mut target,
            Some(&mut play),
            view,
            None,
            r#"{"id":5,"op":"compose","edits":[{"text":"node c: demo.gen@1 { domain = vec2(4, 4); }"}]}"#,
            &mut undo_stack,
            &mut redo_stack,
            &mut thumbs,
        );
        assert!(extract_reply_error(&r5).is_none(), "add c: {r5}");
        assert_eq!(target.graph().expect("g").nodes.len(), 3);
        assert!(target.is_dirty());

        let r6 = execute_protocol_line_with_history(
            &mut target,
            Some(&mut play),
            view,
            None,
            r#"{"id":6,"op":"revert"}"#,
            &mut undo_stack,
            &mut redo_stack,
            &mut thumbs,
        );
        assert!(extract_reply_error(&r6).is_none(), "revert reply: {r6}");
        assert_eq!(target.graph().expect("g").nodes.len(), 2);
        assert!(!target.is_dirty());
        assert!(undo_stack.is_empty());
        let _ = target.evaluate(&ctx).expect("clean evaluate after revert");
    }

    #[test]
    fn shell_preserves_unwired_manifest_ports_and_raw_out_type() {
        const WORLD: &str = r#"
kernel demo.gen@1 {
    requires { field.write; }
    output result: Image;
    compute { return vec4(1.0, 0.5, 0.2, 1.0); }
}
kernel demo.mix@1 {
    requires { field.read; field.write; }
    input a: Image;
    input b: Image;
    output result: Image;
    compute { return sample(a) * 0.5 + sample(b) * 0.5; }
}
node bg_base: demo.gen@1 { domain = vec2(8, 8); }
node bg_final: demo.mix@1 { a <- bg_base.result; b <- bg_base.result; domain = vec2(8, 8); }
node n_1: demo.mix@1 { domain = vec2(8, 8); }
node n_2: demo.mix@1 { domain = vec2(8, 8); }
node viewport: demo.mix@1 { a <- bg_final.result; b <- bg_base.result; domain = vec2(8, 8); }
output result <- viewport.result;
"#;
        use crate::shell_fields::FieldVal;

        let warm = Warm::open("cpu", Limits::default()).expect("warm cpu");
        let store = make_memory_scene("/world/scene.esn", WORLD);
        let mut target =
            Session::open_in(store, Path::new("/world/scene.esn"), None, warm.runtime());
        let _ = target.sync();

        // Unwired draft node `n_1` (index 2) MUST still report full declared manifest inputs (2),
        // exact contiguous `first_port`/`port_span` (3), raw IR `out_type` ("Image"), and 2 unwired `PortRow`s!
        let node_rows = build_nodes_rows(&target, &HashMap::new());
        let port_rows = build_ports_rows(&target);
        assert_eq!(node_rows.len(), 5);
        assert_eq!(
            node_rows[2].get("out_type"),
            Some(&FieldVal::Str("Image".to_owned()))
        );
        assert_eq!(node_rows[2].get("first_port"), Some(&FieldVal::Int(4)));
        assert_eq!(node_rows[2].get("port_span"), Some(&FieldVal::Int(3)));
        let total_ports: i32 = [1, 3, 3, 3, 3].iter().sum();
        assert_eq!(port_rows.len(), total_ports as usize);

        let n1_ports = node_port_counts(&target, &target.graph().unwrap().nodes[2]);
        assert_eq!(n1_ports, (2, 1));
    }

    #[test]
    fn shell_projects_vec4_rgba_color_params_and_updates_scene_and_node_colors() {
        const WORLD: &str = r#"
param sky_tint: Vec4 = vec4(0.2, 0.4, 0.8, 0.65);

kernel demo.tint@1 {
    requires { field.write; }
    param sky: Vec4 = vec4(0.0, 0.0, 0.0, 1.0);
    @color
    param accent_rgba: Vec4 = vec4(1.0, 0.5, 0.25, 0.75);
    output result: Image;
    compute {
        return mix(sky, accent_rgba, accent_rgba.w);
    }
}

node main: demo.tint@1 {
    sky = sky_tint;
    domain = vec2(8, 8);
}
output result <- main.result;
"#;
        let warm = Warm::open("cpu", Limits::default()).expect("warm cpu");
        let store = make_memory_scene("/world/scene.esn", WORLD);
        let mut target =
            Session::open_in(store, Path::new("/world/scene.esn"), None, warm.runtime());
        let _ = target.sync();
        assert!(target.enable_working_buffer());

        let graph_ptr = target
            .shared_graph()
            .map_or(0usize, |g| Arc::as_ptr(&g) as usize);
        let mut meta = CachedGraphMeta::default();
        meta.rebuild(&target, graph_ptr);

        use crate::shell_fields::FieldVal;

        // Unannotated `sky_tint` projects raw Vec4 facts (`kind=5, widget=0, x/y/z/w`) —
        // zero Host-side name heuristics; Shells decide widget choice in `.ent`.
        let p_rows = build_params_rows(&target, &meta);
        assert_eq!(p_rows.len(), 1);
        assert_eq!(p_rows[0].get("kind"), Some(&FieldVal::Int(5)));
        assert_eq!(p_rows[0].get("widget"), Some(&FieldVal::Int(0)));
        assert_eq!(p_rows[0].get("w"), Some(&FieldVal::Float(0.65)));

        // Explicit `@color` annotation projects `widget = 3` alongside raw Vec4 lanes.
        let np_rows = build_node_params_rows(&target, &meta);
        assert_eq!(np_rows.len(), 2);
        assert_eq!(np_rows[1].get("kind"), Some(&FieldVal::Int(5)));
        assert_eq!(np_rows[1].get("widget"), Some(&FieldVal::Int(3)));
        assert_eq!(np_rows[1].get("w"), Some(&FieldVal::Float(0.75)));

        let mut play = Play::new(|| 0.0);
        let view = View {
            window: [8.0, 8.0],
            scale: 1.0,
            rate: 0.0,
            queued: 0,
        };
        let mut undo_stack = Vec::new();
        let mut redo_stack = Vec::new();
        let mut thumbs = false;
        let r1 = execute_protocol_line_with_history(
            &mut target,
            Some(&mut play),
            view,
            None,
            r#"{"id":1,"op":"param","name":"sky_tint","value":[0.9,0.3,0.1,0.5]}"#,
            &mut undo_stack,
            &mut redo_stack,
            &mut thumbs,
        );
        assert!(
            extract_reply_error(&r1).is_none(),
            "param Vec4 failed: {r1}"
        );
        let r2 = execute_protocol_line_with_history(
            &mut target,
            Some(&mut play),
            view,
            None,
            r#"{"id":2,"op":"compose","edits":[{"node":"main","member":"accent_rgba","text":"accent_rgba = vec4(0.10, 0.80, 0.95, 0.40);"}]}"#,
            &mut undo_stack,
            &mut redo_stack,
            &mut thumbs,
        );
        assert!(
            extract_reply_error(&r2).is_none(),
            "compose Vec4 failed: {r2}"
        );

        let p_after = build_params_rows(&target, &meta);
        assert_eq!(p_after[0].get("x"), Some(&FieldVal::Float(0.9)));
        assert_eq!(p_after[0].get("w"), Some(&FieldVal::Float(0.5)));

        let np_after = build_node_params_rows(&target, &meta);
        assert_eq!(np_after[1].get("z"), Some(&FieldVal::Float(0.95)));
        assert_eq!(np_after[1].get("w"), Some(&FieldVal::Float(0.4)));
    }

    #[test]
    fn proto_log_projects_newest_first_across_shell_agent_and_disk_origins() {
        use crate::shell_fields::FieldVal;
        let mut entries = VecDeque::new();
        assert_eq!(build_proto_log_rows(&entries).len(), 1);
        assert_eq!(
            build_proto_log_rows(&entries)[0].get("valid"),
            Some(&FieldVal::Bool(false))
        );

        let now = Instant::now();
        entries.push_back(ProtoLogEntry {
            seq: 1,
            origin: 0,
            op: "status".to_owned(),
            channel: "shell".to_owned(),
            ok: true,
            ms: 0.4,
            req: r#"{"id":1,"op":"status"}"#.to_owned(),
            rep: r#"{"id":1,"ok":true}"#.to_owned(),
            target_key: None,
            recorded_at: now,
        });
        entries.push_back(ProtoLogEntry {
            seq: 2,
            origin: 1,
            op: "compose".to_owned(),
            channel: "websocket 1".to_owned(),
            ok: false,
            ms: 3.2,
            req: r#"{"id":2,"op":"compose"}"#.to_owned(),
            rep: r#"{"id":2,"ok":false,"error":{"message":"bad syntax"}}"#.to_owned(),
            target_key: None,
            recorded_at: now,
        });
        entries.push_back(ProtoLogEntry {
            seq: 3,
            origin: 2,
            op: "publish".to_owned(),
            channel: "disk".to_owned(),
            ok: true,
            ms: 0.0,
            req: "shader.ent -> demo.main@1".to_owned(),
            rep: r#"{"ok":true,"gen":2}"#.to_owned(),
            target_key: None,
            recorded_at: now,
        });

        let rows = build_proto_log_rows(&entries);
        assert_eq!(rows.len(), 3);
        // Newest-first ordering: index 0 is seq 3 (disk), index 1 is seq 2 (agent), index 2 is seq 1 (shell).
        assert_eq!(rows[0].get("seq"), Some(&FieldVal::Int(3)));
        assert_eq!(rows[0].get("origin"), Some(&FieldVal::Int(2)));
        assert_eq!(
            rows[0].get("op"),
            Some(&FieldVal::Str("publish".to_owned()))
        );
        assert_eq!(rows[1].get("seq"), Some(&FieldVal::Int(2)));
        assert_eq!(rows[1].get("origin"), Some(&FieldVal::Int(1)));
        assert_eq!(rows[1].get("ok"), Some(&FieldVal::Bool(false)));
        assert_eq!(rows[2].get("seq"), Some(&FieldVal::Int(1)));
        assert_eq!(rows[2].get("origin"), Some(&FieldVal::Int(0)));
    }

    #[test]
    fn shell_coalesces_param_drag_logs_and_compose_drag_undo_snapshots() {
        use crate::shell_fields::FieldVal;
        let warm = Warm::open("cpu", Limits::default()).expect("open cpu warm");
        let target_store = make_memory_scene("/target/scene.esn", TARGET_SCENE);
        let mut target = Session::open_in(
            target_store,
            Path::new("/target/scene.esn"),
            None,
            warm.runtime(),
        );
        let _ = target.sync();

        let shell_store = make_memory_scene("/shell/scene.esn", SHELL_SCENE);
        let mut bridge =
            ShellBridge::open_on_warm(&warm, shell_store, Path::new("/shell/scene.esn"), None)
                .expect("open shell");

        // Record an external AI event, then 5 rapid Shell `param` drags on `gain`.
        bridge.record_protocol_event(
            1,
            "socket 1",
            "status",
            r#"{"id":1,"op":"status"}"#,
            r#"{"id":1,"ok":true}"#,
            0.2,
        );
        for k in 1..=5 {
            let req = format!(r#"{{"id":{k},"op":"param","name":"gain","value":0.{k}}}"#);
            bridge.record_protocol_event(0, "shell", "param", &req, r#"{"ok":true}"#, 0.1);
        }
        // All 5 `gain` drags coalesce into ONE entry, preserving the earlier AI event!
        assert_eq!(bridge.proto_log_len(), 2);
        let rows = build_proto_log_rows(&bridge.proto_log);
        assert_eq!(rows[0].get("origin"), Some(&FieldVal::Int(0)));
        assert_eq!(
            rows[0].get("req"),
            Some(&FieldVal::Str(
                r#"{"id":5,"op":"param","name":"gain","value":0.5}"#.to_owned()
            ))
        );
        assert_eq!(rows[1].get("origin"), Some(&FieldVal::Int(1)));

        // Rapid node-local `compose` drags on the same `(node, member)` push only 1 Undo snapshot.
        let mem = Arc::new(Memory::default());
        mem.put(
            Path::new("/drag/k.ent"),
            b"kernel drag.fill@1 { requires { field.write; } param gain: Float = 0.2; output result: Image; compute { return vec4(gain, 0.2, 0.3, 1.0); } }".to_vec(),
        );
        mem.put(
            Path::new("/drag/scene.esn"),
            b"use \"k.ent\";\nnode main: drag.fill@1 { domain = vec2(4, 4); gain = 0.2; }\noutput result <- main.result;\n".to_vec(),
        );
        let mut drag_target =
            Session::open_in(mem, Path::new("/drag/scene.esn"), None, warm.runtime());
        let _ = drag_target.sync();
        let mut undo_stack = Vec::new();
        let mut redo_stack = Vec::new();
        let mut thumbs = false;
        let mut drag_slot = None;
        let view = View {
            window: [64.0, 64.0],
            scale: 1.0,
            rate: 0.0,
            queued: 0,
        };
        drag_target.enable_working_buffer();
        for k in 1..=4 {
            let line = format!(
                r#"{{"id":{k},"op":"compose","edits":[{{"node":"main","member":"gain","text":"gain = 0.{k};"}}]}}"#
            );
            let rep = execute_protocol_line_with_state(
                &mut drag_target,
                None,
                view,
                None,
                &line,
                &mut undo_stack,
                &mut redo_stack,
                &mut thumbs,
                Some(&mut drag_slot),
            );
            assert!(extract_reply_error(&rep).is_none(), "compose failed: {rep}");
        }
        assert_eq!(
            undo_stack.len(),
            1,
            "continuous node-local drag should capture one pre-drag undo snapshot"
        );
    }

    #[test]
    fn gpu_protocol_output_prefers_ordered_backend_without_device_readback() {
        let Ok(warm) = Warm::open("gpu", Limits::default()) else {
            return;
        };
        const PROTO_SHELL: &str = r#"
input tpl: Rows<Int> = text "{\"id\":1,\"op\":\"status\"}";
node emit_cmd: kernel {
    requires { field.read; field.write; }
    input tpl: Rows<Int> <- tpl;
    output result: Rows<Int>;
    domain = 640;
    compute {
        let i = element();
        return if i < size(tpl) { at(tpl, i) } else { 0 };
    }
}
node pic: kernel {
    requires { field.write; }
    output result: Image;
    domain = vec2(64, 64);
    compute { return vec4(0.1, 0.2, 0.3, 1.0); }
}
output result <- pic.result;
output proto_cmd <- emit_cmd.result to protocol;
"#;
        let store = make_memory_scene("/proto_shell/scene.esn", PROTO_SHELL);
        let mut session = Session::open_in(
            store,
            Path::new("/proto_shell/scene.esn"),
            None,
            warm.runtime(),
        );
        let _ = session.sync();
        let report = session.evaluate(&Context::default()).expect("evaluate");
        let cmd_handle = session
            .presented(&report, "protocol")
            .expect("protocol output");
        assert!(
            session.runtime().host().data(cmd_handle).is_ok(),
            "640-element `to protocol` output should already live in Host RAM via prefer_host"
        );
        assert_eq!(
            session.protocol_request_of(&report).as_deref(),
            Some(r#"{"id":1,"op":"status"}"#)
        );
    }
}
