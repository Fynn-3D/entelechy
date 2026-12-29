//! Reusable bridge for mounting a self-hosted Shell scene (`S`) over any live
//! target world (`W`) sharing one [`Warm`] backend.
//!
//! Host stays minimal and product-agnostic: it exposes only general IO
//! primitives (`= stage` / `to stage`, `= protocol` / `to protocol`) and lazy
//! virtual `__world__/*.json` tables overlaid in memory via [`Kept`]. All UI,
//! layout, widgets, and editing workflows live inside `S`'s `.ent` Kernels and
//! `.esn` Graph.

use std::collections::{BTreeMap, HashMap};
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use entelechy_graph::{Binding, Report, Source};
use entelechy_kernel::{Context, Handle, Value};
use entelechy_session::{Kept, Session, ShellRoute, Store, Warm};
use entelechy_stage::{Play, View};
use serde_json::{Value as Json, json};

/// How often `ShellBridge` polls disk for Shell `.ent`/`.esn` hot-reloads and
/// refreshes live telemetry (`status.json` / `timings.json`).
const SHELL_POLL_INTERVAL: Duration = Duration::from_millis(250);

/// Standard virtual table filenames projected under `<shell_dir>/__world__/`.
const VIRTUAL_TABLES: [&str; 7] = [
    "status.json",
    "params.json",
    "nodes.json",
    "edges.json",
    "timings.json",
    "ports.json",
    "kernels.json",
];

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
    last_graph_ptr: usize,
    last_param_sig: u64,
    last_paused: Option<bool>,
    last_failing: Option<String>,
    last_proto_error: Option<String>,
    last_status_tick: Option<Instant>,
    last_sync: Instant,
    last_error: Option<String>,
    dirty_tables: bool,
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
            last_graph_ptr: 0,
            last_param_sig: 0,
            last_paused: None,
            last_failing: None,
            last_proto_error: None,
            last_status_tick: None,
            last_sync: Instant::now(),
            last_error: None,
            dirty_tables: false,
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
        self.last_graph_ptr = 0;
        self.last_param_sig = 0;
        self.last_paused = None;
        self.last_failing = None;
        self.last_proto_error = None;
        self.last_status_tick = None;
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

        // 1. Project target world metadata into virtual `__world__/*.json` tables
        //    inside the Shell's in-memory `Kept` overlay (no-op when unchanged).
        self.project_target(target, &meta);

        // 2. Sync Shell when virtual tables updated or periodic disk watch fires.
        let now = Instant::now();
        let disk_due = now.duration_since(self.last_sync) >= SHELL_POLL_INTERVAL;
        if self.dirty_tables || disk_due {
            let _ = self.session.sync_on_frame();
            self.dirty_tables = false;
            self.last_sync = now;
        }

        // 3. Feed target world's picture zero-copy into `= stage` (when available).
        if let Some(picture) = target_picture
            && let Err(why) = self.session.feed_stage_image(target, picture)
        {
            return self.fallback(format!("shell stage feed: {why}"));
        }

        // 4. Evaluate Shell scene with full window dimensions and human input.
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
                    let reply = execute_protocol_line(
                        target,
                        target_play.as_deref_mut(),
                        target_view,
                        target_picture,
                        line,
                    );
                    last_reply = reply;
                    mutated = true;
                }
                if !last_reply.is_empty() {
                    self.last_proto_error = extract_reply_error(&last_reply);
                    let _ = self.session.feed_protocol_reply(&last_reply);
                }
                if mutated {
                    // Refresh `__world__/*.json` promptly on the next step.
                    self.last_param_sig = 0;
                    self.last_status_tick = None;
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

    fn seed_initial_virtual_tables(&mut self) {
        let initial: [(&str, Json); 7] = [
            ("status.json", json!([empty_status_row()])),
            ("params.json", json!([sentinel_param_row()])),
            ("nodes.json", json!([sentinel_node_row()])),
            ("edges.json", json!([sentinel_edge_row()])),
            ("timings.json", json!([sentinel_timing_row()])),
            ("ports.json", json!([sentinel_port_row()])),
            ("kernels.json", json!([sentinel_kernel_row()])),
        ];
        for (file, value) in initial {
            let path = self.virtual_dir.join(file);
            if let Ok(bytes) = serde_json::to_vec(&value) {
                self.write_virtual(&path, bytes);
            }
        }
    }

    fn write_virtual(&mut self, path: &Path, bytes: Vec<u8>) {
        if self.last_written.get(path).map(Vec::as_slice) == Some(bytes.as_slice()) {
            return;
        }
        if self.overlay.write(path, &bytes).is_ok() {
            self.last_written.insert(path.to_path_buf(), bytes);
            self.dirty_tables = true;
        }
    }

    fn project_target(&mut self, target: &Session, meta: &TargetMeta) {
        let assets = self.session.virtual_world_assets();
        let targets: Vec<(String, PathBuf)> = if assets.is_empty() {
            VIRTUAL_TABLES
                .iter()
                .map(|name| ((*name).to_owned(), self.virtual_dir.join(name)))
                .collect()
        } else {
            assets
        };

        let graph_ptr = target
            .shared_graph()
            .map_or(0usize, |g| Arc::as_ptr(&g) as usize);
        let param_sig = params_signature(target);
        let failing = target
            .failing()
            .map(str::to_owned)
            .or_else(|| target.why_no_scene());
        let now = Instant::now();
        let graph_changed = graph_ptr != self.last_graph_ptr;
        let param_changed = graph_changed || param_sig != self.last_param_sig;
        let state_changed = graph_changed
            || param_changed
            || self.last_paused != Some(meta.paused)
            || self.last_failing != failing;
        let tick_due = self
            .last_status_tick
            .is_none_or(|t| now.duration_since(t) >= SHELL_POLL_INTERVAL);

        if !state_changed && !tick_due {
            return;
        }

        for (file, path) in targets {
            match file.as_str() {
                "status.json" if state_changed || tick_due => {
                    if let Ok(bytes) = serde_json::to_vec(&build_status_json(
                        target,
                        meta,
                        self.last_proto_error.as_deref(),
                    )) {
                        self.write_virtual(&path, bytes);
                    }
                }
                "params.json" if param_changed => {
                    if let Ok(bytes) = serde_json::to_vec(&build_params_json(target)) {
                        self.write_virtual(&path, bytes);
                    }
                }
                "nodes.json" if graph_changed || tick_due => {
                    if let Ok(bytes) = serde_json::to_vec(&build_nodes_json(target)) {
                        self.write_virtual(&path, bytes);
                    }
                }
                "edges.json" if graph_changed => {
                    if let Ok(bytes) = serde_json::to_vec(&build_edges_json(target)) {
                        self.write_virtual(&path, bytes);
                    }
                }
                "timings.json" if graph_changed || tick_due => {
                    if let Ok(bytes) = serde_json::to_vec(&build_timings_json(target)) {
                        self.write_virtual(&path, bytes);
                    }
                }
                "ports.json" if graph_changed => {
                    if let Ok(bytes) = serde_json::to_vec(&build_ports_json(target)) {
                        self.write_virtual(&path, bytes);
                    }
                }
                "kernels.json" if graph_changed => {
                    if let Ok(bytes) = serde_json::to_vec(&build_kernels_json(target)) {
                        self.write_virtual(&path, bytes);
                    }
                }
                _ => {}
            }
        }

        self.last_graph_ptr = graph_ptr;
        self.last_param_sig = param_sig;
        self.last_paused = Some(meta.paused);
        self.last_failing = failing;
        if state_changed || tick_due {
            self.last_status_tick = Some(now);
        }
    }
}

/// Executes one Creation Protocol JSON line emitted by a Shell against `target`,
/// handling live window `pause` requests when `Play` is present.
fn execute_protocol_line(
    target: &mut Session,
    target_play: Option<&mut Play>,
    target_view: View,
    target_picture: Option<Handle>,
    line: &str,
) -> String {
    if let Some(play) = target_play {
        if let Ok((id, req)) = crate::parse_request(line)
            && req.get("op").and_then(Json::as_str) == Some("pause")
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
        let (reply, _) =
            crate::respond_line_with_play(target, play, target_view, target_picture, line);
        play.wake();
        return reply;
    }
    let (reply, _) = crate::respond_line(target, line);
    reply
}

fn params_signature(target: &Session) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    let overrides = target.params();
    overrides.len().hash(&mut h);
    for (name, val) in overrides {
        name.hash(&mut h);
        val.to_string().hash(&mut h);
    }
    if let Some(graph) = target.graph() {
        graph.params.len().hash(&mut h);
        for p in &graph.params {
            p.name.hash(&mut h);
            p.default.to_string().hash(&mut h);
        }
    }
    h.finish()
}

fn extract_reply_error(reply: &str) -> Option<String> {
    let val: Json = serde_json::from_str(reply).ok()?;
    let msg = val.get("error")?.get("message")?.as_str()?;
    Some(msg.to_owned())
}

fn empty_status_row() -> Json {
    json!({
        "loaded": false,
        "editable": false,
        "paused": false,
        "frame": 0,
        "fps": 0.0,
        "frame_ms": 0.0,
        "node_count": 0,
        "edge_count": 0,
        "param_count": 0,
        "port_count": 0,
        "kernel_count": 0,
        "world_w": 0,
        "world_h": 0,
        "scene": "",
        "backend": "",
        "status": "",
    })
}

fn build_status_json(target: &Session, meta: &TargetMeta, proto_error: Option<&str>) -> Json {
    let graph = target.graph();
    let node_count = graph.map_or(0, |g| g.nodes.len()) as i32;
    let param_count = graph.map_or(0, |g| g.params.len()) as i32;
    let edge_count = graph.map_or(0, count_edges) as i32;
    let port_count = count_ports(target) as i32;
    let kernel_count = count_kernels(target) as i32;
    let scene_name = graph
        .map(|g| g.name.clone())
        .unwrap_or_else(|| target.scene_display_uri());
    let status_text = if let Some(err) = proto_error {
        err.to_owned()
    } else if !meta.status_line.is_empty() {
        meta.status_line.clone()
    } else if let Some(err) = target
        .failing()
        .map(str::to_owned)
        .or_else(|| target.why_no_scene())
    {
        err
    } else {
        "ok".to_owned()
    };
    let (_, frame) = target.position();
    json!([{
        "loaded": graph.is_some(),
        "editable": !target.is_bundled(),
        "paused": meta.paused,
        "frame": (frame.min(i32::MAX as u64)) as i32,
        "fps": finite_f32(meta.fps),
        "frame_ms": finite_f32(meta.frame_ms),
        "node_count": node_count,
        "edge_count": edge_count,
        "param_count": param_count,
        "port_count": port_count,
        "kernel_count": kernel_count,
        "world_w": meta.world_size.0 as i32,
        "world_h": meta.world_size.1 as i32,
        "scene": scene_name,
        "backend": target.runtime().backend_name(),
        "status": status_text,
    }])
}

fn sentinel_param_row() -> Json {
    json!({
        "index": -1,
        "valid": false,
        "name": "",
        "kind": 0,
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

fn build_params_json(target: &Session) -> Json {
    let Some(graph) = target.graph() else {
        return json!([sentinel_param_row()]);
    };
    if graph.params.is_empty() {
        return json!([sentinel_param_row()]);
    }
    let overrides = target.params();
    let rows: Vec<Json> = graph
        .params
        .iter()
        .enumerate()
        .map(|(index, decl)| {
            let overridden = overrides.contains_key(&decl.name);
            let current = overrides.get(&decl.name).unwrap_or(&decl.default);
            let (kind, value, lanes) = unpack_value(current);
            let (_, def_val, def_lanes) = unpack_value(&decl.default);
            let (min, max, step) = infer_range(kind, def_val, value, lanes, def_lanes);
            json!({
                "index": index as i32,
                "valid": true,
                "name": decl.name,
                "kind": kind,
                "value": finite_f32(value),
                "x": finite_f32(lanes[0]),
                "y": finite_f32(lanes[1]),
                "z": finite_f32(lanes[2]),
                "w": finite_f32(lanes[3]),
                "min": finite_f32(min),
                "max": finite_f32(max),
                "step": finite_f32(step),
                "overridden": overridden,
            })
        })
        .collect();
    Json::Array(rows)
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

fn sentinel_node_row() -> Json {
    json!({
        "index": -1,
        "valid": false,
        "id": "",
        "kernel": "",
        "inputs": 0,
        "outputs": 0,
        "is_stateful": false,
        "is_output": false,
        "ms": 0.0,
    })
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

fn build_nodes_json(target: &Session) -> Json {
    let Some(graph) = target.graph() else {
        return json!([sentinel_node_row()]);
    };
    if graph.nodes.is_empty() {
        return json!([sentinel_node_row()]);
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
    let rows: Vec<Json> = graph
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
            let outputs = target
                .runtime()
                .kernel(&node.kernel)
                .map_or(1, |kv| kv.manifest().outputs.len());
            let is_stateful = node
                .inputs
                .values()
                .any(|binding| matches!(binding, Binding::Previous { .. }));
            let ms = timings.get(&id).copied().unwrap_or(0.0);
            json!({
                "index": index as i32,
                "valid": true,
                "id": id,
                "kernel": kernel,
                "inputs": node.inputs.len() as i32,
                "outputs": outputs as i32,
                "is_stateful": is_stateful,
                "is_output": output_nodes.contains(node.id.0.as_str()),
                "ms": finite_f32(ms),
            })
        })
        .collect();
    Json::Array(rows)
}

fn sentinel_edge_row() -> Json {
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

fn build_edges_json(target: &Session) -> Json {
    let Some(graph) = target.graph() else {
        return json!([sentinel_edge_row()]);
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
                rows.push(json!({
                    "index": edge_index,
                    "valid": true,
                    "from": from_idx,
                    "to": to_idx as i32,
                    "previous": previous,
                    "from_port": from_port,
                    "to_port": to_port,
                }));
            }
        }
    }
    if rows.is_empty() {
        return json!([sentinel_edge_row()]);
    }
    Json::Array(rows)
}

fn sentinel_timing_row() -> Json {
    json!({
        "index": -1,
        "valid": false,
        "node_index": -1,
        "id": "",
        "ms": 0.0,
        "pct": 0.0,
    })
}

fn build_timings_json(target: &Session) -> Json {
    let Some(graph) = target.graph() else {
        return json!([sentinel_timing_row()]);
    };
    let timings = node_timings_map(target);
    if timings.is_empty() {
        return json!([sentinel_timing_row()]);
    }
    let mut entries: Vec<(i32, String, f32)> = graph
        .nodes
        .iter()
        .enumerate()
        .filter_map(|(i, n)| {
            let id = n.id.to_string();
            let ms = *timings.get(&id)?;
            Some((i as i32, id, ms))
        })
        .collect();
    if entries.is_empty() {
        return json!([sentinel_timing_row()]);
    }
    let total: f32 = entries.iter().map(|(_, _, ms)| *ms).sum();
    entries.sort_by(|a, b| b.2.total_cmp(&a.2));
    let rows: Vec<Json> = entries
        .into_iter()
        .enumerate()
        .map(|(index, (node_index, id, ms))| {
            let pct = if total > 1e-6 {
                (ms / total) * 100.0
            } else {
                0.0
            };
            json!({
                "index": index as i32,
                "valid": true,
                "node_index": node_index,
                "id": id,
                "ms": finite_f32(ms),
                "pct": finite_f32(pct),
            })
        })
        .collect();
    Json::Array(rows)
}

fn sentinel_port_row() -> Json {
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

fn count_ports(target: &Session) -> usize {
    let Some(graph) = target.graph() else {
        return 0;
    };
    graph
        .nodes
        .iter()
        .map(|node| {
            if let Some(kv) = target.runtime().kernel(&node.kernel) {
                kv.manifest().inputs.len() + kv.manifest().outputs.len()
            } else {
                node.inputs.len() + 1
            }
        })
        .sum()
}

fn build_ports_json(target: &Session) -> Json {
    let Some(graph) = target.graph() else {
        return json!([sentinel_port_row()]);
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
                rows.push(json!({
                    "index": idx,
                    "valid": true,
                    "node": node_idx as i32,
                    "slot": slot as i32,
                    "is_output": false,
                    "previous": previous,
                    "wired_from": wired_from,
                    "name": port.name,
                    "type_name": entelechy_ir::port_type_name(&port.ty, structs),
                }));
            }
            for (slot, port) in kv.manifest().outputs.iter().enumerate() {
                let idx = rows.len() as i32;
                rows.push(json!({
                    "index": idx,
                    "valid": true,
                    "node": node_idx as i32,
                    "slot": slot as i32,
                    "is_output": true,
                    "previous": false,
                    "wired_from": -1,
                    "name": port.name,
                    "type_name": entelechy_ir::port_type_name(&port.ty, structs),
                }));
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
                rows.push(json!({
                    "index": idx,
                    "valid": true,
                    "node": node_idx as i32,
                    "slot": slot as i32,
                    "is_output": false,
                    "previous": previous,
                    "wired_from": wired_from,
                    "name": name,
                    "type_name": "Field",
                }));
            }
            let idx = rows.len() as i32;
            rows.push(json!({
                "index": idx,
                "valid": true,
                "node": node_idx as i32,
                "slot": 0,
                "is_output": true,
                "previous": false,
                "wired_from": -1,
                "name": "result",
                "type_name": "Field",
            }));
        }
    }
    if rows.is_empty() {
        return json!([sentinel_port_row()]);
    }
    Json::Array(rows)
}

fn sentinel_kernel_row() -> Json {
    json!({
        "index": -1,
        "valid": false,
        "id": "",
        "inputs": 0,
        "outputs": 0,
        "out_is_image": false,
        "in0": "",
        "in0_type": "",
        "in1": "",
        "in1_type": "",
        "in2": "",
        "in2_type": "",
        "out0": "",
        "out0_type": "",
    })
}

fn count_kernels(target: &Session) -> usize {
    target
        .runtime()
        .kernels()
        .filter(|v| v.native().is_none())
        .count()
}

fn build_kernels_json(target: &Session) -> Json {
    let mut entries: Vec<_> = target
        .runtime()
        .kernels()
        .filter(|v| v.native().is_none())
        .collect();
    entries.sort_by(|a, b| {
        a.manifest()
            .id
            .to_string()
            .cmp(&b.manifest().id.to_string())
    });
    entries.dedup_by(|a, b| a.manifest().id == b.manifest().id);
    if entries.is_empty() {
        return json!([sentinel_kernel_row()]);
    }
    let rows: Vec<Json> = entries
        .into_iter()
        .enumerate()
        .map(|(index, kv)| {
            let m = kv.manifest();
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
            let (out0, out0_type) = match m.outputs.as_slice() {
                [p, ..] => (p.name.clone(), entelechy_ir::port_type_name(&p.ty, structs)),
                [] => (String::new(), String::new()),
            };
            let out_is_image = out0_type == "Image";
            json!({
                "index": index as i32,
                "valid": true,
                "id": m.id.to_string(),
                "inputs": m.inputs.len() as i32,
                "outputs": m.outputs.len() as i32,
                "out_is_image": out_is_image,
                "in0": in0,
                "in0_type": in0_type,
                "in1": in1,
                "in1_type": in1_type,
                "in2": in2,
                "in2_type": in2_type,
                "out0": out0,
                "out0_type": out0_type,
            })
        })
        .collect();
    Json::Array(rows)
}

fn finite_f32(v: f32) -> f32 {
    if v.is_finite() { v } else { 0.0 }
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
}
