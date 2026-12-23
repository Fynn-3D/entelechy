//! Thin C ABI / WebAssembly adapter around the unified
//! [`entelechy_studio::host::StudioHost`] shared verbatim with Native Rust
//! `entelechy-player`.
//!
//! Contains zero duplicated UI rendering, overlay hashing, dirty-row diffing,
//! shortcut routing, or `:inspector` dispatch logic — every behavior comes from
//! the single `entelechy-studio` implementation.

use std::ffi::{CStr, CString, c_char, c_int};
use std::path::Path;
use std::sync::Arc;

#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
use entelechy_gpu::present::{Overlay, Reticle};
use entelechy_session::play::{Placement, View, hud};
use entelechy_session::pq::{PqKeyPair, SuiteId};
use entelechy_studio::cmd::CommandOutcome;
use entelechy_studio::host::{
    EMPTY_STAGE, StudioHost as SharedStudioHost, StudioKeyResult, active_universe_name,
    cursor_to_css,
};
use entelechy_studio::inspector::{ConsoleLineKind, InspectorAction, InspectorTab, ProtocolStatus};

use crate::{EMPTY, EntelechyFiles, EntelechySession, Held, c_string, clock, enter, guarded, text};

const EMPTY_STAGE_CS: &CStr = match CStr::from_bytes_until_nul(
    concat!(
        "node void: kernel {\n",
        "    requires { field.write; }\n",
        "    output result: Image;\n",
        "    domain = vec2(1, 1);\n",
        "    compute { return vec4(0.0, 0.0, 0.0, 1.0); }\n",
        "}\n",
        "output result <- void.result;\n\0"
    )
    .as_bytes(),
) {
    Ok(s) => s,
    Err(_) => unreachable!(),
};

/// FFI holder pairing the unified [`SharedStudioHost`] with C-string scratch
/// buffers for cursor/clipboard/layout/host-action queries and in-browser PQ
/// capsule packing.
pub(crate) struct StudioHost {
    pub(crate) host: SharedStudioHost,
    cursor_css: CString,
    pending_copy: CString,
    layout_buf: CString,
    pending_action: CString,
    action_buf: CString,
    pending_download: Vec<u8>,
    download_buf: Vec<u8>,
    ephemeral_kp: Option<PqKeyPair>,
    bridge_addr: Option<String>,
}

impl Default for StudioHost {
    fn default() -> Self {
        Self {
            host: SharedStudioHost::new(false),
            cursor_css: c_string("default"),
            pending_copy: CString::default(),
            layout_buf: CString::default(),
            pending_action: CString::default(),
            action_buf: CString::default(),
            pending_download: Vec::new(),
            download_buf: Vec::new(),
            ephemeral_kp: None,
            bridge_addr: None,
        }
    }
}

/// Extracts a top-level JSON string field (`"key": "value"`) without external crates.
fn json_str_field<'a>(line: &'a str, key: &str) -> Option<&'a str> {
    let needle = format!("\"{key}\"");
    let idx = line.find(&needle)?;
    let rest = line[idx + needle.len()..].trim_start();
    let rest = rest.strip_prefix(':')?.trim_start();
    let rest = rest.strip_prefix('"')?;
    let mut escaped = false;
    for (i, ch) in rest.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        if ch == '\\' {
            escaped = true;
            continue;
        }
        if ch == '"' {
            return Some(&rest[..i]);
        }
    }
    None
}

/// Mixes runtime/browser entropy into a 48-byte seed for an ephemeral ML-DSA-65
/// signing keypair used when packing capsules in browser (`:capsule out.entc auto`).
fn ephemeral_pq_keypair(session: &entelechy_session::Session) -> PqKeyPair {
    let mut material = Vec::with_capacity(96);
    material.extend_from_slice(&clock().to_bits().to_le_bytes());
    material
        .extend_from_slice(&(session.graph().map_or(0, |g| g.nodes.len()) as u64).to_le_bytes());
    if let Some(parent) = session.forked_from() {
        material.extend_from_slice(&parent);
    }
    let stack_addr = (&material as *const Vec<u8>) as usize as u64;
    material.extend_from_slice(&stack_addr.to_le_bytes());
    #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
    {
        material.extend_from_slice(&js_sys::Math::random().to_bits().to_le_bytes());
        material.extend_from_slice(&js_sys::Math::random().to_bits().to_le_bytes());
    }
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        material.extend_from_slice(&nanos.to_le_bytes());
    }
    let h1 = entelechy_session::pq::sha256(&material);
    material.extend_from_slice(&h1);
    let h2 = entelechy_session::pq::sha256(&material);
    let mut seed = [0u8; 48];
    seed[..32].copy_from_slice(&h1);
    seed[32..48].copy_from_slice(&h2[..16]);
    PqKeyPair::from_seed(SuiteId::MlDsa65, &seed)
}

impl StudioHost {
    pub(crate) fn mark_inspector_uploaded(&mut self) {
        self.host.mark_inspector_uploaded();
    }

    pub(crate) fn record_frame_ms(&mut self, elapsed_ms: f32) {
        self.host.record_frame_ms(elapsed_ms, clock());
    }
}

#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
pub(crate) fn build_overlay<'a>(
    studio: &'a StudioHost,
    play: &'a entelechy_session::play::Play,
) -> Option<Overlay<'a>> {
    let reticle = play.active_reticle().map(|m| Reticle {
        x: m.x,
        y: m.y,
        radius: m.radius,
        alpha: m.alpha,
    });
    match (studio.host.resolve_overlay(play, play.replaying()), reticle) {
        (Some(ov), reticle) => Some(Overlay {
            pixels: ov.pixels,
            width: ov.width,
            height: ov.height,
            centered: ov.centered,
            origin: ov.origin,
            keyed: ov.keyed,
            reticle,
            revision: ov.revision,
            dirty_rows: ov.dirty_rows,
        }),
        (None, Some(reticle)) => Some(Overlay {
            pixels: &[],
            width: 0,
            height: 0,
            centered: false,
            origin: None,
            keyed: false,
            reticle: Some(reticle),
            revision: None,
            dirty_rows: None,
        }),
        (None, None) => None,
    }
}

impl Held {
    #[inline]
    pub(crate) fn studio_active(&self) -> bool {
        self.studio.host.is_active(self.play.replaying())
    }

    pub(crate) fn studio_scene_viewport(&self, win_w: u32, win_h: u32, scale_px: u32) -> Placement {
        self.studio
            .host
            .scene_viewport(self.play.replaying(), win_w, win_h, scale_px)
    }

    pub(crate) fn studio_scene_view(&self, raw_view: View) -> View {
        self.studio.host.effective_scene_view(
            raw_view,
            self.play.replaying(),
            self.play.replaying(),
        )
    }

    pub(crate) fn studio_wants_ui_redraw(&self) -> bool {
        self.studio
            .host
            .wants_ui_redraw(self.play.replaying(), self.play.paused())
    }

    pub(crate) fn studio_sync_cursor(&mut self) {
        let css = if self.studio_active() {
            self.studio.host.sync_cursor_hint();
            cursor_to_css(self.studio.host.cursor(), self.play.pen_active())
        } else {
            "default"
        };
        if self.studio.cursor_css.to_str().ok() != Some(css) {
            self.studio.cursor_css = c_string(css);
        }
    }

    pub(crate) fn studio_prepare_frame(&mut self, raw_view: View) -> (bool, bool) {
        let suppressed = self.play.replaying();
        if !self.studio.host.is_active(suppressed) {
            self.studio.host.clear_pen_overlay();
            return (false, false);
        }
        let win_w = raw_view.window[0].round().max(1.0) as u32;
        let win_h = raw_view.window[1].round().max(1.0) as u32;
        let scale_px = raw_view.scale.round().max(1.0) as u32;
        let now = clock();

        let cmd_changed =
            self.studio
                .host
                .refresh_cmd_overlay(&self.session, suppressed, win_w, win_h, scale_px);
        let insp_rev_before = self.studio.host.inspector_overlay_rev();
        let backend_name = self.session.runtime().backend_name();
        let backend_label = if backend_name == "gpu" && !self.session.runtime().has_compute_device()
        {
            "webgl2"
        } else if cfg!(all(target_arch = "wasm32", target_os = "unknown")) && backend_name == "gpu"
        {
            "webgpu"
        } else {
            backend_name
        };
        let protocol_status = ProtocolStatus {
            serving: self.studio.bridge_addr.is_some(),
            listen_addr: self.studio.bridge_addr.clone(),
            ..ProtocolStatus::default()
        };
        self.studio.host.refresh_inspector_overlay(
            &mut self.session,
            &mut self.play,
            protocol_status,
            backend_label,
            suppressed,
            win_w,
            win_h,
            scale_px,
            now,
        );
        let insp_changed = self.studio.host.inspector_overlay_rev() != insp_rev_before;
        let vp = self.studio_scene_viewport(win_w, win_h, scale_px);
        let place = self.play.placement();
        let pen_place = if place.width > 0 && place.height > 0 {
            place
        } else {
            vp
        };
        let out_sz = self.play.output_size();
        self.studio.host.refresh_pen_overlay(
            &self.session,
            &self.play,
            suppressed,
            win_w,
            win_h,
            scale_px,
            pen_place,
            out_sz,
        );
        self.studio_sync_cursor();

        // Decoupled UI-priority presentation ONLY when the 3D scene genuinely
        // exceeds 60 Hz (`frame_ms > 16.5 ms`), respecting WebAudio cushion so
        // fast GPUs stay locked at 60 FPS with zero hover/drag jitter.
        let since_eval = self
            .studio
            .host
            .last_eval_s()
            .map_or(f64::INFINITY, |t| now - t);
        let audio_active = raw_view.rate > 0.0;
        let audio_cushioned = !audio_active || raw_view.queued >= (raw_view.rate * 0.055) as u32;
        let max_occluded = !audio_active
            && self.studio.host.inspector.is_maximized()
            && matches!(
                self.studio.host.inspector.active_tab(),
                InspectorTab::Graph | InspectorTab::Capsule
            )
            && since_eval < 0.25;
        let slow_gpu = self.studio.host.frame_ms().is_some_and(|ms| ms > 16.5);
        let gesture_window = if audio_active { 0.032 } else { 0.075 };
        let gesture_ui_priority = slow_gpu
            && audio_cushioned
            && (insp_changed || cmd_changed)
            && self.studio.host.inspector.is_ui_gesture_active()
            && since_eval < gesture_window;
        let ui_only = self.shown.is_some() && (max_occluded || gesture_ui_priority);
        (insp_changed || cmd_changed, ui_only)
    }

    pub(crate) fn studio_stamp_cpu_pixels(&self, pixels: &mut [u32], width: u32, height: u32) {
        self.studio
            .host
            .stamp_cpu_pixels(&self.play, self.play.replaying(), pixels, width, height);
    }

    pub(crate) fn studio_handle_pointer(&mut self, x: f32, y: f32) -> bool {
        let rev_before = self.studio.host.inspector.revision();
        let Some(action) = self.studio.host.handle_pointer(
            x,
            y,
            self.play.replaying(),
            &mut self.session,
            &mut self.play,
        ) else {
            return false;
        };
        self.studio_sync_cursor();
        if action == InspectorAction::Consumed
            && self.studio.host.inspector.revision() == rev_before
        {
            return true;
        }
        self.studio_handle_action(action)
    }

    pub(crate) fn studio_handle_button(&mut self, which: u8, down: bool) -> bool {
        let win_w = self.last_view.0.round().max(1.0) as u32;
        let win_h = self.last_view.1.round().max(1.0) as u32;
        let spx = self.last_view.2.round().max(1.0) as u32;
        let proto = ProtocolStatus::default();
        let Some(action) = self.studio.host.handle_button(
            which,
            down,
            self.play.replaying(),
            win_w,
            win_h,
            spx,
            &proto,
            &mut self.session,
            &mut self.play,
        ) else {
            return false;
        };
        self.studio_sync_cursor();
        self.studio_handle_action(action)
    }

    pub(crate) fn studio_handle_wheel(&mut self, y: f32) -> bool {
        let Some(action) =
            self.studio
                .host
                .handle_wheel(y, self.play.replaying(), &mut self.session, &self.play)
        else {
            return false;
        };
        self.studio_handle_action(action)
    }

    pub(crate) fn studio_on_release(&mut self) {
        self.studio.host.on_release(&mut self.play);
        self.studio_sync_cursor();
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn studio_handle_key_ext(
        &mut self,
        name: &str,
        typed: Option<&str>,
        down: bool,
        repeat: bool,
        shift: bool,
        ctrl: bool,
        alt: bool,
        meta: bool,
        paste: Option<String>,
    ) -> bool {
        let result = self.studio.host.handle_key_ext(
            name,
            typed,
            down,
            repeat,
            shift,
            ctrl,
            alt,
            meta,
            paste,
            self.play.replaying(),
            &mut self.session,
            &mut self.play,
        );
        self.studio_sync_cursor();
        match result {
            StudioKeyResult::PassThrough => false,
            StudioKeyResult::Consumed | StudioKeyResult::MountedChanged(_) => true,
            StudioKeyResult::CommandOutcome {
                outcome,
                from_console,
            } => {
                self.studio_execute_command_outcome(outcome, from_console);
                true
            }
            StudioKeyResult::InspectorAction(action) => {
                let _ = self.studio_handle_action(action);
                true
            }
        }
    }

    pub(crate) fn studio_handle_typed_ime(&mut self, typed: &str) -> bool {
        self.studio
            .host
            .handle_typed_ime(typed, self.play.replaying(), &mut self.play)
    }

    fn studio_handle_action(&mut self, action: InspectorAction) -> bool {
        match action {
            InspectorAction::PassThrough => false,
            InspectorAction::Consumed => {
                self.play.wake();
                true
            }
            InspectorAction::SelectPreviewNode(node_opt) => {
                let target = node_opt.and_then(|id| {
                    self.session
                        .graph()
                        .and_then(|g| g.nodes.iter().find(|n| n.id.to_string() == id))
                        .map(|n| n.id.clone())
                });
                self.play.set_preview_node(&mut self.session, target);
                self.play.wake();
                true
            }
            InspectorAction::CopyAttachCommand(cmd) => {
                self.studio.pending_copy = c_string(&cmd);
                self.studio
                    .host
                    .cmd
                    .show_toast(format!("copied: {cmd}"), false);
                self.play.wake();
                true
            }
            InspectorAction::CopyText(text) => {
                self.studio.pending_copy = c_string(&text);
                self.studio
                    .host
                    .cmd
                    .show_toast("copied to clipboard", false);
                self.play.wake();
                true
            }
            InspectorAction::ParamChanged { .. } => {
                self.play.wake();
                true
            }
            InspectorAction::ParamsReset(count) => {
                self.studio
                    .host
                    .cmd
                    .show_toast(format!("reset {count} param(s)"), false);
                self.play.wake();
                true
            }
            InspectorAction::CancelAgent => {
                let active_u = active_universe_name(&self.session);
                let cancelled = self
                    .play
                    .cancel_active_mentions_in_universe(None, active_u.as_deref());
                self.studio
                    .host
                    .inspector
                    .sync_mentions(self.play.attention().mentions());
                let msg = if cancelled.is_empty() {
                    "no active @agent task to stop".to_owned()
                } else {
                    format!("stopped {} task(s)", cancelled.len())
                };
                self.studio.host.cmd.show_toast(msg, false);
                self.play.wake();
                true
            }
            InspectorAction::ForkCapsule => {
                self.studio_execute_command_outcome(CommandOutcome::ForkCapsule(None), false);
                true
            }
            InspectorAction::StartServe(addr) => {
                self.studio_execute_command_outcome(CommandOutcome::StartServe(addr), false);
                true
            }
            InspectorAction::SubmitCommand(line) => {
                let outcome = self.studio.host.submit_console_command(
                    &line,
                    &mut self.session,
                    &mut self.play,
                );
                self.studio_execute_command_outcome(outcome, true);
                true
            }
        }
    }

    fn studio_execute_command_outcome(&mut self, outcome: CommandOutcome, from_console: bool) {
        match outcome {
            CommandOutcome::Handled => {
                self.stage_badge_tick = None;
                if self.session.graph().is_some_and(|g| {
                    g.nodes.len() > 1 || g.nodes.first().is_some_and(|n| n.id.0.as_str() != "void")
                }) {
                    self.play.set_stage_card(None);
                }
                self.blank_stage_sig = None;
                self.play.wake();
            }
            CommandOutcome::Inspector(arg) => {
                self.studio.host.apply_inspector_command(arg);
                self.play.wake();
            }
            CommandOutcome::ProtocolJson(line) => {
                let started = clock();
                let before = self
                    .session
                    .act_for(entelechy_session::Origin::Protocol("studio_cmd".into()));
                let (lw, lh, lscale) = self.last_view;
                let view = View {
                    window: [lw, lh],
                    scale: lscale,
                    rate: 0.0,
                    queued: self.queued,
                };
                let displayed = self.shown.map(|(pic, _)| pic);
                let (response, _quit) = entelechy_protocol::respond_line_with_play(
                    &mut self.session,
                    &mut self.play,
                    view,
                    displayed,
                    &line,
                );
                self.session.act_for(before);
                let ms = ((clock() - started) * 1000.0) as f32;
                let ok = !response.contains("\"error\"");
                if ok
                    && matches!(
                        json_str_field(&line, "op"),
                        Some("compose" | "publish" | "universe")
                    )
                {
                    self.play.set_stage_card(None);
                    self.blank_stage_sig = None;
                }
                let summary: String = if response.chars().count() > 140 {
                    let prefix: String = response.chars().take(137).collect();
                    format!("{prefix}...")
                } else {
                    response
                };
                self.studio
                    .host
                    .inspector
                    .push_protocol_event("json", "cmd", "", ok, &summary, ms);
                if from_console {
                    self.studio.host.inspector.push_console_line(
                        if ok {
                            ConsoleLineKind::Ok
                        } else {
                            ConsoleLineKind::Err
                        },
                        &summary,
                    );
                } else {
                    self.studio.host.cmd.show_toast(summary, !ok);
                }
                self.play.wake();
            }
            CommandOutcome::AgentMention(mention) => {
                let active_u = active_universe_name(&self.session);
                let stroke_ids = if !mention.explicit_strokes.is_empty() {
                    mention.explicit_strokes
                } else {
                    self.play
                        .attention()
                        .strokes()
                        .iter()
                        .filter(|s| s.matches_universe(active_u.as_deref()))
                        .map(|s| s.id)
                        .collect()
                };
                let rec = self.play.push_human_mention(
                    &mention.target,
                    &mention.text,
                    stroke_ids,
                    active_u,
                );
                self.studio
                    .host
                    .inspector
                    .sync_mentions(self.play.attention().mentions());
                if !from_console {
                    self.studio.host.inspector.open_tab(InspectorTab::Session);
                }
                self.studio
                    .host
                    .cmd
                    .show_toast(format!("queued @{} #{}", mention.target, rec.id), false);
                self.play.wake();
            }
            CommandOutcome::CancelAgent(scope) => {
                let active_u = active_universe_name(&self.session);
                let cancelled = match scope.as_deref() {
                    Some(s) if s.eq_ignore_ascii_case("all") => {
                        self.play.cancel_active_mentions(None)
                    }
                    Some(u) => self.play.cancel_active_mentions_in_universe(None, Some(u)),
                    None => self
                        .play
                        .cancel_active_mentions_in_universe(None, active_u.as_deref()),
                };
                self.studio
                    .host
                    .inspector
                    .sync_mentions(self.play.attention().mentions());
                let msg = if cancelled.is_empty() {
                    "no active @agent task to stop".to_owned()
                } else {
                    format!("stopped {} task(s)", cancelled.len())
                };
                self.studio.host.cmd.show_toast(msg, false);
                self.play.wake();
            }
            CommandOutcome::OpenPath(path) => {
                let raw = path.to_string_lossy();
                let trimmed = raw.trim();
                self.studio.pending_action = c_string(&format!("open:{trimmed}"));
                let msg = if trimmed.is_empty() {
                    "opening file picker...".to_owned()
                } else {
                    format!("opening {trimmed}...")
                };
                if from_console {
                    self.studio
                        .host
                        .inspector
                        .push_console_line(ConsoleLineKind::Info, &msg);
                }
                self.studio.host.cmd.show_toast(msg, false);
                self.play.wake();
            }
            CommandOutcome::ForkCapsule(name) => {
                self.studio_fork_capsule(name.as_deref(), None, from_console);
            }
            CommandOutcome::PackCapsule { out, key, title } => {
                self.studio_pack_capsule(&out, &key, title.as_deref(), from_console);
            }
            CommandOutcome::StartServe(_) => {
                let msg = if let Some(addr) = &self.studio.bridge_addr {
                    let attach = format!("entelechy mcp --attach {addr}");
                    self.studio.pending_copy = c_string(&attach);
                    format!("MCP bridge active on {addr} · copied `{attach}`")
                } else {
                    "no MCP bridge connected; start serve.mjs with --mcp 7788 (or drive via player.call)"
                        .to_owned()
                };
                if from_console {
                    self.studio
                        .host
                        .inspector
                        .push_console_line(ConsoleLineKind::Info, &msg);
                }
                self.studio.host.cmd.show_toast(msg, false);
                self.play.wake();
            }
            CommandOutcome::AgentControl(_) => {
                let msg = "local --agent child processes require native entelechy-player; use player.call('attention', ...) from a web agent";
                if from_console {
                    self.studio
                        .host
                        .inspector
                        .push_console_line(ConsoleLineKind::Info, msg);
                }
                self.studio.host.cmd.show_toast(msg, false);
                self.play.wake();
            }
            CommandOutcome::Quit => {
                let msg = "browser tabs cannot self-close; close this tab or press Ctrl+W";
                if from_console {
                    self.studio
                        .host
                        .inspector
                        .push_console_line(ConsoleLineKind::Info, msg);
                }
                self.studio.host.cmd.show_toast(msg, false);
                self.play.wake();
            }
        }
    }

    /// Forks the active signed PQ capsule in-place into a writable RAM overlay,
    /// preserving the live runtime and Studio layout. When `extra_files` is
    /// `None` and the capsule references a `.entpkg` capability package not yet
    /// mounted, queues `fork-need-packages:<name>` so browser hosts can fetch
    /// `/packages/` lazily and retry via [`entelechy_play_studio_fork_with_files`].
    pub(crate) fn studio_fork_capsule(
        &mut self,
        name: Option<&str>,
        extra_files: Option<Arc<dyn entelechy_session::Store>>,
        from_console: bool,
    ) -> bool {
        let had_extra = extra_files.is_some();
        let under: Arc<dyn entelechy_session::Store> =
            extra_files.unwrap_or_else(|| Arc::new(entelechy_session::Memory::default()));
        match self.session.fork_capsule_in_place(name, under) {
            Ok(msg) => {
                self.shown = None;
                self.sound_fresh = false;
                self.stage_frame = None;
                self.stage_overlay = None;
                self.stage_cells.clear();
                self.stage_badge_labels.clear();
                self.stage_badge_tick = None;
                self.blank_stage_sig = None;
                self.play.set_stage_card(None);
                self.studio.host.on_scene_switch();
                if from_console {
                    self.studio
                        .host
                        .inspector
                        .push_console_line(ConsoleLineKind::Ok, &msg);
                }
                self.studio.host.cmd.show_toast(msg, false);
                self.play.wake();
                true
            }
            Err(err) => {
                let missing_pkg = !had_extra && err.to_ascii_lowercase().contains("package");
                if missing_pkg {
                    self.studio.pending_action =
                        c_string(&format!("fork-need-packages:{}", name.unwrap_or("")));
                    let msg = "loading packages for capsule fork...";
                    if from_console {
                        self.studio
                            .host
                            .inspector
                            .push_console_line(ConsoleLineKind::Info, msg);
                    }
                    self.studio.host.cmd.show_toast(msg, false);
                    self.play.wake();
                    return false;
                }
                let msg = format!("fork failed: {err}");
                if from_console {
                    self.studio
                        .host
                        .inspector
                        .push_console_line(ConsoleLineKind::Err, &msg);
                }
                self.studio.host.cmd.show_toast(msg, true);
                self.play.wake();
                false
            }
        }
    }

    /// Compiles, certifies IR proofs, ML-DSA-65 signs, self-verifies, and
    /// stages the active live world as a `.entc` capsule ready for browser
    /// download via [`entelechy_play_studio_take_download`].
    fn studio_pack_capsule(
        &mut self,
        out: &Path,
        key: &Path,
        title: Option<&str>,
        from_console: bool,
    ) {
        let filename = out
            .file_name()
            .and_then(|n| n.to_str())
            .filter(|n| !n.is_empty())
            .unwrap_or("world.entc")
            .to_owned();
        let kp_result = if key == Path::new("auto") {
            let kp = self
                .studio
                .ephemeral_kp
                .get_or_insert_with(|| ephemeral_pq_keypair(&self.session))
                .clone();
            Ok((kp, true))
        } else {
            self.session
                .read_file(key)
                .map_err(|e| format!("{}: {e} (or use `capsule {filename} auto`)", key.display()))
                .and_then(|text| {
                    PqKeyPair::decode_keyfile(&text)
                        .map(|kp| (kp, false))
                        .map_err(|e| format!("{}: {e}", key.display()))
                })
        };
        let result = kp_result.and_then(|(kp, ephemeral)| {
            let cap = self
                .session
                .pack_capsule(title, None, true, true, Vec::new(), &kp)?;
            let wire = cap.encode();
            let verified = entelechy_session::capsule::Capsule::verify(&wire)?;
            self.session
                .set_forked_from(Some(verified.trust.world_hash));
            let parent_note = verified
                .trust
                .parent_world_hash
                .map(|p| format!(" <- ent://{}", entelechy_session::pq::encode_hex(&p[..6])))
                .unwrap_or_default();
            let key_note = if ephemeral { " · session key" } else { "" };
            let msg = format!(
                "signed ent://{}{parent_note} · {} proofs · {} B{key_note} -> {filename}",
                verified.trust.world_hash_short(),
                verified.trust.proofs.len(),
                wire.len()
            );
            Ok((wire, msg))
        });
        match result {
            Ok((wire, msg)) => {
                self.studio.pending_download = wire;
                self.studio.pending_action = c_string(&format!("download:{filename}"));
                if from_console {
                    self.studio
                        .host
                        .inspector
                        .push_console_line(ConsoleLineKind::Ok, &msg);
                }
                self.studio.host.cmd.show_toast(msg, false);
                self.play.wake();
            }
            Err(err) => {
                let msg = format!("capsule pack failed: {err}");
                if from_console {
                    self.studio
                        .host
                        .inspector
                        .push_console_line(ConsoleLineKind::Err, &msg);
                }
                self.studio.host.cmd.show_toast(msg, true);
                self.play.wake();
            }
        }
    }

    /// Mirrors an incoming Creation Protocol / MCP request (`entelechy_request`)
    /// into Studio's live `SESSION` timeline, `@agent` mention stream, and
    /// AI-touched parameter/kernel gold flash indicators (1:1 with Native Player).
    pub(crate) fn studio_record_protocol_request(
        &mut self,
        request_line: &str,
        response_line: &str,
        elapsed_ms: f32,
    ) {
        let op = json_str_field(request_line, "op").unwrap_or("request");
        let ok = !response_line.contains("\"error\"");
        let from = json_str_field(request_line, "agent").unwrap_or("mcp");
        let silent_poll = op == "attention"
            && ok
            && !request_line.contains("\"reply\"")
            && !request_line.contains("\"progress\"")
            && !request_line.contains("\"mark\"")
            && !request_line.contains("\"intent_status\"");
        if !silent_poll {
            let detail = json_str_field(request_line, "name")
                .or_else(|| json_str_field(request_line, "node"))
                .or_else(|| json_str_field(request_line, "kernel"))
                .or_else(|| json_str_field(request_line, "action"))
                .or_else(|| json_str_field(request_line, "output"))
                .unwrap_or("");
            let summary: String = if response_line.chars().count() > 140 {
                let prefix: String = response_line.chars().take(137).collect();
                format!("{prefix}...")
            } else {
                response_line.to_owned()
            };
            let active_u = active_universe_name(&self.session);
            self.studio
                .host
                .inspector
                .push_protocol_event_in(op, from, detail, ok, summary, elapsed_ms, active_u);
        }
        if ok {
            if matches!(op, "compose" | "publish" | "universe") {
                self.play.set_stage_card(None);
            }
            if op == "param"
                && let Some(name) = json_str_field(request_line, "name")
            {
                self.studio.host.inspector.mark_param_touched(name);
            }
            if op == "publish"
                && let Some(kid) = json_str_field(request_line, "kernel")
                    .or_else(|| json_str_field(request_line, "id"))
            {
                self.studio.host.inspector.mark_kernel_touched(kid);
            }
            if op == "universe" {
                self.stage_badge_tick = None;
            }
        }
        self.studio
            .host
            .inspector
            .sync_mentions(self.play.attention().mentions());
        self.blank_stage_sig = None;
    }
}

/// Mounts (`mounted != 0`) or unmounts (`mounted == 0`) the built-in Rust
/// Studio UI (`CAPSULE | GRAPH | DEBUG | SESSION` + command palette + Atom Pen)
/// on `session`. Returns `0` on success, `-1` for a NULL/busy session.
///
/// # Safety
/// `session` is a live session.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_play_set_studio(
    session: *mut EntelechySession,
    mounted: c_int,
) -> c_int {
    let Some(mut s) = (unsafe { enter(session) }) else {
        return -1;
    };
    guarded(&mut s, |s| {
        let Held {
            session,
            play,
            studio,
            ..
        } = s;
        studio.host.set_mounted(mounted != 0, session, play);
        s.studio_sync_cursor();
        s.play.wake();
        0
    })
}

/// Returns `1` when the built-in Studio UI is mounted and active on `session`,
/// else `0`.
///
/// # Safety
/// `session` is NULL or a live session.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_play_studio_active(session: *const EntelechySession) -> c_int {
    unsafe { enter(session) }.is_some_and(|s| s.studio_active()) as c_int
}

/// Returns `1` when the Studio drawer, command palette, or Atom Pen is open
/// and requires an unlocked cursor (so hosts skip pointer-lock capture).
///
/// # Safety
/// `session` is NULL or a live session.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_play_studio_wants_pointer_free(
    session: *const EntelechySession,
) -> c_int {
    unsafe { enter(session) }.is_some_and(|s| {
        s.studio
            .host
            .wants_pointer_free(s.play.replaying(), &s.play)
    }) as c_int
}

/// Returns the CSS cursor name requested by Studio (`"default"`, `"grab"`,
/// `"grabbing"`, `"ew-resize"`, `"ns-resize"`, `"nwse-resize"`, `"crosshair"`).
///
/// # Safety
/// `session` is NULL or a live session.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_play_studio_cursor(
    session: *const EntelechySession,
) -> *const c_char {
    match unsafe { enter(session) } {
        Some(s) => s.studio.cursor_css.as_ptr(),
        None => EMPTY.as_ptr(),
    }
}

/// Returns and clears any clipboard text queued by Studio's `[copy]` actions
/// (or `""` when none is pending).
///
/// # Safety
/// `session` is NULL or a live session.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_play_studio_take_copy(
    session: *mut EntelechySession,
) -> *const c_char {
    let Some(mut s) = (unsafe { enter(session) }) else {
        return EMPTY.as_ptr();
    };
    if s.studio.pending_copy.as_bytes().is_empty() {
        return EMPTY.as_ptr();
    }
    let taken = std::mem::take(&mut s.studio.pending_copy);
    s.said = taken;
    s.said.as_ptr()
}

/// Returns and clears any host action queued by Studio `SESSION` commands
/// (`"open:<target>"`, `"download:<filename>"`, `"fork-need-packages:<name>"`,
/// or `""` when none is pending).
///
/// # Safety
/// `session` is NULL or a live session.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_play_studio_take_action(
    session: *mut EntelechySession,
) -> *const c_char {
    let Some(mut s) = (unsafe { enter(session) }) else {
        return EMPTY.as_ptr();
    };
    if s.studio.pending_action.as_bytes().is_empty() {
        return EMPTY.as_ptr();
    }
    s.studio.action_buf = std::mem::take(&mut s.studio.pending_action);
    s.studio.action_buf.as_ptr()
}

/// Returns and clears the verified `.entc` capsule bytes queued by
/// `:capsule <out.entc> [auto|key.pqkey] [title]`, writing their byte length to
/// `out_len` (or NULL / 0 when none is pending).
///
/// # Safety
/// `session` is NULL or a live session; `out_len` is NULL or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_play_studio_take_download(
    session: *mut EntelechySession,
    out_len: *mut usize,
) -> *const u8 {
    if !out_len.is_null() {
        unsafe { *out_len = 0 };
    }
    let Some(mut s) = (unsafe { enter(session) }) else {
        return std::ptr::null();
    };
    if s.studio.pending_download.is_empty() {
        return std::ptr::null();
    }
    s.studio.download_buf = std::mem::take(&mut s.studio.pending_download);
    if !out_len.is_null() {
        unsafe { *out_len = s.studio.download_buf.len() };
    }
    s.studio.download_buf.as_ptr()
}

/// Forks the active signed PQ capsule in-place into a writable RAM overlay
/// backed by `files` (typically `/packages/*.entpkg` fetched lazily by a
/// browser host after `"fork-need-packages:<name>"`). Returns `0` on success,
/// `-1` on failure (keeping the running sealed capsule intact).
///
/// # Safety
/// `session` is a live session; `name` is NULL or NUL-terminated UTF-8; `files`
/// is NULL or a live [`EntelechyFiles`] handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_play_studio_fork_with_files(
    session: *mut EntelechySession,
    name: *const c_char,
    files: *const EntelechyFiles,
) -> c_int {
    let Some(mut s) = (unsafe { enter(session) }) else {
        return -1;
    };
    let fork_name = unsafe { text(name) }
        .filter(|n| !n.is_empty())
        .map(str::to_owned);
    let extra: Arc<dyn entelechy_session::Store> = match unsafe { files.as_ref() } {
        Some(f) => Arc::clone(&f.files) as Arc<dyn entelechy_session::Store>,
        None => Arc::new(entelechy_session::Memory::default()),
    };
    guarded(&mut s, |s| {
        if s.studio_fork_capsule(fork_name.as_deref(), Some(extra), true) {
            0
        } else {
            -1
        }
    })
}

/// Sets or clears the live MCP bridge listen address displayed in Studio's
/// `SESSION` tab (e.g. `"127.0.0.1:7788"` when connected to `serve.mjs --mcp`,
/// or NULL / `""` when disconnected).
///
/// # Safety
/// `session` is NULL or a live session; `listen_addr` is NULL or NUL-terminated UTF-8.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_play_studio_set_bridge(
    session: *mut EntelechySession,
    listen_addr: *const c_char,
) {
    let Some(mut s) = (unsafe { enter(session) }) else {
        return;
    };
    let next = unsafe { text(listen_addr) }
        .map(str::trim)
        .filter(|a| !a.is_empty())
        .map(str::to_owned);
    if s.studio.bridge_addr != next {
        s.studio.bridge_addr = next;
        s.blank_stage_sig = None;
        s.play.wake();
    }
}

/// Serializes the active Studio workspace layout (mount state, open/maximized,
/// dock side/dimensions, floating geometry, skin theme, active tab, pane split
/// ratios, collapsed rails, graph layout mode, and labels toggle) so hosts that
/// recreate sessions on drag-and-drop preserve layout 1:1 with Native Player.
///
/// # Safety
/// `session` is NULL or a live session.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_play_studio_save_layout(
    session: *mut EntelechySession,
) -> *const c_char {
    let Some(mut s) = (unsafe { enter(session) }) else {
        return EMPTY.as_ptr();
    };
    let text = s.studio.host.export_layout_state();
    s.studio.layout_buf = c_string(&text);
    s.studio.layout_buf.as_ptr()
}

/// Restores a Studio workspace layout previously returned by
/// [`entelechy_play_studio_save_layout`]. Returns `0` on success, `-1` on error.
///
/// # Safety
/// `session` is a live session; `layout` is a NUL-terminated UTF-8 string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_play_studio_load_layout(
    session: *mut EntelechySession,
    layout: *const c_char,
) -> c_int {
    let (Some(mut s), Some(layout)) = (unsafe { enter(session) }, unsafe { text(layout) }) else {
        return -1;
    };
    let layout = layout.to_owned();
    guarded(&mut s, |s| {
        let Held {
            session,
            play,
            studio,
            ..
        } = s;
        studio.host.import_layout_state(&layout, session, play);
        s.blank_stage_sig = None;
        s.studio_sync_cursor();
        s.play.wake();
        0
    })
}

/// Returns the canonical empty-stage `.esn` source shared with Native Rust
/// Player so browser hosts open the exact same live empty stage with zero
/// duplicated scene source.
#[unsafe(no_mangle)]
pub extern "C" fn entelechy_play_empty_stage_source() -> *const c_char {
    debug_assert_eq!(EMPTY_STAGE_CS.to_str().ok(), Some(EMPTY_STAGE));
    EMPTY_STAGE_CS.as_ptr()
}

/// Sets or clears the centered native Rust [`hud::StageCard`] rendered inside
/// the canvas (matching Native Rust Player's empty stage & boot card).
///
/// Passing `badge == NULL` clears the stage card. Passing `progress < 0.0`
/// displays the resting empty-stage card (all 6 Living Seed squares lit + thin
/// Solar-Gold horizon tick).
///
/// # Safety
/// `session` is a live session; `badge`, `title`, and `detail` are NULL or
/// NUL-terminated UTF-8 strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_play_set_stage_card(
    session: *mut EntelechySession,
    badge: *const c_char,
    title: *const c_char,
    detail: *const c_char,
    progress: f32,
    failed: c_int,
) -> c_int {
    let Some(mut s) = (unsafe { enter(session) }) else {
        return -1;
    };
    let badge = unsafe { text(badge) }.map(str::to_owned);
    let title = unsafe { text(title) }
        .filter(|t| !t.is_empty())
        .map(str::to_owned);
    let detail = unsafe { text(detail) }.unwrap_or_default().to_owned();
    guarded(&mut s, |s| {
        match badge {
            None => s.play.set_stage_card(None),
            Some(badge) => {
                let progress = (progress >= 0.0 && progress.is_finite()).then_some(progress);
                s.play.set_stage_card(Some(hud::StageCard {
                    badge,
                    title,
                    progress,
                    failed: failed != 0,
                    detail,
                }));
            }
        }
        s.studio.host.clear_pen_overlay();
        s.blank_stage_sig = None;
        s.play.wake();
        0
    })
}

/// Updates held modifier key flags (`shift`, `ctrl`, `alt`, `meta`).
///
/// # Safety
/// `session` is a live session.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_play_modifiers(
    session: *mut EntelechySession,
    shift: c_int,
    ctrl: c_int,
    alt: c_int,
    meta: c_int,
) {
    if let Some(mut s) = unsafe { enter(session) } {
        s.studio
            .host
            .set_modifiers(shift != 0, ctrl != 0, alt != 0, meta != 0);
        s.play.modifiers(shift != 0, ctrl != 0, alt != 0, meta != 0);
    }
}

/// Full keyboard event entry point for hosts mounting the built-in Studio UI:
/// routes Studio shortcuts (`Shift+F12`, `F12`, `F10`, `F1`, `F4`, `Ctrl+F`,
/// `Ctrl+P`, `Ctrl+K`, `:`, command palette, and focused Studio inputs) before
/// forwarding unconsumed keys/text to the running scene.
///
/// Returns `1` when consumed by Studio, `0` when forwarded to the scene, or
/// `-1` when `session` or `name` is invalid.
///
/// # Safety
/// `session` is a live session; `name` is a NUL-terminated UTF-8 string;
/// `typed` and `paste` are NULL or NUL-terminated UTF-8 strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_play_key_ext(
    session: *mut EntelechySession,
    name: *const c_char,
    typed: *const c_char,
    down: c_int,
    repeat: c_int,
    shift: c_int,
    ctrl: c_int,
    alt: c_int,
    meta: c_int,
    paste: *const c_char,
) -> c_int {
    let (Some(mut s), Some(name)) = (unsafe { enter(session) }, unsafe { text(name) }) else {
        return -1;
    };
    let name = name.to_owned();
    let typed = unsafe { text(typed) }
        .filter(|t| !t.is_empty())
        .map(str::to_owned);
    let paste = unsafe { text(paste) }
        .filter(|p| !p.is_empty())
        .map(str::to_owned);
    guarded(&mut s, |s| {
        if s.studio_handle_key_ext(
            &name,
            typed.as_deref(),
            down != 0,
            repeat != 0,
            shift != 0,
            ctrl != 0,
            alt != 0,
            meta != 0,
            paste,
        ) {
            return 1;
        }
        let shortcut = ctrl != 0 || meta != 0;
        if down != 0
            && !shortcut
            && let Some(t) = &typed
        {
            s.play.typed(t);
        }
        if repeat == 0 {
            s.play.key(&mut s.session, &name, down != 0);
        }
        0
    })
}

#[cfg(test)]
mod tests {
    use std::ffi::{CStr, CString};

    use crate::{
        entelechy_close, entelechy_files, entelechy_files_free, entelechy_files_put,
        entelechy_open_files, entelechy_play_frame, entelechy_play_pixels,
    };

    use super::*;

    #[test]
    fn studio_mounts_renders_and_toggles_through_c_abi() {
        let files = entelechy_files();
        let path = CString::new("scene.esn").unwrap();
        let src = unsafe { CStr::from_ptr(entelechy_play_empty_stage_source()) }.to_bytes();
        assert_eq!(
            unsafe { entelechy_files_put(files, path.as_ptr(), src.as_ptr(), src.len()) },
            0
        );
        let cpu = CString::new("cpu").unwrap();
        let sess = unsafe { entelechy_open_files(files, path.as_ptr(), cpu.as_ptr()) };
        assert!(!sess.is_null());
        unsafe { entelechy_files_free(files) };

        assert_eq!(unsafe { entelechy_play_studio_active(sess) }, 0);
        assert_eq!(unsafe { entelechy_play_set_studio(sess, 1) }, 0);
        assert_eq!(unsafe { entelechy_play_studio_active(sess) }, 1);
        assert_eq!(unsafe { entelechy_play_studio_wants_pointer_free(sess) }, 0);

        // Set native Rust resting empty-stage card and render frame 0.
        let badge = CString::new("web · cpu").unwrap();
        let detail = CString::new("ctrl+o or drop a .esn / .entc / .replay").unwrap();
        assert_eq!(
            unsafe {
                entelechy_play_set_stage_card(
                    sess,
                    badge.as_ptr(),
                    std::ptr::null(),
                    detail.as_ptr(),
                    -1.0,
                    0,
                )
            },
            0
        );
        assert_eq!(
            unsafe { entelechy_play_frame(sess, 640.0, 480.0, 1.0, 0.0) },
            0
        );
        let px0 = unsafe { entelechy_play_pixels(sess, 640, 480) };
        assert!(!px0.is_null());

        // Press F12 -> Studio drawer opens and requests free pointer.
        let f12 = CString::new("F12").unwrap();
        assert_eq!(
            unsafe {
                entelechy_play_key_ext(
                    sess,
                    f12.as_ptr(),
                    std::ptr::null(),
                    1,
                    0,
                    0,
                    0,
                    0,
                    0,
                    std::ptr::null(),
                )
            },
            1
        );
        assert_eq!(unsafe { entelechy_play_studio_wants_pointer_free(sess) }, 1);
        assert_eq!(
            unsafe { entelechy_play_frame(sess, 640.0, 480.0, 1.0, 0.0) },
            0
        );
        let px1 = unsafe { entelechy_play_pixels(sess, 640, 480) };
        assert!(!px1.is_null());

        // Export layout while drawer is open, verify it restores onto a fresh session.
        let saved = unsafe { CStr::from_ptr(entelechy_play_studio_save_layout(sess)) }
            .to_str()
            .unwrap()
            .to_owned();
        assert!(saved.contains("mounted=1") && saved.contains("open=1"));

        // Shift+F12 -> unmounts Studio cleanly.
        assert_eq!(
            unsafe {
                entelechy_play_key_ext(
                    sess,
                    f12.as_ptr(),
                    std::ptr::null(),
                    1,
                    0,
                    1,
                    0,
                    0,
                    0,
                    std::ptr::null(),
                )
            },
            1
        );
        assert_eq!(unsafe { entelechy_play_studio_active(sess) }, 0);
        let saved_c = CString::new(saved).unwrap();
        assert_eq!(
            unsafe { entelechy_play_studio_load_layout(sess, saved_c.as_ptr()) },
            0
        );
        assert_eq!(unsafe { entelechy_play_studio_active(sess) }, 1);
        assert_eq!(unsafe { entelechy_play_studio_wants_pointer_free(sess) }, 1);
        unsafe { entelechy_close(sess) };
    }

    #[test]
    fn studio_session_commands_fork_pack_and_open_through_c_abi() {
        use crate::{entelechy_open_capsule, entelechy_play_key_ext};
        use entelechy_session::Store;
        use entelechy_session::capsule::Capsule;

        // 1. Build and sign a genuine self-contained open-source PQ `.entc` capsule.
        let mem = Arc::new(entelechy_session::Memory::default());
        let root = std::path::PathBuf::from("/virtual/ffi_cmd_loop/scene.esn");
        mem.write(
            &root,
            b"node n: kernel {\n  requires { field.write; }\n  output out: Image;\n  domain = vec2(4, 4);\n  compute { return vec4(0.2, 0.5, 0.8, 1.0); }\n}\noutput main <- n.out;\n",
        )
        .unwrap();
        let built = entelechy_session::Session::build(
            "cpu",
            entelechy_session::Limits::default(),
            entelechy_session::Wait::blocking(),
        )
        .unwrap();
        let mut src_session = entelechy_session::Session::open_in(mem, &root, None, built.runtime);
        let _ = src_session.sync();
        let kp = PqKeyPair::from_seed(SuiteId::MlDsa65, &[0x42; 48]);
        let parent_cap = src_session
            .pack_capsule(Some("Web Cmd Parent"), None, true, true, Vec::new(), &kp)
            .unwrap();
        let parent_wire = parent_cap.encode();
        let parent_verified = Capsule::verify(&parent_wire).unwrap();

        // 2. Open the signed capsule through C ABI and mount Studio.
        let backend = CString::new("cpu").unwrap();
        let sess = unsafe {
            entelechy_open_capsule(parent_wire.as_ptr(), parent_wire.len(), backend.as_ptr())
        };
        assert!(!sess.is_null());
        assert_eq!(unsafe { entelechy_play_set_studio(sess, 1) }, 0);

        // 2b. With Studio mounted + MCP bridge address set, `entelechy_request`
        //     serves read-only/attention/status requests even on a signed capsule!
        let bridge = CString::new("127.0.0.1:7788").unwrap();
        unsafe { entelechy_play_studio_set_bridge(sess, bridge.as_ptr()) };
        let status_req = CString::new(r#"{"id":1,"op":"status"}"#).unwrap();
        let status_res =
            unsafe { CStr::from_ptr(crate::entelechy_request(sess, status_req.as_ptr())) }
                .to_str()
                .unwrap()
                .to_owned();
        assert!(
            status_res.contains("\"ok\""),
            "expected ok on mounted capsule status, got {status_res}"
        );
        unsafe { entelechy_play_studio_set_bridge(sess, std::ptr::null()) };

        let run_cmd = |cmd: &str| {
            let colon = CString::new(":").unwrap();
            let enter = CString::new("Enter").unwrap();
            assert_eq!(
                unsafe {
                    entelechy_play_key_ext(
                        sess,
                        colon.as_ptr(),
                        colon.as_ptr(),
                        1,
                        0,
                        0,
                        0,
                        0,
                        0,
                        std::ptr::null(),
                    )
                },
                1
            );
            let typed = CString::new(cmd).unwrap();
            let key = CString::new("A").unwrap();
            assert_eq!(
                unsafe {
                    entelechy_play_key_ext(
                        sess,
                        key.as_ptr(),
                        typed.as_ptr(),
                        1,
                        0,
                        0,
                        0,
                        0,
                        0,
                        std::ptr::null(),
                    )
                },
                1
            );
            assert_eq!(
                unsafe {
                    entelechy_play_key_ext(
                        sess,
                        enter.as_ptr(),
                        std::ptr::null(),
                        1,
                        0,
                        0,
                        0,
                        0,
                        0,
                        std::ptr::null(),
                    )
                },
                1
            );
        };

        // 3. `:fork remix` forks the sealed capsule in-place into a writable RAM overlay.
        run_cmd("fork remix");
        assert!(unsafe { crate::entelechy_capsule_trust_json(sess) }.is_null());
        assert_eq!(
            unsafe { crate::entelechy_play_frame(sess, 128.0, 128.0, 1.0, 0.0) },
            0
        );

        // 4. `:capsule child.entc auto Child Remix` compiles, certifies IR proofs,
        //    signs with ML-DSA-65, verifies, and stages download bytes with parent lineage.
        run_cmd("capsule child.entc auto Child Remix");
        let action = unsafe { CStr::from_ptr(entelechy_play_studio_take_action(sess)) }
            .to_str()
            .unwrap()
            .to_owned();
        assert_eq!(action, "download:child.entc");
        let mut dl_len = 0usize;
        let dl_ptr = unsafe { entelechy_play_studio_take_download(sess, &mut dl_len) };
        assert!(!dl_ptr.is_null() && dl_len > 0);
        let child_wire = unsafe { std::slice::from_raw_parts(dl_ptr, dl_len) };
        let child_verified = Capsule::verify(child_wire).expect("child capsule must verify");
        assert_eq!(child_verified.trust.title, "Child Remix");
        assert_eq!(
            child_verified.trust.parent_world_hash,
            Some(parent_verified.trust.world_hash)
        );
        assert!(!child_verified.trust.proofs.is_empty());

        // 5. `:open` queues file-picker action and `:open /capsules/a.entc` queues URL action.
        run_cmd("open");
        let open_empty = unsafe { CStr::from_ptr(entelechy_play_studio_take_action(sess)) }
            .to_str()
            .unwrap()
            .to_owned();
        assert_eq!(open_empty, "open:");

        run_cmd("open /capsules/a.entc");
        let open_url = unsafe { CStr::from_ptr(entelechy_play_studio_take_action(sess)) }
            .to_str()
            .unwrap()
            .to_owned();
        assert_eq!(open_url, "open:/capsules/a.entc");

        // 6. Browser-bounded commands (`serve`, `agent`, `quit`) emit no bogus open actions.
        run_cmd("serve");
        run_cmd("agent status");
        run_cmd("quit");
        let leftover = unsafe { CStr::from_ptr(entelechy_play_studio_take_action(sess)) }
            .to_str()
            .unwrap();
        assert!(leftover.is_empty());

        unsafe { entelechy_close(sess) };
    }
}
