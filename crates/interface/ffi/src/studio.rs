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
use entelechy_session::pq::{PqKeyPair, SuiteId};
use entelechy_stage::{Placement, View, hud};
use entelechy_studio::cmd::CommandOutcome;
use entelechy_studio::dispatch::StudioEffect;
use entelechy_studio::host::{
    EMPTY_STAGE, StudioButtonResult, StudioHost as SharedStudioHost, StudioKeyResult, cursor_to_css,
};
use entelechy_studio::inspector::{InspectorAction, ProtocolStatus};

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

/// Reads 48 bytes of cryptographic randomness from Web Crypto
/// (`globalThis.crypto.getRandomValues`) without falling back to `Math.random()`.
#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
fn browser_csprng_48() -> Result<[u8; 48], String> {
    use wasm_bindgen::{JsCast, JsValue};

    let global = js_sys::global();
    let crypto = js_sys::Reflect::get(&global, &JsValue::from_str("crypto"))
        .map_err(|_| "Web Crypto API (`globalThis.crypto`) is unavailable".to_owned())?;
    if crypto.is_undefined() || crypto.is_null() {
        return Err("Web Crypto API (`globalThis.crypto`) is unavailable".to_owned());
    }
    let get_random_values = js_sys::Reflect::get(&crypto, &JsValue::from_str("getRandomValues"))
        .map_err(|_| "Web Crypto `crypto.getRandomValues` is unavailable".to_owned())?
        .dyn_into::<js_sys::Function>()
        .map_err(|_| "Web Crypto `crypto.getRandomValues` is not callable".to_owned())?;
    let buf = js_sys::Uint8Array::new_with_length(48);
    get_random_values
        .call1(&crypto, &buf)
        .map_err(|_| "Web Crypto `crypto.getRandomValues` failed".to_owned())?;
    let mut seed = [0u8; 48];
    buf.copy_to(&mut seed);
    if seed.iter().all(|&b| b == 0) {
        return Err("Web Crypto `crypto.getRandomValues` returned all-zero entropy".to_owned());
    }
    Ok(seed)
}

/// Generates an ephemeral ML-DSA-65 signing keypair from cryptographic
/// randomness (`globalThis.crypto.getRandomValues` in browsers, OS CSPRNG
/// natively) for `:capsule out.entc auto`.
fn ephemeral_pq_keypair() -> Result<PqKeyPair, String> {
    #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
    {
        let seed = browser_csprng_48()?;
        Ok(PqKeyPair::from_seed(SuiteId::MlDsa65, &seed))
    }
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    {
        PqKeyPair::generate(SuiteId::MlDsa65)
    }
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
    play: &'a entelechy_stage::Play,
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

    fn studio_backend_label(&self) -> &'static str {
        let backend_name = self.session.runtime().backend_name();
        if backend_name == "gpu" && !self.session.runtime().has_compute_device() {
            "webgl2"
        } else if cfg!(all(target_arch = "wasm32", target_os = "unknown")) && backend_name == "gpu"
        {
            "webgpu"
        } else {
            backend_name
        }
    }

    fn studio_protocol_status(&self) -> ProtocolStatus {
        ProtocolStatus {
            serving: self.studio.bridge_addr.is_some(),
            listen_addr: self.studio.bridge_addr.clone(),
            ..ProtocolStatus::default()
        }
    }

    pub(crate) fn studio_evaluate_stage_frame(
        &mut self,
        view: View,
        win_w: u32,
        win_h: u32,
        scale_px: u32,
    ) -> entelechy_session::StageFrame {
        let suppressed = self.play.replaying();
        let proto = self.studio_protocol_status();
        let backend_label = self.studio_backend_label();
        let stage_frame = self.studio.host.evaluate_stage_frame(
            &mut self.session,
            &mut self.play,
            view,
            win_w,
            win_h,
            scale_px,
            clock(),
            suppressed,
            proto,
            backend_label,
        );
        self.studio_sync_cursor();
        stage_frame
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

        let backdrop_glided = self.studio.host.tick_backdrop(suppressed);
        let backdrop_changed = backdrop_glided | self.studio.host.take_backdrop_changed();
        let probe_changed = if let Some((pic, _)) = self.shown {
            self.studio.host.sample_probe_if_due(
                suppressed,
                &mut self.session,
                &self.play,
                pic,
                now,
            )
        } else {
            false
        };
        let scope_changed = self.studio.host.sample_field_scope_if_due(
            suppressed,
            &mut self.session,
            &self.play,
            now,
        );
        let cmd_changed =
            self.studio
                .host
                .refresh_cmd_overlay(&self.session, suppressed, win_w, win_h, scale_px);
        let insp_rev_before = self.studio.host.inspector_overlay_rev();
        let user_changed = self.studio.host.take_inspector_user_changed()
            || backdrop_changed
            || probe_changed
            || scope_changed;
        let backend_label = self.studio_backend_label();
        let protocol_status = self.studio_protocol_status();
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
        let place = self.play.placed_rect();
        let pen_place = if place.width > 0.0 && place.height > 0.0 {
            place
        } else {
            entelechy_stage::PlacedRect::from(vp)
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

        let audio_active = raw_view.rate > 0.0;
        let audio_cushioned = !audio_active || raw_view.queued >= (raw_view.rate * 0.055) as u32;
        let ui_changed =
            insp_changed || cmd_changed || backdrop_changed || probe_changed || scope_changed;
        let ui_only = self.shown.is_some()
            && self.studio.host.should_skip_3d_eval(
                now,
                suppressed,
                &self.session,
                &self.play,
                ui_changed,
                user_changed,
                self.studio.bridge_addr.is_some(),
                audio_active,
                audio_cushioned,
                None,
            );
        (ui_changed, ui_only)
    }

    /// Refreshes Studio Inspector and floating canvas overlays immediately after
    /// a freshly evaluated frame updates Probe or Field Scope data so browser
    /// hosts never exhibit 1-frame lag even on 0 Hz resting scenes.
    pub(crate) fn studio_refresh_overlays_post_eval(&mut self, raw_view: View, now: f64) {
        let suppressed = self.play.replaying();
        if !self.studio.host.is_active(suppressed) {
            return;
        }
        let win_w = raw_view.window[0].round().max(1.0) as u32;
        let win_h = raw_view.window[1].round().max(1.0) as u32;
        let scale_px = raw_view.scale.round().max(1.0) as u32;
        let backend_label = self.studio_backend_label();
        let protocol_status = self.studio_protocol_status();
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
        let vp = self.studio_scene_viewport(win_w, win_h, scale_px);
        let place = self.play.placed_rect();
        let pen_place = if place.width > 0.0 && place.height > 0.0 {
            place
        } else {
            entelechy_stage::PlacedRect::from(vp)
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
    }

    /// Evaluates two parallel Multiverse branches for the live A/B Wipe Curtain
    /// and refreshes all Studio overlays (parity with native `WindowRunner::frame_compare`).
    pub(crate) fn studio_evaluate_compare_frame(
        &mut self,
        view: View,
        branch_a: &str,
        branch_b: &str,
        win_w: u32,
        win_h: u32,
        scale_px: u32,
    ) -> Option<entelechy_session::ComparePairFrame> {
        let suppressed = self.play.replaying();
        let now = clock();
        let _ = self.studio.host.tick_backdrop(suppressed);
        let _ = self.studio.host.take_backdrop_changed();
        let vp = self.studio_scene_viewport(win_w, win_h, scale_px);
        let (focused_ctx, base_ctx, sync_due) = self.play.take_stage_contexts(view);
        let pair = match self.session.evaluate_compare_pair(
            branch_a,
            branch_b,
            &focused_ctx,
            &base_ctx,
            vp.width.max(1),
            vp.height.max(1),
            view.scale,
            sync_due,
        ) {
            Ok(pair) => pair,
            Err(why) => {
                self.studio.host.compare.close();
                self.studio.host.cmd.show_toast(why, true);
                return None;
            }
        };
        self.studio.record_frame_ms(pair.left.frame_ms as f32);
        self.studio.host.compare.update_meta(
            (pair.left.world_hash_short.clone(), pair.left.frame_ms),
            (pair.right.world_hash_short.clone(), pair.right.frame_ms),
        );
        let _ = self.studio.host.sample_probe_compare_if_due(
            suppressed,
            &mut self.session,
            &self.play,
            vp,
            (pair.left.picture, &pair.left.branch),
            (pair.right.picture, &pair.right.branch),
            now,
        );
        let _ = self.studio.host.sample_field_scope_if_due(
            suppressed,
            &mut self.session,
            &self.play,
            now,
        );
        let _ =
            self.studio
                .host
                .refresh_cmd_overlay(&self.session, suppressed, win_w, win_h, scale_px);
        let backend_label = self.studio_backend_label();
        let protocol_status = self.studio_protocol_status();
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
        let backdrop = self.studio.host.backdrop_transform(suppressed);
        let out_sz = pair
            .left
            .picture
            .and_then(|h| self.session.runtime().host().image_size(h).ok())
            .unwrap_or_else(|| self.play.output_size());
        let place_a = if vp.width > 0 && vp.height > 0 && out_sz.0 > 0 && out_sz.1 > 0 {
            entelechy_stage::place_in_viewport(out_sz.0, out_sz.1, vp, backdrop)
        } else {
            entelechy_stage::PlacedRect::from(vp)
        };
        self.studio.host.refresh_pen_overlay(
            &self.session,
            &self.play,
            suppressed,
            win_w,
            win_h,
            scale_px,
            place_a,
            out_sz,
        );
        self.studio_sync_cursor();
        Some(pair)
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
            && !self.studio.host.is_pen_dragging()
        {
            return true;
        }
        self.studio_handle_action(action)
    }

    pub(crate) fn studio_handle_button(&mut self, which: u8, down: bool) -> bool {
        let win_w = self.last_view.0.round().max(1.0) as u32;
        let win_h = self.last_view.1.round().max(1.0) as u32;
        let spx = self.last_view.2.round().max(1.0) as u32;
        let proto = self.studio_protocol_status();
        let res = self.studio.host.handle_button(
            which,
            down,
            self.play.replaying(),
            win_w,
            win_h,
            spx,
            self.play.output_size(),
            clock(),
            &proto,
            &mut self.session,
            &mut self.play,
        );
        self.studio_sync_cursor();
        match res {
            StudioButtonResult::PassThrough => false,
            StudioButtonResult::Inspector(action) => self.studio_handle_action(action),
            StudioButtonResult::PenFocusedStage
            | StudioButtonResult::StageFocused(_)
            | StudioButtonResult::StageToggledZoom(_) => {
                self.blank_stage_sig = None;
                self.play.wake();
                true
            }
        }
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
            StudioKeyResult::Consumed { .. }
            | StudioKeyResult::MountedChanged(_)
            | StudioKeyResult::StageChanged { .. } => {
                self.blank_stage_sig = None;
                true
            }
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

    fn studio_apply_effect(&mut self, effect: StudioEffect) {
        match effect {
            StudioEffect::None => {}
            StudioEffect::Redraw { .. } => {
                self.blank_stage_sig = None;
                self.play.wake();
            }
            StudioEffect::CopyText { text, toast } => {
                self.studio.pending_copy = c_string(&text);
                self.studio.host.cmd.show_toast(toast, false);
                self.play.wake();
            }
            StudioEffect::OpenPath { path, from_console } => {
                let raw = path.to_string_lossy();
                let trimmed = raw.trim();
                self.studio.pending_action = c_string(&format!("open:{trimmed}"));
                let msg = if trimmed.is_empty() {
                    "opening file picker...".to_owned()
                } else {
                    format!("opening {trimmed}...")
                };
                self.studio
                    .host
                    .report_effect_info(msg, from_console, &mut self.play);
            }
            StudioEffect::ForkCapsule { name, from_console } => {
                self.studio_fork_capsule(name.as_deref(), None, from_console);
            }
            StudioEffect::PackCapsule {
                out,
                key,
                title,
                from_console,
            } => {
                self.studio_pack_capsule(&out, &key, title.as_deref(), from_console);
            }
            StudioEffect::StartServe { from_console, .. } => {
                let msg = if let Some(addr) = &self.studio.bridge_addr {
                    let attach = format!("entelechy mcp --attach {addr}");
                    self.studio.pending_copy = c_string(&attach);
                    format!("MCP bridge active on {addr} · copied `{attach}`")
                } else {
                    "no MCP bridge connected; start serve.mjs with --mcp 7788 (or drive via player.call)"
                        .to_owned()
                };
                self.studio
                    .host
                    .report_effect_info(msg, from_console, &mut self.play);
            }
            StudioEffect::AgentControl { from_console, .. } => {
                self.studio.host.report_effect_info(
                    "local --agent child processes require native entelechy-player; use player.call('attention', ...) from a web agent",
                    from_console,
                    &mut self.play,
                );
            }
            StudioEffect::RunProtocolJson { line, from_console } => {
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
                self.studio.host.record_protocol_exchange(
                    &line,
                    &response,
                    "cmd",
                    ms,
                    from_console,
                    &self.session,
                    &mut self.play,
                );
                self.blank_stage_sig = None;
            }
            StudioEffect::SetFullscreen {
                fullscreen,
                from_console,
            } => {
                let verb = match fullscreen {
                    Some(true) => "on",
                    Some(false) => "off",
                    None => "toggle",
                };
                self.studio.pending_action = c_string(&format!("fullscreen:{verb}"));
                let msg = match fullscreen {
                    Some(true) => "entering fullscreen...".to_owned(),
                    Some(false) => "exiting fullscreen...".to_owned(),
                    None => "toggling fullscreen...".to_owned(),
                };
                self.studio
                    .host
                    .report_effect_info(msg, from_console, &mut self.play);
            }
            StudioEffect::Quit { from_console } => {
                self.studio.host.report_effect_info(
                    "browser tabs cannot self-close; close this tab or press Ctrl+W",
                    from_console,
                    &mut self.play,
                );
            }
        }
    }

    fn studio_handle_action(&mut self, action: InspectorAction) -> bool {
        let proto = self.studio_protocol_status();
        let Some(effect) = self.studio.host.dispatch_inspector_action(
            action,
            &mut self.session,
            &mut self.play,
            &proto,
        ) else {
            return false;
        };
        self.studio_apply_effect(effect);
        true
    }

    fn studio_execute_command_outcome(&mut self, outcome: CommandOutcome, from_console: bool) {
        let proto = self.studio_protocol_status();
        let effect = self.studio.host.dispatch_command_outcome(
            outcome,
            from_console,
            &mut self.session,
            &mut self.play,
            &proto,
        );
        self.studio_apply_effect(effect);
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
                self.compare_frame = None;
                self.blank_stage_sig = None;
                self.play.set_stage_card(None);
                self.studio.host.on_scene_switch();
                self.studio
                    .host
                    .report_effect_result(Ok(msg), from_console, &mut self.play);
                true
            }
            Err(err) => {
                let missing_pkg = !had_extra && err.to_ascii_lowercase().contains("package");
                if missing_pkg {
                    self.studio.pending_action =
                        c_string(&format!("fork-need-packages:{}", name.unwrap_or("")));
                    self.studio.host.report_effect_info(
                        "loading packages for capsule fork...",
                        from_console,
                        &mut self.play,
                    );
                    return false;
                }
                self.studio.host.report_effect_result(
                    Err(format!("fork failed: {err}")),
                    from_console,
                    &mut self.play,
                );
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
            match self.studio.ephemeral_kp.clone() {
                Some(kp) => Ok((kp, true)),
                None => ephemeral_pq_keypair().map(|kp| {
                    self.studio.ephemeral_kp = Some(kp.clone());
                    (kp, true)
                }),
            }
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
                self.studio
                    .host
                    .report_effect_result(Ok(msg), from_console, &mut self.play);
            }
            Err(err) => {
                self.studio.host.report_effect_result(
                    Err(format!("capsule pack failed: {err}")),
                    from_console,
                    &mut self.play,
                );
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
        self.studio.host.record_protocol_exchange(
            request_line,
            response_line,
            "mcp",
            elapsed_ms,
            false,
            &self.session,
            &mut self.play,
        );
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

/// Returns `1` when a Studio text entry box (Command Palette, Node Picker
/// search, Studio Find bar, inline param edit, or `SESSION` console) currently
/// holds focus so mobile/touch hosts can summon the OS virtual keyboard / IME.
///
/// # Safety
/// `session` is NULL or a live session.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_play_studio_wants_text_input(
    session: *const EntelechySession,
) -> c_int {
    unsafe { enter(session) }.is_some_and(|s| s.studio.host.wants_text_input(s.play.replaying()))
        as c_int
}

/// Returns `1` when the `GRAPH` canvas is actively open without a text input
/// focused so browser hosts can reserve graph hotkeys (`Ctrl+D`/`A`/`Z`/`Y`/`C`/`V`)
/// cleanly without triggering browser bookmarks or clipboard popups.
///
/// # Safety
/// `session` is NULL or a live session.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_play_studio_wants_graph_keys(
    session: *const EntelechySession,
) -> c_int {
    unsafe { enter(session) }.is_some_and(|s| s.studio.host.wants_graph_keys(s.play.replaying()))
        as c_int
}

/// Enables (`1`) or disables (`0`) touch-ergonomic Studio hit radii & gestures
/// dynamically as pointer events arrive from fingers vs desktop mice.
///
/// # Safety
/// `session` is NULL or a live session.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_play_studio_set_touch(
    session: *mut EntelechySession,
    touch: c_int,
) {
    if let Some(mut s) = unsafe { enter(session) } {
        s.studio.host.set_touch_mode(touch != 0);
    }
}

/// Pans the active Studio `GRAPH` canvas by `(dx, dy)` physical canvas pixels
/// (for two-finger touch panning). Returns `1` if consumed, `0` otherwise.
///
/// # Safety
/// `session` is NULL or a live session.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_play_studio_pan(
    session: *mut EntelechySession,
    dx: f32,
    dy: f32,
) -> c_int {
    let Some(mut s) = (unsafe { enter(session) }) else {
        return 0;
    };
    let suppressed = s.play.replaying();
    let Held { play, studio, .. } = &mut *s;
    studio.host.handle_pan(dx, dy, suppressed, play) as c_int
}

/// Smoothly zooms the active Studio `GRAPH` canvas around `(x, y)` physical
/// canvas pixels by multiplicative `factor` (two-finger pinch or trackpad
/// pinch-to-zoom). Returns `1` if consumed, `0` otherwise.
///
/// # Safety
/// `session` is NULL or a live session.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_play_studio_zoom(
    session: *mut EntelechySession,
    x: f32,
    y: f32,
    factor: f32,
) -> c_int {
    let Some(mut s) = (unsafe { enter(session) }) else {
        return 0;
    };
    let suppressed = s.play.replaying();
    let Held { play, studio, .. } = &mut *s;
    studio.host.handle_zoom(x, y, factor, suppressed, play) as c_int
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

/// Synchronizes the host browser/container fullscreen state (`1` fullscreen,
/// `0` windowed) into Studio's header chrome.
///
/// # Safety
/// `session` is NULL or a live session.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_play_studio_set_fullscreen(
    session: *mut EntelechySession,
    fullscreen: c_int,
) {
    if let Some(mut s) = unsafe { enter(session) } {
        let want = fullscreen != 0;
        if s.studio.host.is_fullscreen() != want {
            s.studio.host.set_fullscreen(want);
            s.blank_stage_sig = None;
            s.play.wake();
        }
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

        // 5b. `:fullscreen` queues browser fullscreen actions and state syncs cleanly.
        run_cmd("fullscreen");
        let fs_toggle = unsafe { CStr::from_ptr(entelechy_play_studio_take_action(sess)) }
            .to_str()
            .unwrap()
            .to_owned();
        assert_eq!(fs_toggle, "fullscreen:toggle");
        run_cmd("fullscreen on");
        let fs_on = unsafe { CStr::from_ptr(entelechy_play_studio_take_action(sess)) }
            .to_str()
            .unwrap()
            .to_owned();
        assert_eq!(fs_on, "fullscreen:on");
        unsafe { entelechy_play_studio_set_fullscreen(sess, 1) };
        unsafe { entelechy_play_studio_set_fullscreen(sess, 0) };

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

    #[test]
    fn ephemeral_pq_keypair_uses_csprng_and_produces_valid_distinct_keys() {
        let k1 = ephemeral_pq_keypair().expect("first ephemeral ML-DSA-65 keypair");
        let k2 = ephemeral_pq_keypair().expect("second ephemeral ML-DSA-65 keypair");
        assert_eq!(k1.suite, SuiteId::MlDsa65);
        assert_eq!(k2.suite, SuiteId::MlDsa65);
        assert_ne!(
            k1.public.bytes, k2.public.bytes,
            "fresh CSPRNG ephemeral keys must be distinct"
        );
        let msg = b"entelechy ephemeral key csprng check";
        let ctx = b"entelechy.test";
        let sig = k1.sign(msg, ctx).expect("ML-DSA-65 sign");
        assert!(k1.public.verify(msg, ctx, &sig));
        assert!(!k2.public.verify(msg, ctx, &sig));
    }

    #[test]
    fn studio_web_touch_pan_zoom_and_keyboard_focus_hooks_round_trip() {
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

        assert_eq!(unsafe { entelechy_play_set_studio(sess, 1) }, 0);
        assert_eq!(unsafe { entelechy_play_studio_wants_text_input(sess) }, 0);
        assert_eq!(unsafe { entelechy_play_studio_wants_graph_keys(sess) }, 0);

        // Open Studio drawer (defaults to `GRAPH` tab) -> graph keys claimed, text input still idle.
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
        assert_eq!(
            unsafe { entelechy_play_frame(sess, 800.0, 600.0, 1.0, 0.0) },
            0
        );
        assert_eq!(unsafe { entelechy_play_studio_wants_graph_keys(sess) }, 1);
        assert_eq!(unsafe { entelechy_play_studio_wants_text_input(sess) }, 0);

        // Toggle touch mode & verify continuous two-finger pan / pinch-zoom return consumed (1).
        unsafe { entelechy_play_studio_set_touch(sess, 1) };
        assert_eq!(unsafe { entelechy_play_studio_pan(sess, 32.0, -16.0) }, 1);
        assert_eq!(
            unsafe { entelechy_play_studio_zoom(sess, 400.0, 480.0, 1.25) },
            1
        );

        // Press Tab to open Node Picker -> `wants_text_input` flips to 1 (summons mobile keyboard!),
        // and `wants_graph_keys` flips to 0 so typing goes to the search box.
        let tab = CString::new("Tab").unwrap();
        assert_eq!(
            unsafe {
                entelechy_play_key_ext(
                    sess,
                    tab.as_ptr(),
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
        assert_eq!(unsafe { entelechy_play_studio_wants_text_input(sess) }, 1);
        assert_eq!(unsafe { entelechy_play_studio_wants_graph_keys(sess) }, 0);

        // Press Escape -> Picker closes, `wants_text_input` returns to 0 (dismisses mobile keyboard).
        let esc = CString::new("Escape").unwrap();
        assert_eq!(
            unsafe {
                entelechy_play_key_ext(
                    sess,
                    esc.as_ptr(),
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
        assert_eq!(unsafe { entelechy_play_studio_wants_text_input(sess) }, 0);
        assert_eq!(unsafe { entelechy_play_studio_wants_graph_keys(sess) }, 1);

        unsafe { entelechy_close(sess) };
    }
}
