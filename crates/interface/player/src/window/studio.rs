//! Optional Studio plugin slot (`StudioSlot`) embedded inside [`WindowRunner`].
//!
//! When the `studio` feature is enabled, `StudioSlot` owns the [`entelechy_studio`]
//! state (Inspector drawer, command palette, overlay caches, and cursor state) and
//! can be mounted or unmounted live (`--minimal`, `--studio`, or `Shift+F12`).
//! When compiled without `studio` (standalone `entelechy-runner` and ultra-slim
//! Player builds), `StudioSlot` is a zero-sized type (ZST) and zero lines of
//! `entelechy-studio` enter the binary.

#[cfg(feature = "studio")]
use std::time::{Duration, Instant};

use entelechy_session::play::{Placement, hud};

use super::overlays::InspectorOverlayRef;
#[cfg(feature = "studio")]
use super::overlays::{CmdOverlayKey, InspectorOverlayKey};
use super::{WindowHooks, WindowRunner};

#[cfg(feature = "studio")]
pub(super) struct StudioSlot {
    pub(super) mounted: bool,
    pub(super) cmd: crate::cmd::CommandPalette,
    pub(super) inspector: crate::inspector::Inspector,
    pub(super) cmd_overlay: Option<(CmdOverlayKey, hud::Panel)>,
    pub(super) inspector_overlay: Option<(InspectorOverlayKey, hud::Panel)>,
    pub(super) inspector_overlay_rev: u64,
    pub(super) inspector_uploaded_rev: u64,
    pub(super) inspector_dirty_rows: Option<(u32, u32)>,
    pub(super) frame_ms: Option<f32>,
    pub(super) ms_tick: Option<Instant>,
    pub(super) cursor: crate::inspector::InspectorCursor,
    pub(super) last_user_rev: u64,
}

#[cfg(not(feature = "studio"))]
pub(super) struct StudioSlot;

impl StudioSlot {
    pub(super) fn new(mounted: bool) -> Self {
        #[cfg(feature = "studio")]
        {
            Self {
                mounted,
                cmd: crate::cmd::CommandPalette::default(),
                inspector: crate::inspector::Inspector::default(),
                cmd_overlay: None,
                inspector_overlay: None,
                inspector_overlay_rev: 0,
                inspector_uploaded_rev: 0,
                inspector_dirty_rows: None,
                frame_ms: None,
                ms_tick: None,
                cursor: crate::inspector::InspectorCursor::Default,
                last_user_rev: 0,
            }
        }
        #[cfg(not(feature = "studio"))]
        {
            let _ = mounted;
            Self
        }
    }

    #[inline]
    pub(super) fn is_active(&self, standalone: bool) -> bool {
        #[cfg(feature = "studio")]
        {
            self.mounted && !standalone
        }
        #[cfg(not(feature = "studio"))]
        {
            let _ = standalone;
            false
        }
    }

    #[inline]
    pub(super) fn cmd_panel(&self, standalone: bool) -> Option<&hud::Panel> {
        #[cfg(feature = "studio")]
        if self.is_active(standalone) {
            return self.cmd_overlay.as_ref().map(|(_, p)| p);
        }
        let _ = standalone;
        None
    }

    #[inline]
    pub(super) fn inspector_panel(&self, standalone: bool) -> Option<&hud::Panel> {
        #[cfg(feature = "studio")]
        if self.is_active(standalone) {
            return self.inspector_overlay.as_ref().map(|(_, p)| p);
        }
        let _ = standalone;
        None
    }

    #[inline]
    pub(super) fn mark_inspector_uploaded(&mut self) {
        #[cfg(feature = "studio")]
        {
            self.inspector_uploaded_rev = self.inspector_overlay_rev;
        }
    }

    #[cfg(feature = "studio")]
    pub(super) fn record_inspector_partial_dirty(&mut self, dirty: (u32, u32)) {
        if self.inspector_uploaded_rev == self.inspector_overlay_rev {
            self.inspector_dirty_rows = Some(dirty);
        } else if let Some((a0, a1)) = self.inspector_dirty_rows {
            // Merge into still-pending partial upload so a narrower fast-path tick
            // never clobbers an un-uploaded footer or wider canvas row band.
            self.inspector_dirty_rows = Some((a0.min(dirty.0), a1.max(dirty.1)));
        }
        // If `inspector_dirty_rows` is `None` while `uploaded_rev != overlay_rev`,
        // a full upload is still pending — preserve `None` so every row uploads!
        self.inspector_overlay_rev = self.inspector_overlay_rev.wrapping_add(1).max(1);
    }

    #[inline]
    pub(super) fn inspector_ref(&self, standalone: bool) -> Option<InspectorOverlayRef<'_>> {
        #[cfg(feature = "studio")]
        if self.is_active(standalone) {
            return self
                .inspector_overlay
                .as_ref()
                .map(|(_, panel)| InspectorOverlayRef {
                    panel,
                    rev: self.inspector_overlay_rev,
                    dirty_rows: self.inspector_dirty_rows,
                });
        }
        let _ = standalone;
        None
    }

    #[inline]
    pub(super) fn cmd_rev(&self, standalone: bool) -> u64 {
        #[cfg(feature = "studio")]
        if self.is_active(standalone) {
            return self.cmd.revision();
        }
        let _ = standalone;
        0
    }

    #[inline]
    pub(super) fn insp_rev(&self, standalone: bool) -> u64 {
        #[cfg(feature = "studio")]
        if self.is_active(standalone) {
            return self.inspector_overlay_rev;
        }
        let _ = standalone;
        0
    }

    #[inline]
    pub(super) fn insp_open(&self, standalone: bool) -> bool {
        #[cfg(feature = "studio")]
        {
            self.is_active(standalone) && self.inspector.is_open()
        }
        #[cfg(not(feature = "studio"))]
        {
            let _ = standalone;
            false
        }
    }

    #[inline]
    pub(super) fn cmd_open(&self, standalone: bool) -> bool {
        #[cfg(feature = "studio")]
        {
            self.is_active(standalone) && self.cmd.is_open()
        }
        #[cfg(not(feature = "studio"))]
        {
            let _ = standalone;
            false
        }
    }

    #[inline]
    pub(super) fn scene_viewport(
        &self,
        standalone: bool,
        win_w: u32,
        win_h: u32,
        scale_px: u32,
    ) -> Placement {
        #[cfg(feature = "studio")]
        if self.is_active(standalone) {
            return self.inspector.scene_viewport(win_w, win_h, scale_px);
        }
        let _ = (standalone, scale_px);
        Placement {
            x: 0,
            y: 0,
            width: win_w,
            height: win_h,
        }
    }

    #[inline]
    pub(super) fn stage_viewport(
        &self,
        standalone: bool,
        win_w: u32,
        win_h: u32,
        scale_px: u32,
    ) -> Placement {
        #[cfg(feature = "studio")]
        if self.is_active(standalone) {
            return self.inspector.stage_viewport(win_w, win_h, scale_px);
        }
        let _ = (standalone, scale_px);
        Placement {
            x: 0,
            y: 0,
            width: win_w,
            height: win_h,
        }
    }

    #[inline]
    pub(super) fn on_scene_switch(&mut self) {
        #[cfg(feature = "studio")]
        {
            self.cmd_overlay = None;
            self.inspector_overlay = None;
            self.inspector_dirty_rows = None;
            self.inspector.on_scene_switch();
        }
    }

    #[inline]
    pub(super) fn cancel_drags(&mut self) {
        #[cfg(feature = "studio")]
        {
            self.inspector.cancel_drags();
        }
    }

    #[inline]
    pub(super) fn toast(&mut self, standalone: bool, message: impl Into<String>, is_error: bool) {
        #[cfg(feature = "studio")]
        if self.is_active(standalone) {
            self.cmd.show_toast(message, is_error);
        }
        #[cfg(not(feature = "studio"))]
        {
            let _ = (standalone, message, is_error);
        }
    }

    #[inline]
    pub(super) fn tick_toast(&mut self, standalone: bool) -> bool {
        #[cfg(feature = "studio")]
        if self.is_active(standalone) {
            return self.cmd.tick_toast();
        }
        let _ = standalone;
        false
    }

    #[inline]
    pub(super) fn record_frame_ms(&mut self, standalone: bool, elapsed_ms: f32) {
        #[cfg(feature = "studio")]
        if self.is_active(standalone) {
            let now = Instant::now();
            if !self.inspector.is_ui_gesture_active()
                && self
                    .ms_tick
                    .is_none_or(|t| now.duration_since(t) >= Duration::from_secs(1))
            {
                self.ms_tick = Some(now);
                self.frame_ms = Some(match self.frame_ms {
                    Some(prev) => prev * 0.65 + elapsed_ms * 0.35,
                    None => elapsed_ms,
                });
            }
        }
        #[cfg(not(feature = "studio"))]
        {
            let _ = (standalone, elapsed_ms);
        }
    }

    #[inline]
    pub(super) fn cursor_is_custom(&self, standalone: bool) -> bool {
        #[cfg(feature = "studio")]
        {
            self.is_active(standalone) && self.cursor != crate::inspector::InspectorCursor::Default
        }
        #[cfg(not(feature = "studio"))]
        {
            let _ = standalone;
            false
        }
    }

    #[inline]
    pub(super) fn reset_cursor(&mut self) {
        #[cfg(feature = "studio")]
        {
            self.cursor = crate::inspector::InspectorCursor::Default;
        }
    }

    #[inline]
    pub(super) fn wants_graph_animation(&self, standalone: bool) -> bool {
        #[cfg(feature = "studio")]
        {
            self.is_active(standalone) && self.inspector.wants_graph_animation()
        }
        #[cfg(not(feature = "studio"))]
        {
            let _ = standalone;
            false
        }
    }

    #[inline]
    pub(super) fn has_active_flash(&self, standalone: bool) -> bool {
        #[cfg(feature = "studio")]
        {
            self.is_active(standalone) && self.inspector.has_active_flash()
        }
        #[cfg(not(feature = "studio"))]
        {
            let _ = standalone;
            false
        }
    }

    #[inline]
    pub(super) fn clear_stale_cmd_overlay(&mut self) -> bool {
        #[cfg(feature = "studio")]
        if self.cmd_overlay.is_some() {
            self.cmd_overlay = None;
            return true;
        }
        false
    }
}

impl<H: WindowHooks> WindowRunner<H> {
    /// Whether the built-in Studio UI is currently mounted and active for this window.
    #[inline]
    pub fn studio_active(&self) -> bool {
        self.studio.is_active(self.play.is_standalone())
    }

    /// Whether the built-in Studio layer is mounted (ignoring standalone mode).
    #[inline]
    pub fn studio_mounted(&self) -> bool {
        #[cfg(feature = "studio")]
        {
            self.studio.mounted
        }
        #[cfg(not(feature = "studio"))]
        {
            false
        }
    }

    /// Mutable access to the mounted Studio [`crate::inspector::Inspector`].
    #[cfg(feature = "studio")]
    #[inline]
    pub fn inspector_mut(&mut self) -> &mut crate::inspector::Inspector {
        &mut self.studio.inspector
    }

    /// Mounts or unmounts the built-in Studio UI at runtime (`--minimal` / `Shift+F12`).
    pub fn set_studio_mounted(&mut self, mounted: bool) {
        #[cfg(feature = "studio")]
        {
            if self.play.is_standalone() || self.studio.mounted == mounted {
                return;
            }
            self.studio.mounted = mounted;
            if !mounted {
                self.studio.cmd.close();
                self.studio.inspector.cancel_drags();
                self.studio.cmd_overlay = None;
                self.studio.inspector_overlay = None;
                self.studio.inspector_dirty_rows = None;
                self.frozen_resize_dims = None;
                self.pen_overlay = None;
                self.stage_overlay = None;
                if self.studio.cursor != crate::inspector::InspectorCursor::Default {
                    self.studio.cursor = crate::inspector::InspectorCursor::Default;
                    if !self.pen_cursor_applied
                        && let Some(window) = &self.window
                    {
                        window.set_cursor(winit::window::CursorIcon::Default);
                    }
                }
                self.play.set_selected_node(None);
                self.play.set_telemetry_active(&mut self.session, false);
            } else {
                self.pen_overlay = None;
                self.stage_overlay = None;
            }
            self.play.wake();
            if let Some(window) = &self.window {
                window.request_redraw();
            }
        }
        #[cfg(not(feature = "studio"))]
        {
            let _ = mounted;
        }
    }

    #[inline]
    pub(super) fn studio_toast(&mut self, message: impl Into<String>, is_error: bool) {
        self.studio
            .toast(self.play.is_standalone(), message, is_error);
    }

    #[inline]
    pub(super) fn studio_render_stage_cmd(
        &self,
        win_w: u32,
        win_h: u32,
        scale_px: u32,
    ) -> Option<hud::Panel> {
        #[cfg(feature = "studio")]
        if self.studio_active() {
            return self
                .studio
                .cmd
                .render_panel(&self.session, win_w, win_h, scale_px);
        }
        let _ = (win_w, win_h, scale_px);
        None
    }
}
