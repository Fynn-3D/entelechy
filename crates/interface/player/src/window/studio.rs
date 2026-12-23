//! Optional Studio plugin slot (`StudioSlot`) embedded inside [`WindowRunner`].
//!
//! When the `studio` feature is enabled, `StudioSlot` wraps the unified
//! hardware-independent [`entelechy_studio::host::StudioHost`] shared verbatim
//! with WebAssembly (`entelechy-ffi`) and can be mounted or unmounted live
//! (`--minimal`, `--studio`, or `Shift+F12`).
//! When compiled without `studio` (standalone `entelechy-runner` and ultra-slim
//! Player builds), `StudioSlot` is a zero-sized type (ZST) and zero lines of
//! `entelechy-studio` enter the binary.

#[cfg(feature = "studio")]
use std::ops::{Deref, DerefMut};

use entelechy_session::play::{Placement, hud};

#[cfg(feature = "studio")]
use super::clock;
use super::overlays::InspectorOverlayRef;
use super::{WindowHooks, WindowRunner};

#[cfg(feature = "studio")]
pub(super) struct StudioSlot {
    pub(super) host: entelechy_studio::host::StudioHost,
}

#[cfg(not(feature = "studio"))]
pub(super) struct StudioSlot;

#[cfg(feature = "studio")]
impl Deref for StudioSlot {
    type Target = entelechy_studio::host::StudioHost;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.host
    }
}

#[cfg(feature = "studio")]
impl DerefMut for StudioSlot {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.host
    }
}

impl StudioSlot {
    pub(super) fn new(mounted: bool) -> Self {
        #[cfg(feature = "studio")]
        {
            Self {
                host: entelechy_studio::host::StudioHost::new(mounted),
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
            self.host.is_active(standalone)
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
        {
            self.host.cmd_panel(standalone)
        }
        #[cfg(not(feature = "studio"))]
        {
            let _ = standalone;
            None
        }
    }

    #[inline]
    pub(super) fn inspector_panel(&self, standalone: bool) -> Option<&hud::Panel> {
        #[cfg(feature = "studio")]
        {
            self.host.inspector_ref(standalone).map(|r| r.panel)
        }
        #[cfg(not(feature = "studio"))]
        {
            let _ = standalone;
            None
        }
    }

    #[inline]
    pub(super) fn mark_inspector_uploaded(&mut self) {
        #[cfg(feature = "studio")]
        {
            self.host.mark_inspector_uploaded();
        }
    }

    #[inline]
    pub(super) fn inspector_ref(&self, standalone: bool) -> Option<InspectorOverlayRef<'_>> {
        #[cfg(feature = "studio")]
        {
            self.host
                .inspector_ref(standalone)
                .map(|r| InspectorOverlayRef {
                    panel: r.panel,
                    rev: r.rev,
                    dirty_rows: r.dirty_rows,
                })
        }
        #[cfg(not(feature = "studio"))]
        {
            let _ = standalone;
            None
        }
    }

    #[inline]
    pub(super) fn cmd_rev(&self, standalone: bool) -> u64 {
        #[cfg(feature = "studio")]
        if self.is_active(standalone) {
            return self.host.cmd.revision();
        }
        let _ = standalone;
        0
    }

    #[inline]
    pub(super) fn insp_rev(&self, standalone: bool) -> u64 {
        #[cfg(feature = "studio")]
        if self.is_active(standalone) {
            return self.host.inspector_overlay_rev();
        }
        let _ = standalone;
        0
    }

    #[inline]
    pub(super) fn insp_open(&self, standalone: bool) -> bool {
        #[cfg(feature = "studio")]
        {
            self.is_active(standalone) && self.host.inspector.is_open()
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
            self.is_active(standalone) && self.host.cmd.is_open()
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
        {
            self.host.scene_viewport(standalone, win_w, win_h, scale_px)
        }
        #[cfg(not(feature = "studio"))]
        {
            let _ = (standalone, scale_px);
            Placement {
                x: 0,
                y: 0,
                width: win_w,
                height: win_h,
            }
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
        {
            self.host.stage_viewport(standalone, win_w, win_h, scale_px)
        }
        #[cfg(not(feature = "studio"))]
        {
            let _ = (standalone, scale_px);
            Placement {
                x: 0,
                y: 0,
                width: win_w,
                height: win_h,
            }
        }
    }

    #[inline]
    pub(super) fn on_scene_switch(&mut self) {
        #[cfg(feature = "studio")]
        {
            self.host.on_scene_switch();
        }
    }

    #[inline]
    pub(super) fn cancel_drags(&mut self) {
        #[cfg(feature = "studio")]
        {
            self.host.inspector.cancel_drags();
        }
    }

    #[inline]
    pub(super) fn toast(&mut self, standalone: bool, message: impl Into<String>, is_error: bool) {
        #[cfg(feature = "studio")]
        if self.is_active(standalone) {
            self.host.cmd.show_toast(message, is_error);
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
            return self.host.cmd.tick_toast();
        }
        let _ = standalone;
        false
    }

    #[inline]
    pub(super) fn record_frame_ms(&mut self, standalone: bool, elapsed_ms: f32) {
        #[cfg(feature = "studio")]
        if self.is_active(standalone) {
            self.host.record_frame_ms(elapsed_ms, clock());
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
            self.is_active(standalone)
                && self.host.cursor() != crate::inspector::InspectorCursor::Default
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
            self.host.reset_cursor();
        }
    }

    #[inline]
    pub(super) fn wants_graph_animation(&self, standalone: bool) -> bool {
        #[cfg(feature = "studio")]
        {
            self.is_active(standalone) && self.host.inspector.wants_graph_animation()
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
            self.is_active(standalone) && self.host.inspector.has_active_flash()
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
        {
            self.host.clear_stale_cmd_overlay()
        }
        #[cfg(not(feature = "studio"))]
        {
            false
        }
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
            self.studio.host.mounted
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
        &mut self.studio.host.inspector
    }

    /// Mounts or unmounts the built-in Studio UI at runtime (`--minimal` / `Shift+F12`).
    pub fn set_studio_mounted(&mut self, mounted: bool) {
        #[cfg(feature = "studio")]
        {
            if self.play.is_standalone() {
                return;
            }
            let had_custom_cursor =
                self.studio.host.cursor() != crate::inspector::InspectorCursor::Default;
            if !self
                .studio
                .host
                .set_mounted(mounted, &mut self.session, &mut self.play)
            {
                return;
            }
            if !mounted {
                self.frozen_resize_dims = None;
                self.pen_overlay = None;
                self.stage_overlay = None;
                if had_custom_cursor
                    && !self.pen_cursor_applied
                    && let Some(window) = &self.window
                {
                    window.set_cursor(winit::window::CursorIcon::Default);
                }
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
                .host
                .cmd
                .render_panel(&self.session, win_w, win_h, scale_px);
        }
        let _ = (win_w, win_h, scale_px);
        None
    }
}
