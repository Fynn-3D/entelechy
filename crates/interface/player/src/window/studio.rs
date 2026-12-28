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

use entelechy_stage::{Placement, Play};

#[cfg(feature = "studio")]
use super::clock;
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
    pub(super) fn set_fullscreen(&mut self, fullscreen: bool) {
        #[cfg(feature = "studio")]
        {
            self.host.set_fullscreen(fullscreen);
        }
        #[cfg(not(feature = "studio"))]
        {
            let _ = fullscreen;
        }
    }

    #[inline]
    pub(super) fn wants_text_input(&self, standalone: bool) -> bool {
        #[cfg(feature = "studio")]
        {
            self.host.wants_text_input(standalone)
        }
        #[cfg(not(feature = "studio"))]
        {
            let _ = standalone;
            false
        }
    }

    #[inline]
    pub(super) fn show_toast(&mut self, standalone: bool, msg: &str, err: bool) {
        #[cfg(feature = "studio")]
        if self.is_active(standalone) {
            self.host.cmd.show_toast(msg, err);
        }
        #[cfg(not(feature = "studio"))]
        {
            let _ = (standalone, msg, err);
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
    pub(super) fn insp_rev(&self, standalone: bool) -> u64 {
        #[cfg(feature = "studio")]
        if self.is_active(standalone) {
            return self.host.inspector_overlay_rev();
        }
        let _ = standalone;
        0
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
    pub(super) fn pen_has_mark_label(&self) -> bool {
        #[cfg(feature = "studio")]
        {
            self.host.pen_has_mark_label()
        }
        #[cfg(not(feature = "studio"))]
        {
            false
        }
    }

    #[inline]
    pub(super) fn frozen_resize_dims(&self) -> Option<[f32; 2]> {
        #[cfg(feature = "studio")]
        {
            self.host.frozen_resize_dims()
        }
        #[cfg(not(feature = "studio"))]
        {
            None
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
    pub(super) fn on_scene_switch(&mut self) {
        #[cfg(feature = "studio")]
        {
            self.host.on_scene_switch();
        }
    }

    #[inline]
    pub(super) fn clear_pointer_capture(&mut self) {
        #[cfg(feature = "studio")]
        {
            self.host.clear_pointer_capture();
        }
    }

    #[inline]
    pub(super) fn on_release(&mut self, play: &mut Play) {
        #[cfg(feature = "studio")]
        {
            self.host.on_release(play);
        }
        #[cfg(not(feature = "studio"))]
        {
            let _ = play;
        }
    }

    #[inline]
    pub(super) fn on_cursor_left(&mut self, play: &mut Play) {
        #[cfg(feature = "studio")]
        {
            self.host.on_cursor_left(play);
        }
        #[cfg(not(feature = "studio"))]
        {
            let _ = play;
        }
    }

    #[inline]
    pub(super) fn set_modifiers(&mut self, shift: bool, ctrl: bool, alt: bool, meta: bool) {
        #[cfg(feature = "studio")]
        {
            self.host.set_modifiers(shift, ctrl, alt, meta);
        }
        #[cfg(not(feature = "studio"))]
        {
            let _ = (shift, ctrl, alt, meta);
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

    #[cfg(feature = "studio")]
    #[inline]
    pub(super) fn cursor_is_custom(&self, standalone: bool) -> bool {
        self.is_active(standalone)
            && self.host.cursor() != crate::inspector::InspectorCursor::Default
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
    pub(super) fn wants_seam_breathing(&self, standalone: bool) -> bool {
        #[cfg(feature = "studio")]
        {
            self.is_active(standalone) && self.host.inspector.wants_seam_breathing()
        }
        #[cfg(not(feature = "studio"))]
        {
            let _ = standalone;
            false
        }
    }

    #[inline]
    pub(super) fn backdrop_transform(
        &self,
        standalone: bool,
    ) -> entelechy_stage::BackdropTransform {
        #[cfg(feature = "studio")]
        {
            self.host.backdrop_transform(standalone)
        }
        #[cfg(not(feature = "studio"))]
        {
            let _ = standalone;
            entelechy_stage::BackdropTransform::IDENTITY
        }
    }

    #[inline]
    pub(super) fn tick_backdrop(&mut self, standalone: bool) -> bool {
        #[cfg(feature = "studio")]
        {
            self.host.tick_backdrop(standalone)
        }
        #[cfg(not(feature = "studio"))]
        {
            let _ = standalone;
            false
        }
    }

    #[inline]
    pub(super) fn sample_probe_if_due(
        &mut self,
        standalone: bool,
        session: &mut entelechy_session::Session,
        play: &Play,
        handle: entelechy_kernel::Handle,
    ) -> bool {
        #[cfg(feature = "studio")]
        {
            self.host
                .sample_probe_if_due(standalone, session, play, handle, clock())
        }
        #[cfg(not(feature = "studio"))]
        {
            let _ = (standalone, session, play, handle);
            false
        }
    }

    #[inline]
    pub(super) fn sample_field_scope_if_due(
        &mut self,
        standalone: bool,
        session: &mut entelechy_session::Session,
        play: &Play,
    ) -> bool {
        #[cfg(feature = "studio")]
        {
            self.host
                .sample_field_scope_if_due(standalone, session, play, clock())
        }
        #[cfg(not(feature = "studio"))]
        {
            let _ = (standalone, session, play);
            false
        }
    }

    #[inline]
    pub(super) fn take_backdrop_changed(&mut self, standalone: bool) -> bool {
        #[cfg(feature = "studio")]
        {
            self.is_active(standalone) && self.host.take_backdrop_changed()
        }
        #[cfg(not(feature = "studio"))]
        {
            let _ = standalone;
            false
        }
    }

    #[inline]
    pub(super) fn compare_branches(&self, standalone: bool) -> Option<(String, String)> {
        #[cfg(feature = "studio")]
        if self.is_active(standalone) {
            return self
                .host
                .compare
                .branches()
                .map(|(a, b)| (a.to_owned(), b.to_owned()));
        }
        let _ = standalone;
        None
    }

    #[cfg(feature = "studio")]
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub(super) fn sample_probe_compare_if_due(
        &mut self,
        standalone: bool,
        session: &mut entelechy_session::Session,
        play: &Play,
        vp: Placement,
        left: (Option<entelechy_kernel::Handle>, &str),
        right: (Option<entelechy_kernel::Handle>, &str),
    ) -> bool {
        self.host
            .sample_probe_compare_if_due(standalone, session, play, vp, left, right, clock())
    }

    #[cfg(feature = "studio")]
    #[inline]
    pub(super) fn compare_split_clips(
        &self,
        standalone: bool,
        vp: Placement,
    ) -> (Placement, Placement) {
        if self.is_active(standalone) {
            return self.host.compare.split_clips(vp);
        }
        (vp, Placement::default())
    }

    #[cfg(feature = "studio")]
    #[inline]
    pub(super) fn update_compare_meta(
        &mut self,
        standalone: bool,
        left: (String, f64),
        right: (String, f64),
    ) {
        if self.is_active(standalone) {
            self.host.compare.update_meta(left, right);
        }
    }

    #[cfg(feature = "studio")]
    #[inline]
    pub(super) fn close_compare(&mut self) {
        self.host.compare.close();
    }

    #[inline]
    pub(super) fn is_backdrop_gliding(&self, standalone: bool) -> bool {
        #[cfg(feature = "studio")]
        {
            self.is_active(standalone) && self.host.is_backdrop_gliding()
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

    #[cfg(feature = "software-blit")]
    pub(super) fn stamp_cpu_pixels(
        &self,
        play: &Play,
        standalone: bool,
        pixels: &mut [u32],
        width: u32,
        height: u32,
    ) {
        #[cfg(feature = "studio")]
        {
            self.host
                .stamp_cpu_pixels(play, standalone, pixels, width, height);
        }
        #[cfg(not(feature = "studio"))]
        {
            let _ = standalone;
            use entelechy_stage::hud;
            if let Some(mark) = play.active_reticle() {
                hud::stamp_reticle(mark, pixels, width, height);
            }
            if let Some(panel) = play.panel() {
                hud::stamp(panel, pixels, width, height);
            }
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
            if !self
                .studio
                .host
                .set_mounted(mounted, &mut self.session, &mut self.play)
            {
                return;
            }
            self.sync_inspector_cursor();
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
}
