//! Self-hosted Entelechy Shell mounting over the C / WebAssembly ABI
//! (`#[cfg(feature = "full")]`).
//!
//! Shares the target session's [`entelechy_session::Warm`] backend so `= stage`
//! hands target GPU/Host pictures to the Shell zero-copy — identical to desktop
//! `entelechy-player --shell`, while adding zero bytes to `slim` single-file
//! HTML exports.

use std::ffi::{c_char, c_int};
use std::path::Path;
use std::sync::Arc;

use entelechy_kernel::Handle;
use entelechy_protocol::shell::{ShellBridge, ShellStepOutcome, TargetMeta};
use entelechy_stage::{Placement, Play, View};

use crate::{EntelechyFiles, EntelechySession, Held, clock, enter, guarded, text};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ShellPointerOwner {
    Shell,
    Target,
}

/// Active self-hosted Shell mounted over a live FFI/WASM [`Held`] session.
pub(crate) struct ShellHost {
    pub(crate) bridge: ShellBridge,
    pub(crate) play: Play,
    /// Last picture handle rendered inside `bridge.session()`.
    pub(crate) shown: Option<Handle>,
    pub(crate) pointer_owner: Option<ShellPointerOwner>,
    pub(crate) buttons_down: u8,
    pub(crate) cursor_kind: u8,
}

impl ShellHost {
    pub(crate) fn is_active(&self) -> bool {
        self.bridge.is_active()
    }

    /// Whether an active, prepared Shell needs a frame even while the target
    /// world is resting (either its first composite hasn't rendered yet, or it
    /// received fresh OS/resize/protocol input).
    pub(crate) fn needs_frame(&self) -> bool {
        self.bridge.is_active()
            && self.bridge.session().graph().is_some()
            && (self.shown.is_none() || !self.play.resting())
    }

    pub(crate) fn reset_input(&mut self) {
        self.pointer_owner = None;
        self.buttons_down = 0;
        self.cursor_kind = 0;
        self.play.release_all();
    }
}

impl Held {
    /// Evaluates one Shell frame over `target_picture` when an active Shell is
    /// mounted, updating `shell.shown`, `shell.cursor_kind`, and waking target
    /// playback on mutations or viewport changes.
    pub(crate) fn step_shell(
        &mut self,
        full_view: View,
        target_view: View,
        target_picture: Option<Handle>,
        world_size: (u32, u32),
    ) -> Option<Handle> {
        let shell = self.shell.as_mut()?;
        if !shell.bridge.is_active() {
            shell.shown = None;
            shell.cursor_kind = 0;
            return None;
        }
        // In WebAssembly turn-based loading, wait quietly until `entelechy_play_turn`
        // finishes loading the Shell's initial graph instead of triggering fallback.
        // Once the graph is live, newly queued background prepares (e.g. when a large
        // target world pushes a previously `few` kernel onto the GPU) must never
        // freeze Shell rendering: pump one turn gently and continue stepping live.
        if shell.bridge.session().graph().is_none() && shell.bridge.preparing_left() > 0 {
            return None;
        }
        if shell.bridge.preparing_left() > 0 {
            let _ = shell.bridge.sync_turn();
        }
        let win_w = full_view.window[0].round().max(1.0) as u32;
        let win_h = full_view.window[1].round().max(1.0) as u32;
        shell.play.landed(
            Some(Placement {
                x: 0,
                y: 0,
                width: win_w,
                height: win_h,
            }),
            (win_w, win_h),
        );
        let shell_ctx = shell.play.take_shell_context(full_view);
        let meta = TargetMeta {
            paused: self.play.paused(),
            time: self.play.time() as f32,
            fps: self.play.fps(),
            frame_ms: self.play.frame_ms(),
            cpu_ms: self.play.cpu_ms(),
            gpu_ms: self.play.gpu_ms(),
            wait_ms: self.play.wait_ms(),
            present_ms: self.play.present_ms(),
            world_size,
            status_line: self.play.status().to_owned(),
        };
        let prev_vp = shell.bridge.route().viewport;
        match shell.bridge.step(
            &mut self.session,
            Some(&mut self.play),
            target_view,
            target_picture,
            &shell_ctx,
            meta,
        ) {
            ShellStepOutcome::Rendered {
                picture, mutated, ..
            } => {
                let route = shell.bridge.route();
                shell.shown = Some(picture);
                shell.cursor_kind = route.cursor;
                if mutated || route.viewport != prev_vp {
                    self.play.wake();
                }
                Some(picture)
            }
            ShellStepOutcome::Fallback { new_error } => {
                shell.shown = None;
                shell.cursor_kind = 0;
                if let Some(err) = new_error {
                    self.play.say(format!("shell fallback: {err}"));
                }
                None
            }
            ShellStepOutcome::Inactive => {
                shell.shown = None;
                shell.cursor_kind = 0;
                None
            }
        }
    }

    /// Computes target world placement when docked inside the Shell's `to stage`
    /// viewport, falling back to `fallback` when running full-canvas.
    pub(crate) fn shell_target_placement(
        &self,
        world_size: (u32, u32),
        fallback: Option<Placement>,
    ) -> Option<Placement> {
        let shell = self.shell.as_ref()?;
        if !shell.bridge.is_active() {
            return fallback;
        }
        shell
            .bridge
            .route()
            .viewport
            .map(|[vx, vy, vw, vh]| {
                let vp_w = vw.max(1.0).round() as u32;
                let vp_h = vh.max(1.0).round() as u32;
                let inner = entelechy_stage::placement(world_size.0, world_size.1, vp_w, vp_h);
                Placement {
                    x: (vx.max(0.0).round() as u32).saturating_add(inner.x),
                    y: (vy.max(0.0).round() as u32).saturating_add(inner.y),
                    width: inner.width,
                    height: inner.height,
                }
            })
            .or(fallback)
    }

    /// Routes pointer position through an active Shell, matching desktop Player.
    pub(crate) fn shell_route_pointer(&mut self, x: f32, y: f32) {
        if let Some(shell) = &mut self.shell
            && shell.is_active()
        {
            if shell.pointer_owner != Some(ShellPointerOwner::Target) {
                shell.play.pointer(x, y);
            }
            let route = shell.bridge.route();
            if !route.capture_pointer || shell.pointer_owner == Some(ShellPointerOwner::Target) {
                self.play.pointer(x, y);
            }
            return;
        }
        self.play.pointer(x, y);
    }

    /// Routes pointer button transitions through an active Shell with drag-owner
    /// latching so drags never slip across the Shell/Target boundary.
    pub(crate) fn shell_route_button(&mut self, which: u8, held: bool) -> bool {
        let Some(shell) = &mut self.shell else {
            return false;
        };
        if !shell.is_active() || self.session.stage_is_active() {
            return false;
        }
        let route = shell.bridge.route();
        let bit = 1u8.checked_shl(u32::from(which)).unwrap_or(0);
        if held {
            if shell.buttons_down == 0 {
                shell.pointer_owner = Some(if route.capture_pointer {
                    ShellPointerOwner::Shell
                } else {
                    ShellPointerOwner::Target
                });
            }
            shell.buttons_down |= bit;
        } else {
            shell.buttons_down &= !bit;
        }
        let owner = shell.pointer_owner.unwrap_or(if route.capture_pointer {
            ShellPointerOwner::Shell
        } else {
            ShellPointerOwner::Target
        });
        if shell.buttons_down == 0 {
            shell.pointer_owner = None;
        }
        if owner == ShellPointerOwner::Shell {
            shell.play.button(which, held);
            if !held {
                self.play.button(which, false);
            }
            return true;
        }
        false
    }

    /// Routes scroll wheel events through an active Shell.
    pub(crate) fn shell_route_wheel(&mut self, x: f32, y: f32) -> bool {
        if let Some(shell) = &mut self.shell
            && shell.is_active()
            && shell.bridge.route().capture_pointer
        {
            shell.play.wheel(x, y);
            return true;
        }
        false
    }

    /// Routes keyboard press/release events through an active Shell (including
    /// `F12` live Shell overlay toggle).
    pub(crate) fn shell_route_key(&mut self, name: &str, down: bool) -> bool {
        if let Some(shell) = &mut self.shell {
            if name == "F12" {
                if down {
                    let active = shell.bridge.toggle();
                    shell.reset_input();
                    if !active {
                        shell.shown = None;
                    }
                    shell.play.wake();
                    self.play.wake();
                }
                return true;
            }
            if shell.is_active() && shell.bridge.route().capture_keyboard {
                shell.play.key(shell.bridge.session_mut(), name, down);
                if !down {
                    self.play.key(&mut self.session, name, false);
                }
                return true;
            }
        }
        false
    }

    /// Routes typed characters through an active Shell when it owns keyboard focus.
    pub(crate) fn shell_route_typed(&mut self, typed: &str) -> bool {
        if let Some(shell) = &mut self.shell
            && shell.is_active()
            && shell.bridge.route().capture_keyboard
        {
            shell.play.typed(typed);
            return true;
        }
        false
    }

    /// Synchronizes held modifier keys into any mounted Shell.
    pub(crate) fn shell_sync_modifiers(&mut self, shift: bool, ctrl: bool, alt: bool, meta: bool) {
        if let Some(shell) = &mut self.shell {
            shell.play.modifiers(shift, ctrl, alt, meta);
        }
    }

    /// Releases held Shell keys and pointer buttons on blur/focus loss.
    pub(crate) fn shell_release_all(&mut self) {
        if let Some(shell) = &mut self.shell {
            shell.reset_input();
        }
    }
}

/// Mounts a self-hosted Entelechy Shell scene (`scene`, resolved inside `files`
/// when non-NULL or from the environment/disk when NULL) over `session`,
/// sharing the session's [`entelechy_session::Warm`] backend for zero-copy
/// `= stage` frame handoff.
///
/// Returns 0 on success, or -1 with `entelechy_error()` set on failure.
///
/// # Safety
/// `session` is a live session; `files` is NULL or a live `EntelechyFiles`;
/// `scene` is a NUL-terminated UTF-8 path string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_shell_attach(
    session: *mut EntelechySession,
    files: *mut EntelechyFiles,
    scene: *const c_char,
) -> c_int {
    let Some(mut s) = (unsafe { enter(session) }) else {
        return -1;
    };
    let scene = unsafe { text(scene) }.map(str::to_owned);
    let store: Arc<dyn entelechy_session::Store> = match unsafe { files.as_ref() } {
        Some(f) => f.files.clone(),
        None => entelechy_session::SessionOptions::from_environment().store(),
    };
    let turns = cfg!(all(target_arch = "wasm32", target_os = "unknown"));
    guarded(&mut s, |s| {
        s.clear();
        let Some(scene) = scene.as_deref().filter(|p| !p.is_empty()) else {
            return s.fail("entelechy_shell_attach needs a scene path");
        };
        let Some(warm) = s.warm.as_ref() else {
            return s.fail("this session has no shared Warm backend for mounting a Shell");
        };
        let bridge = match ShellBridge::open_on_warm_with_turns(
            warm,
            store,
            Path::new(scene),
            None,
            turns,
        ) {
            Ok(bridge) => bridge,
            Err(why) => return s.fail(why),
        };
        let mut play = Play::new(clock);
        play.set_standalone(true);
        play.wake();
        s.shell = Some(ShellHost {
            bridge,
            play,
            shown: None,
            pointer_owner: None,
            buttons_down: 0,
            cursor_kind: 0,
        });
        s.blank_stage_sig = None;
        s.play.wake();
        0
    })
}

/// Mounts a signed Post-Quantum `.entc` World Capsule (`data[..len]`) as a
/// self-hosted Shell cartridge over `session`, verifying its cryptographic
/// signature and enforcing the zero-trust sandbox policy while sharing the
/// session's [`entelechy_session::Warm`] backend for zero-copy `= stage` handoff.
///
/// Returns 0 on success, or -1 with `entelechy_error()` set on failure.
///
/// # Safety
/// `session` is a live session; `data` points to `len` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_shell_attach_capsule(
    session: *mut EntelechySession,
    data: *const u8,
    len: usize,
) -> c_int {
    let Some(mut s) = (unsafe { enter(session) }) else {
        return -1;
    };
    let bytes = if data.is_null() || len == 0 {
        None
    } else {
        Some(unsafe { std::slice::from_raw_parts(data, len) })
    };
    let turns = cfg!(all(target_arch = "wasm32", target_os = "unknown"));
    guarded(&mut s, |s| {
        s.clear();
        let Some(bytes) = bytes else {
            return s.fail("entelechy_shell_attach_capsule needs non-empty capsule bytes");
        };
        if !entelechy_session::capsule::is_capsule_bytes(bytes) {
            return s.fail("entelechy_shell_attach_capsule needs a signed .entc capsule");
        }
        let Some(warm) = s.warm.as_ref() else {
            return s.fail("this session has no shared Warm backend for mounting a Shell");
        };
        let bridge = match ShellBridge::open_capsule_on_warm_with_turns(
            warm,
            bytes,
            &entelechy_session::capsule::SandboxPolicy::default(),
            turns,
        ) {
            Ok(bridge) => bridge,
            Err(why) => return s.fail(why),
        };
        let mut play = Play::new(clock);
        play.set_standalone(true);
        play.wake();
        s.shell = Some(ShellHost {
            bridge,
            play,
            shown: None,
            pointer_owner: None,
            buttons_down: 0,
            cursor_kind: 0,
        });
        s.blank_stage_sig = None;
        s.play.wake();
        0
    })
}

/// Detaches any mounted Shell from `session`, returning full viewport and input
/// ownership to the target world. Returns 0, or -1 for a NULL session.
///
/// # Safety
/// `session` is a live session.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_shell_detach(session: *mut EntelechySession) -> c_int {
    let Some(mut s) = (unsafe { enter(session) }) else {
        return -1;
    };
    guarded(&mut s, |s| {
        s.clear();
        s.shell = None;
        s.blank_stage_sig = None;
        s.play.wake();
        0
    })
}

/// Enables (`active != 0`) or disables (`active == 0`) the mounted Shell
/// overlay without unloading it (equivalent to `F12` on desktop Player).
/// Returns the new active state (`0` or `1`), or -1 when NULL or no Shell is attached.
///
/// # Safety
/// `session` is a live session.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_shell_set_active(
    session: *mut EntelechySession,
    active: c_int,
) -> c_int {
    let Some(mut s) = (unsafe { enter(session) }) else {
        return -1;
    };
    guarded(&mut s, |s| {
        s.clear();
        let Some(shell) = s.shell.as_mut() else {
            return s.fail("no Shell is attached to this session");
        };
        let next = active != 0;
        shell.bridge.set_active(next);
        shell.reset_input();
        if !next {
            shell.shown = None;
        }
        shell.play.wake();
        s.play.wake();
        next as c_int
    })
}

/// Whether a self-hosted Shell is attached and active on `session`: 1 or 0.
///
/// # Safety
/// `session` is NULL or a live session.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_shell_active(session: *const EntelechySession) -> c_int {
    unsafe { enter(session) }.is_some_and(|s| s.shell.as_ref().is_some_and(ShellHost::is_active))
        as c_int
}

/// System cursor hint emitted by an active Shell's `to stage` slot 6
/// (`0=Default, 1=Pointer, 2=Grab, 3=Grabbing, 4=EW, 5=NS, 6=Text, 7=Crosshair`),
/// or `0` when no Shell is active.
///
/// # Safety
/// `session` is NULL or a live session.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_shell_cursor(session: *const EntelechySession) -> c_int {
    unsafe { enter(session) }.map_or(0, |s| {
        s.shell
            .as_ref()
            .filter(|sh| sh.is_active())
            .map_or(0, |sh| c_int::from(sh.cursor_kind))
    })
}
