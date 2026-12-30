//! The shared play (`entelechy_stage`) through the C ABI. A host (a
//! page, say) hands in keys, pointer, wheel and pads, asks for a frame,
//! and shows the picture and plays the sound on its own devices. Key
//! meanings, pad mapping, the frame data line and replays belong to the
//! play.

#[cfg(feature = "full")]
use std::ffi::CStr;
use std::ffi::{CString, c_char, c_int};
#[cfg(feature = "full")]
use std::path::Path;

use entelechy_stage::{Frame, PadAxis, PadButton, PointerLook, View, hud};

use crate::{EntelechyField, EntelechySession, c_string, clock, enter, guarded, text};
#[cfg(feature = "full")]
use crate::{EntelechyFiles, OPEN_ERROR, Opening, opened};

#[cfg(feature = "full")]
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

#[cfg(feature = "full")]
fn panel_sig(pixels: &[u32]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64 ^ (pixels.len() as u64);
    let step = (pixels.len() / 64).max(1);
    for &p in pixels.iter().step_by(step) {
        h ^= u64::from(p);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

#[cfg(feature = "full")]
pub(crate) fn stage_overlay_panel(
    stage_frame: &entelechy_session::StageFrame,
    win_w: u32,
    win_h: u32,
    scale_px: u32,
) -> hud::Panel {
    let labels: Vec<String> = stage_frame
        .tiles
        .iter()
        .map(|tile| {
            let n = tile.index + 1;
            if tile.error.is_some() {
                format!("[{n}] {} · err", tile.branch)
            } else {
                format!("[{n}] {} · {:.1}ms", tile.branch, tile.frame_ms)
            }
        })
        .collect();
    let badges: Vec<hud::MultiverseTileBadge<'_>> = stage_frame
        .tiles
        .iter()
        .zip(labels.iter())
        .map(|(tile, label)| hud::MultiverseTileBadge {
            cell: tile.cell,
            label,
            focused: tile.focused,
            failed: tile.error.is_some(),
        })
        .collect();
    hud::multiverse_overlay(&badges, win_w, win_h, scale_px)
}

/// A pad button by its name in the header.
fn pad_button(name: &str) -> Option<PadButton> {
    Some(match name {
        "south" => PadButton::South,
        "east" => PadButton::East,
        "west" => PadButton::West,
        "north" => PadButton::North,
        "left_shoulder" => PadButton::LeftShoulder,
        "right_shoulder" => PadButton::RightShoulder,
        "left_thumb" => PadButton::LeftThumb,
        "right_thumb" => PadButton::RightThumb,
        "start" => PadButton::Start,
        "select" => PadButton::Select,
        "left" => PadButton::Left,
        "up" => PadButton::Up,
        "right" => PadButton::Right,
        "down" => PadButton::Down,
        _ => return None,
    })
}

/// A pad axis by its name in the header.
fn pad_axis(name: &str) -> Option<PadAxis> {
    Some(match name {
        "left_x" => PadAxis::LeftX,
        "left_y" => PadAxis::LeftY,
        "right_x" => PadAxis::RightX,
        "right_y" => PadAxis::RightY,
        "left_trigger" => PadAxis::LeftTrigger,
        "right_trigger" => PadAxis::RightTrigger,
        _ => return None,
    })
}

/// Opens the scene and library the replay at `replay` (a path among
/// `files`) names, and plays it: its inputs drive the frames until it
/// ends.
///
/// # Safety
/// `files` is a pointer `entelechy_files` returned, not freed yet; `replay`
/// and `backend` are NULL or NUL-terminated strings.
#[cfg(feature = "full")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_open_replay(
    files: *mut EntelechyFiles,
    replay: *const c_char,
    backend: *const c_char,
) -> *mut EntelechySession {
    let (Some(files), Some(replay)) = (unsafe { files.as_ref() }, unsafe { text(replay) }) else {
        OPEN_ERROR.with(|slot| {
            *slot.borrow_mut() = c_string("entelechy_open_replay needs files and a replay");
        });
        return std::ptr::null_mut();
    };
    let store: std::sync::Arc<dyn entelechy_session::Store> = files.files.clone();
    let backend = unsafe { text(backend) }.unwrap_or("jit");
    opened(Some(store), Opening::Replay(Path::new(replay)), backend)
}

/// A key by name (`a`, `ArrowLeft`, `F5`), pressed or released; 0 taken,
/// -1 when the session or the name cannot be read.
///
/// # Safety
/// `session` is a live session; `name` a NUL-terminated string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_play_key(
    session: *mut EntelechySession,
    name: *const c_char,
    down: c_int,
) -> c_int {
    let (Some(mut s), Some(name)) = (unsafe { enter(session) }, unsafe { text(name) }) else {
        return -1;
    };
    let name = name.to_owned();
    guarded(&mut s, |s| {
        #[cfg(feature = "full")]
        if s.shell_route_key(&name, down != 0) {
            return 0;
        }
        s.play.key(&mut s.session, &name, down != 0);
        0
    })
}

/// Characters typed: a key's own text, or what an input method commits.
/// They are what a scene's `typed()` reads, apart from the keys `key()`
/// reads; a front hands both for a key that writes a character. Returns
/// 0, or -1 when the session or the text cannot be read.
///
/// # Safety
/// `session` is a live session; `typed` a NUL-terminated UTF-8 string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_play_typed(
    session: *mut EntelechySession,
    typed: *const c_char,
) -> c_int {
    let (Some(mut s), Some(typed)) = (unsafe { enter(session) }, unsafe { text(typed) }) else {
        return -1;
    };
    let typed = typed.to_owned();
    guarded(&mut s, |s| {
        #[cfg(feature = "full")]
        if s.shell_route_typed(&typed) {
            return 0;
        }
        s.play.typed(&typed);
        0
    })
}

/// The pointer at `(x, y)` in the canvas's pixels.
///
/// # Safety
/// `session` is a live session.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_play_pointer(session: *mut EntelechySession, x: f32, y: f32) {
    if let Some(mut s) = unsafe { enter(session) } {
        #[cfg(feature = "full")]
        {
            s.last_pointer = (x, y);
            s.shell_route_pointer(x, y);
        }
        #[cfg(not(feature = "full"))]
        s.play.pointer(x, y);
    }
}

/// Moves the pointer by `(dx, dy)` canvas pixels without clamping to the
/// picture's edges, for a locked pointer turning without bound.
///
/// # Safety
/// `session` is a live session.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_play_pointer_moved(
    session: *mut EntelechySession,
    dx: f32,
    dy: f32,
) {
    if let Some(mut s) = unsafe { enter(session) } {
        s.play.move_pointer(dx, dy);
    }
}

/// Lets go of every held key and pointer button when a window or page
/// loses focus or pointer lock.
///
/// # Safety
/// `session` is a live session.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_play_release(session: *mut EntelechySession) {
    if let Some(mut s) = unsafe { enter(session) } {
        s.play.release_all();
        #[cfg(feature = "full")]
        s.shell_release_all();
    }
}

/// A pointer button, 0 left, 1 right, 2 middle.
///
/// # Safety
/// `session` is a live session.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_play_button(
    session: *mut EntelechySession,
    which: c_int,
    down: c_int,
) {
    if let (Some(mut s), Ok(which)) = (unsafe { enter(session) }, u8::try_from(which)) {
        #[cfg(feature = "full")]
        if s.shell_route_button(which, down != 0) {
            return;
        }
        #[cfg(feature = "full")]
        if which == 0
            && down != 0
            && s.session.stage_is_active()
            && s.last_pointer.0.is_finite()
            && s.last_pointer.1.is_finite()
            && s.last_pointer.0 >= 0.0
            && s.last_pointer.1 >= 0.0
            && let Some(stage_frame) = &s.stage_frame
        {
            let (cx, cy) = (s.last_pointer.0 as u32, s.last_pointer.1 as u32);
            if let Some(idx) = stage_frame.tiles.iter().position(|t| {
                let c = t.cell;
                cx >= c.x
                    && cy >= c.y
                    && cx < c.x.saturating_add(c.width)
                    && cy < c.y.saturating_add(c.height)
            }) && idx != s.session.stage_focused_index()
                && s.session.stage_focus_index(idx).is_ok()
            {
                s.blank_stage_sig = None;
                s.play.wake();
                return;
            }
        }
        s.play.button(which, down != 0);
    }
}

/// The wheel turned by `(x, y)` lines, y positive away from the user.
///
/// # Safety
/// `session` is a live session.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_play_wheel(session: *mut EntelechySession, x: f32, y: f32) {
    if let Some(mut s) = unsafe { enter(session) } {
        #[cfg(feature = "full")]
        if s.shell_route_wheel(x, y) {
            return;
        }
        s.play.wheel(x, y);
    }
}

/// A pad button by name, pressed or released; -1 for an unknown name.
///
/// # Safety
/// `session` is a live session; `name` a NUL-terminated string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_play_pad(
    session: *mut EntelechySession,
    name: *const c_char,
    down: c_int,
) -> c_int {
    let (Some(mut s), Some(button)) = (
        unsafe { enter(session) },
        unsafe { text(name) }.and_then(pad_button),
    ) else {
        return -1;
    };
    s.play.pad_button(button, down != 0);
    0
}

/// A pad axis by name at `value`, a stick's up positive; -1 for an
/// unknown name.
///
/// # Safety
/// `session` is a live session; `name` a NUL-terminated string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_play_axis(
    session: *mut EntelechySession,
    name: *const c_char,
    value: f32,
) -> c_int {
    let (Some(mut s), Some(axis)) = (
        unsafe { enter(session) },
        unsafe { text(name) }.and_then(pad_axis),
    ) else {
        return -1;
    };
    s.play.pad_axis(axis, value);
    0
}

/// Returns the canonical empty-stage `.esn` source shared with Native Rust
/// Player so browser hosts open the exact same live empty stage with zero
/// duplicated scene source.
#[cfg(feature = "full")]
#[unsafe(no_mangle)]
pub extern "C" fn entelechy_play_empty_stage_source() -> *const c_char {
    EMPTY_STAGE_CS.as_ptr()
}

/// Sets or clears the centered native Rust [`hud::StageCard`] rendered inside
/// the canvas (matching Native Rust Player's empty stage & boot card).
///
/// Passing `badge == NULL` clears the stage card. Passing `progress < 0.0`
/// displays the resting empty-stage card.
///
/// # Safety
/// `session` is a live session; `badge`, `title`, and `detail` are NULL or
/// NUL-terminated UTF-8 strings.
#[cfg(feature = "full")]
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
        s.blank_stage_sig = None;
        s.play.wake();
        0
    })
}

/// Updates held modifier key flags (`shift`, `ctrl`, `alt`, `meta`).
///
/// # Safety
/// `session` is a live session.
#[cfg(feature = "full")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_play_modifiers(
    session: *mut EntelechySession,
    shift: c_int,
    ctrl: c_int,
    alt: c_int,
    meta: c_int,
) {
    if let Some(mut s) = unsafe { enter(session) } {
        s.play.modifiers(shift != 0, ctrl != 0, alt != 0, meta != 0);
        s.shell_sync_modifiers(shift != 0, ctrl != 0, alt != 0, meta != 0);
    }
}

/// How many pads are connected, what `pads()` reads; a negative count
/// is none.
///
/// # Safety
/// `session` is a live session.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_play_pads(session: *mut EntelechySession, count: c_int) {
    if let Some(mut s) = unsafe { enter(session) } {
        s.play.pads_connected(count.max(0) as u32);
    }
}

/// One frame played on a `width` by `height` pixel window at `scale`, the
/// sound device at `rate` (zero without one). 0 shown, 1 waiting, -1
/// failed.
///
/// # Safety
/// `session` is a live session.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_play_frame(
    session: *mut EntelechySession,
    width: f32,
    height: f32,
    scale: f32,
    rate: f32,
) -> c_int {
    let Some(mut s) = (unsafe { enter(session) }) else {
        return -1;
    };
    let view = View {
        window: [width, height],
        scale,
        rate,
        queued: s.queued,
    };
    guarded(&mut s, |s| {
        s.clear();
        #[cfg(feature = "full")]
        let resized = {
            let resized = s.last_view != (width, height, scale);
            s.last_view = (width, height, scale);
            if resized && let Some(shell) = s.shell.as_mut() {
                shell.play.wake();
            }
            resized
        };
        #[cfg(feature = "full")]
        {
            if s.session.stage_is_active() {
                let win_w = width.round().max(1.0) as u32;
                let win_h = height.round().max(1.0) as u32;
                let (focused_ctx, base_ctx, sync_due) = s.play.take_stage_contexts(view);
                if sync_due {
                    for line in s.session.sync_lines() {
                        s.play.say(line);
                    }
                }
                let stage_frame = s.session.evaluate_stage_frame(
                    &focused_ctx,
                    &base_ctx,
                    win_w,
                    win_h,
                    view.scale,
                );
                *s.report.borrow_mut() = CString::default();
                s.last_report = stage_frame.focused_report.clone();
                if let Some(focused_tile) = stage_frame.tiles.get(stage_frame.focused_index) {
                    s.shown = focused_tile
                        .picture
                        .map(|pic| (pic, stage_frame.focused_sound));
                    s.sound_fresh = stage_frame.focused_sound.is_some();
                    if let Some(report) = &stage_frame.focused_report
                        && let Some(look) = s.play.pointer_look(&mut s.session, report)
                    {
                        s.pointer_look = Some(look);
                    }
                } else {
                    s.shown = None;
                    s.sound_fresh = false;
                }
                s.stage_frame = Some(stage_frame);
                return 0;
            }
            s.stage_frame = None;
        }
        #[cfg(feature = "full")]
        let target_view = s
            .shell
            .as_ref()
            .filter(|sh| sh.is_active())
            .map_or(view, |sh| sh.bridge.target_view(view));
        #[cfg(not(feature = "full"))]
        let target_view = view;
        s.sound_fresh = false;
        #[cfg(feature = "full")]
        if !resized
            && s.play.resting()
            && s.shell
                .as_ref()
                .is_some_and(crate::shell::ShellHost::is_active)
            && !s.play.poll_idle_sync(&mut s.session)
        {
            if s.shell
                .as_ref()
                .is_some_and(crate::shell::ShellHost::needs_frame)
            {
                let target_pic = s.shown.map(|(pic, _)| pic);
                let world_size = target_pic
                    .and_then(|h| s.session.runtime().host().image_size(h).ok())
                    .unwrap_or(s.picture.1);
                if s.step_shell(view, target_view, target_pic, world_size)
                    .is_some()
                {
                    s.blank_stage_sig = None;
                    return 0;
                }
            }
            return 1;
        }
        match s.play.frame(&mut s.session, target_view) {
            Frame::Wait => {
                #[cfg(feature = "full")]
                if s.shell
                    .as_ref()
                    .is_some_and(crate::shell::ShellHost::needs_frame)
                {
                    let target_pic = s.shown.map(|(pic, _)| pic);
                    let world_size = target_pic
                        .and_then(|h| s.session.runtime().host().image_size(h).ok())
                        .unwrap_or(s.picture.1);
                    if s.step_shell(view, target_view, target_pic, world_size)
                        .is_some()
                    {
                        s.blank_stage_sig = None;
                        return 0;
                    }
                }
                #[cfg(feature = "full")]
                if let Some(panel) = s.play.panel() {
                    let hud_sig = panel_sig(&panel.pixels);
                    let win_w = view.window[0].round().max(1.0) as u32;
                    let win_h = view.window[1].round().max(1.0) as u32;
                    let sig = (win_w, win_h, hud_sig);
                    if s.blank_stage_sig != Some(sig) {
                        s.blank_stage_sig = Some(sig);
                        return 0;
                    }
                    return 1;
                }
                1
            }
            Frame::Shown(shown) => {
                let display_handle = if s.session.is_picture(shown.picture) {
                    shown.picture
                } else {
                    s.session.picture_of(&shown.report).unwrap_or(shown.picture)
                };
                #[cfg(feature = "full")]
                {
                    s.blank_stage_sig = None;
                    *s.report.borrow_mut() = CString::default();
                    s.last_report = Some(shown.report.clone());
                }
                s.shown = Some((display_handle, shown.sound));
                s.sound_fresh = shown.sound.is_some();
                #[cfg(feature = "full")]
                let shell_cursor = {
                    if s.shell
                        .as_ref()
                        .is_some_and(crate::shell::ShellHost::is_active)
                    {
                        let world_size = s
                            .session
                            .runtime()
                            .host()
                            .image_size(display_handle)
                            .unwrap_or(s.picture.1);
                        let _ = s.step_shell(view, target_view, Some(display_handle), world_size);
                        s.shell.as_ref().map_or(0, |sh| sh.cursor_kind)
                    } else {
                        if let Some(shell) = s.shell.as_mut() {
                            shell.shown = None;
                            shell.cursor_kind = 0;
                        }
                        0
                    }
                };
                #[cfg(not(feature = "full"))]
                let shell_cursor = 0u8;
                if shell_cursor == 0
                    && let Some(look) = s.play.pointer_look(&mut s.session, &shown.report)
                {
                    s.pointer_look = Some(look);
                }
                0
            }
            Frame::Failed => {
                #[cfg(feature = "full")]
                if s.shell
                    .as_ref()
                    .is_some_and(crate::shell::ShellHost::is_active)
                {
                    let target_pic = s.shown.map(|(pic, _)| pic);
                    let world_size = target_pic
                        .and_then(|h| s.session.runtime().host().image_size(h).ok())
                        .unwrap_or(s.picture.1);
                    if s.step_shell(view, target_view, target_pic, world_size)
                        .is_some()
                    {
                        return 0;
                    }
                }
                let status = s.play.status().to_owned();
                s.fail(status)
            }
        }
    })
}

/// Draws the frame's picture from the GPU on the page's canvas with
/// element id `canvas`, the frame data line over it when F10 shows it.
///
/// # Safety
/// `session` is a live session; `canvas` a NUL-terminated string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_play_present(
    session: *mut EntelechySession,
    canvas: *const c_char,
) -> c_int {
    let (Some(mut s), Some(canvas)) = (unsafe { enter(session) }, unsafe { text(canvas) }) else {
        return -1;
    };
    let canvas = canvas.to_owned();
    guarded(&mut s, |s| {
        s.clear();
        #[cfg(feature = "full")]
        if s.stage_frame.is_some() {
            match s.present_stage_on(&canvas) {
                Ok(Some((placements, sizes))) => {
                    if let Some(stage_frame) = &s.stage_frame {
                        let focused_size = sizes
                            .get(stage_frame.focused_index)
                            .copied()
                            .unwrap_or((0, 0));
                        let placed = placements.get(stage_frame.focused_index).copied();
                        s.play.landed(placed, focused_size);
                    }
                    return 0;
                }
                Ok(None) => return 1,
                Err(message) => return s.fail(message),
            }
        }
        #[cfg(feature = "full")]
        if let Some(shell_pic) = s
            .shell
            .as_ref()
            .filter(|sh| sh.is_active())
            .and_then(|sh| sh.shown)
        {
            let started = clock();
            return match s.present_shell_on(&canvas, shell_pic) {
                Ok(Some((shell_placement, shell_size))) => {
                    let world_size = s
                        .shown
                        .and_then(|(h, _)| s.session.runtime().host().image_size(h).ok())
                        .unwrap_or(shell_size);
                    let target_placement = s.shell_target_placement(world_size, shell_placement);
                    let path = if shell_placement.is_some() {
                        "presented on the device"
                    } else {
                        "window not ready"
                    };
                    s.play
                        .placed(target_placement, world_size, path, false, clock() - started);
                    0
                }
                Ok(None) => 1,
                Err(message) => s.fail(message),
            };
        }
        let panel = s.play.panel().cloned();
        let reticle = s
            .play
            .active_reticle()
            .map(|m| entelechy_gpu::present::Reticle {
                x: m.x,
                y: m.y,
                radius: m.radius,
                alpha: m.alpha,
            });
        let overlay = match &panel {
            Some(panel) => Some(entelechy_gpu::present::Overlay {
                pixels: &panel.pixels,
                width: panel.width,
                height: panel.height,
                centered: panel.centered,
                origin: panel.origin,
                keyed: false,
                reticle,
            }),
            None => reticle.map(|reticle| entelechy_gpu::present::Overlay {
                pixels: &[],
                width: 0,
                height: 0,
                centered: false,
                origin: None,
                keyed: false,
                reticle: Some(reticle),
            }),
        };
        let Some((picture, _)) = s.shown else {
            #[cfg(feature = "full")]
            if overlay.is_some() {
                return match s.present_blank_on(&canvas, overlay) {
                    Ok(Some(())) => 0,
                    Ok(None) => 1,
                    Err(message) => s.fail(message),
                };
            }
            return 1;
        };
        let started = clock();
        match s.present_on(&canvas, picture, overlay) {
            Ok(Some((placement, size))) => {
                let path = if placement.is_some() {
                    "presented on the device"
                } else {
                    "window not ready"
                };
                s.play
                    .placed(placement, size, path, false, clock() - started);
                0
            }
            Ok(None) => 1,
            Err(message) => s.fail(message),
        }
    })
}

/// The frame's picture drawn on the CPU into a `width` by `height` window,
/// letterboxed, with the frame data line: `0x00RRGGBB`, row after row,
/// valid until the next call on the session. NULL with `entelechy_error()` set
/// on failure.
///
/// # Safety
/// `session` is a live session.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_play_pixels(
    session: *mut EntelechySession,
    width: u32,
    height: u32,
) -> *const u32 {
    let Some(mut s) = (unsafe { enter(session) }) else {
        return std::ptr::null();
    };
    let drawn = guarded(&mut s, |s| {
        s.clear();
        let started = clock();
        #[cfg(feature = "full")]
        let is_live_size = {
            let live_w = s.last_view.0.round().max(1.0) as u32;
            let live_h = s.last_view.1.round().max(1.0) as u32;
            (width == live_w && height == live_h) || live_w <= 1 || live_h <= 1
        };
        #[cfg(not(feature = "full"))]
        let is_live_size = true;
        #[cfg(feature = "full")]
        if let Some(stage_frame) = s.stage_frame.clone() {
            s.pixels.clear();
            s.pixels
                .resize(width as usize * height as usize, 0x000A_0B0E);
            let scaled_cells = (!is_live_size)
                .then(|| entelechy_session::stage_grid(stage_frame.tiles.len(), width, height).2);
            let mut placements = Vec::with_capacity(stage_frame.tiles.len());
            let mut sizes = vec![(0u32, 0u32); stage_frame.tiles.len()];
            for (idx, tile) in stage_frame.tiles.iter().enumerate() {
                let cell = scaled_cells
                    .as_ref()
                    .and_then(|c| c.get(idx).copied())
                    .unwrap_or(tile.cell);
                if let Some(handle) = tile.picture
                    && let Ok(image) = s.session.picture(handle)
                {
                    let (iw, ih) = (image.width(), image.height());
                    sizes[idx] = (iw, ih);
                    let placed = entelechy_stage::present_into(
                        image.pixels(),
                        iw,
                        ih,
                        cell,
                        width,
                        height,
                        &mut s.pixels,
                    );
                    placements.push(placed);
                } else {
                    placements.push(cell);
                }
            }
            if is_live_size {
                if let Some(mark) = s.play.active_reticle() {
                    hud::stamp_reticle(mark, &mut s.pixels, width, height);
                }
                let scale_px = s.last_view.2.round().max(1.0) as u32;
                let overlay_panel = stage_overlay_panel(&stage_frame, width, height, scale_px);
                if !overlay_panel.pixels.is_empty() {
                    hud::stamp_keyed(&overlay_panel, &mut s.pixels, width, height);
                }
                let focused_size = sizes
                    .get(stage_frame.focused_index)
                    .copied()
                    .unwrap_or((0, 0));
                let placed = placements.get(stage_frame.focused_index).copied();
                s.play.landed(placed, focused_size);
            }
            return 0;
        }
        #[cfg(feature = "full")]
        if let Some(shell_pic) = s
            .shell
            .as_ref()
            .filter(|sh| sh.is_active())
            .and_then(|sh| sh.shown)
        {
            let mut downloaded = false;
            if let Some(shell) = s.shell.as_mut()
                && let Ok(image) = shell.bridge.session_mut().picture(shell_pic)
            {
                s.picture = (image.pixels().to_vec(), (image.width(), image.height()));
                downloaded = true;
            }
            let (pixels, (shown_width, shown_height)) = &s.picture;
            s.pixels.clear();
            s.pixels.resize(width as usize * height as usize, 0);
            let shell_placement = entelechy_stage::present(
                pixels,
                *shown_width,
                *shown_height,
                width,
                height,
                &mut s.pixels,
            );
            if is_live_size {
                let world_size = s
                    .shown
                    .and_then(|(h, _)| s.session.runtime().host().image_size(h).ok())
                    .unwrap_or((*shown_width, *shown_height));
                let target_placement = s.shell_target_placement(world_size, Some(shell_placement));
                s.play.placed(
                    target_placement,
                    world_size,
                    "downloaded and blitted",
                    downloaded,
                    clock() - started,
                );
            }
            return 0;
        }
        // The picture read back; when it cannot be, the last is shown.
        let mut downloaded = false;
        if let Some((picture, _)) = s.shown
            && let Ok(image) = s.session.picture(picture)
        {
            s.picture = (image.pixels().to_vec(), (image.width(), image.height()));
            downloaded = true;
        }
        let (pixels, (shown_width, shown_height)) = &s.picture;
        s.pixels.clear();
        s.pixels.resize(width as usize * height as usize, 0);
        let placement = entelechy_stage::present(
            pixels,
            *shown_width,
            *shown_height,
            width,
            height,
            &mut s.pixels,
        );
        if is_live_size {
            if let Some(mark) = s.play.active_reticle() {
                hud::stamp_reticle(mark, &mut s.pixels, width, height);
            }
            if let Some(panel) = s.play.panel() {
                hud::stamp(panel, &mut s.pixels, width, height);
            }
            let size = (*shown_width, *shown_height);
            s.play.placed(
                Some(placement),
                size,
                "downloaded and blitted",
                downloaded,
                clock() - started,
            );
        }
        0
    });
    if drawn == 0 {
        s.pixels.as_ptr()
    } else {
        std::ptr::null()
    }
}

/// The sound block to hear now (one or two floats per sample frame): the
/// frame before's while frames overlap the device's, so hearing never waits
/// for the frame just made. 0 and `field` filled when there is one, 1 when
/// none, -1 with `entelechy_error()` set on failure.
///
/// # Safety
/// `session` is a live session; `field` points to an `EntelechyField` to fill.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_play_sound(
    session: *mut EntelechySession,
    field: *mut EntelechyField,
) -> c_int {
    let (Some(mut s), Some(field)) = (unsafe { enter(session) }, unsafe { field.as_mut() }) else {
        return -1;
    };
    guarded(&mut s, |s| {
        s.clear();
        if !s.sound_fresh {
            return 1;
        }
        s.sound_fresh = false;
        let Some((_, Some(sound))) = s.shown else {
            return 1;
        };
        let Ok(schema) = s.session.runtime().host().schema(sound) else {
            return 1;
        };
        let channels = schema.value_words();
        let values = entelechy_abi::Schema::new(schema.scalars().to_vec());
        let Some(words) = s.play.heard(&mut s.session, sound) else {
            return 1;
        };
        s.sound = words;
        s.schema = c_string(&values.to_string());
        let count = (s.sound.len() / channels.max(1)) as u32;
        *field = EntelechyField {
            words: s.sound.as_ptr(),
            width: count,
            height: 1,
            depth: 1,
            count,
            stride: channels as u32,
            shape: 0,
            pixels: 0,
            schema: s.schema.as_ptr(),
        };
        0
    })
}

/// The pointer's look when it changed since the last call: 0 and `look`
/// filled with the scene's picture (8-bit RGBA from the top row down,
/// valid until the next call, its hotspot the pixel it points with), 2
/// when the system's own pointer is back, 1 when it has not changed, -1
/// with `entelechy_error()` set on failure.
///
/// # Safety
/// `session` is a live session; `look` points to an `EntelechyPointer` to fill.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_play_pointer_look(
    session: *mut EntelechySession,
    look: *mut crate::EntelechyPointer,
) -> c_int {
    let (Some(mut s), Some(look)) = (unsafe { enter(session) }, unsafe { look.as_mut() }) else {
        return -1;
    };
    guarded(&mut s, |s| {
        s.clear();
        match s.pointer_look.take() {
            None => 1,
            Some(PointerLook::System) => 2,
            Some(PointerLook::Picture {
                width,
                height,
                rgba,
                hotspot,
            }) => {
                s.pointer_rgba = rgba;
                *look = crate::EntelechyPointer {
                    rgba: s.pointer_rgba.as_ptr(),
                    width,
                    height,
                    hotspot_x: hotspot.0,
                    hotspot_y: hotspot.1,
                };
                0
            }
        }
    })
}

/// Tells the play how many samples (per channel) the host's sound device
/// holds and has not yet played: what the next frame's `queued()` reads.
///
/// # Safety
/// `session` is a live session.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_play_sound_queued(session: *mut EntelechySession, samples: u32) {
    if let Some(mut s) = unsafe { enter(session) } {
        s.queued = samples;
    }
}

/// Reports the sound device open, as the host describes it, for the frame
/// data line.
///
/// # Safety
/// `session` is a live session; `description` a NUL-terminated string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_play_sound_opened(
    session: *mut EntelechySession,
    description: *const c_char,
) {
    if let (Some(mut s), Some(description)) =
        (unsafe { enter(session) }, unsafe { text(description) })
    {
        s.play.sound_opened(description);
    }
}

/// The play's messages since the last call, one per line (events,
/// failures, the preview, a replay's outcome); "" when none.
///
/// # Safety
/// `session` is a live session.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_play_said(session: *mut EntelechySession) -> *const c_char {
    let Some(mut s) = (unsafe { enter(session) }) else {
        return crate::EMPTY.as_ptr();
    };
    s.said = CString::new(s.play.said().join("\n").replace('\0', " ")).unwrap_or_default();
    s.said.as_ptr()
}

/// Whether a replay is playing: 1 or 0.
///
/// # Safety
/// `session` is NULL or a live session.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_play_replaying(session: *const EntelechySession) -> c_int {
    unsafe { enter(session) }.is_some_and(|s| s.play.replaying()) as c_int
}

/// Whether the play has settled to a fixed-point `0 Hz` snapshot where
/// further frames with no new input, resize or protocol mutation would
/// evaluate nothing: 1 or 0.
///
/// # Safety
/// `session` is NULL or a live session.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_play_resting(session: *const EntelechySession) -> c_int {
    unsafe { enter(session) }.is_some_and(|s| {
        let target_resting = s.play.resting();
        #[cfg(feature = "full")]
        let shell_resting = s
            .shell
            .as_ref()
            .is_none_or(|sh| !sh.needs_frame() && sh.bridge.preparing_left() == 0);
        #[cfg(not(feature = "full"))]
        let shell_resting = true;
        target_resting && shell_resting
    }) as c_int
}

/// Whether the loaded scene needs a compute GPU (`wgpu`) rather than WebGL2 or
/// a single-threaded processor fallback in a browser: 1 or 0.
///
/// # Safety
/// `session` is NULL or a live session.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_play_needs_gpu(session: *const EntelechySession) -> c_int {
    unsafe { enter(session) }.is_some_and(|s| s.session.needs_compute_gpu()) as c_int
}

/// Whether the session's main backend is a compute GPU (`wgpu`): 1 or 0.
///
/// # Safety
/// `session` is NULL or a live session.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_play_compute_gpu(session: *const EntelechySession) -> c_int {
    unsafe { enter(session) }.is_some_and(|s| s.session.runtime().has_compute_device()) as c_int
}

/// The active backend name (`"gpu"`, `"webgl2"`, `"jit"`, `"cpu"`), or `""` for
/// NULL. Safe to read even while another call is suspended inside `session`.
///
/// # Safety
/// `session` is NULL or a live session.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_play_backend(session: *const EntelechySession) -> *const c_char {
    match unsafe { session.as_ref() } {
        Some(session) => session.backend.as_ptr(),
        None => crate::EMPTY.as_ptr(),
    }
}

/// Live Kernel preparation progress and formatted status line (sharing
/// [`hud::loading_card`] with the native Player), writing progress in `0.0..=1.0`
/// to `out_progress` when non-NULL and returning the status string (valid until
/// the next `entelechy_play_loading` or `entelechy_close`). Safe to poll even
/// while `entelechy_play_turn` is suspended awaiting a browser Promise.
///
/// # Safety
/// `session` is NULL or a live session; `out_progress` is NULL or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_play_loading(
    session: *const EntelechySession,
    out_progress: *mut f32,
) -> *const c_char {
    let Some(session) = (unsafe { session.as_ref() }) else {
        if !out_progress.is_null() {
            unsafe { *out_progress = 0.0 };
        }
        return crate::EMPTY.as_ptr();
    };
    let rendered = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        hud::loading_card("", "", &session.progress)
    }));
    let Ok(card) = rendered else {
        return crate::EMPTY.as_ptr();
    };
    if !out_progress.is_null() {
        unsafe { *out_progress = card.progress.unwrap_or(0.0) };
    }
    let Ok(mut slot) = session.loading_detail.try_borrow_mut() else {
        return crate::EMPTY.as_ptr();
    };
    *slot = c_string(&card.detail);
    slot.as_ptr()
}

/// The Kernels still waiting their turn to prepare (a page prepares a few
/// each frame, and a frame waits until the scene's are all prepared): what
/// a page shows while it loads. Zero once they are, or where they prepare
/// on threads.
///
/// # Safety
/// `session` is NULL or a live session.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_play_preparing(session: *const EntelechySession) -> c_int {
    unsafe { enter(session) }.map_or(0, |s| {
        let left = s.session.preparing_left();
        #[cfg(feature = "full")]
        let left = match s.shell.as_ref() {
            Some(shell) => left.saturating_add(shell.bridge.preparing_left()),
            None => left,
        };
        c_int::try_from(left).unwrap_or(c_int::MAX)
    })
}

/// A turn of loading: one sync that prepares a few of the Kernels waiting
/// (a page prepares them in turns), its messages kept for
/// `entelechy_play_said`. The Kernels still waiting, as
/// `entelechy_play_preparing` counts them; -1 for a session that is not.
///
/// # Safety
/// `session` is a live session.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_play_turn(session: *mut EntelechySession) -> c_int {
    let Some(mut s) = (unsafe { enter(session) }) else {
        return -1;
    };
    guarded(&mut s, |s| {
        s.clear();
        let target_left = match s.session.sync_turn_checked() {
            Ok(lines) => {
                for line in lines {
                    s.play.say(line);
                }
                s.session.preparing_left()
            }
            Err(why) => return s.fail(why),
        };
        #[cfg(feature = "full")]
        let shell_left = if let Some(shell) = s.shell.as_mut()
            && shell.bridge.preparing_left() > 0
        {
            match shell.bridge.sync_turn() {
                Ok(lines) => {
                    for line in lines {
                        s.play.say(line);
                    }
                    shell.bridge.preparing_left()
                }
                Err(why) => return s.fail(why),
            }
        } else {
            0
        };
        #[cfg(not(feature = "full"))]
        let shell_left = 0usize;
        c_int::try_from(target_left.saturating_add(shell_left)).unwrap_or(c_int::MAX)
    })
}
