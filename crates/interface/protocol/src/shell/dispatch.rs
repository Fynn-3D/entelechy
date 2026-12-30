//! Shell Creation Protocol dispatch, working-buffer persistence (`save` /
//! `revert`), and atomic `undo`/`redo` history over `target`.
//!
//! Live window `pause`, `preview`, and `attention` requests delegate directly
//! to [`crate::respond_line_with_play`] so desktop Player, Web/WASM FFI, and
//! self-hosted Shells execute one canonical implementation.

use entelechy_kernel::{
    Handle,
    clock::{self, Moment},
};
use entelechy_session::{Laws, Session, Snapshot, Structure};
use entelechy_stage::{Play, View};
use serde_json::{Value as Json, json};

use super::{SHELL_DRAG_COALESCE_WINDOW, SHELL_UNDO_LIMIT};

/// One atomic undo/redo checkpoint capturing both the exact `.esn` working text
/// and the live runtime [`Snapshot`] so Undo rescues cleanly even from a broken
/// or unwired frame without touching disk.
pub(super) struct UndoEntry {
    pub(super) scene_text: Option<String>,
    pub(super) snapshot: Option<Snapshot>,
}

/// Coalesced drag key tracking `(node, member, last_edit_moment)` so continuous
/// slider drags fold into a single Undo checkpoint.
pub(super) type ComposeDragKey = (String, String, Option<Moment>);

pub(super) fn extract_reply_error(reply: &str) -> Option<String> {
    let val: Json = serde_json::from_str(reply).ok()?;
    let msg = val.get("error")?.get("message")?.as_str()?;
    Some(msg.to_owned())
}

#[cfg(test)]
pub(super) fn execute_protocol_line(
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

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(super) fn execute_protocol_line_with_history(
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

/// Executes one Creation Protocol JSON line emitted by a Shell against `target`,
/// handling working-buffer `save`/`revert`, toggleable `thumbs`, and atomic
/// `undo`/`redo`, while delegating `pause`, `preview`, `attention`, and all
/// standard Creation Protocol ops through [`crate::respond_line_with_play`].
#[allow(clippy::too_many_arguments)]
pub(super) fn execute_protocol_line_with_state(
    target: &mut Session,
    mut target_play: Option<&mut Play>,
    target_view: View,
    target_picture: Option<Handle>,
    line: &str,
    undo_stack: &mut Vec<UndoEntry>,
    redo_stack: &mut Vec<UndoEntry>,
    thumbs_enabled: &mut bool,
    mut last_compose_drag: Option<&mut Option<ComposeDragKey>>,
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
        // Headless fallback when no live `Play` window is attached: answer
        // `preview` cleanly with null so pure unit tests without a window stay
        // consistent with windowed sessions.
        if op == Some("preview") && target_play.is_none() {
            return crate::envelope(&id, Ok(json!({ "preview": Json::Null })));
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
            let now = clock::now();
            let skip_snapshot = if let (Some(slot), Some((node, member))) =
                (last_compose_drag.as_deref_mut(), member_drag_key.as_ref())
            {
                let same_drag = !undo_stack.is_empty()
                    && slot.as_ref().is_some_and(|(pn, pm, at)| {
                        pn == node
                            && pm == member
                            && matches!((*at, now), (Some(a), Some(b)) if b.since(a) <= SHELL_DRAG_COALESCE_WINDOW)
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
