//! Shared human-AI attention over the Creation Protocol.
//!
//! Exposes passive human viewport focus (pointer, clicks, drags, scroll wheel,
//! keys, F6 preview, F8 pause, window focus, and sequence-numbered semantic
//! gestures) alongside optional pixel/Field probing, magnified PNG crops, and
//! a two-way Solar-Gold AI attention reticle rendered on the live Player
//! overlay without mutating the scene's own output Field.

use entelechy_formats::base64::base64;
use entelechy_formats::png;
use entelechy_kernel::{Domain, Handle, Scalar, Schema};
use entelechy_session::Session;
use entelechy_stage::attention::{
    AgentPresence, AttentionEvent, AttentionEventKind, AttentionPoint, MentionRecord, MentionStatus,
};
use entelechy_stage::{Play, View};
use serde_json::{Value as Json, json};

use crate::request::Request;
use crate::wire::failure;

/// Minimum allowed square crop side length (in output pixels).
const MIN_CROP: u32 = 32;
/// Maximum allowed square crop side length (in output pixels).
const MAX_CROP: u32 = 512;

fn round_n(v: f64, scale: f64) -> f64 {
    let r = (v * scale).round() / scale;
    if r == 0.0 { 0.0 } else { r }
}

fn round_age(age: f64) -> f64 {
    round_n(age.max(0.0), 1000.0)
}

fn point_json(pt: AttentionPoint) -> Json {
    json!({
        "at": [round_n(f64::from(pt.x), 100.0), round_n(f64::from(pt.y), 100.0)],
        "uv": [round_n(f64::from(pt.u), 10_000.0), round_n(f64::from(pt.v), 10_000.0)],
        "inside": pt.inside,
    })
}

fn event_json(ev: &AttentionEvent, now: f64) -> Json {
    let mut base = match &ev.kind {
        AttentionEventKind::Click { point, button } => json!({
            "kind": "click",
            "at": [round_n(f64::from(point.x), 100.0), round_n(f64::from(point.y), 100.0)],
            "uv": [round_n(f64::from(point.u), 10_000.0), round_n(f64::from(point.v), 10_000.0)],
            "button": button,
        }),
        AttentionEventKind::Drag {
            from,
            to,
            button,
            duration_s,
        } => json!({
            "kind": "drag",
            "from": [round_n(f64::from(from.x), 100.0), round_n(f64::from(from.y), 100.0)],
            "to": [round_n(f64::from(to.x), 100.0), round_n(f64::from(to.y), 100.0)],
            "from_uv": [round_n(f64::from(from.u), 10_000.0), round_n(f64::from(from.v), 10_000.0)],
            "to_uv": [round_n(f64::from(to.u), 10_000.0), round_n(f64::from(to.v), 10_000.0)],
            "button": button,
            "duration_s": round_age(*duration_s),
        }),
        AttentionEventKind::Wheel { delta, point } => json!({
            "kind": "wheel",
            "delta": [round_n(f64::from(delta[0]), 1000.0), round_n(f64::from(delta[1]), 1000.0)],
            "at": [round_n(f64::from(point.x), 100.0), round_n(f64::from(point.y), 100.0)],
            "uv": [round_n(f64::from(point.u), 10_000.0), round_n(f64::from(point.v), 10_000.0)],
        }),
        AttentionEventKind::Key { name, code } => json!({
            "kind": "key",
            "name": name,
            "code": code,
        }),
        AttentionEventKind::Preview { node } => json!({
            "kind": "preview",
            "node": node,
        }),
        AttentionEventKind::Pause { paused } => json!({
            "kind": "pause",
            "paused": paused,
        }),
        AttentionEventKind::Focus { focused } => json!({
            "kind": "focus",
            "focused": focused,
        }),
        AttentionEventKind::Mention {
            id,
            role,
            sender,
            target,
            text,
            selected_node,
            reply_to,
        } => json!({
            "kind": "mention",
            "id": id,
            "role": role.as_str(),
            "sender": sender,
            "target": target,
            "text": text,
            "selected_node": selected_node,
            "reply_to": reply_to,
        }),
        AttentionEventKind::MentionStatus { id, status, agent } => json!({
            "kind": "mention_status",
            "id": id,
            "status": status.as_str(),
            "agent": agent,
        }),
    };
    base["seq"] = json!(ev.seq);
    base["age_s"] = json!(round_age(now - ev.at));
    base["frame"] = json!(ev.frame);
    base
}

fn mention_json(m: &MentionRecord, now: f64) -> Json {
    json!({
        "id": m.id,
        "seq": m.seq,
        "role": m.role.as_str(),
        "sender": m.sender,
        "target": m.target,
        "text": m.text,
        "status": m.status.as_str(),
        "reply_to": m.reply_to,
        "claimed_by": m.claimed_by,
        "progress": m.progress,
        "selected_node": m.selected_node,
        "preview": m.preview_node,
        "universe": m.universe,
        "frame": m.frame,
        "age_s": round_age(now - m.at),
        "updated_age_s": round_age(now - m.updated_at),
    })
}

fn agent_json(a: &AgentPresence, now: f64) -> Json {
    json!({
        "name": a.name,
        "active_intent": a.active_intent,
        "progress": a.progress,
        "age_s": round_age(now - a.last_seen),
    })
}

/// Compact read-only shared-attention summary attached to `status.attention`
/// when served from a live `entelechy-player --serve` window.
pub fn summary_json(play: &Play) -> Json {
    let att = play.attention();
    let now = play.now();
    let ptr = att.pointer();
    let (ow, oh) = play.output_size();
    let mut out = json!({
        "window": [att.window()[0], att.window()[1]],
        "output": [ow, oh],
        "scale": att.scale(),
        "focused": att.focused(),
        "paused": play.paused(),
        "preview": play.preview_node().map(ToString::to_string),
        "selected_node": att.selected_node(),
        "pointer_mode": att.pointer_mode(),
        "pointer": [round_n(f64::from(ptr.x), 100.0), round_n(f64::from(ptr.y), 100.0)],
        "pointer_uv": [round_n(f64::from(ptr.u), 10_000.0), round_n(f64::from(ptr.v), 10_000.0)],
        "pointer_inside": ptr.inside,
        "buttons": play.held_buttons(),
        "active_age_s": att.active_age_s(now).map(round_age),
        "pending_mentions": att.pending_mentions().len(),
        "agents_online": att
            .online_agents(now)
            .into_iter()
            .map(|a| a.name.clone())
            .collect::<Vec<_>>(),
        "seq": att.seq(),
        "visual_seq": play.visual_seq(),
        "visual_reason": play.visual_reason(),
        "resting": play.resting(),
    });
    if let Some(click) = att.last_click() {
        out["last_click"] = json!({
            "at": [round_n(f64::from(click.point.x), 100.0), round_n(f64::from(click.point.y), 100.0)],
            "uv": [round_n(f64::from(click.point.u), 10_000.0), round_n(f64::from(click.point.v), 10_000.0)],
            "button": click.button,
            "age_s": round_age(now - click.at),
            "frame": click.frame,
        });
    }
    if let Some(drag) = att.last_drag() {
        out["last_drag"] = json!({
            "from": [round_n(f64::from(drag.from.x), 100.0), round_n(f64::from(drag.from.y), 100.0)],
            "to": [round_n(f64::from(drag.to.x), 100.0), round_n(f64::from(drag.to.y), 100.0)],
            "button": drag.button,
            "age_s": round_age(now - drag.at),
            "frame": drag.frame,
        });
    }
    if let Some(mark) = att.mark(now) {
        out["mark"] = json!({
            "at": [round_n(f64::from(mark.point.x), 100.0), round_n(f64::from(mark.point.y), 100.0)],
            "uv": [round_n(f64::from(mark.point.u), 10_000.0), round_n(f64::from(mark.point.v), 10_000.0)],
            "label": mark.label,
            "remaining_s": mark.expires_at.map(|end| round_age(end - now)),
        });
    }
    out
}

struct ResolvedPoint {
    point: AttentionPoint,
    source: &'static str,
}

fn parse_point_spec(
    obj: &Json,
    size: (u32, u32),
    play: Option<&Play>,
    now: f64,
    default_target: &str,
) -> Result<Option<ResolvedPoint>, Json> {
    if let Some(at) = obj.get("at").and_then(Json::as_array) {
        if at.len() != 2 {
            return Err(failure("`at` must be `[x, y]` in output pixels"));
        }
        let x = at[0]
            .as_f64()
            .ok_or_else(|| failure("`at[0]` must be a number"))? as f32;
        let y = at[1]
            .as_f64()
            .ok_or_else(|| failure("`at[1]` must be a number"))? as f32;
        if !x.is_finite() || !y.is_finite() {
            return Err(failure("`at` coordinates must be finite"));
        }
        let cx = x.clamp(0.0, size.0.saturating_sub(1) as f32);
        let cy = y.clamp(0.0, size.1.saturating_sub(1) as f32);
        return Ok(Some(ResolvedPoint {
            point: AttentionPoint::from_output(cx, cy, size, true),
            source: "at",
        }));
    }
    if let Some(uv) = obj.get("uv").and_then(Json::as_array) {
        if uv.len() != 2 {
            return Err(failure("`uv` must be `[u, v]` in `[0, 1]`"));
        }
        let u = uv[0]
            .as_f64()
            .ok_or_else(|| failure("`uv[0]` must be a number"))? as f32;
        let v = uv[1]
            .as_f64()
            .ok_or_else(|| failure("`uv[1]` must be a number"))? as f32;
        if !u.is_finite() || !v.is_finite() {
            return Err(failure("`uv` coordinates must be finite"));
        }
        return Ok(Some(ResolvedPoint {
            point: AttentionPoint::from_uv(u, v, size),
            source: "uv",
        }));
    }
    let Some(play) = play else {
        return Ok(None);
    };
    let att = play.attention();
    let target = obj
        .get("target")
        .and_then(Json::as_str)
        .unwrap_or(default_target);
    let make = |point, source| Ok(Some(ResolvedPoint { point, source }));
    match target {
        "click" => {
            if let Some(click) = att.last_click() {
                make(click.point, "click")
            } else {
                make(att.pointer(), "pointer")
            }
        }
        "pointer" => make(att.pointer(), "pointer"),
        "mark" => {
            if let Some(mark) = att.mark(now) {
                make(mark.point, "mark")
            } else if let Some(click) = att.last_click() {
                make(click.point, "click")
            } else {
                make(att.pointer(), "pointer")
            }
        }
        "auto" => {
            if let Some(click) = att.last_click() {
                make(click.point, "click")
            } else if let Some(mark) = att.mark(now) {
                make(mark.point, "mark")
            } else {
                make(att.pointer(), "pointer")
            }
        }
        other => Err(failure(format!(
            "`target` is \"click\", \"pointer\", or \"mark\", not `{other}`"
        ))),
    }
}

/// Resolves the live screen picture Handle from either the Player's last shown
/// handle or the session's primary picture output.
fn picture_handle(session: &Session, displayed: Option<Handle>) -> Option<Handle> {
    if let Some(h) = displayed {
        return Some(h);
    }
    let devices = session.devices();
    let pick = session.graph().and_then(|graph| {
        graph
            .outputs
            .iter()
            .find(|(name, _)| !devices.iter().any(|d| d.output == *name))
            .map(|(name, _)| name.as_str())
    });
    session.output(pick).ok()
}

/// Handles `op: "attention"` inside a live `entelechy-player --serve` window.
pub fn handle_window(
    session: &mut Session,
    play: &mut Play,
    view: View,
    displayed: Option<Handle>,
    request: &Json,
) -> Result<Json, Json> {
    let now = play.now();
    let pic_handle = picture_handle(session, displayed);
    let output_size = match play.output_size() {
        (w, h) if w > 0 && h > 0 => (w, h),
        _ => pic_handle
            .and_then(|h| session.runtime().host().image_size(h).ok())
            .unwrap_or((
                view.window[0].max(1.0) as u32,
                view.window[1].max(1.0) as u32,
            )),
    };

    // Register optional agent heartbeat and apply mention status/reply updates.
    let agent_name = request
        .get("agent")
        .and_then(Json::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let intent_id = match request.get("intent_id") {
        None => None,
        Some(v) => {
            let id = v
                .as_u64()
                .filter(|&n| n > 0)
                .ok_or_else(|| failure("`intent_id` must be a positive integer"))?;
            Some(id)
        }
    };
    let intent_status = match request.get("intent_status") {
        None => None,
        Some(v) => {
            let raw = v.as_str().ok_or_else(|| {
                failure(
                    "`intent_status` must be \"working\", \"done\", \"failed\", or \"cancelled\"",
                )
            })?;
            let parsed = MentionStatus::parse(raw)
                .filter(|s| !matches!(s, MentionStatus::Pending))
                .ok_or_else(|| {
                    failure(format!(
                        "`intent_status` must be \"working\", \"done\", \"failed\", or \"cancelled\", not `{raw}`"
                    ))
                })?;
            Some(parsed)
        }
    };
    if intent_status.is_some() && intent_id.is_none() {
        return Err(failure("`intent_status` requires `intent_id`"));
    }
    let progress_text = request.get("progress").and_then(Json::as_str);
    let reply_text = request.get("reply").and_then(Json::as_str);

    if let Some(name) = agent_name {
        play.attention_mut().heartbeat_agent(name, now);
    }
    let (reply_id, intent_cancelled) =
        if intent_id.is_some() || progress_text.is_some() || reply_text.is_some() {
            let (updated_intent, reply_rec) = play
                .attention_mut()
                .update_mention(
                    intent_id,
                    intent_status,
                    agent_name,
                    progress_text,
                    reply_text,
                    now,
                )
                .map_err(failure)?;
            play.wake();
            let cancelled = updated_intent
                .as_ref()
                .is_some_and(|m| m.status == MentionStatus::Cancelled);
            (reply_rec.map(|r| r.id), cancelled)
        } else {
            (None, false)
        };

    // Apply optional human pixel pin (e.g. from a self-hosted Shell's Pixel
    // Atom Pen) before reading state so watching AI agents wake immediately.
    let pin = request.get("pin").and_then(Json::as_bool).unwrap_or(false);
    let mut pinned_point = None;
    if pin {
        let Some(resolved) = parse_point_spec(request, output_size, Some(play), now, "auto")?
        else {
            return Err(failure(
                "`pin` requires `at`, `uv`, or an active focus point",
            ));
        };
        play.pin_attention_pixel(resolved.point);
        pinned_point = Some(resolved.point);
    }

    // Apply optional AI visual reticle update before reading state.
    if let Some(mark_val) = request.get("mark") {
        if mark_val.is_null() {
            play.clear_attention_mark();
        } else if mark_val.is_object() {
            let Some(resolved) = parse_point_spec(mark_val, output_size, Some(play), now, "auto")?
            else {
                return Err(failure(
                    "`mark` needs `at`, `uv`, or an existing human click/pointer target",
                ));
            };
            let label = mark_val
                .get("label")
                .and_then(Json::as_str)
                .map(str::to_owned);
            let ttl_s = mark_val.get("ttl_s").and_then(Json::as_f64);
            play.set_attention_mark(resolved.point, label, ttl_s);
        } else {
            return Err(failure("`mark` must be an object or null"));
        }
    }

    let since = request.get("since").and_then(Json::as_u64).unwrap_or(0);
    let att = play.attention();
    let recent: Vec<Json> = att
        .events_since(since)
        .into_iter()
        .map(|ev| event_json(ev, now))
        .collect();
    let mentions_json: Vec<Json> = att
        .mentions()
        .iter()
        .map(|m| mention_json(m, now))
        .collect();
    let pending_mentions_json: Vec<Json> = att
        .pending_mentions()
        .into_iter()
        .map(|m| mention_json(m, now))
        .collect();
    let agents_online_json: Vec<Json> = att
        .online_agents(now)
        .into_iter()
        .map(|a| agent_json(a, now))
        .collect();
    let mut out = json!({
        "window": true,
        "window_size": [view.window[0], view.window[1]],
        "output_size": [output_size.0, output_size.1],
        "scale": view.scale,
        "focused": att.focused(),
        "paused": play.paused(),
        "time": round_n(play.time(), 10_000.0),
        "preview": play.preview_node().map(ToString::to_string),
        "selected_node": att.selected_node(),
        "pointer_mode": att.pointer_mode(),
        "pointer": point_json(att.pointer()),
        "dwell_s": round_age(att.dwell_s(now)),
        "buttons": play.held_buttons(),
        "keys": play.held_keys(),
        "active_age_s": att.active_age_s(now).map(round_age),
        "mentions": mentions_json,
        "pending_mentions": pending_mentions_json,
        "agents_online": agents_online_json,
        "seq": att.seq(),
        "visual_seq": play.visual_seq(),
        "visual_reason": play.visual_reason(),
        "resting": play.resting(),
        "recent": recent,
    });
    if let Some(id) = reply_id {
        out["reply_id"] = json!(id);
    }
    if intent_cancelled {
        out["cancelled"] = json!(true);
    }
    if let Some(drag) = att.dragging() {
        out["dragging"] = json!({
            "start": point_json(drag.start),
            "current": point_json(drag.current),
            "button": drag.button,
            "moved": drag.moved,
            "duration_s": round_age(now - drag.started_at),
        });
    }
    if let Some(click) = att.last_click() {
        out["last_click"] = json!({
            "at": [round_n(f64::from(click.point.x), 100.0), round_n(f64::from(click.point.y), 100.0)],
            "uv": [round_n(f64::from(click.point.u), 10_000.0), round_n(f64::from(click.point.v), 10_000.0)],
            "button": click.button,
            "age_s": round_age(now - click.at),
            "frame": click.frame,
        });
    }
    if let Some(drag) = att.last_drag() {
        out["last_drag"] = json!({
            "from": [round_n(f64::from(drag.from.x), 100.0), round_n(f64::from(drag.from.y), 100.0)],
            "to": [round_n(f64::from(drag.to.x), 100.0), round_n(f64::from(drag.to.y), 100.0)],
            "from_uv": [round_n(f64::from(drag.from.u), 10_000.0), round_n(f64::from(drag.from.v), 10_000.0)],
            "to_uv": [round_n(f64::from(drag.to.u), 10_000.0), round_n(f64::from(drag.to.v), 10_000.0)],
            "button": drag.button,
            "duration_s": round_age(drag.duration_s),
            "age_s": round_age(now - drag.at),
            "frame": drag.frame,
        });
    }
    if let Some(wheel) = att.last_wheel() {
        out["last_wheel"] = json!({
            "delta": [round_n(f64::from(wheel.delta[0]), 1000.0), round_n(f64::from(wheel.delta[1]), 1000.0)],
            "at": [round_n(f64::from(wheel.point.x), 100.0), round_n(f64::from(wheel.point.y), 100.0)],
            "uv": [round_n(f64::from(wheel.point.u), 10_000.0), round_n(f64::from(wheel.point.v), 10_000.0)],
            "age_s": round_age(now - wheel.at),
            "frame": wheel.frame,
        });
    }
    if let Some(key) = att.last_key() {
        out["last_key"] = json!({
            "name": key.name,
            "code": key.code,
            "age_s": round_age(now - key.at),
            "frame": key.frame,
        });
    }
    if let Some(mark) = att.mark(now) {
        out["mark"] = json!({
            "at": [round_n(f64::from(mark.point.x), 100.0), round_n(f64::from(mark.point.y), 100.0)],
            "uv": [round_n(f64::from(mark.point.u), 10_000.0), round_n(f64::from(mark.point.v), 10_000.0)],
            "label": mark.label,
            "remaining_s": mark.expires_at.map(|end| round_age(end - now)),
        });
    }

    attach_universe_context(session, &mut out);
    attach_probe_and_crop(
        session,
        Some(play),
        pic_handle,
        output_size,
        now,
        request,
        &mut out,
    )?;
    // When `pin: true` is sent without an explicit `mark`, automatically place
    // a persistent Solar-Gold reticle labeled with the exact pixel & hex color.
    if let Some(pt) = pinned_point
        && request.get("mark").is_none()
    {
        let label = out.get("probe").and_then(|p| {
            let px = p.get("pixel")?.as_array()?;
            let x = px.first()?.as_u64()?;
            let y = px.get(1)?.as_u64()?;
            let hex = p.get("hex").and_then(Json::as_str);
            Some(match hex {
                Some(h) => format!("({x},{y}) {h}"),
                None => format!("({x},{y})"),
            })
        });
        play.set_attention_mark(pt, label.clone(), Some(0.0));
        out["mark"] = json!({
            "at": [round_n(f64::from(pt.x), 100.0), round_n(f64::from(pt.y), 100.0)],
            "uv": [round_n(f64::from(pt.u), 10_000.0), round_n(f64::from(pt.v), 10_000.0)],
            "label": label,
            "remaining_s": Json::Null,
        });
    }
    attach_viewport_frame(
        session,
        pic_handle,
        play.visual_seq(),
        play.attention().seq(),
        request,
        &mut out,
    )?;
    Ok(out)
}

/// Handles `op: "attention"` on headless `entelechy serve` / local MCP sessions
/// (no desktop window, but explicit `at`/`uv` probing and magnified PNG crops
/// still work seamlessly).
pub(crate) fn handle_headless(session: &mut Session, request: &Request) -> Result<Json, Json> {
    let raw = request.json();
    if raw.get("mark").is_some() {
        return Err(failure(
            "`attention` `mark` places a visual reticle on a live `entelechy-player --serve` window; headless `serve` has no viewport",
        ));
    }
    let pic_handle = picture_handle(session, None);
    let output_size = pic_handle
        .and_then(|h| session.runtime().host().image_size(h).ok())
        .unwrap_or((0, 0));
    let headless_vseq = session
        .position()
        .0
        .wrapping_mul(1_000_000)
        .wrapping_add(session.position().1);
    let mut out = json!({
        "window": false,
        "output_size": [output_size.0, output_size.1],
        "selected_node": null,
        "mentions": [],
        "pending_mentions": [],
        "agents_online": [],
        "seq": 0,
        "visual_seq": headless_vseq,
        "visual_reason": "eval",
        "resting": false,
        "recent": [],
    });
    attach_universe_context(session, &mut out);
    attach_probe_and_crop(session, None, pic_handle, output_size, 0.0, raw, &mut out)?;
    attach_viewport_frame(session, pic_handle, headless_vseq, 0, raw, &mut out)?;
    Ok(out)
}

fn attach_universe_context(session: &Session, out: &mut Json) {
    let Some((head_branch, head_node, world_hash, total_branches, _)) = session.multiverse_head()
    else {
        return;
    };
    let stage = session.stage_status();
    let active_branch = stage.focused_branch.as_deref().or(head_branch);
    out["universe"] = json!(active_branch);
    out["universe_node"] = json!(head_node.to_string());
    out["world_hash_short"] = json!(world_hash.short());
    out["live_branches"] = json!(session.multiverse_branches());
    if stage.total_branches >= 2 || total_branches >= 2 {
        out["stage"] = json!({
            "active": stage.active,
            "page": stage.page,
            "total_pages": stage.total_pages,
            "page_size": stage.page_size,
            "focused_index": stage.focused_index,
            "total_branches": stage.total_branches,
            "dormant_count": stage.dormant_count,
            "background": stage.background.as_str(),
        });
    }
}

#[allow(clippy::too_many_arguments)]
fn attach_probe_and_crop(
    session: &mut Session,
    play: Option<&Play>,
    pic_handle: Option<Handle>,
    output_size: (u32, u32),
    now: f64,
    request: &Json,
    out: &mut Json,
) -> Result<(), Json> {
    let want_probe = request
        .get("probe")
        .and_then(Json::as_bool)
        .unwrap_or(false);
    let crop_size = match request.get("crop") {
        None => None,
        Some(v) => {
            let n = v
                .as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .filter(|&n| (MIN_CROP..=MAX_CROP).contains(&n))
                .ok_or_else(|| {
                    failure(format!(
                        "`crop` must be an integer between {MIN_CROP} and {MAX_CROP}"
                    ))
                })?;
            Some(n)
        }
    };
    let extra_nodes: Vec<String> = request
        .get("nodes")
        .and_then(Json::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_str().map(str::to_owned))
                .collect()
        })
        .unwrap_or_default();

    if !want_probe && crop_size.is_none() && extra_nodes.is_empty() {
        return Ok(());
    }

    let Some(ResolvedPoint {
        point,
        source: resolved_from,
    }) = parse_point_spec(request, output_size, play, now, "auto")?
    else {
        return Err(failure(
            "probing without a live Player window requires explicit `at: [x, y]` or `uv: [u, v]`",
        ));
    };

    let mut probe_obj = serde_json::Map::new();
    probe_obj.insert("source".to_owned(), json!(resolved_from));
    probe_obj.insert(
        "at".to_owned(),
        json!([
            round_n(f64::from(point.x), 100.0),
            round_n(f64::from(point.y), 100.0)
        ]),
    );
    probe_obj.insert(
        "uv".to_owned(),
        json!([
            round_n(f64::from(point.u), 10_000.0),
            round_n(f64::from(point.v), 10_000.0)
        ]),
    );

    if let Some(handle) = pic_handle {
        let image = session
            .picture(handle)
            .map_err(|e| failure(e.to_string()))?;
        let w = image.width();
        let h = image.height();
        if w > 0 && h > 0 {
            let px = (point.x.round() as i64).clamp(0, i64::from(w) - 1) as u32;
            let py = (point.y.round() as i64).clamp(0, i64::from(h) - 1) as u32;
            let rgba = image.pixels()[(py * w + px) as usize];
            let srgb = [
                entelechy_formats::byte(rgba[0]),
                entelechy_formats::byte(rgba[1]),
                entelechy_formats::byte(rgba[2]),
                entelechy_formats::byte(rgba[3]),
            ];
            let hex = format!("#{:02X}{:02X}{:02X}", srgb[0], srgb[1], srgb[2]);
            probe_obj.insert("pixel".to_owned(), json!([px, py]));
            probe_obj.insert(
                "rgba".to_owned(),
                json!([
                    round_n(f64::from(rgba[0]), 10_000.0),
                    round_n(f64::from(rgba[1]), 10_000.0),
                    round_n(f64::from(rgba[2]), 10_000.0),
                    round_n(f64::from(rgba[3]), 10_000.0),
                ]),
            );
            probe_obj.insert("srgb8".to_owned(), json!(srgb));
            probe_obj.insert("hex".to_owned(), json!(hex));

            if let Some(side) = crop_size {
                out["crop"] = build_crop_png(&image, px, py, side);
            }
        }
    }

    if !extra_nodes.is_empty() {
        let mut sampled = serde_json::Map::new();
        for spec in &extra_nodes {
            let entry = sample_node_at(session, spec, point)?;
            sampled.insert(spec.clone(), entry);
        }
        probe_obj.insert("nodes".to_owned(), Json::Object(sampled));
    }

    out["probe"] = Json::Object(probe_obj);
    Ok(())
}

/// Crops a square `side x side` patch centered at `(cx, cy)` from `image`, adds
/// subtle 1px Solar-Gold gap ticks pointing at the probed center pixel (never
/// overwriting the center pixel itself), and encodes it as base64 PNG.
fn build_crop_png(image: &entelechy_kernel::Image, cx: u32, cy: u32, side: u32) -> Json {
    let w = image.width();
    let h = image.height();
    let cw = side.min(w).max(1);
    let ch = side.min(h).max(1);
    let x0 = (cx as i64 - i64::from(cw) / 2).clamp(0, i64::from(w.saturating_sub(cw))) as u32;
    let y0 = (cy as i64 - i64::from(ch) / 2).clamp(0, i64::from(h.saturating_sub(ch))) as u32;
    let src = image.pixels();
    let mut pixels = Vec::with_capacity((cw * ch) as usize);
    for dy in 0..ch {
        let row = (y0 + dy) as usize * w as usize;
        for dx in 0..cw {
            pixels.push(src[row + (x0 + dx) as usize]);
        }
    }
    // Subtle high-contrast Solar-Gold targeting ticks leaving a 5px clear window
    // around the exact center pixel so the probed color remains unobstructed.
    let lx = cx.saturating_sub(x0);
    let ly = cy.saturating_sub(y0);
    let gold = [1.0f32, 0.72, 0.08, 1.0];
    let mut mark = |x: i64, y: i64| {
        if x >= 0 && y >= 0 && x < i64::from(cw) && y < i64::from(ch) {
            pixels[(y as u32 * cw + x as u32) as usize] = gold;
        }
    };
    for offset in 5i64..=12 {
        mark(i64::from(lx) - offset, i64::from(ly));
        mark(i64::from(lx) + offset, i64::from(ly));
        mark(i64::from(lx), i64::from(ly) - offset);
        mark(i64::from(lx), i64::from(ly) + offset);
    }
    let bytes = png::encode(cw, ch, &pixels);
    json!({
        "width": cw,
        "height": ch,
        "origin": [x0, y0],
        "center": [cx, cy],
        "format": "png",
        "data": base64(&bytes),
    })
}

fn attach_viewport_frame(
    session: &mut Session,
    pic_handle: Option<Handle>,
    visual_seq: u64,
    event_seq: u64,
    request: &Json,
    out: &mut Json,
) -> Result<(), Json> {
    enum FrameMode {
        None,
        Always,
        IfChanged,
    }
    let mode = match request.get("include_frame") {
        None | Some(Json::Null) | Some(Json::Bool(false)) => FrameMode::None,
        Some(Json::Bool(true)) => FrameMode::Always,
        Some(Json::String(s)) if s == "if_changed" => FrameMode::IfChanged,
        Some(_) => {
            return Err(failure(
                "`include_frame` must be `true`, `false`, or `\"if_changed\"`",
            ));
        }
    };
    if matches!(mode, FrameMode::None) {
        return Ok(());
    }
    if matches!(mode, FrameMode::IfChanged) {
        let since_ev = request.get("since").and_then(Json::as_u64);
        let since_vis = request.get("since_visual").and_then(Json::as_u64);
        let ev_changed = since_ev.is_some_and(|s| event_seq > s);
        let vis_changed = since_vis.is_some_and(|s| visual_seq > s);
        let any_filter = since_ev.is_some() || since_vis.is_some();
        if any_filter && !ev_changed && !vis_changed {
            out["frame"] = json!({
                "unchanged": true,
                "visual_seq": visual_seq,
                "seq": event_seq,
            });
            return Ok(());
        }
    }
    let Some(handle) = pic_handle else {
        out["frame"] = json!({
            "available": false,
            "visual_seq": visual_seq,
        });
        return Ok(());
    };
    let image = session
        .picture(handle)
        .map_err(|e| failure(e.to_string()))?;
    let w = image.width();
    let h = image.height();
    let pixels = image.pixels();
    let mut luma_sum = 0.0f64;
    let mut finite_count = 0u64;
    let mut nonfinite_count = 0u64;
    for &[r, g, b, _] in pixels {
        if r.is_finite() && g.is_finite() && b.is_finite() {
            luma_sum += 0.2126 * f64::from(r.clamp(0.0, 1.0))
                + 0.7152 * f64::from(g.clamp(0.0, 1.0))
                + 0.0722 * f64::from(b.clamp(0.0, 1.0));
            finite_count += 1;
        } else {
            nonfinite_count += 1;
        }
    }
    let bytes = png::encode(w, h, pixels);
    out["frame"] = json!({
        "width": w,
        "height": h,
        "visual_seq": visual_seq,
        "luma_mean": if finite_count > 0 { round_n(luma_sum / finite_count as f64, 10_000.0) } else { 0.0 },
        "nonfinite_count": nonfinite_count,
        "format": "png",
        "data": base64(&bytes),
    });
    Ok(())
}

/// Samples a `Grid` port at `point`'s UV (or element `0` for `Rows(1)` state
/// ports such as `cam.result` / `lens.result` / `energy.next`).
fn sample_node_at(session: &mut Session, spec: &str, point: AttentionPoint) -> Result<Json, Json> {
    let (node_id, port_name) = session.resolve_port(spec).map_err(failure)?;
    session
        .warm(&node_id, &port_name)
        .map_err(|e| failure(e.to_string()))?;
    let handle = session.cached(&node_id, &port_name).ok_or_else(|| {
        failure(format!(
            "`{spec}` has no cached value (pin `{node_id}` if it was fused into a consumer)"
        ))
    })?;
    let field_names = session.element_names(&node_id, &port_name).ok();
    let data = session.field(handle).map_err(|e| failure(e.to_string()))?;
    let domain = data.domain();
    let schema = data.schema();
    if domain.count() == 0 {
        return Ok(json!({ "empty": true }));
    }
    let (elem_idx, coord_json) = match domain {
        Domain::Grid(w, h) => {
            let gx = ((f64::from(point.u) * f64::from(w)).floor() as i64).clamp(0, i64::from(w - 1))
                as u32;
            let gy = ((f64::from(point.v) * f64::from(h)).floor() as i64).clamp(0, i64::from(h - 1))
                as u32;
            (
                (gy as usize) * (w as usize) + (gx as usize),
                json!([gx, gy]),
            )
        }
        Domain::Rows(_) => (0usize, json!([0])),
        Domain::Volume(w, h, _) => {
            let gx = ((f64::from(point.u) * f64::from(w)).floor() as i64).clamp(0, i64::from(w - 1))
                as u32;
            let gy = ((f64::from(point.v) * f64::from(h)).floor() as i64).clamp(0, i64::from(h - 1))
                as u32;
            (
                (gy as usize) * (w as usize) + (gx as usize),
                json!([gx, gy, 0]),
            )
        }
    };
    let stride = schema.value_words();
    let words = data.values();
    let start = elem_idx.saturating_mul(stride);
    let elem_words = &words[start..(start + stride).min(words.len())];
    let decoded = decode_element_json(schema, elem_words, field_names.as_deref());
    Ok(json!({
        "node": node_id.to_string(),
        "port": port_name,
        "at": coord_json,
        "value": decoded,
    }))
}

fn decode_element_json(schema: &Schema, words: &[u32], names: Option<&[String]>) -> Json {
    let scalars = schema.scalars();
    let mut vals: Vec<Json> = Vec::with_capacity(scalars.len());
    let mut w = 0usize;
    while w < scalars.len() && w < words.len() {
        let s = scalars[w];
        let v = match s {
            Scalar::Float => {
                let f = f32::from_bits(words[w]);
                if f.is_finite() {
                    json!(round_n(f64::from(f), 100_000.0))
                } else {
                    json!(format!("{f}"))
                }
            }
            Scalar::Int => json!(words[w] as i32),
            Scalar::Bool => json!(words[w] != 0),
            Scalar::Double => {
                if w + 1 < words.len() {
                    let bits = u64::from(words[w]) | (u64::from(words[w + 1]) << 32);
                    let d = f64::from_bits(bits);
                    if d.is_finite() {
                        json!(round_n(d, 100_000.0))
                    } else {
                        json!(format!("{d}"))
                    }
                } else {
                    Json::Null
                }
            }
            Scalar::Long => {
                if w + 1 < words.len() {
                    let bits = u64::from(words[w]) | (u64::from(words[w + 1]) << 32);
                    json!(bits as i64)
                } else {
                    Json::Null
                }
            }
        };
        vals.push(v);
        w += s.words();
    }
    if vals.len() == 1 {
        return vals.remove(0);
    }
    if let Some(names) = names
        && names.len() == vals.len()
        && names.iter().all(|n| !n.is_empty())
    {
        let mut map = serde_json::Map::new();
        for (name, v) in names.iter().zip(vals) {
            map.insert(name.clone(), v);
        }
        return Json::Object(map);
    }
    Json::Array(vals)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_element_json_handles_mixed_wide_and_narrow_scalars() {
        let schema = Schema::new(vec![
            Scalar::Double,
            Scalar::Double,
            Scalar::Float,
            Scalar::Long,
            Scalar::Long,
            Scalar::Int,
        ]);
        let d_bits = 3.25f64.to_bits();
        let f_bits = 1.5f32.to_bits();
        let l_bits = (-42_000_000_000i64) as u64;
        let words = [
            d_bits as u32,
            (d_bits >> 32) as u32,
            f_bits,
            l_bits as u32,
            (l_bits >> 32) as u32,
            7u32,
        ];
        let names = vec!["d".into(), "f".into(), "l".into(), "i".into()];
        let decoded = decode_element_json(&schema, &words, Some(&names));
        assert_eq!(
            decoded,
            json!({ "d": 3.25, "f": 1.5, "l": -42_000_000_000i64, "i": 7 })
        );
    }

    #[test]
    fn attention_round_trips_mentions_presence_and_replies() {
        let mut session =
            Session::open(std::path::Path::new("mem://test/scene.esn"), None, 1 << 20);
        let mut play = Play::new(|| 10.0);
        play.set_selected_node(Some("fire".into()));
        let mention = play.push_human_mention("gemini", "soften the flame edge", Some("main".into()));
        assert_eq!(mention.id, 1);

        let view = View {
            window: [640.0, 360.0],
            scale: 1.0,
            rate: 0.0,
            queued: 0,
        };
        let peek = handle_window(
            &mut session,
            &mut play,
            view,
            None,
            &json!({ "op": "attention", "agent": "gemini" }),
        )
        .expect("peek succeeds");
        assert_eq!(peek["selected_node"], json!("fire"));
        assert_eq!(peek["pending_mentions"].as_array().unwrap().len(), 1);
        assert_eq!(peek["agents_online"][0]["name"], json!("gemini"));

        let work = handle_window(
            &mut session,
            &mut play,
            view,
            None,
            &json!({
                "op": "attention",
                "agent": "gemini",
                "intent_id": 1,
                "intent_status": "working",
                "progress": "inspecting kernels/fire8.ent..."
            }),
        )
        .expect("working status succeeds");
        assert_eq!(work["pending_mentions"].as_array().unwrap().len(), 0);
        assert_eq!(work["mentions"][0]["status"], json!("working"));
        assert_eq!(
            work["mentions"][0]["progress"],
            json!("inspecting kernels/fire8.ent...")
        );
        assert_eq!(work["agents_online"][0]["active_intent"], json!(1));
        assert_eq!(
            work["agents_online"][0]["progress"],
            json!("inspecting kernels/fire8.ent...")
        );

        let done = handle_window(
            &mut session,
            &mut play,
            view,
            None,
            &json!({
                "op": "attention",
                "agent": "gemini",
                "intent_id": 1,
                "reply": "Softened the flame edge and reduced noise."
            }),
        )
        .expect("reply succeeds");
        assert_eq!(done["reply_id"], json!(2));
        assert_eq!(done["mentions"][0]["status"], json!("done"));
        assert_eq!(done["mentions"][1]["role"], json!("agent"));
        assert_eq!(done["mentions"][1]["reply_to"], json!(1));
        assert_eq!(done["agents_online"][0]["active_intent"], Json::Null);

        let sum = summary_json(&play);
        assert_eq!(sum["selected_node"], json!("fire"));
        assert_eq!(sum["pending_mentions"], json!(0));
        assert_eq!(sum["agents_online"], json!(["gemini"]));

        // Cancelling an active mention surfaces `cancelled: true` on late updates
        // and refuses to append a stale reply.
        let m3 = play.push_human_mention("gemini", "cancelled command", Some("main".into()));
        assert_eq!(m3.id, 3);
        let _ = handle_window(
            &mut session,
            &mut play,
            view,
            None,
            &json!({
                "op": "attention",
                "agent": "gemini",
                "intent_id": 3,
                "intent_status": "working"
            }),
        )
        .expect("claim working");
        assert_eq!(play.cancel_active_mentions(None), vec![3]);
        let late = handle_window(
            &mut session,
            &mut play,
            view,
            None,
            &json!({
                "op": "attention",
                "agent": "gemini",
                "intent_id": 3,
                "reply": "stale reply after cancel"
            }),
        )
        .expect("late reply returns cleanly");
        assert_eq!(late["cancelled"], json!(true));
        assert!(late.get("reply_id").is_none());
        assert_eq!(late["mentions"][2]["status"], json!("cancelled"));
    }
}
