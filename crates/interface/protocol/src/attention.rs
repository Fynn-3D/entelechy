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
use entelechy_session::play::attention::{
    AgentPresence, AttentionEvent, AttentionEventKind, AttentionPoint, MentionRecord,
    MentionStatus, StrokeRecord,
};
use entelechy_session::play::{Play, View};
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
        AttentionEventKind::Stroke {
            id,
            universe,
            color,
            point_count,
            center,
            lo,
            hi,
            closed,
        } => json!({
            "kind": "stroke",
            "id": id,
            "universe": universe,
            "color": color.as_str(),
            "point_count": point_count,
            "closed": closed,
            "center": [round_n(f64::from(center.x), 100.0), round_n(f64::from(center.y), 100.0)],
            "center_uv": [round_n(f64::from(center.u), 10_000.0), round_n(f64::from(center.v), 10_000.0)],
            "bbox": {
                "min": [round_n(f64::from(lo.x), 100.0), round_n(f64::from(lo.y), 100.0)],
                "max": [round_n(f64::from(hi.x), 100.0), round_n(f64::from(hi.y), 100.0)],
                "size": [round_n(f64::from(hi.x - lo.x), 100.0), round_n(f64::from(hi.y - lo.y), 100.0)],
            },
        }),
        AttentionEventKind::Mention {
            id,
            role,
            sender,
            target,
            text,
            stroke_ids,
            selected_node,
            reply_to,
        } => json!({
            "kind": "mention",
            "id": id,
            "role": role.as_str(),
            "sender": sender,
            "target": target,
            "text": text,
            "stroke_ids": stroke_ids,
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
        "stroke_ids": m.stroke_ids,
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

fn stroke_json(s: &StrokeRecord, now: f64) -> Json {
    let pts: Vec<Json> = s
        .points
        .iter()
        .map(|p| json!([round_n(f64::from(p.x), 10.0), round_n(f64::from(p.y), 10.0)]))
        .collect();
    json!({
        "id": s.id,
        "universe": s.universe,
        "color": s.color.as_str(),
        "closed": s.closed,
        "point_count": s.points.len(),
        "center": [round_n(f64::from(s.center.x), 100.0), round_n(f64::from(s.center.y), 100.0)],
        "center_uv": [round_n(f64::from(s.center.u), 10_000.0), round_n(f64::from(s.center.v), 10_000.0)],
        "bbox": {
            "min": [round_n(f64::from(s.lo.x), 100.0), round_n(f64::from(s.lo.y), 100.0)],
            "max": [round_n(f64::from(s.hi.x), 100.0), round_n(f64::from(s.hi.y), 100.0)],
            "size": [round_n(f64::from(s.hi.x - s.lo.x), 100.0), round_n(f64::from(s.hi.y - s.lo.y), 100.0)],
        },
        "uv_bbox": {
            "min": [round_n(f64::from(s.lo.u), 10_000.0), round_n(f64::from(s.lo.v), 10_000.0)],
            "max": [round_n(f64::from(s.hi.u), 10_000.0), round_n(f64::from(s.hi.v), 10_000.0)],
        },
        "points": pts,
        "age_s": round_age(now - s.at),
        "frame": s.frame,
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
        "hud": play.hud(),
        "preview": play.preview_node().map(ToString::to_string),
        "selected_node": att.selected_node(),
        "pointer_mode": att.pointer_mode(),
        "pointer": [round_n(f64::from(ptr.x), 100.0), round_n(f64::from(ptr.y), 100.0)],
        "pointer_uv": [round_n(f64::from(ptr.u), 10_000.0), round_n(f64::from(ptr.v), 10_000.0)],
        "pointer_inside": ptr.inside,
        "buttons": play.held_buttons(),
        "active_age_s": att.active_age_s(now).map(round_age),
        "pen_active": att.pen_active(),
        "pen_color": att.pen_color().as_str(),
        "stroke_count": att.strokes().len(),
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
    if let Some(stroke) = att.latest_stroke(None) {
        out["last_stroke"] = json!({
            "id": stroke.id,
            "universe": stroke.universe,
            "color": stroke.color.as_str(),
            "closed": stroke.closed,
            "center": [round_n(f64::from(stroke.center.x), 100.0), round_n(f64::from(stroke.center.y), 100.0)],
            "center_uv": [round_n(f64::from(stroke.center.u), 10_000.0), round_n(f64::from(stroke.center.v), 10_000.0)],
            "age_s": round_age(now - stroke.at),
            "frame": stroke.frame,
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
    stroke_id: Option<u64>,
}

fn parse_point_spec(
    obj: &Json,
    size: (u32, u32),
    play: Option<&Play>,
    active_universe: Option<&str>,
    now: f64,
    default_target: &str,
) -> Result<Option<ResolvedPoint>, Json> {
    if let Some(id_val) = obj.get("stroke_id") {
        let id = id_val
            .as_u64()
            .filter(|&n| n > 0)
            .ok_or_else(|| failure("`stroke_id` must be a positive integer"))?;
        let Some(play) = play else {
            return Err(failure(
                "`stroke_id` requires a live `entelechy-player --serve` window",
            ));
        };
        let stroke = play
            .attention()
            .stroke_by_id(id)
            .ok_or_else(|| failure(format!("no Atom Pen stroke with id {id}")))?;
        return Ok(Some(ResolvedPoint {
            point: stroke.center,
            source: "stroke",
            stroke_id: Some(stroke.id),
        }));
    }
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
            stroke_id: None,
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
            stroke_id: None,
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
    let make = |point, source, stroke_id| {
        Ok(Some(ResolvedPoint {
            point,
            source,
            stroke_id,
        }))
    };
    match target {
        "stroke" => {
            if let Some(stroke) = att.latest_stroke(active_universe) {
                make(stroke.center, "stroke", Some(stroke.id))
            } else if let Some(click) = att.last_click() {
                make(click.point, "click", None)
            } else {
                make(att.pointer(), "pointer", None)
            }
        }
        "click" => {
            if let Some(click) = att.last_click() {
                make(click.point, "click", None)
            } else {
                make(att.pointer(), "pointer", None)
            }
        }
        "pointer" => make(att.pointer(), "pointer", None),
        "mark" => {
            if let Some(mark) = att.mark(now) {
                make(mark.point, "mark", None)
            } else if let Some(click) = att.last_click() {
                make(click.point, "click", None)
            } else {
                make(att.pointer(), "pointer", None)
            }
        }
        "auto" => {
            let stroke = att.latest_stroke(active_universe);
            let click = att.last_click();
            match (stroke, click) {
                (Some(s), Some(c)) if s.at >= c.at => make(s.center, "stroke", Some(s.id)),
                (Some(s), None) => make(s.center, "stroke", Some(s.id)),
                (_, Some(c)) => make(c.point, "click", None),
                (None, None) => {
                    if let Some(mark) = att.mark(now) {
                        make(mark.point, "mark", None)
                    } else {
                        make(att.pointer(), "pointer", None)
                    }
                }
            }
        }
        other => Err(failure(format!(
            "`target` is \"stroke\", \"click\", \"pointer\", or \"mark\", not `{other}`"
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

    let active_universe: Option<String> = session
        .stage_status()
        .focused_branch
        .or_else(|| {
            session
                .multiverse_head()
                .and_then(|(b, ..)| b.map(str::to_owned))
        })
        .or_else(|| Some("main".to_owned()));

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

    // Apply optional AI visual reticle update before reading state.
    if let Some(mark_val) = request.get("mark") {
        if mark_val.is_null() {
            play.clear_attention_mark();
        } else if mark_val.is_object() {
            let Some(resolved) = parse_point_spec(
                mark_val,
                output_size,
                Some(play),
                active_universe.as_deref(),
                now,
                "auto",
            )?
            else {
                return Err(failure(
                    "`mark` needs `at`, `uv`, or an existing human stroke/click/pointer target",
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

    let clear_strokes = request
        .get("clear_strokes")
        .and_then(Json::as_bool)
        .unwrap_or(false);

    let since = request.get("since").and_then(Json::as_u64).unwrap_or(0);
    let att = play.attention();
    let recent: Vec<Json> = att
        .events_since(since)
        .into_iter()
        .map(|ev| event_json(ev, now))
        .collect();
    let strokes_json: Vec<Json> = att.strokes().iter().map(|s| stroke_json(s, now)).collect();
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
        "hud": play.hud(),
        "preview": play.preview_node().map(ToString::to_string),
        "selected_node": att.selected_node(),
        "pointer_mode": att.pointer_mode(),
        "pointer": point_json(att.pointer()),
        "dwell_s": round_age(att.dwell_s(now)),
        "buttons": play.held_buttons(),
        "keys": play.held_keys(),
        "active_age_s": att.active_age_s(now).map(round_age),
        "pen_active": att.pen_active(),
        "pen_color": att.pen_color().as_str(),
        "strokes": strokes_json,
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
        active_universe.as_deref(),
        pic_handle,
        output_size,
        now,
        request,
        &mut out,
    )?;
    attach_viewport_frame(
        session,
        Some(play),
        active_universe.as_deref(),
        pic_handle,
        play.visual_seq(),
        play.attention().seq(),
        request,
        &mut out,
    )?;
    if clear_strokes {
        let cleared = play.pen_clear(active_universe.as_deref());
        let remaining: Vec<Json> = play
            .attention()
            .strokes()
            .iter()
            .map(|s| stroke_json(s, now))
            .collect();
        out["strokes_cleared"] = json!(cleared);
        out["strokes"] = Json::Array(remaining);
    }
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
        "pen_active": false,
        "strokes": [],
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
    attach_probe_and_crop(
        session,
        None,
        None,
        pic_handle,
        output_size,
        0.0,
        raw,
        &mut out,
    )?;
    attach_viewport_frame(
        session,
        None,
        None,
        pic_handle,
        headless_vseq,
        0,
        raw,
        &mut out,
    )?;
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
    active_universe: Option<&str>,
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
        stroke_id,
    }) = parse_point_spec(request, output_size, play, active_universe, now, "auto")?
    else {
        return Err(failure(
            "probing without a live Player window requires explicit `at: [x, y]` or `uv: [u, v]`",
        ));
    };

    let resolved_stroke: Option<&StrokeRecord> =
        stroke_id.and_then(|id| play.and_then(|p| p.attention().stroke_by_id(id)));

    let mut probe_obj = serde_json::Map::new();
    probe_obj.insert("source".to_owned(), json!(resolved_from));
    if let Some(id) = stroke_id {
        probe_obj.insert("stroke_id".to_owned(), json!(id));
    }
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

            if let Some(stroke) = resolved_stroke
                && let Some(region) = probe_image_region(&image, stroke)
            {
                probe_obj.insert("region".to_owned(), region);
            }

            if let Some(side) = crop_size {
                let burn_strokes: Vec<&StrokeRecord> = play
                    .map(|p| {
                        p.attention()
                            .strokes()
                            .iter()
                            .filter(|s| {
                                stroke_id.is_some_and(|id| s.id == id)
                                    || s.matches_universe(active_universe)
                            })
                            .collect()
                    })
                    .unwrap_or_default();
                let crop_json = build_crop_png(&image, px, py, side, &burn_strokes);
                out["crop"] = crop_json;
            }
        }
    }

    if !extra_nodes.is_empty() {
        let mut sampled = serde_json::Map::new();
        for spec in &extra_nodes {
            let entry = sample_node_at(session, spec, point, resolved_stroke)?;
            sampled.insert(spec.clone(), entry);
        }
        probe_obj.insert("nodes".to_owned(), Json::Object(sampled));
    }

    out["probe"] = Json::Object(probe_obj);
    Ok(())
}

/// Crops a square `side x side` patch centered at `(cx, cy)` from `image`, burns
/// any intersecting Atom Pen strokes cleanly onto the crop, adds subtle 1px
/// Solar-Gold gap ticks pointing at the probed center pixel (never overwriting
/// the center pixel itself), and encodes it as base64 PNG.
fn build_crop_png(
    image: &entelechy_kernel::Image,
    cx: u32,
    cy: u32,
    side: u32,
    strokes: &[&StrokeRecord],
) -> Json {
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
    // Burn active Atom Pen strokes into the crop so the AI sees the exact
    // circled boundary directly inside the visual patch.
    let mut burned = 0usize;
    let mut canvas = CropCanvas {
        pixels: &mut pixels,
        cw,
        ch,
        x0,
        y0,
        img_w: w.max(1) as f32,
        img_h: h.max(1) as f32,
    };
    for stroke in strokes {
        if canvas.burn_stroke(stroke) {
            burned += 1;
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
    let mut obj = json!({
        "width": cw,
        "height": ch,
        "origin": [x0, y0],
        "center": [cx, cy],
        "format": "png",
        "data": base64(&bytes),
    });
    if burned > 0 {
        obj["strokes_drawn"] = json!(burned);
    }
    obj
}

#[allow(clippy::too_many_arguments)]
fn attach_viewport_frame(
    session: &mut Session,
    play: Option<&Play>,
    active_universe: Option<&str>,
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
    let mut pixels = image.pixels().to_vec();
    let mut luma_sum = 0.0f64;
    let mut finite_count = 0u64;
    let mut nonfinite_count = 0u64;
    for &[r, g, b, _] in &pixels {
        if r.is_finite() && g.is_finite() && b.is_finite() {
            luma_sum += 0.2126 * f64::from(r.clamp(0.0, 1.0))
                + 0.7152 * f64::from(g.clamp(0.0, 1.0))
                + 0.0722 * f64::from(b.clamp(0.0, 1.0));
            finite_count += 1;
        } else {
            nonfinite_count += 1;
        }
    }
    let mut burned = 0usize;
    if let Some(play) = play {
        let strokes: Vec<&StrokeRecord> = play
            .attention()
            .strokes()
            .iter()
            .filter(|s| {
                active_universe.is_none()
                    || s.universe.is_none()
                    || s.universe.as_deref() == active_universe
            })
            .collect();
        if !strokes.is_empty() {
            let mut canvas = CropCanvas {
                pixels: &mut pixels,
                cw: w,
                ch: h,
                x0: 0,
                y0: 0,
                img_w: w.max(1) as f32,
                img_h: h.max(1) as f32,
            };
            for stroke in &strokes {
                if canvas.burn_stroke(stroke) {
                    burned += 1;
                }
            }
        }
    }
    let bytes = png::encode(w, h, &pixels);
    let mut frame_obj = json!({
        "width": w,
        "height": h,
        "visual_seq": visual_seq,
        "luma_mean": if finite_count > 0 { round_n(luma_sum / finite_count as f64, 10_000.0) } else { 0.0 },
        "nonfinite_count": nonfinite_count,
        "format": "png",
        "data": base64(&bytes),
    });
    if burned > 0 {
        frame_obj["strokes_drawn"] = json!(burned);
    }
    out["frame"] = frame_obj;
    Ok(())
}

struct CropCanvas<'a> {
    pixels: &'a mut [[f32; 4]],
    cw: u32,
    ch: u32,
    x0: u32,
    y0: u32,
    img_w: f32,
    img_h: f32,
}

impl CropCanvas<'_> {
    fn burn_stroke(&mut self, stroke: &StrokeRecord) -> bool {
        if stroke.points.is_empty() {
            return false;
        }
        let (cw, ch, x0, y0, img_w, img_h) =
            (self.cw, self.ch, self.x0, self.y0, self.img_w, self.img_h);
        let pts: Vec<(f32, f32)> = stroke
            .points
            .iter()
            .map(|p| (p.u * img_w - x0 as f32, p.v * img_h - y0 as f32))
            .collect();
        let ink = stroke.color.rgba_f32();
        let halo = [0.04f32, 0.04, 0.06, 1.0];
        let blend = |dst: &mut [f32; 4], src: [f32; 4], a: f32| {
            let a = a.clamp(0.0, 1.0);
            if a <= 0.001 {
                return;
            }
            let inv = 1.0 - a;
            dst[0] = dst[0] * inv + src[0] * a;
            dst[1] = dst[1] * inv + src[1] * a;
            dst[2] = dst[2] * inv + src[2] * a;
            dst[3] = 1.0;
        };
        let smoothstep = |e0: f32, e1: f32, x: f32| {
            let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        };
        let mut touched = false;
        if pts.len() == 1 {
            let (px, py) = pts[0];
            let reach = 8i32;
            let bx0 = (px.floor() as i32 - reach).max(0) as u32;
            let by0 = (py.floor() as i32 - reach).max(0) as u32;
            let bx1 = (px.ceil() as i32 + reach).min(cw as i32 - 1);
            let by1 = (py.ceil() as i32 + reach).min(ch as i32 - 1);
            if bx1 < bx0 as i32 || by1 < by0 as i32 {
                return false;
            }
            for y in by0..=(by1 as u32) {
                for x in bx0..=(bx1 as u32) {
                    let d = (x as f32 + 0.5 - px).hypot(y as f32 + 0.5 - py);
                    let ring = (d - 5.0).abs();
                    let a = 1.0 - smoothstep(0.6, 1.7, ring);
                    if a > 0.01 {
                        touched = true;
                        blend(&mut self.pixels[(y * cw + x) as usize], ink, a);
                    }
                }
            }
            return touched;
        }
        let seg_count = if stroke.closed && pts.len() >= 3 {
            pts.len()
        } else {
            pts.len() - 1
        };
        let core_r = 1.15f32;
        let halo_r = 2.35f32;
        let aa = 0.7f32;
        let pad = (halo_r + aa + 1.0).ceil() as i32;
        for seg in 0..seg_count {
            let (ax, ay) = pts[seg];
            let (bx, by) = pts[(seg + 1) % pts.len()];
            let bx0 = (ax.min(bx).floor() as i32 - pad).max(0) as u32;
            let by0 = (ay.min(by).floor() as i32 - pad).max(0) as u32;
            let bx1 = (ax.max(bx).ceil() as i32 + pad).min(cw as i32 - 1);
            let by1 = (ay.max(by).ceil() as i32 + pad).min(ch as i32 - 1);
            if bx1 < bx0 as i32 || by1 < by0 as i32 {
                continue;
            }
            let abx = bx - ax;
            let aby = by - ay;
            let len2 = abx * abx + aby * aby;
            for y in by0..=(by1 as u32) {
                let fy = y as f32 + 0.5;
                for x in bx0..=(bx1 as u32) {
                    let fx = x as f32 + 0.5;
                    let t = if len2 > 1e-6 {
                        ((fx - ax) * abx + (fy - ay) * aby) / len2
                    } else {
                        0.0
                    }
                    .clamp(0.0, 1.0);
                    let d = (fx - (ax + abx * t)).hypot(fy - (ay + aby * t));
                    if d > halo_r + aa {
                        continue;
                    }
                    touched = true;
                    let idx = (y * cw + x) as usize;
                    let ha = (1.0 - smoothstep(halo_r - aa, halo_r + aa, d)) * 0.55;
                    blend(&mut self.pixels[idx], halo, ha);
                    let ia = 1.0 - smoothstep(core_r - aa, core_r + aa, d);
                    blend(&mut self.pixels[idx], ink, ia);
                }
            }
        }
        touched
    }
}

fn point_in_polygon(px: f32, py: f32, poly: &[(f32, f32)]) -> bool {
    let mut inside = false;
    let n = poly.len();
    if n < 3 {
        return false;
    }
    let mut j = n - 1;
    for i in 0..n {
        let (xi, yi) = poly[i];
        let (xj, yj) = poly[j];
        let crosses = ((yi > py) != (yj > py)) && (px < (xj - xi) * (py - yi) / (yj - yi) + xi);
        if crosses {
            inside = !inside;
        }
        j = i;
    }
    inside
}

/// Computes 2D spatial color, luminance, and non-finite statistics across an
/// Atom Pen stroke's interior polygon (falling back to its bounding box for
/// open lines or narrow loops).
fn probe_image_region(image: &entelechy_kernel::Image, stroke: &StrokeRecord) -> Option<Json> {
    let w = image.width();
    let h = image.height();
    if w == 0 || h == 0 || stroke.points.is_empty() {
        return None;
    }
    let wf = w as f32;
    let hf = h as f32;
    let x0 = ((stroke.lo.u * wf).floor() as i64).clamp(0, i64::from(w - 1)) as u32;
    let y0 = ((stroke.lo.v * hf).floor() as i64).clamp(0, i64::from(h - 1)) as u32;
    let x1 = ((stroke.hi.u * wf).ceil() as i64).clamp(i64::from(x0), i64::from(w - 1)) as u32;
    let y1 = ((stroke.hi.v * hf).ceil() as i64).clamp(i64::from(y0), i64::from(h - 1)) as u32;
    let bw = x1 - x0 + 1;
    let bh = y1 - y0 + 1;
    let step = (((u64::from(bw) * u64::from(bh)) as f64) / 16_384.0)
        .sqrt()
        .ceil()
        .max(1.0) as u32;
    let poly: Vec<(f32, f32)> = stroke.points.iter().map(|p| (p.u * wf, p.v * hf)).collect();
    let try_poly = stroke.closed && poly.len() >= 3 && bw >= 3 && bh >= 3;
    let pixels = image.pixels();

    let scan = |use_poly: bool| -> (u64, u64, [f64; 4], f64, f64) {
        let mut samples = 0u64;
        let mut nonfinite = 0u64;
        let mut sum = [0.0f64; 4];
        let mut min_luma = f64::INFINITY;
        let mut max_luma = f64::NEG_INFINITY;
        let mut y = y0;
        while y <= y1 {
            let fy = y as f32 + 0.5;
            let row = (y as usize) * (w as usize);
            let mut x = x0;
            while x <= x1 {
                if !use_poly || point_in_polygon(x as f32 + 0.5, fy, &poly) {
                    let c = pixels[row + x as usize];
                    samples += 1;
                    if c.iter().all(|v| v.is_finite()) {
                        for k in 0..4 {
                            sum[k] += f64::from(c[k]);
                        }
                        let luma = 0.2126 * f64::from(c[0])
                            + 0.7152 * f64::from(c[1])
                            + 0.0722 * f64::from(c[2]);
                        min_luma = min_luma.min(luma);
                        max_luma = max_luma.max(luma);
                    } else {
                        nonfinite += 1;
                    }
                }
                x = x.saturating_add(step);
            }
            y = y.saturating_add(step);
        }
        (samples, nonfinite, sum, min_luma, max_luma)
    };

    let (used_poly, (samples, nonfinite, sum, min_luma, max_luma)) = if try_poly {
        let res = scan(true);
        if res.0 > 0 {
            (true, res)
        } else {
            (false, scan(false))
        }
    } else {
        (false, scan(false))
    };

    if samples == 0 {
        return None;
    }
    let finite = samples.saturating_sub(nonfinite);
    let mean = if finite > 0 {
        let inv = 1.0 / finite as f64;
        [sum[0] * inv, sum[1] * inv, sum[2] * inv, sum[3] * inv]
    } else {
        [0.0; 4]
    };
    let mean_hex = format!(
        "#{:02X}{:02X}{:02X}",
        entelechy_formats::byte(mean[0] as f32),
        entelechy_formats::byte(mean[1] as f32),
        entelechy_formats::byte(mean[2] as f32),
    );
    Some(json!({
        "bbox": {
            "min": [x0, y0],
            "max": [x1, y1],
            "size": [bw, bh],
        },
        "samples": samples,
        "inside_polygon": used_poly,
        "mean_rgba": [
            round_n(mean[0], 10_000.0),
            round_n(mean[1], 10_000.0),
            round_n(mean[2], 10_000.0),
            round_n(mean[3], 10_000.0),
        ],
        "mean_hex": mean_hex,
        "min_luma": if min_luma.is_finite() { json!(round_n(min_luma, 10_000.0)) } else { Json::Null },
        "max_luma": if max_luma.is_finite() { json!(round_n(max_luma, 10_000.0)) } else { Json::Null },
        "nonfinite_count": nonfinite,
    }))
}

/// Samples a `Grid` port at `point`'s UV (or element `0` for `Rows(1)` state
/// ports such as `cam.result` / `lens.result` / `energy.next`), and attaches
/// 2D region `min`/`max`/`mean`/`nonfinite_count` stats when probing a `Grid`
/// through an Atom Pen stroke.
fn sample_node_at(
    session: &mut Session,
    spec: &str,
    point: AttentionPoint,
    stroke: Option<&StrokeRecord>,
) -> Result<Json, Json> {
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
    let mut entry = json!({
        "node": node_id.to_string(),
        "port": port_name,
        "at": coord_json,
        "value": decoded,
    });
    if let (Domain::Grid(w, h), Some(stroke)) = (domain, stroke)
        && let Some(region) = probe_grid_region(data, w, h, stroke, field_names.as_deref())
    {
        entry["region"] = region;
    }
    Ok(entry)
}

fn probe_grid_region(
    data: &entelechy_kernel::FieldData,
    w: u32,
    h: u32,
    stroke: &StrokeRecord,
    names: Option<&[String]>,
) -> Option<Json> {
    if w == 0 || h == 0 || stroke.points.is_empty() {
        return None;
    }
    let schema = data.schema();
    let scalars = schema.scalars();
    let stride = schema.value_words();
    if stride == 0 || scalars.is_empty() {
        return None;
    }
    let mut chan_offsets: Vec<(usize, Scalar)> = Vec::new();
    let mut w_idx = 0usize;
    while w_idx < scalars.len() {
        let s = scalars[w_idx];
        chan_offsets.push((w_idx, s));
        w_idx += s.words();
    }
    let n_ch = chan_offsets.len();
    let wf = w as f32;
    let hf = h as f32;
    let gx0 = ((stroke.lo.u * wf).floor() as i64).clamp(0, i64::from(w - 1)) as u32;
    let gy0 = ((stroke.lo.v * hf).floor() as i64).clamp(0, i64::from(h - 1)) as u32;
    let gx1 = ((stroke.hi.u * wf).ceil() as i64).clamp(i64::from(gx0), i64::from(w - 1)) as u32;
    let gy1 = ((stroke.hi.v * hf).ceil() as i64).clamp(i64::from(gy0), i64::from(h - 1)) as u32;
    let bw = gx1 - gx0 + 1;
    let bh = gy1 - gy0 + 1;
    let step = (((u64::from(bw) * u64::from(bh)) as f64) / 4_096.0)
        .sqrt()
        .ceil()
        .max(1.0) as u32;
    let poly: Vec<(f32, f32)> = stroke.points.iter().map(|p| (p.u * wf, p.v * hf)).collect();
    let try_poly = stroke.closed && poly.len() >= 3 && bw >= 3 && bh >= 3;
    let words = data.values();

    let scan = |use_poly: bool| {
        let mut samples = 0u64;
        let mut nonfinite = 0u64;
        let mut mins = vec![f64::INFINITY; n_ch];
        let mut maxs = vec![f64::NEG_INFINITY; n_ch];
        let mut sums = vec![0.0f64; n_ch];
        let mut counts = vec![0u64; n_ch];
        let mut y = gy0;
        while y <= gy1 {
            let fy = y as f32 + 0.5;
            let row = (y as usize) * (w as usize);
            let mut x = gx0;
            while x <= gx1 {
                if !use_poly || point_in_polygon(x as f32 + 0.5, fy, &poly) {
                    let start = (row + x as usize).saturating_mul(stride);
                    if start + stride <= words.len() {
                        let ew = &words[start..start + stride];
                        samples += 1;
                        let mut cell_bad = false;
                        for (ci, &(off, sc)) in chan_offsets.iter().enumerate() {
                            let val = match sc {
                                Scalar::Float => Some(f64::from(f32::from_bits(ew[off]))),
                                Scalar::Int => Some(f64::from(ew[off] as i32)),
                                Scalar::Bool => Some(if ew[off] != 0 { 1.0 } else { 0.0 }),
                                Scalar::Double => {
                                    let bits = u64::from(ew[off]) | (u64::from(ew[off + 1]) << 32);
                                    Some(f64::from_bits(bits))
                                }
                                Scalar::Long => {
                                    let bits = u64::from(ew[off]) | (u64::from(ew[off + 1]) << 32);
                                    Some((bits as i64) as f64)
                                }
                            };
                            if let Some(v) = val {
                                if v.is_finite() {
                                    mins[ci] = mins[ci].min(v);
                                    maxs[ci] = maxs[ci].max(v);
                                    sums[ci] += v;
                                    counts[ci] += 1;
                                } else {
                                    cell_bad = true;
                                }
                            }
                        }
                        if cell_bad {
                            nonfinite += 1;
                        }
                    }
                }
                x = x.saturating_add(step);
            }
            y = y.saturating_add(step);
        }
        (samples, nonfinite, mins, maxs, sums, counts)
    };

    let (samples, nonfinite, mins, maxs, sums, counts) = if try_poly {
        let res = scan(true);
        if res.0 > 0 { res } else { scan(false) }
    } else {
        scan(false)
    };
    if samples == 0 {
        return None;
    }
    let pack = |vals: Vec<Json>| -> Json {
        if vals.len() == 1 {
            return vals.into_iter().next().unwrap_or(Json::Null);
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
    };
    let fmt_opt = |v: f64| {
        if v.is_finite() {
            json!(round_n(v, 100_000.0))
        } else {
            Json::Null
        }
    };
    let min_j = pack(mins.into_iter().map(fmt_opt).collect());
    let max_j = pack(maxs.into_iter().map(fmt_opt).collect());
    let mean_j = pack(
        sums.into_iter()
            .zip(counts)
            .map(|(s, c)| {
                if c > 0 {
                    fmt_opt(s / c as f64)
                } else {
                    Json::Null
                }
            })
            .collect(),
    );
    Some(json!({
        "bbox": [[gx0, gy0], [gx1, gy1]],
        "samples": samples,
        "min": min_j,
        "max": max_j,
        "mean": mean_j,
        "nonfinite_count": nonfinite,
    }))
}

fn decode_element_json(schema: &Schema, words: &[u32], names: Option<&[String]>) -> Json {
    let scalars = schema.scalars();
    let mut vals: Vec<Json> = Vec::new();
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
    fn attention_round_trips_mentions_presence_and_replies() {
        let mut session =
            Session::open(std::path::Path::new("mem://test/scene.esn"), None, 1 << 20);
        let mut play = Play::new(|| 10.0);
        play.set_selected_node(Some("fire".into()));
        let mention =
            play.push_human_mention("gemini", "让火焰更柔和", vec![1], Some("main".into()));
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
                "progress": "正在查阅 kernels/fire8.ent..."
            }),
        )
        .expect("working status succeeds");
        assert_eq!(work["pending_mentions"].as_array().unwrap().len(), 0);
        assert_eq!(work["mentions"][0]["status"], json!("working"));
        assert_eq!(
            work["mentions"][0]["progress"],
            json!("正在查阅 kernels/fire8.ent...")
        );
        assert_eq!(work["agents_online"][0]["active_intent"], json!(1));
        assert_eq!(
            work["agents_online"][0]["progress"],
            json!("正在查阅 kernels/fire8.ent...")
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
                "reply": "已柔化火焰边缘并降低噪点。"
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
        let m3 = play.push_human_mention("gemini", "误发指令", vec![], Some("main".into()));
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
