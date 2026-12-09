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
use entelechy_session::play::attention::{AttentionEvent, AttentionEventKind, AttentionPoint};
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
    };
    base["seq"] = json!(ev.seq);
    base["age_s"] = json!(round_age(now - ev.at));
    base["frame"] = json!(ev.frame);
    base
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
        "pointer_mode": att.pointer_mode(),
        "pointer": [round_n(f64::from(ptr.x), 100.0), round_n(f64::from(ptr.y), 100.0)],
        "pointer_uv": [round_n(f64::from(ptr.u), 10_000.0), round_n(f64::from(ptr.v), 10_000.0)],
        "pointer_inside": ptr.inside,
        "buttons": play.held_buttons(),
        "active_age_s": att.active_age_s(now).map(round_age),
        "seq": att.seq(),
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

fn parse_point_spec(
    obj: &Json,
    size: (u32, u32),
    play: Option<&Play>,
    now: f64,
    default_target: &str,
) -> Result<Option<(AttentionPoint, &'static str)>, Json> {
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
        return Ok(Some((
            AttentionPoint::from_output(cx, cy, size, true),
            "at",
        )));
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
        return Ok(Some((AttentionPoint::from_uv(u, v, size), "uv")));
    }
    let Some(play) = play else {
        return Ok(None);
    };
    let att = play.attention();
    let target = obj
        .get("target")
        .and_then(Json::as_str)
        .unwrap_or(default_target);
    match target {
        "click" => {
            if let Some(click) = att.last_click() {
                Ok(Some((click.point, "click")))
            } else {
                Ok(Some((att.pointer(), "pointer")))
            }
        }
        "pointer" => Ok(Some((att.pointer(), "pointer"))),
        "mark" => {
            if let Some(mark) = att.mark(now) {
                Ok(Some((mark.point, "mark")))
            } else if let Some(click) = att.last_click() {
                Ok(Some((click.point, "click")))
            } else {
                Ok(Some((att.pointer(), "pointer")))
            }
        }
        "auto" => {
            if let Some(click) = att.last_click() {
                Ok(Some((click.point, "click")))
            } else if let Some(mark) = att.mark(now) {
                Ok(Some((mark.point, "mark")))
            } else {
                Ok(Some((att.pointer(), "pointer")))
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

    // Apply optional AI visual reticle update before reading state.
    if let Some(mark_val) = request.get("mark") {
        if mark_val.is_null() {
            play.clear_attention_mark();
        } else if mark_val.is_object() {
            let Some((point, _)) =
                parse_point_spec(mark_val, output_size, Some(play), now, "click")?
            else {
                return Err(failure(
                    "`mark` needs `at`, `uv`, or an existing human pointer/click target",
                ));
            };
            let label = mark_val
                .get("label")
                .and_then(Json::as_str)
                .map(str::to_owned);
            let ttl_s = mark_val.get("ttl_s").and_then(Json::as_f64);
            play.set_attention_mark(point, label, ttl_s);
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
        "pointer_mode": att.pointer_mode(),
        "pointer": point_json(att.pointer()),
        "dwell_s": round_age(att.dwell_s(now)),
        "buttons": play.held_buttons(),
        "keys": play.held_keys(),
        "active_age_s": att.active_age_s(now).map(round_age),
        "seq": att.seq(),
        "recent": recent,
    });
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
    let mut out = json!({
        "window": false,
        "output_size": [output_size.0, output_size.1],
        "seq": 0,
        "recent": [],
    });
    attach_universe_context(session, &mut out);
    attach_probe_and_crop(session, None, pic_handle, output_size, 0.0, raw, &mut out)?;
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

    let Some((point, resolved_from)) = parse_point_spec(request, output_size, play, now, "auto")?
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
                let crop_json = build_crop_png(&image, px, py, side);
                out["crop"] = crop_json;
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

/// Crops a square `side x side` patch centered at `(cx, cy)` from `image` with
/// subtle 1px Solar-Gold gap ticks pointing at the probed center pixel (never
/// overwriting the center pixel itself!) and encodes it as base64 PNG.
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
