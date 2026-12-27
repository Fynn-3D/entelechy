//! Pure formatting, parameter scrubbing, text wrapping, and UTF-8 cursor helpers
//! shared by the Studio Inspector tabs and input handlers.

use entelechy_kernel::Value;
use entelechy_session::Session;
use entelechy_stage::hud;

pub(super) fn fmt_bytes(bytes: u64) -> String {
    const KB: u64 = 1024;
    const MB: u64 = 1024 * 1024;
    const GB: u64 = 1024 * 1024 * 1024;
    if bytes >= GB {
        format!("{:.1}gb", bytes as f64 / GB as f64)
    } else if bytes >= MB {
        format!("{:.1}mb", bytes as f64 / MB as f64)
    } else if bytes >= KB {
        format!("{:.0}kb", bytes as f64 / KB as f64)
    } else {
        format!("{bytes}b")
    }
}

pub(super) fn current_param_value(session: &Session, name: &str) -> Option<Value> {
    if let Some(v) = session.params().get(name) {
        return Some(v.clone());
    }
    session
        .graph()?
        .params
        .iter()
        .find(|p| p.name == name)
        .map(|p| p.default.clone())
}

/// Resolves the effective current value of a node-local Kernel parameter
/// (explicit literal override in `.esn` shaped to the Kernel's declared param
/// type, or the Kernel manifest default).
pub(super) fn current_node_param_value(
    session: &Session,
    node_id: &str,
    name: &str,
) -> Option<Value> {
    let graph = session.graph()?;
    let node = graph.nodes.iter().find(|n| &*n.id.0 == node_id)?;
    let default_val = session.runtime().kernel(&node.kernel).and_then(|kv| {
        kv.manifest()
            .params
            .iter()
            .find(|p| p.name == name)
            .map(|p| p.default.clone())
    });
    if let Some(entelechy_graph::ParamValue::Literal(v)) = node.params.get(name) {
        return Some(
            default_val
                .as_ref()
                .and_then(|d| v.shaped_like(d))
                .unwrap_or_else(|| v.clone()),
        );
    }
    default_val
}

/// Parses a user-typed literal and coerces it into `template`'s value shape.
pub(super) fn parse_value_like(raw: &str, template: &Value, name: &str) -> Result<Value, String> {
    let s = raw.trim();
    let parsed = if s.eq_ignore_ascii_case("true") {
        Value::Bool(true)
    } else if s.eq_ignore_ascii_case("false") {
        Value::Bool(false)
    } else if s.contains(',') {
        let parts: Result<Vec<f32>, _> = s
            .trim_matches(|c| c == '(' || c == ')' || c == '[' || c == ']')
            .split(',')
            .map(|p| p.trim().parse::<f32>())
            .collect();
        let nums = parts.map_err(|_| format!("invalid vector value `{raw}` for `{name}`"))?;
        match nums.as_slice() {
            [x, y] => Value::Vec2([*x, *y]),
            [x, y, z] => Value::Vec3([*x, *y, *z]),
            [x, y, z, w] => Value::Vec4([*x, *y, *z, *w]),
            _ => return Err(format!("vector value `{raw}` must have 2, 3, or 4 values")),
        }
    } else if let Ok(i) = s.parse::<i32>()
        && !s.contains('.')
    {
        Value::Int(i)
    } else if let Ok(f) = s.parse::<f32>() {
        Value::Float(f)
    } else {
        return Err(format!("cannot parse `{raw}` for `{name}`"));
    };
    parsed
        .shaped_like(template)
        .ok_or_else(|| format!("value `{raw}` does not match `{name}` type"))
}

pub(super) fn component_label(idx: usize) -> char {
    match idx {
        0 => 'x',
        1 => 'y',
        2 => 'z',
        _ => 'w',
    }
}

pub(super) fn format_float(v: f32) -> String {
    if !v.is_finite() {
        return "0".to_owned();
    }
    let abs = v.abs();
    if abs >= 100.0 {
        format!("{v:.1}")
    } else if abs >= 10.0 {
        format!("{v:.2}")
    } else {
        let s = format!("{v:.3}");
        let trimmed = s.trim_end_matches('0').trim_end_matches('.');
        if trimmed == "-0" || trimmed.is_empty() {
            "0".to_owned()
        } else {
            trimmed.to_owned()
        }
    }
}

pub(super) fn format_edit_value(val: &Value, component: Option<usize>) -> String {
    match (val, component) {
        (Value::Float(f), _) => format_float(*f),
        (Value::Double(d), _) => format_float(*d as f32),
        (Value::Int(i), _) => i.to_string(),
        (Value::Vec2(v), Some(i)) if i < 2 => format_float(v[i]),
        (Value::Vec3(v), Some(i)) if i < 3 => format_float(v[i]),
        (Value::Vec4(v), Some(i)) if i < 4 => format_float(v[i]),
        (Value::IVec2(v), Some(i)) if i < 2 => v[i].to_string(),
        (Value::IVec3(v), Some(i)) if i < 3 => v[i].to_string(),
        (Value::IVec4(v), Some(i)) if i < 4 => v[i].to_string(),
        _ => format!("{val}"),
    }
}

pub(super) fn vec_color_swatch(val: &Value) -> Option<u32> {
    let rgb = match val {
        Value::Vec3([r, g, b]) | Value::Vec4([r, g, b, _])
            if (0.0..=1.0).contains(r) && (0.0..=1.0).contains(g) && (0.0..=1.0).contains(b) =>
        {
            (*r, *g, *b)
        }
        _ => return None,
    };
    let to_u8 = |c: f32| (c.clamp(0.0, 1.0) * 255.0).round() as u32;
    Some((to_u8(rgb.0) << 16) | (to_u8(rgb.1) << 8) | to_u8(rgb.2))
}

/// Whether a live scene parameter value meaningfully differs from its authored
/// default (using a small floating-point epsilon so resetting a param or
/// scrubbing it back to default clears the modified badge and reset icon).
pub(super) fn value_differs_from_default(cur: &Value, default: &Value) -> bool {
    const EPS_F32: f32 = 1e-5;
    const EPS_F64: f64 = 1e-6;
    match (cur, default) {
        (Value::Float(a), Value::Float(b)) => (a - b).abs() > EPS_F32,
        (Value::Double(a), Value::Double(b)) => (a - b).abs() > EPS_F64,
        (Value::Vec2(a), Value::Vec2(b)) => {
            a.iter().zip(b.iter()).any(|(x, y)| (x - y).abs() > EPS_F32)
        }
        (Value::Vec3(a), Value::Vec3(b)) => {
            a.iter().zip(b.iter()).any(|(x, y)| (x - y).abs() > EPS_F32)
        }
        (Value::Vec4(a), Value::Vec4(b)) => {
            a.iter().zip(b.iter()).any(|(x, y)| (x - y).abs() > EPS_F32)
        }
        _ => cur != default,
    }
}

pub(super) fn scalar_fill_ratio(
    cur: f64,
    default: &Value,
    ui_meta: Option<&entelechy_session::ParamUiMeta>,
) -> f32 {
    if let Some(meta) = ui_meta
        && let (Some(lo), Some(hi)) = (meta.min, meta.max)
        && hi > lo
    {
        return ((cur - lo) / (hi - lo)).clamp(0.0, 1.0) as f32;
    }
    let def = match default {
        Value::Float(f) => *f as f64,
        Value::Double(d) => *d,
        Value::Int(i) => *i as f64,
        _ => 1.0,
    };
    if def > 0.0 && def < 1.0 && (0.0..=1.0).contains(&cur) {
        return cur.clamp(0.0, 1.0) as f32;
    }
    let span = if def.abs() >= 1.0 {
        (def.abs() * 2.0).max(1.0)
    } else {
        cur.abs().max(1.0)
    };
    if cur < 0.0 {
        ((cur + span) / (2.0 * span)).clamp(0.0, 1.0) as f32
    } else {
        (cur / span).clamp(0.0, 1.0) as f32
    }
}

fn scrub_float(start: f32, dx_logical: f64, shift: bool) -> f32 {
    let base_speed = (start.abs() as f64).max(1.0) * 0.005;
    let speed = if shift { base_speed * 0.1 } else { base_speed };
    let next = start as f64 + dx_logical * speed;
    (next * 1000.0).round() as f32 / 1000.0
}

fn scrub_int(start: i32, dx_logical: f64, shift: bool) -> i32 {
    let px_per_step = if shift { 16.0 } else { 6.0 };
    let delta = (dx_logical / px_per_step).round() as i32;
    start.saturating_add(delta)
}

pub(super) fn scrub_value(
    start: &Value,
    component: Option<usize>,
    dx_logical: f64,
    shift: bool,
) -> Option<Value> {
    match (start, component) {
        (Value::Float(f), None) => Some(Value::Float(scrub_float(*f, dx_logical, shift))),
        (Value::Double(d), None) => Some(Value::Double(
            scrub_float(*d as f32, dx_logical, shift) as f64
        )),
        (Value::Int(i), None) => Some(Value::Int(scrub_int(*i, dx_logical, shift))),
        (Value::Vec2(v), Some(idx)) if idx < 2 => {
            let mut next = *v;
            next[idx] = scrub_float(next[idx], dx_logical, shift);
            Some(Value::Vec2(next))
        }
        (Value::Vec3(v), Some(idx)) if idx < 3 => {
            let mut next = *v;
            next[idx] = scrub_float(next[idx], dx_logical, shift);
            Some(Value::Vec3(next))
        }
        (Value::Vec4(v), Some(idx)) if idx < 4 => {
            let mut next = *v;
            next[idx] = scrub_float(next[idx], dx_logical, shift);
            Some(Value::Vec4(next))
        }
        (Value::IVec2(v), Some(idx)) if idx < 2 => {
            let mut next = *v;
            next[idx] = scrub_int(next[idx], dx_logical, shift);
            Some(Value::IVec2(next))
        }
        (Value::IVec3(v), Some(idx)) if idx < 3 => {
            let mut next = *v;
            next[idx] = scrub_int(next[idx], dx_logical, shift);
            Some(Value::IVec3(next))
        }
        (Value::IVec4(v), Some(idx)) if idx < 4 => {
            let mut next = *v;
            next[idx] = scrub_int(next[idx], dx_logical, shift);
            Some(Value::IVec4(next))
        }
        _ => None,
    }
}

pub(super) fn nudge_value(
    cur: &Value,
    component: Option<usize>,
    steps: i32,
    shift: bool,
) -> Option<Value> {
    let f_step = |v: f32| {
        let base = if v.abs() >= 10.0 {
            0.5
        } else if v.abs() >= 2.0 {
            0.1
        } else {
            0.05
        };
        let d = if shift { base * 0.1 } else { base } * steps as f32;
        ((v + d) * 1000.0).round() / 1000.0
    };
    match (cur, component) {
        (Value::Float(f), None) => Some(Value::Float(f_step(*f))),
        (Value::Double(d), None) => Some(Value::Double(f_step(*d as f32) as f64)),
        (Value::Int(i), None) => Some(Value::Int(i.saturating_add(steps))),
        (Value::Vec2(v), Some(idx)) if idx < 2 => {
            let mut next = *v;
            next[idx] = f_step(next[idx]);
            Some(Value::Vec2(next))
        }
        (Value::Vec3(v), Some(idx)) if idx < 3 => {
            let mut next = *v;
            next[idx] = f_step(next[idx]);
            Some(Value::Vec3(next))
        }
        (Value::Vec4(v), Some(idx)) if idx < 4 => {
            let mut next = *v;
            next[idx] = f_step(next[idx]);
            Some(Value::Vec4(next))
        }
        (Value::IVec2(v), Some(idx)) if idx < 2 => {
            let mut next = *v;
            next[idx] = next[idx].saturating_add(steps);
            Some(Value::IVec2(next))
        }
        (Value::IVec3(v), Some(idx)) if idx < 3 => {
            let mut next = *v;
            next[idx] = next[idx].saturating_add(steps);
            Some(Value::IVec3(next))
        }
        (Value::IVec4(v), Some(idx)) if idx < 4 => {
            let mut next = *v;
            next[idx] = next[idx].saturating_add(steps);
            Some(Value::IVec4(next))
        }
        _ => None,
    }
}

pub(super) fn replace_component(cur: &Value, idx: usize, raw: &str) -> Option<Value> {
    match cur {
        Value::Vec2(v) if idx < 2 => {
            let mut next = *v;
            next[idx] = raw.parse().ok()?;
            Some(Value::Vec2(next))
        }
        Value::Vec3(v) if idx < 3 => {
            let mut next = *v;
            next[idx] = raw.parse().ok()?;
            Some(Value::Vec3(next))
        }
        Value::Vec4(v) if idx < 4 => {
            let mut next = *v;
            next[idx] = raw.parse().ok()?;
            Some(Value::Vec4(next))
        }
        Value::IVec2(v) if idx < 2 => {
            let mut next = *v;
            next[idx] = raw.parse().ok()?;
            Some(Value::IVec2(next))
        }
        Value::IVec3(v) if idx < 3 => {
            let mut next = *v;
            next[idx] = raw.parse().ok()?;
            Some(Value::IVec3(next))
        }
        Value::IVec4(v) if idx < 4 => {
            let mut next = *v;
            next[idx] = raw.parse().ok()?;
            Some(Value::IVec4(next))
        }
        _ => None,
    }
}

pub(super) fn wrap_text_cols(text: &str, max_cols: usize, cont_indent: &str) -> Vec<String> {
    let limit = max_cols.max(8);
    if hud::str_display_cols(text) <= limit {
        return vec![text.to_owned()];
    }
    let chars: Vec<char> = text.chars().collect();
    let indent_cols = hud::str_display_cols(cont_indent);
    let cont_limit = limit.saturating_sub(indent_cols).max(4);
    let mut out = Vec::new();
    let mut pos = 0usize;
    let mut first = true;
    while pos < chars.len() {
        let cap = if first { limit } else { cont_limit };
        let mut cols = 0usize;
        let mut end = pos;
        let mut last_ws = None;
        while end < chars.len() {
            let cw = hud::char_display_cols(chars[end]);
            if cols + cw > cap && end > pos {
                break;
            }
            if chars[end].is_whitespace() {
                last_ws = Some(end);
            }
            cols += cw;
            end += 1;
        }
        let take_end = if end < chars.len() {
            if let Some(ws) = last_ws {
                let ws_cols: usize = chars[pos..ws]
                    .iter()
                    .map(|&c| hud::char_display_cols(c))
                    .sum();
                if ws_cols >= cap / 2 { ws + 1 } else { end }
            } else {
                end
            }
        } else {
            end
        };
        let chunk: String = chars[pos..take_end].iter().collect();
        let trimmed = chunk.trim_end();
        if first {
            out.push(trimmed.to_owned());
            first = false;
        } else {
            out.push(format!("{cont_indent}{}", trimmed.trim_start()));
        }
        pos = take_end;
        while pos < chars.len() && chars[pos].is_whitespace() && take_end < chars.len() {
            pos += 1;
        }
    }
    if out.is_empty() {
        out.push(String::new());
    }
    out
}

pub(super) fn ghost_suffix(input: &str, completion: &str) -> Option<String> {
    let clean = input.trim_start_matches(':');
    if clean.is_empty() || completion.len() <= clean.len() {
        return None;
    }
    let prefix = completion.get(..clean.len())?;
    if prefix.eq_ignore_ascii_case(clean) {
        Some(completion[clean.len()..].to_owned())
    } else {
        None
    }
}

pub(super) fn short_from(from: &str) -> String {
    if let Some(n) = from.strip_prefix("websocket ") {
        format!("ws{n}")
    } else if let Some(n) = from.strip_prefix("socket ") {
        format!("s{n}")
    } else {
        from.to_owned()
    }
}

fn byte_index_at(s: &str, char_pos: usize) -> usize {
    s.char_indices()
        .nth(char_pos)
        .map(|(i, _)| i)
        .unwrap_or(s.len())
}

pub(super) fn insert_at(buf: &mut String, cursor: &mut usize, text: &str) {
    let clean: String = text.chars().filter(|c| !c.is_control()).collect();
    if clean.is_empty() {
        return;
    }
    let idx = byte_index_at(buf, *cursor);
    buf.insert_str(idx, &clean);
    *cursor += clean.chars().count();
}

pub(super) fn backspace_at(buf: &mut String, cursor: &mut usize) {
    if *cursor == 0 {
        return;
    }
    let end = byte_index_at(buf, *cursor);
    let start = byte_index_at(buf, *cursor - 1);
    buf.replace_range(start..end, "");
    *cursor -= 1;
}

pub(super) fn delete_at(buf: &mut String, cursor: usize) {
    let len = buf.chars().count();
    if cursor >= len {
        return;
    }
    let start = byte_index_at(buf, cursor);
    let end = byte_index_at(buf, cursor + 1);
    buf.replace_range(start..end, "");
}
