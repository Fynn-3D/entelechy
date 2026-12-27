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

/// Parses `#RGB`, `#RRGGBB`, or `#RRGGBBAA` into normalized `[r, g, b, a]` floats.
pub(super) fn parse_hex_rgba(raw: &str) -> Option<[f32; 4]> {
    let hex = raw.trim().strip_prefix('#')?;
    let bytes = hex.as_bytes();
    let hex_byte = |hi: u8, lo: u8| -> Option<u8> {
        let h = (hi as char).to_digit(16)? as u8;
        let l = (lo as char).to_digit(16)? as u8;
        Some((h << 4) | l)
    };
    let round3 = |u: u8| (f32::from(u) / 255.0 * 1000.0).round() / 1000.0;
    match bytes.len() {
        3 => {
            let r = hex_byte(bytes[0], bytes[0])?;
            let g = hex_byte(bytes[1], bytes[1])?;
            let b = hex_byte(bytes[2], bytes[2])?;
            Some([round3(r), round3(g), round3(b), 1.0])
        }
        6 => {
            let r = hex_byte(bytes[0], bytes[1])?;
            let g = hex_byte(bytes[2], bytes[3])?;
            let b = hex_byte(bytes[4], bytes[5])?;
            Some([round3(r), round3(g), round3(b), 1.0])
        }
        8 => {
            let r = hex_byte(bytes[0], bytes[1])?;
            let g = hex_byte(bytes[2], bytes[3])?;
            let b = hex_byte(bytes[4], bytes[5])?;
            let a = hex_byte(bytes[6], bytes[7])?;
            Some([round3(r), round3(g), round3(b), round3(a)])
        }
        _ => None,
    }
}

/// Formats normalized RGBA floats into `#RRGGBB` (or `#RRGGBBAA` when `with_alpha`).
pub(super) fn format_hex_rgba(rgba: [f32; 4], with_alpha: bool) -> String {
    let to_u8 = |c: f32| (c.clamp(0.0, 1.0) * 255.0).round() as u8;
    let (r, g, b, a) = (
        to_u8(rgba[0]),
        to_u8(rgba[1]),
        to_u8(rgba[2]),
        to_u8(rgba[3]),
    );
    if with_alpha {
        format!("#{r:02X}{g:02X}{b:02X}{a:02X}")
    } else {
        format!("#{r:02X}{g:02X}{b:02X}")
    }
}

/// Extracts normalized `[r, g, b, a]` from a `Vec3`, `Vec4`, `DVec3`, or `DVec4` value.
pub(super) fn value_to_rgba(val: &Value) -> Option<([f32; 4], bool, bool)> {
    match val {
        Value::Vec3(v) => Some(([v[0], v[1], v[2], 1.0], false, false)),
        Value::Vec4(v) => Some((*v, true, false)),
        Value::DVec3(v) => Some(([v[0] as f32, v[1] as f32, v[2] as f32, 1.0], false, true)),
        Value::DVec4(v) => Some((
            [v[0] as f32, v[1] as f32, v[2] as f32, v[3] as f32],
            true,
            true,
        )),
        _ => None,
    }
}

/// Builds a `Vec3`/`Vec4`/`DVec3`/`DVec4` value from normalized RGBA floats.
pub(super) fn rgba_to_value(rgba: [f32; 4], has_alpha: bool, is_double: bool) -> Value {
    let q = |x: f32| (x.clamp(0.0, 1.0) * 1000.0).round() / 1000.0;
    let [r, g, b, a] = [q(rgba[0]), q(rgba[1]), q(rgba[2]), q(rgba[3])];
    match (has_alpha, is_double) {
        (false, false) => Value::Vec3([r, g, b]),
        (true, false) => Value::Vec4([r, g, b, a]),
        (false, true) => Value::DVec3(Box::new([f64::from(r), f64::from(g), f64::from(b)])),
        (true, true) => Value::DVec4(Box::new([
            f64::from(r),
            f64::from(g),
            f64::from(b),
            f64::from(a),
        ])),
    }
}

/// Parses a user-typed literal and coerces it into `template`'s value shape.
pub(super) fn parse_value_like(raw: &str, template: &Value, name: &str) -> Result<Value, String> {
    parse_value_like_with_meta(raw, template, name, None)
}

/// Parses a user-typed literal with optional declarative [`entelechy_session::ParamUiMeta`]
/// (e.g. converting `90°` / `90deg` to radians when `widget = "rad"`).
pub(super) fn parse_value_like_with_meta(
    raw: &str,
    template: &Value,
    name: &str,
    ui_meta: Option<&entelechy_session::ParamUiMeta>,
) -> Result<Value, String> {
    let s = raw.trim();
    if let Some(pct_str) = s.strip_suffix('%')
        && let Ok(pct) = pct_str.trim().parse::<f64>()
        && pct.is_finite()
    {
        return match template {
            Value::Float(_) => Ok(Value::Float((pct / 100.0) as f32)),
            Value::Double(_) => Ok(Value::Double(pct / 100.0)),
            _ => Err(format!("percent `{raw}` does not match `{name}` type")),
        };
    }
    if let Some(deg_str) = s.strip_suffix('°').or_else(|| s.strip_suffix("deg"))
        && let Ok(deg) = deg_str.trim().parse::<f64>()
        && deg.is_finite()
    {
        let is_rad = ui_meta
            .and_then(|m| m.widget.as_deref())
            .is_some_and(|w| w.eq_ignore_ascii_case("rad"));
        let val = if is_rad { deg.to_radians() } else { deg };
        return match template {
            Value::Float(_) => Ok(Value::Float(val as f32)),
            Value::Double(_) => Ok(Value::Double(val)),
            _ => Err(format!("angle `{raw}` does not match `{name}` type")),
        };
    }
    if let Some([r, g, b, a]) = parse_hex_rgba(s) {
        return match template {
            Value::Vec3(_) => Ok(Value::Vec3([r, g, b])),
            Value::Vec4(cur) => Ok(Value::Vec4([r, g, b, if s.len() > 7 { a } else { cur[3] }])),
            Value::DVec3(_) => Ok(Value::DVec3(Box::new([
                f64::from(r),
                f64::from(g),
                f64::from(b),
            ]))),
            Value::DVec4(cur) => Ok(Value::DVec4(Box::new([
                f64::from(r),
                f64::from(g),
                f64::from(b),
                if s.len() > 7 { f64::from(a) } else { cur[3] },
            ]))),
            _ => Err(format!("hex color `{raw}` does not match `{name}` type")),
        };
    }
    let parsed = if s.eq_ignore_ascii_case("true") {
        Value::Bool(true)
    } else if s.eq_ignore_ascii_case("false") {
        Value::Bool(false)
    } else if s.contains(',') {
        let inner = s.trim_matches(|c| c == '(' || c == ')' || c == '[' || c == ']');
        if matches!(template, Value::LVec2(_) | Value::LVec3(_)) {
            let nums: Vec<i64> = inner
                .split(',')
                .map(|p| p.trim().parse::<i64>())
                .collect::<Result<_, _>>()
                .map_err(|_| format!("invalid integer vector `{raw}` for `{name}`"))?;
            match nums.as_slice() {
                [x, y] => Value::LVec2([*x, *y]),
                [x, y, z] => Value::LVec3(Box::new([*x, *y, *z])),
                _ => {
                    return Err(format!(
                        "vector value `{raw}` does not match `{name}` length"
                    ));
                }
            }
        } else if matches!(
            template,
            Value::DVec2(_) | Value::DVec3(_) | Value::DVec4(_)
        ) {
            let nums: Vec<f64> = inner
                .split(',')
                .map(|p| {
                    p.trim()
                        .parse::<f64>()
                        .ok()
                        .filter(|v| v.is_finite())
                        .ok_or(())
                })
                .collect::<Result<_, _>>()
                .map_err(|_| format!("invalid finite vector value `{raw}` for `{name}`"))?;
            match nums.as_slice() {
                [x, y] => Value::DVec2([*x, *y]),
                [x, y, z] => Value::DVec3(Box::new([*x, *y, *z])),
                [x, y, z, w] => Value::DVec4(Box::new([*x, *y, *z, *w])),
                _ => return Err(format!("vector value `{raw}` must have 2, 3, or 4 values")),
            }
        } else {
            let nums: Vec<f32> = inner
                .split(',')
                .map(|p| {
                    p.trim()
                        .parse::<f32>()
                        .ok()
                        .filter(|v| v.is_finite())
                        .ok_or(())
                })
                .collect::<Result<_, _>>()
                .map_err(|_| format!("invalid finite vector value `{raw}` for `{name}`"))?;
            match nums.as_slice() {
                [x, y] => Value::Vec2([*x, *y]),
                [x, y, z] => Value::Vec3([*x, *y, *z]),
                [x, y, z, w] => Value::Vec4([*x, *y, *z, *w]),
                _ => return Err(format!("vector value `{raw}` must have 2, 3, or 4 values")),
            }
        }
    } else if matches!(template, Value::Long(_))
        && !s.contains('.')
        && let Ok(l) = s.parse::<i64>()
    {
        Value::Long(l)
    } else if let Ok(i) = s.parse::<i32>()
        && !s.contains('.')
    {
        Value::Int(i)
    } else if matches!(template, Value::Double(_))
        && let Ok(d) = s.parse::<f64>()
        && d.is_finite()
    {
        Value::Double(d)
    } else if let Ok(f) = s.parse::<f32>()
        && f.is_finite()
    {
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

pub(super) fn format_f64(v: f64) -> String {
    if !v.is_finite() {
        return "0".to_owned();
    }
    let abs = v.abs();
    if abs >= 1e9 || (abs > 0.0 && abs < 1e-4) {
        return format!("{v:.4e}");
    }
    let s = if abs >= 1000.0 {
        format!("{v:.4}")
    } else if abs >= 100.0 {
        format!("{v:.3}")
    } else {
        format!("{v:.6}")
    };
    let trimmed = s.trim_end_matches('0').trim_end_matches('.');
    if trimmed == "-0" || trimmed.is_empty() {
        "0".to_owned()
    } else {
        trimmed.to_owned()
    }
}

fn format_edit_f64(v: f64) -> String {
    if !v.is_finite() {
        return "0".to_owned();
    }
    // Preserve full 64-bit precision when editing geodetic or scientific Doubles.
    let compact = format_f64(v);
    if compact
        .parse::<f64>()
        .ok()
        .is_some_and(|p| (p - v).abs() <= 1e-12 * v.abs().max(1.0))
    {
        compact
    } else {
        format!("{v}")
    }
}

pub(super) fn format_edit_value(val: &Value, component: Option<usize>) -> String {
    match (val, component) {
        (Value::Float(f), _) => format_float(*f),
        (Value::Double(d), _) => format_edit_f64(*d),
        (Value::Int(i), _) => i.to_string(),
        (Value::Long(l), _) => l.to_string(),
        (Value::Vec2(v), Some(i)) if i < 2 => format_float(v[i]),
        (Value::Vec3(v), Some(i)) if i < 3 => format_float(v[i]),
        (Value::Vec4(v), Some(i)) if i < 4 => format_float(v[i]),
        (Value::DVec2(v), Some(i)) if i < 2 => format_edit_f64(v[i]),
        (Value::DVec3(v), Some(i)) if i < 3 => format_edit_f64(v[i]),
        (Value::DVec4(v), Some(i)) if i < 4 => format_edit_f64(v[i]),
        (Value::IVec2(v), Some(i)) if i < 2 => v[i].to_string(),
        (Value::IVec3(v), Some(i)) if i < 3 => v[i].to_string(),
        (Value::IVec4(v), Some(i)) if i < 4 => v[i].to_string(),
        (Value::LVec2(v), Some(i)) if i < 2 => v[i].to_string(),
        (Value::LVec3(v), Some(i)) if i < 3 => v[i].to_string(),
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
        Value::DVec3(v)
            if (0.0..=1.0).contains(&v[0])
                && (0.0..=1.0).contains(&v[1])
                && (0.0..=1.0).contains(&v[2]) =>
        {
            (v[0] as f32, v[1] as f32, v[2] as f32)
        }
        Value::DVec4(v)
            if (0.0..=1.0).contains(&v[0])
                && (0.0..=1.0).contains(&v[1])
                && (0.0..=1.0).contains(&v[2]) =>
        {
            (v[0] as f32, v[1] as f32, v[2] as f32)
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
    let f32_diff = |a: f32, b: f32| {
        if a.is_nan() || b.is_nan() {
            a.is_nan() != b.is_nan()
        } else if a.is_infinite() || b.is_infinite() {
            a != b
        } else {
            (a - b).abs() > EPS_F32
        }
    };
    let f64_diff = |a: f64, b: f64| {
        if a.is_nan() || b.is_nan() {
            a.is_nan() != b.is_nan()
        } else if a.is_infinite() || b.is_infinite() {
            a != b
        } else {
            (a - b).abs() > EPS_F64
        }
    };
    match (cur, default) {
        (Value::Float(a), Value::Float(b)) => f32_diff(*a, *b),
        (Value::Double(a), Value::Double(b)) => f64_diff(*a, *b),
        (Value::Vec2(a), Value::Vec2(b)) => a.iter().zip(b.iter()).any(|(&x, &y)| f32_diff(x, y)),
        (Value::Vec3(a), Value::Vec3(b)) => a.iter().zip(b.iter()).any(|(&x, &y)| f32_diff(x, y)),
        (Value::Vec4(a), Value::Vec4(b)) => a.iter().zip(b.iter()).any(|(&x, &y)| f32_diff(x, y)),
        (Value::DVec2(a), Value::DVec2(b)) => a.iter().zip(b.iter()).any(|(&x, &y)| f64_diff(x, y)),
        (Value::DVec3(a), Value::DVec3(b)) => a.iter().zip(b.iter()).any(|(&x, &y)| f64_diff(x, y)),
        (Value::DVec4(a), Value::DVec4(b)) => a.iter().zip(b.iter()).any(|(&x, &y)| f64_diff(x, y)),
        (Value::Mat2(a), Value::Mat2(b)) => a.iter().zip(b.iter()).any(|(&x, &y)| f32_diff(x, y)),
        (Value::Mat3(a), Value::Mat3(b)) => a.iter().zip(b.iter()).any(|(&x, &y)| f32_diff(x, y)),
        (Value::Mat4(a), Value::Mat4(b)) => a.iter().zip(b.iter()).any(|(&x, &y)| f32_diff(x, y)),
        (Value::DMat2(a), Value::DMat2(b)) => a.iter().zip(b.iter()).any(|(&x, &y)| f64_diff(x, y)),
        (Value::DMat3(a), Value::DMat3(b)) => a.iter().zip(b.iter()).any(|(&x, &y)| f64_diff(x, y)),
        (Value::DMat4(a), Value::DMat4(b)) => a.iter().zip(b.iter()).any(|(&x, &y)| f64_diff(x, y)),
        (Value::Record(a), Value::Record(b)) => {
            a.len() != b.len()
                || a.iter()
                    .zip(b.iter())
                    .any(|(x, y)| value_differs_from_default(x, y))
        }
        _ => cur != default,
    }
}

/// Returns `(dim, is_double, col_major_f64_values)` for any `Mat*` / `DMat*` value.
pub(super) fn matrix_cells(val: &Value) -> Option<(usize, bool, Vec<f64>)> {
    match val {
        Value::Mat2(m) => Some((2, false, m.iter().map(|&x| f64::from(x)).collect())),
        Value::Mat3(m) => Some((3, false, m.iter().map(|&x| f64::from(x)).collect())),
        Value::Mat4(m) => Some((4, false, m.iter().map(|&x| f64::from(x)).collect())),
        Value::DMat2(m) => Some((2, true, m.to_vec())),
        Value::DMat3(m) => Some((3, true, m.to_vec())),
        Value::DMat4(m) => Some((4, true, m.to_vec())),
        _ => None,
    }
}

/// Rebuilds a `Mat*` / `DMat*` value from column-major `cells`, preserving exact
/// finite precision (rounding is applied by scrub/wheel steps, never destructively here).
pub(super) fn matrix_from_cells(dim: usize, is_double: bool, cells: &[f64]) -> Option<Value> {
    if cells.iter().any(|x| !x.is_finite()) {
        return None;
    }
    match (dim, is_double) {
        (2, false) if cells.len() == 4 => Some(Value::Mat2([
            cells[0] as f32,
            cells[1] as f32,
            cells[2] as f32,
            cells[3] as f32,
        ])),
        (3, false) if cells.len() == 9 => {
            let mut arr = [0.0f32; 9];
            for (dst, &src) in arr.iter_mut().zip(cells.iter()) {
                *dst = src as f32;
            }
            Some(Value::Mat3(Box::new(arr)))
        }
        (4, false) if cells.len() == 16 => {
            let mut arr = [0.0f32; 16];
            for (dst, &src) in arr.iter_mut().zip(cells.iter()) {
                *dst = src as f32;
            }
            Some(Value::Mat4(Box::new(arr)))
        }
        (2, true) if cells.len() == 4 => Some(Value::DMat2(Box::new([
            cells[0], cells[1], cells[2], cells[3],
        ]))),
        (3, true) if cells.len() == 9 => {
            let mut arr = [0.0f64; 9];
            arr.copy_from_slice(cells);
            Some(Value::DMat3(Box::new(arr)))
        }
        (4, true) if cells.len() == 16 => {
            let mut arr = [0.0f64; 16];
            arr.copy_from_slice(cells);
            Some(Value::DMat4(Box::new(arr)))
        }
        _ => None,
    }
}

/// Returns a crisp human-readable summary label for a matrix (`mat4 · identity`, `mat3 · diag`, `mat4 · 4x4`).
pub(super) fn matrix_summary(val: &Value) -> Option<String> {
    let (dim, is_double, cells) = matrix_cells(val)?;
    let prefix = if is_double { "dmat" } else { "mat" };
    let mut is_id = true;
    let mut is_diag = true;
    for col in 0..dim {
        for row in 0..dim {
            let v = cells[col * dim + row];
            if col == row {
                if (v - 1.0).abs() > 1e-4 {
                    is_id = false;
                }
            } else if v.abs() > 1e-4 {
                is_id = false;
                is_diag = false;
            }
        }
    }
    let tag = if is_id {
        "identity".to_owned()
    } else if is_diag {
        let diag: Vec<String> = (0..dim)
            .map(|i| {
                let v = cells[i * dim + i];
                if is_double {
                    format_f64(v)
                } else {
                    format_float(v as f32)
                }
            })
            .collect();
        format!("diag({})", diag.join(","))
    } else {
        format!("{dim}x{dim}")
    };
    Some(format!("{prefix}{dim} · {tag}"))
}

/// Returns the `(x, y)` floats of any 2D vector (`Vec2`/`DVec2`/`IVec2`/`LVec2`).
pub(super) fn value_to_xy(val: &Value) -> Option<(f64, f64)> {
    match val {
        Value::Vec2(v) => Some((f64::from(v[0]), f64::from(v[1]))),
        Value::DVec2(v) => Some((v[0], v[1])),
        Value::IVec2(v) => Some((f64::from(v[0]), f64::from(v[1]))),
        Value::LVec2(v) => Some((v[0] as f64, v[1] as f64)),
        _ => None,
    }
}

/// Rebuilds a 2D vector matching `template` from `(x, y)`.
pub(super) fn xy_to_value_like(x: f64, y: f64, template: &Value) -> Option<Value> {
    let q = |v: f64| (v * 1000.0).round() / 1000.0;
    match template {
        Value::Vec2(_) => Some(Value::Vec2([q(x) as f32, q(y) as f32])),
        Value::DVec2(_) => Some(Value::DVec2([q(x), q(y)])),
        Value::IVec2(_) => Some(Value::IVec2([
            x.round().clamp(f64::from(i32::MIN), f64::from(i32::MAX)) as i32,
            y.round().clamp(f64::from(i32::MIN), f64::from(i32::MAX)) as i32,
        ])),
        Value::LVec2(_) => Some(Value::LVec2([x.round() as i64, y.round() as i64])),
        _ => None,
    }
}

/// Extracts normalized unit 3D direction `[x, y, z]` and `is_double` from `Vec3` / `DVec3`.
pub(super) fn value_to_dir3(val: &Value) -> Option<([f32; 3], bool)> {
    let (raw, is_double) = match val {
        Value::Vec3(v) => (*v, false),
        Value::DVec3(v) => ([v[0] as f32, v[1] as f32, v[2] as f32], true),
        _ => return None,
    };
    let len = (raw[0] * raw[0] + raw[1] * raw[1] + raw[2] * raw[2]).sqrt();
    if len < 1e-5 {
        Some(([0.0, 0.0, 1.0], is_double))
    } else {
        Some(([raw[0] / len, raw[1] / len, raw[2] / len], is_double))
    }
}

/// Rebuilds a unit `Vec3` or `DVec3` from direction `[x, y, z]`.
pub(super) fn dir3_to_value(dir: [f32; 3], is_double: bool) -> Value {
    let len = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2])
        .sqrt()
        .max(1e-5);
    let q = |v: f32| ((v / len) * 1000.0).round() / 1000.0;
    let [x, y, z] = [q(dir[0]), q(dir[1]), q(dir[2])];
    if is_double {
        Value::DVec3(Box::new([f64::from(x), f64::from(y), f64::from(z)]))
    } else {
        Value::Vec3([x, y, z])
    }
}

/// Returns a cloned `Value` with its `field_idx` inside a `Value::Record` replaced.
pub(super) fn replace_record_field(
    parent: &Value,
    field_idx: usize,
    child: Value,
) -> Option<Value> {
    let Value::Record(items) = parent else {
        return None;
    };
    if field_idx >= items.len() {
        return None;
    }
    let mut next = items.clone();
    next[field_idx] = child;
    Some(Value::Record(next))
}

/// Extracts a single child value from a `Value::Record` when `field` is `Some(idx)`.
pub(super) fn resolve_field_value(parent: &Value, field: Option<usize>) -> Option<Value> {
    match field {
        None => Some(parent.clone()),
        Some(idx) => match parent {
            Value::Record(items) => items.get(idx).cloned(),
            _ => None,
        },
    }
}

/// Computes the bitmask for an option in `@param(widget = "flags")`:
/// if all declared values are powers of 2, uses `v` directly; otherwise uses `1 << v`.
pub(super) fn flag_option_mask(options: &[(String, i32)], opt_val: i32) -> i64 {
    let all_pow2 =
        !options.is_empty() && options.iter().all(|(_, v)| *v > 0 && (*v & (*v - 1)) == 0);
    if all_pow2 {
        i64::from(opt_val)
    } else if (0..63).contains(&opt_val) {
        1i64 << opt_val
    } else {
        i64::from(opt_val)
    }
}

pub(super) fn scalar_fill_ratio(
    cur: f64,
    default: &Value,
    ui_meta: Option<&entelechy_session::ParamUiMeta>,
) -> f32 {
    if !cur.is_finite() {
        return 0.0;
    }
    if let Some(meta) = ui_meta
        && let (Some(lo), Some(hi)) = (meta.min, meta.max)
        && lo.is_finite()
        && hi.is_finite()
        && hi > lo
    {
        return ((cur - lo) / (hi - lo)).clamp(0.0, 1.0) as f32;
    }
    let def = match default {
        Value::Float(f) if f.is_finite() => *f as f64,
        Value::Double(d) if d.is_finite() => *d,
        Value::Int(i) => *i as f64,
        Value::Long(l) => *l as f64,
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

fn clamp_and_snap_f64(mut v: f64, min: Option<f64>, max: Option<f64>, step: Option<f64>) -> f64 {
    if let Some(st) = step
        && st > 0.0
        && st.is_finite()
    {
        let origin = min.unwrap_or(0.0);
        v = origin + ((v - origin) / st).round() * st;
    }
    if let Some(lo) = min {
        v = v.max(lo);
    }
    if let Some(hi) = max {
        v = v.min(hi);
    }
    (v * 1000.0).round() / 1000.0
}

fn scrub_float_meta(
    start: f64,
    dx_logical: f64,
    shift: bool,
    meta: Option<&entelechy_session::ParamUiMeta>,
) -> f64 {
    let base_speed = if let Some(m) = meta
        && let (Some(lo), Some(hi)) = (m.min, m.max)
        && hi > lo
    {
        (hi - lo) / 180.0
    } else {
        start.abs().max(1.0) * 0.005
    };
    let speed = if shift { base_speed * 0.1 } else { base_speed };
    let raw = start + dx_logical * speed;
    if let Some(m) = meta {
        clamp_and_snap_f64(raw, m.min, m.max, if shift { None } else { m.step })
    } else {
        (raw * 1000.0).round() / 1000.0
    }
}

fn scrub_int_meta(
    start: i64,
    dx_logical: f64,
    shift: bool,
    meta: Option<&entelechy_session::ParamUiMeta>,
) -> i64 {
    let px_per_step = if shift { 16.0 } else { 6.0 };
    let step = meta
        .and_then(|m| m.step)
        .map(|st| (st.round() as i64).max(1))
        .unwrap_or(1);
    let ticks = (dx_logical / px_per_step).round() as i64;
    let mut next = start.saturating_add(ticks.saturating_mul(step));
    if let Some(m) = meta {
        if let Some(lo) = m.min {
            next = next.max(lo.round() as i64);
        }
        if let Some(hi) = m.max {
            next = next.min(hi.round() as i64);
        }
    }
    next
}

pub(super) fn scrub_value(
    start: &Value,
    component: Option<usize>,
    dx_logical: f64,
    shift: bool,
    meta: Option<&entelechy_session::ParamUiMeta>,
) -> Option<Value> {
    match (start, component) {
        (Value::Float(f), None) => {
            Some(Value::Float(
                scrub_float_meta(f64::from(*f), dx_logical, shift, meta) as f32,
            ))
        }
        (Value::Double(d), None) => {
            Some(Value::Double(scrub_float_meta(*d, dx_logical, shift, meta)))
        }
        (Value::Int(i), None) => Some(Value::Int(
            scrub_int_meta(i64::from(*i), dx_logical, shift, meta)
                .clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32,
        )),
        (Value::Long(l), None) => Some(Value::Long(scrub_int_meta(*l, dx_logical, shift, meta))),
        (Value::Vec2(v), Some(idx)) if idx < 2 => {
            let mut next = *v;
            next[idx] = scrub_float_meta(f64::from(next[idx]), dx_logical, shift, meta) as f32;
            Some(Value::Vec2(next))
        }
        (Value::Vec3(v), Some(idx)) if idx < 3 => {
            let mut next = *v;
            next[idx] = scrub_float_meta(f64::from(next[idx]), dx_logical, shift, meta) as f32;
            Some(Value::Vec3(next))
        }
        (Value::Vec4(v), Some(idx)) if idx < 4 => {
            let mut next = *v;
            next[idx] = scrub_float_meta(f64::from(next[idx]), dx_logical, shift, meta) as f32;
            Some(Value::Vec4(next))
        }
        (Value::DVec2(v), Some(idx)) if idx < 2 => {
            let mut next = *v;
            next[idx] = scrub_float_meta(next[idx], dx_logical, shift, meta);
            Some(Value::DVec2(next))
        }
        (Value::DVec3(v), Some(idx)) if idx < 3 => {
            let mut next = **v;
            next[idx] = scrub_float_meta(next[idx], dx_logical, shift, meta);
            Some(Value::DVec3(Box::new(next)))
        }
        (Value::DVec4(v), Some(idx)) if idx < 4 => {
            let mut next = **v;
            next[idx] = scrub_float_meta(next[idx], dx_logical, shift, meta);
            Some(Value::DVec4(Box::new(next)))
        }
        (Value::IVec2(v), Some(idx)) if idx < 2 => {
            let mut next = *v;
            next[idx] = scrub_int_meta(i64::from(next[idx]), dx_logical, shift, meta)
                .clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
            Some(Value::IVec2(next))
        }
        (Value::IVec3(v), Some(idx)) if idx < 3 => {
            let mut next = *v;
            next[idx] = scrub_int_meta(i64::from(next[idx]), dx_logical, shift, meta)
                .clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
            Some(Value::IVec3(next))
        }
        (Value::IVec4(v), Some(idx)) if idx < 4 => {
            let mut next = *v;
            next[idx] = scrub_int_meta(i64::from(next[idx]), dx_logical, shift, meta)
                .clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
            Some(Value::IVec4(next))
        }
        (Value::LVec2(v), Some(idx)) if idx < 2 => {
            let mut next = *v;
            next[idx] = scrub_int_meta(next[idx], dx_logical, shift, meta);
            Some(Value::LVec2(next))
        }
        (Value::LVec3(v), Some(idx)) if idx < 3 => {
            let mut next = **v;
            next[idx] = scrub_int_meta(next[idx], dx_logical, shift, meta);
            Some(Value::LVec3(Box::new(next)))
        }
        _ => None,
    }
}

pub(super) fn nudge_value(
    cur: &Value,
    component: Option<usize>,
    steps: i32,
    shift: bool,
    meta: Option<&entelechy_session::ParamUiMeta>,
) -> Option<Value> {
    let f_step = |v: f64| {
        let base = if let Some(st) = meta.and_then(|m| m.step)
            && st > 0.0
            && st.is_finite()
        {
            st
        } else if let Some(m) = meta
            && let (Some(lo), Some(hi)) = (m.min, m.max)
            && hi > lo
        {
            ((hi - lo) / 20.0).max(0.001)
        } else if v.abs() >= 10.0 {
            0.5
        } else if v.abs() >= 2.0 {
            0.1
        } else {
            0.05
        };
        let d = if shift { base * 0.1 } else { base } * f64::from(steps);
        let raw = v + d;
        if let Some(m) = meta {
            clamp_and_snap_f64(raw, m.min, m.max, None)
        } else {
            (raw * 1000.0).round() / 1000.0
        }
    };
    let i_step = |v: i64| -> i64 {
        if component.is_none()
            && let Some(m) = meta
            && !m.enum_variants.is_empty()
        {
            let cur_i = v.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
            let idx = m
                .enum_variants
                .iter()
                .position(|(_, ev)| *ev == cur_i)
                .unwrap_or(0) as isize;
            let next_idx =
                (idx + steps as isize).clamp(0, (m.enum_variants.len() - 1) as isize) as usize;
            return i64::from(m.enum_variants[next_idx].1);
        }
        let step = meta
            .and_then(|m| m.step)
            .map(|st| (st.round() as i64).max(1))
            .unwrap_or(1);
        let mut next = v.saturating_add(i64::from(steps).saturating_mul(step));
        if let Some(m) = meta {
            if let Some(lo) = m.min {
                next = next.max(lo.round() as i64);
            }
            if let Some(hi) = m.max {
                next = next.min(hi.round() as i64);
            }
        }
        next
    };
    match (cur, component) {
        (Value::Float(f), None) => Some(Value::Float(f_step(f64::from(*f)) as f32)),
        (Value::Double(d), None) => Some(Value::Double(f_step(*d))),
        (Value::Int(i), None) => Some(Value::Int(
            i_step(i64::from(*i)).clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32,
        )),
        (Value::Long(l), None) => Some(Value::Long(i_step(*l))),
        (Value::Vec2(v), Some(idx)) if idx < 2 => {
            let mut next = *v;
            next[idx] = f_step(f64::from(next[idx])) as f32;
            Some(Value::Vec2(next))
        }
        (Value::Vec3(v), Some(idx)) if idx < 3 => {
            let mut next = *v;
            next[idx] = f_step(f64::from(next[idx])) as f32;
            Some(Value::Vec3(next))
        }
        (Value::Vec4(v), Some(idx)) if idx < 4 => {
            let mut next = *v;
            next[idx] = f_step(f64::from(next[idx])) as f32;
            Some(Value::Vec4(next))
        }
        (Value::DVec2(v), Some(idx)) if idx < 2 => {
            let mut next = *v;
            next[idx] = f_step(next[idx]);
            Some(Value::DVec2(next))
        }
        (Value::DVec3(v), Some(idx)) if idx < 3 => {
            let mut next = **v;
            next[idx] = f_step(next[idx]);
            Some(Value::DVec3(Box::new(next)))
        }
        (Value::DVec4(v), Some(idx)) if idx < 4 => {
            let mut next = **v;
            next[idx] = f_step(next[idx]);
            Some(Value::DVec4(Box::new(next)))
        }
        (Value::IVec2(v), Some(idx)) if idx < 2 => {
            let mut next = *v;
            next[idx] =
                i_step(i64::from(next[idx])).clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
            Some(Value::IVec2(next))
        }
        (Value::IVec3(v), Some(idx)) if idx < 3 => {
            let mut next = *v;
            next[idx] =
                i_step(i64::from(next[idx])).clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
            Some(Value::IVec3(next))
        }
        (Value::IVec4(v), Some(idx)) if idx < 4 => {
            let mut next = *v;
            next[idx] =
                i_step(i64::from(next[idx])).clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
            Some(Value::IVec4(next))
        }
        (Value::LVec2(v), Some(idx)) if idx < 2 => {
            let mut next = *v;
            next[idx] = i_step(next[idx]);
            Some(Value::LVec2(next))
        }
        (Value::LVec3(v), Some(idx)) if idx < 3 => {
            let mut next = **v;
            next[idx] = i_step(next[idx]);
            Some(Value::LVec3(Box::new(next)))
        }
        _ => None,
    }
}

pub(super) fn replace_component(cur: &Value, idx: usize, raw: &str) -> Option<Value> {
    let s = raw.trim();
    match cur {
        Value::Vec2(v) if idx < 2 => {
            let mut next = *v;
            next[idx] = s.parse::<f32>().ok().filter(|x| x.is_finite())?;
            Some(Value::Vec2(next))
        }
        Value::Vec3(v) if idx < 3 => {
            let mut next = *v;
            next[idx] = s.parse::<f32>().ok().filter(|x| x.is_finite())?;
            Some(Value::Vec3(next))
        }
        Value::Vec4(v) if idx < 4 => {
            let mut next = *v;
            next[idx] = s.parse::<f32>().ok().filter(|x| x.is_finite())?;
            Some(Value::Vec4(next))
        }
        Value::DVec2(v) if idx < 2 => {
            let mut next = *v;
            next[idx] = s.parse::<f64>().ok().filter(|x| x.is_finite())?;
            Some(Value::DVec2(next))
        }
        Value::DVec3(v) if idx < 3 => {
            let mut next = **v;
            next[idx] = s.parse::<f64>().ok().filter(|x| x.is_finite())?;
            Some(Value::DVec3(Box::new(next)))
        }
        Value::DVec4(v) if idx < 4 => {
            let mut next = **v;
            next[idx] = s.parse::<f64>().ok().filter(|x| x.is_finite())?;
            Some(Value::DVec4(Box::new(next)))
        }
        Value::IVec2(v) if idx < 2 => {
            let mut next = *v;
            next[idx] = s.parse().ok()?;
            Some(Value::IVec2(next))
        }
        Value::IVec3(v) if idx < 3 => {
            let mut next = *v;
            next[idx] = s.parse().ok()?;
            Some(Value::IVec3(next))
        }
        Value::IVec4(v) if idx < 4 => {
            let mut next = *v;
            next[idx] = s.parse().ok()?;
            Some(Value::IVec4(next))
        }
        Value::LVec2(v) if idx < 2 => {
            let mut next = *v;
            next[idx] = s.parse().ok()?;
            Some(Value::LVec2(next))
        }
        Value::LVec3(v) if idx < 3 => {
            let mut next = **v;
            next[idx] = s.parse().ok()?;
            Some(Value::LVec3(Box::new(next)))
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
