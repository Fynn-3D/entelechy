//! Native zero-JSON Typed-Field (`FieldData` / `Image`) packing for [`crate::shell::ShellBridge`].
//!
//! Instead of serializing live world metadata to JSON text and reparsing it in the
//! Shell's document loader, [`pack_rows_for_table`] writes `u32` words directly into
//! a native [`FieldData`] matching each Shell input's compiled [`TableElement`]
//! schema by column name — preserving full Schema freedom with zero JSON round-trip.
//!
//! Also provides [`ThumbAtlasState`], a toggleable, handle-cached, wall-clock-budgeted
//! native `Image` (`768x288`, 8x4 slots of `96x72`) sampling live `Image`-output nodes
//! directly from the target world without PNG encoding or disk IO, using exact crisp
//! nearest-neighbor sampling for low-res pixel-art sprites and 2x2 supersampled box
//! downsampling for high-res renders.

use std::collections::{HashMap, HashSet};
use std::time::Duration;

use entelechy_graph::Source;
use entelechy_kernel::{Domain, FieldData, Handle, Image, Scalar, clock};
use entelechy_session::{Session, TableElement};

/// Number of horizontal thumbnail tiles in the live node thumbnail atlas.
pub(crate) const THUMB_COLS: usize = 8;
/// Number of vertical thumbnail tiles in the live node thumbnail atlas.
pub(crate) const THUMB_ROWS: usize = 4;
/// Maximum number of live node thumbnail slots (`8 * 4 = 32`).
pub(crate) const MAX_THUMB_SLOTS: usize = THUMB_COLS * THUMB_ROWS;
/// Width of one live node thumbnail tile in pixels (`96x72` = exact 4:3, fits 64x64 pixel art 1:1!).
pub(crate) const THUMB_W: usize = 96;
/// Height of one live node thumbnail tile in pixels.
pub(crate) const THUMB_H: usize = 72;

/// Valid 1x1 black RGBA PNG bytes used only to seed memory-backed test Shells
/// before live native `Image` injection takes over.
pub(crate) const SEED_PNG_1X1: &[u8] = &[
    0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 0x00, 0x00, 0x00, 0x0D, 0x49, 0x48, 0x44, 0x52,
    0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x06, 0x00, 0x00, 0x00, 0x1F, 0x15, 0xC4,
    0x89, 0x00, 0x00, 0x00, 0x0B, 0x49, 0x44, 0x41, 0x54, 0x78, 0x9C, 0x63, 0x60, 0x00, 0x02, 0x00,
    0x00, 0x05, 0x00, 0x01, 0x7A, 0x5E, 0xAB, 0x3F, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4E, 0x44,
    0xAE, 0x42, 0x60, 0x82,
];

/// One typed column value in a native Shell projection row.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum FieldVal {
    Bool(bool),
    Int(i32),
    Float(f32),
    Str(String),
}

/// One projected logical row of named typed columns.
#[derive(Clone, Debug, Default)]
pub(crate) struct Row {
    fields: Vec<(&'static str, FieldVal)>,
}

impl Row {
    pub(crate) fn new() -> Self {
        Self {
            fields: Vec::with_capacity(24),
        }
    }

    pub(crate) fn bool(mut self, name: &'static str, v: bool) -> Self {
        self.fields.push((name, FieldVal::Bool(v)));
        self
    }

    pub(crate) fn int(mut self, name: &'static str, v: i32) -> Self {
        self.fields.push((name, FieldVal::Int(v)));
        self
    }

    pub(crate) fn set_int(&mut self, name: &'static str, v: i32) {
        if let Some((_, val)) = self.fields.iter_mut().find(|(k, _)| *k == name) {
            *val = FieldVal::Int(v);
        } else {
            self.fields.push((name, FieldVal::Int(v)));
        }
    }

    pub(crate) fn float(mut self, name: &'static str, v: f32) -> Self {
        self.fields
            .push((name, FieldVal::Float(if v.is_finite() { v } else { 0.0 })));
        self
    }

    pub(crate) fn str(mut self, name: &'static str, v: impl Into<String>) -> Self {
        self.fields.push((name, FieldVal::Str(v.into())));
        self
    }

    pub(crate) fn get(&self, name: &str) -> Option<&FieldVal> {
        self.fields
            .iter()
            .find_map(|(k, v)| (*k == name).then_some(v))
    }

    /// Converts this row into a JSON object for one-time virtual placeholder
    /// seeding in [`entelechy_session::Kept`], keeping startup seeds guaranteed
    /// identical to each table's sentinel row with zero duplicated schemas.
    pub(crate) fn to_json(&self) -> serde_json::Value {
        let mut map = serde_json::Map::with_capacity(self.fields.len());
        for (name, val) in &self.fields {
            let j = match val {
                FieldVal::Bool(b) => serde_json::Value::Bool(*b),
                FieldVal::Int(i) => serde_json::json!(*i),
                FieldVal::Float(f) => serde_json::json!(*f),
                FieldVal::Str(s) => serde_json::Value::String(s.clone()),
            };
            map.insert((*name).to_owned(), j);
        }
        serde_json::Value::Object(map)
    }
}

/// Pre-parsed column mapping for one scalar lane of a Shell `TableElement`.
struct ColPlan<'a> {
    field: &'a str,
    char_idx: Option<usize>,
    scalar: Scalar,
}

fn parse_col_name(col: &str) -> (&str, Option<usize>) {
    if let Some(pos) = col.as_bytes().iter().rposition(|&b| b == b'.')
        && let Ok(idx) = col[pos + 1..].parse::<usize>()
    {
        return (&col[..pos], Some(idx));
    }
    (col, None)
}

fn push_scalar_words(
    val: Option<&FieldVal>,
    char_idx: Option<usize>,
    scalar: Scalar,
    out: &mut Vec<u32>,
) {
    match scalar {
        Scalar::Bool => {
            let b = match val {
                Some(FieldVal::Bool(v)) => *v,
                Some(FieldVal::Int(v)) => *v != 0,
                Some(FieldVal::Float(v)) => *v != 0.0,
                _ => false,
            };
            out.push(u32::from(b));
        }
        Scalar::Int => {
            let n = match (val, char_idx) {
                (Some(FieldVal::Str(s)), Some(ci)) => s.chars().nth(ci).map_or(0i32, |c| c as i32),
                (Some(FieldVal::Int(v)), _) => *v,
                (Some(FieldVal::Bool(v)), _) => i32::from(*v),
                (Some(FieldVal::Float(v)), _) => *v as i32,
                _ => 0,
            };
            out.push(n as u32);
        }
        Scalar::Float => {
            let f = match val {
                Some(FieldVal::Float(v)) => *v,
                Some(FieldVal::Int(v)) => *v as f32,
                Some(FieldVal::Bool(true)) => 1.0,
                _ => 0.0,
            };
            out.push(f.to_bits());
        }
        Scalar::Long => {
            let n = match val {
                Some(FieldVal::Int(v)) => i64::from(*v),
                Some(FieldVal::Bool(v)) => i64::from(*v),
                Some(FieldVal::Float(v)) => *v as i64,
                _ => 0,
            };
            let bits = n as u64;
            out.push(bits as u32);
            out.push((bits >> 32) as u32);
        }
        Scalar::Double => {
            let d = match val {
                Some(FieldVal::Float(v)) => f64::from(*v),
                Some(FieldVal::Int(v)) => f64::from(*v),
                Some(FieldVal::Bool(true)) => 1.0,
                _ => 0.0,
            };
            let bits = d.to_bits();
            out.push(bits as u32);
            out.push((bits >> 32) as u32);
        }
    }
}

/// Packs `rows` directly into a native [`FieldData`] conforming to `table`'s
/// compiled Shell schema — zero JSON serialization, zero text parsing!
pub(crate) fn pack_rows_for_table(table: &TableElement, rows: &[Row]) -> Result<FieldData, String> {
    let names = table.names();
    let schema = table.schema();
    let scalars = schema.scalars();
    if names.len() != scalars.len() {
        return Err(format!(
            "table schema mismatch: {} names vs {} scalars",
            names.len(),
            scalars.len()
        ));
    }

    let plan: Vec<ColPlan<'_>> = names
        .iter()
        .zip(scalars.iter().copied())
        .map(|(col, scalar)| {
            let (field, char_idx) = parse_col_name(col);
            ColPlan {
                field,
                char_idx,
                scalar,
            }
        })
        .collect();

    let elem_words: usize = scalars
        .iter()
        .map(|s| match s {
            Scalar::Long | Scalar::Double => 2,
            Scalar::Bool | Scalar::Int | Scalar::Float => 1,
        })
        .sum();
    let row_count = rows.len().max(1);
    let mut words = Vec::with_capacity(row_count * elem_words);
    if rows.is_empty() {
        words.resize(elem_words, 0);
    } else {
        for row in rows {
            for col in &plan {
                push_scalar_words(row.get(col.field), col.char_idx, col.scalar, &mut words);
            }
        }
    }

    let domain = Domain::Rows(row_count as u32);
    let wide = FieldData::from_storage(schema.clone(), domain, words).map_err(|e| e.to_string())?;
    let kept = table.kept();
    if kept != schema {
        return FieldData::from_values(kept.clone(), domain, &wide.values())
            .map_err(|e| e.to_string());
    }
    Ok(wide)
}

fn json_clean_f32(v: f32) -> serde_json::Value {
    if !v.is_finite() {
        return serde_json::json!(0.0);
    }
    // Format at `f32` precision first so `0.42_f32` emits `0.42` instead of `0.41999998688697815`.
    let clean = format!("{v}").parse::<f64>().unwrap_or(0.0);
    serde_json::Number::from_f64(clean)
        .map_or_else(|| serde_json::json!(0.0), serde_json::Value::Number)
}

/// Decodes native structured `Rows<Struct>` protocol request rows emitted
/// `to protocol` directly into canonical Creation Protocol JSON lines,
/// eliminating JSON template assembly inside `.ent` Kernels.
///
/// This is the exact symmetric dual of [`pack_rows_for_table`]: it reads any
/// Shell-defined struct by standard Creation Protocol field names (`id`, `op`,
/// `raw`, `name`, `node`, `member`, `kernel`, `text`, `value_kind`, `value`,
/// `vec.{x,y,z,w}`, `enabled`, `clear`, `list`, plus any extra non-empty string
/// or true bool fields) and ignores absent columns. Inactive rows (`op == ""`
/// and `raw == ""`) are skipped.
pub(crate) fn decode_protocol_requests(data: &FieldData, names: &[String]) -> Vec<String> {
    let scalars = data.schema().scalars();
    if names.len() != scalars.len() {
        return Vec::new();
    }
    let row_count = data.domain().count();
    let mut out = Vec::new();

    for row_idx in 0..row_count {
        let Ok(words) = data.element(row_idx as u32) else {
            continue;
        };
        let mut word_at = 0usize;
        let mut str_runs: HashMap<&str, Vec<(usize, u32)>> = HashMap::new();
        let mut str_order: Vec<&str> = Vec::new();
        let mut float_runs: HashMap<&str, Vec<(usize, f32)>> = HashMap::new();
        let mut ints: HashMap<&str, i32> = HashMap::new();
        let mut floats: HashMap<&str, f32> = HashMap::new();
        let mut bools: HashMap<&str, bool> = HashMap::new();
        let mut bool_order: Vec<&str> = Vec::new();

        for (col, &scalar) in names.iter().zip(scalars.iter()) {
            let w_needed = match scalar {
                Scalar::Long | Scalar::Double => 2,
                Scalar::Bool | Scalar::Int | Scalar::Float => 1,
            };
            if word_at + w_needed > words.len() {
                break;
            }
            let (field, char_idx) = parse_col_name(col);
            match (scalar, char_idx) {
                (Scalar::Int, Some(ci)) => {
                    if !str_runs.contains_key(field) {
                        str_order.push(field);
                    }
                    str_runs
                        .entry(field)
                        .or_default()
                        .push((ci, words[word_at]));
                }
                (Scalar::Float, Some(fi)) => {
                    float_runs
                        .entry(field)
                        .or_default()
                        .push((fi, f32::from_bits(words[word_at])));
                }
                (Scalar::Int, None) => {
                    ints.insert(field, words[word_at] as i32);
                }
                (Scalar::Float, None) => {
                    floats.insert(field, f32::from_bits(words[word_at]));
                }
                (Scalar::Bool, None) => {
                    bool_order.push(field);
                    bools.insert(field, words[word_at] != 0);
                }
                (Scalar::Long, None) => {
                    let lo = u64::from(words[word_at]);
                    let hi = u64::from(words[word_at + 1]);
                    ints.insert(field, ((hi << 32) | lo) as i32);
                }
                (Scalar::Double, None) => {
                    let lo = u64::from(words[word_at]);
                    let hi = u64::from(words[word_at + 1]);
                    floats.insert(field, f64::from_bits((hi << 32) | lo) as f32);
                }
                _ => {}
            }
            word_at += w_needed;
        }

        let mut strings: HashMap<&str, String> = HashMap::with_capacity(str_runs.len());
        for (field, mut chars) in str_runs {
            chars.sort_unstable_by_key(|(idx, _)| *idx);
            let s: String = chars
                .into_iter()
                .take_while(|(_, w)| *w != 0)
                .filter_map(|(_, w)| char::from_u32(w))
                .collect();
            strings.insert(field, s);
        }

        let id = ints.get("id").copied().unwrap_or(0);
        let raw = strings.get("raw").map(|s| s.trim()).unwrap_or("");
        if !raw.is_empty() {
            if raw.starts_with('{') {
                if let Ok(serde_json::Value::Object(parsed)) =
                    serde_json::from_str::<serde_json::Value>(raw)
                {
                    if !parsed.contains_key("id") && id > 0 {
                        let mut map = serde_json::Map::with_capacity(parsed.len() + 1);
                        map.insert("id".to_owned(), serde_json::json!(id));
                        for (k, v) in parsed {
                            map.insert(k, v);
                        }
                        out.push(serde_json::Value::Object(map).to_string());
                    } else {
                        out.push(raw.to_owned());
                    }
                } else {
                    out.push(raw.to_owned());
                }
            } else {
                let mut map = serde_json::Map::with_capacity(2);
                if id != 0 || ints.contains_key("id") {
                    map.insert("id".to_owned(), serde_json::json!(id));
                }
                map.insert("op".to_owned(), serde_json::Value::String(raw.to_owned()));
                out.push(serde_json::Value::Object(map).to_string());
            }
            continue;
        }

        let op = strings.get("op").map(|s| s.trim()).unwrap_or("");
        if op.is_empty() {
            continue;
        }

        let mut map = serde_json::Map::with_capacity(6);
        if id != 0 || ints.contains_key("id") {
            map.insert("id".to_owned(), serde_json::json!(id));
        }
        map.insert("op".to_owned(), serde_json::Value::String(op.to_owned()));

        match op {
            "compose" => {
                let mut edit = serde_json::Map::with_capacity(3);
                if let Some(node) = strings.get("node").filter(|s| !s.is_empty()) {
                    edit.insert("node".to_owned(), serde_json::Value::String(node.clone()));
                }
                if let Some(member) = strings.get("member").filter(|s| !s.is_empty()) {
                    edit.insert(
                        "member".to_owned(),
                        serde_json::Value::String(member.clone()),
                    );
                }
                if bools.get("clear").copied().unwrap_or(false) {
                    edit.insert("text".to_owned(), serde_json::Value::Null);
                } else {
                    let text = strings.get("text").cloned().unwrap_or_default();
                    edit.insert("text".to_owned(), serde_json::Value::String(text));
                }
                map.insert(
                    "edits".to_owned(),
                    serde_json::Value::Array(vec![serde_json::Value::Object(edit)]),
                );
            }
            "param" => {
                if let Some(name) = strings.get("name").filter(|s| !s.is_empty()) {
                    map.insert("name".to_owned(), serde_json::Value::String(name.clone()));
                }
                let vk = ints.get("value_kind").copied().unwrap_or_else(|| {
                    if floats.contains_key("value") {
                        0
                    } else if bools.contains_key("enabled") {
                        2
                    } else {
                        0
                    }
                });
                let val_f = floats.get("value").copied().unwrap_or(0.0);
                let vx = floats.get("vec.x").copied().unwrap_or(0.0);
                let vy = floats.get("vec.y").copied().unwrap_or(0.0);
                let vz = floats.get("vec.z").copied().unwrap_or(0.0);
                let vw = floats.get("vec.w").copied().unwrap_or(1.0);
                let jval = match vk {
                    1 => serde_json::json!(val_f.round() as i64),
                    2 => {
                        let b = bools.get("enabled").copied().unwrap_or(val_f > 0.5);
                        serde_json::Value::Bool(b)
                    }
                    3 => serde_json::Value::Array(vec![json_clean_f32(vx), json_clean_f32(vy)]),
                    4 => serde_json::Value::Array(vec![
                        json_clean_f32(vx),
                        json_clean_f32(vy),
                        json_clean_f32(vz),
                    ]),
                    5 => serde_json::Value::Array(vec![
                        json_clean_f32(vx),
                        json_clean_f32(vy),
                        json_clean_f32(vz),
                        json_clean_f32(vw),
                    ]),
                    _ => json_clean_f32(val_f),
                };
                map.insert("value".to_owned(), jval);
            }
            "pause" => {
                match ints.get("pause_mode").copied() {
                    Some(1) => {
                        map.insert("paused".to_owned(), serde_json::Value::Bool(false));
                    }
                    Some(2) => {
                        map.insert("paused".to_owned(), serde_json::Value::Bool(true));
                    }
                    None if bools.get("paused").copied() == Some(true) => {
                        map.insert("paused".to_owned(), serde_json::Value::Bool(true));
                    }
                    _ => {}
                }
                if let Some(&step) = ints.get("step")
                    && step != 0
                {
                    map.insert("step".to_owned(), serde_json::json!(step));
                }
                if let Some(&t) = floats.get("time")
                    && t.is_finite()
                    && t >= 0.0
                {
                    map.insert("time".to_owned(), json_clean_f32(t));
                }
            }
            "write" => {
                for &field in &str_order {
                    if field == "op" || field == "raw" {
                        continue;
                    }
                    if let Some(s) = strings.get(field).filter(|s| !s.is_empty()) {
                        map.insert(field.to_owned(), serde_json::Value::String(s.clone()));
                    }
                }
                if bools.get("clear").copied().unwrap_or(false) {
                    map.insert("override".to_owned(), serde_json::Value::Bool(false));
                } else if bools.get("override").copied().unwrap_or(false) {
                    map.insert("override".to_owned(), serde_json::Value::Bool(true));
                    if let Some(mut run) = float_runs.remove("values") {
                        run.sort_unstable_by_key(|(idx, _)| *idx);
                        let limit = ints
                            .get("val_count")
                            .copied()
                            .filter(|&n| n >= 0)
                            .map(|n| n as usize)
                            .unwrap_or(run.len());
                        let arr: Vec<serde_json::Value> = run
                            .into_iter()
                            .take(limit)
                            .map(|(_, v)| json_clean_f32(v))
                            .collect();
                        map.insert("values".to_owned(), serde_json::Value::Array(arr));
                    }
                }
            }
            "snapshot" => {
                for &field in &str_order {
                    if field == "op" || field == "raw" {
                        continue;
                    }
                    if let Some(s) = strings.get(field).filter(|s| !s.is_empty()) {
                        map.insert(field.to_owned(), serde_json::Value::String(s.clone()));
                    }
                }
                if bools.get("clear").copied().unwrap_or(false) {
                    map.insert("clear".to_owned(), serde_json::Value::Bool(true));
                }
            }
            _ => {
                for &field in &str_order {
                    if field == "op" || field == "raw" {
                        continue;
                    }
                    if let Some(s) = strings.get(field).filter(|s| !s.is_empty()) {
                        map.insert(field.to_owned(), serde_json::Value::String(s.clone()));
                    }
                }
                if op == "thumbs" {
                    let on = bools
                        .get("enabled")
                        .copied()
                        .unwrap_or_else(|| floats.get("value").copied().unwrap_or(0.0) > 0.5);
                    map.insert("enabled".to_owned(), serde_json::Value::Bool(on));
                }
                for &field in &bool_order {
                    if field == "clear" || field == "enabled" || field == "override" {
                        continue;
                    }
                    if bools.get(field).copied().unwrap_or(false) {
                        map.insert(field.to_owned(), serde_json::Value::Bool(true));
                    }
                }
            }
        }

        out.push(serde_json::Value::Object(map).to_string());
    }

    out
}

/// Builds a neutral 1x1 black `Image` when thumbnail previews are disabled (`0.00 ms` steady-state).
pub(crate) fn empty_thumbs_image() -> Image {
    Image::from_pixels(1, 1, vec![[0.0, 0.0, 0.0, 1.0]]).expect("1x1 fallback image")
}

/// Persistent handle-cached, wall-clock-budgeted live node thumbnail atlas state.
///
/// - When thumbnails are OFF, retains zero pixel buffers (`0.00 ms`, `0 B`).
/// - Immutable cached GPU textures (e.g. baked 1024x1024 PBR maps) are downloaded
///   at most once per [`Handle`] and skipped at `0.00 ms` on every subsequent tick.
/// - Dynamic GPU passes refresh round-robin within `budget` (e.g. `4 ms` per tick),
///   keeping heavy 3A ray-traced worlds smooth with zero UI freezes while tiny
///   2D/sprite worlds refresh every tile in a single sub-millisecond tick.
#[derive(Default)]
pub(crate) struct ThumbAtlasState {
    pixels: Vec<[f32; 4]>,
    tile_nodes: [Option<usize>; MAX_THUMB_SLOTS],
    tile_handles: [Option<Handle>; MAX_THUMB_SLOTS],
    tile_ready: [bool; MAX_THUMB_SLOTS],
    slots: HashMap<usize, i32>,
    cursor: usize,
}

impl ThumbAtlasState {
    /// Current `node_index -> thumb_slot (0..31)` mapping (only blitted, ready tiles!).
    pub(crate) fn slots(&self) -> &HashMap<usize, i32> {
        &self.slots
    }

    /// Resets cached tile handles and releases pixel memory when toggled OFF or on scene switch.
    /// Returns `true` if any active slot mapping was cleared.
    pub(crate) fn clear(&mut self) -> bool {
        let had = !self.slots.is_empty();
        self.pixels.clear();
        self.pixels.shrink_to_fit();
        self.tile_nodes = [None; MAX_THUMB_SLOTS];
        self.tile_handles = [None; MAX_THUMB_SLOTS];
        self.tile_ready = [false; MAX_THUMB_SLOTS];
        self.slots.clear();
        self.cursor = 0;
        had
    }

    /// Incrementally updates stale thumbnail tiles within `budget`.
    /// - Prioritizes nodes that actually have a live cached `Image` (or already-blitted sticky tile),
    ///   never wasting the 32 atlas slots on GPU-fused nodes with no standalone buffer.
    /// - Keeps existing slot assignments stable (zero cross-node flickering) and keeps already-blitted
    ///   tiles sticky even if a node later re-fuses and drops from `target.cached`.
    /// - Exposes a slot in `self.slots()` ONLY after its pixels are actually blitted (`tile_ready`),
    ///   eliminating dark empty-box flicker completely!
    pub(crate) fn refresh(
        &mut self,
        target: &mut Session,
        budget: Duration,
    ) -> (Option<Image>, bool) {
        let Some(graph) = target.shared_graph() else {
            let had = self.clear();
            return (had.then(empty_thumbs_image), had);
        };

        let output_nodes: HashSet<&str> = graph
            .outputs
            .iter()
            .filter_map(|(_, src)| match src {
                Source::Node { node, .. } => Some(node.0.as_str()),
                Source::External(_) => None,
            })
            .collect();

        // Collect all `Image`-output nodes, ranking live-cached & sticky-ready nodes ahead of
        // GPU-fused/uncached nodes so all 32 live slots go to real viewable pictures first.
        let mut ranked: Vec<(u8, usize, entelechy_graph::NodeId, String)> = Vec::new();
        for (node_idx, node) in graph.nodes.iter().enumerate() {
            let Some(kv) = target.runtime().kernel(&node.kernel) else {
                continue;
            };
            let structs = kv.module().map(|m| m.structs.as_slice()).unwrap_or(&[]);
            let img_port = kv
                .manifest()
                .outputs
                .iter()
                .find(|p| entelechy_ir::port_type_name(&p.ty, structs) == "Image")
                .map(|p| p.name.clone());
            if let Some(port_name) = img_port {
                let has_live = target.cached(&node.id, &port_name).is_some()
                    || self.slots.contains_key(&node_idx);
                let base_tier: u8 = if output_nodes.contains(node.id.0.as_str()) {
                    0
                } else {
                    1
                };
                let tier = if has_live { base_tier } else { base_tier + 4 };
                ranked.push((tier, node_idx, node.id.clone(), port_name));
            }
        }
        ranked.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.cmp(&a.1)));
        ranked.truncate(MAX_THUMB_SLOTS);

        if ranked.is_empty() {
            let had = self.clear();
            return (had.then(empty_thumbs_image), had);
        }

        let atlas_w = THUMB_COLS * THUMB_W;
        let atlas_h = THUMB_ROWS * THUMB_H;
        let first_alloc = self.pixels.len() != atlas_w * atlas_h;
        if first_alloc {
            self.pixels = vec![[0.0f32, 0.0, 0.0, 0.0]; atlas_w * atlas_h];
            self.tile_nodes = [None; MAX_THUMB_SLOTS];
            self.tile_handles = [None; MAX_THUMB_SLOTS];
            self.tile_ready = [false; MAX_THUMB_SLOTS];
            self.cursor = 0;
        }

        // Map top-32 desired candidates while preserving every already-assigned node's exact slot
        // so tiles never swap positions or flash when cache state fluctuates.
        let desired_map: HashMap<usize, (&entelechy_graph::NodeId, &str)> = ranked
            .iter()
            .map(|(_, idx, id, port)| (*idx, (id, port.as_str())))
            .collect();
        let mut assigned_nodes: HashSet<usize> = HashSet::with_capacity(ranked.len());
        for slot in 0..MAX_THUMB_SLOTS {
            if let Some(existing_idx) = self.tile_nodes[slot] {
                if desired_map.contains_key(&existing_idx) {
                    assigned_nodes.insert(existing_idx);
                } else {
                    self.tile_nodes[slot] = None;
                    self.tile_handles[slot] = None;
                    self.tile_ready[slot] = false;
                }
            }
        }
        for &(_, node_idx, _, _) in &ranked {
            if assigned_nodes.contains(&node_idx) {
                continue;
            }
            if let Some(free_slot) = self.tile_nodes.iter().position(Option::is_none) {
                self.tile_nodes[free_slot] = Some(node_idx);
                self.tile_handles[free_slot] = None;
                self.tile_ready[free_slot] = false;
                assigned_nodes.insert(node_idx);
            }
        }

        // Give a slightly warmer initial burst budget while unblitted slots remain so turning
        // thumbnails ON populates crisply instead of trickling in slowly.
        let has_unblitted = (0..MAX_THUMB_SLOTS).any(|s| {
            self.tile_nodes[s].is_some_and(|ni| {
                !self.tile_ready[s]
                    && desired_map
                        .get(&ni)
                        .is_some_and(|(id, p)| target.cached(id, p).is_some())
            })
        });
        let eff_budget = if has_unblitted {
            budget.max(Duration::from_millis(12))
        } else {
            budget
        };

        let start = clock::now();
        let mut refreshed = 0usize;
        let mut dirty = first_alloc;

        for step in 0..MAX_THUMB_SLOTS {
            let slot = (self.cursor + step) % MAX_THUMB_SLOTS;
            let Some(node_idx) = self.tile_nodes[slot] else {
                continue;
            };
            let Some(&(node_id, port_name)) = desired_map.get(&node_idx) else {
                continue;
            };
            let Some(handle) = target.cached(node_id, port_name) else {
                // Keep any previously blitted tile sticky instead of wiping it!
                continue;
            };
            if self.tile_ready[slot] && self.tile_handles[slot] == Some(handle) {
                continue;
            }
            let Ok(src) = target.picture(handle) else {
                continue;
            };
            blit_thumb_tile(&src, slot, atlas_w, &mut self.pixels);
            self.tile_handles[slot] = Some(handle);
            self.tile_ready[slot] = true;
            refreshed += 1;
            dirty = true;
            self.cursor = (slot + 1) % MAX_THUMB_SLOTS;
            if refreshed >= 1 && clock::since(start) >= eff_budget {
                break;
            }
        }

        // Expose ONLY blitted ready tiles in `self.slots` (sticky once blitted -> zero flicker!).
        let mut new_slots = HashMap::with_capacity(MAX_THUMB_SLOTS);
        for slot in 0..MAX_THUMB_SLOTS {
            if self.tile_ready[slot]
                && let Some(node_idx) = self.tile_nodes[slot]
            {
                new_slots.insert(node_idx, slot as i32);
            }
        }
        let slots_changed = new_slots != self.slots;
        if slots_changed {
            self.slots = new_slots;
        }

        if !dirty {
            return (None, slots_changed);
        }
        let img = Image::from_pixels(atlas_w as u32, atlas_h as u32, self.pixels.clone())
            .unwrap_or_else(|_| empty_thumbs_image());
        (Some(img), slots_changed)
    }
}

fn blit_thumb_tile(src: &Image, slot: usize, atlas_w: usize, pixels: &mut [[f32; 4]]) {
    let sw = src.width() as usize;
    let sh = src.height() as usize;
    if sw == 0 || sh == 0 {
        return;
    }

    let tile_x = (slot % THUMB_COLS) * THUMB_W;
    let tile_y = (slot / THUMB_COLS) * THUMB_H;

    // Low-res pixel art (`sw <= THUMB_W && sh <= THUMB_H`) uses exact integer nearest-neighbor
    // blitting so 64x64 / 32x32 sprites stay razor-sharp with zero bilinear/box blur; larger
    // high-res renders use aspect-preserving 2x2 supersampled box downsampling.
    let pixel_art = sw <= THUMB_W && sh <= THUMB_H;
    let (fit_w, fit_h) = if pixel_art {
        let int_scale = (THUMB_W / sw).min(THUMB_H / sh).max(1);
        ((sw * int_scale).min(THUMB_W), (sh * int_scale).min(THUMB_H))
    } else {
        let scale = (THUMB_W as f32 / sw as f32).min(THUMB_H as f32 / sh as f32);
        (
            ((sw as f32 * scale).round() as usize).clamp(1, THUMB_W),
            ((sh as f32 * scale).round() as usize).clamp(1, THUMB_H),
        )
    };
    let off_x = (THUMB_W - fit_w) / 2;
    let off_y = (THUMB_H - fit_h) / 2;
    let src_px = src.pixels();

    for dy in 0..THUMB_H {
        for dx in 0..THUMB_W {
            let dst_idx = (tile_y + dy) * atlas_w + (tile_x + dx);
            if dx < off_x || dx >= off_x + fit_w || dy < off_y || dy >= off_y + fit_h {
                pixels[dst_idx] = [0.0, 0.0, 0.0, 0.0];
                continue;
            }
            let (r, g, b, a) = if pixel_art {
                let su = ((dx - off_x) * sw / fit_w).min(sw - 1);
                let sv = ((dy - off_y) * sh / fit_h).min(sh - 1);
                let p = src_px[sv * sw + su];
                (
                    if p[0].is_finite() {
                        p[0].clamp(0.0, 1.0)
                    } else {
                        0.0
                    },
                    if p[1].is_finite() {
                        p[1].clamp(0.0, 1.0)
                    } else {
                        0.0
                    },
                    if p[2].is_finite() {
                        p[2].clamp(0.0, 1.0)
                    } else {
                        0.0
                    },
                    if p[3].is_finite() {
                        p[3].clamp(0.0, 1.0)
                    } else {
                        0.0
                    },
                )
            } else {
                let u = (dx - off_x) as f32 + 0.5;
                let v = (dy - off_y) as f32 + 0.5;
                // 2x2 supersampled box average for crisp aliasing-free downscaled thumbnails.
                let mut acc = [0.0f32; 4];
                for sy_i in 0..2 {
                    for sx_i in 0..2 {
                        let su = ((u + (sx_i as f32 - 0.5) * 0.5) / fit_w as f32 * sw as f32)
                            .floor()
                            .clamp(0.0, (sw - 1) as f32) as usize;
                        let sv = ((v + (sy_i as f32 - 0.5) * 0.5) / fit_h as f32 * sh as f32)
                            .floor()
                            .clamp(0.0, (sh - 1) as f32) as usize;
                        let p = src_px[sv * sw + su];
                        for c in 0..4 {
                            acc[c] += if p[c].is_finite() { p[c] } else { 0.0 };
                        }
                    }
                }
                (
                    (acc[0] * 0.25).clamp(0.0, 1.0),
                    (acc[1] * 0.25).clamp(0.0, 1.0),
                    (acc[2] * 0.25).clamp(0.0, 1.0),
                    (acc[3] * 0.25).clamp(0.0, 1.0),
                )
            };
            // Preserve pure raw RGBA; Shells composite over their own theme matte/checkerboard in `.ent`.
            pixels[dst_idx] = [r, g, b, a];
        }
    }
}
