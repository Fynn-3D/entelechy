//! Native zero-JSON Typed-Field (`FieldData` / `Image`) packing for [`crate::shell::ShellBridge`].
//!
//! Instead of serializing live world metadata to JSON text and reparsing it in the
//! Shell's document loader, [`pack_rows_for_table`] writes `u32` words directly into
//! a native [`FieldData`] matching each Shell input's compiled [`TableElement`]
//! schema by column name — preserving full Schema freedom with zero JSON round-trip.
//!
//! Also provides [`ThumbAtlasState`], a toggleable, handle-cached, wall-clock-budgeted
//! native `Image` (`512x192`, 8x4 slots of `64x48`) sampling live `Image`-output nodes
//! directly from the target world without PNG encoding or disk IO.

use std::collections::HashMap;
use std::time::{Duration, Instant};

use entelechy_kernel::{Domain, FieldData, Handle, Image, Scalar};
use entelechy_session::{Session, TableElement};

/// Number of horizontal thumbnail tiles in the live node thumbnail atlas.
pub(crate) const THUMB_COLS: usize = 8;
/// Number of vertical thumbnail tiles in the live node thumbnail atlas.
pub(crate) const THUMB_ROWS: usize = 4;
/// Maximum number of live node thumbnail slots (`8 * 4 = 32`).
pub(crate) const MAX_THUMB_SLOTS: usize = THUMB_COLS * THUMB_ROWS;
/// Width of one live node thumbnail tile in pixels.
pub(crate) const THUMB_W: usize = 64;
/// Height of one live node thumbnail tile in pixels.
pub(crate) const THUMB_H: usize = 48;

/// Valid 1x1 black RGBA PNG bytes used only to seed memory-backed test Shells
/// before live native `Image` injection takes over.
pub(crate) const SEED_PNG_1X1: &[u8] = &[
    0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 0x00, 0x00, 0x00, 0x0D, 0x49, 0x48, 0x44, 0x52,
    0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x06, 0x00, 0x00, 0x00, 0x1F, 0x15, 0xC4,
    0x89, 0x00, 0x00, 0x00, 0x0B, 0x49, 0x44, 0x41, 0x54, 0x78, 0x9C, 0x63, 0x60, 0x00, 0x02, 0x00,
    0x00, 0x05, 0x00, 0x01, 0x0D, 0x0A, 0x2D, 0xB4, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4E, 0x44,
    0xAE, 0x42, 0x60, 0x82,
];

/// One typed column value in a native Shell projection row.
#[derive(Clone, Debug)]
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

    pub(crate) fn float(mut self, name: &'static str, v: f32) -> Self {
        self.fields
            .push((name, FieldVal::Float(if v.is_finite() { v } else { 0.0 })));
        self
    }

    pub(crate) fn str(mut self, name: &'static str, v: impl Into<String>) -> Self {
        self.fields.push((name, FieldVal::Str(v.into())));
        self
    }

    fn get(&self, name: &str) -> Option<&FieldVal> {
        self.fields
            .iter()
            .find_map(|(k, v)| (*k == name).then_some(v))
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
    tile_handles: [Option<Handle>; MAX_THUMB_SLOTS],
    slots: HashMap<usize, i32>,
    cursor: usize,
}

impl ThumbAtlasState {
    /// Current `node_index -> thumb_slot (0..31)` mapping.
    pub(crate) fn slots(&self) -> &HashMap<usize, i32> {
        &self.slots
    }

    /// Resets cached tile handles and releases pixel memory when toggled OFF or on scene switch.
    /// Returns `true` if any active slot mapping was cleared.
    pub(crate) fn clear(&mut self) -> bool {
        let had = !self.slots.is_empty();
        self.pixels.clear();
        self.pixels.shrink_to_fit();
        self.tile_handles = [None; MAX_THUMB_SLOTS];
        self.slots.clear();
        self.cursor = 0;
        had
    }

    /// Incrementally updates stale thumbnail tiles within `budget`.
    /// Returns `(Some(atlas_image), slots_changed)` only when at least one tile updated.
    pub(crate) fn refresh(
        &mut self,
        target: &mut Session,
        budget: Duration,
    ) -> (Option<Image>, bool) {
        let Some(graph) = target.shared_graph() else {
            let had = self.clear();
            return (had.then(empty_thumbs_image), had);
        };

        // Collect up to 32 nodes whose manifest declares an `Image` output port.
        let mut candidates: Vec<(usize, entelechy_graph::NodeId, String)> = Vec::new();
        for (node_idx, node) in graph.nodes.iter().enumerate() {
            if candidates.len() >= MAX_THUMB_SLOTS {
                break;
            }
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
                candidates.push((node_idx, node.id.clone(), port_name));
            }
        }

        if candidates.is_empty() {
            let had = self.clear();
            return (had.then(empty_thumbs_image), had);
        }

        let atlas_w = THUMB_COLS * THUMB_W;
        let atlas_h = THUMB_ROWS * THUMB_H;
        let first_alloc = self.pixels.len() != atlas_w * atlas_h;
        if first_alloc {
            self.pixels = vec![[0.045f32, 0.042, 0.062, 1.0]; atlas_w * atlas_h];
            self.tile_handles = [None; MAX_THUMB_SLOTS];
            self.cursor = 0;
        }

        let mut new_slots = HashMap::with_capacity(candidates.len());
        for (slot, (node_idx, node_id, port_name)) in candidates.iter().enumerate() {
            if target.cached(node_id, port_name).is_some() {
                new_slots.insert(*node_idx, slot as i32);
            }
        }
        let slots_changed = new_slots != self.slots;
        if slots_changed {
            // Invalidate any slot whose node assignment changed.
            for (slot, (node_idx, _, _)) in candidates.iter().enumerate() {
                if self.slots.get(node_idx) != Some(&(slot as i32)) {
                    self.tile_handles[slot] = None;
                }
            }
            self.slots = new_slots;
        }

        let total = candidates.len();
        let start = Instant::now();
        let mut refreshed = 0usize;
        let mut dirty = first_alloc;

        for step in 0..total {
            let slot = (self.cursor + step) % total;
            let (_, node_id, port_name) = &candidates[slot];
            let Some(handle) = target.cached(node_id, port_name) else {
                continue;
            };
            if self.tile_handles[slot] == Some(handle) {
                continue;
            }
            let Ok(src) = target.picture(handle) else {
                continue;
            };
            blit_thumb_tile(&src, slot, atlas_w, &mut self.pixels);
            self.tile_handles[slot] = Some(handle);
            refreshed += 1;
            dirty = true;
            self.cursor = (slot + 1) % total;
            if refreshed >= 1 && start.elapsed() >= budget {
                break;
            }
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

    // Aspect-preserving letterbox/pillarbox fit inside the 64x48 tile.
    let scale = (THUMB_W as f32 / sw as f32).min(THUMB_H as f32 / sh as f32);
    let fit_w = ((sw as f32 * scale).round() as usize).clamp(1, THUMB_W);
    let fit_h = ((sh as f32 * scale).round() as usize).clamp(1, THUMB_H);
    let off_x = (THUMB_W - fit_w) / 2;
    let off_y = (THUMB_H - fit_h) / 2;
    let src_px = src.pixels();

    for dy in 0..THUMB_H {
        for dx in 0..THUMB_W {
            let dst_idx = (tile_y + dy) * atlas_w + (tile_x + dx);
            if dx < off_x || dx >= off_x + fit_w || dy < off_y || dy >= off_y + fit_h {
                pixels[dst_idx] = [0.032, 0.030, 0.045, 1.0];
                continue;
            }
            let u = (dx - off_x) as f32 + 0.5;
            let v = (dy - off_y) as f32 + 0.5;
            // 2x2 supersampled box average for crisp aliasing-free thumbnails.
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
            let r = (acc[0] * 0.25).clamp(0.0, 1.0);
            let g = (acc[1] * 0.25).clamp(0.0, 1.0);
            let b = (acc[2] * 0.25).clamp(0.0, 1.0);
            let a = (acc[3] * 0.25).clamp(0.0, 1.0);
            // Composite transparent sprites cleanly over a subtle dark checkerboard.
            let chk = if ((dx >> 2) ^ (dy >> 2)) & 1 == 0 {
                0.075f32
            } else {
                0.115f32
            };
            pixels[dst_idx] = [
                r * a + chk * (1.0 - a),
                g * a + chk * (1.0 - a),
                b * a + chk * (1.0 - a),
                1.0,
            ];
        }
    }
}
