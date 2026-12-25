//! ABI-driven `TOOL` right-pane workbench for interactive and stateful nodes.
//!
//! Automatically unlocks as `[params | tool | kernel]` whenever the selected
//! node's Kernel declares `input.read` (viewport pointer/keys/wheel) or carries
//! `<~` committed state feedback. Every control is derived purely from the
//! Kernel's typed manifest, `///` docs, and live scene state — zero hardcoded
//! domain logic.

use entelechy_graph::GraphParam;
use entelechy_kernel::Value;
use entelechy_session::Session;
use entelechy_stage::hud;

use crate::graph_canvas::{GraphNodeDetail, NodeParamEntry};

use super::icons::StudioIcon;
use super::{HitTarget, Inspector, InspectorFrameInfo, Rect};

/// Curated 12-color studio quick-pick swatch deck (vibrant + neutral tones).
pub(super) const TOOL_SWATCHES: [[u8; 3]; 12] = [
    [244, 244, 244], // Crisp White
    [255, 226, 92],  // Warm Gold
    [242, 128, 48],  // Amber Orange
    [235, 58, 78],   // Coral Red
    [255, 118, 172], // Bubblegum Pink
    [156, 92, 246],  // Arcane Violet
    [62, 126, 240],  // Cobalt Blue
    [64, 224, 248],  // Electric Cyan
    [88, 224, 132],  // Mint Green
    [42, 152, 92],   // Forest Emerald
    [132, 148, 174], // Cool Slate
    [24, 24, 38],    // Deep Ink
];

/// Returns `true` when a `Vec3` / `Vec4` parameter name semantically represents a color.
pub(super) fn is_color_param_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.contains("col")
        || lower.contains("tint")
        || lower.contains("fill")
        || lower.contains("albedo")
        || lower.contains("emissive")
        || lower.contains("glow")
        || lower.contains("bg")
        || lower.contains("sky")
        || lower.contains("light")
        || lower.contains("ink")
}

/// Converts a normalized RGB `Vec3` / `Vec4` value into an opaque `0xFFRRGGBB` swatch color.
pub(super) fn value_to_argb_swatch(val: &Value) -> Option<u32> {
    let [r, g, b] = match val {
        Value::Vec3(v) => *v,
        Value::Vec4(v) => [v[0], v[1], v[2]],
        _ => return None,
    };
    let rb = (r.clamp(0.0, 1.0) * 255.0).round() as u32;
    let gb = (g.clamp(0.0, 1.0) * 255.0).round() as u32;
    let bb = (b.clamp(0.0, 1.0) * 255.0).round() as u32;
    Some(0xFF00_0000 | (rb << 16) | (gb << 8) | bb)
}

fn swatch_matches(val: &Value, rgb: [u8; 3]) -> bool {
    let [r, g, b] = match val {
        Value::Vec3(v) => *v,
        Value::Vec4(v) => [v[0], v[1], v[2]],
        _ => return false,
    };
    let dr = (r - f32::from(rgb[0]) / 255.0).abs();
    let dg = (g - f32::from(rgb[1]) / 255.0).abs();
    let db = (b - f32::from(rgb[2]) / 255.0).abs();
    dr < 0.03 && dg < 0.03 && db < 0.03
}

struct ToolParamItem<'a> {
    name: &'a str,
    node_id: Option<&'a str>,
    value: Value,
    can_edit: bool,
}

impl Inspector {
    /// Renders the ABI-driven `TOOL` workbench inside the `GRAPH` right pane.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn render_tool_pane(
        &mut self,
        panel: &mut hud::Panel,
        session: &Session,
        _info: &InspectorFrameInfo,
        detail: &GraphNodeDetail,
        scoped_params: &[&GraphParam],
        ox: u32,
        oy: u32,
        pane_x: u32,
        mut y: u32,
        pane_w: u32,
        pane_bottom: u32,
        s: u32,
    ) {
        let pal = self.theme.palette();
        let cell_w = 6_u32;
        let char_w = cell_w * s;
        let max_cols = (pane_w / char_w).max(6) as usize;
        let overrides = session.params();
        let can_edit_node = session.scene_is_writable() && !detail.id.contains('.');

        self.layout.param_total_count = 0;
        self.layout.visible_param_rows = 0;

        // ---- 1. Capability Status & One-Click State Reset Bar ----
        let bar_h = 14 * s;
        if y + bar_h < pane_bottom {
            let mut bx = pane_x;
            let mut right_edge = pane_x + pane_w;

            if !detail.state_ports.is_empty() {
                let rst_w = (5 * cell_w + 17) * s;
                let rst_x = right_edge.saturating_sub(rst_w);
                self.draw_icon_label_button(
                    panel,
                    ox,
                    oy,
                    rst_x,
                    y,
                    rst_w,
                    bar_h,
                    StudioIcon::Reset,
                    Some("reset"),
                    s,
                    false,
                    HitTarget::NodeResetState {
                        node: detail.id.clone(),
                        ports: detail.state_ports.clone(),
                    },
                );
                right_edge = rst_x.saturating_sub(4 * s);
            }

            if detail.reads_input {
                let lbl = "LIVE INPUT";
                let bw = (lbl.len() as u32) * char_w + 14 * s;
                if bx + bw <= right_edge {
                    hud::fill_rect_argb(panel, bx, y, bw, bar_h, pal.pill_bg);
                    hud::stroke_rect_argb(panel, bx, y, bw, bar_h, s, pal.ok);
                    hud::fill_rect_argb(
                        panel,
                        bx + 4 * s,
                        y + bar_h.saturating_sub(4 * s) / 2,
                        4 * s,
                        4 * s,
                        pal.ok,
                    );
                    hud::draw_text_argb(
                        panel,
                        lbl,
                        bx + 10 * s,
                        y + bar_h.saturating_sub(7 * s) / 2,
                        s,
                        lbl.len(),
                        pal.ok,
                    );
                    bx += bw + 4 * s;
                }
            }
            if !detail.state_ports.is_empty() {
                let lbl = "STATE <~";
                let bw = (lbl.len() as u32) * char_w + 10 * s;
                if bx + bw <= right_edge {
                    hud::fill_rect_argb(panel, bx, y, bw, bar_h, pal.pill_bg);
                    hud::stroke_rect_argb(panel, bx, y, bw, bar_h, s, pal.accent);
                    hud::draw_text_argb(
                        panel,
                        lbl,
                        bx + 5 * s,
                        y + bar_h.saturating_sub(7 * s) / 2,
                        s,
                        lbl.len(),
                        pal.accent,
                    );
                }
            }
            y += bar_h + 6 * s;
        }

        // Gather all parameters bound to this tool node (scene-promoted + node-local).
        let mut items: Vec<ToolParamItem<'_>> = Vec::new();
        for p in scoped_params {
            let val = overrides
                .get(&p.name)
                .cloned()
                .unwrap_or_else(|| p.default.clone());
            items.push(ToolParamItem {
                name: &p.name,
                node_id: None,
                value: val,
                can_edit: true,
            });
        }
        for np in &detail.node_params {
            let np_ref: &NodeParamEntry = np;
            items.push(ToolParamItem {
                name: &np_ref.name,
                node_id: Some(&detail.id),
                value: np_ref.value.clone(),
                can_edit: can_edit_node,
            });
        }

        // ---- 2. Big Tactile Bool Tool Toggle Pills ----
        let bool_items: Vec<&ToolParamItem<'_>> = items
            .iter()
            .filter(|it| matches!(it.value, Value::Bool(_)))
            .collect();
        if !bool_items.is_empty() && y + 16 * s < pane_bottom {
            let pill_h = 15 * s;
            let mut px = pane_x;
            for it in &bool_items {
                let on = matches!(it.value, Value::Bool(true));
                let lbl = if on {
                    format!("{}: on", it.name)
                } else {
                    it.name.to_owned()
                };
                let pw = ((lbl.chars().count() as u32) * char_w + 12 * s).min(pane_w);
                if px > pane_x && px + pw > pane_x + pane_w {
                    px = pane_x;
                    y += pill_h + 4 * s;
                    if y + pill_h >= pane_bottom {
                        break;
                    }
                }
                let hit = match it.node_id {
                    Some(nid) => HitTarget::NodeParamToggleBool {
                        node: nid.to_owned(),
                        name: it.name.to_owned(),
                    },
                    None => HitTarget::ParamToggleBool(it.name.to_owned()),
                };
                if it.can_edit {
                    self.draw_button(panel, ox, oy, px, y, pw, pill_h, &lbl, s, on, hit);
                } else {
                    hud::fill_rect_argb(panel, px, y, pw, pill_h, pal.card_bg);
                    hud::stroke_rect_argb(panel, px, y, pw, pill_h, s, pal.border_subtle);
                    hud::draw_text_argb(
                        panel,
                        &lbl,
                        px + 6 * s,
                        y + pill_h.saturating_sub(7 * s) / 2,
                        s,
                        lbl.chars().count(),
                        pal.muted,
                    );
                }
                px += pw + 4 * s;
            }
            y += pill_h + 7 * s;
        }

        // ---- 3. Live Color Swatches + 12-Color Quick Palette Deck ----
        let color_items: Vec<&ToolParamItem<'_>> = items
            .iter()
            .filter(|it| {
                matches!(it.value, Value::Vec3(_) | Value::Vec4(_)) && is_color_param_name(it.name)
            })
            .collect();
        for it in &color_items {
            if y + 32 * s >= pane_bottom {
                break;
            }
            let row_h = 13 * s;
            hud::draw_text_argb(
                panel,
                it.name,
                pane_x,
                y + 3 * s,
                s,
                max_cols.min(18),
                pal.ivory,
            );

            // Live current color swatch preview bar.
            let sw_x = pane_x + ((it.name.chars().count().min(14) as u32) + 1) * char_w;
            let sw_w = 24 * s;
            if let Some(argb) = value_to_argb_swatch(&it.value)
                && sw_x + sw_w <= pane_x + pane_w
            {
                hud::fill_rect_argb(panel, sw_x, y + s, sw_w, row_h - 2 * s, argb);
                hud::stroke_rect_argb(
                    panel,
                    sw_x,
                    y + s,
                    sw_w,
                    row_h - 2 * s,
                    s,
                    pal.border_subtle,
                );
            }

            // Inline R / G / B scrub chips right-aligned for fine color tweaking.
            let comps = match &it.value {
                Value::Vec3(v) => [v[0], v[1], v[2]],
                Value::Vec4(v) => [v[0], v[1], v[2]],
                _ => [0.0, 0.0, 0.0],
            };
            let chip_w = 28 * s;
            let total_chips = chip_w * 3 + 4 * s;
            if sw_x + sw_w + 6 * s + total_chips <= pane_x + pane_w {
                let mut cx = pane_x + pane_w - total_chips;
                let axes = [("r", 0xFFE8_5A68), ("g", 0xFF5A_D48C), ("b", 0xFF5A_A2F4)];
                for (ci, (ax, ax_col)) in axes.iter().enumerate() {
                    let chip_rect = Rect {
                        x: ox + cx,
                        y: oy + y,
                        w: chip_w,
                        h: row_h,
                    };
                    hud::fill_rect_argb(panel, cx, y, chip_w, row_h, pal.card_bg);
                    hud::stroke_rect_argb(panel, cx, y, chip_w, row_h, s, pal.border_subtle);
                    let txt = format!("{ax}{:.1}", comps[ci].clamp(0.0, 1.0));
                    hud::draw_text_argb(panel, &txt, cx + 2 * s, y + 3 * s, s, 4, *ax_col);
                    if it.can_edit {
                        let hit = match it.node_id {
                            Some(nid) => HitTarget::NodeParamScrub {
                                node: nid.to_owned(),
                                name: it.name.to_owned(),
                                component: Some(ci),
                            },
                            None => HitTarget::ParamScrub {
                                name: it.name.to_owned(),
                                component: Some(ci),
                            },
                        };
                        self.layout.hits.push((chip_rect, hit));
                    }
                    cx += chip_w + 2 * s;
                }
            }
            y += row_h + 4 * s;

            // 12-Color quick-pick swatch grid.
            let tile_w = 14 * s;
            let tile_h = 12 * s;
            let gap = 3 * s;
            let mut tx = pane_x;
            for rgb in TOOL_SWATCHES {
                if tx > pane_x && tx + tile_w > pane_x + pane_w {
                    tx = pane_x;
                    y += tile_h + gap;
                    if y + tile_h >= pane_bottom {
                        break;
                    }
                }
                let col = 0xFF00_0000
                    | (u32::from(rgb[0]) << 16)
                    | (u32::from(rgb[1]) << 8)
                    | u32::from(rgb[2]);
                let active = swatch_matches(&it.value, rgb);
                hud::fill_rect_argb(panel, tx, y, tile_w, tile_h, col);
                hud::stroke_rect_argb(
                    panel,
                    tx,
                    y,
                    tile_w,
                    tile_h,
                    s,
                    if active { pal.ivory } else { pal.border_subtle },
                );
                if it.can_edit {
                    let hit = match it.node_id {
                        Some(nid) => HitTarget::NodeParamSetColor {
                            node: nid.to_owned(),
                            name: it.name.to_owned(),
                            rgb,
                        },
                        None => HitTarget::ParamSetColor {
                            name: it.name.to_owned(),
                            rgb,
                        },
                    };
                    self.layout.hits.push((
                        Rect {
                            x: ox + tx,
                            y: oy + y,
                            w: tile_w,
                            h: tile_h,
                        },
                        hit,
                    ));
                }
                tx += tile_w + gap;
            }
            y += tile_h + 8 * s;
        }

        // ---- 4. Tactile [-] val [+] Steppers for Int Params ----
        let int_items: Vec<&ToolParamItem<'_>> = items
            .iter()
            .filter(|it| matches!(it.value, Value::Int(_) | Value::Long(_)))
            .collect();
        for it in &int_items {
            let row_h = 15 * s;
            if y + row_h >= pane_bottom {
                break;
            }
            let step_w = 15 * s;
            let val_w = 34 * s;
            let ctrl_w = step_w * 2 + val_w + 4 * s;
            let ctrl_x = pane_x + pane_w.saturating_sub(ctrl_w);
            let lbl_cols = (ctrl_x.saturating_sub(pane_x + 4 * s) / char_w).max(4) as usize;
            hud::draw_text_argb(panel, it.name, pane_x, y + 4 * s, s, lbl_cols, pal.text);

            let (dec_hit, inc_hit, scrub_hit) = match it.node_id {
                Some(nid) => (
                    HitTarget::NodeParamStepInt {
                        node: nid.to_owned(),
                        name: it.name.to_owned(),
                        delta: -1,
                    },
                    HitTarget::NodeParamStepInt {
                        node: nid.to_owned(),
                        name: it.name.to_owned(),
                        delta: 1,
                    },
                    HitTarget::NodeParamScrub {
                        node: nid.to_owned(),
                        name: it.name.to_owned(),
                        component: None,
                    },
                ),
                None => (
                    HitTarget::ParamStepInt {
                        name: it.name.to_owned(),
                        delta: -1,
                    },
                    HitTarget::ParamStepInt {
                        name: it.name.to_owned(),
                        delta: 1,
                    },
                    HitTarget::ParamScrub {
                        name: it.name.to_owned(),
                        component: None,
                    },
                ),
            };
            if it.can_edit {
                self.draw_button(
                    panel, ox, oy, ctrl_x, y, step_w, row_h, "-", s, false, dec_hit,
                );
            }
            let vx = ctrl_x + step_w + 2 * s;
            hud::fill_rect_argb(panel, vx, y, val_w, row_h, pal.card_bg);
            hud::stroke_rect_argb(panel, vx, y, val_w, row_h, s, pal.border_subtle);
            let num_txt = match it.value {
                Value::Int(i) => format!("{i}"),
                Value::Long(l) => format!("{l}"),
                _ => String::new(),
            };
            let txt_w = (num_txt.len() as u32) * char_w;
            let tx = vx + val_w.saturating_sub(txt_w) / 2;
            hud::draw_text_argb(panel, &num_txt, tx, y + 4 * s, s, 6, pal.ivory);
            if it.can_edit {
                self.layout.hits.push((
                    Rect {
                        x: ox + vx,
                        y: oy + y,
                        w: val_w,
                        h: row_h,
                    },
                    scrub_hit,
                ));
                self.draw_button(
                    panel,
                    ox,
                    oy,
                    vx + val_w + 2 * s,
                    y,
                    step_w,
                    row_h,
                    "+",
                    s,
                    false,
                    inc_hit,
                );
            }
            y += row_h + 5 * s;
        }

        // ---- 5. Precision Scrubbers for Remaining Float / Vector Params ----
        let other_items: Vec<&ToolParamItem<'_>> = items
            .iter()
            .filter(|it| {
                !matches!(it.value, Value::Bool(_) | Value::Int(_) | Value::Long(_))
                    && !(matches!(it.value, Value::Vec3(_) | Value::Vec4(_))
                        && is_color_param_name(it.name))
            })
            .collect();
        for it in &other_items {
            let row_h = 14 * s;
            if y + row_h >= pane_bottom {
                break;
            }
            let val_w = (pane_w / 2).clamp(48 * s, 96 * s);
            let vx = pane_x + pane_w.saturating_sub(val_w);
            let lbl_cols = (vx.saturating_sub(pane_x + 4 * s) / char_w).max(4) as usize;
            hud::draw_text_argb(panel, it.name, pane_x, y + 3 * s, s, lbl_cols, pal.text);
            hud::fill_rect_argb(panel, vx, y, val_w, row_h, pal.card_bg);
            hud::stroke_rect_argb(panel, vx, y, val_w, row_h, s, pal.border_subtle);
            let txt = match &it.value {
                Value::Float(f) => format!("{f:.3}"),
                Value::Double(d) => format!("{d:.3}"),
                other => format!("{other}"),
            };
            hud::draw_text_argb(
                panel,
                &txt,
                vx + 4 * s,
                y + 3 * s,
                s,
                (val_w / char_w).saturating_sub(1).max(3) as usize,
                pal.ivory,
            );
            if it.can_edit {
                let hit = match it.node_id {
                    Some(nid) => HitTarget::NodeParamScrub {
                        node: nid.to_owned(),
                        name: it.name.to_owned(),
                        component: None,
                    },
                    None => HitTarget::ParamScrub {
                        name: it.name.to_owned(),
                        component: None,
                    },
                };
                self.layout.hits.push((
                    Rect {
                        x: ox + vx,
                        y: oy + y,
                        w: val_w,
                        h: row_h,
                    },
                    hit,
                ));
            }
            y += row_h + 4 * s;
        }

        // ---- 6. Interaction Guide Footer ----
        if y + 12 * s < pane_bottom {
            let tip = if detail.reads_input {
                "viewport pointer & keys feed this node live"
            } else {
                "stateful <~ node · click [reset] or F5 to restart"
            };
            hud::draw_text_argb(panel, tip, pane_x, y + 2 * s, s, max_cols, pal.muted);
        }
    }
}
