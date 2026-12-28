//! ABI- and annotation-driven `TOOL` right-pane workbench for interactive and
//! stateful nodes.
//!
//! Automatically unlocks as `[params | tool | kernel]` whenever the selected
//! node carries `@tool`, declares `input.read`, or holds `<~` committed state
//! feedback. Every icon strip, color swatch, bounded stepper, and toggle is
//! derived purely from the Kernel's `@tool` / `@param(...)` / `@color` /
//! `@range(...)` annotations and `enum` types — zero hardcoded domain logic.

use entelechy_graph::GraphParam;
use entelechy_kernel::Value;
use entelechy_session::{ParamUiMeta, Session};
use entelechy_stage::hud;

use crate::graph_canvas::{GraphNodeDetail, NodeParamEntry};

use super::icons::StudioIcon;
use super::render::{blend_rect_argb, draw_tapered_h};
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

/// Returns `true` when a `Vec3` / `Vec4` parameter represents a color either by
/// explicit `@color` / `@param(widget = "color")` annotation or by name fallback.
pub(super) fn is_color_param(name: &str, ui_meta: &ParamUiMeta) -> bool {
    if let Some(w) = ui_meta.widget.as_deref() {
        return w.eq_ignore_ascii_case("color");
    }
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
    ui_meta: ParamUiMeta,
}

impl Inspector {
    /// Renders the `@tool` / ABI-driven `TOOL` workbench inside the `GRAPH` right pane.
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

        // ---- 1. Capability Status & One-Click Action Bar (`@param(widget="button")` + `[reset]`) ----
        // Gather all parameters bound to this tool node (scene-promoted + node-local).
        let mut items: Vec<ToolParamItem<'_>> = Vec::new();
        for p in scoped_params {
            let val = overrides
                .get(&p.name)
                .cloned()
                .unwrap_or_else(|| p.default.clone());
            let ui_meta = detail
                .param_ui_meta
                .get(&p.name)
                .cloned()
                .unwrap_or_default();
            items.push(ToolParamItem {
                name: &p.name,
                node_id: None,
                value: val,
                can_edit: true,
                ui_meta,
            });
        }
        for np in &detail.node_params {
            let np_ref: &NodeParamEntry = np;
            items.push(ToolParamItem {
                name: &np_ref.name,
                node_id: Some(&detail.id),
                value: np_ref.value.clone(),
                can_edit: can_edit_node,
                ui_meta: np_ref.ui_meta.clone(),
            });
        }

        let is_button_param = |it: &ToolParamItem<'_>| {
            matches!(it.value, Value::Int(_) | Value::Long(_))
                && it.ui_meta.widget.as_deref().is_some_and(|w| {
                    w.eq_ignore_ascii_case("button") || w.eq_ignore_ascii_case("action")
                })
        };
        let button_items: Vec<&ToolParamItem<'_>> =
            items.iter().filter(|it| is_button_param(it)).collect();

        let bar_h = 13 * s;
        if y + bar_h < pane_bottom {
            let mut bx = pane_x;
            let mut right_edge = pane_x + pane_w;

            if !detail.state_ports.is_empty() {
                let rst_w = (5 * cell_w + 15) * s;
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
            } else if can_edit_node && let Some((from_port, to_port)) = &detail.suggested_state_loop
            {
                let lbl = "+ <~ loop";
                let btn_w = (lbl.chars().count() as u32 * cell_w + 10) * s;
                let btn_x = right_edge.saturating_sub(btn_w);
                self.draw_button(
                    panel,
                    ox,
                    oy,
                    btn_x,
                    y,
                    btn_w,
                    bar_h,
                    lbl,
                    s,
                    true,
                    HitTarget::NodeEnableStateLoop {
                        node: detail.id.clone(),
                        from_port: from_port.clone(),
                        to_port: to_port.clone(),
                    },
                );
                right_edge = btn_x.saturating_sub(4 * s);
            }

            if detail.tool_annotated {
                let lbl = match detail.tool_category.as_deref() {
                    Some(cat) if !cat.is_empty() => format!("@TOOL {cat}"),
                    _ => "@TOOL".to_owned(),
                };
                let bw = (lbl.chars().count() as u32) * char_w + 10 * s;
                if bx + bw <= right_edge {
                    let pill_a = self.mist_alpha(0.14, 0.45);
                    blend_rect_argb(
                        panel,
                        bx,
                        y,
                        bw,
                        bar_h,
                        crate::theme::scale_alpha_f32(pal.pill_bg, pill_a),
                    );
                    draw_tapered_h(
                        panel,
                        bx,
                        y + bar_h.saturating_sub(s),
                        bw,
                        s,
                        crate::theme::scale_alpha(pal.accent, 3, 4),
                    );
                    hud::draw_text_argb(
                        panel,
                        &lbl,
                        bx + 5 * s,
                        y + bar_h.saturating_sub(7 * s) / 2,
                        s,
                        lbl.chars().count(),
                        pal.accent,
                    );
                    bx += bw + 4 * s;
                }
            } else if detail.reads_input {
                let lbl = "LIVE INPUT";
                let bw = (lbl.len() as u32) * char_w + 14 * s;
                if bx + bw <= right_edge {
                    let pill_a = self.mist_alpha(0.14, 0.45);
                    blend_rect_argb(
                        panel,
                        bx,
                        y,
                        bw,
                        bar_h,
                        crate::theme::scale_alpha_f32(pal.pill_bg, pill_a),
                    );
                    draw_tapered_h(
                        panel,
                        bx,
                        y + bar_h.saturating_sub(s),
                        bw,
                        s,
                        crate::theme::scale_alpha(pal.ok, 3, 4),
                    );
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
                    let pill_a = self.mist_alpha(0.14, 0.45);
                    blend_rect_argb(
                        panel,
                        bx,
                        y,
                        bw,
                        bar_h,
                        crate::theme::scale_alpha_f32(pal.pill_bg, pill_a),
                    );
                    draw_tapered_h(
                        panel,
                        bx,
                        y + bar_h.saturating_sub(s),
                        bw,
                        s,
                        crate::theme::scale_alpha(pal.ok, 3, 4),
                    );
                    hud::draw_text_argb(
                        panel,
                        lbl,
                        bx + 5 * s,
                        y + bar_h.saturating_sub(7 * s) / 2,
                        s,
                        lbl.len(),
                        pal.ok,
                    );
                }
            }
            y += bar_h + 4 * s;
        }

        // ---- 1b. Declarative `@param(widget = "button")` Action Triggers (Undo / Redo / Fit ...) ----
        if !button_items.is_empty() && y + 14 * s < pane_bottom {
            let btn_h = 14 * s;
            let gap = 3 * s;
            let mut bx = pane_x;
            for it in &button_items {
                let icon = it
                    .ui_meta
                    .icon
                    .as_deref()
                    .and_then(StudioIcon::for_action_icon)
                    .or_else(|| StudioIcon::for_action_icon(it.name));
                let short_lbl = it.name.trim_end_matches("_view").trim_end_matches("_cmd");
                let bw = if icon.is_some() {
                    ((short_lbl.chars().count() as u32) * char_w + 16 * s).min(pane_w)
                } else {
                    ((short_lbl.chars().count() as u32) * char_w + 10 * s).min(pane_w)
                };
                if bx > pane_x && bx + bw > pane_x + pane_w {
                    bx = pane_x;
                    y += btn_h + gap;
                    if y + btn_h >= pane_bottom {
                        break;
                    }
                }
                let hit = match it.node_id {
                    Some(nid) => HitTarget::NodeParamStepInt {
                        node: nid.to_owned(),
                        name: it.name.to_owned(),
                        delta: 1,
                        min: None,
                        max: None,
                    },
                    None => HitTarget::ParamStepInt {
                        name: it.name.to_owned(),
                        delta: 1,
                        min: None,
                        max: None,
                    },
                };
                if it.can_edit {
                    if let Some(ic) = icon {
                        self.draw_icon_label_button(
                            panel,
                            ox,
                            oy,
                            bx,
                            y,
                            bw,
                            btn_h,
                            ic,
                            Some(short_lbl),
                            s,
                            false,
                            hit,
                        );
                    } else {
                        self.draw_button(panel, ox, oy, bx, y, bw, btn_h, short_lbl, s, false, hit);
                    }
                } else {
                    blend_rect_argb(
                        panel,
                        bx,
                        y,
                        bw,
                        btn_h,
                        crate::theme::scale_alpha_f32(pal.card_bg, self.mist_alpha(0.08, 0.32)),
                    );
                }
                bx += bw + gap;
            }
            y += btn_h + 5 * s;
        }

        let toolbox_param = detail.live_toolbox.as_ref().map(|(p, _)| p.as_str());
        let palette_param = detail.live_palette.as_ref().map(|(p, _)| p.as_str());

        // ---- 2a. Live Data-Driven `@toolbox` Array Toolbar (Plugged-in Tools Only!) ----
        if let Some((tb_param, slots)) = &detail.live_toolbox
            && !slots.is_empty()
            && y + 26 * s < pane_bottom
        {
            let tb_item = items.iter().find(|it| it.name == tb_param);
            let cur_slot = tb_item
                .map(|it| match it.value {
                    Value::Int(i) => i,
                    Value::Long(l) => l as i32,
                    _ => 0,
                })
                .unwrap_or(0)
                .clamp(0, slots.len().saturating_sub(1) as i32);
            let can_edit_tb = tb_item.is_none_or(|it| it.can_edit);
            let tb_node_id = tb_item.and_then(|it| it.node_id);

            let active_slot = slots[cur_slot as usize];
            let (_, active_name) = StudioIcon::for_tool_kind(active_slot[1]);
            let hdr = if active_slot[2] > 0 {
                format!(
                    "tools ({}) · {active_name} {}px",
                    slots.len(),
                    active_slot[2]
                )
            } else {
                format!("tools ({}) · {active_name}", slots.len())
            };
            hud::draw_text_argb(panel, &hdr, pane_x, y, s, max_cols, pal.ivory);
            y += 10 * s;

            let btn_h = 16 * s;
            let icon_w = 19 * s;
            let gap = 3 * s;
            let mut bx = pane_x;
            for (slot_idx, slot) in slots.iter().enumerate() {
                if bx > pane_x && bx + icon_w > pane_x + pane_w {
                    bx = pane_x;
                    y += btn_h + gap;
                    if y + btn_h >= pane_bottom {
                        break;
                    }
                }
                let (icon, base_name) = StudioIcon::for_tool_kind(slot[1]);
                let label = if slot[2] > 0 {
                    format!("{base_name} {}px", slot[2])
                } else {
                    base_name.to_owned()
                };
                let active = slot_idx as i32 == cur_slot;
                let hit = match tb_node_id {
                    Some(nid) => HitTarget::NodeParamSetInt {
                        node: nid.to_owned(),
                        name: tb_param.clone(),
                        value: slot_idx as i32,
                        label,
                    },
                    None => HitTarget::ParamSetInt {
                        name: tb_param.clone(),
                        value: slot_idx as i32,
                        label,
                    },
                };
                if can_edit_tb {
                    self.draw_icon_button(
                        panel, ox, oy, bx, y, icon_w, btn_h, icon, s, active, hit,
                    );
                } else {
                    blend_rect_argb(
                        panel,
                        bx,
                        y,
                        icon_w,
                        btn_h,
                        crate::theme::scale_alpha_f32(pal.card_bg, self.mist_alpha(0.08, 0.32)),
                    );
                }
                bx += icon_w + gap;
            }
            y += btn_h + 6 * s;
        }

        // ---- 2. Enum / `@param(widget = "icons" | "pills")` Toolbars (Top Billing!) ----
        let enum_items: Vec<&ToolParamItem<'_>> = items
            .iter()
            .filter(|it| {
                matches!(it.value, Value::Int(_) | Value::Long(_))
                    && !it.ui_meta.enum_variants.is_empty()
                    && !is_button_param(it)
                    && Some(it.name) != toolbox_param
                    && Some(it.name) != palette_param
            })
            .collect();
        for it in &enum_items {
            if y + 28 * s >= pane_bottom {
                break;
            }
            let cur_i = match it.value {
                Value::Int(i) => i,
                Value::Long(l) => l as i32,
                _ => 0,
            };
            let active_label = it
                .ui_meta
                .enum_variants
                .iter()
                .find(|(_, v)| *v == cur_i)
                .map(|(n, _)| n.as_str())
                .unwrap_or("");
            let hdr = if active_label.is_empty() {
                it.name.to_owned()
            } else {
                format!("{} · {active_label}", it.name)
            };
            hud::draw_text_argb(panel, &hdr, pane_x, y, s, max_cols, pal.ivory);
            y += 10 * s;

            let wants_icons =
                it.ui_meta.widget.as_deref().is_some_and(|w| {
                    w.eq_ignore_ascii_case("icons") || w.eq_ignore_ascii_case("icon")
                }) || it
                    .ui_meta
                    .enum_variants
                    .iter()
                    .all(|(n, _)| StudioIcon::for_tool_variant(n).is_some());

            let btn_h = 16 * s;
            let icon_w = 19 * s;
            let gap = 3 * s;
            let mut bx = pane_x;
            for (var_name, var_val) in &it.ui_meta.enum_variants {
                let active = *var_val == cur_i;
                let maybe_icon = wants_icons
                    .then(|| StudioIcon::for_tool_variant(var_name))
                    .flatten();
                let bw = if maybe_icon.is_some() {
                    icon_w
                } else {
                    ((var_name.chars().count() as u32) * char_w + 10 * s).min(pane_w)
                };
                if bx > pane_x && bx + bw > pane_x + pane_w {
                    bx = pane_x;
                    y += btn_h + gap;
                    if y + btn_h >= pane_bottom {
                        break;
                    }
                }
                let hit = match it.node_id {
                    Some(nid) => HitTarget::NodeParamSetInt {
                        node: nid.to_owned(),
                        name: it.name.to_owned(),
                        value: *var_val,
                        label: var_name.clone(),
                    },
                    None => HitTarget::ParamSetInt {
                        name: it.name.to_owned(),
                        value: *var_val,
                        label: var_name.clone(),
                    },
                };
                if it.can_edit {
                    if let Some(icon) = maybe_icon {
                        self.draw_icon_button(
                            panel, ox, oy, bx, y, bw, btn_h, icon, s, active, hit,
                        );
                    } else {
                        self.draw_button(panel, ox, oy, bx, y, bw, btn_h, var_name, s, active, hit);
                    }
                } else {
                    blend_rect_argb(
                        panel,
                        bx,
                        y,
                        bw,
                        btn_h,
                        crate::theme::scale_alpha_f32(pal.card_bg, self.mist_alpha(0.08, 0.32)),
                    );
                }
                bx += bw + gap;
            }
            y += btn_h + 5 * s;
        }

        // ---- 3. Big Tactile Bool Tool Toggle Pills ----
        let bool_items: Vec<&ToolParamItem<'_>> = items
            .iter()
            .filter(|it| matches!(it.value, Value::Bool(_)))
            .collect();
        if !bool_items.is_empty() && y + 14 * s < pane_bottom {
            let pill_h = 14 * s;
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
                    blend_rect_argb(
                        panel,
                        px,
                        y,
                        pw,
                        pill_h,
                        crate::theme::scale_alpha_f32(pal.card_bg, self.mist_alpha(0.08, 0.32)),
                    );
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

        // ---- 4a. Live Data-Driven `@palette` Swatch Deck (Wired Upstream `Rows<Vec4>`) ----
        if let Some((pal_param, colors)) = &detail.live_palette
            && !colors.is_empty()
            && y + 24 * s < pane_bottom
        {
            let pal_item = items.iter().find(|it| it.name == pal_param);
            let can_edit_pal = pal_item.is_none_or(|it| it.can_edit);
            let pal_node_id = pal_item.and_then(|it| it.node_id);
            let is_index_param =
                pal_item.is_none_or(|it| matches!(it.value, Value::Int(_) | Value::Long(_)));

            let cur_idx = if is_index_param {
                pal_item
                    .map(|it| match it.value {
                        Value::Int(i) => i,
                        Value::Long(l) => l as i32,
                        _ => 0,
                    })
                    .unwrap_or(0)
                    .clamp(0, colors.len().saturating_sub(1) as i32)
            } else {
                -1
            };

            let row_h = 12 * s;
            let hdr = if is_index_param {
                format!("palette ({}) · #{cur_idx}", colors.len())
            } else {
                format!("palette ({})", colors.len())
            };
            hud::draw_text_argb(
                panel,
                &hdr,
                pane_x,
                y + 2 * s,
                s,
                max_cols.min(20),
                pal.ivory,
            );

            let active_rgb = if is_index_param && cur_idx >= 0 {
                Some(colors[cur_idx as usize])
            } else {
                pal_item.and_then(|it| match &it.value {
                    Value::Vec3(v) => Some([
                        (v[0].clamp(0.0, 1.0) * 255.0).round() as u8,
                        (v[1].clamp(0.0, 1.0) * 255.0).round() as u8,
                        (v[2].clamp(0.0, 1.0) * 255.0).round() as u8,
                    ]),
                    Value::Vec4(v) => Some([
                        (v[0].clamp(0.0, 1.0) * 255.0).round() as u8,
                        (v[1].clamp(0.0, 1.0) * 255.0).round() as u8,
                        (v[2].clamp(0.0, 1.0) * 255.0).round() as u8,
                    ]),
                    _ => None,
                })
            };
            if let Some(rgb) = active_rgb {
                let sw_w = 28 * s;
                let sw_x = pane_x + pane_w.saturating_sub(sw_w);
                let argb = 0xFF00_0000
                    | (u32::from(rgb[0]) << 16)
                    | (u32::from(rgb[1]) << 8)
                    | u32::from(rgb[2]);
                hud::fill_rect_argb(panel, sw_x, y + s, sw_w, row_h - 2 * s, argb);
                hud::stroke_rect_argb(panel, sw_x, y + s, sw_w, row_h - 2 * s, s, pal.ivory);
            }
            y += row_h + 3 * s;

            let tile_w = 14 * s;
            let tile_h = 12 * s;
            let gap = 3 * s;
            let mut tx = pane_x;
            for (ci, &rgb) in colors.iter().enumerate() {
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
                let active = if is_index_param {
                    ci as i32 == cur_idx
                } else {
                    pal_item.is_some_and(|it| swatch_matches(&it.value, rgb))
                };
                hud::fill_rect_argb(panel, tx, y, tile_w, tile_h, col);
                if active {
                    hud::stroke_rect_argb(panel, tx, y, tile_w, tile_h, s, pal.ivory);
                }
                if can_edit_pal {
                    let hit = if is_index_param {
                        let lbl = format!("#{ci} #{:02x}{:02x}{:02x}", rgb[0], rgb[1], rgb[2]);
                        match pal_node_id {
                            Some(nid) => HitTarget::NodeParamSetInt {
                                node: nid.to_owned(),
                                name: pal_param.clone(),
                                value: ci as i32,
                                label: lbl,
                            },
                            None => HitTarget::ParamSetInt {
                                name: pal_param.clone(),
                                value: ci as i32,
                                label: lbl,
                            },
                        }
                    } else {
                        match pal_node_id {
                            Some(nid) => HitTarget::NodeParamSetColor {
                                node: nid.to_owned(),
                                name: pal_param.clone(),
                                rgb,
                            },
                            None => HitTarget::ParamSetColor {
                                name: pal_param.clone(),
                                rgb,
                            },
                        }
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
            y += tile_h + 7 * s;
        }

        // ---- 4. Live Color Swatches + 12-Color Quick Palette Deck ----
        let color_items: Vec<&ToolParamItem<'_>> = items
            .iter()
            .filter(|it| {
                matches!(it.value, Value::Vec3(_) | Value::Vec4(_))
                    && is_color_param(it.name, &it.ui_meta)
                    && Some(it.name) != palette_param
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

            let sw_x = pane_x + ((it.name.chars().count().min(14) as u32) + 1) * char_w;
            let sw_w = 24 * s;
            if let Some(argb) = value_to_argb_swatch(&it.value)
                && sw_x + sw_w <= pane_x + pane_w
            {
                hud::fill_rect_argb(panel, sw_x, y + s, sw_w, row_h - 2 * s, argb);
            }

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
                    let chip_active = self.graph_ui.scrub.as_ref().is_some_and(|d| {
                        d.node.as_deref() == it.node_id
                            && d.name == it.name
                            && d.component == Some(ci)
                    });
                    let chip_hov = self
                        .hover_pos
                        .is_some_and(|(hx, hy)| chip_rect.contains(hx, hy));
                    let chip_bg = if chip_active {
                        crate::theme::scale_alpha_f32(pal.row_sel_bg, self.mist_alpha(0.38, 0.72))
                    } else if chip_hov && it.can_edit {
                        crate::theme::scale_alpha_f32(pal.row_hover_bg, self.mist_alpha(0.26, 0.54))
                    } else {
                        crate::theme::scale_alpha_f32(pal.card_bg, self.mist_alpha(0.08, 0.32))
                    };
                    blend_rect_argb(panel, cx, y, chip_w, row_h, chip_bg);
                    draw_tapered_h(
                        panel,
                        cx,
                        y + row_h.saturating_sub(s),
                        chip_w,
                        s,
                        if chip_active || (chip_hov && it.can_edit) {
                            *ax_col
                        } else {
                            crate::theme::scale_alpha(*ax_col, 2, 5)
                        },
                    );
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
                if active {
                    hud::stroke_rect_argb(panel, tx, y, tile_w, tile_h, s, pal.ivory);
                }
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

        // ---- 5. Bounded Tactile [-] val [+] Steppers for Non-Enum Int Params ----
        let int_items: Vec<&ToolParamItem<'_>> = items
            .iter()
            .filter(|it| {
                matches!(it.value, Value::Int(_) | Value::Long(_))
                    && it.ui_meta.enum_variants.is_empty()
                    && !is_button_param(it)
                    && Some(it.name) != toolbox_param
                    && Some(it.name) != palette_param
            })
            .collect();
        for it in &int_items {
            let row_h = 15 * s;
            if y + row_h >= pane_bottom {
                break;
            }
            let min_i = it.ui_meta.min.map(|v| v.round() as i32);
            let max_i = it.ui_meta.max.map(|v| v.round() as i32);
            let step_i = it
                .ui_meta
                .step
                .map(|v| (v.round() as i32).max(1))
                .unwrap_or(1);

            let step_w = 15 * s;
            let val_w = 34 * s;
            let ctrl_w = step_w * 2 + val_w + 4 * s;
            let ctrl_x = pane_x + pane_w.saturating_sub(ctrl_w);
            let lbl_cols = (ctrl_x.saturating_sub(pane_x + 4 * s) / char_w).max(4) as usize;
            let lbl = match (min_i, max_i) {
                (Some(lo), Some(hi)) => format!("{} ({lo}..{hi})", it.name),
                _ => it.name.to_owned(),
            };
            hud::draw_text_argb(panel, &lbl, pane_x, y + 4 * s, s, lbl_cols, pal.text);

            let (dec_hit, inc_hit, scrub_hit) = match it.node_id {
                Some(nid) => (
                    HitTarget::NodeParamStepInt {
                        node: nid.to_owned(),
                        name: it.name.to_owned(),
                        delta: -step_i,
                        min: min_i,
                        max: max_i,
                    },
                    HitTarget::NodeParamStepInt {
                        node: nid.to_owned(),
                        name: it.name.to_owned(),
                        delta: step_i,
                        min: min_i,
                        max: max_i,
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
                        delta: -step_i,
                        min: min_i,
                        max: max_i,
                    },
                    HitTarget::ParamStepInt {
                        name: it.name.to_owned(),
                        delta: step_i,
                        min: min_i,
                        max: max_i,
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
            let val_rect = Rect {
                x: ox + vx,
                y: oy + y,
                w: val_w,
                h: row_h,
            };
            let val_active = self.graph_ui.scrub.as_ref().is_some_and(|d| {
                d.node.as_deref() == it.node_id && d.name == it.name && d.component.is_none()
            });
            let val_hov = self
                .hover_pos
                .is_some_and(|(hx, hy)| val_rect.contains(hx, hy));
            let val_bg = if val_active {
                crate::theme::scale_alpha_f32(pal.row_sel_bg, self.mist_alpha(0.38, 0.72))
            } else if val_hov && it.can_edit {
                crate::theme::scale_alpha_f32(pal.row_hover_bg, self.mist_alpha(0.26, 0.54))
            } else {
                crate::theme::scale_alpha_f32(pal.card_bg, self.mist_alpha(0.08, 0.32))
            };
            blend_rect_argb(panel, vx, y, val_w, row_h, val_bg);
            draw_tapered_h(
                panel,
                vx,
                y + row_h.saturating_sub(s),
                val_w,
                s,
                if val_active {
                    pal.accent
                } else if val_hov && it.can_edit {
                    crate::theme::scale_alpha(pal.accent, 3, 4)
                } else {
                    0x26FF_FFFF
                },
            );
            let num_txt = match it.value {
                Value::Int(i) => format!("{i}"),
                Value::Long(l) => format!("{l}"),
                _ => String::new(),
            };
            let txt_w = (num_txt.len() as u32) * char_w;
            let tx = vx + val_w.saturating_sub(txt_w) / 2;
            hud::draw_text_argb(
                panel,
                &num_txt,
                tx,
                y + 4 * s,
                s,
                6,
                if val_active { pal.accent } else { pal.ivory },
            );
            if it.can_edit {
                self.layout.hits.push((val_rect, scrub_hit));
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

        // ---- 6. Precision Scrubbers for Remaining Float / Vector Params ----
        let other_items: Vec<&ToolParamItem<'_>> = items
            .iter()
            .filter(|it| {
                !matches!(it.value, Value::Bool(_) | Value::Int(_) | Value::Long(_))
                    && !(matches!(it.value, Value::Vec3(_) | Value::Vec4(_))
                        && is_color_param(it.name, &it.ui_meta))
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
            let val_rect = Rect {
                x: ox + vx,
                y: oy + y,
                w: val_w,
                h: row_h,
            };
            let val_active = self.graph_ui.scrub.as_ref().is_some_and(|d| {
                d.node.as_deref() == it.node_id && d.name == it.name && d.component.is_none()
            });
            let val_hov = self
                .hover_pos
                .is_some_and(|(hx, hy)| val_rect.contains(hx, hy));
            let val_bg = if val_active {
                crate::theme::scale_alpha_f32(pal.row_sel_bg, self.mist_alpha(0.38, 0.72))
            } else if val_hov && it.can_edit {
                crate::theme::scale_alpha_f32(pal.row_hover_bg, self.mist_alpha(0.26, 0.54))
            } else {
                crate::theme::scale_alpha_f32(pal.card_bg, self.mist_alpha(0.08, 0.32))
            };
            blend_rect_argb(panel, vx, y, val_w, row_h, val_bg);
            draw_tapered_h(
                panel,
                vx,
                y + row_h.saturating_sub(s),
                val_w,
                s,
                if val_active {
                    pal.accent
                } else if val_hov && it.can_edit {
                    crate::theme::scale_alpha(pal.accent, 3, 4)
                } else {
                    0x26FF_FFFF
                },
            );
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
                if val_active { pal.accent } else { pal.ivory },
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
                self.layout.hits.push((val_rect, hit));
            }
            y += row_h + 4 * s;
        }

        // ---- 7. Interaction Guide Footer ----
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
