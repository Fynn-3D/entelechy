//! Houdini-style contextual parameter & kernel inspection pane for the `GRAPH` tab.

use entelechy_kernel::Value;
use entelechy_kernel::clock::now as clock_now;
use entelechy_session::Session;
use entelechy_stage::hud;

use crate::graph_canvas::GraphNodeKind;

use super::super::code_view::{contains_ci, render_code_viewport};
use super::super::helpers::{
    component_label, format_f64, format_float, matrix_summary, value_differs_from_default,
    value_to_dir3, value_to_xy, vec_color_swatch,
};
use super::super::icons::StudioIcon;
use super::super::render::{blend_rect_argb, draw_micro_triangle, draw_tapered_h, draw_tapered_v};
use super::super::{
    AI_TOUCH_FLASH, CollapsedEdgeSide, GraphPaneMode, HitTarget, Inspector, InspectorFrameInfo,
    Rect, ScrollKind,
};
use super::widgets::format_float_semantic;

impl Inspector {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn render_houdini_param_pane(
        &mut self,
        panel: &mut hud::Panel,
        session: &Session,
        info: &InspectorFrameInfo,
        ox: u32,
        oy: u32,
        pane_x: u32,
        pane_y: u32,
        pane_w: u32,
        pane_h: u32,
        wide: bool,
        s: u32,
    ) {
        let pal = self.theme.palette();
        let (cell_w, _) = hud::glyph_cell();
        let char_w = cell_w * s;
        let max_cols = (pane_w / char_w).max(10) as usize;
        let pane_bottom = pane_y.saturating_add(pane_h);
        let fold_icon = if wide {
            StudioIcon::ChevronRight
        } else {
            StudioIcon::ChevronDown
        };
        let fold_w = 14 * s;
        let hdr_h = 13 * s;
        let fold_x = pane_x + pane_w.saturating_sub(fold_w);
        self.draw_icon_button(
            panel,
            ox,
            oy,
            fold_x,
            pane_y,
            fold_w,
            hdr_h,
            fold_icon,
            s,
            false,
            HitTarget::ToggleGraphParams,
        );

        let Some(graph) = session.graph() else {
            self.layout.param_total_count = 0;
            hud::draw_text_argb(
                panel,
                "no scene loaded",
                pane_x,
                pane_y + 3 * s,
                s,
                (fold_x.saturating_sub(pane_x + 4 * s) / char_w).max(6) as usize,
                pal.muted,
            );
            return;
        };

        let selected_detail = self.graph.selected().and_then(|id| {
            self.graph
                .inspect_node(session, id, &info.stats.busiest_nodes)
        });

        let mut list_y = pane_y;
        let overrides = session.params();

        // Contextual Header Strip (Node Identity + [pv]/[expand]/[all]/[>] OR Scene Params + [reset all]/[>])
        let scoped_params: Vec<&entelechy_graph::GraphParam> = if let Some(ref detail) =
            selected_detail
        {
            let mut right_edge = fold_x.saturating_sub(3 * s);

            let all_w = (3 * cell_w + 8) * s;
            let all_x = right_edge.saturating_sub(all_w);
            self.draw_button(
                panel,
                ox,
                oy,
                all_x,
                list_y,
                all_w,
                hdr_h,
                "all",
                s,
                false,
                HitTarget::GraphSelectNode(None),
            );
            right_edge = all_x.saturating_sub(3 * s);

            match detail.kind {
                GraphNodeKind::Node => {
                    if session.scene_is_writable() && !detail.id.contains('.') {
                        let del_w = 14 * s;
                        let del_x = right_edge.saturating_sub(del_w);
                        self.draw_icon_button(
                            panel,
                            ox,
                            oy,
                            del_x,
                            list_y,
                            del_w,
                            hdr_h,
                            StudioIcon::Clear,
                            s,
                            false,
                            HitTarget::GraphDeleteSelected,
                        );
                        right_edge = del_x.saturating_sub(3 * s);
                    }
                    let is_pv = info.preview_node.as_deref() == Some(detail.id.as_str());
                    let pv_w = 14 * s;
                    let pv_x = right_edge.saturating_sub(pv_w);
                    let target = if is_pv { None } else { Some(detail.id.clone()) };
                    self.draw_icon_button(
                        panel,
                        ox,
                        oy,
                        pv_x,
                        list_y,
                        pv_w,
                        hdr_h,
                        StudioIcon::Preview,
                        s,
                        is_pv,
                        HitTarget::SelectPreviewNode(target),
                    );
                    right_edge = pv_x.saturating_sub(4 * s);
                }
                GraphNodeKind::Draft => {
                    let del_w = 14 * s;
                    let del_x = right_edge.saturating_sub(del_w);
                    self.draw_icon_button(
                        panel,
                        ox,
                        oy,
                        del_x,
                        list_y,
                        del_w,
                        hdr_h,
                        StudioIcon::Clear,
                        s,
                        true,
                        HitTarget::GraphDeleteSelected,
                    );
                    right_edge = del_x.saturating_sub(4 * s);
                }
                GraphNodeKind::Subgraph => {
                    if let Some(pfx) = detail.id.strip_prefix("grp:") {
                        let exp_w = (6 * cell_w + 17) * s;
                        let exp_x = right_edge.saturating_sub(exp_w);
                        self.draw_icon_label_button(
                            panel,
                            ox,
                            oy,
                            exp_x,
                            list_y,
                            exp_w,
                            hdr_h,
                            StudioIcon::UnfoldAll,
                            Some("expand"),
                            s,
                            true,
                            HitTarget::GraphExpandGroup(pfx.to_owned()),
                        );
                        right_edge = exp_x.saturating_sub(4 * s);
                    }
                }
                GraphNodeKind::Output => {
                    let is_final = info.preview_node.is_none();
                    let pv_w = 14 * s;
                    let pv_x = right_edge.saturating_sub(pv_w);
                    self.draw_icon_button(
                        panel,
                        ox,
                        oy,
                        pv_x,
                        list_y,
                        pv_w,
                        hdr_h,
                        StudioIcon::Preview,
                        s,
                        is_final,
                        HitTarget::SelectPreviewNode(None),
                    );
                    right_edge = pv_x.saturating_sub(4 * s);
                }
                GraphNodeKind::Input => {}
            }

            let title = match detail.kind {
                GraphNodeKind::Node => {
                    let k_tag = match (&detail.kernel, detail.generation) {
                        (Some(k), Some(g)) => format!(" · {k} g{g}"),
                        (Some(k), None) => format!(" · {k}"),
                        _ => String::new(),
                    };
                    let ms_tag = detail
                        .gpu_ms
                        .map(|ms| format!(" · {ms:.2}ms"))
                        .unwrap_or_default();
                    format!("{}{k_tag}{ms_tag}", detail.id)
                }
                GraphNodeKind::Subgraph => {
                    let clean = detail.id.trim_start_matches("grp:");
                    if detail.tool_annotated {
                        let ms_tag = detail
                            .gpu_ms
                            .map(|ms| format!(" · {ms:.2}ms"))
                            .unwrap_or_default();
                        format!("{clean} · @tool{ms_tag}")
                    } else {
                        format!("{clean} ({} nodes)", detail.child_nodes.len())
                    }
                }
                GraphNodeKind::Draft => {
                    let k = detail.kernel.as_deref().unwrap_or("draft");
                    format!("draft · {} · {k}", detail.id)
                }
                GraphNodeKind::Input => format!("input · {}", detail.id.trim_start_matches("in:")),
                GraphNodeKind::Output => {
                    format!("output · {}", detail.id.trim_start_matches("out:"))
                }
            };
            let title_cols = (right_edge.saturating_sub(pane_x + 2 * s) / char_w).max(6) as usize;
            hud::draw_text_argb(
                panel,
                &title,
                pane_x,
                list_y + 3 * s,
                s,
                title_cols,
                pal.accent,
            );
            list_y += hdr_h + 2 * s;
            if let Some(doc) = detail.doc.as_deref()
                && list_y + 10 * s < pane_bottom
            {
                hud::draw_text_argb(panel, doc, pane_x, list_y, s, max_cols, pal.text);
                list_y += 10 * s;
            }

            graph
                .params
                .iter()
                .filter(|p| detail.graph_params.iter().any(|gp| gp == &p.name))
                .collect()
        } else {
            let overridden_count = graph
                .params
                .iter()
                .filter(|p| {
                    overrides
                        .get(&p.name)
                        .is_some_and(|v| value_differs_from_default(v, &p.default))
                })
                .count();
            let mut right_edge = fold_x.saturating_sub(3 * s);
            if overridden_count > 0 {
                let rst_w = (3 * cell_w + 17) * s;
                let rst_x = right_edge.saturating_sub(rst_w);
                self.draw_icon_label_button(
                    panel,
                    ox,
                    oy,
                    rst_x,
                    list_y,
                    rst_w,
                    hdr_h,
                    StudioIcon::Reset,
                    Some("all"),
                    s,
                    false,
                    HitTarget::ParamResetAll,
                );
                right_edge = rst_x.saturating_sub(4 * s);
            }
            let lbl_base = "scene params";
            let cnt_tag = format!(" ({})", graph.params.len());
            let mod_tag = if overridden_count > 0 {
                format!(" · {overridden_count} mod")
            } else {
                String::new()
            };
            let hdr_y = list_y + 2 * s;
            let mut hx = pane_x;
            let base_cols = (right_edge.saturating_sub(hx) / char_w).max(4) as usize;
            hud::draw_text_argb(panel, lbl_base, hx, hdr_y, s, base_cols, pal.ivory);
            hx += (lbl_base.chars().count().min(base_cols) as u32) * char_w;
            if hx + char_w <= right_edge {
                let cnt_cols = (right_edge.saturating_sub(hx) / char_w) as usize;
                hud::draw_text_argb(panel, &cnt_tag, hx, hdr_y, s, cnt_cols, pal.muted);
                hx += (cnt_tag.chars().count().min(cnt_cols) as u32) * char_w;
            }
            if !mod_tag.is_empty() && hx + char_w <= right_edge {
                let mod_cols = (right_edge.saturating_sub(hx) / char_w) as usize;
                hud::draw_text_argb(panel, &mod_tag, hx, hdr_y, s, mod_cols, pal.accent);
            }
            list_y += hdr_h + 3 * s;

            graph.params.iter().collect()
        };

        // Contextual mode toggle strip: [sliders params] ([bolt tool]) [kernel] ...
        let is_tool_node = selected_detail
            .as_ref()
            .is_some_and(crate::graph_canvas::GraphNodeDetail::is_tool_node);
        let effective_mode = if self.graph_ui.pane_mode == GraphPaneMode::Tool && !is_tool_node {
            GraphPaneMode::Params
        } else {
            self.graph_ui.pane_mode
        };
        let mode_h = 13 * s;
        let params_w = (6 * cell_w + 17) * s;
        let tool_w = (4 * cell_w + 17) * s;
        let kernel_w = (6 * cell_w + 17) * s;
        let mut tab_x = pane_x;
        self.draw_icon_label_button(
            panel,
            ox,
            oy,
            tab_x,
            list_y,
            params_w,
            mode_h,
            StudioIcon::Sliders,
            Some("params"),
            s,
            effective_mode == GraphPaneMode::Params,
            HitTarget::SetGraphPane(GraphPaneMode::Params),
        );
        tab_x += params_w + 3 * s;
        if is_tool_node {
            self.draw_icon_label_button(
                panel,
                ox,
                oy,
                tab_x,
                list_y,
                tool_w,
                mode_h,
                StudioIcon::Bolt,
                Some("tool"),
                s,
                effective_mode == GraphPaneMode::Tool,
                HitTarget::SetGraphPane(GraphPaneMode::Tool),
            );
            tab_x += tool_w + 3 * s;
        }
        self.draw_icon_label_button(
            panel,
            ox,
            oy,
            tab_x,
            list_y,
            kernel_w,
            mode_h,
            StudioIcon::DocKernel,
            Some("kernel"),
            s,
            effective_mode == GraphPaneMode::Kernel,
            HitTarget::SetGraphPane(GraphPaneMode::Kernel),
        );
        let mode_strip_end = tab_x + kernel_w;

        // Compact Tool-Solo toggle ([solo] hides Graph Canvas for an unobstructed
        // right-edge tool dock; [graph] restores the full node graph). Skip `[solo]`
        // on `Kernel` mode so the kernel toolbar icons never collide with it, and
        // reserve `mode_strip_right` whenever `[graph]` is shown.
        let mut mode_strip_right = pane_x + pane_w;
        if (is_tool_node && effective_mode != GraphPaneMode::Kernel)
            || self.graph_ui.canvas_collapsed
        {
            let (s_icon, s_lbl, s_accent) = if self.graph_ui.canvas_collapsed {
                (StudioIcon::TabGraph, "graph", true)
            } else {
                (StudioIcon::Fit, "solo", false)
            };
            let sw = (s_lbl.len() as u32 * cell_w + 17) * s;
            let sx = pane_x + pane_w.saturating_sub(sw);
            if sx >= mode_strip_end + 4 * s {
                self.draw_icon_label_button(
                    panel,
                    ox,
                    oy,
                    sx,
                    list_y,
                    sw,
                    mode_h,
                    s_icon,
                    Some(s_lbl),
                    s,
                    s_accent,
                    HitTarget::ToggleGraphCanvasSolo,
                );
                mode_strip_right = sx.saturating_sub(4 * s);
            }
        }
        draw_tapered_h(
            panel,
            pane_x,
            list_y + mode_h + 2 * s,
            pane_w,
            s,
            crate::theme::scale_alpha(pal.muted, 1, 7),
        );

        if effective_mode == GraphPaneMode::Tool
            && let Some(ref detail) = selected_detail
        {
            list_y += mode_h + 6 * s;
            self.render_tool_pane(
                panel,
                session,
                info,
                detail,
                &scoped_params,
                ox,
                oy,
                pane_x,
                list_y,
                pane_w,
                pane_bottom,
                s,
            );
            return;
        }

        if effective_mode == GraphPaneMode::Kernel {
            self.render_kernel_pane_body(
                panel,
                session,
                info,
                selected_detail.as_ref(),
                ox,
                oy,
                pane_x,
                list_y,
                pane_w,
                pane_bottom,
                mode_h,
                mode_strip_end,
                mode_strip_right,
                max_cols,
                s,
            );
            return;
        }

        list_y += mode_h + 5 * s;

        let scoped_params: Vec<&entelechy_graph::GraphParam> =
            if self.search.open && !self.search.query.trim().is_empty() {
                let q = self.search.query.trim().to_lowercase();
                let filtered: Vec<&entelechy_graph::GraphParam> = scoped_params
                    .iter()
                    .copied()
                    .filter(|p| contains_ci(&p.name, &q) || contains_ci(&p.ty, &q))
                    .collect();
                // If a node was matched by node name and none of its param names contain `q`,
                // keep the selected node's params visible for immediate tweaking.
                if filtered.is_empty() && selected_detail.is_some() {
                    scoped_params
                } else {
                    filtered
                }
            } else {
                scoped_params
            };

        let node_params_filtered: Vec<&crate::graph_canvas::NodeParamEntry> =
            if let Some(ref detail) = selected_detail
                && detail.kind == GraphNodeKind::Node
            {
                if self.search.open && !self.search.query.trim().is_empty() {
                    let q = self.search.query.trim().to_lowercase();
                    let filtered: Vec<&crate::graph_canvas::NodeParamEntry> = detail
                        .node_params
                        .iter()
                        .filter(|p| contains_ci(&p.name, &q) || contains_ci(&p.ty, &q))
                        .collect();
                    if filtered.is_empty() {
                        detail.node_params.iter().collect()
                    } else {
                        filtered
                    }
                } else {
                    detail.node_params.iter().collect()
                }
            } else {
                Vec::new()
            };

        enum ParamRow<'a> {
            Scene(&'a entelechy_graph::GraphParam),
            Node {
                node_id: &'a str,
                entry: &'a crate::graph_canvas::NodeParamEntry,
                can_edit: bool,
            },
        }
        impl<'a> ParamRow<'a> {
            fn name(&self) -> &'a str {
                match self {
                    Self::Scene(p) => p.name.as_str(),
                    Self::Node { entry, .. } => entry.name.as_str(),
                }
            }
        }

        let mut rows: Vec<ParamRow<'_>> =
            Vec::with_capacity(scoped_params.len() + node_params_filtered.len());
        for p in &scoped_params {
            rows.push(ParamRow::Scene(p));
        }
        if let Some(ref detail) = selected_detail
            && detail.kind == GraphNodeKind::Node
        {
            let can_edit = !detail.id.contains('.');
            for entry in &node_params_filtered {
                rows.push(ParamRow::Node {
                    node_id: detail.id.as_str(),
                    entry,
                    can_edit,
                });
            }
        }

        let scene_ui_meta = self.ensure_scene_param_ui_meta(session);
        let search_active = self.search.open && !self.search.query.trim().is_empty();

        // Group parameters cleanly:
        // 1. Honor explicit `@group("...")` / `@param(group = "...")` declarations first.
        // 2. For ungrouped params, automatically cluster contiguous runs of 2+ params
        //    sharing an underscore prefix (`start_*`, `force_*`, `eye_*`, ...) and
        //    strip the redundant prefix on child labels.
        // Every group header is clickable to fold/unfold (search temporarily shows matches).
        enum DisplayItem<'a> {
            GroupHeader {
                key: String,
                title: String,
                count: usize,
                folded: bool,
            },
            Param {
                row: ParamRow<'a>,
                display_name: &'a str,
            },
            RecordField {
                node_opt: Option<String>,
                parent_name: String,
                field_idx: usize,
                field_name: Option<String>,
                value: Value,
                default: Value,
                can_edit: bool,
            },
        }
        let expanded_records = &self.graph_ui.expanded_records;
        let scrub_ref = &self.graph_ui.scrub;
        let collect_record_children = |row: &ParamRow<'_>| match row {
            ParamRow::Scene(p) => {
                let key = format!("rec:scene:{}", p.name);
                let val = overrides.get(&p.name).unwrap_or(&p.default);
                if expanded_records.contains(&key)
                    && let Value::Record(fields) = val
                {
                    let def_fields = match &p.default {
                        Value::Record(df) => Some(df.as_slice()),
                        _ => None,
                    };
                    let field_names = selected_detail
                        .as_ref()
                        .and_then(|d| d.param_ui_meta.get(&p.name))
                        .or_else(|| scene_ui_meta.get(&p.name))
                        .map(|m| m.struct_fields.as_slice());
                    Some((
                        None::<String>,
                        p.name.clone(),
                        true,
                        fields
                            .iter()
                            .enumerate()
                            .map(|(i, v)| {
                                let d = def_fields
                                    .and_then(|df| df.get(i))
                                    .cloned()
                                    .unwrap_or_else(|| v.clone());
                                let fname = field_names.and_then(|ns| ns.get(i)).cloned();
                                (i, fname, v.clone(), d)
                            })
                            .collect::<Vec<_>>(),
                    ))
                } else {
                    None
                }
            }
            ParamRow::Node {
                node_id,
                entry,
                can_edit,
            } => {
                let key = format!("rec:node:{node_id}:{}", entry.name);
                let live_val = scrub_ref
                    .as_ref()
                    .filter(|d| d.node.as_deref() == Some(*node_id) && d.name == entry.name)
                    .map(|d| &d.current_value)
                    .unwrap_or(&entry.value);
                if expanded_records.contains(&key)
                    && let Value::Record(fields) = live_val
                {
                    let def_fields = match &entry.default {
                        Value::Record(df) => Some(df.as_slice()),
                        _ => None,
                    };
                    let field_names = entry.ui_meta.struct_fields.as_slice();
                    Some((
                        Some((*node_id).to_owned()),
                        entry.name.clone(),
                        *can_edit,
                        fields
                            .iter()
                            .enumerate()
                            .map(|(i, v)| {
                                let d = def_fields
                                    .and_then(|df| df.get(i))
                                    .cloned()
                                    .unwrap_or_else(|| v.clone());
                                let fname = field_names.get(i).cloned();
                                (i, fname, v.clone(), d)
                            })
                            .collect::<Vec<_>>(),
                    ))
                } else {
                    None
                }
            }
        };
        let row_explicit_group = |row: &ParamRow<'_>| -> Option<String> {
            let meta = match row {
                ParamRow::Scene(p) => selected_detail
                    .as_ref()
                    .and_then(|d| d.param_ui_meta.get(&p.name))
                    .or_else(|| scene_ui_meta.get(&p.name)),
                ParamRow::Node { entry, .. } => Some(&entry.ui_meta),
            };
            meta.and_then(|m| m.group.as_deref())
                .map(str::trim)
                .filter(|g| !g.is_empty())
                .map(str::to_owned)
        };
        let mut display_items: Vec<DisplayItem<'_>> = Vec::with_capacity(rows.len() + 6);
        let mut queue = std::collections::VecDeque::from(rows);
        while let Some(first) = queue.pop_front() {
            if let Some(exp_group) = row_explicit_group(&first) {
                let key = format!("g:{}", exp_group.to_ascii_lowercase());
                let mut group_rows = vec![first];
                while queue
                    .front()
                    .and_then(row_explicit_group)
                    .is_some_and(|g| g.eq_ignore_ascii_case(&exp_group))
                {
                    group_rows.push(queue.pop_front().expect("checked front"));
                }
                let folded = !search_active && self.graph_ui.folded_param_groups.contains(&key);
                display_items.push(DisplayItem::GroupHeader {
                    key,
                    title: exp_group.to_ascii_uppercase(),
                    count: group_rows.len(),
                    folded,
                });
                if !folded {
                    for row in group_rows {
                        let display_name = row.name();
                        let expanded_children = collect_record_children(&row);
                        display_items.push(DisplayItem::Param { row, display_name });
                        if let Some((node_opt, parent_name, can_edit, children)) = expanded_children
                        {
                            for (field_idx, field_name, value, default) in children {
                                display_items.push(DisplayItem::RecordField {
                                    node_opt: node_opt.clone(),
                                    parent_name: parent_name.clone(),
                                    field_idx,
                                    field_name,
                                    value,
                                    default,
                                    can_edit,
                                });
                            }
                        }
                    }
                }
                continue;
            }
            if let Some((pfx, first_rest)) = split_param_prefix(first.name())
                && queue.front().is_some_and(|next| {
                    row_explicit_group(next).is_none()
                        && split_param_prefix(next.name())
                            .is_some_and(|(next_pfx, _)| next_pfx == pfx)
                })
            {
                let key = format!("p:{}", pfx.to_ascii_lowercase());
                let mut group_rows = vec![(first, first_rest)];
                while queue.front().is_some_and(|next| {
                    row_explicit_group(next).is_none()
                        && split_param_prefix(next.name())
                            .is_some_and(|(next_pfx, _)| next_pfx == pfx)
                }) {
                    let next = queue.pop_front().expect("checked front");
                    let rest = split_param_prefix(next.name())
                        .map(|(_, r)| r)
                        .unwrap_or_else(|| next.name());
                    group_rows.push((next, rest));
                }
                let folded = !search_active && self.graph_ui.folded_param_groups.contains(&key);
                display_items.push(DisplayItem::GroupHeader {
                    key,
                    title: pfx.to_ascii_uppercase(),
                    count: group_rows.len(),
                    folded,
                });
                if !folded {
                    for (row, display_name) in group_rows {
                        let expanded_children = collect_record_children(&row);
                        display_items.push(DisplayItem::Param { row, display_name });
                        if let Some((node_opt, parent_name, can_edit, children)) = expanded_children
                        {
                            for (field_idx, field_name, value, default) in children {
                                display_items.push(DisplayItem::RecordField {
                                    node_opt: node_opt.clone(),
                                    parent_name: parent_name.clone(),
                                    field_idx,
                                    field_name,
                                    value,
                                    default,
                                    can_edit,
                                });
                            }
                        }
                    }
                }
                continue;
            }
            let display_name = first.name();
            let expanded_children = collect_record_children(&first);
            display_items.push(DisplayItem::Param {
                row: first,
                display_name,
            });
            if let Some((node_opt, parent_name, can_edit, children)) = expanded_children {
                for (field_idx, field_name, value, default) in children {
                    display_items.push(DisplayItem::RecordField {
                        node_opt: node_opt.clone(),
                        parent_name: parent_name.clone(),
                        field_idx,
                        field_name,
                        value,
                        default,
                        can_edit,
                    });
                }
            }
        }

        let total = display_items.len();
        self.layout.param_total_count = total;

        // Reserve space at the bottom for compact node wiring / draft params when inspecting a node.
        let mut info_lines: Vec<(String, u32)> = Vec::new();
        if let Some(ref detail) = selected_detail {
            if detail.node_params.is_empty() && !detail.literal_params.is_empty() {
                let joined: Vec<String> = detail
                    .literal_params
                    .iter()
                    .take(4)
                    .map(|(k, v)| format!("{k}={v}"))
                    .collect();
                info_lines.push((format!("law: {}", joined.join("  ")), pal.text));
            }
            if !detail.inputs.is_empty() {
                let joined: Vec<String> = detail
                    .inputs
                    .iter()
                    .take(4)
                    .map(|(port, src, is_st)| {
                        let arrow = if *is_st { "<~" } else { "<-" };
                        format!("{port} {arrow} {src}")
                    })
                    .collect();
                info_lines.push((
                    format!("in: {}", joined.join(", ")),
                    if detail.is_state_holder {
                        pal.accent
                    } else {
                        pal.secondary
                    },
                ));
            }
            if !detail.outputs.is_empty() {
                info_lines.push((format!("out: {}", detail.outputs.join(", ")), pal.ok));
            }
            if !detail.child_nodes.is_empty() {
                let preview: Vec<&str> = detail
                    .child_nodes
                    .iter()
                    .take(5)
                    .map(String::as_str)
                    .collect();
                let more = if detail.child_nodes.len() > 5 {
                    format!(" +{}", detail.child_nodes.len() - 5)
                } else {
                    String::new()
                };
                info_lines.push((format!("nodes: {}{more}", preview.join(", ")), pal.muted));
            }
        }
        let info_h = if info_lines.is_empty() {
            0
        } else {
            (info_lines.len().min(3) as u32 * 10 + 4) * s
        };

        if total == 0 {
            self.layout.visible_param_rows = 1;
            let mut y = list_y;
            if selected_detail.is_none() {
                hud::draw_text_argb(
                    panel,
                    "no scene params · click a node to inspect",
                    pane_x,
                    y + 2 * s,
                    s,
                    max_cols,
                    pal.muted,
                );
            } else if info_lines.is_empty() {
                hud::draw_text_argb(
                    panel,
                    "no bound params on this node",
                    pane_x,
                    y + 2 * s,
                    s,
                    max_cols,
                    pal.muted,
                );
            } else {
                for (line, col) in &info_lines {
                    if y + 10 * s > pane_bottom {
                        break;
                    }
                    hud::draw_text_argb(panel, line, pane_x, y + s, s, max_cols, *col);
                    y += 10 * s;
                }
            }
            return;
        }

        let list_h = pane_bottom.saturating_sub(list_y + info_h + 2 * s);
        let has_sb_guess = total * (19 * s) as usize > list_h as usize;
        let card_w_est = if has_sb_guess {
            pane_w.saturating_sub(7 * s)
        } else {
            pane_w
        };
        let single_line = card_w_est >= 176 * s;
        let row_h = if single_line { 19 * s } else { 25 * s };
        let visible = (list_h / row_h).max(1) as usize;
        self.layout.visible_param_rows = visible;
        let start = self
            .graph_ui
            .param_scroll
            .min(total.saturating_sub(visible));
        let end = (start + visible).min(total);
        let has_sb = total > visible;
        let card_w = if has_sb {
            pane_w.saturating_sub(7 * s)
        } else {
            pane_w
        };
        if has_sb {
            self.draw_scrollbar(
                panel,
                ox,
                oy,
                pane_x + pane_w.saturating_sub(4 * s),
                list_y,
                list_h,
                total,
                visible,
                start,
                false,
                ScrollKind::Params,
                s,
            );
        }

        let has_promote_gutter = selected_detail.as_ref().is_some_and(|d| {
            d.kind == GraphNodeKind::Node && !d.id.contains('.') && !d.node_params.is_empty()
        });
        let gutter_w = if has_promote_gutter { 24 * s } else { 13 * s };

        let now = clock_now();
        let mut y = list_y;
        for item in &display_items[start..end] {
            match item {
                DisplayItem::GroupHeader {
                    key,
                    title,
                    count,
                    folded,
                } => {
                    let hdr_rect = Rect {
                        x: ox + pane_x,
                        y: oy + y,
                        w: card_w,
                        h: row_h.saturating_sub(s),
                    };
                    let hdr_hov = self
                        .hover_pos
                        .is_some_and(|(hx, hy)| hdr_rect.contains(hx, hy));
                    if hdr_hov {
                        blend_rect_argb(
                            panel,
                            pane_x,
                            y + s,
                            card_w,
                            row_h.saturating_sub(2 * s),
                            crate::theme::scale_alpha_f32(
                                pal.row_hover_bg,
                                self.mist_alpha(0.18, 0.42),
                            ),
                        );
                    }
                    let hdr_y = y + row_h.saturating_sub(11 * s);
                    let tri_cx = pane_x + 6 * s;
                    let tri_cy = hdr_y + 3 * s;
                    let tri_col = if hdr_hov {
                        pal.ivory
                    } else if *folded {
                        pal.accent
                    } else {
                        crate::theme::scale_alpha(pal.accent, 3, 4)
                    };
                    draw_micro_triangle(
                        panel,
                        tri_cx,
                        tri_cy,
                        2 * s,
                        if *folded {
                            CollapsedEdgeSide::Left
                        } else {
                            CollapsedEdgeSide::Top
                        },
                        tri_col,
                    );
                    let gx = pane_x + 12 * s;
                    let title_w = (title.len() as u32) * char_w;
                    let cnt_txt = format!(" {count}");
                    let cnt_w = (cnt_txt.len() as u32) * char_w;
                    let max_hdr = card_w.saturating_sub(18 * s);
                    if title_w < max_hdr {
                        hud::draw_text_argb(
                            panel,
                            title,
                            gx,
                            hdr_y,
                            s,
                            title.len(),
                            if hdr_hov {
                                pal.ivory
                            } else {
                                crate::theme::scale_alpha(pal.accent, 4, 5)
                            },
                        );
                        let after_title = gx + title_w;
                        let line_start = if title_w + cnt_w + 8 * s < max_hdr {
                            hud::draw_text_argb(
                                panel,
                                &cnt_txt,
                                after_title,
                                hdr_y,
                                s,
                                cnt_txt.len(),
                                crate::theme::scale_alpha(pal.muted, 2, 3),
                            );
                            after_title + cnt_w + 5 * s
                        } else {
                            after_title + 5 * s
                        };
                        let line_end = pane_x + card_w.saturating_sub(4 * s);
                        if line_end > line_start + 8 * s {
                            draw_tapered_h(
                                panel,
                                line_start,
                                hdr_y + 3 * s,
                                line_end - line_start,
                                s,
                                if hdr_hov {
                                    crate::theme::scale_alpha(pal.accent, 2, 4)
                                } else {
                                    crate::theme::scale_alpha(pal.accent, 1, 4)
                                },
                            );
                        }
                    }
                    self.layout
                        .hits
                        .push((hdr_rect, HitTarget::ToggleParamGroup(key.clone())));
                    y += row_h;
                    continue;
                }
                DisplayItem::Param { row, display_name } => {
                    let (
                        node_opt,
                        name,
                        ty_str,
                        default_val,
                        val_owned,
                        is_overridden,
                        is_ai_flash,
                        can_edit,
                        ui_meta_opt,
                    ) = match row {
                        ParamRow::Scene(param) => {
                            let val = overrides.get(&param.name).unwrap_or(&param.default).clone();
                            let is_ov = value_differs_from_default(&val, &param.default);
                            let is_ai = now.is_some_and(|now| {
                                self.graph_ui
                                    .param_ai_touch
                                    .get(&param.name)
                                    .is_some_and(|at| now.since(*at) < AI_TOUCH_FLASH)
                            });
                            let meta = selected_detail
                                .as_ref()
                                .and_then(|d| d.param_ui_meta.get(&param.name))
                                .or_else(|| scene_ui_meta.get(&param.name));
                            (
                                None,
                                param.name.as_str(),
                                param.ty.as_str(),
                                &param.default,
                                val,
                                is_ov,
                                is_ai,
                                true,
                                meta,
                            )
                        }
                        ParamRow::Node {
                            node_id,
                            entry,
                            can_edit,
                        } => {
                            let live_val = self
                                .graph_ui
                                .scrub
                                .as_ref()
                                .filter(|d| {
                                    d.node.as_deref() == Some(*node_id) && d.name == entry.name
                                })
                                .map(|d| d.current_value.clone())
                                .or_else(|| self.active_popover_node_preview(node_id, &entry.name))
                                .unwrap_or_else(|| entry.value.clone());
                            (
                                Some(*node_id),
                                entry.name.as_str(),
                                entry.ty.as_str(),
                                &entry.default,
                                live_val,
                                entry.is_overridden,
                                false,
                                *can_edit,
                                Some(&entry.ui_meta),
                            )
                        }
                    };
                    let val = &val_owned;
                    let empty_meta = entelechy_session::ParamUiMeta::default();
                    let ui_meta = ui_meta_opt.unwrap_or(&empty_meta);
                    let is_readonly = ui_meta.widget.as_deref().is_some_and(|w| {
                        w.eq_ignore_ascii_case("readonly")
                            || w.eq_ignore_ascii_case("meter")
                            || w.eq_ignore_ascii_case("gauge")
                    });
                    let can_edit = can_edit && !is_readonly;

                    let row_body_h = row_h.saturating_sub(s);
                    let row_rect = Rect {
                        x: ox + pane_x,
                        y: oy + y,
                        w: card_w,
                        h: row_body_h,
                    };
                    let is_editing = self.graph_ui.param_edit.as_ref().is_some_and(|e| {
                        e.node.as_deref() == node_opt && e.name == name && e.record_field.is_none()
                    });
                    let is_scrubbing = self.graph_ui.scrub.as_ref().is_some_and(|d| {
                        d.node.as_deref() == node_opt && d.name == name && d.record_field.is_none()
                    });
                    let row_hovered = self
                        .hover_pos
                        .is_some_and(|(hx, hy)| row_rect.contains(hx, hy));

                    // Seamless Swiss-grid row: zero outer card or zebra border at rest;
                    // soft translucent mist illuminates only on hover, active drag, or AI pulse.
                    if is_scrubbing || is_editing {
                        blend_rect_argb(
                            panel,
                            pane_x,
                            y,
                            card_w,
                            row_body_h,
                            crate::theme::scale_alpha_f32(
                                pal.row_sel_bg,
                                self.mist_alpha(0.28, 0.58),
                            ),
                        );
                    } else if is_ai_flash {
                        blend_rect_argb(
                            panel,
                            pane_x,
                            y,
                            card_w,
                            row_body_h,
                            crate::theme::scale_alpha_f32(pal.ok_bg, self.mist_alpha(0.22, 0.48)),
                        );
                    } else if row_hovered {
                        blend_rect_argb(
                            panel,
                            pane_x,
                            y,
                            card_w,
                            row_body_h,
                            crate::theme::scale_alpha_f32(
                                pal.row_hover_bg,
                                self.mist_alpha(0.16, 0.38),
                            ),
                        );
                    }

                    // Far-left semantic resonance filament (modified / AI / active hover).
                    if is_ai_flash {
                        draw_tapered_v(
                            panel,
                            pane_x,
                            y + s,
                            2 * s,
                            row_body_h.saturating_sub(2 * s),
                            pal.ok,
                        );
                    } else if is_overridden {
                        draw_tapered_v(
                            panel,
                            pane_x,
                            y + s,
                            2 * s,
                            row_body_h.saturating_sub(2 * s),
                            pal.accent,
                        );
                    } else if is_scrubbing || is_editing || row_hovered {
                        draw_tapered_v(
                            panel,
                            pane_x,
                            y + 2 * s,
                            s,
                            row_body_h.saturating_sub(4 * s),
                            crate::theme::scale_alpha(pal.accent, 2, 3),
                        );
                    } else if node_opt.is_some() {
                        draw_tapered_v(
                            panel,
                            pane_x,
                            y + 3 * s,
                            s,
                            row_body_h.saturating_sub(6 * s),
                            crate::theme::scale_alpha(pal.muted, 1, 4),
                        );
                    }

                    // Fixed right-hand action gutter so every numeric value column aligns cleanly.
                    let icon_h = 11 * s;
                    let icon_y = if single_line {
                        y + row_body_h.saturating_sub(icon_h) / 2
                    } else {
                        y + s
                    };
                    let mut action_right = pane_x + card_w - s;
                    if let Some(nid) = node_opt {
                        if can_edit {
                            let pw = 11 * s;
                            let px = action_right.saturating_sub(pw);
                            self.draw_icon_button(
                                panel,
                                ox,
                                oy,
                                px,
                                icon_y,
                                pw,
                                icon_h,
                                StudioIcon::Promote,
                                s,
                                false,
                                HitTarget::NodeParamPromote {
                                    node: nid.to_owned(),
                                    name: name.to_owned(),
                                    ty: ty_str.to_owned(),
                                },
                            );
                            action_right = px.saturating_sub(2 * s);
                            if is_overridden {
                                let rw = 11 * s;
                                let rx = action_right.saturating_sub(rw);
                                self.draw_icon_button(
                                    panel,
                                    ox,
                                    oy,
                                    rx,
                                    icon_y,
                                    rw,
                                    icon_h,
                                    StudioIcon::Reset,
                                    s,
                                    false,
                                    HitTarget::NodeParamReset {
                                        node: nid.to_owned(),
                                        name: name.to_owned(),
                                    },
                                );
                            }
                        }
                    } else if is_overridden && can_edit {
                        let rw = 11 * s;
                        let rx = action_right.saturating_sub(rw);
                        self.draw_icon_button(
                            panel,
                            ox,
                            oy,
                            rx,
                            icon_y,
                            rw,
                            icon_h,
                            StudioIcon::Reset,
                            s,
                            false,
                            HitTarget::ParamReset(name.to_owned()),
                        );
                    }

                    // Interactive left-hand visual badge for semantic params:
                    // color swatch, 2D XY pad glyph, or 3D direction normal orb.
                    let true_color_swatch = if super::super::tool_tab::is_color_param(name, ui_meta)
                    {
                        vec_color_swatch(val)
                    } else {
                        None
                    };
                    let xy_badge = if true_color_swatch.is_none()
                        && ui_meta.widget.as_deref().is_some_and(|w| {
                            w.eq_ignore_ascii_case("xy")
                                || w.eq_ignore_ascii_case("pad")
                                || w.eq_ignore_ascii_case("vec2")
                        }) {
                        value_to_xy(val)
                    } else {
                        None
                    };
                    let dir_badge = if true_color_swatch.is_none()
                        && xy_badge.is_none()
                        && ui_meta.widget.as_deref().is_some_and(|w| {
                            w.eq_ignore_ascii_case("dir")
                                || w.eq_ignore_ascii_case("normal")
                                || w.eq_ignore_ascii_case("sun")
                        }) {
                        value_to_dir3(val).map(|(d, _)| d)
                    } else {
                        None
                    };

                    let name_x = pane_x + 5 * s;
                    let name_ink = if is_ai_flash {
                        pal.ok
                    } else if is_overridden || is_scrubbing {
                        pal.accent
                    } else if row_hovered || is_editing {
                        pal.ivory
                    } else {
                        pal.text
                    };

                    let (ctrl_x, ctrl_y, ctrl_w, ctrl_h) = if single_line {
                        let avail_w = card_w.saturating_sub(5 * s + gutter_w);
                        let label_w = ((avail_w as f32) * 0.36).round().clamp(
                            (54 * s).min(avail_w / 2) as f32,
                            (124 * s).min((avail_w * 45) / 100) as f32,
                        ) as u32;
                        let label_y = y + row_body_h.saturating_sub(7 * s) / 2;
                        let label_hit = Rect {
                            x: ox + name_x,
                            y: oy + y,
                            w: label_w,
                            h: row_body_h,
                        };
                        let label_hov = self
                            .hover_pos
                            .is_some_and(|(hx, hy)| label_hit.contains(hx, hy));
                        let mut text_x = name_x;
                        let mut badge_pop_open = false;
                        if let Some(swatch_rgb) = true_color_swatch {
                            let sw = 12 * s;
                            let sy = y + row_body_h.saturating_sub(sw) / 2;
                            let sw_rect = Rect {
                                x: ox + text_x,
                                y: oy + sy,
                                w: sw,
                                h: sw,
                            };
                            let sw_open = self.is_color_popover_open_for(node_opt, name);
                            badge_pop_open = sw_open;
                            let sw_hov = sw_open || label_hov;
                            hud::fill_rect_argb(
                                panel,
                                text_x,
                                sy,
                                sw,
                                sw,
                                0xFF00_0000 | swatch_rgb,
                            );
                            hud::stroke_rect_argb(
                                panel,
                                text_x,
                                sy,
                                sw,
                                sw,
                                s,
                                if sw_open {
                                    pal.accent
                                } else if sw_hov {
                                    pal.ivory
                                } else {
                                    0x68FF_FFFF
                                },
                            );
                            if can_edit {
                                self.layout.hits.push((
                                    label_hit,
                                    HitTarget::ParamOpenColor {
                                        node: node_opt.map(str::to_owned),
                                        name: name.to_owned(),
                                        anchor: sw_rect,
                                    },
                                ));
                            }
                            text_x += sw + 4 * s;
                        } else if let Some((vx, vy)) = xy_badge {
                            let sw = 12 * s;
                            let sy = y + row_body_h.saturating_sub(sw) / 2;
                            let sw_rect = Rect {
                                x: ox + text_x,
                                y: oy + sy,
                                w: sw,
                                h: sw,
                            };
                            let open = self.is_xy_popover_open_for(node_opt, name);
                            badge_pop_open = open;
                            let hov = open || label_hov;
                            self.draw_xy_mini_badge(
                                panel, text_x, sy, sw, vx, vy, ui_meta, open, hov, s,
                            );
                            if can_edit {
                                self.layout.hits.push((
                                    label_hit,
                                    HitTarget::ParamOpenXyPad {
                                        node: node_opt.map(str::to_owned),
                                        name: name.to_owned(),
                                        anchor: sw_rect,
                                    },
                                ));
                            }
                            text_x += sw + 4 * s;
                        } else if let Some(dir) = dir_badge {
                            let sw = 12 * s;
                            let sy = y + row_body_h.saturating_sub(sw) / 2;
                            let sw_rect = Rect {
                                x: ox + text_x,
                                y: oy + sy,
                                w: sw,
                                h: sw,
                            };
                            let open = self.is_dir_popover_open_for(node_opt, name);
                            badge_pop_open = open;
                            let hov = open || label_hov;
                            self.draw_dir_mini_badge(panel, text_x, sy, sw, dir, open, hov, s);
                            if can_edit {
                                self.layout.hits.push((
                                    label_hit,
                                    HitTarget::ParamOpenDirSphere {
                                        node: node_opt.map(str::to_owned),
                                        name: name.to_owned(),
                                        anchor: sw_rect,
                                    },
                                ));
                            }
                            text_x += sw + 4 * s;
                        }
                        let lbl_cols =
                            ((name_x + label_w).saturating_sub(text_x) / char_w).max(3) as usize;
                        let effective_name_ink = if badge_pop_open {
                            pal.accent
                        } else if label_hov
                            && can_edit
                            && (true_color_swatch.is_some()
                                || xy_badge.is_some()
                                || dir_badge.is_some())
                        {
                            pal.ivory
                        } else {
                            name_ink
                        };
                        hud::draw_text_argb(
                            panel,
                            display_name,
                            text_x,
                            label_y,
                            s,
                            lbl_cols,
                            effective_name_ink,
                        );
                        let cx = name_x + label_w + 5 * s;
                        let cw = (pane_x + card_w)
                            .saturating_sub(gutter_w + 2 * s + cx)
                            .max(36 * s);
                        let ch = 14 * s;
                        let cy = y + row_body_h.saturating_sub(ch) / 2;
                        (cx, cy, cw, ch)
                    } else {
                        let line1_y = y + 2 * s;
                        let right_lim = (pane_x + card_w).saturating_sub(gutter_w + 2 * s);
                        let label_hit = Rect {
                            x: ox + name_x,
                            y: oy + y,
                            w: right_lim.saturating_sub(name_x),
                            h: 10 * s,
                        };
                        let label_hov = self
                            .hover_pos
                            .is_some_and(|(hx, hy)| label_hit.contains(hx, hy));
                        let mut text_x = name_x;
                        let mut badge_pop_open = false;
                        if let Some(swatch_rgb) = true_color_swatch {
                            let sw = 10 * s;
                            let sh = 8 * s;
                            let sw_rect = Rect {
                                x: ox + text_x,
                                y: oy + line1_y,
                                w: sw,
                                h: sh,
                            };
                            let sw_open = self.is_color_popover_open_for(node_opt, name);
                            badge_pop_open = sw_open;
                            let sw_hov = sw_open || label_hov;
                            hud::fill_rect_argb(
                                panel,
                                text_x,
                                line1_y,
                                sw,
                                sh,
                                0xFF00_0000 | swatch_rgb,
                            );
                            hud::stroke_rect_argb(
                                panel,
                                text_x,
                                line1_y,
                                sw,
                                sh,
                                s,
                                if sw_open {
                                    pal.accent
                                } else if sw_hov {
                                    pal.ivory
                                } else {
                                    0x68FF_FFFF
                                },
                            );
                            if can_edit {
                                self.layout.hits.push((
                                    label_hit,
                                    HitTarget::ParamOpenColor {
                                        node: node_opt.map(str::to_owned),
                                        name: name.to_owned(),
                                        anchor: sw_rect,
                                    },
                                ));
                            }
                            text_x += sw + 4 * s;
                        } else if let Some((vx, vy)) = xy_badge {
                            let sw = 9 * s;
                            let sw_rect = Rect {
                                x: ox + text_x,
                                y: oy + line1_y,
                                w: sw,
                                h: sw,
                            };
                            let open = self.is_xy_popover_open_for(node_opt, name);
                            badge_pop_open = open;
                            let hov = open || label_hov;
                            self.draw_xy_mini_badge(
                                panel, text_x, line1_y, sw, vx, vy, ui_meta, open, hov, s,
                            );
                            if can_edit {
                                self.layout.hits.push((
                                    label_hit,
                                    HitTarget::ParamOpenXyPad {
                                        node: node_opt.map(str::to_owned),
                                        name: name.to_owned(),
                                        anchor: sw_rect,
                                    },
                                ));
                            }
                            text_x += sw + 4 * s;
                        } else if let Some(dir) = dir_badge {
                            let sw = 9 * s;
                            let sw_rect = Rect {
                                x: ox + text_x,
                                y: oy + line1_y,
                                w: sw,
                                h: sw,
                            };
                            let open = self.is_dir_popover_open_for(node_opt, name);
                            badge_pop_open = open;
                            let hov = open || label_hov;
                            self.draw_dir_mini_badge(panel, text_x, line1_y, sw, dir, open, hov, s);
                            if can_edit {
                                self.layout.hits.push((
                                    label_hit,
                                    HitTarget::ParamOpenDirSphere {
                                        node: node_opt.map(str::to_owned),
                                        name: name.to_owned(),
                                        anchor: sw_rect,
                                    },
                                ));
                            }
                            text_x += sw + 4 * s;
                        }
                        let lbl_cols = (right_lim.saturating_sub(text_x) / char_w).max(3) as usize;
                        hud::draw_text_argb(
                            panel,
                            display_name,
                            text_x,
                            line1_y,
                            s,
                            lbl_cols,
                            if badge_pop_open { pal.accent } else { name_ink },
                        );
                        (name_x, y + 11 * s, card_w.saturating_sub(7 * s), 12 * s)
                    };

                    if let Some(edit) = &self.graph_ui.param_edit
                        && edit.node.as_deref() == node_opt
                        && edit.name == name
                        && edit.record_field.is_none()
                    {
                        let edit_rect = Rect {
                            x: ox + ctrl_x,
                            y: oy + ctrl_y,
                            w: ctrl_w,
                            h: ctrl_h,
                        };
                        blend_rect_argb(
                            panel,
                            ctrl_x,
                            ctrl_y,
                            ctrl_w,
                            ctrl_h,
                            crate::theme::scale_alpha_f32(
                                pal.input_bg,
                                self.mist_alpha(0.50, 0.88),
                            ),
                        );
                        draw_tapered_h(
                            panel,
                            ctrl_x,
                            ctrl_y + ctrl_h.saturating_sub(s),
                            ctrl_w,
                            s,
                            pal.accent,
                        );
                        let label_prefix = edit
                            .component
                            .map(|c| format!("{}: ", component_label(c)))
                            .unwrap_or_default();
                        let shown = format!("{label_prefix}{}", edit.input);
                        let cols = (ctrl_w.saturating_sub(8 * s) / char_w).max(4) as usize;
                        let ty = ctrl_y + ctrl_h.saturating_sub(7 * s) / 2;
                        hud::draw_text_argb(panel, &shown, ctrl_x + 4 * s, ty, s, cols, pal.ivory);
                        let caret_col = (label_prefix.len() + edit.cursor).min(cols);
                        let caret_x = ctrl_x + 4 * s + caret_col as u32 * char_w;
                        if caret_x + 2 * s < ctrl_x + ctrl_w {
                            hud::fill_rect_argb(
                                panel,
                                caret_x,
                                ctrl_y + 2 * s,
                                2 * s,
                                ctrl_h.saturating_sub(4 * s).max(7 * s),
                                pal.accent,
                            );
                        }
                        self.layout.hits.push((edit_rect, HitTarget::ParamEditBox));
                    } else {
                        match val {
                            Value::Bool(b) => {
                                let pill_w = 54 * s;
                                let rect = Rect {
                                    x: ox + ctrl_x,
                                    y: oy + ctrl_y,
                                    w: pill_w.min(ctrl_w),
                                    h: ctrl_h,
                                };
                                let hovered =
                                    self.hover_pos.is_some_and(|(hx, hy)| rect.contains(hx, hy));
                                let sw_w = 20 * s;
                                let sw_h = 10 * s;
                                let sw_y = ctrl_y + ctrl_h.saturating_sub(sw_h) / 2;
                                let track_col = if *b {
                                    crate::theme::scale_alpha(
                                        pal.ok,
                                        if hovered { 2 } else { 1 },
                                        3,
                                    )
                                } else {
                                    crate::theme::scale_alpha_f32(
                                        pal.track_bg,
                                        self.mist_alpha(
                                            if hovered { 0.34 } else { 0.20 },
                                            if hovered { 0.66 } else { 0.50 },
                                        ),
                                    )
                                };
                                blend_rect_argb(panel, ctrl_x, sw_y, sw_w, sw_h, track_col);
                                draw_tapered_h(
                                    panel,
                                    ctrl_x,
                                    sw_y + sw_h.saturating_sub(s),
                                    sw_w,
                                    s,
                                    if *b {
                                        crate::theme::scale_alpha(pal.ok, 3, 4)
                                    } else if hovered {
                                        crate::theme::scale_alpha(pal.accent, 1, 2)
                                    } else {
                                        0x26FF_FFFF
                                    },
                                );
                                let knob = 6 * s;
                                let kx = if *b {
                                    ctrl_x + sw_w.saturating_sub(knob + 2 * s)
                                } else {
                                    ctrl_x + 2 * s
                                };
                                let knob_col = if *b {
                                    pal.ok
                                } else if hovered {
                                    pal.ivory
                                } else {
                                    pal.muted
                                };
                                blend_rect_argb(panel, kx, sw_y + 2 * s, knob, knob, knob_col);

                                let ink = if *b {
                                    pal.ok
                                } else if hovered {
                                    pal.ivory
                                } else {
                                    pal.muted
                                };
                                let lbl = if *b { "true" } else { "false" };
                                let ty = ctrl_y + ctrl_h.saturating_sub(7 * s) / 2;
                                hud::draw_text_argb(
                                    panel,
                                    lbl,
                                    ctrl_x + sw_w + 5 * s,
                                    ty,
                                    s,
                                    5,
                                    ink,
                                );
                                if can_edit {
                                    let target = match node_opt {
                                        Some(nid) => HitTarget::NodeParamToggleBool {
                                            node: nid.to_owned(),
                                            name: name.to_owned(),
                                        },
                                        None => HitTarget::ParamToggleBool(name.to_owned()),
                                    };
                                    self.layout.hits.push((rect, target));
                                }
                            }
                            Value::Float(f) => {
                                let (txt, ratio, dial_rad) = format_float_semantic(
                                    f64::from(*f),
                                    false,
                                    default_val,
                                    ui_meta_opt,
                                );
                                self.render_float_capsule(
                                    panel,
                                    ox,
                                    oy,
                                    ctrl_x,
                                    ctrl_y,
                                    ctrl_w,
                                    ctrl_h,
                                    node_opt,
                                    name,
                                    None,
                                    txt,
                                    ratio,
                                    dial_rad,
                                    is_ai_flash,
                                    is_overridden,
                                    row_hovered,
                                    can_edit,
                                    s,
                                );
                            }
                            Value::Double(d) => {
                                let (txt, ratio, dial_rad) =
                                    format_float_semantic(*d, true, default_val, ui_meta_opt);
                                self.render_float_capsule(
                                    panel,
                                    ox,
                                    oy,
                                    ctrl_x,
                                    ctrl_y,
                                    ctrl_w,
                                    ctrl_h,
                                    node_opt,
                                    name,
                                    None,
                                    txt,
                                    ratio,
                                    dial_rad,
                                    is_ai_flash,
                                    is_overridden,
                                    row_hovered,
                                    can_edit,
                                    s,
                                );
                            }
                            Value::Int(i) => {
                                self.render_discrete_int_control(
                                    panel,
                                    ox,
                                    oy,
                                    ctrl_x,
                                    ctrl_y,
                                    ctrl_w,
                                    ctrl_h,
                                    node_opt,
                                    name,
                                    display_name,
                                    i64::from(*i),
                                    ui_meta,
                                    is_ai_flash,
                                    is_overridden,
                                    row_hovered,
                                    can_edit,
                                    s,
                                );
                            }
                            Value::Long(l) => {
                                self.render_discrete_int_control(
                                    panel,
                                    ox,
                                    oy,
                                    ctrl_x,
                                    ctrl_y,
                                    ctrl_w,
                                    ctrl_h,
                                    node_opt,
                                    name,
                                    display_name,
                                    *l,
                                    ui_meta,
                                    is_ai_flash,
                                    is_overridden,
                                    row_hovered,
                                    can_edit,
                                    s,
                                );
                            }
                            Value::Vec2(v) => {
                                self.render_vec_chips(
                                    panel,
                                    ox,
                                    oy,
                                    ctrl_x,
                                    ctrl_y,
                                    ctrl_w,
                                    ctrl_h,
                                    node_opt,
                                    name,
                                    &v.iter().map(|x| format_float(*x)).collect::<Vec<_>>(),
                                    is_ai_flash,
                                    can_edit,
                                    s,
                                );
                            }
                            Value::Vec3(v) => {
                                self.render_vec_chips(
                                    panel,
                                    ox,
                                    oy,
                                    ctrl_x,
                                    ctrl_y,
                                    ctrl_w,
                                    ctrl_h,
                                    node_opt,
                                    name,
                                    &v.iter().map(|x| format_float(*x)).collect::<Vec<_>>(),
                                    is_ai_flash,
                                    can_edit,
                                    s,
                                );
                            }
                            Value::Vec4(v) => {
                                self.render_vec_chips(
                                    panel,
                                    ox,
                                    oy,
                                    ctrl_x,
                                    ctrl_y,
                                    ctrl_w,
                                    ctrl_h,
                                    node_opt,
                                    name,
                                    &v.iter().map(|x| format_float(*x)).collect::<Vec<_>>(),
                                    is_ai_flash,
                                    can_edit,
                                    s,
                                );
                            }
                            Value::DVec2(v) => {
                                self.render_vec_chips(
                                    panel,
                                    ox,
                                    oy,
                                    ctrl_x,
                                    ctrl_y,
                                    ctrl_w,
                                    ctrl_h,
                                    node_opt,
                                    name,
                                    &v.iter().map(|x| format_f64(*x)).collect::<Vec<_>>(),
                                    is_ai_flash,
                                    can_edit,
                                    s,
                                );
                            }
                            Value::DVec3(v) => {
                                self.render_vec_chips(
                                    panel,
                                    ox,
                                    oy,
                                    ctrl_x,
                                    ctrl_y,
                                    ctrl_w,
                                    ctrl_h,
                                    node_opt,
                                    name,
                                    &v.iter().map(|x| format_f64(*x)).collect::<Vec<_>>(),
                                    is_ai_flash,
                                    can_edit,
                                    s,
                                );
                            }
                            Value::DVec4(v) => {
                                self.render_vec_chips(
                                    panel,
                                    ox,
                                    oy,
                                    ctrl_x,
                                    ctrl_y,
                                    ctrl_w,
                                    ctrl_h,
                                    node_opt,
                                    name,
                                    &v.iter().map(|x| format_f64(*x)).collect::<Vec<_>>(),
                                    is_ai_flash,
                                    can_edit,
                                    s,
                                );
                            }
                            Value::IVec2(v) => {
                                self.render_vec_chips(
                                    panel,
                                    ox,
                                    oy,
                                    ctrl_x,
                                    ctrl_y,
                                    ctrl_w,
                                    ctrl_h,
                                    node_opt,
                                    name,
                                    &v.iter().map(|x| x.to_string()).collect::<Vec<_>>(),
                                    is_ai_flash,
                                    can_edit,
                                    s,
                                );
                            }
                            Value::IVec3(v) => {
                                self.render_vec_chips(
                                    panel,
                                    ox,
                                    oy,
                                    ctrl_x,
                                    ctrl_y,
                                    ctrl_w,
                                    ctrl_h,
                                    node_opt,
                                    name,
                                    &v.iter().map(|x| x.to_string()).collect::<Vec<_>>(),
                                    is_ai_flash,
                                    can_edit,
                                    s,
                                );
                            }
                            Value::IVec4(v) => {
                                self.render_vec_chips(
                                    panel,
                                    ox,
                                    oy,
                                    ctrl_x,
                                    ctrl_y,
                                    ctrl_w,
                                    ctrl_h,
                                    node_opt,
                                    name,
                                    &v.iter().map(|x| x.to_string()).collect::<Vec<_>>(),
                                    is_ai_flash,
                                    can_edit,
                                    s,
                                );
                            }
                            Value::LVec2(v) => {
                                self.render_vec_chips(
                                    panel,
                                    ox,
                                    oy,
                                    ctrl_x,
                                    ctrl_y,
                                    ctrl_w,
                                    ctrl_h,
                                    node_opt,
                                    name,
                                    &v.iter().map(|x| x.to_string()).collect::<Vec<_>>(),
                                    is_ai_flash,
                                    can_edit,
                                    s,
                                );
                            }
                            Value::LVec3(v) => {
                                self.render_vec_chips(
                                    panel,
                                    ox,
                                    oy,
                                    ctrl_x,
                                    ctrl_y,
                                    ctrl_w,
                                    ctrl_h,
                                    node_opt,
                                    name,
                                    &v.iter().map(|x| x.to_string()).collect::<Vec<_>>(),
                                    is_ai_flash,
                                    can_edit,
                                    s,
                                );
                            }
                            Value::Mat2(_)
                            | Value::Mat3(_)
                            | Value::Mat4(_)
                            | Value::DMat2(_)
                            | Value::DMat3(_)
                            | Value::DMat4(_) => {
                                let summary =
                                    matrix_summary(val).unwrap_or_else(|| format!("{val}"));
                                self.render_matrix_capsule(
                                    panel,
                                    ox,
                                    oy,
                                    ctrl_x,
                                    ctrl_y,
                                    ctrl_w,
                                    ctrl_h,
                                    node_opt,
                                    name,
                                    &summary,
                                    is_ai_flash,
                                    is_overridden,
                                    row_hovered,
                                    can_edit,
                                    s,
                                );
                            }
                            Value::Record(fields) => {
                                let rec_key = match node_opt {
                                    Some(nid) => format!("rec:node:{nid}:{name}"),
                                    None => format!("rec:scene:{name}"),
                                };
                                self.render_record_capsule(
                                    panel,
                                    ox,
                                    oy,
                                    ctrl_x,
                                    ctrl_y,
                                    ctrl_w,
                                    ctrl_h,
                                    &rec_key,
                                    ui_meta.struct_name.as_deref(),
                                    fields.len(),
                                    is_ai_flash,
                                    is_overridden,
                                    row_hovered,
                                    s,
                                );
                            }
                        }
                    }
                    y += row_h;
                }
                DisplayItem::RecordField {
                    node_opt,
                    parent_name,
                    field_idx,
                    field_name,
                    value,
                    default,
                    can_edit,
                } => {
                    self.render_record_field_row(
                        panel,
                        ox,
                        oy,
                        pane_x,
                        y,
                        card_w,
                        row_h,
                        gutter_w,
                        single_line,
                        node_opt.as_deref(),
                        parent_name.as_str(),
                        *field_idx,
                        field_name.as_deref(),
                        value,
                        default,
                        *can_edit,
                        s,
                    );
                    y += row_h;
                }
            }
        }

        // Compact node law / wiring summary lines below the bound param sliders.
        if !info_lines.is_empty() {
            let mut iy = pane_bottom.saturating_sub(info_h);
            for (line, col) in info_lines.iter().take(3) {
                if iy + 9 * s > pane_bottom {
                    break;
                }
                hud::draw_text_argb(panel, line, pane_x, iy + s, s, max_cols, *col);
                iy += 10 * s;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn render_kernel_pane_body(
        &mut self,
        panel: &mut hud::Panel,
        session: &Session,
        info: &InspectorFrameInfo,
        selected_detail: Option<&crate::graph_canvas::GraphNodeDetail>,
        ox: u32,
        oy: u32,
        pane_x: u32,
        list_y: u32,
        pane_w: u32,
        pane_bottom: u32,
        mode_h: u32,
        mode_strip_end: u32,
        mode_strip_right: u32,
        max_cols: usize,
        s: u32,
    ) {
        let pal = self.theme.palette();
        let (cell_w, _) = hud::glyph_cell();
        let active_u = self.sync_capsule_universe(session, info);
        let kview = self.ensure_kernel_view(session, selected_detail);
        self.layout.param_total_count = 0;
        self.layout.visible_param_rows = 0;

        // If node selection changed away from the inline edit target (e.g. via
        // programmatic selection or search), stash any dirty draft cleanly and
        // present the newly selected node in read-only view.
        let sel_id = selected_detail.map(|d| d.id.as_str());
        if self.graph_ui.kernel_editing && self.graph_ui.kernel_edit_target.as_deref() != sel_id {
            let _ = self.stash_graph_kernel_edit();
        }

        let btn_y = list_y;
        let mut body_top = list_y + mode_h + 5 * s;

        // ---- Live Inline Shared CodeEditor Mode (Option C) ----
        if self.graph_ui.kernel_editing
            && let Some(ed_rel) = self.capsule_ui.editor.as_ref().map(|e| e.relative.clone())
        {
            let live_entry = self.lookup_capsule_entry_content(session, &ed_rel, &active_u);
            if let Some((live_content, live_hash, _, editable)) = live_entry
                && editable
            {
                let query_lower = if self.search.open && !self.search.query.trim().is_empty() {
                    self.search.query.trim().to_lowercase()
                } else {
                    String::new()
                };

                // O(1) cached active kernel / scene-declaration focus range for the gutter beam.
                let target_sig = kview
                    .kernel_id
                    .as_deref()
                    .map(super::super::code_view::fnv_str)
                    .or_else(|| {
                        selected_detail
                            .map(|d| super::super::code_view::fnv_str(&d.id) ^ 0x5A5A_u64)
                    })
                    .unwrap_or(0);
                let focus_range = if target_sig == 0 {
                    None
                } else {
                    let cur_rev = self
                        .capsule_ui
                        .editor
                        .as_ref()
                        .map_or(0, |ed| ed.edit_rev());
                    if let Some((cached_rev, cached_sig, cached_range)) =
                        self.graph_ui.kernel_focus_cache
                        && cached_rev == cur_rev
                        && cached_sig == target_sig
                    {
                        cached_range
                    } else {
                        let computed = self.capsule_ui.editor.as_ref().and_then(|ed| {
                            kview
                                .kernel_id
                                .as_deref()
                                .and_then(|kid| super::find_kernel_line_range(&ed.lines, kid))
                                .or_else(|| {
                                    selected_detail.and_then(|d| {
                                        super::find_scene_decl_line_range(&ed.lines, d.kind, &d.id)
                                    })
                                })
                        });
                        self.graph_ui.kernel_focus_cache = Some((cur_rev, target_sig, computed));
                        computed
                    }
                };

                let status_y = body_top;
                let editor_y = body_top + 11 * s;
                let editor_h = pane_bottom.saturating_sub(editor_y);
                let (
                    dirty,
                    changed_n,
                    removed_n,
                    total_lines,
                    visible_rows,
                    scroll_y,
                    cursor_l,
                    cursor_c,
                    sel_tag,
                    has_err,
                    metrics,
                    search_total,
                    search_cur,
                ) = {
                    let ed = self.capsule_ui.editor.as_mut().expect("checked");
                    let _ = ed.sync_external(&live_content, live_hash);
                    let (s_total, s_cur) = ed.render(
                        panel,
                        ox,
                        oy,
                        pane_x,
                        editor_y,
                        pane_w,
                        editor_h,
                        s,
                        pal,
                        &query_lower,
                        self.search.match_idx,
                        focus_range,
                    );
                    let (c, r) = ed.diff_counts();
                    let vis = ed
                        .view_metrics
                        .map(|m| m.visible_rows)
                        .unwrap_or_else(|| (editor_h / (10 * s)).max(1) as usize);
                    (
                        ed.is_dirty(),
                        c,
                        r,
                        ed.lines.len(),
                        vis,
                        ed.scroll_y,
                        ed.cursor_line + 1,
                        ed.cursor_col + 1,
                        ed.selection_summary(),
                        ed.error_line.is_some(),
                        ed.view_metrics,
                        s_total,
                        s_cur,
                    )
                };
                if !query_lower.is_empty() {
                    self.layout.search_total = search_total;
                    self.layout.search_current = search_cur;
                }
                self.layout.graph_kernel_total = total_lines;
                self.layout.graph_kernel_visible = visible_rows;
                if let Some(vm) = metrics {
                    if total_lines > visible_rows {
                        self.draw_scrollbar(
                            panel,
                            ox,
                            oy,
                            vm.scrollbar_x,
                            vm.scrollbar_y,
                            vm.scrollbar_h,
                            total_lines,
                            visible_rows,
                            scroll_y,
                            false,
                            ScrollKind::GraphKernel,
                            s,
                        );
                    }
                    if has_err && let Some(rrect) = vm.ribbon_rect {
                        self.layout
                            .hits
                            .push((rrect, HitTarget::CapsuleEditorDiagnostic));
                    }
                }
                self.layout.hits.push((
                    Rect {
                        x: ox + pane_x,
                        y: oy + editor_y,
                        w: pane_w,
                        h: editor_h,
                    },
                    HitTarget::CapsuleEditorArea,
                ));

                // Compact live status strip above the code buffer.
                if status_y + 9 * s < pane_bottom {
                    super::super::icons::draw_icon(
                        panel,
                        pane_x,
                        status_y + s,
                        s,
                        pal.accent,
                        StudioIcon::ToolBrush,
                    );
                    let diff_tag = if dirty {
                        if removed_n > 0 {
                            format!(" · ~{changed_n} -{removed_n}")
                        } else {
                            format!(" · ~{changed_n}")
                        }
                    } else {
                        String::new()
                    };
                    let sel_str = sel_tag
                        .as_deref()
                        .map(|t| format!(" ({t})"))
                        .unwrap_or_default();
                    let line =
                        format!("edit {ed_rel} · L{cursor_l}:C{cursor_c}{sel_str}{diff_tag}");
                    hud::draw_text_argb(
                        panel,
                        &line,
                        pane_x + 10 * s,
                        status_y,
                        s,
                        max_cols.saturating_sub(2),
                        if dirty { pal.accent } else { pal.ivory },
                    );
                }

                // Mode-strip right toolbar: `[open in capsule]`, `[apply]` (`Ctrl+S`), `[revert]`, `[×]`.
                let extra_dirty_files = self
                    .capsule_ui
                    .drafts
                    .iter()
                    .filter(|(k, d)| *k != &ed_rel && d.is_dirty())
                    .count();
                let total_dirty_files = usize::from(dirty) + extra_dirty_files;
                let k_btn_w = 14 * s;
                let mut k_right = mode_strip_right;
                let close_x = k_right.saturating_sub(k_btn_w);
                if close_x > mode_strip_end + 2 * s {
                    self.draw_icon_button(
                        panel,
                        ox,
                        oy,
                        close_x,
                        btn_y,
                        k_btn_w,
                        mode_h,
                        StudioIcon::Close,
                        s,
                        false,
                        HitTarget::CapsuleCloseEdit,
                    );
                    k_right = close_x.saturating_sub(3 * s);
                }
                if dirty {
                    let rev_x = k_right.saturating_sub(k_btn_w);
                    if rev_x > mode_strip_end + 2 * s {
                        self.draw_icon_button(
                            panel,
                            ox,
                            oy,
                            rev_x,
                            btn_y,
                            k_btn_w,
                            mode_h,
                            StudioIcon::Undo,
                            s,
                            false,
                            HitTarget::CapsuleRevertEdit,
                        );
                        k_right = rev_x.saturating_sub(3 * s);
                    }
                }
                let apply_lbl = if total_dirty_files > 1 {
                    format!("apply ({total_dirty_files})")
                } else if total_dirty_files == 1 {
                    "apply".to_owned()
                } else {
                    "saved".to_owned()
                };
                let apply_full_w = (apply_lbl.len() as u32 * cell_w + 17) * s;
                let apply_full_x = k_right.saturating_sub(apply_full_w);
                if apply_full_x > mode_strip_end + 3 * s {
                    self.draw_icon_label_button(
                        panel,
                        ox,
                        oy,
                        apply_full_x,
                        btn_y,
                        apply_full_w,
                        mode_h,
                        StudioIcon::Bolt,
                        Some(&apply_lbl),
                        s,
                        total_dirty_files > 0,
                        HitTarget::CapsuleApplyEdit,
                    );
                    k_right = apply_full_x.saturating_sub(3 * s);
                } else {
                    let apply_icon_x = k_right.saturating_sub(k_btn_w);
                    if apply_icon_x > mode_strip_end + 2 * s {
                        self.draw_icon_button(
                            panel,
                            ox,
                            oy,
                            apply_icon_x,
                            btn_y,
                            k_btn_w,
                            mode_h,
                            StudioIcon::Bolt,
                            s,
                            total_dirty_files > 0,
                            HitTarget::CapsuleApplyEdit,
                        );
                        k_right = apply_icon_x.saturating_sub(3 * s);
                    }
                }
                let open_x = k_right.saturating_sub(k_btn_w);
                if open_x > mode_strip_end + 3 * s {
                    self.draw_icon_button(
                        panel,
                        ox,
                        oy,
                        open_x,
                        btn_y,
                        k_btn_w,
                        mode_h,
                        StudioIcon::OpenCapsule,
                        s,
                        false,
                        HitTarget::OpenCapsuleItem(ed_rel),
                    );
                }
                return;
            }
            // Target file became unavailable/read-only externally: leave edit mode cleanly.
            let _ = self.stash_graph_kernel_edit();
        }

        // ---- Read-Only X-Ray Mode (Default) ----
        let has_stashed_draft = kview
            .owner_item
            .as_deref()
            .is_some_and(|rel| self.has_dirty_draft_for(rel));
        if !kview.meta_line.is_empty() && body_top + 10 * s < pane_bottom {
            if has_stashed_draft {
                let meta_with_draft = format!("{} · ~draft", kview.meta_line);
                hud::draw_text_argb(
                    panel,
                    &meta_with_draft,
                    pane_x,
                    body_top,
                    s,
                    max_cols,
                    pal.node_output,
                );
            } else {
                hud::draw_text_argb(
                    panel,
                    &kview.meta_line,
                    pane_x,
                    body_top,
                    s,
                    max_cols,
                    pal.secondary,
                );
            }
            body_top += 11 * s;
        }
        // Frosted Proof-Carrying Certificate card when this Kernel has been proved.
        if let Some(detail) = selected_detail
            && let (Some(kid), Some(generation)) = (&detail.kernel, detail.generation)
            && let Some(proof) = self.graph_ui.proof_cache.get(kid, generation).cloned()
        {
            let has_eg = proof.egraph_line.is_some();
            let card_h = if has_eg { 34 * s } else { 24 * s };
            if body_top + card_h + 16 * s < pane_bottom {
                let is_ok = proof.badge == crate::graph_canvas::ProofBadge::Proved;
                let accent_col = if is_ok { pal.ok } else { pal.node_output };
                blend_rect_argb(
                    panel,
                    pane_x,
                    body_top,
                    pane_w,
                    card_h,
                    crate::theme::scale_alpha(pal.card_bg, 2, 5),
                );
                draw_tapered_v(panel, pane_x, body_top, 2 * s, card_h, accent_col);
                super::super::icons::draw_icon(
                    panel,
                    pane_x + 6 * s,
                    body_top + 3 * s,
                    s,
                    accent_col,
                    StudioIcon::Shield,
                );
                let p_cols = max_cols.saturating_sub(3);
                hud::draw_text_argb(
                    panel,
                    &proof.detail_line,
                    pane_x + 16 * s,
                    body_top + 3 * s,
                    s,
                    p_cols,
                    accent_col,
                );
                hud::draw_text_argb(
                    panel,
                    &proof.bounds_line,
                    pane_x + 6 * s,
                    body_top + 13 * s,
                    s,
                    max_cols.saturating_sub(1),
                    pal.ivory,
                );
                if let Some(eg) = &proof.egraph_line {
                    hud::draw_text_argb(
                        panel,
                        eg,
                        pane_x + 6 * s,
                        body_top + 23 * s,
                        s,
                        max_cols.saturating_sub(1),
                        pal.secondary,
                    );
                }
                body_top += card_h + 4 * s;
            }
        }
        let code_h = pane_bottom.saturating_sub(body_top);
        let stats = render_code_viewport(
            self,
            panel,
            ox,
            oy,
            pane_x,
            body_top,
            pane_w,
            code_h,
            &kview.source,
            kview.content_hash,
            kview.raw_lines,
            self.graph_ui.kernel_scroll,
            super::super::syntax::SyntaxMode::Code,
            ScrollKind::GraphKernel,
            HitTarget::GraphKernelArea,
            s,
        );
        self.layout.graph_kernel_visible = stats.visible;
        self.layout.graph_kernel_total = stats.total;
        let max_k_scroll = stats.total.saturating_sub(stats.visible.max(1));
        if self.graph_ui.kernel_scroll > max_k_scroll {
            self.graph_ui.kernel_scroll = max_k_scroll;
        }

        let mut k_right = mode_strip_right;
        let k_btn_w = 14 * s;
        let copy_x = k_right.saturating_sub(k_btn_w);
        self.draw_icon_button(
            panel,
            ox,
            oy,
            copy_x,
            btn_y,
            k_btn_w,
            mode_h,
            StudioIcon::Copy,
            s,
            false,
            HitTarget::CopySelectedKernel,
        );
        k_right = copy_x.saturating_sub(3 * s);
        if stats.foldable_blocks > 0 {
            let fold_x = k_right.saturating_sub(k_btn_w);
            if fold_x > mode_strip_end + 3 * s {
                self.draw_icon_button(
                    panel,
                    ox,
                    oy,
                    fold_x,
                    btn_y,
                    k_btn_w,
                    mode_h,
                    if stats.all_folded {
                        StudioIcon::UnfoldAll
                    } else {
                        StudioIcon::FoldAll
                    },
                    s,
                    stats.all_folded,
                    HitTarget::ToggleCodeFoldAll(kview.content_hash),
                );
                k_right = fold_x.saturating_sub(3 * s);
            }
        }
        if let Some(rel) = &kview.owner_item {
            let open_x = k_right.saturating_sub(k_btn_w);
            if open_x > mode_strip_end + 3 * s {
                self.draw_icon_button(
                    panel,
                    ox,
                    oy,
                    open_x,
                    btn_y,
                    k_btn_w,
                    mode_h,
                    StudioIcon::OpenCapsule,
                    s,
                    false,
                    HitTarget::OpenCapsuleItem(rel.clone()),
                );
                k_right = open_x.saturating_sub(3 * s);
            }
            #[cfg(feature = "documents")]
            if kview.inline_editable {
                let edit_x = k_right.saturating_sub(k_btn_w);
                if edit_x > mode_strip_end + 3 * s {
                    self.draw_icon_button(
                        panel,
                        ox,
                        oy,
                        edit_x,
                        btn_y,
                        k_btn_w,
                        mode_h,
                        StudioIcon::ToolBrush,
                        s,
                        has_stashed_draft,
                        HitTarget::GraphStartKernelEdit,
                    );
                    k_right = edit_x.saturating_sub(3 * s);
                }
            }
        }
        if let Some(detail) = selected_detail
            && detail.kind == GraphNodeKind::Node
            && detail.kernel.is_some()
        {
            let opt_x = k_right.saturating_sub(k_btn_w);
            if opt_x > mode_strip_end + 3 * s {
                self.draw_icon_button(
                    panel,
                    ox,
                    oy,
                    opt_x,
                    btn_y,
                    k_btn_w,
                    mode_h,
                    StudioIcon::Bolt,
                    s,
                    false,
                    HitTarget::OptimizeNode(detail.id.clone()),
                );
                k_right = opt_x.saturating_sub(3 * s);
            }
            let prove_x = k_right.saturating_sub(k_btn_w);
            if prove_x > mode_strip_end + 3 * s {
                let proved = detail
                    .kernel
                    .as_deref()
                    .zip(detail.generation)
                    .and_then(|(k, g)| self.graph_ui.proof_cache.get(k, g))
                    .is_some_and(|p| p.badge == crate::graph_canvas::ProofBadge::Proved);
                self.draw_icon_button(
                    panel,
                    ox,
                    oy,
                    prove_x,
                    btn_y,
                    k_btn_w,
                    mode_h,
                    StudioIcon::Shield,
                    s,
                    proved,
                    HitTarget::ProveNode(detail.id.clone()),
                );
            }
        }
    }
}

/// Splits a snake_case parameter name into `(prefix, suffix)` for automatic
/// contiguous prefix grouping (`start_pose` -> `("start", "pose")`).
fn split_param_prefix(name: &str) -> Option<(&str, &str)> {
    let idx = name.find('_')?;
    if idx < 2 || idx + 1 >= name.len() {
        return None;
    }
    Some((&name[..idx], &name[idx + 1..]))
}
