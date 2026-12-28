//! Layout and UI preference serialization (export_layout_state /
//! import_layout_state) for [Inspector].

use super::*;

impl Inspector {
    /// Serializes the human's Studio workspace layout (open/maximized state,
    /// dock side & dimensions, floating geometry, active tab, skin theme, pane
    /// split ratios, collapsed rails, graph layout mode, and label toggle) into
    /// a compact key-value text payload so hosts that recreate sessions on drop
    /// (such as Web Player) preserve layout 1:1 with Native Rust Player.
    pub fn export_layout_state(&self) -> String {
        let dock = match self.dock {
            InspectorDock::Left => "left",
            InspectorDock::Bottom => "bottom",
            InspectorDock::Right => "right",
            InspectorDock::Float => "float",
        };
        let tab = match self.tab {
            InspectorTab::Capsule => "capsule",
            InspectorTab::Graph => "graph",
            InspectorTab::Debug => "debug",
            InspectorTab::Session => "session",
        };
        let pane = match self.graph_ui.pane_mode {
            GraphPaneMode::Params => "params",
            GraphPaneMode::Tool => "tool",
            GraphPaneMode::Kernel => "kernel",
        };
        let mut out = format!(
            "open={}\n\
             maximized={}\n\
             dock={dock}\n\
             dock_blend={}\n\
             glass_opacity={:.3}\n\
             theme={}\n\
             tab={tab}\n\
             side_w={:.2}\n\
             float_w={:.2}\n\
             float_h={:.2}\n\
             capsule_split={:.4}\n\
             graph_split={:.4}\n\
             debug_split={:.4}\n\
             session_split={:.4}\n\
             capsule_tree_collapsed={}\n\
             capsule_view_collapsed={}\n\
             graph_canvas_collapsed={}\n\
             graph_tool_solo={}\n\
             graph_params_collapsed={}\n\
             debug_collapse={}\n\
             session_collapse={}\n\
             graph_pane={pane}\n\
             graph_mode={}\n\
             graph_labels={}\n\
             debug_images_only={}\n\
             session_scope_all={}\n",
            u8::from(self.open),
            u8::from(self.maximized),
            self.dock_blend.label(),
            self.glass_opacity,
            self.theme.label(),
            self.dock_geom.side_w_logical,
            self.dock_geom.float_w_logical,
            self.dock_geom.float_h_logical,
            self.dock_geom.capsule_split_ratio,
            self.dock_geom.graph_split_ratio,
            self.dock_geom.debug_split_ratio,
            self.dock_geom.session_split_ratio,
            u8::from(self.capsule_ui.tree_collapsed),
            u8::from(self.capsule_ui.view_collapsed),
            u8::from(self.graph_ui.canvas_collapsed),
            u8::from(self.graph_ui.tool_solo),
            u8::from(self.graph_ui.params_collapsed),
            self.debug_ui.collapse.label(),
            self.session_ui.collapse.label(),
            self.graph.mode().label(),
            u8::from(self.graph.show_labels()),
            u8::from(self.debug_ui.preview_images_only),
            u8::from(self.session_ui.scope_all),
        );
        if let Some(bh) = self.dock_geom.bottom_h_logical {
            out.push_str(&format!("bottom_h={bh:.2}\n"));
        }
        if let Some((fx, fy)) = self.dock_geom.float_pos_logical {
            out.push_str(&format!("float_x={fx:.2}\nfloat_y={fy:.2}\n"));
        }
        out
    }

    /// Restores workspace layout previously produced by [`Self::export_layout_state`],
    /// preserving every dock, split, skin, tab, and graph preference across a
    /// scene or capsule switch without carrying over stale scene data.
    pub fn import_layout_state(&mut self, text: &str) {
        let mut float_x: Option<f32> = None;
        let mut float_y: Option<f32> = None;
        let mut changed = false;
        let parse_bool = |v: &str| matches!(v.trim(), "1" | "true");

        for line in text.lines() {
            let Some((k, v)) = line.split_once('=') else {
                continue;
            };
            let v = v.trim();
            match k.trim() {
                "open" => {
                    self.open = parse_bool(v);
                    changed = true;
                }
                "maximized" => {
                    self.maximized = parse_bool(v);
                    changed = true;
                }
                "dock" => {
                    if let Some(d) = InspectorDock::parse(v) {
                        self.dock = d;
                        changed = true;
                    }
                }
                "dock_blend" => {
                    if let Some(b) = DockBlend::parse(v) {
                        self.dock_blend = b;
                        changed = true;
                    }
                }
                "theme" => {
                    if let Some(t) = InspectorTheme::parse(v) {
                        self.theme = t;
                        changed = true;
                    }
                }
                "tab" => {
                    if let Some(t) = InspectorTab::parse(v) {
                        self.tab = t;
                        changed = true;
                    }
                }
                "side_w" => {
                    if let Ok(x) = v.parse::<f32>()
                        && x.is_finite()
                    {
                        self.dock_geom.side_w_logical = x.clamp(200.0, 2400.0);
                        changed = true;
                    }
                }
                "glass_opacity" => {
                    if let Ok(x) = v.parse::<f32>()
                        && x.is_finite()
                    {
                        self.glass_opacity = x.clamp(MIN_GLASS_OPACITY, 1.0);
                        changed = true;
                    }
                }
                "bottom_h" => {
                    if let Ok(x) = v.parse::<f32>()
                        && x.is_finite()
                    {
                        self.dock_geom.bottom_h_logical = Some(x.clamp(120.0, 1600.0));
                        changed = true;
                    }
                }
                "float_w" => {
                    if let Ok(x) = v.parse::<f32>()
                        && x.is_finite()
                    {
                        self.dock_geom.float_w_logical = x.clamp(280.0, 2400.0);
                        changed = true;
                    }
                }
                "float_h" => {
                    if let Ok(x) = v.parse::<f32>()
                        && x.is_finite()
                    {
                        self.dock_geom.float_h_logical = x.clamp(200.0, 1600.0);
                        changed = true;
                    }
                }
                "float_x" => {
                    if let Ok(x) = v.parse::<f32>()
                        && x.is_finite()
                    {
                        float_x = Some(x.max(0.0));
                    }
                }
                "float_y" => {
                    if let Ok(y) = v.parse::<f32>()
                        && y.is_finite()
                    {
                        float_y = Some(y.max(0.0));
                    }
                }
                "capsule_split" => {
                    if let Ok(r) = v.parse::<f32>()
                        && r.is_finite()
                    {
                        self.dock_geom.capsule_split_ratio = r.clamp(0.16, 0.65);
                        changed = true;
                    }
                }
                "graph_split" => {
                    if let Ok(r) = v.parse::<f32>()
                        && r.is_finite()
                    {
                        self.dock_geom.graph_split_ratio = r.clamp(0.22, 0.80);
                        changed = true;
                    }
                }
                "debug_split" => {
                    if let Ok(r) = v.parse::<f32>()
                        && r.is_finite()
                    {
                        self.dock_geom.debug_split_ratio = r.clamp(0.30, 0.72);
                        changed = true;
                    }
                }
                "session_split" => {
                    if let Ok(r) = v.parse::<f32>()
                        && r.is_finite()
                    {
                        self.dock_geom.session_split_ratio = r.clamp(0.28, 0.75);
                        changed = true;
                    }
                }
                "capsule_tree_collapsed" => {
                    self.capsule_ui.tree_collapsed = parse_bool(v);
                    if self.capsule_ui.tree_collapsed {
                        self.capsule_ui.view_collapsed = false;
                    }
                    changed = true;
                }
                "capsule_view_collapsed" => {
                    self.capsule_ui.view_collapsed = parse_bool(v);
                    if self.capsule_ui.view_collapsed {
                        self.capsule_ui.tree_collapsed = false;
                    }
                    changed = true;
                }
                "graph_canvas_collapsed" => {
                    self.graph_ui.canvas_collapsed = parse_bool(v);
                    if self.graph_ui.canvas_collapsed {
                        self.graph_ui.params_collapsed = false;
                        self.graph.clear_viewport();
                    }
                    changed = true;
                }
                "graph_tool_solo" => {
                    self.graph_ui.tool_solo = parse_bool(v) && self.graph_ui.canvas_collapsed;
                    changed = true;
                }
                "graph_params_collapsed" => {
                    self.graph_ui.params_collapsed = parse_bool(v);
                    if self.graph_ui.params_collapsed {
                        self.graph_ui.canvas_collapsed = false;
                        self.graph_ui.tool_solo = false;
                    }
                    changed = true;
                }
                "debug_collapse" => {
                    if let Some(c) = PaneCollapse::parse(v) {
                        self.debug_ui.collapse = c;
                        changed = true;
                    }
                }
                "session_collapse" => {
                    if let Some(c) = PaneCollapse::parse(v) {
                        self.session_ui.collapse = c;
                        changed = true;
                    }
                }
                "graph_pane" => {
                    self.graph_ui.pane_mode = if v.eq_ignore_ascii_case("kernel") {
                        GraphPaneMode::Kernel
                    } else if v.eq_ignore_ascii_case("tool") {
                        GraphPaneMode::Tool
                    } else {
                        GraphPaneMode::Params
                    };
                    changed = true;
                }
                "graph_mode" => {
                    if let Some(m) = crate::graph_canvas::GraphLayoutMode::parse(v) {
                        self.graph.set_mode(m);
                        changed = true;
                    }
                }
                "graph_labels" => {
                    self.graph.set_show_labels(parse_bool(v));
                    changed = true;
                }
                "debug_images_only" => {
                    self.debug_ui.preview_images_only = parse_bool(v);
                    changed = true;
                }
                "session_scope_all" => {
                    self.session_ui.scope_all = parse_bool(v);
                    changed = true;
                }
                _ => {}
            }
        }
        if let (Some(x), Some(y)) = (float_x, float_y) {
            self.dock_geom.float_pos_logical = Some((x, y));
            changed = true;
        }
        if changed {
            self.session_ui.cmd_focused = self.open && self.tab == InspectorTab::Session;
            self.graph.request_fit();
            self.bump();
        }
    }
}
