//! Studio Inspector frame chrome, collapsed pill, docked/floating drawer shell,
//! header controls (theme skin swatch, 4-way dock selector, maximize), and
//! shared scrollbar/button rendering primitives.

use entelechy_session::Session;
use entelechy_stage::hud;

use super::icons::{StudioIcon, draw_icon};
use super::{
    FooterMetrics, HitTarget, Inspector, InspectorDock, InspectorFrameInfo, InspectorTab,
    PEN_SWATCH_RGB, Rect, ResizeEdge, ScrollKind, ScrollbarMetrics, SplitterKind,
};

impl Inspector {
    /// Renders either the minimal collapsed edge handle pill or the full
    /// translucent Studio Inspector drawer into a freshly allocated [`hud::Panel`].
    pub fn render_panel(
        &mut self,
        session: &Session,
        info: &InspectorFrameInfo,
        win_w: u32,
        win_h: u32,
        scale: u32,
    ) -> hud::Panel {
        let mut panel = hud::Panel::default();
        self.render_into_panel(&mut panel, session, info, win_w, win_h, scale);
        panel
    }

    /// Renders the Studio Inspector in place into `panel`, reusing `panel.pixels`'
    /// existing heap allocation to eliminate per-frame large allocations and
    /// kernel page faults on HiDPI displays.
    pub fn render_into_panel(
        &mut self,
        panel: &mut hud::Panel,
        session: &Session,
        info: &InspectorFrameInfo,
        win_w: u32,
        win_h: u32,
        scale: u32,
    ) {
        self.layout.hits.clear();
        self.layout.scrollbars.clear();
        self.layout.bounds = None;
        self.layout.footer = None;
        self.layout.last_footer_hint = None;
        let s = scale.max(1);
        self.layout.scale = s;
        self.last_win = (win_w, win_h);
        self.last_preview_node = info.preview_node.clone();
        if self.graph.observe_scene_changes(session) {
            self.bump();
        }
        if win_w < 80 * s || win_h < 60 * s {
            panel.width = 0;
            panel.height = 0;
            panel.pixels.clear();
            return;
        }

        if !self.open {
            self.render_collapsed_pill(panel, info, win_w, win_h, s);
            return;
        }
        if self.touch_mode
            && !self.portrait_auto_folded
            && self.tab == InspectorTab::Graph
            && win_w < 480 * s
            && win_h > win_w
        {
            self.graph_params_collapsed = true;
            self.portrait_auto_folded = true;
        }
        self.render_drawer(panel, session, info, win_w, win_h, s);
    }

    /// Fast-path canvas-only repaint: when only the inner `GRAPH` canvas changed
    /// (pan, zoom, single-node drag, or node hover) while outer chrome, tabs,
    /// splitter, and parameter pane stayed identical, repaints solely the graph
    /// viewport in place and returns the tight dirty panel row band `(y0, y1)`
    /// for partial GPU upload.
    pub fn render_graph_canvas_only(
        &mut self,
        panel: &mut hud::Panel,
        session: &Session,
        info: &InspectorFrameInfo,
    ) -> Option<(u32, u32)> {
        if !self.open || self.tab != InspectorTab::Graph {
            return None;
        }
        let (cy0, cy1) = self.graph.render_cached_viewport(
            panel,
            session,
            info.preview_node.as_deref(),
            &info.stats.busiest_nodes,
            info.anim_time,
            self.theme,
        )?;
        if let Some((fy0, fy1)) = self.draw_footer_bar(panel, session, info, true) {
            Some((cy0.min(fy0), cy1.max(fy1)))
        } else {
            Some((cy0, cy1))
        }
    }

    /// Fast-path 24 Hz living dataflow update: when only `anim_time` changed
    /// on the active `GRAPH` tab, repaints solely the cached graph canvas
    /// animation layer in place without re-rendering chrome, buttons, text, or
    /// parameters. Returns the dirty panel row band `(y0, y1)` for partial GPU
    /// upload, or `None` when a full [`Self::render_into_panel`] pass is needed.
    pub fn render_graph_animation_only(
        &mut self,
        panel: &mut hud::Panel,
        anim_time: f32,
    ) -> Option<(u32, u32)> {
        if !self.open || self.tab != InspectorTab::Graph {
            return None;
        }
        self.graph.render_animation_only(panel, anim_time)
    }

    fn render_collapsed_pill(
        &mut self,
        out_panel: &mut hud::Panel,
        info: &InspectorFrameInfo,
        win_w: u32,
        win_h: u32,
        s: u32,
    ) {
        let pal = self.theme.palette();
        let (cell_w, _) = hud::glyph_cell();
        let ms_tag = info
            .frame_ms
            .map(|m| format!("{m:.1}ms"))
            .unwrap_or_else(|| "studio".to_owned());
        let core = if let Some(busy) = &info.protocol.busy_agent {
            let secs = info.protocol.busy_elapsed_s.unwrap_or(0);
            format!("@{busy} {secs}s · {ms_tag}")
        } else {
            match &info.protocol.listen_addr {
                Some(addr) => {
                    let port = addr.rsplit(':').next().unwrap_or(addr.as_str());
                    format!(":{port} · {ms_tag}")
                }
                None if info.protocol.serving => format!("live · {ms_tag}"),
                None if info.pen_active => format!("pen · {ms_tag}"),
                None => ms_tag,
            }
        };
        let label = match self.dock {
            InspectorDock::Left => format!("{core} >"),
            InspectorDock::Bottom => format!("^ {core}"),
            InspectorDock::Right | InspectorDock::Float => format!("< {core}"),
        };
        let pad_x = 8 * s;
        let has_dot = info.protocol.serving || info.pen_active;
        let dot_space = if has_dot { 8 * s } else { 0 };
        let w = (pad_x * 2 + dot_space + label.len() as u32 * cell_w * s).min(win_w);
        let h = 17 * s;
        let margin = 8 * s;
        let (ox, oy) = match self.dock {
            InspectorDock::Left => (margin, margin),
            InspectorDock::Bottom => (
                win_w.saturating_sub(w + margin),
                win_h.saturating_sub(h + margin),
            ),
            InspectorDock::Right | InspectorDock::Float => {
                (win_w.saturating_sub(w + margin), margin)
            }
        };

        let bounds = Rect { x: ox, y: oy, w, h };
        self.layout.bounds = Some(bounds);
        self.layout.hits.push((bounds, HitTarget::ToggleCollapsed));

        let hovered = self
            .hover_pos
            .is_some_and(|(hx, hy)| bounds.contains(hx, hy));
        let bg = if hovered { pal.row_sel_bg } else { pal.pill_bg };
        let border = if hovered || info.protocol.serving || info.pen_active {
            pal.border_accent
        } else {
            pal.border_subtle
        };

        let mut panel = std::mem::take(out_panel);
        hud::reset_panel(&mut panel, w, h, bg, false, Some((ox, oy)));
        hud::stroke_rect_argb(&mut panel, 0, 0, w, h, s, border);
        let mut tx = pad_x;
        if has_dot {
            let dot_col = if info.pen_active {
                0xFF00_0000 | PEN_SWATCH_RGB[(info.pen_color_idx as usize) % 4]
            } else {
                pal.ok
            };
            hud::fill_rect_argb(&mut panel, tx, 6 * s, 5 * s, 5 * s, dot_col);
            tx += dot_space;
        }
        let text_col = if hovered { pal.ivory } else { pal.accent };
        hud::draw_text_argb(&mut panel, &label, tx, 5 * s, s, label.len(), text_col);
        *out_panel = panel;
    }

    fn render_drawer(
        &mut self,
        out_panel: &mut hud::Panel,
        session: &Session,
        info: &InspectorFrameInfo,
        win_w: u32,
        win_h: u32,
        s: u32,
    ) {
        let pal = self.theme.palette();
        let (cell_w, _) = hud::glyph_cell();
        let char_w = cell_w * s;
        let active_drag = self.panel_drag.filter(|d| d.moved);
        let is_max = self.maximized && active_drag.is_none();
        let visual_dock = if active_drag.is_some() {
            InspectorDock::Float
        } else {
            self.dock
        };

        let (ox, oy, width, height) = self.drawer_rect(win_w, win_h, s);

        let drawer_rect = Rect {
            x: ox,
            y: oy,
            w: width,
            h: height,
        };
        self.layout.bounds = Some(drawer_rect);

        // Register resize handles FIRST (highest hit-test priority).
        if active_drag.is_none() && !is_max {
            let edge_t = 6 * s;
            match visual_dock {
                InspectorDock::Right => {
                    self.layout.hits.push((
                        Rect {
                            x: ox,
                            y: oy,
                            w: edge_t,
                            h: height,
                        },
                        HitTarget::ResizeEdge(ResizeEdge::Left),
                    ));
                }
                InspectorDock::Left => {
                    self.layout.hits.push((
                        Rect {
                            x: ox + width.saturating_sub(edge_t),
                            y: oy,
                            w: edge_t,
                            h: height,
                        },
                        HitTarget::ResizeEdge(ResizeEdge::Right),
                    ));
                }
                InspectorDock::Bottom => {
                    self.layout.hits.push((
                        Rect {
                            x: ox,
                            y: oy,
                            w: width,
                            h: edge_t,
                        },
                        HitTarget::ResizeEdge(ResizeEdge::Top),
                    ));
                }
                InspectorDock::Float => {
                    let grip = 14 * s;
                    self.layout.hits.push((
                        Rect {
                            x: ox + width.saturating_sub(grip),
                            y: oy + height.saturating_sub(grip),
                            w: grip,
                            h: grip,
                        },
                        HitTarget::ResizeEdge(ResizeEdge::BottomRight),
                    ));
                }
            }
        }

        let mut panel = std::mem::take(out_panel);
        hud::reset_panel(
            &mut panel,
            width,
            height,
            pal.glass_bg,
            false,
            Some((ox, oy)),
        );

        let resize_hot = self.panel_resize.is_some()
            || self.hover_pos.is_some_and(|(hx, hy)| {
                self.layout
                    .hits
                    .iter()
                    .any(|(r, t)| matches!(t, HitTarget::ResizeEdge(_)) && r.contains(hx, hy))
            });
        let border_col = if active_drag.is_some() || resize_hot {
            pal.accent
        } else {
            pal.border_accent
        };
        if is_max {
            hud::fill_rect_argb(&mut panel, 0, 0, width, s, border_col);
        } else {
            match visual_dock {
                InspectorDock::Right => {
                    hud::fill_rect_argb(&mut panel, 0, 0, s, height, border_col);
                }
                InspectorDock::Left => {
                    hud::fill_rect_argb(
                        &mut panel,
                        width.saturating_sub(s),
                        0,
                        s,
                        height,
                        border_col,
                    );
                }
                InspectorDock::Bottom => {
                    hud::fill_rect_argb(&mut panel, 0, 0, width, s, border_col);
                }
                InspectorDock::Float => {
                    hud::stroke_rect_argb(&mut panel, 0, 0, width, height, s, border_col);
                }
            }
        }

        let pad_x = 10 * s;
        let (chrome_x, chrome_w) = if is_max {
            (0, width)
        } else {
            match visual_dock {
                InspectorDock::Right => (s, width.saturating_sub(s)),
                InspectorDock::Left => (0, width.saturating_sub(s)),
                InspectorDock::Bottom => (0, width),
                InspectorDock::Float => (s, width.saturating_sub(2 * s)),
            }
        };
        let top_inset = if is_max {
            s
        } else {
            match visual_dock {
                InspectorDock::Bottom | InspectorDock::Float => s,
                InspectorDock::Right | InspectorDock::Left => 0,
            }
        };

        // ---- Single-row Minimalist Draggable Header: [::] title · timing [SKIN] [L|B|R|F] [MAX] [v] ----
        let header_h = 22 * s;
        hud::fill_rect_argb(
            &mut panel,
            chrome_x,
            top_inset,
            chrome_w,
            header_h.saturating_sub(top_inset),
            pal.header_bg,
        );

        let close_w = 14 * s;
        let close_h = 13 * s;
        let close_x = width.saturating_sub(pad_x + close_w);
        let close_y = 4 * s;
        let close_icon = if is_max {
            StudioIcon::Close
        } else {
            match visual_dock {
                InspectorDock::Right => StudioIcon::ChevronRight,
                InspectorDock::Left => StudioIcon::ChevronLeft,
                InspectorDock::Bottom => StudioIcon::ChevronDown,
                InspectorDock::Float => StudioIcon::Minus,
            }
        };
        self.draw_icon_button(
            &mut panel,
            ox,
            oy,
            close_x,
            close_y,
            close_w,
            close_h,
            close_icon,
            s,
            false,
            HitTarget::ToggleCollapsed,
        );

        // Compact geometric Maximize/Restore + 4-way Dock selector + 1-click Theme Swatch.
        let dock_btn_w = 13 * s;
        let dock_gap = 2 * s;
        let mut cursor_right = close_x.saturating_sub(4 * s);
        let max_bx = cursor_right.saturating_sub(dock_btn_w);
        self.draw_maximize_button(
            &mut panel, ox, oy, max_bx, close_y, dock_btn_w, close_h, is_max, s,
        );
        cursor_right = max_bx.saturating_sub(dock_gap + 2 * s);

        let dock_modes = [
            InspectorDock::Left,
            InspectorDock::Bottom,
            InspectorDock::Right,
            InspectorDock::Float,
        ];
        for &mode in dock_modes.iter().rev() {
            let bx = cursor_right.saturating_sub(dock_btn_w);
            let is_active = !is_max && self.dock == mode && active_drag.is_none();
            let is_snap = active_drag.and_then(|d| d.snap_preview) == Some(mode);
            self.draw_dock_button(
                &mut panel,
                ox,
                oy,
                bx,
                close_y,
                dock_btn_w,
                close_h,
                mode,
                is_active || is_snap,
                s,
            );
            cursor_right = bx.saturating_sub(dock_gap);
        }

        // 1-click Theme Skin swatch button right beside the dock cluster.
        let theme_bx = cursor_right.saturating_sub(dock_btn_w + 2 * s);
        self.draw_theme_button(
            &mut panel, ox, oy, theme_bx, close_y, dock_btn_w, close_h, s,
        );
        cursor_right = theme_bx.saturating_sub(dock_gap);

        let mut header_right = cursor_right.saturating_sub(4 * s);
        if let Some(trust) = session.capsule_trust()
            && trust.forkable
        {
            let fork_w = (4 * cell_w + 17) * s;
            let fork_x = header_right.saturating_sub(fork_w);
            self.draw_icon_label_button(
                &mut panel,
                ox,
                oy,
                fork_x,
                close_y,
                fork_w,
                close_h,
                StudioIcon::Universe,
                Some("fork"),
                s,
                true,
                HitTarget::ActionFork,
            );
            header_right = fork_x.saturating_sub(5 * s);
        }

        // Subtle 2x3 drag-grip dots on the far left of the header bar.
        let grip_col = if active_drag.is_some() {
            pal.accent
        } else {
            pal.muted
        };
        for row in 0..3u32 {
            for col in 0..2u32 {
                hud::fill_rect_argb(
                    &mut panel,
                    pad_x + col * 3 * s,
                    6 * s + row * 3 * s,
                    s,
                    s,
                    grip_col,
                );
            }
        }
        let title_x = pad_x + 9 * s;
        let header_cols = (header_right.saturating_sub(title_x) / char_w).max(6) as usize;
        if let Some(drag) = active_drag {
            let snap_txt = match drag.snap_preview {
                Some(target) => format!("snap -> dock {}", target.label()),
                None => "drag to edge to dock · release to float".to_owned(),
            };
            hud::draw_text_argb(
                &mut panel,
                &snap_txt,
                title_x,
                7 * s,
                s,
                header_cols,
                pal.accent,
            );
        } else {
            let title = if info.title.is_empty() {
                session
                    .graph()
                    .map(|g| g.name.as_str())
                    .unwrap_or("entelechy")
            } else {
                info.title.as_str()
            };
            let timing = if info.paused {
                "paused".to_owned()
            } else if info.resting {
                format!(
                    "{} idle {:.1}ms",
                    info.backend,
                    info.stats.gpu_ms.unwrap_or(info.stats.cpu_ms)
                )
            } else if info.stats.fps >= 1.0 {
                format!(
                    "{} {:.0}fps {:.1}ms",
                    info.backend,
                    info.stats.fps,
                    info.stats.gpu_ms.unwrap_or(info.stats.cpu_ms)
                )
            } else if let Some(ms) = info.frame_ms {
                format!("{} {:.1}ms", info.backend, ms)
            } else {
                info.backend.clone()
            };
            let tag = if let Some(prev) = &info.preview_node {
                format!(" · pv:{prev}")
            } else if info.pen_active {
                " · pen".to_owned()
            } else if let Some(parent_bytes) = session.forked_from() {
                format!(
                    " · fork:{:02x}{:02x}{:02x}{:02x}",
                    parent_bytes[0], parent_bytes[1], parent_bytes[2], parent_bytes[3]
                )
            } else {
                String::new()
            };
            let header_line = format!("{title} · {timing}{tag}");
            hud::draw_text_argb(
                &mut panel,
                &header_line,
                title_x,
                7 * s,
                s,
                header_cols,
                pal.ivory,
            );
        }

        // Push HeaderDrag AFTER header buttons so buttons take click priority.
        self.layout.hits.push((
            Rect {
                x: ox + chrome_x,
                y: oy + top_inset,
                w: chrome_w,
                h: header_h.saturating_sub(top_inset),
            },
            HitTarget::HeaderDrag,
        ));

        hud::fill_rect_argb(&mut panel, chrome_x, header_h, chrome_w, s, pal.divider);

        // ---- Tab strip: CAPSULE | GRAPH | DEBUG | SESSION ----
        let tab_y = header_h + s;
        let tab_h = 18 * s;
        hud::fill_rect_argb(&mut panel, chrome_x, tab_y, chrome_w, tab_h, pal.header_bg);
        let capsule_lbl = if self.capsule_count_cache > 0 {
            format!("capsule({})", self.capsule_count_cache)
        } else {
            "capsule".to_owned()
        };
        let node_count = session.graph().map(|g| g.nodes.len()).unwrap_or(0);
        let graph_lbl = if node_count > 0 {
            format!("graph({node_count})")
        } else {
            "graph".to_owned()
        };
        let session_lbl = if self.protocol_seq > 0 {
            format!("session({})", self.protocol_seq)
        } else {
            "session".to_owned()
        };
        let tabs = [
            (InspectorTab::Capsule, capsule_lbl),
            (InspectorTab::Graph, graph_lbl),
            (InspectorTab::Debug, "debug".to_owned()),
            (InspectorTab::Session, session_lbl),
        ];
        let compact_tabs = chrome_w >= 540 * s;
        let find_w = 14 * s;
        let find_pad = 6 * s;
        let tabs_avail_w = chrome_w.saturating_sub(find_w + find_pad * 2);
        let tab_w = if compact_tabs {
            108 * s
        } else {
            (tabs_avail_w / 4).max(32 * s)
        };
        for (idx, (tab, lbl)) in tabs.iter().enumerate() {
            let tx = chrome_x + idx as u32 * tab_w;
            let tw = if !compact_tabs && idx == 3 {
                (chrome_x + tabs_avail_w).saturating_sub(tx)
            } else {
                tab_w
            };
            let rect = Rect {
                x: ox + tx,
                y: oy + tab_y,
                w: tw,
                h: tab_h,
            };
            let active = self.tab == *tab;
            let hovered = self.hover_pos.is_some_and(|(hx, hy)| rect.contains(hx, hy));
            let bg = if active {
                pal.row_sel_bg
            } else if hovered {
                pal.row_hover_bg
            } else {
                pal.header_bg
            };
            hud::fill_rect_argb(&mut panel, tx, tab_y, tw, tab_h, bg);
            if active {
                hud::fill_rect_argb(
                    &mut panel,
                    tx,
                    tab_y + tab_h.saturating_sub(2 * s),
                    tw,
                    2 * s,
                    pal.accent,
                );
            }
            let show_dot = *tab == InspectorTab::Session && info.protocol.serving;
            let icon_w = 7 * s;
            let icon_gap = 4 * s;
            let dot_w = if show_dot { 5 * s } else { 0 };
            let ink = if active {
                pal.accent
            } else if hovered {
                pal.ivory
            } else {
                pal.muted
            };
            let tab_icon = StudioIcon::for_tab(*tab);
            let show_text = tw >= 36 * s;
            if show_text {
                let prefix_w = icon_w + icon_gap + dot_w;
                let text_w =
                    (lbl.len() as u32 * cell_w * s).min(tw.saturating_sub(6 * s + prefix_w));
                let total_w = prefix_w + text_w;
                let start_x = tx + tw.saturating_sub(total_w) / 2;
                let iy = tab_y + tab_h.saturating_sub(7 * s) / 2;
                draw_icon(&mut panel, start_x, iy, s, ink, tab_icon);
                if show_dot {
                    hud::fill_rect_argb(
                        &mut panel,
                        start_x + icon_w + 2 * s,
                        tab_y + 7 * s,
                        3 * s,
                        3 * s,
                        pal.ok,
                    );
                }
                let avail_cols = (tw.saturating_sub(prefix_w + 4 * s) / char_w).max(2) as usize;
                hud::draw_text_argb(
                    &mut panel,
                    lbl,
                    start_x + prefix_w,
                    tab_y + 5 * s,
                    s,
                    avail_cols,
                    ink,
                );
            } else {
                let ix = tx + tw.saturating_sub(icon_w) / 2;
                let iy = tab_y + tab_h.saturating_sub(7 * s) / 2;
                draw_icon(&mut panel, ix, iy, s, ink, tab_icon);
                if show_dot {
                    hud::fill_rect_argb(
                        &mut panel,
                        ix + icon_w + s,
                        tab_y + 5 * s,
                        2 * s,
                        2 * s,
                        pal.ok,
                    );
                }
            }
            self.layout.hits.push((rect, HitTarget::Tab(*tab)));
        }

        // Compact right-aligned Studio Search icon button (`Ctrl/Cmd+F`).
        let find_x = chrome_x + chrome_w.saturating_sub(find_w + find_pad);
        let find_y = tab_y + 3 * s;
        let find_h = 12 * s;
        self.draw_icon_button(
            &mut panel,
            ox,
            oy,
            find_x,
            find_y,
            find_w,
            find_h,
            StudioIcon::Search,
            s,
            self.search_open,
            HitTarget::ToggleSearch,
        );

        hud::fill_rect_argb(
            &mut panel,
            chrome_x,
            tab_y + tab_h,
            chrome_w,
            s,
            pal.divider,
        );

        // ---- Optional single-row contextual Search Bar (slides cleanly below tabs) ----
        let search_bar_y = tab_y + tab_h + s;
        let search_bar_h = if self.search_open { 18 * s } else { 0 };
        self.layout.search_current = 0;
        self.layout.search_total = 0;

        // ---- Active tab body ----
        let body_y = search_bar_y + search_bar_h;
        let footer_h = 14 * s;
        let bottom_inset = if !is_max && visual_dock == InspectorDock::Float {
            s
        } else {
            0
        };
        let body_h = height.saturating_sub(body_y + footer_h + bottom_inset);
        match self.tab {
            InspectorTab::Capsule => {
                self.render_capsule_tab(
                    &mut panel, session, info, ox, oy, body_y, body_h, width, s,
                );
            }
            InspectorTab::Graph => {
                self.render_graph_tab(&mut panel, session, info, ox, oy, body_y, body_h, width, s);
            }
            InspectorTab::Debug => {
                self.render_debug_tab(&mut panel, session, info, ox, oy, body_y, body_h, width, s);
            }
            InspectorTab::Session => {
                self.render_session_tab(
                    &mut panel, session, info, ox, oy, body_y, body_h, width, s,
                );
            }
        }

        // Render the Search Bar AFTER the tab body so its match badge (`3/14`)
        // reflects the exact current frame with zero 1-frame lag.
        if self.search_open {
            self.render_search_bar(
                &mut panel,
                ox,
                oy,
                chrome_x,
                search_bar_y,
                chrome_w,
                search_bar_h,
                s,
            );
        }

        // ---- Dynamic Bottom Hint Status Bar (hover-responsive + float resize grip) ----
        let footer_y = height.saturating_sub(footer_h + bottom_inset);
        self.layout.footer = Some(FooterMetrics {
            chrome_x,
            chrome_w,
            y: footer_y,
            h: footer_h,
            pad_x,
            scale: s,
            float_grip: !is_max && visual_dock == InspectorDock::Float,
        });
        self.draw_footer_bar(&mut panel, session, info, false);

        // Draw outer dock-edge resize grip handle (matching internal pane splitters
        // so docked Bottom / Left / Right edges look unmistakably draggable).
        if !is_max && active_drag.is_none() {
            let grip_col = if resize_hot {
                pal.accent
            } else {
                pal.border_accent
            };
            match visual_dock {
                InspectorDock::Bottom => {
                    let grip_w = (36 * s).min(width / 4);
                    let grip_x = width.saturating_sub(grip_w) / 2;
                    hud::fill_rect_argb(&mut panel, grip_x, 0, grip_w, 3 * s, grip_col);
                }
                InspectorDock::Right => {
                    let grip_h = (32 * s).min(height / 4);
                    let grip_y = height.saturating_sub(grip_h) / 2;
                    hud::fill_rect_argb(&mut panel, 0, grip_y, 3 * s, grip_h, grip_col);
                }
                InspectorDock::Left => {
                    let grip_h = (32 * s).min(height / 4);
                    let grip_y = height.saturating_sub(grip_h) / 2;
                    hud::fill_rect_argb(
                        &mut panel,
                        width.saturating_sub(3 * s),
                        grip_y,
                        3 * s,
                        grip_h,
                        grip_col,
                    );
                }
                InspectorDock::Float => {}
            }
        }

        self.layout.hits.push((drawer_rect, HitTarget::DrawerBody));
        *out_panel = panel;
    }

    #[allow(clippy::too_many_arguments)]
    fn render_search_bar(
        &mut self,
        panel: &mut hud::Panel,
        ox: u32,
        oy: u32,
        x: u32,
        y: u32,
        w: u32,
        h: u32,
        s: u32,
    ) {
        let pal = self.theme.palette();
        let (cell_w, _) = hud::glyph_cell();
        let char_w = cell_w * s;
        let pad_x = 8 * s;

        hud::fill_rect_argb(panel, x, y, w, h, pal.header_bg);
        hud::fill_rect_argb(panel, x, y + h.saturating_sub(s), w, s, pal.divider);

        let btn_h = 12 * s;
        let btn_y = y + 3 * s;
        let close_w = 13 * s;
        let close_x = x + w.saturating_sub(pad_x + close_w);
        self.draw_icon_button(
            panel,
            ox,
            oy,
            close_x,
            btn_y,
            close_w,
            btn_h,
            StudioIcon::Close,
            s,
            false,
            HitTarget::CloseSearch,
        );

        let mut right_edge = close_x.saturating_sub(3 * s);
        let has_step_nav = matches!(self.tab, InspectorTab::Capsule | InspectorTab::Graph);
        if has_step_nav {
            let nav_w = 13 * s;
            let next_x = right_edge.saturating_sub(nav_w);
            let prev_x = next_x.saturating_sub(nav_w + 2 * s);
            self.draw_icon_button(
                panel,
                ox,
                oy,
                prev_x,
                btn_y,
                nav_w,
                btn_h,
                StudioIcon::ChevronLeft,
                s,
                false,
                HitTarget::SearchPrev,
            );
            self.draw_icon_button(
                panel,
                ox,
                oy,
                next_x,
                btn_y,
                nav_w,
                btn_h,
                StudioIcon::ChevronRight,
                s,
                false,
                HitTarget::SearchNext,
            );
            right_edge = prev_x.saturating_sub(4 * s);
        }

        let has_query = !self.search_query.trim().is_empty();
        let badge = if !has_query {
            String::new()
        } else if has_step_nav && self.layout.search_total > 0 {
            format!(
                "{}/{}",
                self.layout.search_current, self.layout.search_total
            )
        } else if self.layout.search_total > 0 {
            format!("{} hit", self.layout.search_total)
        } else {
            "0".to_owned()
        };
        if !badge.is_empty() {
            let bw = (badge.len() as u32) * char_w + 4 * s;
            let bx = right_edge.saturating_sub(bw);
            let bcol = if self.layout.search_total > 0 {
                pal.accent
            } else {
                pal.err
            };
            hud::draw_text_argb(
                panel,
                &badge,
                bx + 2 * s,
                btn_y + 2 * s,
                s,
                badge.len(),
                bcol,
            );
            right_edge = bx.saturating_sub(4 * s);
        }

        let box_x = x + pad_x;
        let box_w = right_edge.saturating_sub(box_x);
        if box_w < 36 * s {
            return;
        }
        let box_rect = Rect {
            x: ox + box_x,
            y: oy + btn_y,
            w: box_w,
            h: btn_h,
        };
        let border = if self.search_focused {
            pal.accent
        } else {
            pal.border_subtle
        };
        hud::fill_rect_argb(panel, box_x, btn_y, box_w, btn_h, pal.card_bg);
        hud::stroke_rect_argb(panel, box_x, btn_y, box_w, btn_h, s, border);
        draw_icon(
            panel,
            box_x + 4 * s,
            btn_y + btn_h.saturating_sub(7 * s) / 2,
            s,
            pal.accent,
            StudioIcon::Search,
        );

        let text_x = box_x + 14 * s;
        let max_cols = (box_w.saturating_sub(18 * s) / char_w).max(4) as usize;
        if self.search_query.is_empty() {
            let placeholder = match self.tab {
                InspectorTab::Capsule => "find in capsule...",
                InspectorTab::Graph if self.graph_pane_mode == super::GraphPaneMode::Kernel => {
                    "find in kernel..."
                }
                InspectorTab::Graph => "find nodes & params...",
                InspectorTab::Debug => "filter preview nodes...",
                InspectorTab::Session => "filter timeline...",
            };
            hud::draw_text_argb(
                panel,
                placeholder,
                text_x,
                btn_y + 2 * s,
                s,
                max_cols,
                pal.muted,
            );
            if self.search_focused {
                hud::fill_rect_argb(panel, text_x, btn_y + 2 * s, s, 8 * s, pal.accent);
            }
        } else {
            let chars: Vec<char> = self.search_query.chars().collect();
            let cur = self.search_cursor.min(chars.len());
            let mut win_start = 0usize;
            while win_start < cur {
                let slice: String = chars[win_start..cur].iter().collect();
                if hud::str_display_cols(&slice) < max_cols {
                    break;
                }
                win_start += 1;
            }
            let visible_str: String = chars[win_start..].iter().collect();
            hud::draw_text_argb(
                panel,
                &visible_str,
                text_x,
                btn_y + 2 * s,
                s,
                max_cols,
                pal.ivory,
            );
            if self.search_focused {
                let before_cur: String = chars[win_start..cur].iter().collect();
                let caret_cols = hud::str_display_cols(&before_cur).min(max_cols) as u32;
                hud::fill_rect_argb(
                    panel,
                    text_x + caret_cols * char_w,
                    btn_y + 2 * s,
                    s,
                    8 * s,
                    pal.accent,
                );
            }
        }
        self.layout.hits.push((box_rect, HitTarget::SearchInputBox));
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn draw_pane_splitter(
        &mut self,
        panel: &mut hud::Panel,
        ox: u32,
        oy: u32,
        x: u32,
        y: u32,
        w: u32,
        h: u32,
        wide: bool,
        kind: SplitterKind,
        s: u32,
    ) {
        let pal = self.theme.palette();
        let hit_rect = if wide {
            Rect {
                x: ox + x + s,
                y: oy + y,
                w: w.saturating_sub(2 * s).max(6 * s),
                h,
            }
        } else {
            Rect {
                x: ox + x,
                y: oy + y + s,
                w,
                h: h.saturating_sub(2 * s).max(6 * s),
            }
        };
        let hot = self.splitter_drag.is_some_and(|d| d.kind == kind)
            || self
                .hover_pos
                .is_some_and(|(hx, hy)| hit_rect.contains(hx, hy));
        let line_col = if hot { pal.accent } else { pal.divider };
        let grip_col = if hot { pal.accent } else { pal.border_accent };
        if wide {
            let div_x = x + w / 2;
            hud::fill_rect_argb(panel, div_x, y, s, h, line_col);
            let grip_h = (22 * s).min(h / 3);
            let grip_y = y + h.saturating_sub(grip_h) / 2;
            hud::fill_rect_argb(
                panel,
                div_x.saturating_sub(s),
                grip_y,
                3 * s,
                grip_h,
                grip_col,
            );
        } else {
            let div_y = y + h / 2;
            hud::fill_rect_argb(panel, x, div_y, w, s, line_col);
            let grip_w = (26 * s).min(w / 3);
            let grip_x = x + w.saturating_sub(grip_w) / 2;
            hud::fill_rect_argb(
                panel,
                grip_x,
                div_y.saturating_sub(s),
                grip_w,
                3 * s,
                grip_col,
            );
        }
        self.layout
            .hits
            .push((hit_rect, HitTarget::PaneSplitter { kind, wide }));
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn draw_scrollbar(
        &mut self,
        panel: &mut hud::Panel,
        ox: u32,
        oy: u32,
        x: u32,
        y: u32,
        h: u32,
        total: usize,
        visible: usize,
        scroll: usize,
        inverted: bool,
        kind: ScrollKind,
        s: u32,
    ) {
        if total <= visible || h <= 10 * s {
            return;
        }
        let pal = self.theme.palette();
        let max_scroll = total.saturating_sub(visible).max(1);
        let clamped = scroll.min(max_scroll);
        let top_pos = if inverted {
            max_scroll.saturating_sub(clamped)
        } else {
            clamped
        };
        let thumb_h = ((visible as u32 * h) / total as u32).clamp(12 * s, h);
        let travel = h.saturating_sub(thumb_h);
        let thumb_y_local = y + ((top_pos as u32 * travel) / max_scroll as u32);

        // Generous 8*s interactive hit target around the sleek 3*s visual track.
        let hit_rect = Rect {
            x: ox + x.saturating_sub(3 * s),
            y: oy + y,
            w: 8 * s,
            h,
        };
        let dragging = self.scroll_drag.is_some_and(|d| d.kind == kind);
        let hovered = self
            .hover_pos
            .is_some_and(|(hx, hy)| hit_rect.contains(hx, hy));

        hud::fill_rect_argb(panel, x, y, 3 * s, h, 0x24FF_FFFF);
        let thumb_col = if dragging {
            pal.accent
        } else if hovered {
            pal.ivory
        } else {
            pal.border_accent
        };
        hud::fill_rect_argb(panel, x, thumb_y_local, 3 * s, thumb_h, thumb_col);

        self.layout.scrollbars.push(ScrollbarMetrics {
            kind,
            track: hit_rect,
            thumb_y: oy + thumb_y_local,
            thumb_h,
            max_scroll,
            inverted,
        });
        self.layout
            .hits
            .push((hit_rect, HitTarget::Scrollbar(kind)));
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_theme_button(
        &mut self,
        panel: &mut hud::Panel,
        ox: u32,
        oy: u32,
        x: u32,
        y: u32,
        w: u32,
        h: u32,
        s: u32,
    ) {
        let pal = self.theme.palette();
        let rect = Rect {
            x: ox + x,
            y: oy + y,
            w,
            h,
        };
        let hovered = self.hover_pos.is_some_and(|(hx, hy)| rect.contains(hx, hy));
        let bg = if hovered {
            pal.btn_hover_bg
        } else {
            pal.btn_bg
        };
        let border = if hovered {
            pal.accent
        } else {
            pal.border_accent
        };
        hud::fill_rect_argb(panel, x, y, w, h, bg);
        hud::stroke_rect_argb(panel, x, y, w, h, s, border);

        // Two-tone 7x7 skin gem preview: cosmos base + accent primary + secondary highlight.
        let ix = x + 3 * s;
        let iy = y + 3 * s;
        hud::fill_rect_argb(panel, ix, iy, 7 * s, 7 * s, pal.cosmos_bg | 0xFF00_0000);
        hud::fill_rect_argb(panel, ix, iy + 3 * s, 4 * s, 4 * s, pal.accent);
        hud::fill_rect_argb(panel, ix + 3 * s, iy, 4 * s, 4 * s, pal.secondary);
        hud::fill_rect_argb(panel, ix + 2 * s, iy + 2 * s, 3 * s, 3 * s, pal.accent);
        self.layout.hits.push((rect, HitTarget::CycleTheme));
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_maximize_button(
        &mut self,
        panel: &mut hud::Panel,
        ox: u32,
        oy: u32,
        x: u32,
        y: u32,
        w: u32,
        h: u32,
        maximized: bool,
        s: u32,
    ) {
        let pal = self.theme.palette();
        let rect = Rect {
            x: ox + x,
            y: oy + y,
            w,
            h,
        };
        let hovered = self.hover_pos.is_some_and(|(hx, hy)| rect.contains(hx, hy));
        let bg = if maximized {
            if hovered {
                pal.row_sel_bg
            } else {
                pal.btn_accent_bg
            }
        } else if hovered {
            pal.btn_hover_bg
        } else {
            pal.btn_bg
        };
        let border = if maximized || hovered {
            pal.border_accent
        } else {
            pal.border_subtle
        };
        let ink = if maximized {
            pal.accent
        } else if hovered {
            pal.ivory
        } else {
            pal.muted
        };
        hud::fill_rect_argb(panel, x, y, w, h, bg);
        hud::stroke_rect_argb(panel, x, y, w, h, s, border);

        let ix = x + 3 * s;
        let iy = y + 3 * s;
        if maximized {
            hud::stroke_rect_argb(panel, ix + 2 * s, iy, 5 * s, 5 * s, s, ink);
            hud::fill_rect_argb(panel, ix, iy + 2 * s, 5 * s, 5 * s, bg);
            hud::stroke_rect_argb(panel, ix, iy + 2 * s, 5 * s, 5 * s, s, ink);
        } else {
            hud::stroke_rect_argb(panel, ix, iy, 7 * s, 7 * s, s, ink);
            hud::fill_rect_argb(panel, ix + s, iy + s, 5 * s, s, ink);
        }
        self.layout.hits.push((rect, HitTarget::ToggleMaximize));
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_dock_button(
        &mut self,
        panel: &mut hud::Panel,
        ox: u32,
        oy: u32,
        x: u32,
        y: u32,
        w: u32,
        h: u32,
        mode: InspectorDock,
        active: bool,
        s: u32,
    ) {
        let pal = self.theme.palette();
        let rect = Rect {
            x: ox + x,
            y: oy + y,
            w,
            h,
        };
        let hovered = self.hover_pos.is_some_and(|(hx, hy)| rect.contains(hx, hy));
        let bg = if active {
            if hovered {
                pal.row_sel_bg
            } else {
                pal.btn_accent_bg
            }
        } else if hovered {
            pal.btn_hover_bg
        } else {
            pal.btn_bg
        };
        let border = if active || hovered {
            pal.border_accent
        } else {
            pal.border_subtle
        };
        let ink = if active {
            pal.accent
        } else if hovered {
            pal.ivory
        } else {
            pal.muted
        };
        hud::fill_rect_argb(panel, x, y, w, h, bg);
        hud::stroke_rect_argb(panel, x, y, w, h, s, border);

        // Minimalist 7x7 geometric dock icon inside the 13x13 button.
        let ix = x + 3 * s;
        let iy = y + 3 * s;
        let iw = 7 * s;
        let ih = 7 * s;
        hud::stroke_rect_argb(panel, ix, iy, iw, ih, s, ink);
        match mode {
            InspectorDock::Left => {
                hud::fill_rect_argb(panel, ix + s, iy + s, 2 * s, 5 * s, ink);
            }
            InspectorDock::Bottom => {
                hud::fill_rect_argb(panel, ix + s, iy + 4 * s, 5 * s, 2 * s, ink);
            }
            InspectorDock::Right => {
                hud::fill_rect_argb(panel, ix + 4 * s, iy + s, 2 * s, 5 * s, ink);
            }
            InspectorDock::Float => {
                hud::fill_rect_argb(panel, ix + 2 * s, iy + 2 * s, 4 * s, 4 * s, bg);
                hud::stroke_rect_argb(panel, ix + 2 * s, iy + 2 * s, 4 * s, 4 * s, s, ink);
                hud::fill_rect_argb(panel, ix + 2 * s, iy + 2 * s, 4 * s, s, ink);
            }
        }
        self.layout.hits.push((rect, HitTarget::SetDock(mode)));
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn draw_button(
        &mut self,
        panel: &mut hud::Panel,
        ox: u32,
        oy: u32,
        x: u32,
        y: u32,
        w: u32,
        h: u32,
        label: &str,
        s: u32,
        accent: bool,
        target: HitTarget,
    ) {
        let pal = self.theme.palette();
        let (cell_w, _) = hud::glyph_cell();
        let rect = Rect {
            x: ox + x,
            y: oy + y,
            w,
            h,
        };
        let hovered = self.hover_pos.is_some_and(|(hx, hy)| rect.contains(hx, hy));
        let bg = if accent {
            if hovered {
                pal.row_sel_bg
            } else {
                pal.btn_accent_bg
            }
        } else if hovered {
            pal.btn_hover_bg
        } else {
            pal.btn_bg
        };
        let border = if accent || hovered {
            pal.border_accent
        } else {
            pal.border_subtle
        };
        let ink = if accent {
            pal.accent
        } else if hovered {
            pal.ivory
        } else {
            pal.text
        };
        hud::fill_rect_argb(panel, x, y, w, h, bg);
        hud::stroke_rect_argb(panel, x, y, w, h, s, border);
        let text_w = (label.len() as u32 * cell_w * s).min(w.saturating_sub(2 * s));
        let tx = x + w.saturating_sub(text_w) / 2;
        let ty = y + h.saturating_sub(7 * s) / 2;
        hud::draw_text_argb(panel, label, tx, ty, s, label.len(), ink);
        self.layout.hits.push((rect, target));
    }
}
