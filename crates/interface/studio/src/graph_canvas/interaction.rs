//! Interactive pointer, pan/zoom, snapped multi-node drag, marquee box-select,
//! knife wire-cut, port/edge hit-testing, and picker/menu controls for [GraphCanvas].

use super::*;

impl GraphCanvas {
    /// Clears any pending single-click timestamp (e.g. when clicking empty canvas).
    pub fn clear_click_history(&mut self) {
        self.last_click = None;
    }

    /// Records a node click and returns `true` when it qualifies as a double-click.
    pub fn record_click(&mut self, id: &str) -> bool {
        let Some(now) = clock_now() else {
            self.last_click = None;
            return false;
        };
        let is_double = self
            .last_click
            .as_ref()
            .is_some_and(|(prev, at)| prev == id && now.since(*at) <= Duration::from_millis(380));
        if is_double {
            self.last_click = None;
        } else {
            self.last_click = Some((id.to_owned(), now));
        }
        is_double
    }

    /// Pans the camera by `(dx_px, dy_px)` in physical pixels.
    pub fn pan_by(&mut self, dx_px: f64, dy_px: f64, scale: u32) {
        let denom = (self.zoom * scale.max(1) as f32).max(MIN_EFF_SCALE) as f64;
        self.cam_x -= (dx_px / denom) as f32;
        self.cam_y -= (dy_px / denom) as f32;
        self.cam_glide = None;
        self.needs_fit = false;
    }

    /// Zooms the camera smoothly around a panel-local cursor coordinate `(lx, ly)`
    /// by discrete mouse-wheel ticks.
    pub fn zoom_at(&mut self, lx: f64, ly: f64, delta_steps: f32, scale: u32) {
        let factor = if delta_steps > 0.0 {
            1.14_f32
        } else {
            1.0 / 1.14
        };
        self.zoom_by_factor(lx, ly, factor, scale);
    }

    /// Zooms the camera continuously around panel-local `(lx, ly)` by a
    /// multiplicative `factor` (e.g. two-finger pinch ratio or trackpad zoom).
    pub fn zoom_by_factor(&mut self, lx: f64, ly: f64, factor: f32, scale: u32) {
        let (vx, vy, vw, vh) = self.viewport;
        if vw == 0 || vh == 0 || !factor.is_finite() || factor <= 0.0 {
            return;
        }
        let s = scale.max(1) as f32;
        let cx = vx as f32 + vw as f32 * 0.5;
        let cy = vy as f32 + vh as f32 * 0.5;
        let old_scale = (self.zoom * s).max(MIN_EFF_SCALE);
        let wx = self.cam_x + (lx as f32 - cx) / old_scale;
        let wy = self.cam_y + (ly as f32 - cy) / old_scale;

        let clamped_factor = factor.clamp(0.5, 2.0);
        self.zoom = (self.zoom * clamped_factor).clamp(MIN_GRAPH_ZOOM, MAX_GRAPH_ZOOM);
        let new_scale = (self.zoom * s).max(MIN_EFF_SCALE);
        self.cam_x = wx - (lx as f32 - cx) / new_scale;
        self.cam_y = wy - (ly as f32 - cy) / new_scale;
        self.cam_glide = None;
        self.needs_fit = false;
    }

    /// Moves a single node's per-mode drag offset (or draft world position) by
    /// `(dx_px, dy_px)` physical pixels.
    pub fn drag_node_by(&mut self, id: &str, dx_px: f64, dy_px: f64, scale: u32) {
        let denom = (self.zoom * scale.max(1) as f32).max(MIN_EFF_SCALE) as f64;
        let dwx = (dx_px / denom) as f32;
        let dwy = (dy_px / denom) as f32;
        if let Some(draft) = self.draft_nodes.iter_mut().find(|d| d.id == id) {
            draft.world_x += dwx;
            draft.world_y += dwy;
            if let Some(it) = self.items.iter_mut().find(|n| n.id == id) {
                it.base_x = draft.world_x;
                it.base_y = draft.world_y;
                it.x = draft.world_x;
                it.y = draft.world_y;
            }
            self.drag_rev = self.drag_rev.wrapping_add(1);
            self.needs_fit = false;
            return;
        }
        let entry = self
            .node_offsets
            .entry((self.mode, id.to_owned()))
            .or_insert((0.0, 0.0));
        entry.0 += dwx;
        entry.1 += dwy;
        if let Some(it) = self.items.iter_mut().find(|n| n.id == id) {
            it.x = it.base_x + entry.0;
            it.y = it.base_y + entry.1;
        }
        self.drag_rev = self.drag_rev.wrapping_add(1);
        self.needs_fit = false;
    }

    /// Moves `primary_id` (and every other node currently in `selected_set` when
    /// `primary_id` is part of a multi-selection) by `(dx_px, dy_px)` physical pixels.
    pub fn drag_nodes_by(&mut self, primary_id: &str, dx_px: f64, dy_px: f64, scale: u32) {
        self.drag_nodes_by_snapped(primary_id, dx_px, dy_px, scale, false);
    }

    /// Moves `primary_id` (and multi-selection) with an unsnapped drag accumulator
    /// so `Alt` 16-unit grid snap and Flow/Seed magnetic alignment guides never
    /// stick or lose small per-frame mouse deltas.
    pub fn drag_nodes_by_snapped(
        &mut self,
        primary_id: &str,
        dx_px: f64,
        dy_px: f64,
        scale: u32,
        snap_grid: bool,
    ) {
        let needs_anchor = !self.node_dragging
            || self.drag_raw_anchor.is_empty()
            || !self
                .drag_raw_anchor
                .iter()
                .any(|(id, _, _)| id == primary_id);
        if needs_anchor {
            self.drag_raw_anchor.clear();
            self.drag_raw_accum = (0.0, 0.0);
            if self.selected_set.len() > 1 && self.selected_set.contains(primary_id) {
                for it in &self.items {
                    if self.selected_set.contains(&it.id) {
                        self.drag_raw_anchor.push((it.id.clone(), it.x, it.y));
                    }
                }
            } else if let Some(it) = self.items.iter().find(|it| it.id == primary_id) {
                self.drag_raw_anchor.push((it.id.clone(), it.x, it.y));
            }
        }
        self.node_dragging = true;
        self.cam_glide = None;

        let Some(&(_, anchor_x, anchor_y)) = self
            .drag_raw_anchor
            .iter()
            .find(|(id, _, _)| id == primary_id)
        else {
            return;
        };
        let Some(p_idx) = self.items.iter().position(|it| it.id == primary_id) else {
            return;
        };
        let pw = self.items[p_idx].w;
        let ph = self.items[p_idx].h;

        let denom = (self.zoom * scale.max(1) as f32).max(MIN_EFF_SCALE) as f64;
        self.drag_raw_accum.0 += (dx_px / denom) as f32;
        self.drag_raw_accum.1 += (dy_px / denom) as f32;

        let raw_x = anchor_x + self.drag_raw_accum.0;
        let raw_y = anchor_y + self.drag_raw_accum.1;
        self.align_guide_x = None;
        self.align_guide_y = None;

        let (mut target_x, mut target_y) = if snap_grid {
            ((raw_x / 16.0).round() * 16.0, (raw_y / 16.0).round() * 16.0)
        } else {
            (raw_x, raw_y)
        };

        let single_card_mode = matches!(self.mode, GraphLayoutMode::Flow | GraphLayoutMode::Seed)
            && self.drag_raw_anchor.len() == 1;
        if single_card_mode {
            let pcx = target_x + pw * 0.5;
            let pcy = target_y + ph * 0.5;
            let snap_tol = if snap_grid { 0.75 } else { 5.0 };
            let mut best_x: Option<(f32, f32)> = None;
            let mut best_y: Option<(f32, f32)> = None;
            for (idx, other) in self.items.iter().enumerate() {
                if idx == p_idx {
                    continue;
                }
                let ocx = other.x + other.w * 0.5;
                let ocy = other.y + other.h * 0.5;
                let dx = (pcx - ocx).abs();
                let dy = (pcy - ocy).abs();
                if dx <= snap_tol && best_x.is_none_or(|(bd, _)| dx < bd) {
                    best_x = Some((dx, ocx));
                }
                if dy <= snap_tol && best_y.is_none_or(|(bd, _)| dy < bd) {
                    best_y = Some((dy, ocy));
                }
            }
            if let Some((_, ocx)) = best_x {
                if !snap_grid {
                    target_x = ocx - pw * 0.5;
                }
                self.align_guide_x = Some(ocx);
            }
            if let Some((_, ocy)) = best_y {
                if !snap_grid {
                    target_y = ocy - ph * 0.5;
                }
                self.align_guide_y = Some(ocy);
            }
        }

        let applied_dx = target_x - anchor_x;
        let applied_dy = target_y - anchor_y;
        let anchors: Vec<(String, f32, f32)> = self.drag_raw_anchor.clone();
        for (id, sx, sy) in anchors {
            let nx = sx + applied_dx;
            let ny = sy + applied_dy;
            if let Some(it) = self.items.iter_mut().find(|n| n.id == id) {
                it.x = nx;
                it.y = ny;
                if it.kind == GraphNodeKind::Draft {
                    it.base_x = nx;
                    it.base_y = ny;
                    if let Some(d) = self.draft_nodes.iter_mut().find(|d| d.id == id) {
                        d.world_x = nx;
                        d.world_y = ny;
                    }
                } else {
                    self.node_offsets
                        .insert((self.mode, id), (nx - it.base_x, ny - it.base_y));
                }
            }
        }
        self.drag_rev = self.drag_rev.wrapping_add(1);
        self.needs_fit = false;
    }

    /// Active marquee box selection rectangle, if currently dragging.
    pub fn box_select(&self) -> Option<BoxSelect> {
        self.box_select
    }

    /// Begins a marquee box selection at panel-local `(lx, ly)`.
    pub fn begin_box_select(&mut self, lx: f64, ly: f64, additive: bool) {
        let (vx, vy, _, _) = self.viewport;
        let cx = (lx as f32) - vx as f32;
        let cy = (ly as f32) - vy as f32;
        self.box_select = Some(BoxSelect {
            start_cx: cx,
            start_cy: cy,
            cur_cx: cx,
            cur_cy: cy,
            additive,
        });
    }

    /// Updates the active marquee box selection corner in panel-local coordinates.
    pub fn update_box_select(&mut self, lx: f64, ly: f64) {
        let (vx, vy, _, _) = self.viewport;
        if let Some(bs) = &mut self.box_select {
            bs.cur_cx = (lx as f32) - vx as f32;
            bs.cur_cy = (ly as f32) - vy as f32;
        }
    }

    /// Finishes the marquee box selection, updating `selected_set` with every
    /// visible node intersecting the rectangle. Returns the number of selected nodes.
    pub fn finish_box_select(&mut self) -> usize {
        let Some(bs) = self.box_select.take() else {
            return self.selected_set.len();
        };
        let x0 = bs.start_cx.min(bs.cur_cx);
        let y0 = bs.start_cy.min(bs.cur_cy);
        let x1 = bs.start_cx.max(bs.cur_cx);
        let y1 = bs.start_cy.max(bs.cur_cy);
        if !bs.additive {
            self.selected_set.clear();
            self.selected = None;
        }
        for hit in &self.static_cache.local_hits {
            let (rx, ry, rw, rh) = hit.rect;
            let hx0 = rx as f32;
            let hy0 = ry as f32;
            let hx1 = (rx + rw) as f32;
            let hy1 = (ry + rh) as f32;
            if hx0 <= x1 && hx1 >= x0 && hy0 <= y1 && hy1 >= y0 {
                self.selected_set.insert(hit.id.clone());
                self.selected = Some(hit.id.clone());
            }
        }
        self.selected_set.len()
    }

    /// Cancels an active marquee box selection without modifying selection.
    pub fn cancel_box_select(&mut self) -> bool {
        self.box_select.take().is_some()
    }

    /// Active `Ctrl+Right-Drag` wire-cut gesture, if tracing across wires.
    pub fn wire_cut(&self) -> Option<&WireCut> {
        self.wire_cut.as_ref()
    }

    /// Begins a knife wire-cut gesture at panel-local `(lx, ly)`.
    pub fn begin_wire_cut(&mut self, lx: f64, ly: f64) {
        let (vx, vy, _, _) = self.viewport;
        let pt = ((lx as f32) - vx as f32, (ly as f32) - vy as f32);
        self.context_menu = None;
        self.picker = None;
        self.wire_cut = Some(WireCut { points: vec![pt] });
    }

    /// Appends a point to the active knife wire-cut stroke.
    pub fn update_wire_cut(&mut self, lx: f64, ly: f64) {
        let (vx, vy, _, _) = self.viewport;
        let pt = ((lx as f32) - vx as f32, (ly as f32) - vy as f32);
        if let Some(wc) = &mut self.wire_cut
            && wc
                .points
                .last()
                .is_none_or(|p| (pt.0 - p.0).hypot(pt.1 - p.1) >= 3.0)
        {
            wc.points.push(pt);
        }
    }

    /// Cancels an active knife wire-cut gesture.
    pub fn cancel_wire_cut(&mut self) -> bool {
        self.wire_cut.take().is_some()
    }

    /// Returns all rendered wires currently crossed by the active knife stroke.
    pub fn wire_cut_intersections(&self) -> Vec<GraphEdgeHit> {
        let Some(wc) = &self.wire_cut else {
            return Vec::new();
        };
        if wc.points.len() < 2 {
            return Vec::new();
        }
        let mut cmin_x = f32::INFINITY;
        let mut cmin_y = f32::INFINITY;
        let mut cmax_x = f32::NEG_INFINITY;
        let mut cmax_y = f32::NEG_INFINITY;
        for &(px, py) in &wc.points {
            cmin_x = cmin_x.min(px);
            cmin_y = cmin_y.min(py);
            cmax_x = cmax_x.max(px);
            cmax_y = cmax_y.max(py);
        }
        let mut hit = Vec::new();
        for edge in &self.static_cache.local_edge_hits {
            if edge.aabb[2] < cmin_x
                || edge.aabb[0] > cmax_x
                || edge.aabb[3] < cmin_y
                || edge.aabb[1] > cmax_y
            {
                continue;
            }
            if polyline_intersects_polyline(&wc.points, &edge.pts) {
                hit.push(edge.clone());
            }
        }
        hit
    }

    /// Currently highlighted wire under a dragged node for drop-on-wire auto-splice.
    pub fn splice_target(&self) -> Option<&GraphEdgeHit> {
        self.splice_target.as_ref()
    }

    /// Clears and returns any active drop-on-wire splice target.
    pub fn take_splice_target(&mut self) -> Option<GraphEdgeHit> {
        self.splice_target.take()
    }

    /// Updates the drop-on-wire splice highlight while dragging a single node `node_id`.
    pub fn update_splice_target(&mut self, node_id: &str) {
        self.splice_target = self.find_splice_candidate(node_id);
    }

    /// Converts panel-local physical coordinates `(lx, ly)` to canvas-local coordinates.
    pub fn panel_to_canvas(&self, lx: u32, ly: u32) -> Option<(u32, u32)> {
        let (vx, vy, vw, vh) = self.viewport;
        if lx < vx || ly < vy || lx >= vx.saturating_add(vw) || ly >= vy.saturating_add(vh) {
            return None;
        }
        Some((lx - vx, ly - vy))
    }

    /// Converts panel-local physical coordinates `(lx, ly)` into graph world coordinates.
    pub fn screen_to_world(&self, lx: f64, ly: f64, scale: u32) -> (f32, f32) {
        let (vx, vy, vw, vh) = self.viewport;
        if vw == 0 || vh == 0 {
            return (self.cam_x, self.cam_y);
        }
        let cx = vx as f32 + vw as f32 * 0.5;
        let cy = vy as f32 + vh as f32 * 0.5;
        let eff = (self.zoom * scale.max(1) as f32).max(MIN_EFF_SCALE);
        (
            self.cam_x + (lx as f32 - cx) / eff,
            self.cam_y + (ly as f32 - cy) / eff,
        )
    }

    /// Hit-tests a panel-local point `(lx, ly)` directly against cached
    /// canvas-local node hit boxes with zero per-frame allocations. In touch
    /// mode, falls back to a finger-padded radius around compact stars/cards.
    pub fn hit_test_node(&self, lx: u32, ly: u32) -> Option<&GraphHit> {
        let (cx, cy) = self.panel_to_canvas(lx, ly)?;
        if let Some(exact) = self.static_cache.local_hits.iter().rev().find(|h| {
            let (rx, ry, rw, rh) = h.rect;
            cx >= rx && cy >= ry && cx < rx.saturating_add(rw) && cy < ry.saturating_add(rh)
        }) {
            return Some(exact);
        }
        if !self.touch_mode {
            return None;
        }
        let pad = 7u32.saturating_mul(self.static_cache.scale.max(1));
        let fx = cx as f32;
        let fy = cy as f32;
        let mut best: Option<(f32, &GraphHit)> = None;
        for h in self.static_cache.local_hits.iter().rev() {
            let (rx, ry, rw, rh) = h.rect;
            let x0 = rx.saturating_sub(pad);
            let y0 = ry.saturating_sub(pad);
            let x1 = rx.saturating_add(rw).saturating_add(pad);
            let y1 = ry.saturating_add(rh).saturating_add(pad);
            if cx >= x0 && cy >= y0 && cx < x1 && cy < y1 {
                let mid_x = rx as f32 + rw as f32 * 0.5;
                let mid_y = ry as f32 + rh as f32 * 0.5;
                let d2 = (fx - mid_x).powi(2) + (fy - mid_y).powi(2);
                if best.is_none_or(|(bd, _)| d2 < bd) {
                    best = Some((d2, h));
                }
            }
        }
        best.map(|(_, h)| h)
    }

    /// Hit-tests a panel-local point `(lx, ly)` against rendered port sockets
    /// (`Flow` / `Seed` cards and `Nebula` / `Ring` orbital satellites) using
    /// an adaptive mouse or finger-touch radius for smooth wiring.
    pub fn hit_test_port(&self, lx: u32, ly: u32, scale: u32) -> Option<&GraphPortHit> {
        let (cx, cy) = self.panel_to_canvas(lx, ly)?;
        let fx = cx as f32;
        let fy = cy as f32;
        let base_r = if self.touch_mode { 18.0 } else { 9.5 };
        let max_r = (base_r * scale.max(1) as f32).max(base_r);
        let max_d2 = max_r * max_r;
        let mut best: Option<(f32, &GraphPortHit)> = None;
        for p in &self.static_cache.local_port_hits {
            let dx = fx - p.cx;
            let dy = fy - p.cy;
            let d2 = dx * dx + dy * dy;
            if d2 <= max_d2 && best.is_none_or(|(bd, _)| d2 < bd) {
                best = Some((d2, p));
            }
        }
        best.map(|(_, hit)| hit)
    }

    /// Hit-tests a panel-local point `(lx, ly)` against rendered port-to-port
    /// wire curves across all 4 layout modes using O(1) AABB rejection first.
    pub fn hit_test_edge(&self, lx: u32, ly: u32, scale: u32) -> Option<&GraphEdgeHit> {
        let (cx, cy) = self.panel_to_canvas(lx, ly)?;
        let fx = cx as f32;
        let fy = cy as f32;
        let base_r = if self.touch_mode { 14.0 } else { 6.5 };
        let max_r = (base_r * scale.max(1) as f32).max(base_r);
        let max_d2 = max_r * max_r;
        let mut best: Option<(f32, &GraphEdgeHit)> = None;
        for e in &self.static_cache.local_edge_hits {
            if fx < e.aabb[0] - max_r
                || fx > e.aabb[2] + max_r
                || fy < e.aabb[1] - max_r
                || fy > e.aabb[3] + max_r
            {
                continue;
            }
            for win in e.pts.windows(2) {
                let d2 = point_to_segment_dist2(fx, fy, win[0], win[1]);
                if d2 <= max_d2 && best.is_none_or(|(bd, _)| d2 < bd) {
                    best = Some((d2, e));
                }
            }
        }
        best.map(|(_, hit)| hit)
    }

    /// Currently hovered port socket, if any.
    pub fn hovered_port(&self) -> Option<&GraphPortHit> {
        self.hovered_port.as_ref()
    }

    /// Updates hovered port socket; returns `true` when hover changed.
    pub fn set_hovered_port(&mut self, next: Option<GraphPortHit>) -> bool {
        let same = match (&self.hovered_port, &next) {
            (None, None) => true,
            (Some(a), Some(b)) => {
                a.node_id == b.node_id && a.port == b.port && a.direction == b.direction
            }
            _ => false,
        };
        if !same {
            self.hovered_port = next;
            true
        } else {
            false
        }
    }

    /// Currently hovered wire, if any.
    pub fn hovered_edge(&self) -> Option<&GraphEdgeHit> {
        self.hovered_edge.as_ref()
    }

    /// Updates hovered wire; returns `true` when hover changed.
    pub fn set_hovered_edge(&mut self, next: Option<GraphEdgeHit>) -> bool {
        let same = match (&self.hovered_edge, &next) {
            (None, None) => true,
            (Some(a), Some(b)) => {
                a.from_node == b.from_node
                    && a.from_port == b.from_port
                    && a.to_node == b.to_node
                    && a.to_port == b.to_port
            }
            _ => false,
        };
        if !same {
            self.hovered_edge = next;
            true
        } else {
            false
        }
    }

    /// Active wire drag state, if the user is dragging a wire from a socket.
    pub fn wire_drag(&self) -> Option<&WireDrag> {
        self.wire_drag.as_ref()
    }

    /// Starts dragging a new wire from port socket `port`.
    pub fn begin_wire_drag(&mut self, port: GraphPortHit) {
        self.context_menu = None;
        self.picker = None;
        self.wire_drag = Some(WireDrag {
            anchor_node: port.node_id,
            anchor_port: port.port,
            anchor_ty: port.ty,
            anchor_norm_ty: port.norm_ty,
            anchor_dir: port.direction,
            anchor_is_draft: port.is_draft,
            start_cx: port.cx,
            start_cy: port.cy,
            cursor_cx: port.cx,
            cursor_cy: port.cy,
            snap_target: None,
        });
    }

    /// Updates active wire drag cursor in panel-local coordinates and snaps
    /// magnetically to any compatible opposite-direction socket within reach.
    pub fn update_wire_drag(&mut self, lx: f64, ly: f64, scale: u32) {
        let (vx, vy, _, _) = self.viewport;
        let cx = (lx as f32) - vx as f32;
        let cy = (ly as f32) - vy as f32;
        let snap_mult = if self.touch_mode {
            24.0
        } else if matches!(self.mode, GraphLayoutMode::Nebula | GraphLayoutMode::Ring) {
            18.0
        } else {
            16.0
        };
        let snap_r = (snap_mult * scale.max(1) as f32).max(snap_mult);
        let snap_d2 = snap_r * snap_r;

        let Some(ref drag) = self.wire_drag else {
            return;
        };
        let wanted_dir = match drag.anchor_dir {
            PortDirection::Output => PortDirection::Input,
            PortDirection::Input => PortDirection::Output,
        };
        let mut best: Option<(f32, GraphPortHit)> = None;
        for p in &self.static_cache.local_port_hits {
            if p.direction != wanted_dir {
                continue;
            }
            if p.node_id == drag.anchor_node {
                // Allow self-loop magnetic snap on both committed live nodes and
                // draft nodes to form `<~` temporal state feedback loops
                // (e.g. `paint.strokes -> paint.prev`).
                let can_self_loop = (drag.anchor_is_draft && p.is_draft)
                    || (!drag.anchor_is_draft
                        && !p.is_draft
                        && (p.direction != PortDirection::Input || p.bound));
                if !can_self_loop {
                    continue;
                }
            }
            if !field_types_compatible(&drag.anchor_norm_ty, &p.norm_ty) {
                continue;
            }
            let dx = cx - p.cx;
            let dy = cy - p.cy;
            let d2 = dx * dx + dy * dy;
            if d2 <= snap_d2 && best.as_ref().is_none_or(|(bd, _)| d2 < *bd) {
                best = Some((d2, p.clone()));
            }
        }
        if let Some(ref mut drag) = self.wire_drag {
            drag.cursor_cx = cx;
            drag.cursor_cy = cy;
            drag.snap_target = best.map(|(_, p)| p);
        }
    }

    /// Completes and takes the active wire drag session.
    pub fn take_wire_drag(&mut self) -> Option<WireDrag> {
        self.wire_drag.take()
    }

    /// Cancels an active wire drag session, returning `true` if one was active.
    pub fn cancel_wire_drag(&mut self) -> bool {
        self.wire_drag.take().is_some()
    }

    /// Active searchable Node Picker overlay, if open.
    pub fn picker(&self) -> Option<&NodePicker> {
        self.picker.as_ref()
    }

    /// Mutable access to the active Node Picker overlay.
    pub fn picker_mut(&mut self) -> Option<&mut NodePicker> {
        self.picker.as_mut()
    }

    /// Opens the searchable Node Picker at canvas-local `(cx, cy)` and world
    /// placement `(wx, wy)`, optionally carrying a dragged wire context.
    /// Uses the cached + background-prewarmed Catalog index so opening never stalls
    /// and preserves the user's active visual mode (`Nebula`, `Ring`, `Flow`, or `Seed`).
    pub fn open_picker(
        &mut self,
        session: &entelechy_session::Session,
        cx: u32,
        cy: u32,
        world_pos: (f32, f32),
        wire_ctx: Option<WireSpawnContext>,
    ) {
        self.context_menu = None;
        self.wire_drag = None;
        self.box_select = None;
        self.wire_cut = None;
        let (entries, loading) = self.catalog_index.snapshot_entries(session);
        self.picker = Some(NodePicker::from_entries(
            entries, loading, cx, cy, world_pos, wire_ctx,
        ));
    }

    /// Opens the searchable Node Picker centered inside the canvas viewport.
    pub fn open_picker_centered(&mut self, session: &entelechy_session::Session) {
        let (_, _, vw, vh) = self.viewport;
        let cx = vw / 2;
        let cy = vh / 3;
        let world_pos = (self.cam_x - 60.0, self.cam_y - 18.0);
        self.open_picker(session, cx, cy, world_pos, None);
    }

    /// Closes the Node Picker overlay, returning `true` if it was open.
    pub fn close_picker(&mut self) -> bool {
        self.picker.take().is_some()
    }

    /// Active right-click Context Menu overlay, if open.
    pub fn context_menu(&self) -> Option<&GraphContextMenu> {
        self.context_menu.as_ref()
    }

    /// Mutable access to the active right-click Context Menu overlay.
    pub fn context_menu_mut(&mut self) -> Option<&mut GraphContextMenu> {
        self.context_menu.as_mut()
    }

    /// Opens a lightweight right-click Context Menu over the canvas.
    pub fn open_context_menu(&mut self, menu: GraphContextMenu) {
        self.picker = None;
        self.wire_drag = None;
        self.context_menu = Some(menu);
    }

    /// Closes the active right-click Context Menu, returning `true` if open.
    pub fn close_context_menu(&mut self) -> bool {
        self.context_menu.take().is_some()
    }

    /// Returns cached canvas-local port socket hit anchors from the last render.
    pub fn local_port_hits(&self) -> &[GraphPortHit] {
        &self.static_cache.local_port_hits
    }

    /// Returns cached canvas-local edge hit polylines from the last render.
    pub fn local_edge_hits(&self) -> &[GraphEdgeHit] {
        &self.static_cache.local_edge_hits
    }

    /// Sets the active case-insensitive node search filter on the canvas.
    pub fn set_search_query(&mut self, query: &str) -> bool {
        let next = query.trim().to_lowercase();
        if self.search_query == next {
            return false;
        }
        self.search_query = next;
        self.static_cache.key = None;
        true
    }

    /// Returns true if visible item `it` matches lowercase `query`.
    pub(super) fn item_matches_query(it: &GraphItem, query_lower: &str) -> bool {
        if query_lower.is_empty() {
            return false;
        }
        it.id.to_lowercase().contains(query_lower)
            || it.label.to_lowercase().contains(query_lower)
            || it.sub.to_lowercase().contains(query_lower)
            || it.kernel.to_lowercase().contains(query_lower)
    }

    /// Returns ordered IDs of graph nodes (including children inside folded
    /// subgraphs), inputs, and outputs matching `query`.
    pub fn search_matches(
        &mut self,
        session: &entelechy_session::Session,
        query: &str,
    ) -> Vec<String> {
        let q = query.trim().to_lowercase();
        if q.is_empty() {
            return Vec::new();
        }
        self.sync_layout(session);
        let mut out = Vec::new();
        let mut seen = BTreeSet::new();
        if let Some(graph) = session.graph() {
            for node in &graph.nodes {
                let id = node.id.to_string();
                let kernel = node.kernel.to_string();
                if (id.to_lowercase().contains(&q) || kernel.to_lowercase().contains(&q))
                    && seen.insert(id.clone())
                {
                    out.push(id);
                }
            }
        }
        for it in &self.items {
            if Self::item_matches_query(it, &q) && seen.insert(it.id.clone()) {
                out.push(it.id.clone());
            }
        }
        out
    }

    /// Selects `id` (auto-expanding its folded subgraph if needed) and smoothly
    /// centers the graph camera on it at a legible zoom level.
    pub fn focus_node(&mut self, session: &entelechy_session::Session, id: &str) -> bool {
        self.sync_layout(session);
        if !self.items.iter().any(|it| it.id == id)
            && let Some(pfx) = subgraph_prefix(id)
            && self.collapsed_groups.contains(pfx)
        {
            self.expand_group(pfx);
            self.sync_layout(session);
        }
        let Some(it) = self.items.iter().find(|it| it.id == id) else {
            return false;
        };
        let cx = it.x + it.w * 0.5;
        let cy = it.y + it.h * 0.5;
        self.selected = Some(id.to_owned());
        self.cam_x = cx;
        self.cam_y = cy;
        if self.zoom < 0.72 {
            self.zoom = 0.72;
        }
        self.needs_fit = false;
        self.static_cache.key = None;
        true
    }

    /// Returns the most recently laid-out items (useful for tests & inspection).
    pub fn items(&self) -> &[GraphItem] {
        &self.items
    }

    /// Returns the most recently built edges.
    pub fn edges(&self) -> &[GraphEdge] {
        &self.edges
    }

    /// Returns cached canvas-local node hit boxes from the last render.
    pub fn local_hits(&self) -> &[GraphHit] {
        &self.static_cache.local_hits
    }

    #[cfg(test)]
    pub(crate) fn backdrop_rebuilds(&self) -> u64 {
        self.static_cache.backdrop_rebuilds
    }

    pub(super) fn invalidate_caches(&mut self) {
        self.static_cache.backdrop_key = None;
        self.static_cache.key = None;
    }
}

pub(super) fn point_to_segment_dist2(px: f32, py: f32, a: (f32, f32), b: (f32, f32)) -> f32 {
    let vx = b.0 - a.0;
    let vy = b.1 - a.1;
    let len2 = vx * vx + vy * vy;
    if len2 <= 1e-6 {
        let dx = px - a.0;
        let dy = py - a.1;
        return dx * dx + dy * dy;
    }
    let t = (((px - a.0) * vx + (py - a.1) * vy) / len2).clamp(0.0, 1.0);
    let qx = a.0 + t * vx;
    let qy = a.1 + t * vy;
    let dx = px - qx;
    let dy = py - qy;
    dx * dx + dy * dy
}

fn segments_intersect(a: (f32, f32), b: (f32, f32), c: (f32, f32), d: (f32, f32)) -> bool {
    let min_ax = a.0.min(b.0);
    let max_ax = a.0.max(b.0);
    let min_ay = a.1.min(b.1);
    let max_ay = a.1.max(b.1);
    let min_cx = c.0.min(d.0);
    let max_cx = c.0.max(d.0);
    let min_cy = c.1.min(d.1);
    let max_cy = c.1.max(d.1);
    if max_ax < min_cx || max_cx < min_ax || max_ay < min_cy || max_cy < min_ay {
        return false;
    }
    let cross = |o: (f32, f32), p: (f32, f32), q: (f32, f32)| -> f32 {
        (p.0 - o.0) * (q.1 - o.1) - (p.1 - o.1) * (q.0 - o.0)
    };
    let d1 = cross(a, b, c);
    let d2 = cross(a, b, d);
    let d3 = cross(c, d, a);
    let d4 = cross(c, d, b);
    let sep_ab = (d1 > 0.0 && d2 > 0.0) || (d1 < 0.0 && d2 < 0.0);
    let sep_cd = (d3 > 0.0 && d4 > 0.0) || (d3 < 0.0 && d4 < 0.0);
    !sep_ab && !sep_cd
}

fn polyline_intersects_polyline(a: &[(f32, f32)], b: &[(f32, f32)]) -> bool {
    for wa in a.windows(2) {
        for wb in b.windows(2) {
            if segments_intersect(wa[0], wa[1], wb[0], wb[1]) {
                return true;
            }
        }
    }
    false
}
