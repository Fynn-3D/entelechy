//! `SESSION` tab rendering: unified Human x AI co-creation stream, live
//! Creation Protocol / MCP door, clickable AI op detail card, on-demand
//! autocomplete popup, and sticky command / JSON input box.

mod side_pane;
mod solve_card;
mod stream_pane;

use entelechy_session::Session;
use entelechy_stage::hud;

use super::helpers::{ghost_suffix, wrap_text_cols};
use super::icons::{StudioIcon, draw_icon};
use super::render::{blend_rect_argb, draw_tapered_h, draw_tapered_v};
use super::{
    CollapsedEdgeSide, HitTarget, Inspector, InspectorFrameInfo, PaneCollapse, Rect, SplitterKind,
};
pub(super) fn compact_one_line(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len().min(160));
    let mut prev_space = true;
    for ch in raw.chars() {
        if ch == '*' || ch == '`' {
            continue;
        }
        if ch.is_whitespace() {
            if !prev_space {
                out.push(' ');
                prev_space = true;
            }
        } else {
            out.push(ch);
            prev_space = false;
        }
        if out.chars().count() >= 140 {
            break;
        }
    }
    out.trim().to_owned()
}

pub(super) fn is_agent_working_phase(progress: Option<&str>) -> bool {
    let Some(p) = progress else {
        return false;
    };
    if let Some(last_phase) = p
        .lines()
        .rev()
        .map(str::trim)
        .find(|l| l.starts_with("working:") || l.starts_with("thinking:"))
    {
        return last_phase.starts_with("working:");
    }
    p.contains("writing")
        || p.contains("replying")
        || p.contains("trial")
        || p.contains("tuning")
        || p.contains("shadow")
        || p.contains("repairing")
}

impl Inspector {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn render_session_tab(
        &mut self,
        panel: &mut hud::Panel,
        session: &Session,
        info: &InspectorFrameInfo,
        ox: u32,
        oy: u32,
        body_y: u32,
        body_h: u32,
        width: u32,
        s: u32,
    ) {
        let pal = self.theme.palette();
        let (cell_w, _) = hud::glyph_cell();
        let char_w = cell_w * s;
        let pad_x = 10 * s;
        let inner_w = width.saturating_sub(pad_x * 2);

        self.session_ui.cached_online_agents = info.protocol.online_agents.clone();
        let show_popup = self.cmd_popup_visible();
        if show_popup {
            self.session_ui.cmd_suggestions = crate::cmd::CommandPalette::default()
                .suggest_with_agents(
                    &self.session_ui.cmd_input,
                    session,
                    &self.session_ui.cached_online_agents,
                );
            if self.session_ui.cmd_suggestions.is_empty() {
                self.session_ui.cmd_selected = 0;
                self.session_ui.cmd_suggest_scroll = 0;
            } else {
                self.session_ui.cmd_selected = self
                    .session_ui
                    .cmd_selected
                    .min(self.session_ui.cmd_suggestions.len() - 1);
            }
        } else {
            self.session_ui.cmd_suggestions.clear();
            self.session_ui.cmd_selected = 0;
            self.session_ui.cmd_suggest_scroll = 0;
            self.layout.visible_cmd_suggestions = 0;
        }

        // ---- Top single-row Co-Creation Door toolbar: [● :7788] ... [copy mcp / serve :7788] [?] [clr] ----
        let bar_y = body_y + 4 * s;
        let bar_h = 12 * s;
        let icon_w = 13 * s;
        let clr_x = pad_x + inner_w.saturating_sub(icon_w);
        let help_x = clr_x.saturating_sub(icon_w + 3 * s);
        self.draw_icon_button(
            panel,
            ox,
            oy,
            help_x,
            bar_y,
            icon_w,
            bar_h,
            StudioIcon::Help,
            s,
            false,
            HitTarget::CmdHelp,
        );
        self.draw_icon_button(
            panel,
            ox,
            oy,
            clr_x,
            bar_y,
            icon_w,
            bar_h,
            StudioIcon::Clear,
            s,
            false,
            HitTarget::CmdClear,
        );

        let stage_st = session.stage_status();
        let multi_universe = stage_st.total_branches >= 2;
        let head_branch = session.multiverse_head().and_then(|(b, ..)| b);
        let focused_u_owned = head_branch
            .or(stage_st.focused_branch.as_deref())
            .or(self.session_ui.universe.as_deref())
            .unwrap_or("main")
            .to_owned();
        let focused_u = focused_u_owned.as_str();
        let filter_by_universe = multi_universe && !self.session_ui.scope_all;

        let door_btn_right = help_x.saturating_sub(4 * s);
        let (door_label, door_icon, door_target) = if info.protocol.serving {
            if info.protocol.attach_command().is_some() {
                ("mcp", StudioIcon::Copy, HitTarget::CopyMcp)
            } else {
                ("listen", StudioIcon::Signal, HitTarget::StartServe)
            }
        } else {
            ("serve :7788", StudioIcon::Signal, HitTarget::StartServe)
        };
        let door_w = (door_label.len() as u32 * cell_w + 17) * s;
        let door_x = door_btn_right.saturating_sub(door_w);
        self.draw_icon_label_button(
            panel,
            ox,
            oy,
            door_x,
            bar_y,
            door_w,
            bar_h,
            door_icon,
            Some(door_label),
            s,
            true,
            door_target,
        );

        // Multi-universe SESSION scope toggle pill: `[vfx-ice]` (focused) <-> `[all]`.
        let status_right_edge = if multi_universe {
            let scope_label = if self.session_ui.scope_all {
                "all".to_owned()
            } else {
                let mut short = String::new();
                for ch in focused_u.chars().take(10) {
                    short.push(ch);
                }
                short
            };
            let scope_cols = hud::str_display_cols(&scope_label).max(3) as u32;
            let scope_w = (scope_cols * cell_w + 17) * s;
            let scope_x = door_x.saturating_sub(scope_w + 4 * s);
            self.draw_icon_label_button(
                panel,
                ox,
                oy,
                scope_x,
                bar_y,
                scope_w,
                bar_h,
                StudioIcon::Universe,
                Some(&scope_label),
                s,
                !self.session_ui.scope_all,
                HitTarget::ToggleSessionScope,
            );
            scope_x
        } else {
            door_x
        };

        let has_online_agent = !info.protocol.online_agents.is_empty();
        let dot_col = if info.protocol.busy_agent.is_some() {
            pal.accent
        } else if has_online_agent {
            pal.ok
        } else if info.protocol.serving {
            pal.secondary
        } else {
            pal.muted
        };
        hud::fill_rect_argb(panel, pad_x, bar_y + 4 * s, 4 * s, 4 * s, dot_col);
        let agent_suffix = if let Some(busy) = &info.protocol.busy_agent {
            let secs = info.protocol.busy_elapsed_s.unwrap_or(0);
            format!(" · @{busy} {secs}s")
        } else if let Some(first) = info.protocol.online_agents.first() {
            if info.protocol.online_agents.len() > 1 {
                format!(" · @{first} +{}", info.protocol.online_agents.len() - 1)
            } else {
                format!(" · @{first}")
            }
        } else if info.protocol.agent_running {
            " · agent starting".to_owned()
        } else if self.session_ui.protocol_seq > 0 {
            format!(" · {}ai", self.session_ui.protocol_seq)
        } else {
            String::new()
        };
        let status_txt = match &info.protocol.listen_addr {
            Some(addr) => {
                let port = addr.rsplit(':').next().unwrap_or(addr.as_str());
                format!(":{port}{agent_suffix}")
            }
            None if info.protocol.serving => format!("stdio{agent_suffix}"),
            None => "offline".to_owned(),
        };
        let status_x = pad_x + 8 * s;
        let status_cols =
            (status_right_edge.saturating_sub(status_x + 4 * s) / char_w).max(4) as usize;
        hud::draw_text_argb(
            panel,
            &status_txt,
            status_x,
            bar_y + 2 * s,
            s,
            status_cols,
            if info.protocol.serving {
                pal.ivory
            } else {
                pal.muted
            },
        );

        // ---- Vertical budget: unified stream + optional detail OR typing popup + live working strip + sticky input ----
        let active_mentions_count = info
            .mentions
            .iter()
            .filter(|m| {
                m.role == entelechy_stage::attention::MentionRole::Human
                    && matches!(
                        m.status,
                        entelechy_stage::attention::MentionStatus::Working
                            | entelechy_stage::attention::MentionStatus::Pending
                    )
            })
            .count();
        let input_h = 18 * s;
        let input_y = body_y + body_h.saturating_sub(input_h + 4 * s);
        let working_banner_info = info
            .mentions
            .iter()
            .rev()
            .find(|m| {
                m.role == entelechy_stage::attention::MentionRole::Human
                    && matches!(
                        m.status,
                        entelechy_stage::attention::MentionStatus::Working
                            | entelechy_stage::attention::MentionStatus::Pending
                    )
                    && m.universe
                        .as_deref()
                        .unwrap_or("main")
                        .eq_ignore_ascii_case(focused_u)
            })
            .or_else(|| {
                info.mentions.iter().rev().find(|m| {
                    m.role == entelechy_stage::attention::MentionRole::Human
                        && matches!(
                            m.status,
                            entelechy_stage::attention::MentionStatus::Working
                                | entelechy_stage::attention::MentionStatus::Pending
                        )
                })
            });
        self.session_ui.has_working_agent = working_banner_info.is_some();
        let working_h = if working_banner_info.is_some() {
            16 * s
        } else {
            0
        };
        let working_y = input_y.saturating_sub(working_h + if working_h > 0 { 4 * s } else { 0 });

        // ---- Optional Live Multiverse Branch Director Ribbon (when >= 2 branches) ----
        let all_branches = session.multiverse_branches();
        let ribbon_h = if all_branches.len() >= 2 { 15 * s } else { 0 };
        if ribbon_h > 0 {
            let rib_y = bar_y + bar_h + 3 * s;
            let rib_h = 12 * s;
            blend_rect_argb(
                panel,
                pad_x,
                rib_y,
                inner_w,
                rib_h,
                crate::theme::scale_alpha(pal.card_bg, 2, 5),
            );
            let mut right_edge = pad_x + inner_w.saturating_sub(2 * s);
            let comparing = info.compare_branches.is_some();
            if comparing {
                let swap_w = (4 * cell_w + 10) * s;
                right_edge = right_edge.saturating_sub(swap_w);
                self.draw_icon_label_button(
                    panel,
                    ox,
                    oy,
                    right_edge,
                    rib_y,
                    swap_w,
                    rib_h,
                    StudioIcon::Reset,
                    Some("swap"),
                    s,
                    false,
                    HitTarget::SessionSwapCompare,
                );
                right_edge = right_edge.saturating_sub(3 * s);
            }
            let sibling = all_branches
                .iter()
                .find(|b| b.as_str() != focused_u)
                .cloned();
            let cmp_lbl = if comparing { "A|B on" } else { "A|B" };
            let cmp_w = (cmp_lbl.len() as u32 * cell_w + 17) * s;
            right_edge = right_edge.saturating_sub(cmp_w);
            let cmp_target = if comparing {
                None
            } else {
                sibling.map(|b| (focused_u.to_owned(), b))
            };
            self.draw_icon_label_button(
                panel,
                ox,
                oy,
                right_edge,
                rib_y,
                cmp_w,
                rib_h,
                StudioIcon::Universe,
                Some(cmp_lbl),
                s,
                comparing,
                HitTarget::SessionToggleCompare(cmp_target),
            );

            // Clickable branch pills left-to-right up to `right_edge`, with `+N` overflow pill.
            let mut bx = pad_x + 3 * s;
            let limit_x = right_edge.saturating_sub(4 * s);
            let mut shown_branches = 0usize;
            for (idx, br) in all_branches.iter().enumerate() {
                let is_head = br.as_str() == focused_u;
                let in_cmp = info
                    .compare_branches
                    .as_ref()
                    .is_some_and(|(a, b)| a == br || b == br);
                let mut short = String::new();
                for ch in br.chars().take(12) {
                    short.push(ch);
                }
                let reserve_more = if idx + 1 < all_branches.len() {
                    22 * s
                } else {
                    0
                };
                let pw = (hud::str_display_cols(&short).max(2) as u32 * cell_w + 10 * s)
                    .min(limit_x.saturating_sub(bx));
                if bx + pw + reserve_more > limit_x || pw < 16 * s {
                    break;
                }
                let brect = Rect {
                    x: ox + bx,
                    y: oy + rib_y,
                    w: pw,
                    h: rib_h,
                };
                let hov = self
                    .hover_pos
                    .is_some_and(|(hx, hy)| brect.contains(hx, hy));
                let bg = if is_head {
                    crate::theme::scale_alpha(pal.row_sel_bg, 5, 6)
                } else if hov {
                    crate::theme::scale_alpha(pal.row_hover_bg, 3, 4)
                } else {
                    crate::theme::scale_alpha(pal.btn_bg, 1, 3)
                };
                blend_rect_argb(panel, bx, rib_y, pw, rib_h, bg);
                if is_head || in_cmp {
                    draw_tapered_h(
                        panel,
                        bx + s,
                        rib_y + rib_h.saturating_sub(s),
                        pw.saturating_sub(2 * s),
                        s,
                        if is_head { pal.accent } else { pal.secondary },
                    );
                }
                let cols = (pw.saturating_sub(8 * s) / char_w).max(2) as usize;
                hud::draw_text_argb(
                    panel,
                    &short,
                    bx + 4 * s,
                    rib_y + 2 * s,
                    s,
                    cols,
                    if is_head {
                        pal.accent
                    } else if in_cmp || hov {
                        pal.ivory
                    } else {
                        pal.text
                    },
                );
                self.layout
                    .hits
                    .push((brect, HitTarget::SessionFocusBranch(br.clone())));
                bx += pw + 3 * s;
                shown_branches += 1;
            }
            let hidden = all_branches.len().saturating_sub(shown_branches);
            if hidden > 0 && bx + 14 * s <= limit_x {
                let more = format!("+{hidden}");
                hud::draw_text_argb(
                    panel,
                    &more,
                    bx + 2 * s,
                    rib_y + 2 * s,
                    s,
                    more.len(),
                    pal.muted,
                );
            }
        }

        // ---- Optional Frosted Multiverse x Adjoint Solve Basin Card ----
        let solve_y = bar_y + bar_h + ribbon_h + 3 * s;
        let max_solve_h = working_y.saturating_sub(solve_y + 52 * s);
        let solve_card_h = self.render_session_solve_card(
            panel,
            session,
            focused_u,
            &all_branches,
            ox,
            oy,
            pad_x,
            solve_y,
            inner_w,
            max_solve_h,
            cell_w,
            char_w,
            s,
        );
        let stream_y = bar_y + bar_h + ribbon_h + solve_card_h + 4 * s;
        draw_tapered_h(
            panel,
            pad_x,
            stream_y.saturating_sub(2 * s),
            inner_w,
            s,
            crate::theme::scale_alpha(pal.muted, 1, 8),
        );
        let avail_h = working_y.saturating_sub(stream_y + 4 * s);
        let tray_hdr_h = 10 * s;
        let sug_row_h = 11 * s;

        let popup_active = show_popup && !self.session_ui.cmd_suggestions.is_empty();
        let selected_ev = if popup_active {
            None
        } else {
            self.session_ui
                .selected_event
                .and_then(|seq| {
                    self.session_ui
                        .protocol_events
                        .iter()
                        .find(|e| e.seq == seq)
                })
                .cloned()
        };
        let selected_mention = if popup_active || selected_ev.is_some() {
            None
        } else {
            self.session_ui
                .selected_mention
                .and_then(|id| info.mentions.iter().find(|m| m.id == id))
                .cloned()
        };
        let has_detail = selected_ev.is_some() || selected_mention.is_some();
        let row_h = 12 * s;
        let side_by_side = width >= 560 * s && (popup_active || has_detail);
        let col_gap = 10 * s;
        let edge_t = 8 * s;
        let edge_gap = 2 * s;
        let (show_stream, stream_x, stream_w, show_side, side_x, side_w) = if side_by_side {
            match self.session_ui.collapse {
                PaneCollapse::First => {
                    self.draw_collapsed_pane_edge(
                        panel,
                        ox,
                        oy,
                        pad_x,
                        stream_y,
                        edge_t,
                        avail_h,
                        CollapsedEdgeSide::Left,
                        false,
                        HitTarget::SplitterFold {
                            kind: SplitterKind::Session,
                            side: PaneCollapse::None,
                        },
                        s,
                    );
                    let rx = pad_x + edge_t + edge_gap;
                    let rw = inner_w.saturating_sub(edge_t + edge_gap);
                    (false, pad_x, 0, true, rx, rw)
                }
                PaneCollapse::Second => {
                    let sw = inner_w.saturating_sub(edge_t + edge_gap).max(120 * s);
                    self.draw_collapsed_pane_edge(
                        panel,
                        ox,
                        oy,
                        pad_x + sw + edge_gap,
                        stream_y,
                        edge_t,
                        avail_h,
                        CollapsedEdgeSide::Right,
                        has_detail || popup_active,
                        HitTarget::SplitterFold {
                            kind: SplitterKind::Session,
                            side: PaneCollapse::None,
                        },
                        s,
                    );
                    (true, pad_x, sw, false, pad_x, 0)
                }
                PaneCollapse::None => {
                    let usable = inner_w.saturating_sub(col_gap);
                    self.layout.split_span = usable;
                    let min_s = 160 * s;
                    let max_s = usable.saturating_sub(150 * s).max(min_s);
                    let sw = ((usable as f32 * self.dock_geom.session_split_ratio).round() as u32)
                        .clamp(min_s, max_s);
                    let rw = usable.saturating_sub(sw);
                    self.draw_pane_splitter(
                        panel,
                        ox,
                        oy,
                        pad_x + sw,
                        stream_y,
                        col_gap,
                        avail_h,
                        true,
                        SplitterKind::Session,
                        s,
                    );
                    (true, pad_x, sw, true, pad_x + sw + col_gap, rw)
                }
            }
        } else {
            (true, pad_x, inner_w, true, pad_x, inner_w)
        };

        let min_stream_h = 4 * row_h + 8 * s;
        let max_detail_h = if side_by_side {
            avail_h
        } else {
            avail_h.saturating_sub(min_stream_h + 4 * s)
        };
        let detail_line_h = 10 * s;
        let detail_cols = (side_w.saturating_sub(14 * s) / char_w).max(12) as usize;
        let is_live_mention = selected_mention.as_ref().is_some_and(|m| {
            m.role == entelechy_stage::attention::MentionRole::Human
                && matches!(
                    m.status,
                    entelechy_stage::attention::MentionStatus::Pending
                        | entelechy_stage::attention::MentionStatus::Working
                )
        });
        let detail_all_lines: Vec<String> = if let Some(ev) = &selected_ev {
            let msg = if ev.summary.is_empty() {
                if ev.ok { "ok" } else { "error" }
            } else {
                ev.summary.as_str()
            };
            let mut all_lines = Vec::new();
            for logical in msg.lines() {
                let cont = if logical.starts_with("> ") { "  " } else { "" };
                all_lines.extend(wrap_text_cols(logical, detail_cols, cont));
            }
            if all_lines.is_empty() {
                all_lines.push(if ev.ok { "ok" } else { "error" }.to_owned());
            }
            all_lines
        } else if let Some(m) = &selected_mention {
            let mut all_lines = Vec::new();
            let raw_body = if is_live_mention {
                match m.progress.as_deref() {
                    Some(prog) => prog.strip_prefix("working: replying\n").unwrap_or(prog),
                    None => "thinking: waiting for agent...",
                }
            } else {
                m.text.as_str()
            };
            for logical in raw_body.lines() {
                if logical.trim().is_empty() {
                    all_lines.push(String::new());
                } else {
                    let cont = if logical.starts_with("> ") { "  " } else { "" };
                    all_lines.extend(wrap_text_cols(logical, detail_cols, cont));
                }
            }
            if all_lines.is_empty() {
                all_lines.push(String::new());
            }
            all_lines
        } else {
            Vec::new()
        };
        let detail_h = if has_detail {
            if side_by_side {
                avail_h
            } else {
                let cap_lines =
                    ((max_detail_h.saturating_sub(22 * s)) / detail_line_h).clamp(2, 10) as usize;
                let shown_lines = detail_all_lines.len().clamp(1, cap_lines) as u32;
                (22 * s + shown_lines * detail_line_h).min(max_detail_h)
            }
        } else {
            0
        };
        let visible_detail_lines = if detail_h > 20 * s {
            ((detail_h.saturating_sub(20 * s)) / detail_line_h).max(1) as usize
        } else {
            0
        };
        self.layout.visible_detail_lines = visible_detail_lines;
        self.layout.total_detail_lines = detail_all_lines.len();

        let (stream_h, tray_h) = if side_by_side {
            let th = if popup_active {
                avail_h.saturating_sub(tray_hdr_h)
            } else {
                0
            };
            (avail_h, th)
        } else if popup_active {
            let max_rows = self.session_ui.cmd_suggestions.len().min(8) as u32;
            let desired_tray = max_rows * sug_row_h + 4 * s;
            let max_tray = avail_h.saturating_sub(tray_hdr_h + 36 * s);
            let th = desired_tray.min(max_tray).max(sug_row_h + 4 * s);
            let sh = avail_h.saturating_sub(tray_hdr_h + th + 4 * s);
            (sh, th)
        } else if detail_h > 0 {
            let sh = avail_h.saturating_sub(detail_h + 4 * s);
            (sh, 0)
        } else {
            (avail_h, 0)
        };

        // ---- 1. Unified Human × AI Co-Creation Stream ----
        let visible_rows = (stream_h.saturating_sub(4 * s) / row_h).max(1) as usize;
        self.layout.visible_cmd_lines = visible_rows;

        if show_stream {
            self.render_session_stream_pane(
                panel,
                info,
                ox,
                oy,
                stream_x,
                stream_y,
                stream_w,
                stream_h,
                row_h,
                visible_rows,
                char_w,
                multi_universe,
                filter_by_universe,
                focused_u,
                s,
            );
        }

        if show_side && has_detail {
            self.render_session_detail_card(
                panel,
                info,
                ox,
                oy,
                side_by_side,
                stream_y,
                stream_h,
                side_x,
                side_w,
                detail_h,
                detail_line_h,
                detail_cols,
                visible_detail_lines,
                &detail_all_lines,
                is_live_mention,
                char_w,
                selected_ev.as_ref(),
                selected_mention.as_ref(),
                s,
            );
        }

        let trimmed_start_input = self.session_ui.cmd_input.trim_start();
        let is_json = trimmed_start_input.starts_with('{');
        let is_mention = trimmed_start_input.starts_with('@');
        if show_side && popup_active {
            self.render_session_autocomplete_popup(
                panel,
                ox,
                oy,
                side_by_side,
                stream_y,
                stream_h,
                side_x,
                side_w,
                tray_hdr_h,
                tray_h,
                sug_row_h,
                char_w,
                is_mention,
                is_json,
                s,
            );
        }

        // ---- 2c. Minimalist 1-Line Agent Status Strip (thinking / working + [stop]) ----
        if let Some(active_m) = working_banner_info {
            let phase = ((info.host_now * 4.0) as usize) % 4;
            let who = active_m
                .claimed_by
                .as_deref()
                .unwrap_or(active_m.target.as_str());
            let elapsed = (info.host_now - active_m.at).max(0.0).floor() as u32;
            let state_word = if is_agent_working_phase(active_m.progress.as_deref()) {
                "working"
            } else {
                "thinking"
            };
            let state_label = if multi_universe {
                let u = active_m.universe.as_deref().unwrap_or("main");
                let on_other = !u.eq_ignore_ascii_case(focused_u);
                if on_other || self.session_ui.scope_all {
                    if active_mentions_count > 1 {
                        format!("[{u}] {state_word} +{}", active_mentions_count - 1)
                    } else {
                        format!("[{u}] {state_word}")
                    }
                } else if active_mentions_count > 1 {
                    format!("{state_word} · +{} bg", active_mentions_count - 1)
                } else {
                    state_word.to_owned()
                }
            } else if active_mentions_count > 1 {
                format!("{state_word} +{}", active_mentions_count - 1)
            } else {
                state_word.to_owned()
            };

            let stop_w = (4 * cell_w + 8) * s;
            let stop_h = 12 * s;
            let stop_x = pad_x + inner_w.saturating_sub(stop_w + 3 * s);
            let stop_y = working_y + 2 * s;
            let stop_rect = Rect {
                x: ox + stop_x,
                y: oy + stop_y,
                w: stop_w,
                h: stop_h,
            };
            let stop_hovered = self
                .hover_pos
                .is_some_and(|(hx, hy)| stop_rect.contains(hx, hy));
            let banner_rect = Rect {
                x: ox + pad_x,
                y: oy + working_y,
                w: inner_w,
                h: working_h,
            };
            let banner_hovered = self
                .hover_pos
                .is_some_and(|(hx, hy)| banner_rect.contains(hx, hy))
                && !stop_hovered;

            blend_rect_argb(
                panel,
                pad_x,
                working_y,
                inner_w,
                working_h,
                if banner_hovered {
                    crate::theme::scale_alpha(pal.row_hover_bg, 3, 4)
                } else {
                    crate::theme::scale_alpha(pal.header_bg, 3, 5)
                },
            );
            draw_tapered_v(
                panel,
                pad_x,
                working_y + s,
                2 * s,
                working_h.saturating_sub(2 * s),
                pal.ok,
            );

            for dot_i in 0..3usize {
                let lit = phase == dot_i || (phase == 3 && dot_i == 1);
                let col = if lit { pal.ok } else { pal.muted };
                hud::fill_rect_argb(
                    panel,
                    pad_x + (6 + dot_i as u32 * 5) * s,
                    working_y + 6 * s,
                    3 * s,
                    3 * s,
                    col,
                );
            }

            let stop_ink = if stop_hovered { pal.ivory } else { pal.err };
            blend_rect_argb(
                panel,
                stop_x,
                stop_y,
                stop_w,
                stop_h,
                if stop_hovered {
                    crate::theme::scale_alpha(pal.err_bg, 5, 6)
                } else {
                    crate::theme::scale_alpha(pal.btn_bg, 1, 2)
                },
            );
            draw_tapered_h(
                panel,
                stop_x,
                stop_y + stop_h.saturating_sub(s),
                stop_w,
                s,
                crate::theme::scale_alpha(pal.err, 3, 4),
            );
            let stop_iy = stop_y + stop_h.saturating_sub(7 * s) / 2;
            if stop_w >= 14 * s + 4 * char_w {
                draw_icon(
                    panel,
                    stop_x + 3 * s,
                    stop_iy,
                    s,
                    stop_ink,
                    StudioIcon::Stop,
                );
                hud::draw_text_argb(panel, "stop", stop_x + 12 * s, stop_iy, s, 4, stop_ink);
            } else {
                draw_icon(
                    panel,
                    stop_x + stop_w.saturating_sub(7 * s) / 2,
                    stop_iy,
                    s,
                    stop_ink,
                    StudioIcon::Stop,
                );
            }
            self.layout.hits.push((stop_rect, HitTarget::StopAgent));
            self.layout
                .hits
                .push((banner_rect, HitTarget::SelectLiveAgent(active_m.id)));

            let timer_txt = format!("{elapsed}s");
            let timer_w = (timer_txt.len() as u32) * char_w;
            let timer_x = stop_x.saturating_sub(timer_w + 6 * s);
            hud::draw_text_argb(
                panel,
                &timer_txt,
                timer_x,
                working_y + 4 * s,
                s,
                timer_txt.len(),
                pal.muted,
            );

            let name_x = pad_x + 23 * s;
            let name_cols = hud::str_display_cols(who).min(12);
            hud::draw_text_argb(panel, who, name_x, working_y + 4 * s, s, name_cols, pal.ok);
            let state_x = name_x + (name_cols as u32 + 1) * char_w;
            let state_cols = (timer_x.saturating_sub(state_x + 4 * s) / char_w).max(4) as usize;
            hud::draw_text_argb(
                panel,
                &state_label,
                state_x,
                working_y + 4 * s,
                s,
                state_cols,
                pal.text,
            );
        }

        // ---- 3. Bottom Sticky Input Box with Live Context Badge & Inline Ghost ----
        let input_rect = Rect {
            x: ox + pad_x,
            y: oy + input_y,
            w: inner_w,
            h: input_h,
        };
        let input_accent = if is_mention {
            pal.ok
        } else if is_json {
            pal.secondary
        } else {
            pal.accent
        };
        blend_rect_argb(
            panel,
            pad_x,
            input_y,
            inner_w,
            input_h,
            crate::theme::scale_alpha(pal.input_bg, 3, 4),
        );
        if self.session_ui.cmd_focused {
            draw_tapered_h(
                panel,
                pad_x,
                input_y + input_h.saturating_sub(s),
                inner_w,
                s,
                input_accent,
            );
        } else {
            draw_tapered_h(
                panel,
                pad_x,
                input_y + input_h.saturating_sub(s),
                inner_w,
                s,
                crate::theme::scale_alpha(pal.muted, 1, 4),
            );
        }
        let prompt_y = input_y + 5 * s;
        hud::draw_text_argb(
            panel,
            if is_mention {
                "@"
            } else if is_json {
                ">"
            } else {
                ":"
            },
            pad_x + 5 * s,
            prompt_y,
            s,
            1,
            input_accent,
        );

        // Optional right-aligned context chip showing attached Atom Pen strokes and/or selected Graph node.
        let mut ctx_parts = Vec::new();
        if !info.active_strokes.is_empty() {
            let strokes_str = info
                .active_strokes
                .iter()
                .take(3)
                .map(|id| format!("#{id}"))
                .collect::<Vec<_>>()
                .join(",");
            ctx_parts.push(format!("pen:{strokes_str}"));
        }
        if let Some(node) = &info.selected_node {
            ctx_parts.push(node.clone());
        }
        let ctx_chip = if ctx_parts.is_empty() {
            None
        } else {
            Some(ctx_parts.join(" · "))
        };
        let mut right_reserve = 5 * s;
        if let Some(chip) = &ctx_chip {
            let chip_cols = hud::str_display_cols(chip).min(22);
            let chip_w = (chip_cols as u32 * char_w) + 8 * s;
            if inner_w > chip_w + 90 * s {
                let chip_x = pad_x + inner_w.saturating_sub(chip_w + 4 * s);
                let chip_y = input_y + 3 * s;
                let chip_h = input_h.saturating_sub(6 * s);
                blend_rect_argb(
                    panel,
                    chip_x,
                    chip_y,
                    chip_w,
                    chip_h,
                    crate::theme::scale_alpha(pal.header_bg, 3, 5),
                );
                if !info.active_strokes.is_empty() {
                    draw_tapered_h(
                        panel,
                        chip_x,
                        chip_y + chip_h.saturating_sub(s),
                        chip_w,
                        s,
                        crate::theme::scale_alpha(pal.accent, 3, 4),
                    );
                }
                hud::draw_text_argb(
                    panel,
                    chip,
                    chip_x + 4 * s,
                    prompt_y,
                    s,
                    chip_cols,
                    if !info.active_strokes.is_empty() {
                        pal.accent
                    } else {
                        pal.muted
                    },
                );
                right_reserve = chip_w + 10 * s;
            }
        }

        let text_x = pad_x + 13 * s;
        let input_cols = (inner_w.saturating_sub(13 * s + right_reserve) / char_w).max(6) as usize;
        let chars: Vec<char> = self.session_ui.cmd_input.chars().collect();
        let cursor = self.session_ui.cmd_cursor.min(chars.len());
        let mut col_prefix = Vec::with_capacity(chars.len() + 1);
        col_prefix.push(0usize);
        for &c in &chars {
            let prev = *col_prefix.last().unwrap_or(&0);
            col_prefix.push(prev + hud::char_display_cols(c));
        }
        let cursor_col = col_prefix[cursor];
        let mut scroll_idx = 0usize;
        while scroll_idx < cursor && cursor_col.saturating_sub(col_prefix[scroll_idx]) >= input_cols
        {
            scroll_idx += 1;
        }
        let scroll_col = col_prefix[scroll_idx];
        let mut end_idx = scroll_idx;
        while end_idx < chars.len()
            && col_prefix[end_idx + 1].saturating_sub(scroll_col) <= input_cols
        {
            end_idx += 1;
        }
        let shown: String = chars[scroll_idx..end_idx].iter().collect();
        if shown.is_empty() {
            let ph_x = if self.session_ui.cmd_focused {
                text_x + 4 * s
            } else {
                text_x
            };
            let ph_cols = input_cols.saturating_sub(1).max(4);
            hud::draw_text_argb(
                panel,
                "@agent <msg>, cmd, { json, or tab",
                ph_x,
                prompt_y,
                s,
                ph_cols,
                pal.muted,
            );
        } else {
            hud::draw_text_argb(
                panel,
                &shown,
                text_x,
                prompt_y,
                s,
                input_cols,
                if is_json { pal.secondary } else { pal.ivory },
            );
            // Inline ghost completion suffix when caret is at end of non-empty input.
            if popup_active
                && cursor == chars.len()
                && !self.session_ui.cmd_input.is_empty()
                && let Some(sug) = self
                    .session_ui
                    .cmd_suggestions
                    .get(self.session_ui.cmd_selected)
                && let Some(comp) = &sug.completion
                && let Some(ghost) = ghost_suffix(&self.session_ui.cmd_input, comp)
            {
                let used_cols = col_prefix[chars.len()].saturating_sub(scroll_col);
                let rem_cols = input_cols.saturating_sub(used_cols);
                if rem_cols > 0 {
                    let ghost_x = text_x + used_cols as u32 * char_w;
                    hud::draw_text_argb(panel, &ghost, ghost_x, prompt_y, s, rem_cols, pal.muted);
                }
            }
        }
        if self.session_ui.cmd_focused {
            let caret_col = cursor_col.saturating_sub(scroll_col);
            let caret_x = text_x + caret_col as u32 * char_w;
            if caret_x + 2 * s < pad_x + inner_w.saturating_sub(right_reserve.saturating_sub(3 * s))
            {
                hud::fill_rect_argb(
                    panel,
                    caret_x,
                    prompt_y.saturating_sub(s),
                    2 * s,
                    9 * s,
                    input_accent,
                );
            }
        }
        self.layout.hits.push((input_rect, HitTarget::CmdInputBox));
    }
}
