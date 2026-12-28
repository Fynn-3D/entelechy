//! `SESSION` tab rendering: unified Human × AI co-creation stream, live
//! Creation Protocol / MCP door, clickable AI op detail card, on-demand
//! autocomplete popup, and sticky command / JSON input box.

use entelechy_session::Session;
use entelechy_stage::hud;

use super::code_view::contains_ci;
use super::helpers::{ghost_suffix, short_from, wrap_text_cols};
use super::icons::{StudioIcon, draw_icon};
use super::render::{blend_rect_argb, draw_tapered_h, draw_tapered_v};
use super::{
    CollapsedEdgeSide, ConsoleLineKind, HitTarget, Inspector, InspectorFrameInfo, PaneCollapse,
    Rect, ScrollKind, SplitterKind, StreamEntry,
};

fn compact_one_line(raw: &str) -> String {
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

fn is_agent_working_phase(progress: Option<&str>) -> bool {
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

        self.cached_online_agents = info.protocol.online_agents.clone();
        let show_popup = self.cmd_popup_visible();
        if show_popup {
            self.cmd_suggestions = crate::cmd::CommandPalette::default().suggest_with_agents(
                &self.cmd_input,
                session,
                &self.cached_online_agents,
            );
            if self.cmd_suggestions.is_empty() {
                self.cmd_selected = 0;
                self.cmd_suggest_scroll = 0;
            } else {
                self.cmd_selected = self.cmd_selected.min(self.cmd_suggestions.len() - 1);
            }
        } else {
            self.cmd_suggestions.clear();
            self.cmd_selected = 0;
            self.cmd_suggest_scroll = 0;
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
            .or(self.session_universe.as_deref())
            .unwrap_or("main")
            .to_owned();
        let focused_u = focused_u_owned.as_str();
        let filter_by_universe = multi_universe && !self.session_scope_all;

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
            let scope_label = if self.session_scope_all {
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
                !self.session_scope_all,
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
        } else if self.protocol_seq > 0 {
            format!(" · {}ai", self.protocol_seq)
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
        self.has_working_agent = working_banner_info.is_some();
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
        let solve_card_h = if let Some(snap) = self.solve_snapshot.clone()
            && max_solve_h >= 14 * s
        {
            let header_h = 13 * s;
            let show_expanded = !self.solve_card_collapsed && max_solve_h >= 34 * s;
            let max_cands = if show_expanded {
                let rem = max_solve_h.saturating_sub(header_h + 14 * s);
                ((rem / (13 * s)) as usize)
                    .min(4)
                    .min(snap.candidates.len())
            } else {
                0
            };
            let card_h = if show_expanded {
                header_h + 13 * s + max_cands as u32 * 13 * s + 3 * s
            } else {
                header_h
            };
            let status_col = match snap.status {
                entelechy_session::SolveStatus::Solved => pal.ok,
                entelechy_session::SolveStatus::MaxIterations => pal.accent,
                entelechy_session::SolveStatus::Infeasible => pal.err,
            };
            blend_rect_argb(
                panel,
                pad_x,
                solve_y,
                inner_w,
                card_h,
                crate::theme::scale_alpha(pal.header_bg, 3, 5),
            );
            draw_tapered_v(panel, pad_x, solve_y, 2 * s, card_h, status_col);

            // Header bar: status + AD/BPTT + basins + evals + [apply] [A|B] [v/>] [x]
            let btn_y = solve_y + s;
            let btn_h = 11 * s;
            let mut r_edge = pad_x + inner_w.saturating_sub(3 * s);
            let cls_w = 12 * s;
            r_edge = r_edge.saturating_sub(cls_w);
            self.draw_icon_button(
                panel,
                ox,
                oy,
                r_edge,
                btn_y,
                cls_w,
                btn_h,
                StudioIcon::Close,
                s,
                false,
                HitTarget::SolveDismiss,
            );
            r_edge = r_edge.saturating_sub(cls_w + 2 * s);
            self.draw_icon_button(
                panel,
                ox,
                oy,
                r_edge,
                btn_y,
                cls_w,
                btn_h,
                if show_expanded {
                    StudioIcon::ChevronUp
                } else {
                    StudioIcon::ChevronDown
                },
                s,
                false,
                HitTarget::SolveToggleCollapse,
            );
            if let Some(cmp_br) = snap.comparable_branch(focused_u, &all_branches) {
                let ab_w = (3 * cell_w + 17) * s;
                if r_edge > pad_x + ab_w + 64 * s {
                    r_edge = r_edge.saturating_sub(ab_w + 3 * s);
                    self.draw_icon_label_button(
                        panel,
                        ox,
                        oy,
                        r_edge,
                        btn_y,
                        ab_w,
                        btn_h,
                        StudioIcon::Universe,
                        Some("A|B"),
                        s,
                        false,
                        HitTarget::SolveCompareBranch(cmp_br),
                    );
                }
            }
            if snap.has_applicable_scene_params(session) {
                let app_lbl = if snap.applied_params.is_empty() {
                    "apply"
                } else {
                    "applied"
                };
                let app_w = (app_lbl.len() as u32 * cell_w + 17) * s;
                if r_edge > pad_x + app_w + 64 * s {
                    r_edge = r_edge.saturating_sub(app_w + 3 * s);
                    self.draw_icon_label_button(
                        panel,
                        ox,
                        oy,
                        r_edge,
                        btn_y,
                        app_w,
                        btn_h,
                        StudioIcon::Bolt,
                        Some(app_lbl),
                        s,
                        !snap.applied_params.is_empty(),
                        HitTarget::SolveApplyCandidate(0),
                    );
                }
            }

            let ad_tag = if snap.used_adjoint && snap.bptt_steps > 1 {
                format!(" BPTTx{}", snap.bptt_steps)
            } else if snap.used_adjoint {
                " AD".to_owned()
            } else {
                String::new()
            };
            let mv_tag = if snap.screened > 1 || snap.candidates.len() > 1 {
                format!(
                    " · {}->{}u · {}b",
                    snap.screened, snap.refined, snap.distinct_solutions
                )
            } else {
                format!(" · {}st", snap.causal_stages.max(1))
            };
            let hdr_txt = format!(
                "solve {}{ad_tag}{mv_tag} · {}e {:.1}ms",
                snap.status.as_str(),
                snap.oracle_evals,
                snap.elapsed_ms
            );
            let hdr_x = pad_x + 6 * s;
            let hdr_cols = (r_edge.saturating_sub(hdr_x + 3 * s) / char_w).max(6) as usize;
            hud::draw_text_argb(
                panel,
                &hdr_txt,
                hdr_x,
                solve_y + 3 * s,
                s,
                hdr_cols,
                status_col,
            );

            if show_expanded {
                let mut sy = solve_y + header_h + s;
                let vals_str = snap
                    .values
                    .iter()
                    .take(5)
                    .map(|(k, v)| format!("{k}={}", crate::solve_ui::fmt_scalar(*v)))
                    .collect::<Vec<_>>()
                    .join(" ");
                let obj_str = snap
                    .objective
                    .map(|o| format!(" · obj {}", crate::solve_ui::fmt_scalar(o)))
                    .unwrap_or_default();
                let win_line = format!("{vals_str} · viol {:.2e}{obj_str}", snap.max_violation);
                let win_cols = (inner_w.saturating_sub(12 * s) / char_w).max(8) as usize;
                hud::draw_text_argb(panel, &win_line, hdr_x, sy, s, win_cols, pal.ivory);
                sy += 11 * s;

                let row_w = inner_w.saturating_sub(10 * s);
                for cand in snap.candidates.iter().take(max_cands) {
                    let row_rect = Rect {
                        x: ox + hdr_x,
                        y: oy + sy,
                        w: row_w,
                        h: 12 * s,
                    };
                    let hov = self
                        .hover_pos
                        .is_some_and(|(hx, hy)| row_rect.contains(hx, hy));
                    let row_bg = if hov {
                        crate::theme::scale_alpha(pal.row_hover_bg, 3, 4)
                    } else if cand.rank == 0 {
                        crate::theme::scale_alpha(pal.row_sel_bg, 2, 5)
                    } else {
                        crate::theme::scale_alpha(pal.card_bg, 1, 4)
                    };
                    blend_rect_argb(panel, hdr_x, sy, row_w, 12 * s, row_bg);

                    // Logarithmic convergence quality bar: 1e-8 -> 100%, 1.0 -> 12%.
                    let log_q = (-cand.max_violation.max(1e-10).log10() / 8.0).clamp(0.08, 1.0);
                    let c_col = match cand.status {
                        entelechy_session::SolveStatus::Solved => pal.ok,
                        entelechy_session::SolveStatus::MaxIterations => pal.accent,
                        entelechy_session::SolveStatus::Infeasible => pal.err,
                    };
                    let bar_w = ((row_w as f64) * log_q).round() as u32;
                    blend_rect_argb(
                        panel,
                        hdr_x,
                        sy + 10 * s,
                        bar_w.min(row_w),
                        (2 * s).max(1),
                        crate::theme::scale_alpha(c_col, 5, 8),
                    );

                    // Distinct basin dot
                    hud::fill_rect_argb(
                        panel,
                        hdr_x + 3 * s,
                        sy + 4 * s,
                        3 * s,
                        3 * s,
                        if cand.distinct_basin {
                            c_col
                        } else {
                            crate::theme::scale_alpha(pal.muted, 1, 2)
                        },
                    );
                    let mut right_lim = hdr_x + row_w.saturating_sub(2 * s);
                    if let Some(br) = cand
                        .branch
                        .as_ref()
                        .filter(|b| all_branches.iter().any(|live| live == *b))
                    {
                        let short: String = br.chars().take(12).collect();
                        let bw = (short.len() as u32 * char_w + 6 * s).min(row_w / 3);
                        right_lim = right_lim.saturating_sub(bw);
                        let br_rect = Rect {
                            x: ox + right_lim,
                            y: oy + sy,
                            w: bw,
                            h: 12 * s,
                        };
                        blend_rect_argb(
                            panel,
                            right_lim,
                            sy + s,
                            bw,
                            9 * s,
                            crate::theme::scale_alpha(pal.btn_bg, 2, 5),
                        );
                        hud::draw_text_argb(
                            panel,
                            &short,
                            right_lim + 3 * s,
                            sy + 2 * s,
                            s,
                            short.len(),
                            pal.secondary,
                        );
                        self.layout
                            .hits
                            .push((br_rect, HitTarget::SessionFocusBranch(br.clone())));
                        right_lim = right_lim.saturating_sub(3 * s);
                    }
                    let obj_part = cand
                        .objective
                        .map(|o| format!(" obj={}", crate::solve_ui::fmt_scalar(o)))
                        .unwrap_or_default();
                    let preview_vals: String = cand
                        .values
                        .iter()
                        .take(3)
                        .map(|(k, v)| format!("{k}={}", crate::solve_ui::fmt_scalar(*v)))
                        .collect::<Vec<_>>()
                        .join(" ");
                    let row_txt = format!(
                        "#{} {:.1e}{obj_part} · {preview_vals}",
                        cand.rank + 1,
                        cand.max_violation
                    );
                    let tx = hdr_x + 9 * s;
                    let t_cols = (right_lim.saturating_sub(tx) / char_w).max(6) as usize;
                    hud::draw_text_argb(
                        panel,
                        &row_txt,
                        tx,
                        sy + 2 * s,
                        s,
                        t_cols,
                        if cand.rank == 0 || hov {
                            pal.ivory
                        } else {
                            pal.text
                        },
                    );
                    self.layout
                        .hits
                        .push((row_rect, HitTarget::SolveApplyCandidate(cand.rank)));
                    sy += 13 * s;
                }
            }
            card_h + 3 * s
        } else {
            0
        };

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

        let popup_active = show_popup && !self.cmd_suggestions.is_empty();
        let selected_ev = if popup_active {
            None
        } else {
            self.selected_event
                .and_then(|seq| self.protocol_events.iter().find(|e| e.seq == seq))
                .cloned()
        };
        let selected_mention = if popup_active || selected_ev.is_some() {
            None
        } else {
            self.selected_mention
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
            match self.session_collapse {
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
                    let sw = ((usable as f32 * self.session_split_ratio).round() as u32)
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
            let max_rows = self.cmd_suggestions.len().min(8) as u32;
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
            blend_rect_argb(
                panel,
                stream_x,
                stream_y,
                stream_w,
                stream_h,
                crate::theme::scale_alpha(pal.card_bg, 1, 3),
            );

            enum VisualStreamRow {
                Console {
                    kind: ConsoleLineKind,
                    text: String,
                    first_line: bool,
                },
                Protocol(usize),
                Mention(u64),
            }

            let search_lower = if self.search_open && !self.search_query.trim().is_empty() {
                self.search_query.trim().to_lowercase()
            } else {
                String::new()
            };
            let mut matched_entries = 0usize;
            let text_cols = (stream_w.saturating_sub(14 * s) / char_w).max(8) as usize;
            let cmd_body_cols = text_cols.saturating_sub(7).max(8);
            let mut visual_rows: Vec<VisualStreamRow> = Vec::with_capacity(self.stream.len());
            for (entry_idx, entry) in self.stream.iter().enumerate() {
                match entry {
                    StreamEntry::Console(line) => {
                        if filter_by_universe
                            && let Some(u) = line.universe.as_deref()
                            && !u.eq_ignore_ascii_case(focused_u)
                        {
                            continue;
                        }
                        let body = if line.kind == ConsoleLineKind::Prompt {
                            line.text.strip_prefix(": ").unwrap_or(line.text.as_str())
                        } else {
                            line.text.as_str()
                        };
                        if !search_lower.is_empty() && !contains_ci(body, &search_lower) {
                            continue;
                        }
                        matched_entries += 1;
                        let wrap_w = if line.kind == ConsoleLineKind::Prompt {
                            cmd_body_cols
                        } else {
                            text_cols
                        };
                        for (idx, wrapped) in
                            wrap_text_cols(body, wrap_w, "  ").into_iter().enumerate()
                        {
                            visual_rows.push(VisualStreamRow::Console {
                                kind: line.kind,
                                text: wrapped,
                                first_line: idx == 0,
                            });
                        }
                    }
                    StreamEntry::Protocol(ev) => {
                        if filter_by_universe
                            && let Some(u) = ev.universe.as_deref()
                            && !u.eq_ignore_ascii_case(focused_u)
                        {
                            continue;
                        }
                        if !search_lower.is_empty()
                            && !contains_ci(&ev.op, &search_lower)
                            && !contains_ci(&ev.detail, &search_lower)
                            && !contains_ci(&ev.summary, &search_lower)
                            && !contains_ci(&ev.from, &search_lower)
                            && !((search_lower == "err" || search_lower == "error") && !ev.ok)
                        {
                            continue;
                        }
                        matched_entries += 1;
                        visual_rows.push(VisualStreamRow::Protocol(entry_idx));
                    }
                    StreamEntry::Mention(id) => {
                        let Some(rec) = info.mentions.iter().find(|rec| rec.id == *id) else {
                            continue;
                        };
                        if filter_by_universe
                            && !rec
                                .universe
                                .as_deref()
                                .unwrap_or("main")
                                .eq_ignore_ascii_case(focused_u)
                        {
                            continue;
                        }
                        if !search_lower.is_empty()
                            && !contains_ci(&rec.target, &search_lower)
                            && !contains_ci(&rec.text, &search_lower)
                            && !rec
                                .claimed_by
                                .as_deref()
                                .is_some_and(|c| contains_ci(c, &search_lower))
                            && !rec
                                .progress
                                .as_deref()
                                .is_some_and(|p| contains_ci(p, &search_lower))
                        {
                            continue;
                        }
                        matched_entries += 1;
                        visual_rows.push(VisualStreamRow::Mention(*id));
                    }
                }
            }
            if !search_lower.is_empty() {
                self.layout.search_total = matched_entries;
                self.layout.search_current = usize::from(matched_entries > 0);
            }
            let total_rows = visual_rows.len();
            self.layout.total_cmd_visual_lines = total_rows;
            let stream_has_sb = total_rows > visible_rows;
            if stream_has_sb {
                self.draw_scrollbar(
                    panel,
                    ox,
                    oy,
                    stream_x + stream_w.saturating_sub(5 * s),
                    stream_y + 3 * s,
                    stream_h.saturating_sub(6 * s),
                    total_rows,
                    visible_rows,
                    self.cmd_scroll_from_bottom,
                    true,
                    ScrollKind::SessionStream,
                    s,
                );
            }
            let row_w = if stream_has_sb {
                stream_w.saturating_sub(9 * s)
            } else {
                stream_w.saturating_sub(2 * s)
            };

            let row_end = total_rows.saturating_sub(self.cmd_scroll_from_bottom.min(total_rows));
            let row_start = row_end.saturating_sub(visible_rows);
            let mut y = stream_y + 2 * s;
            for row in visual_rows.iter().skip(row_start).take(row_end - row_start) {
                match row {
                    VisualStreamRow::Console {
                        kind,
                        text,
                        first_line,
                    } => {
                        if *kind == ConsoleLineKind::Prompt && *first_line {
                            draw_tapered_v(
                                panel,
                                stream_x + s,
                                y,
                                2 * s,
                                row_h.saturating_sub(s),
                                crate::theme::scale_alpha(pal.muted, 1, 2),
                            );
                            hud::draw_text_argb(
                                panel,
                                "human",
                                stream_x + 5 * s,
                                y + 2 * s,
                                s,
                                5,
                                pal.muted,
                            );
                            hud::draw_text_argb(
                                panel,
                                text,
                                stream_x + 5 * s + 6 * char_w,
                                y + 2 * s,
                                s,
                                cmd_body_cols,
                                pal.text,
                            );
                        } else {
                            let col = match kind {
                                ConsoleLineKind::Prompt => pal.text,
                                ConsoleLineKind::Info => pal.muted,
                                ConsoleLineKind::Ok => pal.text,
                                ConsoleLineKind::Err => pal.err,
                            };
                            hud::draw_text_argb(
                                panel,
                                text,
                                stream_x + 5 * s,
                                y + 2 * s,
                                s,
                                text_cols,
                                col,
                            );
                        }
                    }
                    &VisualStreamRow::Protocol(entry_idx) => {
                        let Some(StreamEntry::Protocol(ev)) = self.stream.get(entry_idx) else {
                            continue;
                        };
                        let rect = Rect {
                            x: ox + stream_x + s,
                            y: oy + y,
                            w: row_w,
                            h: row_h.saturating_sub(s),
                        };
                        let is_sel = self.selected_event == Some(ev.seq);
                        let hovered = self.hover_pos.is_some_and(|(hx, hy)| rect.contains(hx, hy));
                        let is_human = ev.from == "cmd";
                        let agent_label: Option<&str> = ev.from.strip_prefix('@');
                        let is_mutation = matches!(
                            ev.op.as_str(),
                            "trial"
                                | "compose"
                                | "publish"
                                | "param"
                                | "universe"
                                | "open"
                                | "save"
                                | "reset"
                                | "write"
                                | "capsule"
                                | "pause"
                        );
                        let bg = if is_sel {
                            crate::theme::scale_alpha(pal.row_sel_bg, 5, 6)
                        } else if hovered {
                            crate::theme::scale_alpha(pal.row_hover_bg, 3, 4)
                        } else if !ev.ok {
                            crate::theme::scale_alpha(pal.err_bg, 3, 4)
                        } else if is_mutation {
                            crate::theme::scale_alpha(pal.header_bg, 1, 2)
                        } else {
                            crate::theme::scale_alpha(pal.card_bg, 1, 4)
                        };
                        blend_rect_argb(panel, stream_x + s, y, row_w, row_h.saturating_sub(s), bg);
                        draw_tapered_v(
                            panel,
                            stream_x + s,
                            y,
                            2 * s,
                            row_h.saturating_sub(s),
                            if !ev.ok {
                                pal.err
                            } else if is_human {
                                crate::theme::scale_alpha(pal.muted, 2, 5)
                            } else if is_mutation {
                                pal.ok
                            } else {
                                crate::theme::scale_alpha(pal.muted, 1, 3)
                            },
                        );
                        let badge_x = stream_x + 5 * s;
                        let (badge_txt, badge_col) = if is_human {
                            ("human", pal.muted)
                        } else if !ev.ok {
                            (agent_label.unwrap_or("ai"), pal.err)
                        } else if let Some(name) = agent_label {
                            (name, pal.ok)
                        } else {
                            ("ai", pal.ok)
                        };
                        let badge_cols = hud::str_display_cols(badge_txt).min(8);
                        hud::draw_text_argb(
                            panel,
                            badge_txt,
                            badge_x,
                            y + 2 * s,
                            s,
                            badge_cols,
                            badge_col,
                        );

                        let right_meta = if agent_label.is_some() || is_human {
                            format!("{:.1}ms", ev.elapsed_ms)
                        } else {
                            format!("{} {:.1}ms", short_from(&ev.from), ev.elapsed_ms)
                        };
                        let right_w = (right_meta.len() as u32 * char_w).min(row_w / 2);
                        let right_x = stream_x + s + row_w.saturating_sub(right_w + 3 * s);
                        hud::draw_text_argb(
                            panel,
                            &right_meta,
                            right_x,
                            y + 2 * s,
                            s,
                            right_meta.len(),
                            pal.muted,
                        );

                        let left_x = badge_x + (badge_cols as u32 + 1) * char_w;
                        let left_cols =
                            (right_x.saturating_sub(left_x + 4 * s) / char_w).max(4) as usize;
                        let text_col = if !ev.ok {
                            pal.err
                        } else if is_mutation || is_sel {
                            pal.ivory
                        } else if hovered {
                            pal.text
                        } else {
                            pal.muted
                        };
                        let proto_u_prefix = if multi_universe && self.session_scope_all {
                            ev.universe
                                .as_deref()
                                .filter(|u| !u.is_empty())
                                .map(|u| format!("[{u}] "))
                                .unwrap_or_default()
                        } else {
                            String::new()
                        };
                        if ev.detail.is_empty() && proto_u_prefix.is_empty() {
                            hud::draw_text_argb(
                                panel,
                                &ev.op,
                                left_x,
                                y + 2 * s,
                                s,
                                left_cols,
                                text_col,
                            );
                        } else {
                            let left_txt = if ev.detail.is_empty() {
                                format!("{proto_u_prefix}{}", ev.op)
                            } else {
                                format!("{proto_u_prefix}{} {}", ev.op, ev.detail)
                            };
                            hud::draw_text_argb(
                                panel,
                                &left_txt,
                                left_x,
                                y + 2 * s,
                                s,
                                left_cols,
                                text_col,
                            );
                        }
                        self.layout
                            .hits
                            .push((rect, HitTarget::SelectProtocolEvent(ev.seq)));
                    }
                    &VisualStreamRow::Mention(id) => {
                        let Some(m) = info.mentions.iter().find(|rec| rec.id == id) else {
                            continue;
                        };
                        use entelechy_stage::attention::{MentionRole, MentionStatus};
                        let is_human = m.role == MentionRole::Human;
                        let rect = Rect {
                            x: ox + stream_x + s,
                            y: oy + y,
                            w: row_w,
                            h: row_h.saturating_sub(s),
                        };
                        let is_sel = self.selected_mention == Some(m.id);
                        let hovered = self.hover_pos.is_some_and(|(hx, hy)| rect.contains(hx, hy));
                        let bg = if is_sel {
                            crate::theme::scale_alpha(pal.row_sel_bg, 5, 6)
                        } else if hovered {
                            crate::theme::scale_alpha(pal.row_hover_bg, 3, 4)
                        } else if !is_human {
                            crate::theme::scale_alpha(pal.header_bg, 1, 2)
                        } else {
                            crate::theme::scale_alpha(pal.card_bg, 1, 4)
                        };
                        let stripe = if is_human {
                            match m.status {
                                MentionStatus::Working => pal.accent,
                                MentionStatus::Failed => pal.err,
                                _ => crate::theme::scale_alpha(pal.muted, 2, 5),
                            }
                        } else {
                            pal.ok
                        };
                        blend_rect_argb(panel, stream_x + s, y, row_w, row_h.saturating_sub(s), bg);
                        draw_tapered_v(
                            panel,
                            stream_x + s,
                            y,
                            2 * s,
                            row_h.saturating_sub(s),
                            stripe,
                        );
                        let badge_x = stream_x + 5 * s;
                        let (tag_txt, tag_col) = if is_human {
                            ("human", pal.muted)
                        } else {
                            (m.sender.as_str(), pal.ok)
                        };
                        let tag_cols = hud::str_display_cols(tag_txt).min(8);
                        hud::draw_text_argb(
                            panel,
                            tag_txt,
                            badge_x,
                            y + 2 * s,
                            s,
                            tag_cols,
                            tag_col,
                        );
                        let (right_meta, right_col) = if is_human {
                            match m.status {
                                MentionStatus::Pending => ("wait".to_owned(), pal.muted),
                                MentionStatus::Working => ("...".to_owned(), pal.accent),
                                MentionStatus::Done => (format!("#{}", m.id), pal.muted),
                                MentionStatus::Failed => ("err".to_owned(), pal.err),
                                MentionStatus::Cancelled => ("stop".to_owned(), pal.muted),
                            }
                        } else {
                            let tag = m
                                .reply_to
                                .map(|rid| format!("re:#{rid}"))
                                .unwrap_or_else(|| "reply".to_owned());
                            (tag, pal.muted)
                        };
                        let right_cols = hud::str_display_cols(&right_meta);
                        let right_w = (right_cols as u32 * char_w).min(row_w / 3);
                        let right_x = stream_x + s + row_w.saturating_sub(right_w + 3 * s);
                        hud::draw_text_argb(
                            panel,
                            &right_meta,
                            right_x,
                            y + 2 * s,
                            s,
                            right_cols,
                            right_col,
                        );

                        let left_x = badge_x + (tag_cols as u32 + 1) * char_w;
                        let left_cols =
                            (right_x.saturating_sub(left_x + 4 * s) / char_w).max(4) as usize;
                        let one_line = compact_one_line(&m.text);
                        let u_prefix = if multi_universe && self.session_scope_all {
                            m.universe
                                .as_deref()
                                .filter(|u| !u.is_empty())
                                .map(|u| format!("[{u}] "))
                                .unwrap_or_default()
                        } else {
                            String::new()
                        };
                        let summary = if is_human {
                            format!("{u_prefix}@{} {one_line}", m.target)
                        } else {
                            format!("{u_prefix}{one_line}")
                        };
                        let summary_col = if is_sel {
                            pal.ivory
                        } else if is_human {
                            if hovered { pal.ivory } else { pal.text }
                        } else {
                            pal.ivory
                        };
                        hud::draw_text_argb(
                            panel,
                            &summary,
                            left_x,
                            y + 2 * s,
                            s,
                            left_cols,
                            summary_col,
                        );
                        self.layout
                            .hits
                            .push((rect, HitTarget::SelectMention(m.id)));
                    }
                }
                y += row_h;
            }
            let stream_rect = Rect {
                x: ox + stream_x,
                y: oy + stream_y,
                w: if stream_has_sb {
                    stream_w.saturating_sub(8 * s)
                } else {
                    stream_w
                },
                h: stream_h,
            };
            self.layout.hits.push((stream_rect, HitTarget::CmdLogArea));
        }

        // ---- 2a. Selected Protocol Event or Agent Reply Detail Card ----
        if show_side && has_detail {
            let dy = if side_by_side {
                stream_y
            } else {
                stream_y + stream_h + 4 * s
            };
            let (border_col, hdr, hdr_col, copy_target, is_err_ev) = if let Some(ev) = &selected_ev
            {
                let h = if ev.detail.is_empty() {
                    format!(
                        "#{} {} · {} · {:.1}ms",
                        ev.seq,
                        ev.op,
                        short_from(&ev.from),
                        ev.elapsed_ms
                    )
                } else {
                    format!(
                        "#{} {} {} · {:.1}ms",
                        ev.seq, ev.op, ev.detail, ev.elapsed_ms
                    )
                };
                (
                    if ev.ok { pal.border_accent } else { pal.err },
                    h,
                    if ev.from.starts_with('@') && ev.ok {
                        pal.ok
                    } else if ev.ok {
                        pal.accent
                    } else {
                        pal.err
                    },
                    HitTarget::CopyProtocolEvent(ev.seq),
                    !ev.ok,
                )
            } else if let Some(m) = &selected_mention {
                use entelechy_stage::attention::MentionRole;
                let is_human = m.role == MentionRole::Human;
                if is_live_mention {
                    let who = m.claimed_by.as_deref().unwrap_or(m.target.as_str());
                    let state_word = if is_agent_working_phase(m.progress.as_deref()) {
                        "working"
                    } else {
                        "thinking"
                    };
                    let elapsed = (info.host_now - m.at).max(0.0).floor() as u32;
                    (
                        pal.ok,
                        format!("@{who} · {state_word} · {elapsed}s"),
                        pal.ok,
                        HitTarget::CopyMention(m.id),
                        false,
                    )
                } else {
                    let h = if is_human {
                        let mut ctx = Vec::new();
                        if !m.stroke_ids.is_empty() {
                            let list = m
                                .stroke_ids
                                .iter()
                                .map(|sid| format!("#{sid}"))
                                .collect::<Vec<_>>()
                                .join(",");
                            ctx.push(format!("pen:{list}"));
                        }
                        if let Some(node) = &m.selected_node {
                            ctx.push(node.clone());
                        }
                        if ctx.is_empty() {
                            format!("human -> @{} #{}", m.target, m.id)
                        } else {
                            format!("human -> @{} #{} [{}]", m.target, m.id, ctx.join(" · "))
                        }
                    } else if let Some(rid) = m.reply_to {
                        format!("@{} · re:#{rid}", m.sender)
                    } else {
                        format!("@{} #{}", m.sender, m.id)
                    };
                    (
                        if is_human { pal.border_subtle } else { pal.ok },
                        h,
                        if is_human { pal.muted } else { pal.ok },
                        HitTarget::CopyMention(m.id),
                        false,
                    )
                }
            } else {
                unreachable!()
            };

            blend_rect_argb(
                panel,
                side_x,
                dy,
                side_w,
                detail_h,
                crate::theme::scale_alpha(pal.header_bg, 3, 5),
            );
            draw_tapered_v(
                panel,
                side_x,
                dy + 2 * s,
                2 * s,
                detail_h.saturating_sub(4 * s),
                border_col,
            );
            let copy_w = 13 * s;
            let copy_x = side_x + side_w.saturating_sub(copy_w + 4 * s);
            self.draw_icon_button(
                panel,
                ox,
                oy,
                copy_x,
                dy + 3 * s,
                copy_w,
                11 * s,
                StudioIcon::Copy,
                s,
                false,
                copy_target,
            );
            let hdr_cols = (copy_x.saturating_sub(side_x + 8 * s) / char_w).max(6) as usize;
            hud::draw_text_argb(
                panel,
                &hdr,
                side_x + 5 * s,
                dy + 4 * s,
                s,
                hdr_cols,
                hdr_col,
            );

            let total_d = detail_all_lines.len();
            let vis_d = visible_detail_lines.max(1);
            let detail_has_sb = total_d > vis_d;
            let max_d_scroll = total_d.saturating_sub(vis_d);
            self.detail_scroll = self.detail_scroll.min(max_d_scroll);
            let d_start = if is_live_mention {
                max_d_scroll
            } else {
                self.detail_scroll
            };
            if detail_has_sb {
                self.draw_scrollbar(
                    panel,
                    ox,
                    oy,
                    side_x + side_w.saturating_sub(5 * s),
                    dy + 17 * s,
                    detail_h.saturating_sub(20 * s),
                    total_d,
                    vis_d,
                    d_start,
                    false,
                    ScrollKind::SessionDetail,
                    s,
                );
            }
            let body_cols = if detail_has_sb {
                detail_cols.saturating_sub(1).max(8)
            } else {
                detail_cols
            };
            let mut ly = dy + 17 * s;
            let d_end = (d_start + vis_d).min(total_d);
            for line in &detail_all_lines[d_start..d_end] {
                if is_err_ev || (is_live_mention && line.starts_with("err: ")) {
                    hud::draw_text_argb(panel, line, side_x + 5 * s, ly, s, body_cols, pal.err);
                } else if let Some(code) = line.strip_prefix("> ") {
                    hud::draw_text_argb(panel, ">", side_x + 5 * s, ly, s, 1, pal.secondary);
                    hud::draw_text_argb(
                        panel,
                        code,
                        side_x + 5 * s + 2 * char_w,
                        ly,
                        s,
                        body_cols.saturating_sub(2).max(4),
                        pal.ivory,
                    );
                } else {
                    let ink = if line.starts_with("... +") {
                        pal.muted
                    } else if is_live_mention
                        && (line.starts_with("thinking: ") || line.starts_with("working: "))
                    {
                        pal.accent
                    } else if (is_live_mention && line.starts_with("ok: "))
                        || line.starts_with("published:")
                        || line.starts_with("loaded:")
                        || line.starts_with("baked ")
                        || line.starts_with("written:")
                        || line.starts_with("set ")
                        || line.starts_with("opened ")
                        || (line.starts_with('[') && line.ends_with(']'))
                    {
                        pal.ok
                    } else if selected_mention.is_some() {
                        pal.ivory
                    } else {
                        pal.text
                    };
                    hud::draw_text_argb(panel, line, side_x + 5 * s, ly, s, body_cols, ink);
                }
                ly += detail_line_h;
            }
            let detail_rect = Rect {
                x: ox + side_x,
                y: oy + dy,
                w: side_w,
                h: detail_h,
            };
            self.layout
                .hits
                .push((detail_rect, HitTarget::DetailCardArea));
        }

        // ---- 2b. On-Demand Live Autocomplete Popup (shown while typing or Tab) ----
        let trimmed_start_input = self.cmd_input.trim_start();
        let is_json = trimmed_start_input.starts_with('{');
        let is_mention = trimmed_start_input.starts_with('@');
        if show_side && popup_active {
            let tray_hdr_y = if side_by_side {
                stream_y
            } else {
                stream_y + stream_h + 4 * s
            };
            let trimmed_cmd = self.cmd_input.trim_start_matches(':').trim_start();
            let (tray_title, tray_ink) = if is_mention {
                (format!("agents · {}", self.cmd_suggestions.len()), pal.ok)
            } else if is_json {
                (
                    format!("protocol json · {}", self.cmd_suggestions.len()),
                    pal.secondary,
                )
            } else if trimmed_cmd.is_empty() {
                (
                    format!("commands · {}", self.cmd_suggestions.len()),
                    pal.accent,
                )
            } else if trimmed_cmd.contains(char::is_whitespace) {
                let first = trimmed_cmd.split_whitespace().next().unwrap_or("");
                if first.eq_ignore_ascii_case("param") {
                    (
                        format!("params · {}", self.cmd_suggestions.len()),
                        pal.accent,
                    )
                } else {
                    (
                        format!("{first} args · {}", self.cmd_suggestions.len()),
                        pal.accent,
                    )
                }
            } else {
                (
                    format!("matches · {}", self.cmd_suggestions.len()),
                    pal.accent,
                )
            };
            let tray_hint = "tab · click";
            let hint_w = (tray_hint.len() as u32) * char_w;
            let hint_x = side_x + side_w.saturating_sub(hint_w);
            let title_cols = (hint_x.saturating_sub(side_x + 4 * s) / char_w).max(6) as usize;
            hud::draw_text_argb(
                panel,
                &tray_title,
                side_x,
                tray_hdr_y + s,
                s,
                title_cols,
                tray_ink,
            );
            hud::draw_text_argb(
                panel,
                tray_hint,
                hint_x,
                tray_hdr_y + s,
                s,
                tray_hint.len(),
                pal.muted,
            );

            let tray_y = tray_hdr_y + tray_hdr_h;
            blend_rect_argb(
                panel,
                side_x,
                tray_y,
                side_w,
                tray_h,
                crate::theme::scale_alpha(pal.header_bg, 4, 5),
            );
            draw_tapered_h(
                panel,
                side_x,
                tray_y,
                side_w,
                s,
                crate::theme::scale_alpha(
                    if is_json {
                        pal.secondary
                    } else {
                        pal.border_accent
                    },
                    3,
                    4,
                ),
            );

            let visible_sugs = (tray_h.saturating_sub(4 * s) / sug_row_h).max(1) as usize;
            self.layout.visible_cmd_suggestions = visible_sugs;

            let total_sugs = self.cmd_suggestions.len();
            if self.cmd_selected < self.cmd_suggest_scroll {
                self.cmd_suggest_scroll = self.cmd_selected;
            } else if self.cmd_selected >= self.cmd_suggest_scroll + visible_sugs {
                self.cmd_suggest_scroll = self.cmd_selected + 1 - visible_sugs;
            }
            let max_sc = total_sugs.saturating_sub(visible_sugs);
            self.cmd_suggest_scroll = self.cmd_suggest_scroll.min(max_sc);
            let start = self.cmd_suggest_scroll;
            let end = (start + visible_sugs).min(total_sugs);
            let sug_has_sb = total_sugs > visible_sugs;
            if sug_has_sb {
                self.draw_scrollbar(
                    panel,
                    ox,
                    oy,
                    side_x + side_w.saturating_sub(5 * s),
                    tray_y + 3 * s,
                    tray_h.saturating_sub(6 * s),
                    total_sugs,
                    visible_sugs,
                    self.cmd_suggest_scroll,
                    false,
                    ScrollKind::CmdSuggestions,
                    s,
                );
            }

            let row_inner_w = if sug_has_sb {
                side_w.saturating_sub(9 * s)
            } else {
                side_w.saturating_sub(2 * s)
            };
            let total_cols = (row_inner_w.saturating_sub(12 * s) / char_w).max(14) as usize;
            let max_primary = if is_json {
                (total_cols * 62 / 100).max(18)
            } else {
                (total_cols * 46 / 100).max(12)
            };
            let longest_primary = self.cmd_suggestions[start..end]
                .iter()
                .map(|r| r.primary.chars().count())
                .max()
                .unwrap_or(10);
            let primary_cols = longest_primary.clamp(10, max_primary);
            let detail_x = side_x + 8 * s + (primary_cols as u32 + 2) * char_w;
            let detail_cols =
                (side_x + row_inner_w.saturating_sub(3 * s)).saturating_sub(detail_x) / char_w;

            let mut ry = tray_y + 2 * s;
            for idx in start..end {
                let sug = &self.cmd_suggestions[idx];
                let row_rect = Rect {
                    x: ox + side_x + s,
                    y: oy + ry,
                    w: row_inner_w,
                    h: sug_row_h.saturating_sub(s),
                };
                let is_sel = idx == self.cmd_selected;
                let hovered = self
                    .hover_pos
                    .is_some_and(|(hx, hy)| row_rect.contains(hx, hy));
                let bg = if is_sel {
                    pal.row_sel_bg
                } else if hovered {
                    pal.row_hover_bg
                } else {
                    0
                };
                if bg != 0 {
                    hud::fill_rect_argb(
                        panel,
                        side_x + s,
                        ry,
                        row_inner_w,
                        sug_row_h.saturating_sub(s),
                        bg,
                    );
                }
                if is_sel {
                    hud::fill_rect_argb(
                        panel,
                        side_x + s,
                        ry,
                        2 * s,
                        sug_row_h.saturating_sub(s),
                        if is_json { pal.secondary } else { pal.accent },
                    );
                }
                let primary_ink = if is_sel {
                    if is_json { pal.secondary } else { pal.accent }
                } else if sug.active {
                    pal.ok
                } else {
                    pal.ivory
                };
                let detail_ink = if is_sel || hovered {
                    pal.text
                } else {
                    pal.muted
                };
                hud::draw_text_argb(
                    panel,
                    &sug.primary,
                    side_x + 7 * s,
                    ry + 2 * s,
                    s,
                    primary_cols,
                    primary_ink,
                );
                if detail_cols >= 4 && !sug.detail.is_empty() {
                    hud::draw_text_argb(
                        panel,
                        &sug.detail,
                        detail_x,
                        ry + 2 * s,
                        s,
                        detail_cols as usize,
                        detail_ink,
                    );
                }
                self.layout
                    .hits
                    .push((row_rect, HitTarget::CmdSuggestionRow(idx)));
                ry += sug_row_h;
            }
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
                if on_other || self.session_scope_all {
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
        if self.cmd_focused {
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
        let chars: Vec<char> = self.cmd_input.chars().collect();
        let cursor = self.cmd_cursor.min(chars.len());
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
            let ph_x = if self.cmd_focused {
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
                && !self.cmd_input.is_empty()
                && let Some(sug) = self.cmd_suggestions.get(self.cmd_selected)
                && let Some(comp) = &sug.completion
                && let Some(ghost) = ghost_suffix(&self.cmd_input, comp)
            {
                let used_cols = col_prefix[chars.len()].saturating_sub(scroll_col);
                let rem_cols = input_cols.saturating_sub(used_cols);
                if rem_cols > 0 {
                    let ghost_x = text_x + used_cols as u32 * char_w;
                    hud::draw_text_argb(panel, &ghost, ghost_x, prompt_y, s, rem_cols, pal.muted);
                }
            }
        }
        if self.cmd_focused {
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
