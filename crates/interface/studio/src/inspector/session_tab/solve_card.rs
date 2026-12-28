//! Frosted Multiverse x Adjoint Solve Basin Card renderer for the `SESSION` tab.

use entelechy_session::Session;
use entelechy_stage::hud;

use super::super::icons::StudioIcon;
use super::super::render::{blend_rect_argb, draw_tapered_v};
use super::super::{HitTarget, Inspector, Rect};

impl Inspector {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn render_session_solve_card(
        &mut self,
        panel: &mut hud::Panel,
        session: &Session,
        focused_u: &str,
        all_branches: &[String],
        ox: u32,
        oy: u32,
        pad_x: u32,
        solve_y: u32,
        inner_w: u32,
        max_solve_h: u32,
        cell_w: u32,
        char_w: u32,
        s: u32,
    ) -> u32 {
        let pal = self.theme.palette();
        if let Some(snap) = self.solve_ui.snapshot.clone()
            && max_solve_h >= 14 * s
        {
            let header_h = 13 * s;
            let show_expanded = !self.solve_ui.collapsed && max_solve_h >= 34 * s;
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
            if let Some(cmp_br) = snap.comparable_branch(focused_u, all_branches) {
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
        }
    }
}
