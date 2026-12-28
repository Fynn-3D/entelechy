//! Side detail card (selected protocol event / agent mention) and on-demand
//! live autocomplete popup for the `SESSION` tab.

use entelechy_stage::hud;

use super::super::helpers::short_from;
use super::super::icons::StudioIcon;
use super::super::render::{blend_rect_argb, draw_tapered_h, draw_tapered_v};
use super::super::{HitTarget, Inspector, InspectorFrameInfo, ProtocolEvent, Rect, ScrollKind};
use super::is_agent_working_phase;

impl Inspector {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn render_session_detail_card(
        &mut self,
        panel: &mut hud::Panel,
        info: &InspectorFrameInfo,
        ox: u32,
        oy: u32,
        side_by_side: bool,
        stream_y: u32,
        stream_h: u32,
        side_x: u32,
        side_w: u32,
        detail_h: u32,
        detail_line_h: u32,
        detail_cols: usize,
        visible_detail_lines: usize,
        detail_all_lines: &[String],
        is_live_mention: bool,
        char_w: u32,
        selected_ev: Option<&ProtocolEvent>,
        selected_mention: Option<&entelechy_stage::attention::MentionRecord>,
        s: u32,
    ) {
        let pal = self.theme.palette();
        let show_side = true;
        let has_detail = true;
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
            self.session_ui.detail_scroll = self.session_ui.detail_scroll.min(max_d_scroll);
            let d_start = if is_live_mention {
                max_d_scroll
            } else {
                self.session_ui.detail_scroll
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
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn render_session_autocomplete_popup(
        &mut self,
        panel: &mut hud::Panel,
        ox: u32,
        oy: u32,
        side_by_side: bool,
        stream_y: u32,
        stream_h: u32,
        side_x: u32,
        side_w: u32,
        tray_hdr_h: u32,
        tray_h: u32,
        sug_row_h: u32,
        char_w: u32,
        is_mention: bool,
        is_json: bool,
        s: u32,
    ) {
        let pal = self.theme.palette();
        let show_side = true;
        let popup_active = true;
        if show_side && popup_active {
            let tray_hdr_y = if side_by_side {
                stream_y
            } else {
                stream_y + stream_h + 4 * s
            };
            let trimmed_cmd = self
                .session_ui
                .cmd_input
                .trim_start_matches(':')
                .trim_start();
            let (tray_title, tray_ink) = if is_mention {
                (
                    format!("agents · {}", self.session_ui.cmd_suggestions.len()),
                    pal.ok,
                )
            } else if is_json {
                (
                    format!("protocol json · {}", self.session_ui.cmd_suggestions.len()),
                    pal.secondary,
                )
            } else if trimmed_cmd.is_empty() {
                (
                    format!("commands · {}", self.session_ui.cmd_suggestions.len()),
                    pal.accent,
                )
            } else if trimmed_cmd.contains(char::is_whitespace) {
                let first = trimmed_cmd.split_whitespace().next().unwrap_or("");
                if first.eq_ignore_ascii_case("param") {
                    (
                        format!("params · {}", self.session_ui.cmd_suggestions.len()),
                        pal.accent,
                    )
                } else {
                    (
                        format!("{first} args · {}", self.session_ui.cmd_suggestions.len()),
                        pal.accent,
                    )
                }
            } else {
                (
                    format!("matches · {}", self.session_ui.cmd_suggestions.len()),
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

            let total_sugs = self.session_ui.cmd_suggestions.len();
            if self.session_ui.cmd_selected < self.session_ui.cmd_suggest_scroll {
                self.session_ui.cmd_suggest_scroll = self.session_ui.cmd_selected;
            } else if self.session_ui.cmd_selected
                >= self.session_ui.cmd_suggest_scroll + visible_sugs
            {
                self.session_ui.cmd_suggest_scroll =
                    self.session_ui.cmd_selected + 1 - visible_sugs;
            }
            let max_sc = total_sugs.saturating_sub(visible_sugs);
            self.session_ui.cmd_suggest_scroll = self.session_ui.cmd_suggest_scroll.min(max_sc);
            let start = self.session_ui.cmd_suggest_scroll;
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
                    self.session_ui.cmd_suggest_scroll,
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
            let longest_primary = self.session_ui.cmd_suggestions[start..end]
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
                let sug = &self.session_ui.cmd_suggestions[idx];
                let row_rect = Rect {
                    x: ox + side_x + s,
                    y: oy + ry,
                    w: row_inner_w,
                    h: sug_row_h.saturating_sub(s),
                };
                let is_sel = idx == self.session_ui.cmd_selected;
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
    }
}
