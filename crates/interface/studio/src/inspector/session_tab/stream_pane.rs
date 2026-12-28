//! Unified Human x AI Co-Creation Stream renderer for the `SESSION` tab.

use entelechy_stage::hud;

use super::super::code_view::contains_ci;
use super::super::helpers::{short_from, wrap_text_cols};
use super::super::render::{blend_rect_argb, draw_tapered_v};
use super::super::{
    ConsoleLineKind, HitTarget, Inspector, InspectorFrameInfo, Rect, ScrollKind, StreamEntry,
};
use super::compact_one_line;

impl Inspector {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn render_session_stream_pane(
        &mut self,
        panel: &mut hud::Panel,
        info: &InspectorFrameInfo,
        ox: u32,
        oy: u32,
        stream_x: u32,
        stream_y: u32,
        stream_w: u32,
        stream_h: u32,
        row_h: u32,
        visible_rows: usize,
        char_w: u32,
        multi_universe: bool,
        filter_by_universe: bool,
        focused_u: &str,
        s: u32,
    ) {
        let pal = self.theme.palette();
        let show_stream = true;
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

            let search_lower = if self.search.open && !self.search.query.trim().is_empty() {
                self.search.query.trim().to_lowercase()
            } else {
                String::new()
            };
            let mut matched_entries = 0usize;
            let text_cols = (stream_w.saturating_sub(14 * s) / char_w).max(8) as usize;
            let cmd_body_cols = text_cols.saturating_sub(7).max(8);
            let mut visual_rows: Vec<VisualStreamRow> =
                Vec::with_capacity(self.session_ui.stream.len());
            for (entry_idx, entry) in self.session_ui.stream.iter().enumerate() {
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
                    self.session_ui.cmd_scroll_from_bottom,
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

            let row_end =
                total_rows.saturating_sub(self.session_ui.cmd_scroll_from_bottom.min(total_rows));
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
                        let Some(StreamEntry::Protocol(ev)) = self.session_ui.stream.get(entry_idx)
                        else {
                            continue;
                        };
                        let rect = Rect {
                            x: ox + stream_x + s,
                            y: oy + y,
                            w: row_w,
                            h: row_h.saturating_sub(s),
                        };
                        let is_sel = self.session_ui.selected_event == Some(ev.seq);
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
                        let proto_u_prefix = if multi_universe && self.session_ui.scope_all {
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
                        let is_sel = self.session_ui.selected_mention == Some(m.id);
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
                        let u_prefix = if multi_universe && self.session_ui.scope_all {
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
    }
}
