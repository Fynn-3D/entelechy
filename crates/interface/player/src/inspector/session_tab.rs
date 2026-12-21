//! `SESSION` tab rendering: unified Human × AI co-creation stream, live
//! Creation Protocol / MCP door, clickable AI op detail card, on-demand
//! autocomplete popup, and sticky command / JSON input box.

use entelechy_session::Session;
use entelechy_session::play::hud;

use super::helpers::{ghost_suffix, short_from, wrap_text_cols};
use super::{
    ConsoleLineKind, HitTarget, Inspector, InspectorFrameInfo, Rect, ScrollKind, StreamEntry,
};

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

        let show_popup = self.cmd_popup_visible();
        if show_popup {
            self.cmd_suggestions =
                crate::cmd::CommandPalette::default().suggest(&self.cmd_input, session);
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
        let clr_w = (3 * cell_w + 8) * s;
        let help_w = (cell_w + 8) * s;
        let clr_x = pad_x + inner_w.saturating_sub(clr_w);
        let help_x = clr_x.saturating_sub(help_w + 3 * s);
        self.draw_button(
            panel,
            ox,
            oy,
            help_x,
            bar_y,
            help_w,
            bar_h,
            "?",
            s,
            false,
            HitTarget::CmdHelp,
        );
        self.draw_button(
            panel,
            ox,
            oy,
            clr_x,
            bar_y,
            clr_w,
            bar_h,
            "clr",
            s,
            false,
            HitTarget::CmdClear,
        );

        let door_btn_right = help_x.saturating_sub(4 * s);
        let (door_label, door_target) = if info.protocol.serving {
            if info.protocol.attach_command().is_some() {
                ("copy mcp", HitTarget::CopyMcp)
            } else {
                ("listen", HitTarget::StartServe)
            }
        } else {
            ("serve :7788", HitTarget::StartServe)
        };
        let door_w = (door_label.len() as u32 * cell_w + 8) * s;
        let door_x = door_btn_right.saturating_sub(door_w);
        self.draw_button(
            panel,
            ox,
            oy,
            door_x,
            bar_y,
            door_w,
            bar_h,
            door_label,
            s,
            true,
            door_target,
        );

        let dot_col = if info.protocol.serving {
            pal.ok
        } else {
            pal.muted
        };
        hud::fill_rect_argb(panel, pad_x, bar_y + 4 * s, 4 * s, 4 * s, dot_col);
        let status_txt = match &info.protocol.listen_addr {
            Some(addr) => {
                let port = addr.rsplit(':').next().unwrap_or(addr.as_str());
                if self.protocol_seq > 0 {
                    format!(":{port} · {}ai", self.protocol_seq)
                } else {
                    format!(":{port}")
                }
            }
            None if info.protocol.serving => "stdio".to_owned(),
            None => "offline".to_owned(),
        };
        let status_x = pad_x + 8 * s;
        let status_cols = (door_x.saturating_sub(status_x + 4 * s) / char_w).max(4) as usize;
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

        // ---- Vertical budget: unified stream + optional detail OR typing popup + sticky input ----
        let input_h = 18 * s;
        let input_y = body_y + body_h.saturating_sub(input_h + 4 * s);
        let stream_y = bar_y + bar_h + 4 * s;
        let avail_h = input_y.saturating_sub(stream_y + 4 * s);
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
        let row_h = 12 * s;
        let side_by_side = width >= 560 * s && (popup_active || selected_ev.is_some());
        let col_gap = 8 * s;
        let (stream_x, stream_w, side_x, side_w) = if side_by_side {
            let sw = inner_w.saturating_sub(col_gap) * 52 / 100;
            let rw = inner_w.saturating_sub(sw + col_gap);
            (pad_x, sw, pad_x + sw + col_gap, rw)
        } else {
            (pad_x, inner_w, pad_x, inner_w)
        };

        let min_stream_h = 4 * row_h + 8 * s;
        let max_detail_h = if side_by_side {
            avail_h
        } else {
            avail_h.saturating_sub(min_stream_h + 4 * s)
        };
        let max_detail_lines =
            ((max_detail_h.saturating_sub(22 * s)) / (10 * s)).clamp(2, 8) as usize;
        let detail_cols = (side_w.saturating_sub(10 * s) / char_w).max(12) as usize;
        let detail_wrapped: Vec<String> = selected_ev
            .as_ref()
            .map(|ev| {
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
                if all_lines.len() > max_detail_lines && max_detail_lines >= 2 {
                    let hidden = all_lines.len() - (max_detail_lines - 1);
                    all_lines.truncate(max_detail_lines - 1);
                    all_lines.push(format!("... +{hidden} more · [copy]"));
                } else {
                    all_lines.truncate(max_detail_lines);
                }
                all_lines
            })
            .unwrap_or_default();
        let detail_h = if selected_ev.is_some() {
            if side_by_side {
                avail_h
            } else {
                (22 + detail_wrapped.len().max(1) as u32 * 10) * s
            }
        } else {
            0
        };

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

        hud::fill_rect_argb(panel, stream_x, stream_y, stream_w, stream_h, pal.card_bg);
        hud::stroke_rect_argb(
            panel,
            stream_x,
            stream_y,
            stream_w,
            stream_h,
            s,
            pal.border_subtle,
        );

        enum VisualStreamRow {
            Console { kind: ConsoleLineKind, text: String },
            Protocol(usize),
        }

        let text_cols = (stream_w.saturating_sub(14 * s) / char_w).max(8) as usize;
        let mut visual_rows: Vec<VisualStreamRow> = Vec::with_capacity(self.stream.len());
        for (entry_idx, entry) in self.stream.iter().enumerate() {
            match entry {
                StreamEntry::Console(line) => {
                    for wrapped in wrap_text_cols(&line.text, text_cols, "  ") {
                        visual_rows.push(VisualStreamRow::Console {
                            kind: line.kind,
                            text: wrapped,
                        });
                    }
                }
                StreamEntry::Protocol(_) => {
                    visual_rows.push(VisualStreamRow::Protocol(entry_idx));
                }
            }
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
                VisualStreamRow::Console { kind, text } => {
                    let col = match kind {
                        ConsoleLineKind::Prompt if text.starts_with('{') => pal.secondary,
                        ConsoleLineKind::Prompt => pal.accent,
                        ConsoleLineKind::Info => pal.text,
                        ConsoleLineKind::Ok => pal.ok,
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
                    let bg = if is_sel {
                        pal.row_sel_bg
                    } else if hovered {
                        pal.row_hover_bg
                    } else if !ev.ok {
                        pal.err_bg
                    } else {
                        pal.header_bg
                    };
                    hud::fill_rect_argb(panel, stream_x + s, y, row_w, row_h.saturating_sub(s), bg);
                    hud::fill_rect_argb(
                        panel,
                        stream_x + s,
                        y,
                        2 * s,
                        row_h.saturating_sub(s),
                        if ev.ok { pal.ok } else { pal.err },
                    );
                    let badge_x = stream_x + 5 * s;
                    hud::draw_text_argb(
                        panel,
                        "ai",
                        badge_x,
                        y + 2 * s,
                        s,
                        2,
                        if ev.ok { pal.secondary } else { pal.err },
                    );

                    let right_meta = format!("{} {:.1}ms", short_from(&ev.from), ev.elapsed_ms);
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

                    let left_x = badge_x + 3 * char_w;
                    let left_cols =
                        (right_x.saturating_sub(left_x + 4 * s) / char_w).max(4) as usize;
                    if ev.detail.is_empty() {
                        hud::draw_text_argb(
                            panel,
                            &ev.op,
                            left_x,
                            y + 2 * s,
                            s,
                            left_cols,
                            if ev.ok { pal.ivory } else { pal.err },
                        );
                    } else {
                        let left_txt = format!("{} {}", ev.op, ev.detail);
                        hud::draw_text_argb(
                            panel,
                            &left_txt,
                            left_x,
                            y + 2 * s,
                            s,
                            left_cols,
                            if ev.ok { pal.ivory } else { pal.err },
                        );
                    }
                    self.layout
                        .hits
                        .push((rect, HitTarget::SelectProtocolEvent(ev.seq)));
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

        // ---- 2a. Selected AI Event Detail Card (when inspecting a protocol row) ----
        if let Some(ev) = selected_ev {
            let dy = if side_by_side {
                stream_y
            } else {
                stream_y + stream_h + 4 * s
            };
            hud::fill_rect_argb(panel, side_x, dy, side_w, detail_h, pal.header_bg);
            hud::stroke_rect_argb(
                panel,
                side_x,
                dy,
                side_w,
                detail_h,
                s,
                if ev.ok { pal.border_accent } else { pal.err },
            );
            let copy_w = (4 * cell_w + 8) * s;
            let copy_x = side_x + side_w.saturating_sub(copy_w + 4 * s);
            self.draw_button(
                panel,
                ox,
                oy,
                copy_x,
                dy + 3 * s,
                copy_w,
                11 * s,
                "copy",
                s,
                false,
                HitTarget::CopyProtocolEvent(ev.seq),
            );
            let hdr = if ev.detail.is_empty() {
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
            let hdr_cols = (copy_x.saturating_sub(side_x + 8 * s) / char_w).max(6) as usize;
            hud::draw_text_argb(
                panel,
                &hdr,
                side_x + 5 * s,
                dy + 4 * s,
                s,
                hdr_cols,
                pal.accent,
            );
            let mut ly = dy + 17 * s;
            for line in &detail_wrapped {
                if !ev.ok {
                    hud::draw_text_argb(panel, line, side_x + 5 * s, ly, s, detail_cols, pal.err);
                } else if let Some(code) = line.strip_prefix("> ") {
                    hud::draw_text_argb(panel, ">", side_x + 5 * s, ly, s, 1, pal.secondary);
                    hud::draw_text_argb(
                        panel,
                        code,
                        side_x + 5 * s + 2 * char_w,
                        ly,
                        s,
                        detail_cols.saturating_sub(2).max(4),
                        pal.ivory,
                    );
                } else {
                    let ink = if line.starts_with("... +") {
                        pal.muted
                    } else if line.starts_with("published:")
                        || line.starts_with("written:")
                        || line.starts_with("set ")
                        || line.starts_with("opened ")
                    {
                        pal.ok
                    } else {
                        pal.text
                    };
                    hud::draw_text_argb(panel, line, side_x + 5 * s, ly, s, detail_cols, ink);
                }
                ly += 10 * s;
            }
        }

        // ---- 2b. On-Demand Live Autocomplete Popup (shown while typing or Tab) ----
        let is_json = self.cmd_input.trim_start().starts_with('{');
        if popup_active {
            let tray_hdr_y = if side_by_side {
                stream_y
            } else {
                stream_y + stream_h + 4 * s
            };
            let trimmed_cmd = self.cmd_input.trim_start_matches(':').trim_start();
            let (tray_title, tray_ink) = if is_json {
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
            hud::fill_rect_argb(panel, side_x, tray_y, side_w, tray_h, pal.header_bg);
            hud::stroke_rect_argb(
                panel,
                side_x,
                tray_y,
                side_w,
                tray_h,
                s,
                if is_json {
                    pal.secondary
                } else {
                    pal.border_accent
                },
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

        // ---- 3. Bottom Sticky Input Box with Inline Ghost Completion ----
        let input_rect = Rect {
            x: ox + pad_x,
            y: oy + input_y,
            w: inner_w,
            h: input_h,
        };
        hud::fill_rect_argb(panel, pad_x, input_y, inner_w, input_h, pal.input_bg);
        hud::stroke_rect_argb(
            panel,
            pad_x,
            input_y,
            inner_w,
            input_h,
            s,
            if self.cmd_focused {
                if is_json { pal.secondary } else { pal.accent }
            } else {
                pal.border_subtle
            },
        );
        let prompt_y = input_y + 5 * s;
        hud::draw_text_argb(
            panel,
            if is_json { ">" } else { ":" },
            pad_x + 5 * s,
            prompt_y,
            s,
            1,
            if is_json { pal.secondary } else { pal.accent },
        );
        let text_x = pad_x + 13 * s;
        let input_cols = (inner_w.saturating_sub(18 * s) / char_w).max(6) as usize;
        let chars: Vec<char> = self.cmd_input.chars().collect();
        let cursor = self.cmd_cursor.min(chars.len());
        let scroll = if cursor >= input_cols {
            cursor + 1 - input_cols
        } else {
            0
        };
        let shown: String = chars[scroll..(scroll + input_cols).min(chars.len())]
            .iter()
            .collect();
        if shown.is_empty() {
            let ph_x = if self.cmd_focused {
                text_x + 4 * s
            } else {
                text_x
            };
            let ph_cols = input_cols.saturating_sub(1).max(4);
            hud::draw_text_argb(
                panel,
                "type cmd, { json, or tab",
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
                let used_cols = chars.len().saturating_sub(scroll);
                let rem_cols = input_cols.saturating_sub(used_cols);
                if rem_cols > 0 {
                    let ghost_x = text_x + used_cols as u32 * char_w;
                    hud::draw_text_argb(panel, &ghost, ghost_x, prompt_y, s, rem_cols, pal.muted);
                }
            }
        }
        if self.cmd_focused {
            let caret_col = cursor.saturating_sub(scroll);
            let caret_x = text_x + caret_col as u32 * char_w;
            if caret_x + 2 * s < pad_x + inner_w {
                hud::fill_rect_argb(
                    panel,
                    caret_x,
                    prompt_y.saturating_sub(s),
                    2 * s,
                    9 * s,
                    if is_json { pal.secondary } else { pal.accent },
                );
            }
        }
        self.layout.hits.push((input_rect, HitTarget::CmdInputBox));
    }
}
