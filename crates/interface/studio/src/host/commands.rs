//! Studio :inspector command application and SESSION console submission bridge.

use super::*;

impl StudioHost {
    /// Executes [`CommandOutcome::Inspector`] uniformly across Native Player
    /// and Web Player (`cap:`, `fit`, `labels`, `kernel`, `toggle-params`,
    /// `max`, `theme`, layout mode, dock, tab, or toggle).
    pub fn apply_inspector_command(&mut self, arg: Option<String>) {
        if let Some(raw) = arg {
            if let Some(rel) = raw.strip_prefix("cap:") {
                self.inspector.open_capsule_item(rel);
            } else if raw.eq_ignore_ascii_case("fit") {
                self.inspector.open_tab(InspectorTab::Graph);
                self.inspector.fit_graph();
            } else if raw.eq_ignore_ascii_case("labels")
                || raw.eq_ignore_ascii_case("label")
                || raw.eq_ignore_ascii_case("lbl")
            {
                self.inspector.open_tab(InspectorTab::Graph);
                let on = self.inspector.toggle_graph_labels();
                self.cmd.show_toast(
                    if on {
                        "node labels: shown"
                    } else {
                        "node labels: hidden (hover still shows)"
                    },
                    false,
                );
            } else if raw.eq_ignore_ascii_case("kernel") || raw.eq_ignore_ascii_case("law") {
                self.inspector.open_tab(InspectorTab::Graph);
                self.inspector.set_graph_pane_mode(GraphPaneMode::Kernel);
            } else if raw.eq_ignore_ascii_case("tool") {
                self.inspector.open_tab(InspectorTab::Graph);
                self.inspector.set_graph_pane_mode(GraphPaneMode::Tool);
            } else if raw.eq_ignore_ascii_case("toggle-params") {
                self.inspector.open_tab(InspectorTab::Graph);
                self.inspector.toggle_graph_params();
            } else if raw.eq_ignore_ascii_case("max")
                || raw.eq_ignore_ascii_case("maximize")
                || raw.eq_ignore_ascii_case("full")
            {
                self.inspector.toggle_maximize();
            } else if let Some(rest) = raw.strip_prefix("compare:") {
                if rest == "off" {
                    if self.compare.close() {
                        self.cmd.show_toast("A/B compare: closed", false);
                    } else {
                        self.cmd.show_toast("A/B compare is not active", false);
                    }
                } else if rest == "swap" {
                    if self.compare.swap()
                        && let Some((a, b)) = self.compare.branches()
                    {
                        self.cmd
                            .show_toast(format!("A/B compare: {a} | {b}"), false);
                    } else {
                        self.cmd.show_toast("A/B compare is not active", true);
                    }
                } else if let Some(ratio_str) = rest.strip_prefix("split:") {
                    if let Ok(r) = ratio_str.parse::<f32>() {
                        self.compare.set_split(r);
                        let pct = (self.compare.split * 100.0).round() as u32;
                        self.cmd.show_toast(format!("A/B curtain: {pct}%"), false);
                    }
                } else if let Some(pair) = rest.strip_prefix("open:")
                    && let Some((a, b)) = pair.split_once('|')
                {
                    self.compare.open(a, b);
                    self.cmd.show_toast(
                        format!("A/B compare: {a} | {b} (drag divider · Esc exit)"),
                        false,
                    );
                }
                self.sync_cursor_hint();
            } else if let Some(rest) = raw.strip_prefix("probe:") {
                match rest {
                    "on" => {
                        self.probe.set_active(true);
                        self.cmd.show_toast("pixel probe: on (Alt+I)", false);
                    }
                    "off" => {
                        self.probe.set_active(false);
                        self.cmd.show_toast("pixel probe: off", false);
                    }
                    "unlock" => {
                        if self.probe.unlock() {
                            self.cmd.show_toast("probe unpinned (live hover)", false);
                        } else {
                            self.cmd.show_toast("probe is not pinned", false);
                        }
                    }
                    _ => {
                        let on = self.probe.toggle();
                        self.cmd.show_toast(
                            if on {
                                "pixel probe: on (hover canvas · click pins)"
                            } else {
                                "pixel probe: off"
                            },
                            false,
                        );
                    }
                }
                self.sync_cursor_hint();
            } else if let Some(rest) = raw.strip_prefix("backdrop:") {
                if rest == "fit" {
                    self.glide_backdrop_reset();
                    self.cmd.show_toast("backdrop: 100% fit", false);
                } else if rest == "1:1" {
                    let vp = self.last_backdrop_vp;
                    let out = self.last_output_size;
                    let z = if vp.width > 0 && vp.height > 0 && out.0 > 0 && out.1 > 0 {
                        play::zoom_for_native_1_to_1(out.0, out.1, vp)
                    } else {
                        1.0
                    };
                    self.glide_backdrop_to(BackdropTransform {
                        pan_x: 0.0,
                        pan_y: 0.0,
                        zoom: z,
                    });
                    let pct = (z * 100.0).round() as u32;
                    self.cmd
                        .show_toast(format!("backdrop: 1:1 native ({pct}%)"), false);
                } else if let Ok(z) = rest.parse::<f32>() {
                    self.glide_backdrop_to(BackdropTransform {
                        pan_x: self.backdrop.pan_x,
                        pan_y: self.backdrop.pan_y,
                        zoom: z,
                    });
                    let pct = (z * 100.0).round() as u32;
                    self.cmd.show_toast(format!("backdrop: {pct}%"), false);
                }
            } else if let Some(rest) = raw.strip_prefix("opacity:") {
                let next = if rest == "reset" {
                    crate::inspector::DEFAULT_GLASS_OPACITY
                } else {
                    rest.parse::<f32>()
                        .unwrap_or(crate::inspector::DEFAULT_GLASS_OPACITY)
                };
                self.inspector.set_glass_opacity(next);
                let pct = (self.inspector.glass_opacity() * 100.0).round() as u32;
                self.cmd
                    .show_toast(format!("studio opacity: {pct}%"), false);
            } else if raw.eq_ignore_ascii_case("theme") || raw.eq_ignore_ascii_case("skin") {
                let next = self.inspector.cycle_theme();
                self.cmd
                    .show_toast(format!("theme: {}", next.label()), false);
            } else if let Some(theme) = InspectorTheme::parse(&raw) {
                self.inspector.set_theme(theme);
                self.cmd
                    .show_toast(format!("theme: {}", theme.label()), false);
            } else if let Some(mode) = GraphLayoutMode::parse(&raw) {
                self.inspector.set_graph_mode(mode);
            } else if let Some(blend) = DockBlend::parse(&raw) {
                self.inspector.set_dock_blend(blend);
                self.cmd.show_toast(
                    match blend {
                        DockBlend::Overlay => "studio dock: overlay (full-viewport player)",
                        DockBlend::Split => "studio dock: split (2-pane)",
                    },
                    false,
                );
            } else if let Some(dock) = InspectorDock::parse(&raw) {
                self.inspector.set_dock(dock);
            } else if let Some(tab) = InspectorTab::parse(&raw) {
                self.inspector.open_tab(tab);
            } else {
                self.inspector.toggle();
            }
        } else {
            self.inspector.toggle();
        }
    }

    /// Executes a `SESSION` console line through [`CommandPalette::execute_for_console`],
    /// appending formatted output lines scoped to the active universe and returning
    /// the resulting [`CommandOutcome`].
    pub fn submit_console_command(
        &mut self,
        line: &str,
        session: &mut Session,
        play: &mut Play,
    ) -> CommandOutcome {
        let global_cmd = is_global_console_command(line);
        let cmd_universe = if global_cmd {
            None
        } else {
            active_universe_name(session)
        };
        let exec = self.cmd.execute_for_console(line, session, play);
        for (text, is_err) in exec.lines {
            self.inspector.push_console_line_in(
                if is_err {
                    ConsoleLineKind::Err
                } else {
                    ConsoleLineKind::Info
                },
                text,
                cmd_universe.clone(),
            );
        }
        exec.outcome
    }
}
