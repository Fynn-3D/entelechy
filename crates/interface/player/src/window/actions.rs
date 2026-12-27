//! Thin native OS effect executor around the unified
//! [`entelechy_studio::dispatch::StudioEffect`] dispatcher shared verbatim with
//! WebAssembly / C ABI hosts (`entelechy-ffi`).

use std::time::Instant;

use entelechy_session::Clipboard;
use entelechy_studio::dispatch::StudioEffect;
use winit::event_loop::ActiveEventLoop;

use super::{SystemClipboard, WindowHooks, WindowRunner};

impl<H: WindowHooks> WindowRunner<H> {
    pub(super) fn apply_studio_effect(
        &mut self,
        effect: StudioEffect,
        event_loop: &ActiveEventLoop,
    ) {
        use crate::inspector::ConsoleLineKind;
        match effect {
            StudioEffect::None => {}
            StudioEffect::Redraw {
                stop_audio,
                refresh_stage,
            } => {
                if stop_audio {
                    self.stop_sound_worker();
                }
                if refresh_stage {
                    self.update_title();
                }
                self.say();
                self.request_ui_redraw();
            }
            StudioEffect::CopyText { text, toast } => {
                let mut clip = SystemClipboard;
                match clip.put(&text) {
                    Ok(()) => self.studio.cmd.show_toast(toast, false),
                    Err(err) => self.studio.cmd.show_toast(err, true),
                }
                self.request_ui_redraw();
            }
            StudioEffect::OpenPath { path, .. } => {
                let view = self.view();
                if self
                    .hooks
                    .open_path(path, &mut self.session, &mut self.play, view)
                {
                    self.after_scene_switch();
                } else {
                    self.say();
                }
            }
            StudioEffect::ForkCapsule { name, .. } => {
                let view = self.view();
                if self
                    .hooks
                    .fork_capsule(name, &mut self.session, &mut self.play, view)
                {
                    self.after_scene_switch();
                } else {
                    self.say();
                }
            }
            StudioEffect::PackCapsule {
                out,
                key,
                title,
                from_console,
            } => {
                let res =
                    self.hooks
                        .pack_capsule(out, key, title, &mut self.session, &mut self.play);
                self.studio
                    .host
                    .report_effect_result(res, from_console, &mut self.play);
                self.say();
                self.request_ui_redraw();
            }
            StudioEffect::StartServe { addr, from_console } => {
                let res = self
                    .hooks
                    .start_serve(addr, &mut self.session, &mut self.play);
                let ok = res.is_ok();
                self.studio
                    .host
                    .report_effect_result(res, from_console, &mut self.play);
                if ok {
                    self.update_title();
                }
                self.request_ui_redraw();
            }
            StudioEffect::AgentControl {
                action,
                from_console,
            } => {
                let res = self
                    .hooks
                    .agent_control(&action, &mut self.session, &mut self.play);
                self.studio
                    .host
                    .report_effect_result(res, from_console, &mut self.play);
                self.request_ui_redraw();
            }
            StudioEffect::RunProtocolJson { line, from_console } => {
                let view = self.view();
                let displayed = self.last_output;
                let started = Instant::now();
                match self.hooks.run_protocol_json(
                    &line,
                    &mut self.session,
                    &mut self.play,
                    view,
                    displayed,
                ) {
                    Ok((op, ok, summary)) => {
                        let ms = started.elapsed().as_secs_f32() * 1000.0;
                        self.studio
                            .inspector
                            .push_protocol_event(&op, "cmd", "", ok, &summary, ms);
                        if from_console {
                            self.studio.inspector.push_console_line(
                                if ok {
                                    ConsoleLineKind::Ok
                                } else {
                                    ConsoleLineKind::Err
                                },
                                &summary,
                            );
                        } else {
                            self.studio.cmd.show_toast(summary, !ok);
                        }
                        self.stop_sound_worker();
                        self.update_title();
                        self.request_ui_redraw();
                    }
                    Err(err) => {
                        self.studio.host.report_effect_result(
                            Err(err),
                            from_console,
                            &mut self.play,
                        );
                        self.request_ui_redraw();
                    }
                }
            }
            StudioEffect::SetFullscreen {
                fullscreen,
                from_console,
            } => {
                let target = fullscreen.unwrap_or_else(|| !self.is_fullscreen());
                let fs = self.set_fullscreen(target);
                self.studio.host.report_effect_info(
                    if fs {
                        "player: fullscreen (f11 to exit)"
                    } else {
                        "player: windowed"
                    },
                    from_console,
                    &mut self.play,
                );
                self.request_ui_redraw();
            }
            StudioEffect::Quit { .. } => {
                let _ = self.confirm();
                event_loop.exit();
            }
        }
    }

    pub(super) fn execute_command_outcome(
        &mut self,
        outcome: crate::cmd::CommandOutcome,
        from_console: bool,
        event_loop: &ActiveEventLoop,
    ) {
        let proto = self.hooks.protocol_status();
        let effect = self.studio.host.dispatch_command_outcome(
            outcome,
            from_console,
            &mut self.session,
            &mut self.play,
            &proto,
        );
        self.apply_studio_effect(effect, event_loop);
    }

    pub(super) fn handle_inspector_action(
        &mut self,
        action: crate::inspector::InspectorAction,
        event_loop: &ActiveEventLoop,
    ) -> bool {
        let proto = self.hooks.protocol_status();
        let Some(effect) = self.studio.host.dispatch_inspector_action(
            action,
            &mut self.session,
            &mut self.play,
            &proto,
        ) else {
            return false;
        };
        self.apply_studio_effect(effect, event_loop);
        true
    }
}
