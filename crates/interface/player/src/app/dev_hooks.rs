//! Interactive Player `WindowHooks` implementation, Creation Protocol bridge,
//! and background scene/capsule reload.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::mpsc::Receiver;
use std::time::{Duration, Instant};

use entelechy_player::window::{SystemClipboard, WindowHooks, WindowRunner};
use entelechy_protocol::shell::{ShellBridge, ShellStepOutcome, TargetMeta};
use entelechy_session::{Session, ShellRoute};
use entelechy_stage::hud::{StageCard, loading_card};
use entelechy_stage::{Placement, Play, View};
use serde_json::{Value as Json, json};
use winit::event_loop::ActiveEventLoop;

use super::agent::AgentSupervisor;
use super::cli::{Target, resolve_path_target, resolve_spec_target};
use super::stage::{LoadedScene, OpenedCapsuleInfo, PendingLoad, StageEnv};

pub(crate) struct PendingOpen {
    id: Json,
    requested: String,
    title: String,
    kind: &'static str,
    reply: entelechy_protocol::Reply,
}

pub(crate) struct PendingAttentionWatch {
    incoming: entelechy_protocol::Incoming,
    since: u64,
    since_visual: Option<u64>,
    agent: Option<String>,
    deadline: Instant,
}

pub(crate) struct ShellHost {
    pub(crate) bridge: ShellBridge,
    pub(crate) play: Play,
}

pub(crate) struct DevHooks {
    pub(crate) stage: StageEnv,
    pub(crate) empty_stage: bool,
    pub(crate) loading: Option<PendingLoad>,
    pub(crate) pending_open: Option<PendingOpen>,
    pub(crate) requests: Option<Receiver<entelechy_protocol::Incoming>>,
    pub(crate) pending_watches: Vec<PendingAttentionWatch>,
    pub(crate) agent_supervisor: Option<AgentSupervisor>,
    pub(crate) deferred: VecDeque<entelechy_protocol::Incoming>,
    pub(crate) answers: entelechy_protocol::Answers,
    pub(crate) folder: Vec<String>,
    pub(crate) folder_allow: Vec<String>,
    pub(crate) shell: Option<ShellHost>,
    pub(crate) shell_swapped: bool,
}

fn attention_is_mutating(req: &Json) -> bool {
    req.get("mark").is_some()
        || req.get("pin").and_then(Json::as_bool) == Some(true)
        || req.get("reply").is_some()
        || req.get("progress").is_some()
        || req.get("intent_status").is_some()
}

fn drain_pending_watches(runner: &mut WindowRunner<DevHooks>) {
    if runner.hooks.pending_watches.is_empty() {
        return;
    }
    let now_inst = Instant::now();
    let cur_seq = runner.play.attention().seq();
    let cur_vis = runner.play.visual_seq();
    let mut ready = Vec::new();
    let mut i = 0;
    while i < runner.hooks.pending_watches.len() {
        let w = &runner.hooks.pending_watches[i];
        let woke = cur_seq > w.since
            || w.since_visual.is_some_and(|v| cur_vis > v)
            || runner
                .play
                .attention()
                .has_pending_mention_for(w.agent.as_deref(), w.since);
        if woke || now_inst >= w.deadline {
            ready.push((runner.hooks.pending_watches.remove(i), woke));
        } else {
            i += 1;
        }
    }
    if ready.is_empty() {
        return;
    }
    let view = runner.view();
    runner.session.set_window(Some((view.window, view.scale)));
    let displayed = runner.last_output();
    for (watch, woke) in ready {
        let Ok((id, req)) = watch.incoming.parsed.as_ref() else {
            continue;
        };
        let result = entelechy_protocol::attention::handle_window(
            &mut runner.session,
            &mut runner.play,
            view,
            displayed,
            req,
        )
        .map(|mut ans| {
            if let Some(obj) = ans.as_object_mut() {
                obj.insert("watched".to_owned(), json!(true));
                obj.insert("woke_on_change".to_owned(), json!(woke));
            }
            ans
        });
        let envelope = entelechy_protocol::envelope(id, result);
        if let Some(shell) = &mut runner.hooks.shell {
            let req_str = serde_json::to_string(req).unwrap_or_default();
            shell.bridge.record_protocol_event(
                1,
                &watch.incoming.from,
                "attention",
                &req_str,
                &envelope,
                0.0,
            );
            shell.play.wake();
        }
        watch.incoming.reply.send(envelope);
    }
}

impl DevHooks {
    fn apply_loaded(
        runner: &mut WindowRunner<Self>,
        mut loaded: LoadedScene,
    ) -> Option<OpenedCapsuleInfo> {
        let capsule_opened = loaded.capsule_opened.take();
        let sandboxed = loaded.session.capsule_trust().is_some_and(|t| t.sandboxed)
            || capsule_opened.as_ref().is_some_and(|c| c.trust.sandboxed);
        if !sandboxed {
            loaded.session.give_clipboard(Box::new(SystemClipboard));
        }
        if let Some(path) = &loaded.label {
            loaded.play.say(format!("opened {}", path.display()));
        }
        let now_s = loaded.play.now();
        loaded
            .play
            .attention_mut()
            .carry_agents_from(runner.play.attention(), now_s);
        for w in &mut runner.hooks.pending_watches {
            w.since = 0;
        }
        runner.session = loaded.session;
        runner.play = loaded.play;
        runner.hooks.empty_stage = false;
        runner.hooks.loading = None;
        runner.hooks.answers = entelechy_protocol::Answers::new();

        runner.after_scene_switch();
        if let Some((width, height)) = loaded.initial_size {
            runner.last_size = (width, height);
            if loaded.from_cli {
                runner.fit_initial_output(width, height);
            }
        }
        capsule_opened
    }

    fn switch_target_checked(
        &mut self,
        target: Target,
        label: Option<PathBuf>,
        session: &mut Session,
        play: &mut Play,
        view: View,
    ) -> Result<(String, &'static str), String> {
        let kind = match &target {
            Target::Replay(_) => "replay",
            Target::Organ(_) | Target::OverlayScene(_) => "organ",
            Target::Capsule { .. } => "capsule",
            Target::Scene(_) | Target::EmptyStage => "scene",
        };
        let _ = play.confirm(session);
        let pending = self
            .stage
            .spawn_load(target, Vec::new(), false, view, label)?;
        let title = pending.title.clone();

        if let Some(superseded) = self.pending_open.take() {
            superseded.reply.send(entelechy_protocol::envelope(
                &superseded.id,
                Err(json!({ "message": "superseded by another `open`" })),
            ));
        }
        if let Ok((stage_session, mut stage_play)) = self.stage.open_placeholder() {
            let badge = self.stage.badge();
            let card = loading_card(&badge, &pending.title, &pending.progress);
            stage_play.set_stage_card(Some(card));
            *session = stage_session;
            *play = stage_play;
        }
        self.empty_stage = false;
        self.loading = Some(pending);
        Ok((title, kind))
    }

    fn switch_to_checked(
        &mut self,
        path: &Path,
        session: &mut Session,
        play: &mut Play,
        view: View,
    ) -> Result<(String, &'static str), String> {
        let target = path
            .to_str()
            .map(resolve_spec_target)
            .unwrap_or_else(|| resolve_path_target(path))?;
        self.switch_target_checked(target, Some(path.to_path_buf()), session, play, view)
    }

    /// Detects a signed `.entc` Shell cartridge (`device.read.stage`) dropped
    /// or opened over a running world and hot-swaps it in-place on the shared
    /// `Warm` backend without interrupting the target world or its audio.
    fn try_hot_swap_shell_capsule(
        &mut self,
        path: &Path,
        play: &mut Play,
        view: View,
    ) -> Option<Result<(), String>> {
        if self.empty_stage || !path.is_file() {
            return None;
        }
        let bytes = std::fs::read(path).ok()?;
        if !entelechy_session::capsule::is_capsule_bytes(&bytes) {
            return None;
        }
        let verified = match entelechy_session::capsule::Capsule::verify(&bytes) {
            Ok(v) => v,
            Err(err) => return Some(Err(err)),
        };
        if !ShellBridge::is_shell_capsule(&verified) {
            return None;
        }
        let title = verified.trust.title.clone();
        let badge = format!(
            "{} · ent://{}",
            verified.trust.badge_label(),
            verified.trust.world_hash_short()
        );
        let bridge = match ShellBridge::open_verified_capsule_on_warm(
            &self.stage.warm,
            verified,
            &entelechy_session::capsule::SandboxPolicy::default(),
        ) {
            Ok(bridge) => bridge,
            Err(err) => return Some(Err(err)),
        };
        let win_w = view.window[0].round().max(1.0) as u32;
        let win_h = view.window[1].round().max(1.0) as u32;
        let mut shell_play = Play::new(entelechy_player::window::clock);
        shell_play.set_standalone(true);
        shell_play.landed(
            Some(Placement {
                x: 0,
                y: 0,
                width: win_w,
                height: win_h,
            }),
            (win_w, win_h),
        );
        shell_play.wake();
        self.shell = Some(ShellHost {
            bridge,
            play: shell_play,
        });
        self.shell_swapped = true;
        play.wake();
        eprintln!("shell cartridge hot-swapped: {title} ({badge}, F12 to toggle)");
        play.say(format!("shell cartridge: {title} (F12 to toggle)"));
        Some(Ok(()))
    }

    fn switch_to(
        &mut self,
        path: &Path,
        session: &mut Session,
        play: &mut Play,
        view: View,
    ) -> bool {
        if let Some(res) = self.try_hot_swap_shell_capsule(path, play, view) {
            if let Err(why) = res {
                play.say(format!("shell cartridge failed: {why}"));
            }
            return false;
        }
        match self.switch_to_checked(path, session, play, view) {
            Ok(_) => true,
            Err(why) => {
                let message = format!("open failed: {why}");
                if self.empty_stage {
                    play.set_stage_card(Some(self.stage.empty_card(Some(&message))));
                }
                play.say(message);
                false
            }
        }
    }
}

impl WindowHooks for DevHooks {
    fn initial_title(&self) -> &str {
        "Entelechy Player"
    }

    fn title(&self, session: &Session) -> String {
        let listen = self
            .stage
            .listen_bound
            .as_deref()
            .map(|bound| format!(" — {bound}"))
            .unwrap_or_default();
        if let Some(loading) = &self.loading {
            return format!("Entelechy Player: {}{listen}", loading.title);
        }
        if self.empty_stage {
            return format!("Entelechy Player{listen}");
        }
        if session.stage_tile_count() >= 2 {
            let st = session.stage_status();
            let focused = st.focused_branch.as_deref().unwrap_or("main");
            let page_tag = if st.total_pages > 1 {
                format!(" · p{}/{}", st.page + 1, st.total_pages)
            } else {
                String::new()
            };
            let mode = if st.active {
                format!(
                    "Multiverse [{}x{}{page_tag} · focus: {focused} · {}]",
                    st.cols,
                    st.rows,
                    st.background.as_str().to_uppercase()
                )
            } else {
                format!(
                    "{focused} [{}/{}{page_tag} · F2 grid]",
                    st.focused_index + 1,
                    st.total_branches
                )
            };
            return format!("Entelechy Player — {mode}{listen}");
        }
        let shell_tag = if let Some(shell) = self.shell.as_ref().filter(|s| s.bridge.is_active()) {
            match shell.bridge.session().capsule_trust() {
                Some(t) => format!(" [{}]", t.title),
                None => " [Shell]".to_owned(),
            }
        } else {
            String::new()
        };
        if let Some(trust) = session.capsule_trust() {
            return format!(
                "Entelechy Player: {} {}{shell_tag}{listen}",
                trust.title,
                trust.badge_label()
            );
        }
        let name = session
            .organ_info()
            .map(|organ| organ.title.clone())
            .or_else(|| session.graph().map(|graph| graph.name.clone()))
            .unwrap_or_else(|| "no scene".into());
        let fork_tag = session
            .forked_from()
            .map(|parent| {
                format!(
                    " [fork ← ent:{}]",
                    entelechy_session::pq::encode_hex(&parent[..6])
                )
            })
            .unwrap_or_default();
        let folder = session
            .chosen_folder()
            .and_then(|dir| dir.file_name())
            .map(|name| format!(" — {}", name.to_string_lossy()))
            .unwrap_or_default();
        format!("Entelechy Player: {name}{fork_tag}{folder}{shell_tag}{listen}")
    }

    fn poll_pending(runner: &mut WindowRunner<Self>, event_loop: &ActiveEventLoop) {
        if let Some(loading) = &runner.hooks.loading {
            match loading.receiver.try_recv() {
                Ok(Ok(loaded)) => {
                    let capsule_opened = Self::apply_loaded(runner, loaded);
                    if let Some(opened) = runner.hooks.pending_open.take() {
                        let mut answer = json!({
                            "opened": opened.requested,
                            "scene": runner.session.root().display().to_string(),
                            "title": opened.title,
                            "kind": opened.kind,
                            "loaded": runner.session.graph().is_some(),
                            "refused": runner.session.why_no_scene(),
                        });
                        if let Some(info) = capsule_opened {
                            let trust = &info.trust;
                            if !info.forked_overlay {
                                answer["scene"] =
                                    json!(format!("ent://{}", trust.world_hash_hex()));
                            } else {
                                answer["kind"] = json!("fork");
                                answer["forked_from"] =
                                    json!(format!("ent://{}", trust.world_hash_hex()));
                            }
                            answer["title"] = json!(trust.title);
                            answer["capsule"] = json!({
                                "title": trust.title,
                                "suite": trust.suite.name(),
                                "standard": trust.suite.standard(),
                                "author_fingerprint": trust.author_fingerprint,
                                "world_hash": trust.world_hash_hex(),
                                "uri": format!("ent://{}", trust.world_hash_hex()),
                                "parent_world_hash": trust.parent_world_hash_hex(),
                                "capabilities": trust.capabilities,
                                "max_budget": trust.max_budget,
                                "ir_modules": trust.ir_hashes.len(),
                                "proof_count": trust.proofs.len(),
                                "forkable": trust.forkable,
                                "source_count": trust.source_count,
                                "sandboxed": trust.sandboxed,
                                "forked_overlay": info.forked_overlay,
                            });
                            if !info.warnings.is_empty() {
                                answer["warnings"] = json!(info.warnings);
                            }
                        } else if let Some(trust) = runner.session.capsule_trust() {
                            answer["scene"] = json!(format!("ent://{}", trust.world_hash_hex()));
                            answer["title"] = json!(trust.title);
                            answer["capsule"] = json!({
                                "suite": trust.suite.name(),
                                "standard": trust.suite.standard(),
                                "author_fingerprint": trust.author_fingerprint,
                                "world_hash": trust.world_hash_hex(),
                                "parent_world_hash": trust.parent_world_hash_hex(),
                                "capabilities": trust.capabilities,
                                "max_budget": trust.max_budget,
                                "forkable": trust.forkable,
                                "sandboxed": trust.sandboxed,
                            });
                        }
                        if let Some(organ) = runner.session.organ_info() {
                            answer["title"] = json!(organ.title);
                            answer["organ"] = entelechy_protocol::organ::organ_info_json(
                                organ,
                                &runner.session.overlay_relative_paths(),
                            );
                        }
                        opened
                            .reply
                            .send(entelechy_protocol::envelope(&opened.id, Ok(answer)));
                    }
                }
                Ok(Err(why)) => {
                    if let Some(opened) = runner.hooks.pending_open.take() {
                        opened.reply.send(entelechy_protocol::envelope(
                            &opened.id,
                            Err(json!({ "message": &why })),
                        ));
                    }
                    if let Ok((stage_session, stage_play)) = runner.hooks.stage.open_empty() {
                        runner.session = stage_session;
                        runner.play = stage_play;
                    }
                    runner.hooks.empty_stage = true;
                    runner.hooks.loading = None;
                    let card = runner.hooks.stage.empty_card(Some(&why));
                    runner.play.set_stage_card(Some(card));
                    runner.play.say(why);
                    runner.after_scene_switch();
                    return;
                }
                Err(_) => {
                    let badge = runner.hooks.stage.badge();
                    let card = if loading.fusing.load(Ordering::Acquire) {
                        StageCard {
                            badge,
                            title: Some(loading.title.clone()),
                            progress: Some(0.95),
                            failed: false,
                            detail: "building fused pipelines...".to_owned(),
                        }
                    } else {
                        loading_card(&badge, &loading.title, &loading.progress)
                    };
                    runner.play.set_stage_card(Some(card));
                    return;
                }
            }
        }

        if let Some(sup) = &mut runner.hooks.agent_supervisor {
            sup.poll();
        }
        drain_pending_watches(runner);

        let mut pending = std::mem::take(&mut runner.hooks.deferred);
        if let Some(requests) = &runner.hooks.requests {
            while let Ok(incoming) = requests.try_recv() {
                pending.push_back(incoming);
            }
        } else if pending.is_empty() {
            return;
        }
        if !pending.is_empty() || runner.hooks.answers.is_waiting() {
            runner.confirm();
        }
        let had_pending = !pending.is_empty();
        let mut composed = false;
        let mut universe_changed = false;
        let mut opened_new = false;
        let mut answers = std::mem::take(&mut runner.hooks.answers);
        let mut quit = {
            let mut served = ServedRunner(runner);
            answers.poll(&mut served)
        };
        const MAX_PROTOCOL_DRAIN: Duration = Duration::from_millis(40);
        let drain_started = Instant::now();
        let mut processed = 0usize;
        while let Some(incoming) = pending.pop_front() {
            if should_yield_protocol_drain(processed, drain_started.elapsed(), MAX_PROTOCOL_DRAIN) {
                pending.push_front(incoming);
                runner.hooks.deferred = pending;
                break;
            }
            if incoming.op() == Some("attention")
                && let Ok((id, req)) = incoming.parsed.as_ref()
                && let Some(watch_ms) = req.get("watch_ms").and_then(Json::as_u64)
                && watch_ms > 0
                && !attention_is_mutating(req)
            {
                if let Err(error) = entelechy_protocol::ops::check(req) {
                    incoming
                        .reply
                        .send(entelechy_protocol::envelope(id, Err(error)));
                    continue;
                }
                let now_s = runner.play.now();
                let agent = req
                    .get("agent")
                    .and_then(Json::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_owned);
                if let Some(ref name) = agent {
                    runner.play.attention_mut().heartbeat_agent(name, now_s);
                }
                let cur_seq = runner.play.attention().seq();
                let since = req.get("since").and_then(Json::as_u64).unwrap_or(cur_seq);
                let since_visual = req.get("since_visual").and_then(Json::as_u64);
                let already_ready = cur_seq > since
                    || since_visual.is_some_and(|v| runner.play.visual_seq() > v)
                    || runner
                        .play
                        .attention()
                        .has_pending_mention_for(agent.as_deref(), since);
                if !already_ready {
                    let cap_ms = watch_ms.min(30_000);
                    runner.hooks.pending_watches.push(PendingAttentionWatch {
                        incoming,
                        since,
                        since_visual,
                        agent,
                        deadline: Instant::now() + Duration::from_millis(cap_ms),
                    });
                    continue;
                }
            }
            if incoming.op() == Some("open") {
                if answers.is_waiting() {
                    pending.push_front(incoming);
                    runner.hooks.deferred = pending;
                    break;
                }
                let Ok((id, request)) = incoming.parsed.as_ref() else {
                    continue;
                };
                if let Err(error) = entelechy_protocol::ops::check(request) {
                    incoming
                        .reply
                        .send(entelechy_protocol::envelope(id, Err(error)));
                    continue;
                }
                let organ_req = request
                    .get("organ")
                    .and_then(Json::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty());
                let scene_req = request
                    .get("scene")
                    .and_then(Json::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty());
                let overlay_req = request
                    .get("overlay")
                    .and_then(Json::as_bool)
                    .unwrap_or(false);
                let fork_req = request.get("fork").and_then(Json::as_bool).map(|want| {
                    if want {
                        entelechy_session::capsule::CapsuleForkMode::RequireFork
                    } else {
                        entelechy_session::capsule::CapsuleForkMode::BundleOnly
                    }
                });
                let (requested, target_res) = if let Some(organ) = organ_req {
                    (organ.to_owned(), Ok(Target::Organ(organ.to_owned())))
                } else if let Some(scene) = scene_req {
                    let target =
                        if entelechy_session::capsule::transport::WorldUri::is_capsule_target(scene)
                        {
                            resolve_spec_target(scene).map(|t| match t {
                                Target::Capsule { spec, .. } => Target::Capsule {
                                    spec,
                                    fork_mode: fork_req,
                                },
                                other => other,
                            })
                        } else if overlay_req {
                            let p = Path::new(scene);
                            if p.is_dir()
                                || p.extension()
                                    .and_then(|e| e.to_str())
                                    .is_some_and(|e| e.eq_ignore_ascii_case("json"))
                            {
                                Ok(Target::Organ(scene.to_owned()))
                            } else {
                                Ok(Target::OverlayScene(p.to_path_buf()))
                            }
                        } else {
                            resolve_spec_target(scene)
                        };
                    (scene.to_owned(), target)
                } else {
                    incoming.reply.send(entelechy_protocol::envelope(
                        id,
                        Err(json!({ "message": "`open` needs `scene` or `organ`" })),
                    ));
                    continue;
                };
                let view = runner.view();
                if let Some(scene) = scene_req
                    && runner.session.allowed_read(Path::new(scene)).is_ok()
                    && let Some(res) = runner.hooks.try_hot_swap_shell_capsule(
                        Path::new(scene),
                        &mut runner.play,
                        view,
                    )
                {
                    match res {
                        Ok(()) => {
                            let title = runner
                                .hooks
                                .shell
                                .as_ref()
                                .and_then(|s| s.bridge.session().capsule_trust())
                                .map(|t| t.title.clone())
                                .unwrap_or_else(|| "shell".to_owned());
                            runner.after_shell_swap();
                            let _ = runner.hooks.take_shell_swapped();
                            incoming.reply.send(entelechy_protocol::envelope(
                                id,
                                Ok(json!({
                                    "opened": requested,
                                    "title": title,
                                    "kind": "shell-capsule",
                                    "loaded": true,
                                    "shell": true,
                                })),
                            ));
                        }
                        Err(why) => {
                            incoming.reply.send(entelechy_protocol::envelope(
                                id,
                                Err(json!({ "message": &why })),
                            ));
                        }
                    }
                    continue;
                }
                let switched = target_res.and_then(|target| {
                    let label = Some(PathBuf::from(&requested));
                    runner.hooks.switch_target_checked(
                        target,
                        label,
                        &mut runner.session,
                        &mut runner.play,
                        view,
                    )
                });
                match switched {
                    Ok((title, kind)) => {
                        runner.hooks.pending_open = Some(PendingOpen {
                            id: id.clone(),
                            requested,
                            title,
                            kind,
                            reply: incoming.reply,
                        });
                        runner.hooks.deferred = pending;
                        runner.after_scene_switch();
                        opened_new = true;
                        break;
                    }
                    Err(why) => {
                        incoming.reply.send(entelechy_protocol::envelope(
                            id,
                            Err(json!({ "message": &why })),
                        ));
                        continue;
                    }
                }
            }
            if matches!(incoming.op(), Some("compose" | "trial")) {
                composed = true;
            }
            if incoming.op() == Some("universe") {
                universe_changed = true;
            }
            let mut served = ServedRunner(runner);
            quit |= answers.answer(&mut served, incoming);
            processed += 1;
        }
        runner.hooks.answers = answers;
        drain_pending_watches(runner);
        if composed && runner.hooks.empty_stage && runner.session.graph().is_some() {
            runner.hooks.empty_stage = false;
            runner.play.set_stage_card(None);
            runner.update_title();
        }
        if universe_changed {
            if runner.hooks.empty_stage && runner.session.stage_is_active() {
                runner.hooks.empty_stage = false;
                runner.play.set_stage_card(None);
            }
            runner.stop_sound_worker();
            runner.update_title();
        }
        if had_pending && !opened_new {
            runner.play.wake();
        }
        if quit {
            event_loop.exit();
        }
    }

    fn wants_folder(&self) -> bool {
        !self.folder.is_empty()
    }

    fn wants_open_shortcut(&self) -> bool {
        self.folder.is_empty()
    }

    fn is_serving(&self) -> bool {
        self.requests.is_some()
    }

    fn has_deferred(&self) -> bool {
        !self.deferred.is_empty()
    }

    fn is_loading(&self) -> bool {
        self.loading.is_some()
    }

    fn choose_folder(&mut self, session: &mut Session) -> bool {
        let Some(dir) = rfd::FileDialog::new()
            .set_title("Choose a folder for the scene")
            .pick_folder()
        else {
            return false;
        };
        match session.choose_folder(&self.folder, &dir, &self.folder_allow) {
            Ok(()) => {
                eprintln!("folder: {}", dir.display());
                true
            }
            Err(why) => {
                eprintln!("folder {}: {why}", dir.display());
                false
            }
        }
    }

    fn open_shortcut(&mut self, session: &mut Session, play: &mut Play, view: View) -> bool {
        let Some(file) = rfd::FileDialog::new()
            .set_title("Open an Entelechy scene, PQ capsule, or replay")
            .add_filter(
                "Entelechy (.esn, .entc, .replay, .ent)",
                &["esn", "entc", "replay", "ent"],
            )
            .pick_file()
        else {
            return false;
        };
        self.switch_to(&file, session, play, view)
    }

    fn drop_path(
        &mut self,
        path: PathBuf,
        session: &mut Session,
        play: &mut Play,
        view: View,
    ) -> bool {
        self.switch_to(&path, session, play, view)
    }

    fn take_shell_swapped(&mut self) -> bool {
        std::mem::take(&mut self.shell_swapped)
    }

    fn shell_active(&self) -> bool {
        self.shell
            .as_ref()
            .is_some_and(|shell| shell.bridge.is_active())
    }

    fn shell_route(&self) -> ShellRoute {
        self.shell
            .as_ref()
            .map_or_else(ShellRoute::default, |shell| shell.bridge.route())
    }

    fn shell_needs_frame(&self) -> bool {
        self.shell
            .as_ref()
            .is_some_and(|shell| shell.bridge.is_active() && !shell.play.resting())
    }

    fn shell_toggle(&mut self) -> Option<bool> {
        let shell = self.shell.as_mut()?;
        let active = shell.bridge.toggle();
        eprintln!(
            "shell: {}",
            if active {
                "active (F12 to hide)"
            } else {
                "hidden (F12 to show)"
            }
        );
        Some(active)
    }

    fn shell_pointer(&mut self, x: f32, y: f32) {
        if let Some(shell) = &mut self.shell {
            shell.play.pointer(x, y);
        }
    }

    fn shell_button(&mut self, which: u8, down: bool) {
        if let Some(shell) = &mut self.shell {
            shell.play.button(which, down);
        }
    }

    fn shell_wheel(&mut self, x: f32, y: f32) {
        if let Some(shell) = &mut self.shell {
            shell.play.wheel(x, y);
        }
    }

    fn shell_modifiers(&mut self, shift: bool, control: bool, alt: bool, command: bool) {
        if let Some(shell) = &mut self.shell {
            shell.play.modifiers(shift, control, alt, command);
        }
    }

    fn shell_key(&mut self, name: &str, down: bool) {
        if let Some(shell) = &mut self.shell {
            shell.play.key(shell.bridge.session_mut(), name, down);
        }
    }

    fn shell_typed(&mut self, text: &str) {
        if let Some(shell) = &mut self.shell {
            shell.play.typed(text);
        }
    }

    fn shell_release_all(&mut self) {
        if let Some(shell) = &mut self.shell {
            shell.play.release_all();
        }
    }

    fn shell_on_scene_switch(&mut self) {
        if let Some(shell) = &mut self.shell {
            shell.bridge.invalidate_projection();
            shell.play.wake();
        }
    }

    fn shell_session(&self) -> Option<&Session> {
        self.shell.as_ref().map(|shell| shell.bridge.session())
    }

    fn shell_session_mut(&mut self) -> Option<&mut Session> {
        self.shell.as_mut().map(|shell| shell.bridge.session_mut())
    }

    fn shell_step(
        &mut self,
        target: &mut Session,
        target_play: &mut Play,
        full_view: View,
        target_view: View,
        target_picture: Option<entelechy_kernel::Handle>,
        world_size: (u32, u32),
    ) -> Option<entelechy_kernel::Handle> {
        let shell = self.shell.as_mut()?;
        if !shell.bridge.is_active() {
            return None;
        }
        let win_w = full_view.window[0].round().max(1.0) as u32;
        let win_h = full_view.window[1].round().max(1.0) as u32;
        shell.play.landed(
            Some(Placement {
                x: 0,
                y: 0,
                width: win_w,
                height: win_h,
            }),
            (win_w, win_h),
        );
        let shell_ctx = shell.play.take_shell_context(full_view);
        let meta = TargetMeta {
            paused: target_play.paused(),
            time: target_play.time() as f32,
            fps: target_play.fps(),
            frame_ms: target_play.frame_ms(),
            cpu_ms: target_play.cpu_ms(),
            gpu_ms: target_play.gpu_ms(),
            wait_ms: target_play.wait_ms(),
            present_ms: target_play.present_ms(),
            world_size,
            status_line: target_play.status().to_owned(),
        };
        let prev_vp = shell.bridge.route().viewport;
        match shell.bridge.step(
            target,
            Some(target_play),
            target_view,
            target_picture,
            &shell_ctx,
            meta,
        ) {
            ShellStepOutcome::Rendered {
                picture, mutated, ..
            } => {
                if mutated || shell.bridge.route().viewport != prev_vp {
                    target_play.wake();
                }
                Some(picture)
            }
            ShellStepOutcome::Fallback { new_error } => {
                if let Some(err) = new_error {
                    eprintln!("shell fallback: {err}");
                }
                None
            }
            ShellStepOutcome::Inactive => None,
        }
    }
}

struct ServedRunner<'a>(&'a mut WindowRunner<DevHooks>);

impl entelechy_protocol::Served for ServedRunner<'_> {
    fn session(&mut self) -> &mut Session {
        let view = self.0.view();
        self.0.session.set_window(Some((view.window, view.scale)));
        &mut self.0.session
    }

    fn own(&mut self, incoming: &entelechy_protocol::Incoming) -> Option<(String, bool)> {
        let (id, request) = incoming.parsed.as_ref().ok()?;
        let op = request.get("op").and_then(Json::as_str)?;
        if op == "status" {
            if let Err(error) = entelechy_protocol::ops::check(request) {
                return Some((entelechy_protocol::envelope(id, Err(error)), false));
            }
            let view = self.0.view();
            self.0.session.set_window(Some((view.window, view.scale)));
            let result = entelechy_protocol::handle(&mut self.0.session, request).map(|mut ans| {
                ans["attention"] = entelechy_protocol::attention::summary_json(&self.0.play);
                ans
            });
            return Some((entelechy_protocol::envelope(id, result), false));
        }
        if op == "attention" {
            if let Err(error) = entelechy_protocol::ops::check(request) {
                return Some((entelechy_protocol::envelope(id, Err(error)), false));
            }
            let view = self.0.view();
            self.0.session.set_window(Some((view.window, view.scale)));
            let displayed = self.0.last_output();
            let result = entelechy_protocol::attention::handle_window(
                &mut self.0.session,
                &mut self.0.play,
                view,
                displayed,
                request,
            );
            if (request.get("mark").is_some()
                || request.get("pin").and_then(Json::as_bool) == Some(true)
                || request.get("reply").is_some()
                || request.get("progress").is_some()
                || request.get("intent_status").is_some())
                && result.is_ok()
            {
                self.0.play.wake();
            }
            return Some((entelechy_protocol::envelope(id, result), false));
        }
        if op == "preview" {
            let answer = entelechy_protocol::handle_window_preview(
                &mut self.0.session,
                &mut self.0.play,
                request,
            );
            return Some((entelechy_protocol::envelope(id, Ok(answer)), false));
        }
        if op == "pause" {
            if let Err(error) = entelechy_protocol::ops::check(request) {
                return Some((entelechy_protocol::envelope(id, Err(error)), false));
            }
            let paused_arg = request.get("paused").and_then(Json::as_bool);
            let time_arg = request.get("time").and_then(Json::as_f64);
            let step_arg = request.get("step").and_then(Json::as_i64);
            if let Some(paused) = paused_arg {
                self.0.play.pause(paused);
            }
            if let Some(seconds) = time_arg {
                self.0.play.seek(seconds);
            }
            if let Some(step) = step_arg {
                self.0.play.step(step.clamp(-100_000, 100_000) as i32);
            }
            if paused_arg.is_none() && time_arg.is_none() && step_arg.is_none() {
                self.0.play.pause(!self.0.play.paused());
            }
            self.0.sync_audio_pause();
            self.0.say();
            let answer =
                serde_json::json!({ "paused": self.0.play.paused(), "time": self.0.play.time() });
            return Some((entelechy_protocol::envelope(id, Ok(answer)), false));
        }
        if request.get("op").and_then(Json::as_str) != Some("evaluate") {
            return None;
        }
        if request.get("universe").and_then(Json::as_str).is_some() {
            return None;
        }
        if entelechy_protocol::steps_asked(request) {
            let view = self.0.view();
            let window_ctx = self.0.play.context(view);
            let ignored = window_step_ignored_fields(request);
            let result =
                entelechy_protocol::step_for_window(&mut self.0.session, request, &window_ctx).map(
                    |(mut answer, advanced)| {
                        self.0.play.advance_clock(advanced);
                        let _ = self.0.frame();
                        if !ignored.is_empty() {
                            answer["ignored"] = serde_json::json!(ignored);
                            answer["note"] = serde_json::json!(
                                "the window's input is the person's: the Player steps under it and reads none of the fields named in `ignored`; pass `\"universe\": \"<branch>\"` or use `entelechy serve` to drive synthetic input"
                            );
                        }
                        answer
                    },
                );
            return Some((entelechy_protocol::envelope(id, result), false));
        }
        let measured = entelechy_protocol::measure_asked(request);
        self.0.session.set_measured(measured);
        let frame = self.0.frame();
        if measured {
            self.0.session.set_measured(false);
        }
        let ignored = entelechy_protocol::context_given(request);
        let result = match frame {
            Some(report) if self.0.confirm() => {
                let mut warmed = Ok(());
                if let Some(nodes) = request.get("nodes").and_then(Json::as_array) {
                    for name in nodes.iter().filter_map(Json::as_str) {
                        let node_id = entelechy_graph::NodeId(name.to_owned().into());
                        if self.0.session.is_offloaded_node(&node_id)
                            && let Err(error) = self.0.session.warm(&node_id, "result")
                        {
                            warmed = Err(serde_json::json!({ "message": error.to_string() }));
                            break;
                        }
                    }
                }
                warmed.map(|()| {
                    let mut answer =
                        entelechy_protocol::evaluation_json(&self.0.session, &report, measured);
                    if !ignored.is_empty() {
                        answer["ignored"] = serde_json::json!(ignored);
                        answer["note"] = serde_json::json!(
                            "the window's input and clock are the person's: the Player runs each evaluate under them and reads none of the fields named in `ignored`; pass `\"universe\": \"<branch>\"` or use `entelechy serve` to drive synthetic input"
                        );
                    }
                    answer
                })
            }
            _ => Err(serde_json::json!({ "message": self.0.play.status() })),
        };
        Some((entelechy_protocol::envelope(id, result), false))
    }

    fn on_answered(
        &mut self,
        from: &str,
        op: &str,
        request_json: &str,
        response_json: &str,
        elapsed_ms: f32,
    ) {
        if let Some(shell) = &mut self.0.hooks.shell {
            shell.bridge.record_protocol_event(
                1,
                from,
                op,
                request_json,
                response_json,
                elapsed_ms,
            );
            shell.play.wake();
        }
    }
}

/// Yields the protocol drain loop once at least one request has been answered
/// and the per-turn wall-clock slice is spent, keeping OS window events responsive.
fn should_yield_protocol_drain(processed: usize, elapsed: Duration, budget: Duration) -> bool {
    processed > 0 && elapsed >= budget
}

/// Context fields ignored by a stepping `evaluate` on the Player window
/// (`time` is honored by `step_for_window`; input and window fields are the person's).
fn window_step_ignored_fields(request: &Json) -> Vec<&'static str> {
    entelechy_protocol::context_given(request)
        .into_iter()
        .filter(|field| *field != "time")
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn protocol_drain_yields_after_budget() {
        let budget = Duration::from_millis(40);
        assert!(!should_yield_protocol_drain(
            0,
            Duration::from_millis(100),
            budget
        ));
        assert!(!should_yield_protocol_drain(
            1,
            Duration::from_millis(39),
            budget
        ));
        assert!(should_yield_protocol_drain(
            1,
            Duration::from_millis(40),
            budget
        ));
        assert!(should_yield_protocol_drain(
            5,
            Duration::from_millis(60),
            budget
        ));
    }

    #[test]
    fn window_step_ignored_fields_excludes_time_and_reports_input() {
        let req = json!({
            "op": "evaluate",
            "steps": 5,
            "dt": 0.016,
            "time": 1.5,
            "keys": [88, 37],
            "pointer": [10.0, 20.0]
        });
        let ignored = window_step_ignored_fields(&req);
        assert!(!ignored.contains(&"time"));
        assert!(ignored.contains(&"keys"));
        assert!(ignored.contains(&"pointer"));
    }

    #[test]
    fn shell_capsule_hot_swaps_in_place_and_ignores_world_capsules() {
        use entelechy_session::capsule::CapsulePackOptions;
        use entelechy_session::pq::{PqKeyPair, SuiteId};
        use entelechy_session::{Limits, Memory, Session, SessionOptions, Warm};

        let temp_dir = std::env::temp_dir().join(format!(
            "entelechy-shell-hotswap-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        std::fs::create_dir_all(&temp_dir).expect("mkdir");

        let kp = PqKeyPair::generate(SuiteId::MlDsa65).expect("keygen");
        let warm = Warm::open("cpu", Limits::default()).expect("warm cpu");

        let pack_to = |title: &str, scene_src: &str, out_name: &str| -> PathBuf {
            let mem = std::sync::Arc::new(Memory::default());
            let root = PathBuf::from(format!("/{title}/scene.esn"));
            mem.put(&root, scene_src.as_bytes().to_vec());
            let mut s = Session::open_in(mem, &root, None, warm.runtime());
            let _ = s.sync();
            let cap = s
                .pack_capsule_with_options(
                    Some(title),
                    None,
                    CapsulePackOptions {
                        include_sources: false,
                        include_proofs: true,
                        strip_symbols: true,
                    },
                    Vec::new(),
                    &kp,
                )
                .expect("pack capsule");
            let path = temp_dir.join(out_name);
            std::fs::write(&path, cap.encode()).expect("write entc");
            path
        };

        let world_src = r#"
node fill: kernel {
    requires { field.write; }
    output result: Image;
    domain = vec2(4, 4);
    compute { return vec4(0.2, 0.3, 0.4, 1.0); }
}
output result <- fill.result;
"#;
        let shell_src = r#"
input world: Image = stage;
node view: kernel {
    requires { field.read; field.write; }
    input world: Image <- world;
    output result: Image;
    domain = vec2(4, 4);
    compute { return sample(world); }
}
output result <- view.result;
"#;
        let world_entc = pack_to("plain-world", world_src, "world.entc");
        let cart_a = pack_to("cart-a", shell_src, "cart_a.entc");
        let cart_b = pack_to("cart-b", shell_src, "cart_b.entc");
        let bad_entc = temp_dir.join("bad.entc");
        let mut tampered = std::fs::read(&cart_a).expect("read cart_a");
        let last = tampered.len() - 1;
        tampered[last] ^= 0xff;
        std::fs::write(&bad_entc, tampered).expect("write bad.entc");

        let stage = StageEnv {
            warm: std::sync::Arc::new(warm),
            backend_name: "cpu",
            base_options: SessionOptions::default(),
            organ_dirs: Vec::new(),
            serve: false,
            listen_bound: None,
            show_while_building: false,
        };
        let (session, mut play) = stage.open_empty().expect("empty session");
        let mut hooks = DevHooks {
            stage,
            empty_stage: false,
            loading: None,
            pending_open: None,
            requests: None,
            pending_watches: Vec::new(),
            agent_supervisor: None,
            deferred: VecDeque::new(),
            answers: entelechy_protocol::Answers::new(),
            folder: Vec::new(),
            folder_allow: Vec::new(),
            shell: None,
            shell_swapped: false,
        };
        let view = View {
            window: [640.0, 360.0],
            scale: 1.0,
            rate: 0.0,
            queued: 0,
        };

        // Plain world `.entc` (no `device.read.stage`) is NOT intercepted as a Shell cartridge.
        assert!(
            hooks
                .try_hot_swap_shell_capsule(&world_entc, &mut play, view)
                .is_none()
        );
        assert!(hooks.shell.is_none());

        // Dropping `cart-a` hot-swaps it in-place without touching `session`.
        assert!(
            hooks
                .try_hot_swap_shell_capsule(&cart_a, &mut play, view)
                .expect("cart-a recognized")
                .is_ok()
        );
        assert!(hooks.take_shell_swapped());
        assert!(!hooks.take_shell_swapped());
        assert!(hooks.title(&session).contains("[cart-a]"));

        // Dropping `cart-b` hot-swaps seamlessly from `cart-a` to `cart-b`.
        assert!(
            hooks
                .try_hot_swap_shell_capsule(&cart_b, &mut play, view)
                .expect("cart-b recognized")
                .is_ok()
        );
        assert!(hooks.take_shell_swapped());
        assert!(hooks.title(&session).contains("[cart-b]"));

        // Tampered `.entc` returns an error and preserves active `cart-b`.
        assert!(
            hooks
                .try_hot_swap_shell_capsule(&bad_entc, &mut play, view)
                .expect("tampered capsule caught")
                .is_err()
        );
        assert!(hooks.title(&session).contains("[cart-b]"));

        let _ = std::fs::remove_dir_all(&temp_dir);
    }
}
