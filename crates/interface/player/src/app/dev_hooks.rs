//! Interactive Player `WindowHooks` implementation, protocol bridge, and live reload.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::mpsc::{Receiver, channel};
use std::time::{Duration, Instant};

use entelechy_player::window::{SystemClipboard, WindowHooks, WindowRunner};
use entelechy_session::Session;
use entelechy_stage::hud::{StageCard, loading_card};
use entelechy_stage::{Play, View};
use serde_json::{Value as Json, json};
use winit::event_loop::ActiveEventLoop;

use super::agent::AgentSupervisor;
use super::cli::{Target, resolve_path_target, resolve_spec_target};
use super::protocol_tap::{
    ProtocolRequestSummary, attention_is_mutating, summarize_protocol_envelope,
    summarize_protocol_request_json,
};
#[cfg(feature = "studio")]
use super::protocol_tap::{
    ProtocolTap, attention_is_silent_poll, extract_touched_kernels_from_envelope,
    summarize_protocol_request, truncate_chars,
};
use super::stage::{LoadedScene, OpenedCapsuleInfo, PendingLoad, StageEnv};

pub(crate) struct PendingOpen {
    id: Json,
    requested: String,
    #[cfg(feature = "studio")]
    from: String,
    #[cfg(feature = "studio")]
    started_at: Instant,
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

pub(crate) struct DevHooks {
    pub(crate) stage: StageEnv,
    pub(crate) empty_stage: bool,
    pub(crate) loading: Option<PendingLoad>,
    pub(crate) pending_open: Option<PendingOpen>,
    pub(crate) requests: Option<Receiver<entelechy_protocol::Incoming>>,
    pub(crate) requests_tx: Option<std::sync::mpsc::Sender<entelechy_protocol::Incoming>>,
    #[cfg(feature = "studio")]
    pub(crate) stdio_serving: bool,
    pub(crate) origins: Vec<String>,
    #[cfg(feature = "studio")]
    pub(crate) protocol_taps: Vec<ProtocolTap>,
    pub(crate) pending_watches: Vec<PendingAttentionWatch>,
    pub(crate) client_agents: std::collections::HashMap<String, String>,
    pub(crate) agent_supervisor: Option<AgentSupervisor>,
    pub(crate) deferred: VecDeque<entelechy_protocol::Incoming>,
    pub(crate) answers: entelechy_protocol::Answers,
    pub(crate) folder: Vec<String>,
    pub(crate) folder_allow: Vec<String>,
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
        watch
            .incoming
            .reply
            .send(entelechy_protocol::envelope(id, result));
    }
}

#[cfg(feature = "studio")]
fn drain_protocol_taps(runner: &mut WindowRunner<DevHooks>) {
    let mut i = 0;
    let mut woke = false;
    while i < runner.hooks.protocol_taps.len() {
        let mut done = false;
        loop {
            match runner.hooks.protocol_taps[i].rx.try_recv() {
                Ok(line) if line.is_empty() => {
                    runner.hooks.protocol_taps[i].original_reply.send(line);
                    done = true;
                }
                Ok(line) => {
                    let elapsed_ms = runner.hooks.protocol_taps[i]
                        .started_at
                        .elapsed()
                        .as_secs_f32()
                        * 1000.0;
                    let op = runner.hooks.protocol_taps[i].op.clone();
                    let from = runner.hooks.protocol_taps[i].from.clone();
                    let detail = runner.hooks.protocol_taps[i].detail.clone();
                    let req_preview = runner.hooks.protocol_taps[i].req_preview.clone();
                    let touched = runner.hooks.protocol_taps[i].touched_params.clone();
                    let tap_universe = runner.hooks.protocol_taps[i].universe.clone();
                    let silent_if_ok = runner.hooks.protocol_taps[i].silent_if_ok;
                    let (ok, summary) = summarize_protocol_envelope(&op, &line, &req_preview);
                    let touched_kernels =
                        if ok && matches!(op.as_str(), "publish" | "compose" | "trial") {
                            extract_touched_kernels_from_envelope(&line)
                        } else {
                            Vec::new()
                        };
                    runner.hooks.protocol_taps[i].original_reply.send(line);
                    if !(silent_if_ok && ok) {
                        runner.inspector_mut().push_protocol_event_in(
                            op,
                            from,
                            detail,
                            ok,
                            summary,
                            elapsed_ms,
                            tap_universe,
                        );
                    }
                    if ok {
                        for name in touched {
                            runner.inspector_mut().mark_param_touched(name);
                        }
                        for kid in touched_kernels {
                            runner.inspector_mut().mark_kernel_touched(kid);
                        }
                    }
                    if !(silent_if_ok && ok) {
                        woke = true;
                    }
                    done = true;
                }
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    done = true;
                    break;
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => break,
            }
        }
        if done {
            runner.hooks.protocol_taps.remove(i);
        } else {
            i += 1;
        }
    }
    if woke {
        runner.play.wake();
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
            Target::ForkedCapsule { .. } => "fork",
            Target::Scene(_) | Target::EmptyStage => "scene",
        };
        let keep_hud = play.hud();
        let _ = play.confirm(session);
        let pending = self
            .stage
            .spawn_load(target, Vec::new(), false, keep_hud, view, label)?;
        let title = pending.title.clone();

        if let Some(superseded) = self.pending_open.take() {
            superseded.reply.send(entelechy_protocol::envelope(
                &superseded.id,
                Err(json!({ "message": "superseded by another `open`" })),
            ));
        }
        if let Ok((stage_session, mut stage_play)) = self.stage.open_placeholder(keep_hud) {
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

    fn switch_to(
        &mut self,
        path: &Path,
        session: &mut Session,
        play: &mut Play,
        view: View,
    ) -> bool {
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
        if let Some(trust) = session.capsule_trust() {
            return format!(
                "Entelechy Player: {} {}{listen}",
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
        format!("Entelechy Player: {name}{fork_tag}{folder}{listen}")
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
                        #[cfg(feature = "studio")]
                        {
                            let elapsed_ms = opened.started_at.elapsed().as_secs_f32() * 1000.0;
                            let summary = format!("opened {} ({})", opened.title, opened.kind);
                            runner.inspector_mut().push_protocol_event(
                                "open",
                                opened.from,
                                opened.requested,
                                true,
                                summary,
                                elapsed_ms,
                            );
                        }
                    }
                }
                Ok(Err(why)) => {
                    if let Some(opened) = runner.hooks.pending_open.take() {
                        opened.reply.send(entelechy_protocol::envelope(
                            &opened.id,
                            Err(json!({ "message": &why })),
                        ));
                        #[cfg(feature = "studio")]
                        {
                            let elapsed_ms = opened.started_at.elapsed().as_secs_f32() * 1000.0;
                            runner.inspector_mut().push_protocol_event(
                                "open",
                                opened.from,
                                opened.requested,
                                false,
                                why.clone(),
                                elapsed_ms,
                            );
                        }
                    }
                    let keep_hud = runner.play.hud();
                    if let Ok((stage_session, stage_play)) = runner.hooks.stage.open_empty(keep_hud)
                    {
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
        #[cfg(feature = "studio")]
        drain_protocol_taps(runner);
        const MAX_PROTOCOL_DRAIN: Duration = Duration::from_millis(40);
        let drain_started = Instant::now();
        let mut processed = 0usize;
        while let Some(incoming) = pending.pop_front() {
            #[cfg(feature = "studio")]
            let mut incoming = incoming;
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
                    let norm = entelechy_stage::attention::normalize_agent_name(name);
                    runner
                        .hooks
                        .client_agents
                        .insert(incoming.from.clone(), norm);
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
                #[cfg(feature = "studio")]
                let open_from = incoming.from.clone();
                #[cfg(feature = "studio")]
                let open_started = Instant::now();
                let Ok((id, request)) = incoming.parsed.as_ref() else {
                    continue;
                };
                if let Err(error) = entelechy_protocol::ops::check(request) {
                    #[cfg(feature = "studio")]
                    let msg = error
                        .get("message")
                        .and_then(Json::as_str)
                        .unwrap_or("invalid open request")
                        .to_owned();
                    incoming
                        .reply
                        .send(entelechy_protocol::envelope(id, Err(error)));
                    #[cfg(feature = "studio")]
                    runner.inspector_mut().push_protocol_event(
                        "open",
                        open_from,
                        "",
                        false,
                        msg,
                        open_started.elapsed().as_secs_f32() * 1000.0,
                    );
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
                            #[cfg(feature = "studio")]
                            from: open_from,
                            #[cfg(feature = "studio")]
                            started_at: open_started,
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
                        #[cfg(feature = "studio")]
                        runner.inspector_mut().push_protocol_event(
                            "open",
                            open_from,
                            requested,
                            false,
                            why,
                            open_started.elapsed().as_secs_f32() * 1000.0,
                        );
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
            if incoming.op() == Some("attention")
                && let Ok((_, req)) = incoming.parsed.as_ref()
                && let Some(name) = req
                    .get("agent")
                    .and_then(Json::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
            {
                let norm = entelechy_stage::attention::normalize_agent_name(name);
                runner
                    .hooks
                    .client_agents
                    .insert(incoming.from.clone(), norm);
            }
            #[cfg(feature = "studio")]
            {
                let req_sum = summarize_protocol_request(&incoming);
                let silent_if_ok = incoming
                    .parsed
                    .as_ref()
                    .ok()
                    .is_some_and(|(_, req)| attention_is_silent_poll(req));
                let tap_from = runner
                    .hooks
                    .client_agents
                    .get(&incoming.from)
                    .map(|name| format!("@{name}"))
                    .unwrap_or_else(|| incoming.from.clone());
                let (tap_tx, tap_rx) = channel();
                let original_reply = std::mem::replace(
                    &mut incoming.reply,
                    entelechy_protocol::Reply::Connection(tap_tx),
                );
                let tap_universe = req_sum.universe.or_else(|| {
                    if matches!(
                        req_sum.op.as_str(),
                        "universe" | "open" | "catalog" | "help"
                    ) {
                        return None;
                    }
                    if req_sum.op == "attention"
                        && let Ok((_, req)) = incoming.parsed.as_ref()
                        && let Some(iid) = req.get("intent_id").and_then(Json::as_u64)
                        && let Some(u) = runner
                            .play
                            .attention()
                            .mention_by_id(iid)
                            .and_then(|m| m.universe.clone())
                    {
                        return Some(u);
                    }
                    runner
                        .session
                        .stage_status()
                        .focused_branch
                        .or_else(|| {
                            runner
                                .session
                                .multiverse_head()
                                .and_then(|(b, ..)| b.map(str::to_owned))
                        })
                        .or_else(|| Some("main".to_owned()))
                });
                runner.hooks.protocol_taps.push(ProtocolTap {
                    op: req_sum.op,
                    from: tap_from,
                    detail: req_sum.detail,
                    req_preview: req_sum.req_preview,
                    touched_params: req_sum.touched_params,
                    universe: tap_universe,
                    silent_if_ok,
                    started_at: Instant::now(),
                    original_reply,
                    rx: tap_rx,
                });
            }
            let mut served = ServedRunner(runner);
            quit |= answers.answer(&mut served, incoming);
            processed += 1;
        }
        runner.hooks.answers = answers;
        #[cfg(feature = "studio")]
        drain_protocol_taps(runner);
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

    fn fork_capsule(
        &mut self,
        name: Option<String>,
        session: &mut Session,
        play: &mut Play,
        view: View,
    ) -> bool {
        if session.multiverse_active() {
            let packages = super::cli::discover_packages(&self.stage.base_options.packages, None);
            let under: std::sync::Arc<dyn entelechy_session::Store> =
                std::sync::Arc::new(entelechy_session::Disk::with_packages(packages));
            return match session.fork_capsule_in_place(name.as_deref(), under) {
                Ok(msg) => {
                    play.say(msg);
                    true
                }
                Err(why) => {
                    play.say(format!("fork failed: {why}"));
                    false
                }
            };
        }
        let Some(trust) = session.capsule_trust().cloned() else {
            play.say("fork failed: active session is not a PQ capsule".into());
            return false;
        };
        let sources = session.capsule_sources().to_vec();
        if sources.is_empty() {
            play.say("fork failed: capsule carries no signed source documents".into());
            return false;
        }
        let target = Target::ForkedCapsule {
            sources,
            parent_world_hash: trust.world_hash,
            title: trust.title,
            fork_name: name,
        };
        match self.switch_target_checked(target, None, session, play, view) {
            Ok(_) => true,
            Err(why) => {
                play.say(format!("fork failed: {why}"));
                false
            }
        }
    }

    fn pack_capsule(
        &mut self,
        out: PathBuf,
        key: PathBuf,
        title: Option<String>,
        session: &mut Session,
        play: &mut Play,
    ) -> Result<String, String> {
        if key == Path::new("auto") {
            return Err(format!(
                "pass a .pqkey signing key on desktop (run `:capsule {} creator.pqkey`; create one with `entelechy keygen --suite ml-dsa-65 --out creator.pqkey`)",
                out.display()
            ));
        }
        let disk = entelechy_session::Disk::default();
        let key_text = <dyn entelechy_session::Store>::read_text(&disk, &key)
            .map_err(|e| format!("{}: {e}", key.display()))?;
        let kp = entelechy_session::pq::PqKeyPair::decode_keyfile(&key_text)
            .map_err(|e| format!("{}: {e}", key.display()))?;
        let cap = session.pack_capsule(title.as_deref(), None, true, true, Vec::new(), &kp)?;
        let wire = cap.encode();
        let verified = entelechy_session::capsule::Capsule::verify(&wire)?;
        entelechy_session::Store::write(&disk, &out, &wire)
            .map_err(|e| format!("{}: {e}", out.display()))?;
        session.set_forked_from(Some(verified.trust.world_hash));
        let _ = entelechy_session::capsule::transport::cache_put(&verified, &wire);
        let parent_note = verified
            .trust
            .parent_world_hash
            .map(|p| format!(" <- ent://{}", entelechy_session::pq::encode_hex(&p[..6])))
            .unwrap_or_default();
        let msg = format!(
            "signed ent://{}{parent_note} · {} proofs · {} B -> {}",
            verified.trust.world_hash_short(),
            verified.trust.proofs.len(),
            wire.len(),
            out.display()
        );
        play.say(msg.clone());
        Ok(msg)
    }

    #[cfg(feature = "studio")]
    fn protocol_status(&self) -> entelechy_player::inspector::ProtocolStatus {
        let agent_cmd = self
            .agent_supervisor
            .as_ref()
            .map(|s| truncate_chars(&s.cmd, 40));
        let agent_running = self
            .agent_supervisor
            .as_ref()
            .is_some_and(|s| s.child.is_some());
        entelechy_player::inspector::ProtocolStatus {
            serving: self.stage.serve || self.requests.is_some(),
            listen_addr: self.stage.listen_bound.clone(),
            stdio: self.stdio_serving,
            online_agents: Vec::new(),
            busy_agent: None,
            busy_progress: None,
            busy_elapsed_s: None,
            agent_cmd,
            agent_running,
        }
    }

    fn agent_control(
        &mut self,
        action: &str,
        _session: &mut Session,
        _play: &mut Play,
    ) -> Result<String, String> {
        let Some(sup) = &mut self.agent_supervisor else {
            return Err(
                "no resident --agent configured (launch Player with `--agent <cmd>` or set `ENTELECHY_AGENT_CMD`)"
                    .into(),
            );
        };
        match action {
            "status" => Ok(sup.status_line()),
            "restart" => {
                let pid = sup.spawn()?;
                Ok(format!(
                    "restarted resident agent (pid {pid}) -> {}",
                    sup.listen_addr
                ))
            }
            "stop" => {
                sup.stop();
                Ok("stopped resident agent".into())
            }
            other => Err(format!("unknown agent action `{other}`")),
        }
    }

    fn start_serve(
        &mut self,
        addr: Option<String>,
        session: &mut Session,
        play: &mut Play,
    ) -> Result<String, String> {
        if let Some(existing) = &self.stage.listen_bound {
            return Ok(format!(
                "already listening on {existing} · entelechy mcp --attach {existing}"
            ));
        }
        let sender = if let Some(tx) = &self.requests_tx {
            tx.clone()
        } else {
            let (tx, rx) = channel();
            self.requests = Some(rx);
            self.requests_tx = Some(tx.clone());
            tx
        };
        let origins = entelechy_protocol::websocket::Origins::with(self.origins.clone());
        let bound = match addr {
            Some(explicit) => entelechy_protocol::listen(&explicit, sender, origins)
                .map_err(|e| format!("cannot listen on {explicit}: {e}"))?,
            None => entelechy_protocol::listen("127.0.0.1:7788", sender.clone(), origins.clone())
                .or_else(|_| entelechy_protocol::listen("127.0.0.1:0", sender, origins))
                .map_err(|e| format!("cannot start protocol listener: {e}"))?,
        };
        let bound_str = bound.to_string();
        self.stage.serve = true;
        self.stage.listen_bound = Some(bound_str.clone());
        play.set_always_clocked(session, true);
        if self.empty_stage {
            play.set_stage_card(Some(self.stage.empty_card(None)));
        }
        let msg = format!("listening on {bound_str} · entelechy mcp --attach {bound_str}");
        eprintln!("{msg}");
        Ok(msg)
    }

    fn run_protocol_json(
        &mut self,
        line: &str,
        session: &mut Session,
        play: &mut Play,
        view: View,
        displayed: Option<entelechy_kernel::Handle>,
    ) -> Result<(String, bool, String), String> {
        let req_sum = serde_json::from_str::<Json>(line)
            .ok()
            .map(|v| summarize_protocol_request_json(&v))
            .unwrap_or(ProtocolRequestSummary {
                op: "json".to_owned(),
                detail: String::new(),
                req_preview: String::new(),
                touched_params: Vec::new(),
                universe: None,
            });
        session.set_window(Some((view.window, view.scale)));
        let (response, _) =
            entelechy_protocol::respond_line_with_play(session, play, view, displayed, line);
        let (ok, summary) =
            summarize_protocol_envelope(&req_sum.op, &response, &req_sum.req_preview);
        Ok((req_sum.op, ok, summary))
    }

    fn backend_name(&self) -> &str {
        self.stage.backend_name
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
                || request.get("reply").is_some()
                || request.get("progress").is_some()
                || request.get("intent_status").is_some()
                || request.get("clear_strokes").and_then(Json::as_bool) == Some(true))
                && result.is_ok()
            {
                self.0.play.wake();
            }
            return Some((entelechy_protocol::envelope(id, result), false));
        }
        if op == "pause" {
            if let Err(error) = entelechy_protocol::ops::check(request) {
                return Some((entelechy_protocol::envelope(id, Err(error)), false));
            }
            if let Some(paused) = request.get("paused").and_then(Json::as_bool) {
                self.0.play.pause(paused);
                self.0.sync_audio_pause();
            }
            if let Some(step) = request.get("step").and_then(Json::as_i64) {
                self.0.play.step(step.clamp(-100_000, 100_000) as i32);
            }
            self.0.say();
            let answer =
                serde_json::json!({ "paused": self.0.play.paused(), "time": self.0.play.time() });
            return Some((entelechy_protocol::envelope(id, Ok(answer)), false));
        }
        if request.get("op").and_then(Json::as_str) != Some("evaluate") {
            return None;
        }
        // An evaluate explicitly targeting a specific universe branch executes
        // via the protocol's scoped `with_universe` path without disturbing
        // the human's focused tile or window clock.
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
        let frame = self.0.frame_forced();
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
        // Always allow at least one request to make forward progress.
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
}
