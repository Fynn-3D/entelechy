//! Warm stage environment, background scene/capsule loading, and reload helpers.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, channel};

use entelechy_kernel::Progress;
use entelechy_player::window::{SystemClipboard, clock};
use entelechy_session::{Kept, Session, Store, Warm};
use entelechy_stage::hud::StageCard;
use entelechy_stage::{Play, View};

use super::cli::{
    EMPTY_STAGE, ExtraWorld, Target, branch_name_for_extra, discover_packages, empty_stage_prompt,
};

pub(crate) struct OpenedCapsuleInfo {
    pub(crate) trust: entelechy_session::capsule::CapsuleTrust,
    pub(crate) forked_overlay: bool,
    pub(crate) warnings: Vec<String>,
}

pub(crate) struct LoadedScene {
    pub(crate) session: Session,
    pub(crate) play: Play,
    pub(crate) from_cli: bool,
    pub(crate) initial_size: Option<(u32, u32)>,
    pub(crate) label: Option<PathBuf>,
    pub(crate) capsule_opened: Option<OpenedCapsuleInfo>,
}

pub(crate) struct CapsuleLoadTarget {
    pub(crate) spec: String,
    pub(crate) fork_mode: Option<entelechy_session::capsule::CapsuleForkMode>,
}

pub(crate) struct PendingLoad {
    pub(crate) title: String,
    pub(crate) progress: Progress,
    pub(crate) fusing: Arc<AtomicBool>,
    pub(crate) aborted: Arc<AtomicBool>,
    pub(crate) receiver: Receiver<Result<LoadedScene, String>>,
}

impl Drop for PendingLoad {
    fn drop(&mut self) {
        self.aborted.store(true, Ordering::Release);
    }
}

pub(crate) struct StageEnv {
    pub(crate) warm: Arc<Warm>,
    pub(crate) backend_name: &'static str,
    pub(crate) base_options: entelechy_session::SessionOptions,
    pub(crate) organ_dirs: Vec<PathBuf>,
    pub(crate) serve: bool,
    pub(crate) listen_bound: Option<String>,
    pub(crate) show_while_building: bool,
}

impl StageEnv {
    pub(crate) fn badge(&self) -> String {
        match &self.listen_bound {
            Some(bound) => format!("live · {bound}"),
            None => format!("native · {}", self.backend_name),
        }
    }

    pub(crate) fn empty_card(&self, error: Option<&str>) -> StageCard {
        StageCard {
            badge: self.badge(),
            title: None,
            progress: None,
            failed: error.is_some(),
            detail: error
                .map(str::to_owned)
                .unwrap_or_else(|| empty_stage_prompt().to_owned()),
        }
    }

    pub(crate) fn open_empty(&self, keep_hud: bool) -> Result<(Session, Play), String> {
        let mut session_options = self.base_options.clone();
        session_options.library = None;
        session_options.overrides = Default::default();
        session_options.params.clear();
        session_options.packages = discover_packages(&session_options.packages, None);
        let stage_path = PathBuf::from("__stage__/scene.esn");
        let kept = Arc::new(Kept::new(session_options.store()));
        kept.write(&stage_path, EMPTY_STAGE.as_bytes())
            .map_err(|e| e.to_string())?;
        session_options.scene = Some(stage_path);

        let mut session = session_options.open_over_in(self.warm.runtime(), kept)?;
        session.give_clipboard(Box::new(SystemClipboard));
        if self.serve {
            session.restrict_reads()?;
        }
        let _ = session.sync();
        session.set_background(true);

        let mut play = Play::new(clock);
        play.set_stage_card(Some(self.empty_card(None)));
        if self.serve {
            play.set_always_clocked(&mut session, true);
        }
        if keep_hud {
            play.set_hud(&mut session, true);
        }
        Ok((session, play))
    }

    /// Opens a zero-compile placeholder session while a target scene or capsule
    /// compiles on the background loader thread. Skips `EMPTY_STAGE` Kernel
    /// compilation and package directory scanning; `Play::frame` renders the
    /// active `loading_card` directly via `Frame::Wait`.
    pub(crate) fn open_placeholder(&self, keep_hud: bool) -> Result<(Session, Play), String> {
        let mut session_options = self.base_options.clone();
        session_options.library = None;
        session_options.overrides = Default::default();
        session_options.params.clear();
        session_options.packages.clear();
        let stage_path = PathBuf::from("__stage__/loading.esn");
        let kept = Arc::new(Kept::new(session_options.store()));
        session_options.scene = Some(stage_path);

        let mut session = session_options.open_over_in(self.warm.runtime(), kept)?;
        session.set_background(true);

        let mut play = Play::new(clock);
        if self.serve {
            play.set_always_clocked(&mut session, true);
        }
        if keep_hud {
            play.set_hud(&mut session, true);
        }
        Ok((session, play))
    }

    /// Prepares a target scene or replay before syncing its Kernels, returning
    /// the unsynced `Session` (whose `progress()` tracks compilation) and any
    /// replay to start once synced.
    fn prepare_session(
        &self,
        target: Target,
        from_cli: bool,
    ) -> Result<(Session, Option<entelechy_session::replay::Replay>), String> {
        let mut session_options = self.base_options.clone();
        if !from_cli {
            session_options.library = None;
            session_options.overrides = Default::default();
            session_options.params.clear();
        }
        let mut replay_to_run = None;
        let mut organ_info = None;
        let mut forked_from = None;
        let store: Arc<dyn Store> = match target {
            Target::EmptyStage => unreachable!("empty stage uses open_empty"),
            Target::Capsule { .. } => unreachable!("capsule uses spawn_capsule_load"),
            Target::Scene(path) => {
                session_options.packages =
                    discover_packages(&session_options.packages, Some(&path));
                session_options.scene = Some(path);
                session_options.store()
            }
            Target::OverlayScene(path) => {
                session_options.packages =
                    discover_packages(&session_options.packages, Some(&path));
                let prepared =
                    entelechy_protocol::organ::mount_scene_overlay(&path, session_options.store())?;
                session_options.scene = Some(prepared.scene);
                organ_info = Some(prepared.info);
                prepared.store
            }
            Target::Organ(spec) => {
                let hint = Path::new(&spec);
                let hint_path = hint.exists().then_some(hint);
                session_options.packages = discover_packages(&session_options.packages, hint_path);
                let prepared = entelechy_protocol::organ::prepare_organ(
                    &spec,
                    &self.organ_dirs,
                    session_options.store(),
                )?;
                session_options.scene = Some(prepared.scene);
                organ_info = Some(prepared.info);
                prepared.store
            }
            Target::ForkedCapsule {
                sources,
                parent_world_hash,
                fork_name,
                ..
            } => {
                session_options.packages = discover_packages(&session_options.packages, None);
                let (kept, root_scene) = entelechy_session::capsule::materialize_fork_overlay(
                    &sources,
                    parent_world_hash,
                    fork_name.as_deref(),
                    session_options.store(),
                )?;
                session_options.scene = Some(root_scene);
                forked_from = Some(parent_world_hash);
                kept
            }
            Target::Replay(replay) => {
                if !from_cli || session_options.scene.is_none() {
                    session_options.scene = Some(replay.scene.clone());
                }
                if session_options.library.is_none() {
                    session_options.library = replay.kernels.clone();
                }
                session_options.packages =
                    discover_packages(&session_options.packages, session_options.scene.as_deref());
                let store = entelechy_session::replay::store_for(&replay, session_options.store());
                replay_to_run = Some(replay);
                store
            }
        };
        let mut session = session_options.open_over_in(self.warm.runtime(), store)?;
        if let Some(info) = organ_info {
            session.set_organ_info(Some(info));
        }
        if let Some(parent) = forked_from {
            session.set_forked_from(Some(parent));
        }
        if let Some(replay) = &replay_to_run {
            entelechy_session::replay::allow_on(replay, &mut session)?;
        }
        if self.serve {
            session.restrict_reads()?;
        }
        session.show_while_building(self.show_while_building && replay_to_run.is_none());
        Ok((session, replay_to_run))
    }

    fn spawn_extra_worlds(
        session: &mut Session,
        extra_worlds: &[ExtraWorld],
        aborted: &AtomicBool,
    ) {
        if extra_worlds.is_empty() || session.why_no_scene().is_some() {
            return;
        }
        let policy = entelechy_session::capsule::SandboxPolicy::zero_trust();
        let mut used_names = vec!["main".to_owned()];
        for extra in extra_worlds {
            if aborted.load(Ordering::Acquire) {
                return;
            }
            let name = branch_name_for_extra(extra, &used_names);
            used_names.push(name.clone());
            match extra {
                ExtraWorld::Scene(path) => {
                    if let Err(err) =
                        session.universe_spawn(entelechy_session::UniverseSpawnRequest {
                            name: name.clone(),
                            scene: Some(path.clone()),
                            dir: None,
                            text: None,
                            documents: Vec::new(),
                            overlay: false,
                            checkout: false,
                            stage: true,
                            label: Some(format!("cli {}", path.display())),
                        })
                    {
                        eprintln!(
                            "multiverse spawn `{name}` ({}) failed: {err}",
                            path.display()
                        );
                    }
                }
                ExtraWorld::Capsule(spec) => {
                    let spawned = (|| -> Result<(), String> {
                        let uri = entelechy_session::capsule::transport::WorldUri::parse(spec)?;
                        let bytes =
                            match entelechy_session::capsule::transport::fetch_capsule(&uri)? {
                                entelechy_session::capsule::transport::FetchOutcome::Ready(
                                    bytes,
                                ) => bytes,
                                entelechy_session::capsule::transport::FetchOutcome::PaymentRequired(
                                    ch,
                                ) => return Err(ch.summary()),
                            };
                        let verified = entelechy_session::capsule::Capsule::verify(&bytes)?;
                        let _ = entelechy_session::capsule::transport::cache_put(&verified, &bytes);
                        session.universe_spawn_capsule(
                            &name,
                            verified,
                            &policy,
                            false,
                            true,
                            Some(format!("cli {spec}")),
                        )?;
                        Ok(())
                    })();
                    if let Err(err) = spawned {
                        eprintln!("multiverse spawn `{name}` ({spec}) failed: {err}");
                    }
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn spawn_capsule_load(
        &self,
        capsule: CapsuleLoadTarget,
        extra_worlds: Vec<ExtraWorld>,
        title: String,
        from_cli: bool,
        keep_hud: bool,
        warm_view: View,
        label: Option<PathBuf>,
    ) -> Result<PendingLoad, String> {
        let CapsuleLoadTarget { spec, fork_mode } = capsule;
        let warm = Arc::clone(&self.warm);
        let serve = self.serve;
        let base_options = self.base_options.clone();
        let requested_limits = self.base_options.limits;
        let effective_fork_mode = fork_mode.unwrap_or(if serve {
            entelechy_session::capsule::CapsuleForkMode::Auto
        } else {
            entelechy_session::capsule::CapsuleForkMode::BundleOnly
        });
        let progress = Progress::default();
        let fusing = Arc::new(AtomicBool::new(false));
        let fusing_worker = Arc::clone(&fusing);
        let aborted = Arc::new(AtomicBool::new(false));
        let aborted_worker = Arc::clone(&aborted);
        let (sender, receiver) = channel();
        std::thread::Builder::new()
            .name("entelechy-capsule-load".into())
            .spawn(move || {
                if aborted_worker.load(Ordering::Acquire) {
                    return;
                }
                let result = (|| -> Result<LoadedScene, String> {
                    let uri = entelechy_session::capsule::transport::WorldUri::parse(&spec)?;
                    let bytes = match entelechy_session::capsule::transport::fetch_capsule(&uri)? {
                        entelechy_session::capsule::transport::FetchOutcome::Ready(bytes) => bytes,
                        entelechy_session::capsule::transport::FetchOutcome::PaymentRequired(
                            ch,
                        ) => {
                            return Err(ch.summary());
                        }
                    };
                    let mut verified = entelechy_session::capsule::Capsule::verify(&bytes)?;
                    let _ = entelechy_session::capsule::transport::cache_put(&verified, &bytes);
                    let policy = entelechy_session::capsule::SandboxPolicy::zero_trust();
                    let clamped = entelechy_session::capsule::enforce_limits(
                        &policy,
                        &mut verified,
                        requested_limits,
                    )?;
                    let trust = verified.trust.clone();
                    let wants_fork = match effective_fork_mode {
                        entelechy_session::capsule::CapsuleForkMode::BundleOnly => false,
                        entelechy_session::capsule::CapsuleForkMode::Auto => {
                            !verified.sources.is_empty()
                        }
                        entelechy_session::capsule::CapsuleForkMode::RequireFork => {
                            if verified.sources.is_empty() {
                                return Err(format!(
                                    "capsule `{}` (ent://{}) was packed with `--no-source` and carries no signed source documents to fork",
                                    trust.title,
                                    trust.world_hash_short()
                                ));
                            }
                            true
                        }
                    };

                    let mut warnings = Vec::new();
                    let mut forked_overlay = false;
                    let mut forked_session: Option<Session> = None;

                    if wants_fork {
                        let fork_attempt = (|| -> Result<Session, String> {
                            let mut fork_opts = base_options.clone();
                            fork_opts.limits = clamped;
                            fork_opts.allow.clear();
                            fork_opts.packages = discover_packages(&fork_opts.packages, None);
                            let (kept, root_scene) =
                                entelechy_session::capsule::materialize_fork_overlay(
                                    &verified.sources,
                                    trust.world_hash,
                                    Some(&trust.title),
                                    fork_opts.store(),
                                )?;
                            fork_opts.scene = Some(root_scene);
                            let runtime = warm.runtime_with_limits(clamped);
                            let mut session = fork_opts.open_over_in(runtime, kept)?;
                            session.start_from_nothing_saved();
                            session.set_forked_from(Some(trust.world_hash));
                            session.restrict_reads()?;
                            let events = session.sync();
                            let mut rejections = Vec::new();
                            for event in &events {
                                match event {
                                    entelechy_session::Event::SceneRejected(err) => {
                                        rejections.push(err.to_string());
                                    }
                                    entelechy_session::Event::Rejected { path, error } => {
                                        rejections.push(format!("{}: {error}", path.display()));
                                    }
                                    _ => {}
                                }
                            }
                            if !rejections.is_empty() {
                                return Err(rejections.join("; "));
                            }
                            if session.graph().is_none() {
                                return Err("forked capsule scene did not load".to_owned());
                            }
                            Ok(session)
                        })();
                        match fork_attempt {
                            Ok(s) => {
                                forked_overlay = true;
                                forked_session = Some(s);
                            }
                            Err(why)
                                if effective_fork_mode
                                    == entelechy_session::capsule::CapsuleForkMode::RequireFork =>
                            {
                                return Err(why);
                            }
                            Err(why) => {
                                warnings.push(format!(
                                    "opened compiled zero-trust bundle (read-only) because live source fork failed: {why}"
                                ));
                            }
                        }
                    }

                    let mut session = if let Some(s) = forked_session {
                        s
                    } else {
                        let runtime = warm.runtime_with_limits(clamped);
                        let (session, said) = Session::open_capsule_on(runtime, verified, false)?;
                        for line in said {
                            eprintln!("{line}");
                        }
                        session
                    };

                    let mode_tag = if forked_overlay {
                        "live CoW fork"
                    } else {
                        "read-only bundle"
                    };
                    let trust_summary = format!(
                        "verified PQ capsule `{}` {} ({mode_tag}) · ent://{}",
                        trust.title,
                        trust.badge_label(),
                        trust.world_hash_short()
                    );
                    eprintln!("{trust_summary}");
                    for warning in &warnings {
                        eprintln!("warning: {warning}");
                    }
                    if aborted_worker.load(Ordering::Acquire) {
                        return Err("aborted".into());
                    }

                    Self::spawn_extra_worlds(&mut session, &extra_worlds, &aborted_worker);
                    if aborted_worker.load(Ordering::Acquire) {
                        return Err("aborted".into());
                    }

                    let mut initial_size = None;
                    let mut play = Play::new(clock);
                    fusing_worker.store(true, Ordering::Release);
                    let warm_ctx = play.context(warm_view);
                    let _ = session.set_overlap(true);
                    if let Ok(report) = session.evaluate(&warm_ctx)
                        && let Ok(size) = session.runtime().host().image_size(report.output)
                    {
                        initial_size = Some(size);
                    }
                    let _ = session.set_overlap(false);
                    session.reset_state();
                    session.set_background(true);
                    if serve {
                        play.set_always_clocked(&mut session, true);
                    }
                    if keep_hud {
                        play.set_hud(&mut session, true);
                    }
                    if session.stage_is_active() {
                        let st = session.stage_status();
                        play.say(format!(
                            "multiverse · {} worlds · p{}/{}",
                            st.total_branches,
                            st.page + 1,
                            st.total_pages
                        ));
                    } else {
                        play.say(trust_summary);
                    }
                    Ok(LoadedScene {
                        session,
                        play,
                        from_cli,
                        initial_size,
                        label,
                        capsule_opened: Some(OpenedCapsuleInfo {
                            trust,
                            forked_overlay,
                            warnings,
                        }),
                    })
                })();
                if !aborted_worker.load(Ordering::Acquire) {
                    let _ = sender.send(result);
                }
            })
            .map_err(|e| format!("cannot start capsule loader thread: {e}"))?;
        Ok(PendingLoad {
            title,
            progress,
            fusing,
            aborted,
            receiver,
        })
    }

    pub(crate) fn spawn_load(
        &self,
        target: Target,
        extra_worlds: Vec<ExtraWorld>,
        from_cli: bool,
        keep_hud: bool,
        warm_view: View,
        label: Option<PathBuf>,
    ) -> Result<PendingLoad, String> {
        let title = if extra_worlds.is_empty() {
            target.display_title().unwrap_or_else(|| "scene".to_owned())
        } else {
            format!("Multiverse ({} worlds)", extra_worlds.len() + 1)
        };
        if let Target::Capsule { spec, fork_mode } = target {
            return self.spawn_capsule_load(
                CapsuleLoadTarget { spec, fork_mode },
                extra_worlds,
                title,
                from_cli,
                keep_hud,
                warm_view,
                label,
            );
        }
        let (mut session, replay_to_run) = self.prepare_session(target, from_cli)?;
        let serve = self.serve;
        let progress = session.progress();
        let fusing = Arc::new(AtomicBool::new(false));
        let fusing_worker = Arc::clone(&fusing);
        let aborted = Arc::new(AtomicBool::new(false));
        let aborted_worker = Arc::clone(&aborted);
        let (sender, receiver) = channel();
        std::thread::Builder::new()
            .name("entelechy-load".into())
            .spawn(move || {
                if aborted_worker.load(Ordering::Acquire) {
                    return;
                }
                let events = {
                    let _watch = entelechy_session::watch::watch(session.progress());
                    session.sync()
                };
                for event in events {
                    eprintln!("{event}");
                }
                if aborted_worker.load(Ordering::Acquire) {
                    return;
                }

                // Spawn any additional CLI scenes or `.entc` capsules into
                // parallel universe branches sharing this warm Host/GPU backend
                // and stage them together.
                Self::spawn_extra_worlds(&mut session, &extra_worlds, &aborted_worker);
                if aborted_worker.load(Ordering::Acquire) {
                    return;
                }

                // Pre-warm fused pointwise GPU pipelines and device input uploads
                // while the loading card is still shown, so swapping to the scene
                // never stalls on a blank screen when individual Kernels were
                // already cached in `Warm`.
                let mut initial_size = None;
                let mut play = Play::new(clock);
                if replay_to_run.is_none() && session.why_no_scene().is_none() {
                    fusing_worker.store(true, Ordering::Release);
                    let warm_ctx = play.context(warm_view);
                    let _ = session.set_overlap(true);
                    if let Ok(report) = session.evaluate(&warm_ctx)
                        && let Ok(size) = session.runtime().host().image_size(report.output)
                    {
                        initial_size = Some(size);
                    }
                    let _ = session.set_overlap(false);
                    session.reset_state();
                }
                if aborted_worker.load(Ordering::Acquire) {
                    return;
                }
                session.set_background(true);
                if serve {
                    play.set_always_clocked(&mut session, true);
                }
                if keep_hud {
                    play.set_hud(&mut session, true);
                }
                if let Some(replay) = &replay_to_run {
                    play.replay(replay, &mut session);
                }
                let _ = sender.send(Ok(LoadedScene {
                    session,
                    play,
                    from_cli,
                    initial_size,
                    label,
                    capsule_opened: None,
                }));
            })
            .map_err(|e| format!("cannot start loader thread: {e}"))?;
        Ok(PendingLoad {
            title,
            progress,
            fusing,
            aborted,
            receiver,
        })
    }
}
