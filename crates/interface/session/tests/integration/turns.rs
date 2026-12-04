//! Where no thread can start (a page), a session prepares its Kernels a
//! few each sync: the frames wait until the scene's are all prepared, then
//! run as a session that prepared them at once does.

use entelechy_kernel::Context;
use entelechy_session::Session;

const SCENE: &str = "
kernel t.a@1 { requires { field.write; } output result: Rows<Int>; compute { return element() * 2; } }
kernel t.b@1 { requires { field.read; field.write; } input x: Rows<Int>; output result: Rows<Int>; compute { return sample(x) + 1; } }
kernel t.c@1 { requires { field.read; field.write; } input x: Rows<Int>; output result: Rows<Int>; compute { return sample(x) * 3; } }
kernel t.d@1 { requires { field.read; field.write; } input x: Rows<Int>; output result: Rows<Int>; compute { return sample(x) - 4; } }
kernel t.e@1 { requires { field.read; field.write; } input x: Rows<Int>; output result: Rows<Int>; compute { return sample(x) + element(); } }
node a: t.a@1 { domain = 6; }
node b: t.b@1 { x <- a.result; domain = 6; }
node c: t.c@1 { x <- b.result; domain = 6; }
node d: t.d@1 { x <- c.result; domain = 6; }
node e: t.e@1 { x <- d.result; domain = 6; }
output result <- e.result;
";

fn scene(name: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("entelechy-turns-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("scene.esn"), SCENE).unwrap();
    dir
}

fn result(session: &mut Session) -> Vec<u32> {
    session.evaluate(&Context::default()).unwrap();
    let handle = session.output(Some("result")).unwrap();
    session.field(handle).unwrap().values().to_vec()
}

#[test]
fn kernels_prepared_in_turns_wait_then_run_as_at_once() {
    let dir = scene("waits");
    let mut at_once = Session::open(&dir.join("scene.esn"), None, 1 << 20);
    at_once.sync();
    let expected = result(&mut at_once);

    let mut session = Session::open(&dir.join("scene.esn"), None, 1 << 20);
    session.prepare_in_turns();
    // The first turn queues the scene's five Kernels and prepares them
    // for a moment.
    session.sync_a_turn();
    assert!(session.scene_waiting(), "the scene waits for its Kernels");
    assert!(session.preparing_left() > 0);
    let mut syncs = 1;
    while session.scene_waiting() {
        session.sync_a_turn();
        syncs += 1;
        assert!(syncs < 20, "the turns never finish");
    }
    // More than one sync: never inside the sync that found them.
    assert!(syncs >= 2, "{syncs} syncs");
    assert_eq!(session.preparing_left(), 0);
    assert_eq!(result(&mut session), expected);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_replacement_prepared_in_turns_lands_on_a_later_sync() {
    let dir = scene("replace");
    let mut session = Session::open(&dir.join("scene.esn"), None, 1 << 20);
    session.prepare_in_turns();
    while {
        session.sync_a_turn();
        session.scene_waiting()
    } {}
    let before = result(&mut session);
    std::fs::write(
        dir.join("scene.esn"),
        SCENE.replace("return sample(x) - 4;", "return sample(x) - 5;"),
    )
    .unwrap();
    // The running version runs until the replacement is prepared.
    let mut syncs = 0;
    loop {
        session.sync_a_turn();
        syncs += 1;
        let now = result(&mut session);
        if now != before {
            assert_eq!(
                now,
                before.iter().map(|v| v.wrapping_sub(1)).collect::<Vec<_>>()
            );
            break;
        }
        assert!(syncs < 20, "the replacement never lands");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn kernels_of_used_documents_are_waited_for_too() {
    let dir = std::env::temp_dir().join(format!("entelechy-turns-used-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("kernels")).unwrap();
    // The Kernels in a directory the scene uses, as a project keeps them.
    let (kernels, nodes) = SCENE.split_at(SCENE.find("node a:").unwrap());
    std::fs::write(dir.join("kernels/all.ent"), kernels).unwrap();
    std::fs::write(dir.join("scene.esn"), format!("use \"kernels/\";\n{nodes}")).unwrap();
    let mut at_once = Session::open(&dir.join("scene.esn"), None, 1 << 20);
    at_once.sync();
    let expected = result(&mut at_once);

    let mut session = Session::open(&dir.join("scene.esn"), None, 1 << 20);
    session.prepare_in_turns();
    session.sync_a_turn();
    assert!(
        session.scene_waiting(),
        "the scene waits for the Kernels it uses"
    );
    let mut syncs = 1;
    while session.scene_waiting() {
        session.sync_a_turn();
        syncs += 1;
        assert!(syncs < 20, "the turns never finish");
    }
    assert!(syncs >= 2, "{syncs} syncs");
    assert_eq!(result(&mut session), expected);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn held_reads_settle_when_a_first_load_in_turns_lands() {
    // The Kernels used from a package beside the project, reached by path,
    // as a page's copies reach them: read while the first load prepares in
    // turns, and still readable after it lands.
    let dir = std::env::temp_dir().join(format!("entelechy-turns-held-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("game/kernels")).unwrap();
    std::fs::create_dir_all(dir.join("packages/more.entpkg/kernels")).unwrap();
    std::fs::write(
        dir.join("packages/more.entpkg/package.esn"),
        "package more@1 { language = 1; ir = 1; }\nuse \"kernels/\";\n",
    )
    .unwrap();
    std::fs::write(
        dir.join("packages/more.entpkg/kernels/twice.ent"),
        "fn twice(x: Int) -> Int { return x * 2; }\n",
    )
    .unwrap();
    let (kernels, nodes) = SCENE.split_at(SCENE.find("node a:").unwrap());
    std::fs::write(
        dir.join("game/kernels/all.ent"),
        format!(
            "use \"../../packages/more.entpkg\";\n{}",
            kernels.replace("return element() * 2;", "return twice(element());")
        ),
    )
    .unwrap();
    std::fs::write(
        dir.join("game/scene.esn"),
        format!("use \"kernels/\";\n{nodes}"),
    )
    .unwrap();
    let mut session = Session::open(&dir.join("game/scene.esn"), None, 1 << 20);
    session.restrict_reads().unwrap();
    session.prepare_in_turns();
    let mut syncs = 0;
    loop {
        let events = session.sync_a_turn();
        let said: Vec<String> = events.iter().map(ToString::to_string).collect();
        assert!(
            !said.iter().any(|line| line.contains("rejected")),
            "{said:?}"
        );
        syncs += 1;
        if !session.scene_waiting() {
            break;
        }
        assert!(syncs < 20, "the turns never finish");
    }
    assert!(session.graph().is_some());
    assert_eq!(result(&mut session).len(), 6);
    // Settled at the landing: a read elsewhere is held.
    assert!(
        session
            .allowed_read(&std::env::temp_dir().join("elsewhere.txt"))
            .is_err()
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn an_asked_for_sync_lands_what_it_read_at_once() {
    // Turns are for loading frame by frame; a sync asked for (the protocol's
    // `sync`) answers with what it read in place, as it always has.
    let dir = scene("asked");
    let mut session = Session::open(&dir.join("scene.esn"), None, 1 << 20);
    session.prepare_in_turns();
    session.sync();
    assert!(!session.scene_waiting());
    assert_eq!(session.preparing_left(), 0);
    assert_eq!(result(&mut session).len(), 6);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn finishing_used_kernels_warms_a_bounded_window_and_skips_unreached_kernels() {
    use std::collections::BTreeSet;
    use std::sync::{Mutex, OnceLock};
    use std::time::Duration;

    use entelechy_abi::{Handle, Invocation, Scope};
    use entelechy_ir::Validated;
    use entelechy_kernel::{Backend, ExecutionError, Prepared, Runtime};

    #[derive(Default)]
    struct WindowedDevice {
        in_flight: Mutex<BTreeSet<String>>,
        max_in_flight: Mutex<usize>,
        warmed: Mutex<Vec<String>>,
        finished: Mutex<Vec<String>>,
    }

    struct Slot {
        inner: Box<dyn Prepared>,
        id: String,
        warmed: OnceLock<()>,
        built: OnceLock<()>,
    }

    impl Prepared for Slot {
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    impl Backend for &'static WindowedDevice {
        fn name(&self) -> &'static str {
            "windowed"
        }
        fn has_device(&self) -> bool {
            true
        }
        fn prepare(&self, module: &Validated) -> Result<Box<dyn Prepared>, String> {
            Ok(Box::new(Slot {
                inner: entelechy_cpu::CpuBackend.prepare(module)?,
                id: module.manifest.id.to_string(),
                warmed: OnceLock::new(),
                built: OnceLock::new(),
            }))
        }
        fn warm(&self, prepared: &dyn Prepared) {
            let slot = prepared.as_any().downcast_ref::<Slot>().unwrap();
            if slot.built.get().is_some() {
                return;
            }
            slot.warmed.get_or_init(|| {
                self.warmed.lock().unwrap().push(slot.id.clone());
                let mut active = self.in_flight.lock().unwrap();
                active.insert(slot.id.clone());
                let mut peak = self.max_in_flight.lock().unwrap();
                *peak = (*peak).max(active.len());
            });
        }
        fn finish(&self, prepared: &dyn Prepared) {
            let slot = prepared.as_any().downcast_ref::<Slot>().unwrap();
            slot.built.get_or_init(|| {
                std::thread::sleep(Duration::from_millis(14));
                self.in_flight.lock().unwrap().remove(&slot.id);
                self.finished.lock().unwrap().push(slot.id.clone());
            });
        }
        fn finished(&self, prepared: &dyn Prepared) -> bool {
            prepared
                .as_any()
                .downcast_ref::<Slot>()
                .is_none_or(|slot| slot.built.get().is_some())
        }
        fn execute(
            &self,
            prepared: &dyn Prepared,
            module: &Validated,
            invocation: &Invocation,
            scope: &mut Scope<'_>,
        ) -> Result<Vec<Handle>, ExecutionError> {
            let inner = &prepared.as_any().downcast_ref::<Slot>().unwrap().inner;
            Backend::execute(
                &entelechy_cpu::CpuBackend,
                inner.as_ref(),
                module,
                invocation,
                scope,
            )
        }
    }

    let dir = std::env::temp_dir().join(format!("entelechy-turns-window-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let mut text = String::from(
        "kernel t.unused@1 { requires { field.write; } output result: Rows<Int>; compute { return 99; } }\n\
         kernel t.k0@1 { requires { field.write; } output result: Rows<Int>; compute { return element(); } }\n",
    );
    for i in 1..18 {
        text.push_str(&format!(
            "kernel t.k{i}@1 {{ requires {{ field.read; field.write; }} input x: Rows<Int>; output result: Rows<Int>; compute {{ return at(x, 0) + 1; }} }}\n"
        ));
    }
    text.push_str("node n0: t.k0@1 { domain = 64; }\n");
    for i in 1..18 {
        let prev = i - 1;
        text.push_str(&format!(
            "node n{i}: t.k{i}@1 {{ x <- n{prev}.result; domain = 64; }}\n"
        ));
    }
    text.push_str("output result <- n17.result;\n");
    std::fs::write(dir.join("scene.esn"), text).unwrap();

    let device: &'static WindowedDevice = Box::leak(Box::default());
    let mut runtime = Runtime::with_backends(
        1 << 20,
        Box::new(device),
        Some(Box::new(entelechy_cpu::CpuBackend)),
    );
    runtime.set_small(0);
    let mut session = Session::open_with(&dir.join("scene.esn"), None, runtime);
    session.prepare_in_turns();

    let mut turns = 0;
    while {
        session.sync_a_turn();
        turns += 1;
        session.scene_waiting()
    } {
        assert!(turns < 40, "finishing turns never completed");
    }
    // 18 reachable Kernels at ~14ms per finish across 12ms turns must slice across multiple turns.
    assert!(
        turns >= 18,
        "expected turn-sliced finishing, ran in {turns} turns"
    );
    let peak = *device.max_in_flight.lock().unwrap();
    assert!(
        (1..=12).contains(&peak),
        "expected sliding warm window <= 12, saw peak {peak}"
    );
    let warmed = device.warmed.lock().unwrap().clone();
    let finished = device.finished.lock().unwrap().clone();
    assert!(!warmed.iter().any(|id| id == "t.unused@1"), "{warmed:?}");
    assert!(
        !finished.iter().any(|id| id == "t.unused@1"),
        "{finished:?}"
    );
    assert_eq!(finished.len(), 18, "{finished:?}");
    assert_eq!(result(&mut session)[0], 17);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn sync_turn_checked_surfaces_bundle_landing_failure() {
    let dir = scene("bundle_fail");
    let mut at_once = Session::open(&dir.join("scene.esn"), None, 1 << 20);
    at_once.sync();
    let mut bundle = at_once
        .bundle_with_fonts(|_, _, _| unreachable!("no font nodes"))
        .unwrap();
    // Duplicate the last module so `open_bundle(..., turns = true)` queues
    // tickets across turns and `land_pending_bundle` fails on `publish_all`.
    let dup = bundle.modules.last().unwrap().clone();
    bundle.modules.push(dup);

    let err = match Session::open_bundle(
        bundle,
        "cpu",
        entelechy_session::Limits::default(),
        entelechy_session::Wait::blocking(),
        true,
    ) {
        Err(why) => why,
        Ok(mut loaded) => {
            let mut outcome = None;
            for _ in 0..20 {
                if let Err(why) = loaded.session.sync_turn_checked() {
                    // Subsequent turns keep returning the failure instead of reporting 0 waiting.
                    assert_eq!(loaded.session.sync_turn_checked().unwrap_err(), why);
                    outcome = Some(why);
                    break;
                }
            }
            outcome.expect("bundle landing failure must surface")
        }
    };
    assert!(err.contains("t.") || err.contains("already"), "{err}");

    // And a bundle missing a referenced Kernel is rejected at landing time too.
    let mut missing = at_once
        .bundle_with_fonts(|_, _, _| unreachable!("no font nodes"))
        .unwrap();
    missing.modules.pop();
    let missing_err = match Session::open_bundle(
        missing,
        "cpu",
        entelechy_session::Limits::default(),
        entelechy_session::Wait::blocking(),
        true,
    ) {
        Err(why) => why,
        Ok(mut loaded) => {
            let mut outcome = None;
            for _ in 0..20 {
                if let Err(why) = loaded.session.sync_turn_checked() {
                    outcome = Some(why);
                    break;
                }
            }
            outcome.expect("missing Kernel in bundle must fail landing")
        }
    };
    assert!(missing_err.contains("not published"), "{missing_err}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn finish_used_warms_window_domains_and_unsupplied_fallbacks() {
    use entelechy_kernel::{
        Backend, ExecutionError, Handle, Invocation, Prepared, Runtime, Scope, Validated,
    };

    #[derive(Default)]
    struct RecordingDevice {
        finished: std::sync::Mutex<Vec<String>>,
    }
    impl Backend for &'static RecordingDevice {
        fn name(&self) -> &'static str {
            "recording_gpu"
        }
        fn has_device(&self) -> bool {
            true
        }
        fn prepare(&self, module: &Validated) -> Result<Box<dyn Prepared>, String> {
            Ok(Box::new(NamedKernel(
                module.manifest.id.to_string(),
                std::sync::atomic::AtomicBool::new(false),
            )))
        }
        fn finish(&self, prepared: &dyn Prepared) {
            let named = prepared.as_any().downcast_ref::<NamedKernel>().unwrap();
            if !named.1.swap(true, std::sync::atomic::Ordering::SeqCst) {
                self.finished.lock().unwrap().push(named.0.clone());
            }
        }
        fn finished(&self, prepared: &dyn Prepared) -> bool {
            prepared
                .as_any()
                .downcast_ref::<NamedKernel>()
                .unwrap()
                .1
                .load(std::sync::atomic::Ordering::SeqCst)
        }
        fn execute(
            &self,
            _prepared: &dyn Prepared,
            module: &Validated,
            invocation: &Invocation,
            scope: &mut Scope<'_>,
        ) -> Result<Vec<Handle>, ExecutionError> {
            entelechy_cpu::CpuBackend.execute(module, invocation, scope)
        }
    }
    struct NamedKernel(String, std::sync::atomic::AtomicBool);
    impl Prepared for NamedKernel {
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    let dir = std::env::temp_dir().join(format!(
        "entelechy-turns-win-fallback-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(
        dir.join("scene.esn"),
        "kernel t.fresh@1 { requires { field.write; } output result: Rows<Int>; compute { return element(); } }\n\
         kernel t.aim@1 { requires { field.write; } output result: Rows<Int>; compute { return 1; } }\n\
         kernel t.view@1 { requires { field.read; field.write; } input aim: Rows<Int>; output result: Image; compute { return vec4(float(at(aim, 0)), 0.0, 0.0, 1.0); } }\n\
         kernel t.extra@1 { requires { field.write; } output result: Image; compute { return vec4(1.0, 0.0, 0.0, 1.0); } }\n\
         kernel t.keep@1 { requires { field.read; field.write; } input saved: Rows<Int>; output result: Rows<Int>; compute { return sample(saved); } }\n\
         input saved: Rows<Int> = \"saves/missing.field\" else fresh.result;\n\
         node fresh: t.fresh@1 { domain = 256; }\n\
         node keep: t.keep@1 { saved <~ keep.result from saved; domain = 256; }\n\
         node aim: t.aim@1 { domain = 1; }\n\
         node view: t.view@1 { aim <- aim.result; domain = window(); }\n\
         node extra: t.extra@1 { domain = window(); }\n\
         output picture <- view.result;\n\
         output result <- extra.result;\n",
    )
    .unwrap();

    let device: &'static RecordingDevice = Box::leak(Box::default());
    let runtime = Runtime::with_backends(
        1 << 20,
        Box::new(device),
        Some(Box::new(entelechy_cpu::CpuBackend)),
    );
    let mut session = Session::open_with(&dir.join("scene.esn"), None, runtime);
    session.start_from_nothing_saved();
    session.prepare_in_turns();
    for _ in 0..20 {
        session.sync_a_turn();
        if !session.scene_waiting() {
            break;
        }
    }
    let finished = device.finished.lock().unwrap().clone();
    // `t.view@1` (`domain = window()`) and `t.fresh@1` (unsupplied fallback) must
    // finish during loading even before Frame 1 sets a window, while `t.aim@1`
    // (`domain = 1`) stays on the processor without building a GPU pipeline.
    assert!(finished.iter().any(|id| id == "t.view@1"), "{finished:?}");
    assert!(finished.iter().any(|id| id == "t.extra@1"), "{finished:?}");
    assert!(finished.iter().any(|id| id == "t.fresh@1"), "{finished:?}");
    assert!(finished.iter().any(|id| id == "t.keep@1"), "{finished:?}");
    assert!(!finished.iter().any(|id| id == "t.aim@1"), "{finished:?}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn finish_used_finishes_few_only_kernels_on_ordered_without_device_builds() {
    use entelechy_kernel::{
        Backend, ExecutionError, Handle, Invocation, Prepared, Runtime, Scope, Stage, Validated,
    };

    #[derive(Default)]
    struct RecordingBackend {
        name: &'static str,
        device: bool,
        finished: std::sync::Mutex<Vec<String>>,
    }
    struct NamedKernel(String, std::sync::atomic::AtomicBool);
    impl Prepared for NamedKernel {
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }
    impl Backend for &'static RecordingBackend {
        fn name(&self) -> &'static str {
            self.name
        }
        fn has_device(&self) -> bool {
            self.device
        }
        fn prepare(&self, module: &Validated) -> Result<Box<dyn Prepared>, String> {
            Ok(Box::new(NamedKernel(
                module.manifest.id.to_string(),
                std::sync::atomic::AtomicBool::new(false),
            )))
        }
        fn finish(&self, prepared: &dyn Prepared) {
            let named = prepared.as_any().downcast_ref::<NamedKernel>().unwrap();
            if !named.1.swap(true, std::sync::atomic::Ordering::SeqCst) {
                self.finished.lock().unwrap().push(named.0.clone());
            }
        }
        fn finished(&self, prepared: &dyn Prepared) -> bool {
            prepared
                .as_any()
                .downcast_ref::<NamedKernel>()
                .unwrap()
                .1
                .load(std::sync::atomic::Ordering::SeqCst)
        }
        fn execute(
            &self,
            _prepared: &dyn Prepared,
            module: &Validated,
            invocation: &Invocation,
            scope: &mut Scope<'_>,
        ) -> Result<Vec<Handle>, ExecutionError> {
            entelechy_cpu::CpuBackend.execute(module, invocation, scope)
        }
    }

    let scene = "kernel t.aim@1 { requires { field.write; } output result: Rows<Int>; compute { return 1; } }\n\
                 kernel t.cam@1 { requires { field.read; field.write; } input aim: Rows<Int>; output result: Rows<Int>; compute { return at(aim, 0) + 1; } }\n\
                 kernel t.phys@1 { requires { field.read; field.write; } input cam: Rows<Int>; output result: Rows<Int>; compute { return at(cam, 0) + element(); } }\n\
                 kernel t.view@1 { requires { field.read; field.write; } input phys: Rows<Int>; output result: Image; compute { return vec4(float(at(phys, 0)), 0.0, 0.0, 1.0); } }\n\
                 node aim: t.aim@1 { domain = 1; }\n\
                 node cam: t.cam@1 { aim <- aim.result; domain = 2; }\n\
                 node phys: t.phys@1 { cam <- cam.result; domain = 200; }\n\
                 node view: t.view@1 { phys <- phys.result; domain = vec2(1024, 1024); }\n\
                 output result <- view.result;\n";

    for turns in [false, true] {
        let dir = std::env::temp_dir().join(format!(
            "entelechy-finish-ordered-{turns}-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("scene.esn"), scene).unwrap();

        let device: &'static RecordingBackend = Box::leak(Box::new(RecordingBackend {
            name: "recording_gpu",
            device: true,
            finished: std::sync::Mutex::new(Vec::new()),
        }));
        let ordered: &'static RecordingBackend = Box::leak(Box::new(RecordingBackend {
            name: "recording_jit",
            device: false,
            finished: std::sync::Mutex::new(Vec::new()),
        }));
        let runtime = Runtime::with_backends(1 << 20, Box::new(device), Some(Box::new(ordered)));
        let mut session = Session::open_with(&dir.join("scene.esn"), None, runtime);
        if turns {
            session.prepare_in_turns();
            for _ in 0..20 {
                session.sync_a_turn();
                if !session.scene_waiting() {
                    break;
                }
            }
        } else {
            session.sync();
        }
        // Steady-state sync hits the fast-skip and does not re-finish anything.
        session.sync();

        let dev_done = device.finished.lock().unwrap().clone();
        let ord_done = ordered.finished.lock().unwrap().clone();
        // Large GPU (`t.view@1`): device only.
        // Small-budget (`t.phys@1`): device AND ordered warmed in parallel.
        // Few-only (`t.aim@1`, `t.cam@1`): ordered only (never touches device).
        assert!(
            dev_done.iter().any(|id| id == "t.view@1"),
            "turns={turns}: {dev_done:?}"
        );
        assert!(
            dev_done.iter().any(|id| id == "t.phys@1"),
            "turns={turns}: {dev_done:?}"
        );
        assert!(
            !dev_done.iter().any(|id| id == "t.aim@1"),
            "turns={turns}: {dev_done:?}"
        );
        assert!(
            !dev_done.iter().any(|id| id == "t.cam@1"),
            "turns={turns}: {dev_done:?}"
        );

        assert!(
            ord_done.iter().any(|id| id == "t.aim@1"),
            "turns={turns}: {ord_done:?}"
        );
        assert!(
            ord_done.iter().any(|id| id == "t.cam@1"),
            "turns={turns}: {ord_done:?}"
        );
        assert!(
            ord_done.iter().any(|id| id == "t.phys@1"),
            "turns={turns}: {ord_done:?}"
        );
        assert!(
            !ord_done.iter().any(|id| id == "t.view@1"),
            "turns={turns}: {ord_done:?}"
        );

        let stage = |name: &str| {
            session
                .progress()
                .now()
                .seeds
                .iter()
                .find(|seed| seed.id.name() == name)
                .map(|seed| seed.stage)
        };
        assert_eq!(stage("t.view"), Some(Stage::Built), "turns={turns}");
        assert_eq!(stage("t.phys"), Some(Stage::Built), "turns={turns}");
        assert_ne!(stage("t.aim"), Some(Stage::Built), "turns={turns}");
        assert_ne!(stage("t.cam"), Some(Stage::Built), "turns={turns}");

        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[test]
fn finishing_in_turns_pre_fuses_and_skips_absorbed_producers() {
    use std::sync::{Mutex, OnceLock};

    use entelechy_abi::{Handle, Invocation, Scope};
    use entelechy_ir::Validated;
    use entelechy_kernel::{Backend, ExecutionError, Prepared, Runtime};

    #[derive(Default)]
    struct RecordingDevice {
        warmed: Mutex<Vec<String>>,
        finished: Mutex<Vec<String>>,
    }
    struct Slot {
        inner: Box<dyn Prepared>,
        id: String,
        warmed: OnceLock<()>,
        built: OnceLock<()>,
    }
    impl Prepared for Slot {
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }
    impl Backend for &'static RecordingDevice {
        fn name(&self) -> &'static str {
            "recording_turns"
        }
        fn has_device(&self) -> bool {
            true
        }
        fn prepare(&self, module: &Validated) -> Result<Box<dyn Prepared>, String> {
            Ok(Box::new(Slot {
                inner: entelechy_cpu::CpuBackend.prepare(module)?,
                id: module.manifest.id.to_string(),
                warmed: OnceLock::new(),
                built: OnceLock::new(),
            }))
        }
        fn warm(&self, prepared: &dyn Prepared) {
            let slot = prepared.as_any().downcast_ref::<Slot>().unwrap();
            if slot.built.get().is_none() {
                slot.warmed.get_or_init(|| {
                    self.warmed.lock().unwrap().push(slot.id.clone());
                });
            }
        }
        fn finish(&self, prepared: &dyn Prepared) {
            let slot = prepared.as_any().downcast_ref::<Slot>().unwrap();
            slot.built.get_or_init(|| {
                self.finished.lock().unwrap().push(slot.id.clone());
            });
        }
        fn finished(&self, prepared: &dyn Prepared) -> bool {
            prepared
                .as_any()
                .downcast_ref::<Slot>()
                .is_none_or(|slot| slot.built.get().is_some())
        }
        fn execute(
            &self,
            prepared: &dyn Prepared,
            module: &Validated,
            invocation: &Invocation,
            scope: &mut Scope<'_>,
        ) -> Result<Vec<Handle>, ExecutionError> {
            let inner = &prepared.as_any().downcast_ref::<Slot>().unwrap().inner;
            Backend::execute(
                &entelechy_cpu::CpuBackend,
                inner.as_ref(),
                module,
                invocation,
                scope,
            )
        }
    }

    let dir = std::env::temp_dir().join(format!("entelechy-turns-prefuse-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let mut text = String::from(
        "kernel t.k0@1 { requires { field.write; } output result: Rows<Int>; compute { return element() * 2; } }\n",
    );
    for i in 1..6 {
        text.push_str(&format!(
            "kernel t.k{i}@1 {{ requires {{ field.read; field.write; }} input x: Rows<Int>; output result: Rows<Int>; compute {{ return sample(x) + 1; }} }}\n"
        ));
    }
    text.push_str("node n0: t.k0@1 { domain = 64; }\n");
    for i in 1..6 {
        let prev = i - 1;
        text.push_str(&format!(
            "node n{i}: t.k{i}@1 {{ x <- n{prev}.result; domain = 64; }}\n"
        ));
    }
    text.push_str("output result <- n5.result;\n");
    std::fs::write(dir.join("scene.esn"), text).unwrap();

    let device: &'static RecordingDevice = Box::leak(Box::default());
    let mut runtime = Runtime::with_backends(
        1 << 20,
        Box::new(device),
        Some(Box::new(entelechy_cpu::CpuBackend)),
    );
    runtime.set_small(0);
    let mut session = Session::open_with(&dir.join("scene.esn"), None, runtime);
    session.prepare_in_turns();
    for _ in 0..20 {
        session.sync_a_turn();
        if !session.scene_waiting() {
            break;
        }
    }
    assert!(!session.scene_waiting());
    let warmed = device.warmed.lock().unwrap().clone();
    let finished = device.finished.lock().unwrap().clone();
    assert_eq!(warmed, vec!["fused.n5@1"], "{warmed:?}");
    assert_eq!(finished, vec!["fused.n5@1"], "{finished:?}");
    let report = session.evaluate(&Context::default()).unwrap();
    assert!(!report.fused.is_empty(), "Frame 0 runs fused immediately");
    assert_eq!(result(&mut session)[0], 5);
    assert_eq!(result(&mut session)[3], 11);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn warm_finishing_serializes_heavy_shaders_while_warming_light_shaders_in_parallel() {
    use std::collections::BTreeSet;
    use std::sync::{Mutex, OnceLock};

    use entelechy_abi::{Handle, Invocation, Scope};
    use entelechy_ir::Validated;
    use entelechy_kernel::{Backend, ExecutionError, Prepared, Runtime};

    #[derive(Default)]
    struct WatchdogDevice {
        in_flight: Mutex<BTreeSet<String>>,
        max_total: Mutex<usize>,
        max_heavy: Mutex<usize>,
        finished: Mutex<Vec<String>>,
    }
    struct Slot {
        inner: Box<dyn Prepared>,
        id: String,
        warmed: OnceLock<()>,
        built: OnceLock<()>,
    }
    impl Prepared for Slot {
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }
    impl Backend for &'static WatchdogDevice {
        fn name(&self) -> &'static str {
            "watchdog_gpu"
        }
        fn has_device(&self) -> bool {
            true
        }
        fn prepare(&self, module: &Validated) -> Result<Box<dyn Prepared>, String> {
            Ok(Box::new(Slot {
                inner: entelechy_cpu::CpuBackend.prepare(module)?,
                id: module.manifest.id.to_string(),
                warmed: OnceLock::new(),
                built: OnceLock::new(),
            }))
        }
        fn warm(&self, prepared: &dyn Prepared) {
            let slot = prepared.as_any().downcast_ref::<Slot>().unwrap();
            if slot.built.get().is_some() {
                return;
            }
            slot.warmed.get_or_init(|| {
                let mut active = self.in_flight.lock().unwrap();
                active.insert(slot.id.clone());
                let total = active.len();
                let heavy = active.iter().filter(|id| id.contains("heavy")).count();
                let mut peak_total = self.max_total.lock().unwrap();
                *peak_total = (*peak_total).max(total);
                let mut peak_heavy = self.max_heavy.lock().unwrap();
                *peak_heavy = (*peak_heavy).max(heavy);
            });
        }
        fn finish(&self, prepared: &dyn Prepared) {
            let slot = prepared.as_any().downcast_ref::<Slot>().unwrap();
            slot.built.get_or_init(|| {
                self.in_flight.lock().unwrap().remove(&slot.id);
                self.finished.lock().unwrap().push(slot.id.clone());
            });
        }
        fn finished(&self, prepared: &dyn Prepared) -> bool {
            prepared
                .as_any()
                .downcast_ref::<Slot>()
                .is_none_or(|slot| slot.built.get().is_some())
        }
        fn execute(
            &self,
            prepared: &dyn Prepared,
            module: &Validated,
            invocation: &Invocation,
            scope: &mut Scope<'_>,
        ) -> Result<Vec<Handle>, ExecutionError> {
            let inner = &prepared.as_any().downcast_ref::<Slot>().unwrap().inner;
            Backend::execute(
                &entelechy_cpu::CpuBackend,
                inner.as_ref(),
                module,
                invocation,
                scope,
            )
        }
    }

    let dir = std::env::temp_dir().join(format!("entelechy-turns-watchdog-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    // 5 genuinely compile-heavy shaders (`sizes.total() > 1_200`) placed
    // back-to-back in graph order, followed by 6 light shaders. Work-stealing
    // LPT backfill must keep at most `MAX_HEAVY_IN_FLIGHT` (3) heavy shaders
    // in flight while warming light shaders alongside them within `WARM_AHEAD` (8).
    let mut text = String::new();
    for h in 0..5 {
        text.push_str(&format!(
            "fn work{h}(x: Float) -> Float {{\n    let a0 = x + {h}.0;\n"
        ));
        for k in 1..360 {
            text.push_str(&format!(
                "    let a{k} = sin(a{} * 0.999 + {}.001) + a{};\n",
                k - 1,
                h + 1,
                k - 1
            ));
        }
        text.push_str(&format!(
            "    return a359;\n}}\n\
             kernel t.heavy{h}@1 {{ requires {{ field.write; }} output result: Rows<Int>; \
             compute {{ return int(work{h}(float(element()))); }} }}\n"
        ));
    }
    for l in 0..6 {
        text.push_str(&format!(
            "kernel t.light{l}@1 {{ requires {{ field.write; }} output result: Rows<Int>; compute {{ return element() + {l}; }} }}\n"
        ));
    }
    text.push_str(
        "kernel t.sum@1 { requires { field.read; field.write; } \
         input h0: Rows<Int>; input h1: Rows<Int>; input h2: Rows<Int>; \
         input h3: Rows<Int>; input h4: Rows<Int>; \
         input l0: Rows<Int>; input l1: Rows<Int>; input l2: Rows<Int>; \
         input l3: Rows<Int>; input l4: Rows<Int>; input l5: Rows<Int>; \
         output result: Rows<Int>; \
         compute { return at(h0, 0) + at(h1, 0) + at(h2, 0) + at(h3, 0) + at(h4, 0) + at(l0, 0) + at(l1, 0) + at(l2, 0) + at(l3, 0) + at(l4, 0) + at(l5, 0); } }\n",
    );
    for h in 0..5 {
        text.push_str(&format!("node h{h}: t.heavy{h}@1 {{ domain = 64; }}\n"));
    }
    for l in 0..6 {
        text.push_str(&format!("node l{l}: t.light{l}@1 {{ domain = 64; }}\n"));
    }
    text.push_str(
        "node out: t.sum@1 { h0 <- h0.result; h1 <- h1.result; h2 <- h2.result; \
         h3 <- h3.result; h4 <- h4.result; \
         l0 <- l0.result; l1 <- l1.result; l2 <- l2.result; \
         l3 <- l3.result; l4 <- l4.result; l5 <- l5.result; domain = 64; }\n\
         output result <- out.result;\n",
    );
    std::fs::write(dir.join("scene.esn"), text).unwrap();

    let device: &'static WatchdogDevice = Box::leak(Box::default());
    let mut runtime = Runtime::with_backends(
        1 << 20,
        Box::new(device),
        Some(Box::new(entelechy_cpu::CpuBackend)),
    );
    runtime.set_small(0);
    let mut session = Session::open_with(&dir.join("scene.esn"), None, runtime);
    session.prepare_in_turns();
    for _ in 0..40 {
        session.sync_a_turn();
        if !session.scene_waiting() {
            break;
        }
    }
    assert!(!session.scene_waiting());
    assert_eq!(
        *device.max_heavy.lock().unwrap(),
        3,
        "up to MAX_HEAVY_IN_FLIGHT=3 heavy shaders may warm concurrently"
    );
    let peak_total = *device.max_total.lock().unwrap();
    assert!(
        (4..=8).contains(&peak_total),
        "expected light shaders to warm alongside heavy shaders within WARM_AHEAD=8, saw {peak_total}"
    );
    assert_eq!(device.finished.lock().unwrap().len(), 12);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn literal_selector_specialization_warms_pruned_kernels_and_orders_heavy_lpt() {
    use std::sync::{Mutex, OnceLock};

    use entelechy_abi::{Handle, Invocation, Scope};
    use entelechy_ir::Validated;
    use entelechy_kernel::{Backend, ExecutionError, Prepared, Runtime};

    #[derive(Default)]
    struct RecordingDevice {
        warmed: Mutex<Vec<String>>,
        finished: Mutex<Vec<String>>,
    }
    struct Slot {
        inner: Box<dyn Prepared>,
        id: String,
        warmed: OnceLock<()>,
        built: OnceLock<()>,
    }
    impl Prepared for Slot {
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }
    impl Backend for &'static RecordingDevice {
        fn name(&self) -> &'static str {
            "gpu"
        }
        fn prepare(&self, module: &Validated) -> Result<Box<dyn Prepared>, String> {
            Ok(Box::new(Slot {
                inner: entelechy_cpu::CpuBackend.prepare(module)?,
                id: module.manifest.id.to_string(),
                warmed: OnceLock::new(),
                built: OnceLock::new(),
            }))
        }
        fn warm(&self, prepared: &dyn Prepared) {
            let slot = prepared.as_any().downcast_ref::<Slot>().unwrap();
            if slot.built.get().is_some() {
                return;
            }
            slot.warmed.get_or_init(|| {
                self.warmed.lock().unwrap().push(slot.id.clone());
            });
        }
        fn finish(&self, prepared: &dyn Prepared) {
            let slot = prepared.as_any().downcast_ref::<Slot>().unwrap();
            slot.built.get_or_init(|| {
                self.finished.lock().unwrap().push(slot.id.clone());
            });
        }
        fn finished(&self, prepared: &dyn Prepared) -> bool {
            prepared
                .as_any()
                .downcast_ref::<Slot>()
                .is_none_or(|slot| slot.built.get().is_some())
        }
        fn execute(
            &self,
            prepared: &dyn Prepared,
            module: &Validated,
            invocation: &Invocation,
            scope: &mut Scope<'_>,
        ) -> Result<Vec<Handle>, ExecutionError> {
            let inner = &prepared.as_any().downcast_ref::<Slot>().unwrap().inner;
            Backend::execute(
                &entelechy_cpu::CpuBackend,
                inner.as_ref(),
                module,
                invocation,
                scope,
            )
        }
    }

    let dir = std::env::temp_dir().join(format!("entelechy-turns-spec-lpt-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // Heavy uber-shader with 3 branches driven by `param kind`, called by two
    // nodes with literal `kind = 1` (shared) and one with `kind = 2`. Plus two
    // heavy non-specialized kernels where the heavier one sits AFTER the lighter
    // one in graph order to verify LPT ordering.
    let mut text = String::new();
    for b in 0..3 {
        text.push_str(&format!(
            "fn branch{b}(x: Float) -> Float {{\n    let a0 = x + {}.0;\n",
            b + 1
        ));
        for k in 1..40 {
            text.push_str(&format!(
                "    let a{k} = sin(a{} * 1.{k} + {}.0) * 0.5 + a{};\n",
                k - 1,
                b + 1,
                k - 1
            ));
        }
        text.push_str("    return a39;\n}\n");
    }
    text.push_str(
        "fn pick(x: Float, k: Int) -> Float {\n\
         if k == 0 { return branch0(x); }\n\
         if k == 1 { return branch1(x); }\n\
         return branch2(x);\n\
         }\n\
         kernel t.uber@1 {\n\
             requires { field.write; }\n\
             param kind: Int = 0;\n\
             output result: Rows<Float>;\n\
             compute {\n\
                 let x = float(element()) * 0.01;\n\
                 return pick(x, kind) + pick(x + 0.1, kind) + pick(x + 0.2, kind) + pick(x + 0.3, kind);\n\
             }\n\
         }\n",
    );
    // 4 compile-heavy kernels in ASCENDING size order in the graph (`h0 < h1 < h2 < h3`).
    // Work-stealing LPT backfill must launch the top 3 (`h3, h2, h1`) in the opening
    // wave before `h0`, while finishing `h1` first so `h0` backfills immediately.
    for (idx, steps) in [(0, 340), (1, 380), (2, 420), (3, 480)] {
        text.push_str(&format!(
            "fn work_h{idx}(x: Float) -> Float {{\n    let b0 = x + 1.0;\n"
        ));
        for k in 1..steps {
            text.push_str(&format!(
                "    let b{k} = sin(b{} * 0.99 + 0.01) + b{};\n",
                k - 1,
                k - 1
            ));
        }
        text.push_str(&format!(
            "    return b{};\n}}\n\
             kernel t.heavy{idx}@1 {{ requires {{ field.write; }} output result: Rows<Float>; \
             compute {{ return work_h{idx}(float(element())); }} }}\n",
            steps - 1
        ));
    }
    text.push_str(
        "kernel t.join@1 { requires { field.read; field.write; } \
         input u1a: Rows<Float>; input u1b: Rows<Float>; input u2: Rows<Float>; \
         input h0: Rows<Float>; input h1: Rows<Float>; input h2: Rows<Float>; input h3: Rows<Float>; \
         output result: Rows<Float>; \
         compute { return at(u1a, 0) + at(u1b, 0) + at(u2, 0) + at(h0, 0) + at(h1, 0) + at(h2, 0) + at(h3, 0); } }\n",
    );
    text.push_str(
        "node u1a: t.uber@1 { kind = 1; domain = 64; }\n\
         node u1b: t.uber@1 { kind = 1; domain = 64; }\n\
         node u2: t.uber@1 { kind = 2; domain = 64; }\n\
         node h0: t.heavy0@1 { domain = 64; }\n\
         node h1: t.heavy1@1 { domain = 64; }\n\
         node h2: t.heavy2@1 { domain = 64; }\n\
         node h3: t.heavy3@1 { domain = 64; }\n\
         node out: t.join@1 { u1a <- u1a.result; u1b <- u1b.result; u2 <- u2.result; \
         h0 <- h0.result; h1 <- h1.result; h2 <- h2.result; h3 <- h3.result; domain = 64; }\n\
         output result <- out.result;\n",
    );
    std::fs::write(dir.join("scene.esn"), text).unwrap();

    let device: &'static RecordingDevice = Box::leak(Box::default());
    let mut runtime = Runtime::with_backends(
        1 << 20,
        Box::new(device),
        Some(Box::new(entelechy_cpu::CpuBackend)),
    );
    runtime.set_small(0);
    let mut session = Session::open_with(&dir.join("scene.esn"), None, runtime);
    session.prepare_in_turns();
    for _ in 0..40 {
        session.sync_a_turn();
        if !session.scene_waiting() {
            break;
        }
    }
    assert!(!session.scene_waiting());
    let warmed = device.warmed.lock().unwrap().clone();
    assert!(
        !warmed.iter().any(|id| id == "t.uber@1"),
        "raw unspecialized uber-shader must never warm: {warmed:?}"
    );
    assert_eq!(
        warmed
            .iter()
            .filter(|id| id.as_str() == "spec.t_uber_p0_1@1")
            .count(),
        1,
        "u1a and u1b must share one specialized kind=1 kernel: {warmed:?}"
    );
    assert!(
        warmed.iter().any(|id| id == "spec.t_uber_p0_2@1"),
        "u2 must warm specialized kind=2 kernel: {warmed:?}"
    );
    let h0_at = warmed.iter().position(|id| id == "t.heavy0@1").unwrap();
    let h1_at = warmed.iter().position(|id| id == "t.heavy1@1").unwrap();
    let h2_at = warmed.iter().position(|id| id == "t.heavy2@1").unwrap();
    let h3_at = warmed.iter().position(|id| id == "t.heavy3@1").unwrap();
    assert!(
        h1_at < h0_at && h2_at < h0_at && h3_at < h0_at,
        "top-3 heaviest shaders must warm in the opening wave before the 4th: {warmed:?}"
    );
    assert!(
        h1_at < h2_at && h2_at < h3_at,
        "opening wave must order shortest-first for immediate backfill while keeping h3 in the initial window: {warmed:?}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}
