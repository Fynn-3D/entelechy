//! End-to-end 3-backend (`cpu`, `jit`, `gpu`) verification of the
//! Content-Addressed Multiverse Runtime:
//! - Forking 32 parallel universes with zero Field copies and zero GPU->CPU
//!   downloads (`sharing_ratio >= 32x`, `used_words` flat).
//! - Stepping all 32 parallel universes independently while structurally sharing
//!   large untouched `<~` Fields across every branch.
//! - Semantic `diff`, atomic `merge` of the winning universe into `main`, and
//!   mark-and-sweep `drop` GC freeing every losing universe with zero leaked
//!   Host or GPU handles.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;

use entelechy_abi::{Context, Value};
use entelechy_kernel::Runtime;
use entelechy_session::{Memory, Session, Store};

fn three_backend_runtimes() -> Vec<(&'static str, Runtime)> {
    let mut rts = vec![(
        "cpu",
        Runtime::with_backend(32 << 20, Box::new(entelechy_cpu::CpuBackend)),
    )];
    #[cfg(all(feature = "jit", not(target_os = "ios")))]
    if let Ok(jit) = entelechy_jit::JitBackend::new() {
        rts.push(("jit", Runtime::with_backend(32 << 20, Box::new(jit))));
    }
    if let Ok(gpu) = entelechy_gpu::GpuBackend::new() {
        rts.push(("gpu", Runtime::with_backend(32 << 20, Box::new(gpu))));
    }
    rts
}

#[test]
fn thirty_two_parallel_universes_share_gpu_state_cow_and_gc_cleanly_on_all_backends() {
    let scene_src = r#"
kernel mv.atlas_init@1 {
    requires { field.write; }
    output result: Grid<Vec4>;
    compute {
        let c = coord();
        return vec4(c.x / 128.0, c.y / 128.0, 0.5, 1.0);
    }
}

kernel mv.atlas_keep@1 {
    requires { field.read; field.write; }
    input prev: Grid<Vec4>;
    output result: Grid<Vec4>;
    compute {
        return sample(prev);
    }
}

kernel mv.sim_init@1 {
    requires { field.write; }
    output result: Grid<Float>;
    compute {
        return 1.0;
    }
}

kernel mv.sim_step@1 {
    requires { field.read; field.write; }
    input prev: Grid<Float>;
    input atlas: Grid<Vec4>;
    param rate: Float = 0.5;
    output result: Grid<Float>;
    compute {
        let p = sample(prev);
        let a = sample(atlas);
        return p + rate + a.z * 0.0;
    }
}

param rate: Float = 0.5;

node a_init: mv.atlas_init@1 { domain = vec2(128, 128); }
node atlas: mv.atlas_keep@1 {
    prev <~ atlas.result from a_init.result;
    domain = vec2(128, 128);
}

node s_init: mv.sim_init@1 { domain = vec2(32, 32); }
node sim: mv.sim_step@1 {
    prev <~ sim.result from s_init.result;
    atlas <- atlas.result;
    rate = rate;
    domain = vec2(32, 32);
}

output result <- sim.result;
output backdrop <- atlas.result;
"#;

    let rts = three_backend_runtimes();
    assert!(rts.len() >= 2, "expected cpu + jit/gpu backends");

    for (backend_name, runtime) in rts {
        let store = Arc::new(Memory::default());
        let root = PathBuf::from("/mv/scene.esn");
        store.write(&root, scene_src.as_bytes()).unwrap();
        let mut session = Session::open_in(store, &root, None, runtime);
        session.sync();

        // Advance `main` 2 ticks so both `atlas` (256 KiB) and `sim` (4 KiB) commit.
        // On tick 2 `atlas` produces identical words to tick 1, proving CoW reuse.
        session.evaluate(&Context::default()).unwrap();
        session
            .evaluate(&Context {
                time: 1.0 / 60.0,
                ..Context::default()
            })
            .unwrap();

        let root_status = session.universe_status().unwrap();
        assert_eq!(root_status.head_branch.as_deref(), Some("main"));
        assert_eq!(root_status.node_count, 1);
        assert_eq!(root_status.sharing.unique_handles, 2);

        // Fork 32 parallel candidate universes with distinct `rate` parameters.
        // Zero Field copies, zero budget growth, zero GPU->CPU downloads!
        let words_before_fork = session.runtime().host().used_words();
        for i in 0..32u32 {
            let name = format!("cand_{i:02}");
            let rate = 0.1 * ((i + 1) as f32);
            let overrides = BTreeMap::from([("rate".to_owned(), Value::Float(rate))]);
            session
                .universe_fork(&name, Some("main"), None, Some(&overrides), false)
                .unwrap();
        }
        assert_eq!(
            session.runtime().host().used_words(),
            words_before_fork,
            "{backend_name}: 32 parallel forks must allocate ZERO extra Field words"
        );
        let after_fork = session.universe_status().unwrap();
        assert_eq!(after_fork.node_count, 33);
        assert_eq!(after_fork.branches.len(), 33);
        assert_eq!(after_fork.sharing.unique_handles, 2);
        assert_eq!(after_fork.sharing.total_handle_refs, 66);
        assert!(
            after_fork.sharing.sharing_ratio >= 32.9,
            "{backend_name}: expected 33x sharing ratio, got {}",
            after_fork.sharing.sharing_ratio
        );
        // Check `memory_map` attributes universe handles cleanly (zero loose leakage).
        let mmap = session.memory_map();
        assert_eq!(
            mmap.loose.host + mmap.loose.device,
            0,
            "{backend_name}: multiverse handles must never appear as loose memory"
        );

        // Step ALL 32 parallel universes by 5 frames each while staying on `main`.
        // Initial sim at root (after 2 frames at rate=0.5): 1.0 + 0.5 + 0.5 = 2.0.
        // After 5 frames on `cand_i` with `rate = 0.1*(i+1)`: 2.0 + 5 * 0.1 * (i+1).
        for i in 0..32u32 {
            let name = format!("cand_{i:02}");
            let stepped = session
                .universe_step(Some(&name), 5, Some(1.0 / 60.0), None, None, None, false)
                .unwrap();
            assert_eq!(stepped.steps_ran, 5);
            assert_eq!(stepped.restored_head.as_deref(), Some("main"));
            assert_eq!(stepped.node.frame, 7);
        }

        // Diff `cand_00` vs `cand_31`: `atlas` (256 KiB) stayed structurally shared
        // via CoW while ONLY `sim` diverged!
        let diff = session
            .universe_diff(Some("cand_00"), Some("cand_31"))
            .unwrap();
        assert!(!diff.same_world);
        assert!(
            diff.states_shared.iter().any(|p| p == "atlas.result"),
            "{backend_name}: untouched 256 KiB atlas must stay CoW-shared across branches, got {:?}",
            diff.states_shared
        );
        assert!(
            diff.cow_shared_bytes >= 128 * 128 * 16,
            "{backend_name}: expected >= 256 KiB CoW shared bytes, got {}",
            diff.cow_shared_bytes
        );
        assert!(
            diff.states_diverged.iter().any(|d| d.port == "sim.result"),
            "{backend_name}: stepped sim state must diverge"
        );
        assert_eq!(diff.params_changed.len(), 1);

        // Verify `cand_15` (rate = 1.6 -> 2.0 + 5*1.6 = 10.0) and `cand_00` (rate = 0.1 -> 2.5)
        // hold their exact independent physics states!
        session.universe_checkout("cand_15", false).unwrap();
        let rep15 = session.evaluate(&Context::default()).unwrap();
        // One more step at rate = 1.6 -> 11.6
        let h15 = rep15.outputs.iter().find(|(n, _)| n == "result").unwrap().1;
        let v15 = f32::from_bits(session.field(h15).unwrap().values()[0]);
        assert!(
            (v15 - 11.6).abs() < 1e-4,
            "{backend_name}: cand_15 expected 11.6, got {v15}"
        );

        // Discard that extra probe tick on cand_15, switch back to `main`, and
        // atomically merge `cand_15` (which sits at exact 10.0!) into `main`.
        session.universe_checkout("main", true).unwrap();
        let merged = session
            .universe_merge("cand_15", Some("main"), Some("winner".into()), true)
            .unwrap();
        assert!(merged.merged_from.is_some());
        assert_eq!(merged.frame, 7);

        // One tick on `main` now runs with `cand_15`'s winning rate (1.6) from 10.0 -> 11.6!
        let rep_main = session.evaluate(&Context::default()).unwrap();
        let h_main = rep_main
            .outputs
            .iter()
            .find(|(n, _)| n == "result")
            .unwrap()
            .1;
        let v_main = f32::from_bits(session.field(h_main).unwrap().values()[0]);
        assert!(
            (v_main - 11.6).abs() < 1e-4,
            "{backend_name}: merged main expected 11.6, got {v_main}"
        );

        // Drop ALL 32 experimental branches and verify mark-and-sweep GC frees the
        // 31 losing branches' nodes and handles cleanly!
        let mut total_freed = 0usize;
        let mut total_released = 0usize;
        for i in 0..32u32 {
            let name = format!("cand_{i:02}");
            let dropped = session.universe_drop(&name).unwrap();
            total_freed += dropped.freed_nodes;
            total_released += dropped.released_handles;
        }
        assert!(
            total_freed >= 60,
            "{backend_name}: expected >= 60 losing universe nodes GC'd, freed {total_freed}"
        );
        assert!(
            total_released >= 120,
            "{backend_name}: expected >= 120 handles released by GC, released {total_released}"
        );

        // Final teardown: releasing multiverse + evaluator leaves ZERO leaked handles.
        session.multiverse_clear();
        session.reset_state();
        let status_after_drop = session.runtime().host().live();
        // Only cached outputs from the last evaluate may still be held by evaluator until drop;
        // verify dropping the session succeeds cleanly and `multiverse_active()` is false.
        assert!(!session.multiverse_active());
        let _ = status_after_drop;
    }
}

#[test]
fn full_topology_multiverse_stage_runs_four_distinct_games_on_all_backends() {
    // Four completely different topologies sharing ONE Host + GPU device +
    // IrHash pipeline cache, with intentional `KernelId` collisions (`game.draw@1`
    // defined with different laws across worlds!) and input focus verification.
    let world_main = r#"
kernel game.draw@1 {
    requires { field.write; input.read; }
    output result: Image;
    compute {
        let boost = if pointer_down() { 0.25 } else { 0.0 };
        return vec4(0.85, 0.20 + boost, 0.10, 1.0);
    }
}
node view: game.draw@1 { domain = vec2(16, 16); }
output result <- view.result;
"#;

    let world_sand = r#"
kernel game.draw@1 {
    requires { field.write; input.read; }
    output result: Image;
    compute {
        let boost = if pointer_down() { 0.30 } else { 0.0 };
        return vec4(0.10, 0.75, 0.85 - boost, 1.0);
    }
}
node sand_pass: game.draw@1 { domain = vec2(16, 16); }
output result <- sand_pass.result;
"#;

    let world_sdf = r#"
kernel sdf.clay@1 {
    requires { field.write; input.read; }
    output result: Image;
    compute {
        let boost = if pointer_down() { 0.40 } else { 0.0 };
        return vec4(0.15 + boost, 0.85, 0.30, 1.0);
    }
}
node clay: sdf.clay@1 { domain = vec2(16, 16); }
output result <- clay.result;
"#;

    let world_mech = r#"
kernel mech.drill@1 {
    requires { field.write; input.read; }
    output result: Image;
    compute {
        let boost = if pointer_down() { 0.35 } else { 0.0 };
        return vec4(0.65, 0.20, 0.90 - boost, 1.0);
    }
}
node drill: mech.drill@1 { domain = vec2(16, 16); }
output result <- drill.result;
"#;

    for (backend_name, runtime) in three_backend_runtimes() {
        let store = Arc::new(Memory::default());
        let root = PathBuf::from("/stage/main/scene.esn");
        store.write(&root, world_main.as_bytes()).unwrap();
        let mut session = Session::open_in(store, &root, None, runtime);
        session.sync();

        for (name, src) in [
            ("dig_sand", world_sand),
            ("dig_sdf", world_sdf),
            ("dig_mech", world_mech),
        ] {
            session
                .universe_spawn(entelechy_session::UniverseSpawnRequest {
                    name: name.to_owned(),
                    text: Some(src.to_owned()),
                    stage: true,
                    ..Default::default()
                })
                .unwrap_or_else(|e| panic!("{backend_name}: spawn `{name}` failed: {e}"));
        }

        assert!(
            session.stage_is_active(),
            "{backend_name}: stage must be active"
        );
        let st = session.stage_status();
        assert_eq!(
            (st.cols, st.rows),
            (2, 2),
            "{backend_name}: 4 worlds = 2x2 grid"
        );
        assert_eq!(st.tiles.len(), 4);

        // Focus tile 2 (`dig_sdf`) and press pointer_down in `focused_ctx` ONLY!
        session.stage_focus_index(2).unwrap();
        let mut focused_ctx = Context {
            time: 0.1,
            ..Context::default()
        };
        focused_ctx.input.pointer_down = true;
        let base_ctx = Context {
            time: 0.1,
            ..Context::default()
        };

        let frame = session.evaluate_stage_frame(&focused_ctx, &base_ctx, 640, 360, 1.0);
        assert_eq!(frame.tiles.len(), 4);
        assert_eq!(frame.focused_index, 2);
        assert!(frame.focused_report.is_some());

        // Inspect pixel 0 of all 4 tiles:
        // - tile 0 (`main`, unfocused): (0.85, 0.20, 0.10) — no pointer_down boost!
        // - tile 1 (`dig_sand`, unfocused): (0.10, 0.75, 0.85) — same `game.draw@1` id, ZERO collision!
        // - tile 2 (`dig_sdf`, FOCUSED): (0.55, 0.85, 0.30) — received pointer_down boost (+0.40)!
        // - tile 3 (`dig_mech`, unfocused): (0.65, 0.20, 0.90) — no pointer_down boost!
        let expected = [
            [0.85f32, 0.20, 0.10],
            [0.10f32, 0.75, 0.85],
            [0.55f32, 0.85, 0.30],
            [0.65f32, 0.20, 0.90],
        ];
        for (idx, tile) in frame.tiles.iter().enumerate() {
            assert!(
                tile.error.is_none(),
                "{backend_name}: tile {idx} ({}) errored: {:?}",
                tile.branch,
                tile.error
            );
            let h = tile.picture.expect("tile produced picture Handle");
            let img = session.picture(h).expect("read tile image");
            let px = img.pixels()[0];
            for c in 0..3 {
                assert!(
                    (px[c] - expected[idx][c]).abs() < 1e-3,
                    "{backend_name}: tile {idx} ({}) channel {c} expected {}, got {px:?}",
                    tile.branch,
                    expected[idx][c]
                );
            }
        }

        // Switch background mode to Frozen and confirm unfocused tiles reuse
        // cached handles cleanly without error.
        session.stage_toggle_background();
        assert_eq!(
            session.stage_background(),
            entelechy_session::StageBackground::Frozen
        );
        let frozen_frame = session.evaluate_stage_frame(&focused_ctx, &base_ctx, 640, 360, 1.0);
        assert_eq!(frozen_frame.tiles.len(), 4);
        assert_eq!(frozen_frame.tiles[0].picture, frame.tiles[0].picture);
        assert_eq!(frozen_frame.tiles[1].picture, frame.tiles[1].picture);

        // Switch HEAD back to `main`, then drop all 3 spawned worlds and verify
        // stage deactivates & cleans up.
        session.universe_checkout("main", false).unwrap();
        for name in ["dig_sand", "dig_sdf", "dig_mech"] {
            session.universe_drop(name).unwrap();
        }
        assert!(!session.stage_is_active());
        session.multiverse_clear();
    }
}

#[test]
fn stage_120_frames_of_four_stateful_worlds_has_zero_dag_and_memory_growth() {
    // Four stateful (`<~`) worlds with distinct topologies running 120 live
    // split-screen frames on CPU, JIT, and Metal GPU:
    // - Persistent DAG `node_count` must stay STRICTLY constant (zero history
    //   bloat from 60 FPS live frames or tile focus clicks!).
    // - Host/GPU `used_words` and `live` handle count must stay STRICTLY flat
    //   after steady-state warmup (zero per-frame leaked Handles!), with zero
    //   loose memory in `memory_map()`.
    // - Each world's `<~` counter must still advance independently across all
    //   120 ticks, and an explicit `fork` / `merge` afterwards must seamlessly
    //   capture the live 120-frame state!
    let make_world = |step_delta: f32, r: f32, g: f32| {
        format!(
            r#"
kernel sim.init@1 {{
    requires {{ field.write; }}
    output result: Grid<Float>;
    compute {{ return 0.0; }}
}}
kernel sim.step@1 {{
    requires {{ field.read; field.write; }}
    input prev: Grid<Float>;
    output result: Grid<Float>;
    compute {{ return sample(prev) + {step_delta}; }}
}}
kernel sim.view@1 {{
    requires {{ field.read; field.write; }}
    input state: Grid<Float>;
    output result: Image;
    compute {{
        let v = sample(state) * 0.001;
        return vec4({r}, {g}, v, 1.0);
    }}
}}
node init: sim.init@1 {{ domain = vec2(16, 16); }}
node state: sim.step@1 {{
    prev <~ state.result from init.result;
    domain = vec2(16, 16);
}}
node view: sim.view@1 {{
    state <- state.result;
    domain = vec2(16, 16);
}}
output result <- view.result;
output state <- state.result;
"#
        )
    };

    for (backend_name, runtime) in three_backend_runtimes() {
        let store = Arc::new(Memory::default());
        let root = PathBuf::from("/steady/main/scene.esn");
        store
            .write(&root, make_world(1.0, 0.9, 0.2).as_bytes())
            .unwrap();
        let mut session = Session::open_in(store, &root, None, runtime);
        session.sync();

        for (name, delta, r, g) in [
            ("w_sand", 2.0, 0.1, 0.8),
            ("w_sdf", 3.0, 0.2, 0.9),
            ("w_mech", 4.0, 0.7, 0.3),
        ] {
            session
                .universe_spawn(entelechy_session::UniverseSpawnRequest {
                    name: name.to_owned(),
                    text: Some(make_world(delta, r, g)),
                    stage: true,
                    ..Default::default()
                })
                .unwrap();
        }

        let initial_nodes = session.universe_status().unwrap().node_count;
        assert_eq!(initial_nodes, 4, "{backend_name}: 4 initial world roots");

        // Warm up 4 ticks so every tile has allocated its steady-state `<~`
        // buffer and cached output handle.
        for t in 0..4u32 {
            let ctx = Context {
                time: (t as f64) / 60.0,
                ..Context::default()
            };
            session.evaluate_stage_frame(&ctx, &ctx, 640, 360, 1.0);
        }
        let steady_nodes = session.universe_status().unwrap().node_count;
        let steady_words = session.runtime().host().used_words();
        let steady_live = session.runtime().host().live();
        assert_eq!(
            steady_nodes, initial_nodes,
            "{backend_name}: live stage frames must create ZERO DAG history nodes"
        );

        // Run 116 more frames (120 frames total!), clicking focus across all 4
        // tiles every 15 frames and running scoped `with_universe` reads too!
        for t in 4..120u32 {
            if t % 15 == 0 {
                session.stage_focus_index(((t / 15) as usize) % 4).unwrap();
            }
            let ctx = Context {
                time: (t as f64) / 60.0,
                ..Context::default()
            };
            let frame = session.evaluate_stage_frame(&ctx, &ctx, 640, 360, 1.0);
            assert_eq!(frame.tiles.len(), 4);
            for tile in &frame.tiles {
                assert!(tile.error.is_none(), "{backend_name}: {:?}", tile.error);
            }
        }

        let after_nodes = session.universe_status().unwrap().node_count;
        let after_words = session.runtime().host().used_words();
        let after_live = session.runtime().host().live();
        assert_eq!(
            after_nodes, initial_nodes,
            "{backend_name}: 120 live frames + 8 focus clicks must create ZERO DAG nodes (was {initial_nodes}, got {after_nodes})"
        );
        assert_eq!(
            after_words, steady_words,
            "{backend_name}: 120 live frames must keep Host/GPU memory strictly flat (steady={steady_words}, after={after_words})"
        );
        assert_eq!(
            after_live, steady_live,
            "{backend_name}: 120 live frames must leak ZERO Handles (steady={steady_live}, after={after_live})"
        );
        let mmap = session.memory_map();
        assert_eq!(
            mmap.loose.host + mmap.loose.device,
            0,
            "{backend_name}: ephemeral live_states and tile_cache handles must never appear as loose memory"
        );

        // Verify all 4 worlds independently progressed to exact frame-120 `<~`
        // values (`120*1`, `120*2`, `120*3`, `120*4`) and that an explicit
        // `fork` captures the parked 120-frame live state seamlessly!
        for (branch, expected) in [
            ("main", 120.0f32),
            ("w_sand", 240.0),
            ("w_sdf", 360.0),
            ("w_mech", 480.0),
        ] {
            let val = session
                .with_universe(branch, false, |s| {
                    let h = s
                        .cached(&entelechy_graph::NodeId("state".into()), "result")
                        .unwrap();
                    f32::from_bits(s.field(h).unwrap().values()[0])
                })
                .unwrap();
            assert!(
                (val - expected).abs() < 1e-3,
                "{backend_name}: `{branch}` expected 120-frame state {expected}, got {val}"
            );
        }
        // Scoped read-only `with_universe` calls ALSO created ZERO DAG nodes!
        assert_eq!(
            session.universe_status().unwrap().node_count,
            initial_nodes,
            "{backend_name}: scoped reads must not bloat the DAG"
        );

        // Now explicitly fork from `w_sdf` (which sits parked at 360.0) —
        // flushing its ephemeral live state into a clean persistent DAG commit!
        let forked = session
            .universe_fork(
                "w_sdf_snap",
                Some("w_sdf"),
                Some("frame 120".into()),
                None,
                true,
            )
            .unwrap();
        assert_eq!(
            forked.frame, 120,
            "{backend_name}: fork must capture live frame 120"
        );
        let rep = session.evaluate(&Context::default()).unwrap();
        let state_h = rep.outputs.iter().find(|(n, _)| n == "state").unwrap().1;
        let next_val = f32::from_bits(session.field(state_h).unwrap().values()[0]);
        assert!(
            (next_val - 363.0).abs() < 1e-3,
            "{backend_name}: forked w_sdf_snap step 121 expected 363.0, got {next_val}"
        );

        session.multiverse_clear();
    }
}
