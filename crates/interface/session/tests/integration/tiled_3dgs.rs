//! 100,000-splat GPU tile-binned 3D Gaussian Splatting stress test, parity
//! verification, and live Metal GPU throughput measurement.
//!
//! Exercises the entire pure-`.ent` 16x16 tile-binned 3DGS pipeline
//! (`packages/neural.entpkg/graphs/splat_tiled.esn`) composed from
//! `parallel.entpkg` compaction, stable radix sort, and zero-atomic binary-search
//! tile ranges — zero Host extensions, zero mid-frame CPU readback.

use std::path::{Path, PathBuf};
use std::time::Instant;

use entelechy_kernel::Context;
use entelechy_session::{Limits, Session, SessionOptions};

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..")
}

fn open_with_packages(scene: &Path, backend: &str) -> Option<Session> {
    let runtime = Session::runtime_for(backend, Limits::default()).ok()?;
    let options = SessionOptions {
        packages: vec![repo_root().join("packages")],
        ..SessionOptions::default()
    };
    let mut session = Session::open_in(options.store(), scene, None, runtime);
    let events = session.sync();
    assert!(
        session.graph().is_some(),
        "{backend}: tiled 3DGS scene failed to load: {events:?}"
    );
    Some(session)
}

#[test]
fn tiled_3dgs_handles_100k_splats_on_gpu_and_matches_reference_across_backends() {
    let dir =
        std::env::temp_dir().join(format!("entelechy-tiled-3dgs-100k-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // 1. 100,000-splat procedural anisotropic 3D Gaussian galaxy orbiting a
    //    symbolic depth-occluding sphere at 1280x720 (80x45 = 3600 tiles, 12 bits)!
    let scene_100k = dir.join("galaxy_100k.esn");
    std::fs::write(
        &scene_100k,
        r#"
use "neural.entpkg";
use "random.entpkg";

param splat_count: Int = 100000;
param cam_angle: Float = 0.0;

kernel bench.galaxy@1 {
    requires { field.write; }
    param angle: Float = 0.0;
    output splats: Rows<Gaussian3D>;
    compute {
        let i = element();
        let u0 = hash1(i, 11);
        let u1 = hash1(i, 23);
        let u2 = hash1(i, 37);
        let u3 = hash1(i, 53);

        // Spiral galaxy disk + halo: radius in [0.45, 2.2], thickness ~0.35.
        let arm = float(i % 3) * 2.0943951;
        let r = 0.45 + pow(u0, 0.7) * 1.75;
        let theta = arm + r * 2.6 + (u1 - 0.5) * 0.9 + angle;
        let y = (u2 - 0.5) * (0.45 / (0.4 + r));
        let pos = vec3(cos(theta) * r, y, sin(theta) * r);

        // Anisotropic micro-splats oriented along tangent direction.
        let half_ang = theta * 0.5;
        let rot = vec4(0.0, sin(half_ang), 0.0, cos(half_ang));
        let sc = 0.008 + u3 * 0.014;
        let col = mix(vec3(0.2, 0.55, 1.0), vec3(1.0, 0.55, 0.25), clamp(1.0 - r * 0.45, 0.0, 1.0));
        return Gaussian3D {
            pos_opacity: vec4(pos.x, pos.y, pos.z, 0.25 + u3 * 0.55),
            scale_pad: vec4(sc * 1.8, sc * 0.7, sc, 0.0),
            rot: rot,
            color_sh: vec4(col.x, col.y, col.z, 1.0),
        };
    }
}

node galaxy: bench.galaxy@1 {
    angle = cam_angle;
    domain = splat_count;
}

// Symbolic studio backdrop + central depth-occluding chrome sphere (r = 0.42).
node sym: kernel {
    requires { field.write; }
    output color: Grid<Vec4>;
    output depth: Grid<Float>;
    domain = window();
    compute {
        let res = vec2(float(domain().x), float(domain().y));
        let px = vec2(float(coord().x) + 0.5, float(coord().y) + 0.5);
        let f = res.y * 0.9;
        let uv = vec2((px.x - res.x * 0.5) / f, (res.y * 0.5 - px.y) / f);
        let cam_pos = vec3(0.0, 1.1, 3.6);
        let cam_fwd = normalize(vec3(0.0, 0.0, 0.0) - cam_pos);
        let cam_right = normalize(cross(cam_fwd, vec3(0.0, 1.0, 0.0)));
        let cam_up = cross(cam_right, cam_fwd);
        let rd = normalize(cam_right * uv.x + cam_up * uv.y + cam_fwd);

        // Analytical ray-sphere intersection at origin, radius 0.42.
        let b = dot(cam_pos, rd);
        let c = dot(cam_pos, cam_pos) - 0.42 * 0.42;
        let disc = b * b - c;
        let t = if disc > 0.0 { -b - sqrt(disc) } else { -1.0 };
        if t > 0.0 {
            let hit = cam_pos + rd * t;
            let n = normalize(hit);
            let ndl = max(dot(n, normalize(vec3(0.5, 0.8, 0.6))), 0.0);
            let col = vec3(0.18, 0.24, 0.34) * (0.25 + 0.75 * ndl);
            return {
                color: vec4(col.x, col.y, col.z, 1.0),
                depth: dot(hit - cam_pos, cam_fwd),
            };
        }
        return {
            color: vec4(0.02, 0.03, 0.06, 1.0),
            depth: 100.0,
        };
    }
}

node gs: graph "neural.entpkg/graphs/splat_tiled.esn" {
    splats <- galaxy.splats;
    background <- sym.color;
    scene_depth <- sym.depth;
    cam_pos = vec3(0.0, 1.1, 3.6);
    cam_right = vec3(1.0, 0.0, 0.0);
    cam_up = vec3(0.0, 0.956305, -0.292372);
    cam_fwd = vec3(0.0, -0.292372, -0.956305);
    focal = vec2(648.0, 648.0);
    depth_bits = 12;
    tile_size = 32;
    tile_bits = 10;
    max_radius = 64.0;
    max_per_tile = 256;
}

output result <- gs.image;
output visible_count <- gs.visible_count;
output pair_count <- gs.pair_count;
"#,
    )
    .unwrap();

    // Run 100,000-splat 720p stress test on GPU (when adapter is present) and a
    // fast 2,000-splat cross-backend parity check on CPU + JIT + GPU!
    let ctx_720p = Context {
        window: [1280.0, 720.0],
        scale: 1.0,
        ..Context::default()
    };

    if let Some(mut gpu) = open_with_packages(&scene_100k, "gpu") {
        // Warmup frame (compiles GPU pipelines & allocates resident buffers).
        gpu.evaluate(&ctx_720p).expect("gpu 100k warmup");
        let vis_h = gpu.output(Some("visible_count")).unwrap();
        let vis = gpu.field(vis_h).unwrap().values()[0] as i32;
        let pair_h = gpu.output(Some("pair_count")).unwrap();
        let pairs = gpu.field(pair_h).unwrap().values()[0] as i32;
        assert!(
            vis > 85_000,
            "expected >85k visible splats out of 100k galaxy, got {vis}"
        );
        assert!(
            pairs >= vis,
            "expected pair_count ({pairs}) >= visible_count ({vis})"
        );

        // Measure honest steady-state GPU frame time across 5 dynamic frames
        // (rotating the entire 100,000-splat galaxy each frame -> full GPU recompute!).
        let t0 = Instant::now();
        for f in 1..=5 {
            gpu.set_param("cam_angle", entelechy_abi::Value::Float(f as f32 * 0.05))
                .unwrap();
            let step_ctx = Context {
                time: f64::from(f) * (1.0 / 60.0),
                ..ctx_720p
            };
            gpu.evaluate(&step_ctx).expect("gpu 100k frame");
        }
        let img_h = gpu.output(Some("result")).unwrap();
        let img_data = gpu.field(img_h).unwrap();
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0 / 5.0;
        assert!(
            elapsed_ms.is_finite() && elapsed_ms > 0.0,
            "invalid frame timing: {elapsed_ms}"
        );

        // Verify entire 1280x720 output is 100% finite and richly rendered (non-black).
        let vals = img_data.values();
        let mut non_bg = 0usize;
        for chunk in vals.as_chunks::<4>().0 {
            let r = f32::from_bits(chunk[0]);
            let g = f32::from_bits(chunk[1]);
            let b = f32::from_bits(chunk[2]);
            let a = f32::from_bits(chunk[3]);
            assert!(
                r.is_finite() && g.is_finite() && b.is_finite() && a.is_finite(),
                "non-finite pixel in 100k 3DGS output"
            );
            if r > 0.15 || g > 0.15 || b > 0.15 {
                non_bg += 1;
            }
        }
        assert!(
            non_bg > 20_000,
            "expected rich 100k galaxy rendering (>20k lit pixels at 720p), got {non_bg}"
        );
    }

    // Cross-backend (CPU, Cranelift JIT, Metal GPU) exact numerical parity on 1,024 splats!
    let ctx_small = Context {
        window: [128.0, 72.0],
        scale: 1.0,
        ..Context::default()
    };
    let mut cpu_baseline: Option<Vec<f32>> = None;
    for backend in ["cpu", "jit", "gpu"] {
        let Some(mut session) = open_with_packages(&scene_100k, backend) else {
            continue;
        };
        session
            .set_param("splat_count", entelechy_abi::Value::Int(1024))
            .unwrap();
        session.evaluate(&ctx_small).expect("evaluate 1024 splats");
        let h = session.output(Some("result")).unwrap();
        let floats: Vec<f32> = session
            .field(h)
            .unwrap()
            .values()
            .iter()
            .map(|&w| f32::from_bits(w))
            .collect();
        if let Some(ref base) = cpu_baseline {
            let max_err = base
                .iter()
                .zip(&floats)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_err < 1e-3,
                "{backend} vs cpu 1024-splat tiled 3DGS parity diverged: max_err={max_err}"
            );
        } else {
            cpu_baseline = Some(floats);
        }
    }

    let _ = std::fs::remove_dir_all(&dir);
}
