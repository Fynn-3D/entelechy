//! A scene packed into a binary [`Bundle`] decodes back to the same modules,
//! graph, inputs and font atlases, and plays word for word as the document
//! session it came from.

use std::path::{Path, PathBuf};

use entelechy_abi::{Domain, FieldData, Scalar, Schema};
use entelechy_kernel::{Context, Value};
use entelechy_session::bundle::Bundle;
use entelechy_session::{Limits, Session, Wait};

const SCENE: &str = "
struct Letterform { code: Int; advance: Int; first: Int; count: Int; lo: Vec2; hi: Vec2; }

kernel b.seed@1 {
    requires { field.write; }
    output result: Rows<Int>;
    compute { return 10 + element(); }
}

kernel b.step@1 {
    requires { field.read; field.write; }
    input prev: Rows<Int>;
    input weights: Rows<Int>;
    input title: Rows<Int>;
    input pasted: Rows<Int>;
    input glyphs: Rows<Letterform>;
    param gain: Int = 2;
    output result: Rows<Int>;
    compute {
        let i = element();
        let w = at(weights, i % count(weights));
        let t = at(title, i % count(title));
        let p = at(pasted, 0);
        let g = at(glyphs, i % count(glyphs)).advance;
        return at(prev, i) + w * gain + t + p + g;
    }
}

kernel b.codes@1 {
    requires { field.write; }
    param page: Int = 0;
    output result: Rows<Int>;
    compute {
        return if page == 0 { [111, 20013, 73][element()] } else { [73, 111, 0][element()] };
    }
}

kernel b.say@1 {
    requires { field.write; }
    param page: Int = 0;
    output result: Rows<Int>;
    compute {
        return if page == 0 { [65, 66, 0][element()] } else { [90, 0, 0][element()] };
    }
}

param gain: Int = 3;
param page: Int = 0;

input weights: Rows<Int> = \"assets/weights.field\";
input title: Rows<Int> = text \"Hi!\";
input pasted: Rows<Int> = clipboard;

node seed: b.seed@1 { domain = 4; }
node codes: b.codes@1 { page = page; domain = 3; }
node face: font \"fonts/sample.ttf\" { codes <- codes.result; }
node step: b.step@1 {
    prev <~ step.result from seed.result;
    weights <- weights;
    title <- title;
    pasted <- pasted;
    glyphs <- face.glyphs;
    gain = gain;
}
node say: b.say@1 { page = page; domain = 3; }

output result <- step.result;
output copied <- say.result to clipboard;
";

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("entelechy-bundle-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("assets")).unwrap();
    std::fs::create_dir_all(dir.join("fonts")).unwrap();
    let weights = FieldData::from_storage(
        Schema::new(vec![Scalar::Int]),
        Domain::Rows(3),
        vec![5u32, 7, 11],
    )
    .unwrap();
    std::fs::write(
        dir.join("assets/weights.field"),
        entelechy_formats::file::encode_data(&weights),
    )
    .unwrap();
    std::fs::write(
        dir.join("fonts/sample.ttf"),
        entelechy_import::font::sample::latin(),
    )
    .unwrap();
    std::fs::write(dir.join("scene.esn"), SCENE).unwrap();
    dir
}

fn pack_scene(scene_path: &Path) -> (Session, Vec<u8>) {
    let runtime = Session::runtime_for("jit", Limits::default()).unwrap();
    let mut docs = Session::open_with(scene_path, None, runtime);
    let events = docs.sync();
    assert!(docs.graph().is_some(), "{events:?}");
    let bundle = docs
        .bundle_with_fonts(|_node, path: &Path, static_chars| {
            let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
            let (compact, _) =
                entelechy_import::font::read_compact(&bytes, static_chars, static_chars.is_some())?;
            Ok(entelechy_session::bundle::BundledAtlas::Compact(compact))
        })
        .expect("scene bundles cleanly");
    let encoded = bundle.encode();
    (docs, encoded)
}

fn output_words(session: &mut Session, port: &str) -> Vec<u32> {
    let handle = session.output(Some(port)).unwrap();
    session.field(handle).unwrap().values().to_vec()
}

#[test]
fn corrupt_or_truncated_bundles_are_refused() {
    let dir = scratch("corrupt");
    let (_, bytes) = pack_scene(&dir.join("scene.esn"));
    let _ = std::fs::remove_dir_all(&dir);

    assert!(Bundle::decode(&[]).is_err());
    assert!(Bundle::decode(b"NOPE\x01\x00\x00\x00").is_err());
    assert!(Bundle::decode(b"ENTB\x02").is_err());
    for cut in [5, bytes.len() / 3, bytes.len() / 2, bytes.len() - 1] {
        assert!(
            Bundle::decode(&bytes[..cut]).is_err(),
            "truncation at {cut} of {} must fail",
            bytes.len()
        );
    }
}

#[test]
fn bundled_session_matches_document_session_across_frames() {
    let dir = scratch("parity");
    let (mut docs, bytes) = pack_scene(&dir.join("scene.esn"));

    let decoded = Bundle::decode(&bytes).expect("bundle decodes");
    assert_eq!(
        decoded.encode(),
        bytes,
        "encode -> decode -> encode is exact"
    );

    let loaded = Session::open_bundle(decoded, "jit", Limits::default(), Wait::blocking(), false)
        .expect("bundle opens on jit");
    assert!(
        loaded.said.iter().any(|s| s == "scene loaded"),
        "{:?}",
        loaded.said
    );
    let mut bundled = loaded.session;

    for frame in 0..5 {
        if frame == 2 {
            docs.set_param("page", Value::Int(1)).unwrap();
            bundled.set_param("page", Value::Int(1)).unwrap();
            docs.set_param("gain", Value::Int(5)).unwrap();
            bundled.set_param("gain", Value::Int(5)).unwrap();
        }
        if frame == 3 {
            docs.place_clipboard("ok!").unwrap();
            bundled.place_clipboard("ok!").unwrap();
        }
        docs.sync_lines();
        bundled.sync_lines();
        let ctx = Context {
            time: f64::from(frame) * 0.016,
            window: [64.0, 48.0],
            ..Context::default()
        };
        docs.evaluate(&ctx).unwrap();
        bundled.evaluate(&ctx).unwrap();
        assert_eq!(
            output_words(&mut bundled, "result"),
            output_words(&mut docs, "result"),
            "frame {frame} differed"
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn turn_based_bundle_prepares_and_reports_scene_loaded() {
    let dir = scratch("turns");
    let (_, bytes) = pack_scene(&dir.join("scene.esn"));
    let _ = std::fs::remove_dir_all(&dir);

    let decoded = Bundle::decode(&bytes).expect("bundle decodes");
    let loaded = Session::open_bundle(decoded, "jit", Limits::default(), Wait::blocking(), true)
        .expect("bundle starts in turns");
    let mut said = loaded.said;
    let mut session = loaded.session;
    for _ in 0..64 {
        if session.graph().is_some() {
            break;
        }
        said.extend(session.sync_turn_lines());
    }
    assert!(session.graph().is_some(), "graph landed after turns");
    assert!(said.iter().any(|s| s == "scene loaded"), "{said:?}");
    session.evaluate(&Context::default()).unwrap();
    assert_eq!(output_words(&mut session, "result").len(), 4);
}

#[test]
fn voxel_example_bundles_and_renders_identically_on_jit() {
    let voxel = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../examples/voxel/scene.esn");
    let (mut docs, bytes) = pack_scene(&voxel);
    let decoded = Bundle::decode(&bytes).expect("voxel bundle decodes");
    let mut bundled =
        Session::open_bundle(decoded, "jit", Limits::default(), Wait::blocking(), false)
            .expect("voxel bundle opens")
            .session;

    let ctx = Context {
        time: 0.0,
        window: [80.0, 60.0],
        scale: 1.0,
        ..Context::default()
    };
    docs.sync_lines();
    bundled.sync_lines();
    docs.evaluate(&ctx).unwrap();
    bundled.evaluate(&ctx).unwrap();
    assert_eq!(
        output_words(&mut bundled, "result"),
        output_words(&mut docs, "result")
    );
}

#[test]
fn v1_bundle_stream_still_decodes_and_bundled_saves_round_trip_across_sessions() {
    let dir = scratch("saves");
    std::fs::create_dir_all(&dir).unwrap();
    let scene_path = dir.join("scene.esn");
    std::fs::write(
        &scene_path,
        "kernel s.fresh@1 { requires { field.write; } output result: Rows<Int>; compute { return 10; } }\n\
         kernel s.bump@1 {\n\
           requires { field.read; field.write; }\n\
           input last: Rows<Int>;\n\
           output result: Rows<Int>;\n\
           compute { return at(last, 0) + 1; }\n\
         }\n\
         input saved: Rows<Int> = \"saves/tally.field\" else fresh.result;\n\
         node fresh: s.fresh@1 { domain = 1; }\n\
         node step: s.bump@1 { last <~ step.result from saved; domain = 1; }\n\
         output result <- step.result;\n\
         output kept <- step.result to \"saves/tally.field\";\n",
    )
    .unwrap();

    let built = Session::build("cpu", Limits::default(), Wait::blocking()).unwrap();
    let mut doc_session = Session::open_with(&scene_path, None, built.runtime);
    doc_session.start_from_nothing_saved();
    doc_session.sync();
    let bundle = doc_session
        .bundle_with_fonts(|_, _, _| unreachable!("no fonts"))
        .unwrap();
    assert_eq!(bundle.saves.len(), 1);
    assert_eq!(bundle.saves[0].slot, "saves/tally.field");
    assert_eq!(bundle.saves[0].output, "kept");
    assert_eq!(bundle.inputs.len(), 0);

    let encoded = bundle.encode();
    let decoded = Bundle::decode(&encoded).expect("v3 bundle decodes");
    assert_eq!(decoded.saves, bundle.saves);

    // Synthesize a legacy v1 stream (version byte 1 at offset 16, no trailing `saves` list).
    // Works because this scene has zero static inputs and zero fonts.
    let mut no_saves = bundle.clone();
    no_saves.saves.clear();
    let mut legacy_v1 = no_saves.encode();
    assert_eq!(legacy_v1[16], 3);
    legacy_v1[16] = 1;
    assert_eq!(
        *legacy_v1.last().unwrap(),
        0,
        "empty saves list is 1 zero byte"
    );
    legacy_v1.pop();
    let decoded_v1 = Bundle::decode(&legacy_v1).expect("legacy v1 bundle decodes");
    assert!(decoded_v1.saves.is_empty());

    // First bundled session starts from fallback (10 -> 11 -> 12) and emits dirty save bytes.
    let mut run1 = Session::open_bundle(
        decoded.clone(),
        "jit",
        Limits::default(),
        Wait::blocking(),
        false,
    )
    .unwrap()
    .session;
    assert_eq!(run1.save_slots(), vec!["saves/tally.field"]);
    run1.evaluate(&Context::default()).unwrap();
    run1.confirm().unwrap();
    assert_eq!(output_words(&mut run1, "result"), vec![11]);
    run1.evaluate(&Context::default()).unwrap();
    run1.confirm().unwrap();
    assert_eq!(output_words(&mut run1, "result"), vec![12]);
    let saved_bytes = run1
        .take_dirty_save(0)
        .expect("confirmed frame produced save bytes");
    assert!(
        run1.take_dirty_save(0).is_none(),
        "taken once until next change"
    );

    // Second bundled session preloads `saved_bytes` and continues from 12 -> 13!
    let mut run2 = Session::open_bundle(decoded, "jit", Limits::default(), Wait::blocking(), false)
        .unwrap()
        .session;
    run2.load_save("saves/tally.field", &saved_bytes).unwrap();
    run2.evaluate(&Context::default()).unwrap();
    run2.confirm().unwrap();
    assert_eq!(output_words(&mut run2, "result"), vec![13]);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn filtered_sampling_ops_round_trip_through_binary_bundle() {
    let dir =
        std::env::temp_dir().join(format!("entelechy-bundle-filtered-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let scene_path = dir.join("scene.esn");
    std::fs::write(
        &scene_path,
        "kernel s.tex@1 {
            requires { field.write; }
            output result: Grid<Vec4>;
            compute {
                let p = coord();
                let c = if (int(p.x) + int(p.y)) % 2 == 0 { 1.0 } else { 0.0 };
                return vec4(c, p.x / 16.0, p.y / 16.0, 1.0);
            }
        }
        kernel s.sample@1 {
            requires { field.read; field.write; }
            input tex: Grid<Vec4>;
            output result: Grid<Vec4>;
            compute {
                let p = coord() * 2.0 + vec2(0.5, 0.5);
                let a = at_repeat(tex, p - vec2(4.0, 4.0));
                let b = at_linear(tex, p, 1.5);
                let c = at_repeat(tex, p, 1.0);
                let d = at_linear(tex, p, vec2(4.0, 0.0), vec2(0.0, 0.5));
                let e = at_repeat(tex, p, vec2(4.0, 0.0), vec2(0.0, 0.5));
                return (a + b + c + d + e) * 0.2;
            }
        }
        node tex: s.tex@1 { domain = vec2(16, 16); }
        node out: s.sample@1 { tex <- tex.result; domain = vec2(8, 8); }
        output result <- out.result;
        ",
    )
    .unwrap();

    let built = Session::build("cpu", Limits::default(), Wait::blocking()).unwrap();
    let mut doc_session = Session::open_with(&scene_path, None, built.runtime);
    doc_session.sync();
    doc_session.evaluate(&Context::default()).unwrap();
    let expected = output_words(&mut doc_session, "result");

    let bundle = doc_session
        .bundle_with_fonts(|_, _, _| unreachable!("no fonts"))
        .unwrap();
    let decoded = Bundle::decode(&bundle.encode()).expect("filtered op bundle decodes");

    for backend in ["cpu", "jit"] {
        let mut session = Session::open_bundle(
            decoded.clone(),
            backend,
            Limits::default(),
            Wait::blocking(),
            false,
        )
        .unwrap()
        .session;
        session.evaluate(&Context::default()).unwrap();
        assert_eq!(
            output_words(&mut session, "result"),
            expected,
            "bundled filtered sampling mismatch on {backend}"
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn v3_bundle_compresses_large_fields_and_round_trips() {
    let dir = scratch("compress");
    let raw_vals: Vec<u32> = (0..16_384u32).map(|i| i / 64).collect();
    let big = FieldData::from_values(
        Schema::new(vec![Scalar::Int]),
        Domain::Rows(raw_vals.len() as u32),
        &raw_vals,
    )
    .unwrap();
    std::fs::write(
        dir.join("assets/weights.field"),
        entelechy_formats::file::encode_data_compressed(&big),
    )
    .unwrap();
    let (_docs, encoded) = pack_scene(&dir.join("scene.esn"));
    let _ = std::fs::remove_dir_all(&dir);

    // 16,384 Ints = 65,536 raw bytes; v3 shuffle+zlib bundle must be far smaller.
    assert!(
        encoded.len() < 16_384,
        "expected compressed bundle, got {} bytes",
        encoded.len()
    );
    let decoded = Bundle::decode(&encoded).expect("compressed v3 bundle decodes");
    let (_, loaded) = decoded
        .inputs
        .iter()
        .find(|(name, _)| name == "weights")
        .expect("weights input present");
    assert_eq!(*loaded, big);
}

#[test]
fn v3_bundle_preserves_compressed_ktx2_textures_through_bundle() {
    let dir = std::env::temp_dir().join(format!("entelechy-bundle-ktx2-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let domain = Domain::Grid(64, 64);
    let mips = entelechy_abi::block::max_mip_count(domain);
    let bc7 = entelechy_abi::CompressedBlocks::encode_unorm8_mips(
        entelechy_abi::BlockFormat::Bc7RgbaUnorm,
        domain,
        &vec![180u8; 64 * 64 * 4],
        mips,
        false,
    )
    .unwrap();
    let bc4 = entelechy_abi::CompressedBlocks::encode_unorm8_mips(
        entelechy_abi::BlockFormat::Bc4RUnorm,
        domain,
        &vec![90u8; 64 * 64],
        mips,
        false,
    )
    .unwrap();
    std::fs::write(
        dir.join("albedo.ktx2"),
        entelechy_formats::texture::encode_ktx2(domain, &bc7).unwrap(),
    )
    .unwrap();
    std::fs::write(
        dir.join("rough.ktx2"),
        entelechy_formats::texture::encode_ktx2(domain, &bc4).unwrap(),
    )
    .unwrap();
    let scene_path = dir.join("scene.esn");
    std::fs::write(
        &scene_path,
        "kernel t.read@1 {
            requires { field.read; field.write; }
            input albedo: Grid<Vec4 as unorm8>;
            input rough: Grid<Float as unorm8>;
            output result: Grid<Vec4>;
            compute {
                let p = coord() + vec2(0.5, 0.5);
                let a = at_linear(albedo, p);
                let r = at_linear(rough, p);
                return vec4(a.x, a.y, r, a.w);
            }
        }
        input albedo: Grid<Vec4 as unorm8> = \"albedo.ktx2\";
        input rough: Grid<Float as unorm8> = \"rough.ktx2\";
        node out: t.read@1 { albedo <- albedo; rough <- rough; domain = vec2(8, 8); }
        output result <- out.result;
        ",
    )
    .unwrap();

    let (mut docs, encoded) = pack_scene(&scene_path);
    let _ = std::fs::remove_dir_all(&dir);

    // Raw BC7+BC4 mip chains are ~8.2 KiB; zlib-compressed bundle must stay tiny.
    assert!(
        encoded.len() < 4096,
        "expected zlib-compressed BC bundle, got {} bytes",
        encoded.len()
    );
    let decoded = Bundle::decode(&encoded).expect("compressed BC bundle decodes");
    let (_, loaded_albedo) = decoded
        .inputs
        .iter()
        .find(|(n, _)| n == "albedo")
        .expect("albedo input present");
    assert_eq!(loaded_albedo.blocks(), Some(&bc7));
    let (_, loaded_rough) = decoded
        .inputs
        .iter()
        .find(|(n, _)| n == "rough")
        .expect("rough input present");
    assert_eq!(loaded_rough.blocks(), Some(&bc4));

    let mut bundled =
        Session::open_bundle(decoded, "jit", Limits::default(), Wait::blocking(), false)
            .expect("BC bundle opens on jit")
            .session;
    docs.evaluate(&Context::default()).unwrap();
    bundled.evaluate(&Context::default()).unwrap();
    assert_eq!(
        output_words(&mut bundled, "result"),
        output_words(&mut docs, "result")
    );
}

#[test]
fn v3_bundle_preserves_dct_field_textures_and_promotes_to_gpu_bc() {
    let dir = std::env::temp_dir().join(format!("entelechy-bundle-dct-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let domain = Domain::Grid(64, 64);
    let mut rgba = vec![255u8; 64 * 64 * 4];
    for y in 0..64usize {
        for x in 0..64usize {
            let p = (y * 64 + x) * 4;
            rgba[p] = ((x * 4).min(255)) as u8;
            rgba[p + 1] = ((y * 4).min(255)) as u8;
            rgba[p + 2] = 160;
        }
    }
    let dct_bytes =
        entelechy_formats::file::encode_dct_unorm8(domain, 4, &rgba, 88, false, true).unwrap();
    std::fs::write(dir.join("albedo.field"), &dct_bytes).unwrap();
    let scene_path = dir.join("scene.esn");
    std::fs::write(
        &scene_path,
        "kernel t.read@1 {
            requires { field.read; field.write; }
            input albedo: Grid<Vec4 as unorm8>;
            output result: Grid<Vec4>;
            compute {
                return at_linear(albedo, coord() + vec2(0.5, 0.5));
            }
        }
        input albedo: Grid<Vec4 as unorm8> = \"albedo.field\";
        node out: t.read@1 { albedo <- albedo; domain = vec2(8, 8); }
        output result <- out.result;
        ",
    )
    .unwrap();

    let (mut docs, encoded) = pack_scene(&scene_path);
    let _ = std::fs::remove_dir_all(&dir);

    let decoded = Bundle::decode(&encoded).expect("DCT v3 bundle decodes");
    assert_eq!(
        decoded.encode(),
        encoded,
        "DCT bundle round-trips byte for byte"
    );
    assert!(
        decoded.dct_sources.contains_key("albedo"),
        "dct_sources preserved for compact re-encoding"
    );
    let (_, loaded) = decoded
        .inputs
        .iter()
        .find(|(n, _)| n == "albedo")
        .expect("albedo input present");
    let hint = loaded
        .block_hint()
        .expect("dct+zlib texture carries GPU BC promotion hint without CPU BC stall");
    assert_eq!(hint.format, entelechy_abi::BlockFormat::Bc7RgbaUnorm);
    let bc7_chain_bytes = entelechy_abi::BlockFormat::Bc7RgbaUnorm
        .mip_chain_byte_len(domain, entelechy_abi::block::max_mip_count(domain))
        .unwrap();
    assert!(
        encoded.len() < bc7_chain_bytes,
        "bundle ({} B) stays smaller than raw BC7 mip chain ({bc7_chain_bytes} B)",
        encoded.len(),
    );

    let mut bundled =
        Session::open_bundle(decoded, "jit", Limits::default(), Wait::blocking(), false)
            .expect("DCT bundle opens on jit")
            .session;
    docs.evaluate(&Context::default()).unwrap();
    bundled.evaluate(&Context::default()).unwrap();
    let jit_words = output_words(&mut bundled, "result");
    assert_eq!(jit_words, output_words(&mut docs, "result"));

    // On a GPU adapter, opening the same compact DCT bundle transcodes on-device
    // straight into hardware BC7 with matching texels and zero CPU BC encode.
    if let Ok(opened) = Session::open_bundle(
        Bundle::decode(&encoded).unwrap(),
        "gpu",
        Limits::default(),
        Wait::blocking(),
        false,
    ) {
        let mut gpu_session = opened.session;
        gpu_session.evaluate(&Context::default()).unwrap();
        let gpu_words = output_words(&mut gpu_session, "result");
        assert_eq!(gpu_words.len(), jit_words.len());
        for (idx, (&jw, &gw)) in jit_words.iter().zip(&gpu_words).enumerate() {
            let jf = f32::from_bits(jw);
            let gf = f32::from_bits(gw);
            assert!(
                (jf - gf).abs() <= 0.03,
                "GPU-transcoded DCT bundle mismatch at word {idx}: jit={jf} vs gpu={gf}"
            );
        }
    }
}

#[test]
fn bundle_pre_specializes_literal_selector_kernels_and_drops_raw_uber_kernel() {
    let dir = std::env::temp_dir().join(format!("entelechy-bundle-spec-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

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
         kernel s.uber@1 {\n\
             requires { field.write; }\n\
             param kind: Int = 0;\n\
             output result: Rows<Float>;\n\
             compute {\n\
                 let x = float(element()) * 0.01;\n\
                 return pick(x, kind) + pick(x + 0.1, kind) + pick(x + 0.2, kind) + pick(x + 0.3, kind);\n\
             }\n\
         }\n\
         kernel s.add@1 {\n\
             requires { field.read; field.write; }\n\
             input a: Rows<Float>; input b: Rows<Float>;\n\
             output result: Rows<Float>;\n\
             compute { return sample(a) + sample(b); }\n\
         }\n\
         node n1: s.uber@1 { kind = 1; domain = 16; }\n\
         node n2: s.uber@1 { kind = 2; domain = 16; }\n\
         node out: s.add@1 { a <- n1.result; b <- n2.result; domain = 16; }\n\
         output result <- out.result;\n",
    );
    let scene_path = dir.join("scene.esn");
    std::fs::write(&scene_path, text).unwrap();

    let built = Session::build("cpu", Limits::default(), Wait::blocking()).unwrap();
    let mut doc_session = Session::open_with(&scene_path, None, built.runtime);
    doc_session.sync();
    doc_session.evaluate(&Context::default()).unwrap();
    let expected = output_words(&mut doc_session, "result");

    let bundle = doc_session
        .bundle_with_fonts(|_, _, _| unreachable!("no fonts"))
        .unwrap();
    let ids: Vec<String> = bundle
        .modules
        .iter()
        .map(|m| m.manifest.id.to_string())
        .collect();
    assert!(
        !ids.iter().any(|id| id == "s.uber@1"),
        "raw unspecialized uber-kernel should be dropped from bundle: {ids:?}"
    );
    assert!(
        ids.iter().any(|id| id == "spec.s_uber_p0_1@1")
            && ids.iter().any(|id| id == "spec.s_uber_p0_2@1"),
        "bundle must carry pre-specialized kernels directly: {ids:?}"
    );

    let decoded = Bundle::decode(&bundle.encode()).unwrap();
    let mut bundled =
        Session::open_bundle(decoded, "jit", Limits::default(), Wait::blocking(), false)
            .unwrap()
            .session;
    bundled.evaluate(&Context::default()).unwrap();
    assert_eq!(output_words(&mut bundled, "result"), expected);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn bundle_decodes_deep_else_if_dispatch_chain() {
    use std::fmt::Write;
    let dir = std::env::temp_dir().join(format!("entelechy-deep-if-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // 140-branch else-if chain exceeds MAX_TYPE_DEPTH + 8 (72) while staying well
    // inside the language front end's 256-deep syntactic nesting limit.
    let mut src = String::from(
        "kernel d.dispatch@1 {\n  requires { field.write; }\n  output result: Rows<Int>;\n  compute {\n    let e = element();\n    if e == 0 { return 100; }",
    );
    for i in 1..140 {
        let _ = write!(src, " else if e == {i} {{ return {}; }}", 100 + i);
    }
    src.push_str(
        " else { return -1; }\n  }\n}\n\nnode out: d.dispatch@1 { domain = 144; }\noutput result <- out.result;\n",
    );
    let scene_path = dir.join("scene.esn");
    std::fs::write(&scene_path, src).unwrap();

    let built = Session::build("cpu", Limits::default(), Wait::blocking()).unwrap();
    let mut doc_session = Session::open_with(&scene_path, None, built.runtime);
    doc_session.sync();
    doc_session.evaluate(&Context::default()).unwrap();
    let expected = output_words(&mut doc_session, "result");

    let bundle = doc_session
        .bundle_with_fonts(|_, _, _| unreachable!("no fonts"))
        .unwrap();
    let decoded = Bundle::decode(&bundle.encode()).expect("deep else-if bundle must decode");
    let mut bundled =
        Session::open_bundle(decoded, "cpu", Limits::default(), Wait::blocking(), false)
            .unwrap()
            .session;
    bundled.evaluate(&Context::default()).unwrap();
    assert_eq!(output_words(&mut bundled, "result"), expected);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn compute_gpu_gate_scales_with_domain_and_matches_between_docs_and_bundle() {
    let check_scene = |tag: &str, source: &str, expected_gate: bool| {
        let dir = std::env::temp_dir().join(format!(
            "entelechy-gpu-gate-{tag}-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let scene_path = dir.join("scene.esn");
        std::fs::write(&scene_path, source).unwrap();

        let built = Session::build("cpu", Limits::default(), Wait::blocking()).unwrap();
        let mut doc_session = Session::open_with(&scene_path, None, built.runtime);
        let events = doc_session.sync();
        assert!(
            doc_session.graph().is_some(),
            "{tag}: scene failed to load: {events:?}"
        );
        assert_eq!(
            doc_session.needs_compute_gpu(),
            expected_gate,
            "{tag}: live document session gate mismatch"
        );

        let bundle = doc_session
            .bundle_with_fonts(|_, _, _| unreachable!("no fonts"))
            .unwrap();
        let decoded = Bundle::decode(&bundle.encode()).unwrap();
        let bundled =
            Session::open_bundle(decoded, "cpu", Limits::default(), Wait::blocking(), true)
                .unwrap()
                .session;
        assert_eq!(
            bundled.needs_compute_gpu(),
            expected_gate,
            "{tag}: bundled session gate mismatch (before turns finish)"
        );
        let _ = std::fs::remove_dir_all(&dir);
    };

    // 1. Small-domain (`domain = 1`) logic kernel with `loop 800` (`typical_work > 6_000`)
    //    always runs on CPU (`<= FEW_ELEMENTS`) and must NOT demand a compute GPU.
    check_scene(
        "small-domain-loop",
        r#"
kernel g.logic@1 {
    requires { field.write; }
    output result: Rows<Float>;
    compute {
        let acc = loop 800 with s = 0.0 {
            let x = float(index()) * 0.125;
            let a = sin(x) + cos(x);
            let b = a * a + 1.0;
            let c = b * 0.5 + x * 0.25;
            return s + c;
        };
        return acc;
    }
}
node logic: g.logic@1 { domain = 1; }
output result <- logic.result;
"#,
        false,
    );

    // 2. The exact same heavy kernel over a large 2D grid (`256 x 256`) MUST demand a compute GPU.
    check_scene(
        "large-grid-heavy-shader",
        r#"
kernel g.march@1 {
    requires { field.write; }
    output result: Grid<Float>;
    compute {
        let acc = loop 800 with s = 0.0 {
            let x = float(index()) * 0.125;
            let a = sin(x) + cos(x);
            let b = a * a + 1.0;
            let c = b * 0.5 + x * 0.25;
            return s + c;
        };
        return acc;
    }
}
node march: g.march@1 { domain = vec2(256, 256); }
output result <- march.result;
"#,
        true,
    );

    // 3. `Group` workgroup kernel MUST demand a compute GPU.
    check_scene(
        "group-workgroup",
        r#"
kernel g.grp@1 {
    requires { field.write; }
    output result: Rows<Float>;
    group 64 { return float(lane()); }
}
node grp: g.grp@1 { domain = 64; }
output result <- grp.result;
"#,
        true,
    );

    // 4. `Volume` field kernel MUST demand a compute GPU.
    check_scene(
        "volume-field",
        r#"
kernel g.vol@1 {
    requires { field.write; }
    output result: Volume<Float>;
    compute { return 1.0; }
}
node vol: g.vol@1 { domain = vec3(8, 8, 8); }
output result <- vol.result;
"#,
        true,
    );

    // 5. `native.trace@1` ray tracing MUST demand a compute GPU in BOTH documents and bundles.
    check_scene(
        "native-trace",
        r#"
struct Ray { origin: Vec3; tmin: Float; dir: Vec3; tmax: Float; }
struct Triangle { a: Int; b: Int; c: Int; }

kernel g.rays@1 {
    requires { field.write; }
    output result: Grid<Ray>;
    compute { return Ray { origin: vec3(0.0, 0.0, -2.0), tmin: 0.001, dir: vec3(0.0, 0.0, 1.0), tmax: 100.0 }; }
}
kernel g.verts@1 {
    requires { field.write; }
    output result: Rows<Vec3>;
    compute { return vec3(float(element()), 0.0, 0.0); }
}
kernel g.tris@1 {
    requires { field.write; }
    output result: Rows<Triangle>;
    compute { return Triangle { a: 0, b: 1, c: 2 }; }
}
node rays: g.rays@1 { domain = vec2(16, 16); }
node verts: g.verts@1 { domain = 3; }
node tris: g.tris@1 { domain = 1; }
node hits: native.trace@1 { rays <- rays.result; vertices <- verts.result; triangles <- tris.result; }
output result <- hits.hits;
"#,
        true,
    );
}

