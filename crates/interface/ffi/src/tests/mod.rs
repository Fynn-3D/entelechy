use super::*;

/// Corrupt bundle bytes are refused without panic and leave their
/// reason in `entelechy_open_error`.
#[test]
fn corrupt_bundle_is_refused() {
    let bad = b"not a bundle";
    let jit = CString::new("jit").unwrap();
    let session = unsafe { entelechy_open_bundle(bad.as_ptr(), bad.len(), jit.as_ptr()) };
    assert!(session.is_null());
    let why = unsafe { CStr::from_ptr(entelechy_open_error()) }.to_string_lossy();
    assert!(!why.is_empty());

    let owned = entelechy_alloc(bad.len());
    assert!(!owned.is_null());
    unsafe { std::ptr::copy_nonoverlapping(bad.as_ptr(), owned, bad.len()) };
    let session = unsafe { entelechy_open_bundle_owned(owned, bad.len(), jit.as_ptr()) };
    assert!(session.is_null());
}

/// A call made while another is inside is refused as a NULL session's
/// is, and the session serves again once the first leaves.
#[cfg(feature = "full")]
#[test]
fn a_call_while_another_is_inside_is_refused() {
    let dir = std::env::temp_dir().join(format!("entelechy-ffi-inside-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(
        dir.join("scene.esn"),
        "node fill: kernel { requires { field.write; } output result: Image; domain = vec2(4, 4); compute { return vec4(0.5, 0.5, 0.5, 1.0); } }\noutput result <- fill.result;\n",
    )
    .unwrap();
    let scene = CString::new(dir.join("scene.esn").to_str().unwrap()).unwrap();
    let cpu = CString::new("cpu").unwrap();
    let session = unsafe { entelechy_open(scene.as_ptr(), cpu.as_ptr(), std::ptr::null()) };
    assert!(!session.is_null());
    let status = CString::new(r#"{"op":"status"}"#).unwrap();
    {
        let _inside = unsafe { enter(session) }.expect("the first call enters");
        assert!(unsafe { enter(session) }.is_none());
        assert_eq!(unsafe { entelechy_evaluate(session, std::ptr::null()) }, -1);
        let answer = unsafe { CStr::from_ptr(entelechy_request(session, status.as_ptr())) };
        assert!(answer.to_bytes().is_empty());
        // Read-only loading status and backend stay readable while a turn is suspended.
        let backend = unsafe { CStr::from_ptr(entelechy_play_backend(session)) };
        assert_eq!(backend.to_str().unwrap(), "cpu");
        let mut progress = -1.0f32;
        let detail = unsafe { CStr::from_ptr(entelechy_play_loading(session, &mut progress)) };
        assert!((0.0..=1.0).contains(&progress), "progress={progress}");
        assert!(!detail.to_bytes().is_empty());
        // Not freed under the call inside it.
        unsafe { entelechy_close(session) };
    }
    assert_eq!(unsafe { entelechy_evaluate(session, std::ptr::null()) }, 0);
    let answer = unsafe { CStr::from_ptr(entelechy_request(session, status.as_ptr())) };
    assert!(answer.to_string_lossy().contains("\"ok\""));
    unsafe { entelechy_close(session) };
    let _ = std::fs::remove_dir_all(&dir);
}

/// A narrow Field's widened words stay until the next evaluate, as
/// the header says, however many other Fields are read meanwhile.
#[cfg(feature = "full")]
#[test]
fn widened_words_outlive_other_reads() {
    let dir = std::env::temp_dir().join(format!("entelechy-ffi-widened-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let node = |name: &str, value: i32| {
        format!(
            "node {name}: kernel {{ requires {{ field.write; }} output result: Rows<Int as u8>; domain = 4096; compute {{ return {value}; }} }}\n"
        )
    };
    let text = format!(
        "{}{}output a <- a.result;\noutput b <- b.result;\n",
        node("a", 1),
        node("b", 2)
    );
    std::fs::write(dir.join("scene.esn"), text).unwrap();
    let scene = CString::new(dir.join("scene.esn").to_str().unwrap()).unwrap();
    let cpu = CString::new("cpu").unwrap();
    let session = unsafe { entelechy_open(scene.as_ptr(), cpu.as_ptr(), std::ptr::null()) };
    assert!(!session.is_null());
    assert_eq!(unsafe { entelechy_evaluate(session, std::ptr::null()) }, 0);
    let empty = || EntelechyField {
        words: std::ptr::null(),
        width: 0,
        height: 0,
        depth: 0,
        count: 0,
        stride: 0,
        shape: 0,
        pixels: 0,
        schema: std::ptr::null(),
    };
    let (name_a, name_b) = (CString::new("a").unwrap(), CString::new("b").unwrap());
    let mut a = empty();
    assert_eq!(
        unsafe { entelechy_output(session, name_a.as_ptr(), &mut a) },
        0
    );
    for _ in 0..4 {
        let mut b = empty();
        assert_eq!(
            unsafe { entelechy_output(session, name_b.as_ptr(), &mut b) },
            0
        );
    }
    // Read through the pointer the first call gave.
    let words = unsafe { std::slice::from_raw_parts(a.words, a.count as usize) };
    assert!(words.iter().all(|word| *word == 1), "{:?}", &words[..8]);
    unsafe { entelechy_close(session) };
    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(feature = "full")]
#[test]
fn bundled_saves_round_trip_through_c_abi() {
    let dir = std::env::temp_dir().join(format!("entelechy-ffi-saves-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let scene_path = dir.join("scene.esn");
    std::fs::write(
        &scene_path,
        "kernel s.fresh@1 { requires { field.write; } output result: Rows<Int>; compute { return 5; } }\n\
         kernel s.step@1 { requires { field.read; field.write; } input last: Rows<Int>; output result: Rows<Int>; compute { return at(last, 0) + 1; } }\n\
         kernel s.pic@1 { requires { field.read; field.write; } input v: Rows<Int>; output result: Image; compute { return vec4(float(at(v, 0)) / 100.0, 0.0, 0.0, 1.0); } }\n\
         input saved: Rows<Int> = \"save.field\" else fresh.result;\n\
         node fresh: s.fresh@1 { domain = 1; }\n\
         node step: s.step@1 { last <~ step.result from saved; domain = 1; }\n\
         node pic: s.pic@1 { v <- step.result; domain = vec2(2, 2); }\n\
         output picture <- pic.result;\n\
         output kept <- step.result to \"save.field\";\n",
    )
    .unwrap();

    let built = entelechy_session::Session::build(
        "cpu",
        entelechy_session::Limits::default(),
        entelechy_session::Wait::blocking(),
    )
    .unwrap();
    let mut docs = entelechy_session::Session::open_with(&scene_path, None, built.runtime);
    docs.start_from_nothing_saved();
    docs.sync();
    let bundle_bytes = docs
        .bundle_with_fonts(|_, _, _| unreachable!())
        .unwrap()
        .encode();

    let jit = CString::new("jit").unwrap();
    let s1 =
        unsafe { entelechy_open_bundle(bundle_bytes.as_ptr(), bundle_bytes.len(), jit.as_ptr()) };
    assert!(!s1.is_null());
    let slot_ptr = unsafe { entelechy_save_slot(s1, 0) };
    assert!(!slot_ptr.is_null());
    let slot_name = unsafe { CStr::from_ptr(slot_ptr) }
        .to_str()
        .unwrap()
        .to_owned();
    assert_eq!(slot_name, "save.field");
    assert!(unsafe { entelechy_save_slot(s1, 1) }.is_null());

    assert_eq!(unsafe { entelechy_play_frame(s1, 16.0, 16.0, 1.0, 0.0) }, 0);
    assert_eq!(unsafe { entelechy_save_flush(s1) }, 0);
    let mut save_len = 0usize;
    let save_ptr = unsafe { entelechy_save_take(s1, 0, &mut save_len) };
    assert!(!save_ptr.is_null() && save_len > 0);
    let saved = unsafe { std::slice::from_raw_parts(save_ptr, save_len) }.to_vec();
    unsafe { entelechy_close(s1) };

    let s2 =
        unsafe { entelechy_open_bundle(bundle_bytes.as_ptr(), bundle_bytes.len(), jit.as_ptr()) };
    assert!(!s2.is_null());
    let slot_c = CString::new("save.field").unwrap();
    assert_eq!(
        unsafe { entelechy_save_load(s2, slot_c.as_ptr(), saved.as_ptr(), saved.len()) },
        0
    );
    assert_eq!(unsafe { entelechy_play_frame(s2, 16.0, 16.0, 1.0, 0.0) }, 0);
    let mut out = EntelechyField {
        words: std::ptr::null(),
        width: 0,
        height: 0,
        depth: 0,
        count: 0,
        stride: 0,
        shape: 0,
        pixels: 0,
        schema: std::ptr::null(),
    };
    let kept_c = CString::new("kept").unwrap();
    assert_eq!(
        unsafe { entelechy_output(s2, kept_c.as_ptr(), &mut out) },
        0
    );
    assert_eq!(unsafe { *out.words } as i32, 7);
    unsafe { entelechy_close(s2) };

    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(feature = "full")]
#[test]
fn pq_capsule_verifies_sandboxes_and_reports_trust_through_c_abi() {
    let mem = std::sync::Arc::new(entelechy_session::Memory::default());
    let root = std::path::PathBuf::from("/virtual/ffi_pq/scene.esn");
    let kernel = std::path::PathBuf::from("/virtual/ffi_pq/kernels/k.ent");
    entelechy_session::Store::write(
        mem.as_ref(),
        &kernel,
        br#"kernel ffipq.k@1 {
requires { field.write; }
output result: Image;
compute { return vec4(0.2, 0.4, 0.8, 1.0); }
}
"#,
    )
    .unwrap();
    entelechy_session::Store::write(
        mem.as_ref(),
        &root,
        b"use \"kernels/k.ent\";\nnode n: ffipq.k@1 { domain = vec2(4, 4); }\noutput picture <- n.result;\n",
    )
    .unwrap();

    let built = entelechy_session::Session::build(
        "cpu",
        entelechy_session::Limits::default(),
        entelechy_session::Wait::blocking(),
    )
    .unwrap();
    let mut docs = entelechy_session::Session::open_in(mem, &root, None, built.runtime);
    let _ = docs.sync();
    let kp = entelechy_session::pq::PqKeyPair::from_seed(
        entelechy_session::pq::SuiteId::MlDsa65,
        &[0x5a; 48],
    );
    let wire = docs
        .pack_capsule(Some("FFI PQ World"), None, true, true, Vec::new(), &kp)
        .unwrap()
        .encode();
    let raw_bundle = docs.bundle_default_fonts().unwrap().encode();

    let jit = CString::new("jit").unwrap();

    // 1. Valid `.entc` opens via `entelechy_open_capsule`, reports JSON trust + IR proof,
    //    and evaluates a frame cleanly.
    let s = unsafe { entelechy_open_capsule(wire.as_ptr(), wire.len(), jit.as_ptr()) };
    assert!(!s.is_null(), "{}", unsafe {
        CStr::from_ptr(entelechy_open_error()).to_string_lossy()
    });
    let trust_ptr = unsafe { entelechy_capsule_trust_json(s) };
    assert!(!trust_ptr.is_null());
    let trust_json = unsafe { CStr::from_ptr(trust_ptr) }
        .to_str()
        .unwrap()
        .to_owned();
    assert!(
        trust_json.contains("\"suite\":\"ml-dsa-65\""),
        "{trust_json}"
    );
    assert!(
        trust_json.contains("\"standard\":\"NIST FIPS 204\""),
        "{trust_json}"
    );
    assert!(
        trust_json.contains("\"title\":\"FFI PQ World\""),
        "{trust_json}"
    );
    assert!(trust_json.contains("\"sandboxed\":true"), "{trust_json}");
    assert!(trust_json.contains("\"proof_count\":1"), "{trust_json}");
    assert!(trust_json.contains("\"packages\":[]"), "{trust_json}");
    assert!(
        trust_json.contains("ir-interval-certificate"),
        "{trust_json}"
    );
    assert_eq!(unsafe { entelechy_play_frame(s, 16.0, 16.0, 1.0, 0.0) }, 0);
    unsafe { entelechy_close(s) };

    // 2. Owned allocation path (`entelechy_open_capsule_owned`) works and frees buffer.
    let owned_buf = entelechy_alloc(wire.len());
    assert!(!owned_buf.is_null());
    unsafe { std::ptr::copy_nonoverlapping(wire.as_ptr(), owned_buf, wire.len()) };
    let s_owned = unsafe { entelechy_open_capsule_owned(owned_buf, wire.len(), jit.as_ptr()) };
    assert!(!s_owned.is_null());
    assert!(!unsafe { entelechy_capsule_trust_json(s_owned) }.is_null());
    unsafe { entelechy_close(s_owned) };

    // 3. `entelechy_open_bundle` transparently verifies `.entc` and returns NULL trust on raw bundle.
    let s_via_bundle = unsafe { entelechy_open_bundle(wire.as_ptr(), wire.len(), jit.as_ptr()) };
    assert!(!s_via_bundle.is_null());
    assert!(!unsafe { entelechy_capsule_trust_json(s_via_bundle) }.is_null());
    unsafe { entelechy_close(s_via_bundle) };

    let s_raw =
        unsafe { entelechy_open_bundle(raw_bundle.as_ptr(), raw_bundle.len(), jit.as_ptr()) };
    assert!(!s_raw.is_null());
    assert!(unsafe { entelechy_capsule_trust_json(s_raw) }.is_null());
    unsafe { entelechy_close(s_raw) };

    // 4. `entelechy_open_capsule` refuses raw unsigned bundle bytes.
    let bad_raw =
        unsafe { entelechy_open_capsule(raw_bundle.as_ptr(), raw_bundle.len(), jit.as_ptr()) };
    assert!(bad_raw.is_null());

    // 5. A 1-bit tamper in the `.entc` capsule is rejected by PQ verification.
    let mut tampered = wire.clone();
    let mid = tampered.len() / 2;
    tampered[mid] ^= 0x01;
    let bad_tamper =
        unsafe { entelechy_open_capsule(tampered.as_ptr(), tampered.len(), jit.as_ptr()) };
    assert!(bad_tamper.is_null());

    // 6. A signed capsule requesting `clipboard.read` is rejected by zero-trust sandbox.
    let mut clip_bundle = docs.bundle_default_fonts().unwrap();
    clip_bundle
        .feeds
        .push(("clip_in".into(), "clipboard".into()));
    let clip_wire = entelechy_session::capsule::Capsule::pack_and_sign(
        clip_bundle,
        "Clipboard Probe".into(),
        None,
        Vec::new(),
        Vec::new(),
        &kp,
    )
    .unwrap()
    .encode();
    let bad_clip =
        unsafe { entelechy_open_capsule(clip_wire.as_ptr(), clip_wire.len(), jit.as_ptr()) };
    assert!(bad_clip.is_null());
    let err_msg = unsafe { CStr::from_ptr(entelechy_open_error()) }
        .to_string_lossy()
        .into_owned();
    assert!(err_msg.contains("clipboard.read"), "{err_msg}");
}

#[test]
fn pq_identity_signing_keyfile_and_pack_verify_roundtrip_through_c_abi() {
    let suite = CString::new("ml-dsa-65").unwrap();
    let seed = [0x3Cu8; 48];

    // 1. Deterministic public key derivation matches PqKeyPair::from_seed.
    let expected_kp =
        entelechy_session::pq::PqKeyPair::from_seed(entelechy_session::pq::SuiteId::MlDsa65, &seed);
    let pub_ptr = unsafe { entelechy_pq_derive_pubkey(suite.as_ptr(), seed.as_ptr(), seed.len()) };
    assert!(!pub_ptr.is_null());
    let pub_json = unsafe { CStr::from_ptr(pub_ptr) }
        .to_str()
        .unwrap()
        .to_owned();
    assert!(
        pub_json.contains(&expected_kp.public.fingerprint()),
        "{pub_json}"
    );
    assert!(
        pub_json.contains(&expected_kp.public.encode_text()),
        "{pub_json}"
    );

    // 2. Keyfile export round-trips cleanly through CLI PqKeyPair::decode_keyfile.
    let kf_ptr = unsafe { entelechy_pq_export_keyfile(suite.as_ptr(), seed.as_ptr(), seed.len()) };
    assert!(!kf_ptr.is_null());
    let kf_text = unsafe { CStr::from_ptr(kf_ptr) }
        .to_str()
        .unwrap()
        .to_owned();
    let decoded_kp = entelechy_session::pq::PqKeyPair::decode_keyfile(&kf_text).unwrap();
    assert_eq!(decoded_kp.public, expected_kp.public);
    assert_eq!(decoded_kp.secret_bytes(), expected_kp.secret_bytes());
    entelechy_pq_clear_sensitive_buffers();

    // Oversized or non-standard seed lengths must be rejected instead of silently truncated.
    let seed64 = [0x5Au8; 64];
    let bad_pub =
        unsafe { entelechy_pq_derive_pubkey(suite.as_ptr(), seed64.as_ptr(), seed64.len()) };
    assert!(bad_pub.is_null());
    let seed40 = [0x5Au8; 40];
    let bad_pub2 =
        unsafe { entelechy_pq_derive_pubkey(suite.as_ptr(), seed40.as_ptr(), seed40.len()) };
    assert!(bad_pub2.is_null());
    let slh_suite = CString::new("slh-dsa-sha2-128f").unwrap();
    let seed32 = [0x5Au8; 32];
    let bad_slh =
        unsafe { entelechy_pq_derive_pubkey(slh_suite.as_ptr(), seed32.as_ptr(), seed32.len()) };
    assert!(bad_slh.is_null());
    // Exact 32-byte seed for ML-DSA-65 must match `from_seed_slice`.
    let exact32_ptr =
        unsafe { entelechy_pq_derive_pubkey(suite.as_ptr(), seed32.as_ptr(), seed32.len()) };
    assert!(!exact32_ptr.is_null());
    let exact32_json = unsafe { CStr::from_ptr(exact32_ptr) }
        .to_str()
        .unwrap()
        .to_owned();
    let expected32 = entelechy_session::pq::PqKeyPair::from_seed_slice(
        entelechy_session::pq::SuiteId::MlDsa65,
        &seed32,
    )
    .unwrap();
    assert!(exact32_json.contains(&expected32.public.encode_text()));

    // 3. Challenge signing and verification (plus tamper rejection).
    let msg = b"entelechy:pq-auth:v1|zkc_test123|login|fynn";
    let ctx = b"entelechy.auth.v1";
    let sig_ptr = unsafe {
        entelechy_pq_sign_message(
            suite.as_ptr(),
            seed.as_ptr(),
            seed.len(),
            msg.as_ptr(),
            msg.len(),
            ctx.as_ptr(),
            ctx.len(),
        )
    };
    assert!(!sig_ptr.is_null());
    let sig_json = unsafe { CStr::from_ptr(sig_ptr) }
        .to_str()
        .unwrap()
        .to_owned();
    let sig_marker = "\"signature_hex\":\"";
    let start = sig_json.find(sig_marker).unwrap() + sig_marker.len();
    let end = sig_json[start..].find('"').unwrap() + start;
    let sig_hex = CString::new(&sig_json[start..end]).unwrap();
    let pk_c = CString::new(expected_kp.public.encode_text()).unwrap();
    assert_eq!(
        unsafe {
            entelechy_pq_verify_message(
                pk_c.as_ptr(),
                msg.as_ptr(),
                msg.len(),
                ctx.as_ptr(),
                ctx.len(),
                sig_hex.as_ptr(),
            )
        },
        1
    );
    let tampered_msg = b"entelechy:pq-auth:v1|zkc_test123|login|evil";
    assert_eq!(
        unsafe {
            entelechy_pq_verify_message(
                pk_c.as_ptr(),
                tampered_msg.as_ptr(),
                tampered_msg.len(),
                ctx.as_ptr(),
                ctx.len(),
                sig_hex.as_ptr(),
            )
        },
        0
    );

    // 4. Pack a live session into a signed `.entc` capsule and statically verify it.
    let files = entelechy_files();
    let k_path = CString::new("work/kernels/k.ent").unwrap();
    let k_src = br#"kernel ffipack.k@1 {
requires { field.write; }
output result: Image;
compute { return vec4(0.25, 0.5, 0.75, 1.0); }
}
"#;
    let s_path = CString::new("work/scene.esn").unwrap();
    let s_src = b"use \"kernels/k.ent\";\nnode n: ffipack.k@1 { domain = vec2(8, 8); }\noutput picture <- n.result;\n";
    assert_eq!(
        unsafe { entelechy_files_put(files, k_path.as_ptr(), k_src.as_ptr(), k_src.len()) },
        0
    );
    assert_eq!(
        unsafe { entelechy_files_put(files, s_path.as_ptr(), s_src.as_ptr(), s_src.len()) },
        0
    );
    let jit = CString::new("jit").unwrap();
    let sess = unsafe { entelechy_open_files(files, s_path.as_ptr(), jit.as_ptr()) };
    assert!(!sess.is_null());
    unsafe { entelechy_files_free(files) };

    let title = CString::new("Live Packed World").unwrap();
    let mut cap_len: usize = 0;
    let cap_ptr = unsafe {
        entelechy_pack_capsule(
            sess,
            suite.as_ptr(),
            seed.as_ptr(),
            seed.len(),
            title.as_ptr(),
            std::ptr::null(),
            1,
            &mut cap_len,
        )
    };
    assert!(!cap_ptr.is_null());
    assert!(cap_len > 128);
    let cap_bytes = unsafe { std::slice::from_raw_parts(cap_ptr, cap_len) }.to_vec();

    // 5. Two-phase prepare -> client-side digest sign -> seal must be bit-identical
    //    to one-shot `entelechy_pack_capsule`.
    let pubkey_c = CString::new(expected_kp.public.encode_text()).unwrap();
    let mut unsigned_len: usize = 0;
    let unsigned_ptr = unsafe {
        entelechy_prepare_capsule(
            sess,
            pubkey_c.as_ptr(),
            title.as_ptr(),
            std::ptr::null(),
            1,
            &mut unsigned_len,
        )
    };
    assert!(!unsigned_ptr.is_null());
    assert!(unsigned_len > 128);
    let unsigned_bytes = unsafe { std::slice::from_raw_parts(unsigned_ptr, unsigned_len) }.to_vec();
    let meta_ptr = entelechy_prepare_capsule_meta();
    assert!(!meta_ptr.is_null());
    let meta_json = unsafe { CStr::from_ptr(meta_ptr) }
        .to_str()
        .unwrap()
        .to_owned();
    let digest_marker = "\"signing_digest\":\"";
    let d_start = meta_json.find(digest_marker).unwrap() + digest_marker.len();
    let digest_hex = &meta_json[d_start..d_start + 64];
    let digest_bytes = entelechy_session::pq::decode_hex(digest_hex).unwrap();
    assert_eq!(digest_bytes.len(), 32);

    let cap_ctx = entelechy_session::capsule::CAPSULE_SIGN_CTX;
    let sig_ptr = unsafe {
        entelechy_pq_sign_message(
            suite.as_ptr(),
            seed.as_ptr(),
            seed.len(),
            digest_bytes.as_ptr(),
            digest_bytes.len(),
            cap_ctx.as_ptr(),
            cap_ctx.len(),
        )
    };
    assert!(!sig_ptr.is_null());
    let sig_json = unsafe { CStr::from_ptr(sig_ptr) }.to_str().unwrap();
    let s_marker = "\"signature_hex\":\"";
    let s_start = sig_json.find(s_marker).unwrap() + s_marker.len();
    let s_end = sig_json[s_start..].find('"').unwrap() + s_start;
    let sig_bytes = entelechy_session::pq::decode_hex(&sig_json[s_start..s_end]).unwrap();

    let mut sealed_len: usize = 0;
    let sealed_ptr = unsafe {
        entelechy_seal_capsule(
            unsigned_bytes.as_ptr(),
            unsigned_bytes.len(),
            sig_bytes.as_ptr(),
            sig_bytes.len(),
            &mut sealed_len,
        )
    };
    assert!(!sealed_ptr.is_null());
    let sealed_bytes = unsafe { std::slice::from_raw_parts(sealed_ptr, sealed_len) }.to_vec();
    assert_eq!(sealed_bytes, cap_bytes);

    // Tampered signature or double-sealing is rejected.
    let mut bad_sig = sig_bytes.clone();
    bad_sig[0] ^= 0xff;
    let mut bad_len: usize = 0;
    assert!(
        unsafe {
            entelechy_seal_capsule(
                unsigned_bytes.as_ptr(),
                unsigned_bytes.len(),
                bad_sig.as_ptr(),
                bad_sig.len(),
                &mut bad_len,
            )
        }
        .is_null()
    );
    assert!(
        unsafe {
            entelechy_seal_capsule(
                sealed_bytes.as_ptr(),
                sealed_bytes.len(),
                sig_bytes.as_ptr(),
                sig_bytes.len(),
                &mut bad_len,
            )
        }
        .is_null()
    );
    unsafe { entelechy_close(sess) };

    let v_ptr = unsafe { entelechy_verify_capsule_json(cap_bytes.as_ptr(), cap_bytes.len()) };
    assert!(!v_ptr.is_null());
    let v_json = unsafe { CStr::from_ptr(v_ptr) }
        .to_str()
        .unwrap()
        .to_owned();
    assert!(v_json.contains("\"zero_trust_ok\":true"), "{v_json}");
    assert!(v_json.contains("\"forkable\":true"), "{v_json}");
    assert!(
        v_json.contains(&expected_kp.public.fingerprint()),
        "{v_json}"
    );
    assert!(
        v_json.contains(&expected_kp.public.encode_text()),
        "{v_json}"
    );

    let mut bad_cap = cap_bytes;
    let mid = bad_cap.len() / 2;
    bad_cap[mid] ^= 0x01;
    assert!(unsafe { entelechy_verify_capsule_json(bad_cap.as_ptr(), bad_cap.len()) }.is_null());
}

/// Multiverse Stage renders distinct parallel universe tiles through the
/// standard `entelechy_play_frame` + `entelechy_play_pixels` path, switches
/// focus on tile click, and serves live window `attention` over `entelechy_request`.
#[cfg(feature = "full")]
#[test]
fn multiverse_stage_renders_tiles_and_focuses_on_click() {
    let files = entelechy_files();
    let s_path = CString::new("work/scene.esn").unwrap();
    let s_src = br#"param hue: Float = 0.0;
kernel stage_paint@1 {
requires { field.write; }
param hue: Float = 0.0;
output result: Image;
compute {
    if hue > 0.5 {
        return vec4(0.1, 0.2, 0.95, 1.0);
    }
    return vec4(0.95, 0.2, 0.1, 1.0);
}
}
node paint: stage_paint@1 {
domain = vec2(32, 32);
hue = hue;
}
output picture <- paint.result;
"#;
    assert_eq!(
        unsafe { entelechy_files_put(files, s_path.as_ptr(), s_src.as_ptr(), s_src.len()) },
        0
    );
    let cpu = CString::new("cpu").unwrap();
    let sess = unsafe { entelechy_open_files(files, s_path.as_ptr(), cpu.as_ptr()) };
    assert!(!sess.is_null());
    unsafe { entelechy_files_free(files) };

    let req = |line: &str| -> String {
        let c = CString::new(line).unwrap();
        let ptr = unsafe { entelechy_request(sess, c.as_ptr()) };
        unsafe { CStr::from_ptr(ptr) }.to_str().unwrap().to_owned()
    };

    // Fork a blue universe alongside red `main` and mount both on the split-screen stage.
    let forked =
        req(r#"{"op":"universe","action":"fork","name":"blue","params":{"hue":1.0},"stage":true}"#);
    assert!(forked.contains("\"ok\""), "{forked}");
    let staged = req(r#"{"op":"universe","action":"stage","enabled":true}"#);
    assert!(staged.contains("\"active\":true"), "{staged}");

    // Render a 2x1 split-screen stage frame and read pixels.
    assert_eq!(
        unsafe { entelechy_play_frame(sess, 160.0, 80.0, 1.0, 0.0) },
        0
    );
    let ptr = unsafe { entelechy_play_pixels(sess, 160, 80) };
    assert!(!ptr.is_null());
    let buf = unsafe { std::slice::from_raw_parts(ptr, 160 * 80) };
    let left_px = buf[40 * 160 + 40];
    let right_px = buf[40 * 160 + 120];
    let (lr, lb) = ((left_px >> 16) & 255, left_px & 255);
    let (rr, rb) = ((right_px >> 16) & 255, right_px & 255);
    assert!(
        lr > 200 && lb < 60,
        "left tile should be red: 0x{left_px:06x}"
    );
    assert!(
        rb > 200 && rr < 60,
        "right tile should be blue: 0x{right_px:06x}"
    );

    // Clicking inside the right tile focuses `blue`.
    unsafe {
        entelechy_play_pointer(sess, 120.0, 40.0);
        entelechy_play_button(sess, 0, 1);
        entelechy_play_button(sess, 0, 0);
    }
    let status = req(r#"{"op":"universe","action":"status"}"#);
    assert!(
        status.contains("\"focused_branch\":\"blue\""),
        "clicking right tile should focus blue: {status}"
    );

    // Negative or non-finite coordinates outside the window must never saturate to (0, 0) and steal focus.
    unsafe {
        entelechy_play_pointer(sess, -10.0, -10.0);
        entelechy_play_button(sess, 0, 1);
        entelechy_play_button(sess, 0, 0);
    }
    let status_neg = req(r#"{"op":"universe","action":"status"}"#);
    assert!(
        status_neg.contains("\"focused_branch\":\"blue\""),
        "negative pointer coordinates must not focus tile 0: {status_neg}"
    );

    // Live window attention reports the live browser/FFI pointer & universe context.
    let att = req(r#"{"op":"attention","probe":true}"#);
    assert!(att.contains("\"window\":true"), "{att}");
    assert!(att.contains("\"universe\":\"blue\""), "{att}");

    unsafe { entelechy_close(sess) };
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn register_aot_table_validates_pointer_and_abi_version() {
    // Null table pointer must fail cleanly with error string set.
    assert_eq!(
        unsafe { entelechy_register_aot_table(std::ptr::null()) },
        -1
    );
    let err = unsafe { CStr::from_ptr(entelechy_open_error()) }
        .to_string_lossy()
        .into_owned();
    assert!(err.contains("null"), "unexpected error: {err}");

    // Bad ABI version must fail cleanly.
    let bad = entelechy_jit::aot::AotTable {
        abi_version: 999,
        count: 0,
        records: std::ptr::null(),
    };
    assert_eq!(
        unsafe {
            entelechy_register_aot_table(
                (&bad as *const entelechy_jit::aot::AotTable).cast::<core::ffi::c_void>(),
            )
        },
        -1
    );

    // Valid empty table succeeds with 0 registered kernels.
    let ok = entelechy_jit::aot::AotTable {
        abi_version: entelechy_jit::aot::AOT_ABI_VERSION,
        count: 0,
        records: std::ptr::null(),
    };
    assert_eq!(
        unsafe {
            entelechy_register_aot_table(
                (&ok as *const entelechy_jit::aot::AotTable).cast::<core::ffi::c_void>(),
            )
        },
        0
    );
}
