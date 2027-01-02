//! The `entelechy` command.

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{Duration, Instant};

use entelechy_kernel::Context;
use entelechy_session::{Event, Session};

/// Runs `entelechy-<tool>` with `args`: the one beside this `entelechy`, else the
/// one on `PATH`. Its exit status is `entelechy`'s.
fn beside(tool: &str, args: &[String]) -> ExitCode {
    let name = format!("entelechy-{tool}{}", std::env::consts::EXE_SUFFIX);
    let path = std::env::current_exe()
        .ok()
        .and_then(|exe| Some(exe.parent()?.join(&name)))
        .filter(|path| path.is_file())
        .unwrap_or_else(|| PathBuf::from(&name));
    match std::process::Command::new(&path).args(args).status() {
        Ok(status) => ExitCode::from(status.code().map_or(1, |code| code as u8)),
        Err(error) => {
            eprintln!(
                "error: `entelechy {tool}` runs `{name}`, beside `entelechy` or on PATH: {error}"
            );
            ExitCode::FAILURE
        }
    }
}

fn usage_error(message: &str) -> Result<(), String> {
    Err(format!("{message}\n{}", entelechy::commands::usage()))
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if let Some(command) = args
        .first()
        .and_then(|name| entelechy::commands::command(name))
    {
        if command.passes {
            return beside(command.name, &args[1..]);
        }
        if let Err(message) = command.check(&args[1..]) {
            eprintln!("error: {message}");
            return ExitCode::FAILURE;
        }
    }
    let result = match args.first().map(String::as_str) {
        Some("check") => check(&args[1..]),
        Some("run") => run(&args[1..]),
        Some("render") => render(&args[1..]),
        Some("replay") => replay(&args[1..]),
        Some("serve") => serve(&args[1..]),
        Some("lsp") => entelechy::lsp::run(&args[1..]),
        Some("mcp") => mcp_cmd(&args[1..]),
        Some("new") => new_scene(&args[1..]),
        Some("bench") => measure(&args[1..]),
        Some("graph") => graph(&args[1..]),
        Some("catalog") => catalog_cmd(&args[1..]),
        Some("inspect") => inspect_cmd(&args[1..]),
        Some("trace") => trace(&args[1..]),
        Some("keygen") => entelechy::pq_cmd::keygen(&args[1..]),
        Some("capsule") => entelechy::pq_cmd::capsule(&args[1..]),
        Some("unfold") => entelechy::pq_cmd::unfold(&args[1..]),
        Some("sign-digest") => entelechy::pq_cmd::sign_digest(&args[1..]),
        Some("verify") => entelechy::pq_cmd::verify(&args[1..]),
        Some("install") => entelechy::pq_cmd::install(&args[1..]),
        Some("attest") => entelechy::pq_cmd::attest(&args[1..]),
        Some("help") => help(&args[1..]),
        Some("version") => {
            println!(
                "entelechy = {}\nentelechy.api = {}\nentelechy.language = {}\nentelechy.ir = {}\nentelechy.package = {}",
                env!("CARGO_PKG_VERSION"),
                entelechy_kernel::ABI_VERSION,
                entelechy_language::LANGUAGE_VERSION,
                entelechy_ir::IR_VERSION,
                entelechy_session::PACKAGE_VERSION
            );
            Ok(())
        }
        Some("pack") => pack_cmd(&args[1..]),
        Some("unpack") => match &args[1..] {
            [target, dir, ..] => entelechy::package::unpack(target, Path::new(dir))
                .map(|count| eprintln!("unpacked {count} file(s) into {dir}")),
            _ => usage_error("unpack needs an .entpkg file/URI and a new directory"),
        },
        Some("package") => match &args[1..] {
            [dir, ..] => {
                entelechy::package::describe(Path::new(dir)).map(|text| println!("{text}"))
            }
            _ => usage_error("package needs a package directory or .entpkg archive"),
        },
        _ => {
            entelechy_session::banner::print_stderr(&entelechy_session::banner::BannerInfo {
                mode: "",
                version: env!("CARGO_PKG_VERSION"),
                backend: None,
                listen: None,
                stage: None,
            });
            eprintln!("{}", entelechy::commands::usage());
            return ExitCode::from(2);
        }
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("error: {message}");
            ExitCode::FAILURE
        }
    }
}

fn check(args: &[String]) -> Result<(), String> {
    let mut show_ir = false;
    let mut overrides = entelechy_session::overrides::Overrides::default();
    let mut files: Vec<&String> = Vec::new();
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--ir" => show_ir = true,
            "--input" | "--output" => {
                let binding = iter.next().ok_or_else(|| format!("{arg} needs a value"))?;
                let (name, path) = entelechy_session::overrides::parse_binding(arg, binding)?;
                let into = if arg == "--input" {
                    &mut overrides.inputs
                } else {
                    &mut overrides.outputs
                };
                into.insert(name, path);
            }
            _ => files.push(arg),
        }
    }
    if files.is_empty() {
        return Err("check needs at least one document".into());
    }
    let packages =
        entelechy_session::Disk::with_packages(entelechy_session::environment_packages());
    let mut failures = 0;
    for file in files {
        let checked =
            entelechy_session::check_document_with(&packages, Path::new(file), show_ir, &overrides);
        for (_, line) in &checked.lines {
            println!("{line}");
        }
        failures += checked.problems();
    }
    if failures > 0 {
        Err(format!("{failures} problem(s) found"))
    } else {
        Ok(())
    }
}

fn pack_cmd(args: &[String]) -> Result<(), String> {
    let mut dir: Option<PathBuf> = None;
    let mut out: Option<PathBuf> = None;
    let mut key_path: Option<PathBuf> = None;
    let mut store_in_cache = false;

    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--key" => {
                let p = iter
                    .next()
                    .ok_or_else(|| "--key needs a .pqkey file path".to_owned())?;
                key_path = Some(PathBuf::from(p));
            }
            "--out" => {
                let p = iter
                    .next()
                    .ok_or_else(|| "--out needs a .entpkg output path".to_owned())?;
                out = Some(PathBuf::from(p));
            }
            "--cache" => store_in_cache = true,
            other if other.starts_with("--") => {
                return Err(format!("unexpected argument `{other}`"));
            }
            other => {
                if dir.is_none() {
                    dir = Some(PathBuf::from(other));
                } else if out.is_none() {
                    out = Some(PathBuf::from(other));
                } else {
                    return Err(format!("unexpected extra argument `{other}`"));
                }
            }
        }
    }

    let dir = dir.ok_or_else(|| "pack needs a package directory".to_owned())?;
    let out = out.unwrap_or_else(|| {
        let name = dir
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_default();
        PathBuf::from(if name.ends_with(".entpkg") {
            name
        } else {
            format!("{name}.entpkg")
        })
    });
    let keypair = match &key_path {
        Some(path) => {
            let text =
                std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
            Some(
                entelechy_session::pq::PqKeyPair::decode_keyfile(&text)
                    .map_err(|e| format!("{}: {e}", path.display()))?,
            )
        }
        None => None,
    };

    let report =
        entelechy::package::pack_with_options(&dir, &out, keypair.as_ref(), store_in_cache)?;
    eprintln!(
        "packed {} file(s) ({} bytes) into {}",
        report.files,
        report.bytes,
        out.display()
    );
    eprintln!("pkg-hash: {}", report.trust.pkg_hash_hex());
    eprintln!("uri:      {}", report.trust.uri());
    if let (Some(suite), Some(fp)) = (report.trust.suite, &report.trust.author_fingerprint) {
        eprintln!("signed:   {fp} ({})", suite.name());
    }
    if let Some(shelf) = &report.cached_shelf {
        eprintln!("cached:   {}", shelf.display());
    }
    Ok(())
}

fn catalog_cmd(args: &[String]) -> Result<(), String> {
    use entelechy_session::catalog::{CatalogKind, CatalogQuery};
    let mut query_terms: Vec<String> = Vec::new();
    let mut package = None;
    let mut kind = None;
    let mut mode = None;
    let mut input = None;
    let mut output = None;
    let mut requires = None;
    let mut limit = Some(50usize);
    let mut scene_path: Option<PathBuf> = None;
    let mut as_json = false;

    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        let mut take = |name: &str| {
            iter.next()
                .cloned()
                .ok_or_else(|| format!("{name} needs a value"))
        };
        match arg.as_str() {
            "--package" => package = Some(take(arg)?),
            "--kind" => {
                let raw = take(arg)?;
                kind = Some(match raw.as_str() {
                    "kernel" => CatalogKind::Kernel,
                    "graph" => CatalogKind::Graph,
                    "fn" => CatalogKind::Fn,
                    _ => {
                        return Err(format!(
                            "--kind takes `kernel`, `graph`, or `fn`, not `{raw}`"
                        ));
                    }
                });
            }
            "--mode" => mode = Some(take(arg)?),
            "--input" => input = Some(take(arg)?),
            "--output" => output = Some(take(arg)?),
            "--requires" => requires = Some(take(arg)?),
            "--limit" => {
                let raw = take(arg)?;
                let n: usize = raw
                    .parse()
                    .map_err(|_| format!("--limit takes a positive integer, not `{raw}`"))?;
                if n == 0 {
                    return Err("--limit must be at least 1".into());
                }
                limit = Some(n);
            }
            "--scene" => scene_path = Some(PathBuf::from(take(arg)?)),
            "--json" => as_json = true,
            other => query_terms.push(other.to_owned()),
        }
    }

    let filter = CatalogQuery {
        query: (!query_terms.is_empty()).then(|| query_terms.join(" ")),
        package,
        kind,
        mode,
        input,
        output,
        requires,
        limit,
    };
    let store = entelechy_session::Disk::with_packages(entelechy_session::environment_packages());
    let scene_dir = scene_path.as_deref().map(|p| {
        if p.is_dir() {
            p
        } else {
            p.parent().unwrap_or(Path::new("."))
        }
    });
    let res = entelechy_session::catalog::query(&store, scene_dir, &filter);

    if as_json {
        let payload = serde_json::json!({
            "packages": res.packages.iter().map(|p| serde_json::json!({
                "name": p.name,
                "id": p.id,
                "doc": p.doc,
                "use_path": p.use_path,
                "path": p.path.display().to_string(),
                "kernels": p.kernels,
                "graphs": p.graphs,
                "functions": p.functions,
                "pkg_hash": p.pkg_hash,
                "author_fingerprint": p.author_fingerprint,
            })).collect::<Vec<_>>(),
            "total": res.total,
            "entries": res.entries.iter().map(|e| serde_json::json!({
                "kind": e.kind.as_str(),
                "id": e.id,
                "package": e.package,
                "use": e.use_stmt,
                "path": e.path.display().to_string(),
                "doc": e.doc,
                "mode": e.mode,
                "requires": e.requires,
                "inputs": e.inputs.iter().map(|p| serde_json::json!({ "name": p.name, "type": p.ty, "doc": p.doc })).collect::<Vec<_>>(),
                "params": e.params.iter().map(|p| serde_json::json!({ "name": p.name, "type": p.ty, "default": p.default, "doc": p.doc })).collect::<Vec<_>>(),
                "outputs": e.outputs.iter().map(|p| serde_json::json!({ "name": p.name, "type": p.ty, "doc": p.doc })).collect::<Vec<_>>(),
            })).collect::<Vec<_>>(),
        });
        println!("{payload}");
        return Ok(());
    }

    println!(
        "{} package(s) indexed; {} match(es) (showing {})",
        res.packages.len(),
        res.total,
        res.entries.len()
    );
    for e in &res.entries {
        let ins: Vec<String> = e
            .inputs
            .iter()
            .map(|p| format!("{}: {}", p.name, p.ty))
            .collect();
        let outs: Vec<String> = e
            .outputs
            .iter()
            .map(|p| format!("{}: {}", p.name, p.ty))
            .collect();
        let tag = e.mode.as_deref().unwrap_or(e.kind.as_str());
        let pkg = e.package.as_deref().unwrap_or("local");
        println!(
            "  [{pkg}] {} ({tag}) ({}) -> ({})",
            e.id,
            ins.join(", "),
            outs.join(", ")
        );
        if let Some(doc) = &e.doc {
            let first = doc.lines().next().unwrap_or("").trim();
            if !first.is_empty() {
                println!("      {first}");
            }
        }
    }
    Ok(())
}

struct RunOptions {
    /// The session: scene, library, inputs, params, backend, fusion,
    /// limits and allowances.
    session: entelechy_session::SessionOptions,
    saves: Vec<(String, String, PathBuf)>,
    /// The file the scene's picture goes to.
    out: Option<PathBuf>,
    watch: bool,
    /// The window's size in pixels and scale factor, for `window()`.
    window: Option<([f32; 2], f32)>,
    /// Print each executed node's time.
    profile: bool,
}

/// `render`: the scene and its session flags, and how to render.
struct RenderOptions {
    session: entelechy_session::SessionOptions,
    render: entelechy::render::Options,
    /// Node outputs written after the last frame, as `run --save`.
    saves: Vec<(String, String, PathBuf)>,
    /// Each node's time a frame, over the frames after the first.
    profile: bool,
}

/// `--save <node.port>=<file>`, or `<node>=<file>` for its `result`.
fn parse_save(binding: &str) -> Result<(String, String, PathBuf), String> {
    let (target, path) = binding
        .split_once('=')
        .ok_or_else(|| "--save needs <node.port>=<file>".to_string())?;
    let (node, port) = entelechy_graph::split_port(target)
        .map(|(node, port)| (node.0, port))
        .unwrap_or_else(|| (target.to_owned().into(), "result".to_owned()));
    let path = PathBuf::from(path);
    entelechy_formats::writable(&path).map_err(|why| format!("--save: {why}"))?;
    Ok((node.to_string(), port, path))
}

fn parse_render(args: &[String]) -> Result<RenderOptions, String> {
    let mut options = RenderOptions {
        session: entelechy_session::SessionOptions::from_environment(),
        saves: Vec::new(),
        render: entelechy::render::Options {
            frames: 0,
            rate: 60.0,
            sound_rate: 48_000,
            out: PathBuf::from("frames"),
            window: None,
        },
        profile: false,
    };
    let mut iter = args.iter().cloned();
    while let Some(arg) = iter.next() {
        if options.session.read(&arg, &mut || iter.next())? {
            continue;
        }
        let mut value = |flag: &str| iter.next().ok_or_else(|| format!("{flag} needs a value"));
        let number = |flag: &str, text: String| -> Result<f32, String> {
            text.parse::<f32>()
                .ok()
                .filter(|n| *n > 0.0)
                .ok_or_else(|| format!("{flag} needs a positive number"))
        };
        match arg.as_str() {
            "--frames" => {
                options.render.frames =
                    value("--frames")?
                        .parse::<u32>()
                        .ok()
                        .filter(|n| *n > 0)
                        .ok_or_else(|| "--frames needs a whole number of at least 1".to_string())?;
            }
            "--rate" => options.render.rate = number("--rate", value("--rate")?)?,
            "--sound-rate" => {
                options.render.sound_rate = number("--sound-rate", value("--sound-rate")?)? as u32;
            }
            "--out" => options.render.out = PathBuf::from(value("--out")?),
            "--window" => {
                options.render.window = Some(entelechy_session::parse_window(&value("--window")?)?);
            }
            "--save" => options.saves.push(parse_save(&value("--save")?)?),
            "--profile" => options.profile = true,
            other => return Err(format!("unknown flag {other}")),
        }
    }
    options.session.scene()?;
    if options.render.frames == 0 {
        return Err("render needs --frames <n>".into());
    }
    Ok(options)
}

fn render(args: &[String]) -> Result<(), String> {
    let options = parse_render(args)?;
    let mut session = options.session.open("jit")?;
    let _watch = entelechy_session::watch::watch(session.progress());
    // A file named on the command line is the person's own allowance.
    for (node, _, path) in &options.saves {
        session.pin(entelechy_graph::NodeId(node.clone().into()));
        session.allow_write_to(path)?;
    }
    let events = session.sync();
    report_events(&events);
    loaded(&session, &events)?;
    let started = Instant::now();
    let total = options.render.frames;
    // A profile waits for the device after each node; the first frame,
    // which compiles and allocates, is left out of it.
    session.set_measured(options.profile);
    let mut profile = entelechy_session::bench::Profile::default();
    let summary = entelechy::render::render(&mut session, &options.render, |index, report| {
        if (index + 1) % 60 == 0 || index + 1 == total {
            eprintln!("frame {}/{total}", index + 1);
        }
        if options.profile && index > 0 {
            profile.add(report);
        }
    })?;
    if options.profile {
        let floor = session.measurement_floor().as_secs_f64() * 1000.0;
        for line in profile.lines(floor, session.measures_the_device()) {
            eprintln!("{line}");
        }
        for line in entelechy_session::watch::preparing_lines(&session.progress().now()) {
            eprintln!("{line}");
        }
    }
    recorded(
        "rendered",
        &entelechy::render::Target::of(&options.render.out),
        &summary,
        options.render.sound_rate,
        started,
    );
    report_events(&session.sync());
    for (node, port, path) in &options.saves {
        session
            .save(&entelechy_graph::NodeId(node.clone().into()), port, path)
            .map_err(|error| format!("cannot save {node}.{port}: {error}"))?;
        eprintln!(
            "saved {node}.{port} after the last frame -> {}",
            path.display()
        );
    }
    Ok(())
}

fn parse_run(args: &[String]) -> Result<RunOptions, String> {
    let mut options = RunOptions {
        session: entelechy_session::SessionOptions::from_environment(),
        saves: Vec::new(),
        out: None,
        watch: false,
        window: None,
        profile: false,
    };
    let mut iter = args.iter().cloned();
    while let Some(arg) = iter.next() {
        if options.session.read(&arg, &mut || iter.next())? {
            continue;
        }
        let mut value = |flag: &str| iter.next().ok_or_else(|| format!("{flag} needs a value"));
        match arg.as_str() {
            "--window" => {
                options.window = Some(entelechy_session::parse_window(&value("--window")?)?)
            }
            "--out" => {
                let out = PathBuf::from(value("--out")?);
                entelechy_formats::writable(&out).map_err(|why| format!("--out: {why}"))?;
                options.out = Some(out);
            }
            "--watch" => options.watch = true,
            "--profile" => options.profile = true,
            "--save" => options.saves.push(parse_save(&value("--save")?)?),
            other => return Err(format!("unknown flag {other}")),
        }
    }
    options.session.scene()?;
    Ok(options)
}

fn run(args: &[String]) -> Result<(), String> {
    let options = parse_run(args)?;
    let mut session = options.session.open("jit")?;
    let _watch = entelechy_session::watch::watch(session.progress());
    // A profile waits for the device after each node.
    session.set_measured(options.profile);
    // A file named on the command line is the person's own allowance.
    for (node, _, path) in &options.saves {
        session.pin(entelechy_graph::NodeId(node.clone().into()));
        session.allow_write_to(path)?;
    }
    if let Some(out) = &options.out {
        session.allow_write_to(out)?;
    }
    let events = session.sync();
    report_events(&events);
    // Under `--watch`, a scene that fails to load may be fixed later.
    if !options.watch {
        loaded(&session, &events)?;
    }
    let clock = Instant::now();
    let window = options.window;
    let mut healthy = evaluate_and_export(
        &mut session,
        options.out.as_deref(),
        &options.saves,
        0.0,
        window,
        options.profile,
    );
    let _ = &clock;
    if !options.watch {
        report_events(&session.sync());
        return if healthy {
            Ok(())
        } else {
            Err("the scene did not evaluate".into())
        };
    }
    let watched = session
        .watched()
        .iter()
        .map(|path| path.display().to_string())
        .collect::<Vec<_>>()
        .join(", ");
    eprintln!("watching {watched}; edit a document and save");
    loop {
        std::thread::sleep(Duration::from_millis(200));
        let events = session.sync();
        if events.is_empty() {
            continue;
        }
        report_events(&events);
        let changed = events.iter().any(|event| {
            matches!(
                event,
                Event::Published { .. } | Event::Retired { .. } | Event::SceneLoaded
            )
        });
        if changed || !healthy {
            healthy = evaluate_and_export(
                &mut session,
                options.out.as_deref(),
                &options.saves,
                clock.elapsed().as_secs_f64(),
                window,
                options.profile,
            );
        }
    }
}

/// `entelechy new`: a directory that runs.
fn new_scene(args: &[String]) -> Result<(), String> {
    let mut kind = entelechy::scaffold::Kind::Picture;
    let mut dir: Option<PathBuf> = None;
    let mut index = 0;
    while index < args.len() {
        let arg = args[index].as_str();
        index += 1;
        match arg {
            "--kind" => {
                let name = args
                    .get(index)
                    .cloned()
                    .ok_or_else(|| "--kind needs a value".to_string())?;
                index += 1;
                kind = entelechy::scaffold::Kind::from_name(&name).ok_or_else(|| {
                    format!(
                        "`{name}` is not a kind; they are {}",
                        entelechy::scaffold::Kind::NAMES.join(", ")
                    )
                })?;
            }
            other if other.starts_with("--") => return Err(format!("unknown flag {other}")),
            other => {
                if dir.replace(PathBuf::from(other)).is_some() {
                    return Err("new takes exactly one directory".into());
                }
            }
        }
    }
    let dir = dir.ok_or_else(|| "new needs a directory".to_string())?;
    let name = dir
        .file_name()
        .map(|name| name.to_string_lossy().to_string())
        .unwrap_or_else(|| "scene".to_owned());
    let written = entelechy::scaffold::new_scene(&dir, kind, &name)?;
    for path in &written {
        println!("{}", dir.join(path).display());
    }
    let scene = dir.join("scene.esn");
    let replay = written
        .iter()
        .find(|path| path.ends_with(".replay"))
        .map(|path| dir.join(path))
        .unwrap_or_else(|| dir.join("tests"));
    // Written as `entelechy` was run, so each line runs as it is.
    let entelechy = std::env::args()
        .next()
        .filter(|me| me.contains('/'))
        .unwrap_or_else(|| "entelechy".to_owned());
    eprintln!(
        "play it:  {entelechy} player {}\nrun it:   {entelechy} run {} --window 640x400 --out frame.png\ntest it:  {entelechy} replay {}",
        scene.display(),
        scene.display(),
        replay.display()
    );
    Ok(())
}

/// `entelechy bench`: the same frames, repeated, on one backend or several.
fn measure(args: &[String]) -> Result<(), String> {
    let mut options = entelechy_session::bench::Options {
        session: entelechy_session::SessionOptions::from_environment(),
        ..entelechy_session::bench::Options::default()
    };
    let mut backends: Vec<String> = Vec::new();
    let mut iter = args.iter().cloned();
    while let Some(arg) = iter.next() {
        let mut value = |flag: &str| iter.next().ok_or_else(|| format!("{flag} needs a value"));
        match arg.as_str() {
            // Repeatable: backends run one after another.
            "--backend" => {
                backends.push(value("--backend")?);
                continue;
            }
            "--frames" => {
                options.frames = value("--frames")?
                    .parse()
                    .map_err(|_| "--frames needs a count".to_string())?;
                continue;
            }
            "--repeat" => {
                options.repeat = value("--repeat")?
                    .parse()
                    .map_err(|_| "--repeat needs a count".to_string())?;
                continue;
            }
            "--rate" => {
                options.rate = value("--rate")?
                    .parse()
                    .map_err(|_| "--rate needs frames a second".to_string())?;
                continue;
            }
            "--nodes" => {
                options.nodes = true;
                continue;
            }
            "--jit-notes" | "--compile-notes" => {
                options.jit_notes = true;
                continue;
            }
            "--json" => {
                options.json = Some(PathBuf::from(value("--json")?));
                continue;
            }
            "--compare" => {
                options.compare = Some(PathBuf::from(value("--compare")?));
                continue;
            }
            "--window" => {
                options.window = Some(entelechy_session::parse_window(&value("--window")?)?);
                continue;
            }
            _ => {}
        }
        if !options.session.read(&arg, &mut || iter.next())? {
            return Err(format!("unknown flag {arg}"));
        }
    }
    options.session.scene()?;
    // `--backend all`: every backend this build has, reference first.
    if backends.iter().any(|name| name == "all") {
        backends = ["cpu", "jit", "gpu"]
            .iter()
            .filter(|name| Session::runtime_for(name, entelechy_session::Limits::default()).is_ok())
            .map(|name| (*name).to_owned())
            .collect();
    }
    if !backends.is_empty() {
        options.backends = backends;
    }
    let before = match &options.compare {
        Some(path) => Some(entelechy_session::bench::read(path)?),
        None => None,
    };
    let measured = entelechy_session::bench::bench(&options)?;
    print!(
        "{}",
        entelechy_session::bench::table(&options, &measured, before.as_deref())
    );
    if let Some(path) = &options.json {
        std::fs::write(path, entelechy_session::bench::json(&options, &measured))
            .map_err(|e| format!("{}: {e}", path.display()))?;
        eprintln!("wrote {}", path.display());
    }
    Ok(())
}

fn graph(args: &[String]) -> Result<(), String> {
    // `run`'s session flags: the plan printed is the one `run` executes
    // with the same params and inputs.
    let mut options = entelechy_session::SessionOptions::from_environment();
    let mut window = None;
    let mut iter = args.iter().cloned();
    while let Some(arg) = iter.next() {
        if arg == "--window" {
            let value = iter.next().ok_or("--window needs <w>x<h>[@<scale>]")?;
            window = Some(entelechy_session::parse_window(&value)?);
            continue;
        }
        if !options.read(&arg, &mut || iter.next())? {
            return Err(format!("unknown flag {arg}"));
        }
    }
    options
        .scene()
        .map_err(|_| "graph needs a scene file".to_string())?;
    let mut session = options.open("cpu")?;
    // What reads the window is planned at the one `run` and `render` give.
    session.set_window(window);
    let _watch = entelechy_session::watch::watch(session.progress());
    let events = session.sync();
    for event in &events {
        if matches!(event, Event::Rejected { .. } | Event::SceneRejected(_)) {
            eprintln!("{event}");
        }
    }
    let graph = session
        .graph()
        .ok_or_else(|| "the scene did not load".to_string())?
        .clone();
    print!("{}", entelechy_scene::print(&graph));
    for node in session.file_nodes() {
        println!(
            "// files node {}: \"{}\", paths from {}, read as {}",
            node.node,
            node.dir.display(),
            node.paths,
            node.outputs
                .iter()
                .map(|(_, input)| input.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        );
    }
    for node in session.field_nodes() {
        println!(
            "// fields node {}: {} \"{}\", paths from {}, read as {}",
            node.node,
            node.ty,
            node.dir.display(),
            node.paths,
            node.outputs
                .iter()
                .map(|(_, input)| input.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        );
    }
    for font in session.fonts() {
        println!(
            "// font node {}: \"{}\", codes from {}, read as {}",
            font.node,
            font.path.display(),
            font.codes,
            font.outputs
                .iter()
                .map(|(_, input)| input.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        );
    }
    let kernels: Vec<String> = session
        .runtime()
        .kernels()
        .map(|version| format!("{} {}", version.id(), version.generation()))
        .collect();
    println!("\n// published: {}", kernels.join(", "));
    match session.plan() {
        Ok(plan) => {
            println!("// plan: {} group(s)", plan.len());
            // The nodes holding state, in the order they advance.
            let stateful: Vec<String> = plan
                .iter()
                .flat_map(|entry| std::iter::once(&entry.node).chain(&entry.absorbed))
                .filter(|node| graph.reads(node).is_some_and(|reads| reads.holds_state))
                .map(ToString::to_string)
                .collect();
            if !stateful.is_empty() {
                println!(
                    "// state, in the order it advances: {}",
                    stateful.join(" -> ")
                );
            }
            for entry in &plan {
                let absorbed = if entry.absorbed.is_empty() {
                    String::new()
                } else {
                    format!(
                        " + {}",
                        entry
                            .absorbed
                            .iter()
                            .map(ToString::to_string)
                            .collect::<Vec<_>>()
                            .join(" + ")
                    )
                };
                let domain = entry.domain.map(|d| format!(" {d}")).unwrap_or_default();
                let counted = if entry.counted.is_empty() {
                    String::new()
                } else {
                    format!(
                        "; counts {}",
                        entry
                            .counted
                            .iter()
                            .map(ToString::to_string)
                            .collect::<Vec<_>>()
                            .join(", ")
                    )
                };
                println!(
                    "//   {}{absorbed}: {}{domain}{counted}",
                    entry.node, entry.kernel
                );
                // What only this group reads and runs apart from it, and why.
                for (producer, why) in &entry.apart {
                    println!("//     {producer} runs apart: {why}");
                }
                // What each node of the group holding state reads of
                // state: what this evaluation made, or what the last
                // committed. A node holding none reads what is newest, as
                // a picture of it does.
                for node in std::iter::once(&entry.node).chain(&entry.absorbed) {
                    let Some(reads) = graph.reads(node).filter(|reads| reads.holds_state) else {
                        continue;
                    };
                    let names = |nodes: &[entelechy_graph::NodeId]| {
                        nodes
                            .iter()
                            .map(ToString::to_string)
                            .collect::<Vec<_>>()
                            .join(", ")
                    };
                    let mut said = vec!["holds state".to_owned()];
                    if !reads.new_state.is_empty() {
                        said.push(format!(
                            "reads the new state of {}",
                            names(&reads.new_state)
                        ));
                    }
                    if !reads.committed.is_empty() {
                        said.push(format!(
                            "reads the last committed {}",
                            names(&reads.committed)
                        ));
                    }
                    println!("//     {node}: {}", said.join("; "));
                }
            }
            Ok(())
        }
        Err(error) => Err(format!("cannot plan: {error}")),
    }
}

fn mcp_cmd(args: &[String]) -> Result<(), String> {
    let mut options = entelechy_session::SessionOptions::from_environment();
    let mut attach = None;
    let mut window = None;
    let mut all_tools = false;
    let mut iter = args.iter().cloned();
    while let Some(arg) = iter.next() {
        if options.read(&arg, &mut || iter.next())? {
            continue;
        }
        let mut value = |flag: &str| iter.next().ok_or_else(|| format!("{flag} needs a value"));
        match arg.as_str() {
            "--attach" => attach = Some(value("--attach")?),
            "--window" => window = Some(entelechy_session::parse_window(&value("--window")?)?),
            "--all-tools" => all_tools = true,
            other => return Err(format!("unknown flag {other}")),
        }
    }
    entelechy::mcp::run(entelechy::mcp::Config {
        options,
        window,
        attach,
        all_tools,
    })
}

fn serve(args: &[String]) -> Result<(), String> {
    let mut options = entelechy_session::SessionOptions::from_environment();
    let mut listen = None;
    let mut window = None;
    let mut origins = Vec::new();
    let mut iter = args.iter().cloned();
    while let Some(arg) = iter.next() {
        if options.read(&arg, &mut || iter.next())? {
            continue;
        }
        let mut value = |flag: &str| iter.next().ok_or_else(|| format!("{flag} needs a value"));
        match arg.as_str() {
            "--window" => window = Some(entelechy_session::parse_window(&value("--window")?)?),
            "--listen" => listen = Some(value("--listen")?),
            "--allow-origin" => origins.push(value("--allow-origin")?),
            other => return Err(format!("unknown flag {other}")),
        }
    }
    // Allowances come from whoever started the server, never from a
    // client. When the target is a `.entc` capsule (`local`, `ent://`, or
    // `http(s)://`), verify and mount it under zero-trust bounds (auto-forking
    // signed sources into an in-memory CoW overlay when forkable).
    let capsule_target = options
        .scene
        .as_ref()
        .map(|p| p.to_string_lossy().into_owned())
        .filter(|s| entelechy_session::capsule::transport::WorldUri::is_capsule_target(s));
    let mut session = if let Some(target) = capsule_target {
        let opened = entelechy_session::capsule::open_capsule_target(
            &target,
            &options,
            "jit",
            entelechy_session::capsule::CapsuleForkMode::Auto,
        )?;
        for warning in &opened.warnings {
            eprintln!("warning: {warning}");
        }
        opened.session
    } else {
        let mut session = options.open("jit")?;
        // Reads are held to the scene's documents' directories and the
        // allowances.
        session.restrict_reads()?;
        report_events(&session.sync());
        session
    };
    let _watch = entelechy_session::watch::watch(session.progress());
    // What only shows is shown from the processor while the device's
    // compiler builds it.
    session.show_while_building(true);
    session.set_window(window);
    session.set_background(true);
    if session.runtime().has_device() {
        session.set_clocked(true);
    }
    let (sink, requests) = std::sync::mpsc::channel();
    let interactive_banner = entelechy_session::banner::should_print();
    let mut listen_bound = None;
    if let Some(address) = &listen {
        let origins = entelechy_protocol::websocket::Origins::with(origins);
        let bound = entelechy_protocol::listen(address, sink.clone(), origins)
            .map_err(|e| e.to_string())?;
        if !interactive_banner {
            eprintln!("listening on {bound}");
        }
        listen_bound = Some(bound.to_string());
    }
    if interactive_banner {
        let stage_name = entelechy_session::banner::stage_label(session.root());
        entelechy_session::banner::print_stderr(&entelechy_session::banner::BannerInfo {
            mode: "serve",
            version: env!("CARGO_PKG_VERSION"),
            backend: Some(session.runtime().backend_name()),
            listen: Some(listen_bound.as_deref().unwrap_or("stdin/stdout")),
            stage: Some(&stage_name),
        });
    }
    if entelechy_protocol::stdin_into(sink).is_err() {
        // Without a reader thread, requests are answered in turn here.
        for incoming in entelechy_protocol::stdin_lines() {
            if entelechy_protocol::answer(&mut session, incoming) {
                break;
            }
        }
        return Ok(());
    }
    // A `compose` or `publish` is answered once its change stands; other
    // requests are answered meanwhile. With every input closed, what is
    // owed is still answered before the process ends.
    let mut answers = entelechy_protocol::Answers::new();
    let mut open = true;
    loop {
        let incoming = if !open {
            if !answers.waiting() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
            None
        } else if answers.waiting() {
            match requests.recv_timeout(std::time::Duration::from_millis(1)) {
                Ok(incoming) => Some(incoming),
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => None,
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                    open = false;
                    None
                }
            }
        } else {
            match requests.recv() {
                Ok(incoming) => Some(incoming),
                Err(_) => break,
            }
        };
        if let Some(incoming) = incoming
            && answers.answer(&mut session, incoming)
        {
            break;
        }
        if answers.poll(&mut session) {
            break;
        }
    }
    Ok(())
}

/// Says what a recording wrote, and where.
fn recorded(
    what: &str,
    target: &entelechy::render::Target,
    summary: &entelechy::render::Summary,
    sound_rate: u32,
    started: Instant,
) {
    if let (entelechy::render::Target::Directory(dir), Some((width, height))) =
        (target, summary.size)
    {
        eprintln!(
            "{what} {} picture(s) of {width}x{height} to {}/0000.png ... in {:?}",
            summary.pictures,
            dir.display(),
            started.elapsed()
        );
    }
    if summary.channels > 0 {
        eprintln!(
            "{what} {:.2} s of sound ({} channel(s) at {sound_rate} Hz) to {}",
            summary.sound_frames as f64 / f64::from(sound_rate),
            summary.channels,
            target.sound_path().display()
        );
    }
}

fn replay(args: &[String]) -> Result<(), String> {
    let mut backend = "jit".to_string();
    let mut limits = entelechy_session::Limits::default();
    let mut apart = false;
    let mut watch = false;
    let mut fusion = true;
    let mut files = Vec::new();
    let mut out: Option<PathBuf> = None;
    let mut save_dir: Option<PathBuf> = None;
    let mut saves: Vec<(String, String, PathBuf)> = Vec::new();
    let mut sound_rate = 48_000u32;
    let mut profile = false;
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--out" => {
                out = Some(PathBuf::from(
                    iter.next()
                        .ok_or_else(|| "--out needs a value".to_string())?,
                ));
            }
            "--save-dir" => {
                save_dir = Some(PathBuf::from(
                    iter.next()
                        .ok_or_else(|| "--save-dir needs a value".to_string())?,
                ));
            }
            "--save" => {
                let binding = iter
                    .next()
                    .ok_or_else(|| "--save needs a value".to_string())?;
                saves.push(parse_save(binding)?);
            }
            "--sound-rate" => {
                sound_rate = iter
                    .next()
                    .and_then(|text| text.parse::<u32>().ok())
                    .filter(|n| *n > 0)
                    .ok_or_else(|| "--sound-rate needs a positive whole number".to_string())?;
            }
            "--backend" => {
                backend = iter
                    .next()
                    .cloned()
                    .ok_or_else(|| "--backend needs a value".to_string())?;
            }
            "--round-apart" => apart = true,
            "--profile" => profile = true,
            "--no-fusion" => fusion = false,
            "--watch" => watch = true,
            flag if entelechy_session::Limits::takes(flag) => {
                let text = iter.next().ok_or_else(|| format!("{flag} needs a value"))?;
                limits.read(flag, text)?;
            }
            other if other.starts_with("--") => return Err(format!("unknown flag {other}")),
            other => files.push(PathBuf::from(other)),
        }
    }
    if files.is_empty() {
        return Err("replay needs at least one .replay file".into());
    }
    if out.is_some() && (files.len() > 1 || apart) {
        return Err("--out records one run of one replay".into());
    }
    if save_dir.is_some() && (out.is_some() || apart || profile) {
        return Err(
            "--save-dir writes `save` steps from a plain or --watch run, without --out, --round-apart or --profile"
                .into(),
        );
    }
    if !saves.is_empty() && (files.len() > 1 || apart || watch || profile) {
        return Err("--save records one run of one replay".into());
    }
    if watch && (out.is_some() || apart) {
        return Err("--watch plays the replays plainly, each as its documents change".into());
    }
    if profile && (out.is_some() || apart || watch) {
        return Err("--profile times one plain run of each replay".into());
    }
    if let Some(dir) = &save_dir {
        std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    }
    // Their documents, each parsed once while its file is unchanged.
    let store = std::sync::Arc::new(entelechy_session::Disk::with_packages(
        entelechy_session::environment_packages(),
    ));
    // Many replays in one run share their backends, each Kernel prepared
    // once. Open lazily on first verdict-cache miss so unchanged replay
    // suites skip backend/GPU startup completely.
    let use_resident = out.is_none() && saves.is_empty();
    let plain_verdict_mode =
        !apart && !profile && !watch && out.is_none() && saves.is_empty() && save_dir.is_none();
    let mut resident: Option<entelechy::replay::Resident> = None;
    fn ensure_resident<'a>(
        slot: &'a mut Option<entelechy::replay::Resident>,
        backend: &str,
        limits: entelechy_session::Limits,
        store: &std::sync::Arc<entelechy_session::Disk>,
        fusion: bool,
    ) -> Result<&'a mut entelechy::replay::Resident, String> {
        if slot.is_none() {
            *slot = Some(entelechy::replay::Resident::new(
                entelechy_session::Warm::open(backend, limits)?,
                std::sync::Arc::clone(store) as std::sync::Arc<dyn entelechy_session::Store>,
                fusion,
            ));
        }
        Ok(slot.as_mut().expect("resident initialized"))
    }
    let mut failed = 0;
    let mut played: Vec<PlayedReplay> = Vec::new();
    for file in &files {
        let text = std::fs::read_to_string(file).map_err(|e| format!("{}: {e}", file.display()))?;
        let base = file.parent().unwrap_or_else(|| Path::new("."));
        let replay = entelechy::replay::parse(&text, base)
            .map_err(|error| format!("{}: {error}", file.display()))?;
        let store = std::sync::Arc::clone(&store);
        if apart && replay.alike {
            println!(
                "{}: left out rounded apart: it holds two forms alike",
                file.display()
            );
            continue;
        }
        let verdict_digest = if plain_verdict_mode {
            entelechy::replay::verdict_key(
                store.as_ref(),
                &text,
                &replay,
                &backend,
                fusion,
                limits,
                sound_rate,
            )
        } else {
            None
        };
        if let Some(digest) = verdict_digest
            && let Some(cached) = entelechy_session::ir_cache::replay_verdict_get(&digest)
        {
            let outcome = entelechy::replay::Outcome {
                frames: cached.frames,
                checks: cached.checks,
                ..entelechy::replay::Outcome::default()
            };
            let _ = said_outcome(file, Ok(outcome));
            continue;
        }
        let ran = if apart && use_resident {
            let res = ensure_resident(&mut resident, &backend, limits, &store, fusion)?;
            rounded_apart(&replay, res)
        } else if profile {
            // Every frame evaluates the scene's outputs, each node timed
            // alone after the first frame, which compiles and allocates.
            let runtime = Session::runtime_for(&backend, limits)?;
            let mut timed = entelechy_session::bench::Profile::default();
            let mut clock = (0.0, false);
            let mut first = true;
            let mut progress = None;
            let mut each = |session: &mut Session, report: &entelechy_graph::Report| {
                progress.get_or_insert_with(|| session.progress());
                if first {
                    first = false;
                    session.set_measured(true);
                } else {
                    timed.add(report);
                    clock = (
                        session.measurement_floor().as_secs_f64() * 1000.0,
                        session.measures_the_device(),
                    );
                }
                Ok(())
            };
            let ran = entelechy::replay::run_each(&replay, store, runtime, fusion, Some(&mut each));
            for line in timed.lines(clock.0, clock.1) {
                println!("{line}");
            }
            if let Some(progress) = progress {
                for line in entelechy_session::watch::preparing_lines(&progress.now()) {
                    println!("{line}");
                }
            }
            ran
        } else if let Some(out) = &out {
            let runtime = Session::runtime_for(&backend, limits)?;
            let target = entelechy::render::Target::of(out);
            let save_dir = match &target {
                entelechy::render::Target::Directory(dir) => Some(dir.as_path()),
                entelechy::render::Target::Sound(_) => None,
            };
            let mut recorder = entelechy::render::Recorder::new(target.clone(), sound_rate)?;
            let started = Instant::now();
            let mut each = |session: &mut Session, report: &entelechy_graph::Report| {
                recorder.frame(session, report)
            };
            let ran = entelechy::replay::run_with(
                &replay,
                store,
                runtime,
                fusion,
                save_dir,
                &saves,
                Some(&mut each),
            );
            let summary = recorder.finish()?;
            recorded("recorded", &target, &summary, sound_rate, started);
            ran
        } else if !saves.is_empty() {
            let runtime = Session::runtime_for(&backend, limits)?;
            entelechy::replay::run_with(
                &replay,
                store,
                runtime,
                fusion,
                save_dir.as_deref(),
                &saves,
                None,
            )
        } else if use_resident {
            let res = ensure_resident(&mut resident, &backend, limits, &store, fusion)?;
            res.play_saving(
                Some(&file.display().to_string()),
                &replay,
                None,
                save_dir.as_deref(),
            )
        } else {
            let runtime = Session::runtime_for(&backend, limits)?;
            entelechy::replay::run_fused(&replay, store, runtime, fusion)
        };
        if let (Some(digest), Ok(outcome)) = (verdict_digest, &ran)
            && outcome.failures.is_empty()
            && outcome.refused.is_empty()
            && outcome.shown.is_empty()
            && outcome.saved.is_empty()
        {
            entelechy_session::ir_cache::replay_verdict_put(
                digest,
                entelechy_session::ir_cache::ReplayVerdict {
                    frames: outcome.frames,
                    checks: outcome.checks,
                },
            );
        }
        let (touched, touched_inputs) = ran
            .as_ref()
            .map(|outcome| (outcome.touched.clone(), outcome.touched_inputs.clone()))
            .unwrap_or_default();
        let passed = said_outcome(file, ran);
        if !passed {
            failed += 1;
        }
        played.push(PlayedReplay {
            file: file.clone(),
            replay,
            touched,
            touched_inputs,
            failed: !passed,
        });
    }
    if watch {
        let res = match resident {
            Some(r) => r,
            None => entelechy::replay::Resident::new(
                entelechy_session::Warm::open(&backend, limits)?,
                std::sync::Arc::clone(&store) as std::sync::Arc<dyn entelechy_session::Store>,
                fusion,
            ),
        };
        return watch_replays(res, played, save_dir.as_deref());
    }
    if failed > 0 {
        Err(format!("{failed} replay(s) failed"))
    } else {
        Ok(())
    }
}

/// One replay tracked across `--watch` iterations.
struct PlayedReplay {
    file: PathBuf,
    replay: entelechy::replay::Replay,
    touched: std::collections::BTreeSet<String>,
    touched_inputs: std::collections::BTreeSet<String>,
    failed: bool,
}

/// Says how a replay went; whether it passed.
fn said_outcome(file: &Path, ran: Result<entelechy::replay::Outcome, String>) -> bool {
    match ran {
        Ok(outcome) if outcome.failures.is_empty() => {
            println!(
                "{}: ok ({} frames, {} checks)",
                file.display(),
                outcome.frames,
                outcome.checks
            );
            for line in outcome.lines() {
                println!("  {line}");
            }
            true
        }
        Ok(outcome) => {
            println!(
                "{}: {} of {} checks failed",
                file.display(),
                outcome.failures.len(),
                outcome.checks
            );
            for line in outcome.lines() {
                println!("  {line}");
            }
            false
        }
        Err(error) => {
            println!("{}: {error}", file.display());
            false
        }
    }
}

/// `entelechy replay --watch`: the replays played again as their documents,
/// inputs and files change, each scene's on its kept session. A change
/// plays only the replays it reaches (a node they touched runs a Kernel
/// published again, or reads an input read again; the graph rebuilt
/// otherwise, or the replay's own file changed: all of the scene's), the
/// ones that failed last first, each said as it ends. With `--save-dir`,
/// `save` steps re-write into `save_dir` on every affected edit.
fn watch_replays(
    mut resident: entelechy::replay::Resident,
    mut played: Vec<PlayedReplay>,
    save_dir: Option<&Path>,
) -> Result<(), String> {
    let stamp = |path: &Path| std::fs::metadata(path).and_then(|m| m.modified()).ok();
    // Remember every watched file even if a broken edit temporarily evicts a
    // session, so fixing the edit still wakes the watcher and re-opens it.
    let mut known: std::collections::BTreeSet<PathBuf> = std::collections::BTreeSet::new();
    let collect_watched =
        |resident: &entelechy::replay::Resident,
         played: &[PlayedReplay],
         known: &mut std::collections::BTreeSet<PathBuf>| {
            known.extend(resident.watched());
            for entry in played {
                known.insert(entry.file.clone());
                known.insert(entry.replay.scene.clone());
            }
            known
                .iter()
                .map(|path| (path.clone(), stamp(path)))
                .collect::<Vec<_>>()
        };
    let mut seen = collect_watched(&resident, &played, &mut known);
    eprintln!(
        "watching {} file(s) of {} replay(s); edit and save",
        seen.len(),
        played.len()
    );
    loop {
        std::thread::sleep(Duration::from_millis(200));
        let now = collect_watched(&resident, &played, &mut known);
        if now == seen {
            continue;
        }
        let started = Instant::now();
        let changed_files: Vec<PathBuf> = now
            .iter()
            .filter(|entry| !seen.contains(entry))
            .map(|(path, _)| path.clone())
            .collect();
        let changes = resident.changed();
        for change in changes.values() {
            for said in &change.said {
                println!("{said}");
            }
        }
        let non_replay_changed = changed_files
            .iter()
            .any(|path| !played.iter().any(|entry| &entry.file == path));
        // A replay's own file, changed: read again, and played.
        let mut again: Vec<usize> = Vec::new();
        for (index, entry) in played.iter_mut().enumerate() {
            if changed_files.contains(&entry.file) {
                match std::fs::read_to_string(&entry.file).and_then(|text| {
                    entelechy::replay::parse(
                        &text,
                        entry.file.parent().unwrap_or_else(|| Path::new(".")),
                    )
                    .map_err(|error| std::io::Error::other(error.to_string()))
                }) {
                    Ok(parsed) => entry.replay = parsed,
                    Err(error) => eprintln!("{}: {error}", entry.file.display()),
                }
                again.push(index);
            } else if resident.affects(&changes, &entry.replay.scene, &entry.touched)
                || resident.affects_inputs(&changes, &entry.replay.scene, &entry.touched_inputs)
                || (non_replay_changed && !changes.contains_key(&entry.replay.scene))
            {
                again.push(index);
            }
        }
        // The ones that failed last, first.
        again.sort_by_key(|&index| !played[index].failed);
        if let Some(dir) = save_dir {
            let _ = std::fs::create_dir_all(dir);
        }
        let mut failed = 0;
        for &index in &again {
            let entry = &played[index];
            let ran = resident.play_saving(
                Some(&entry.file.display().to_string()),
                &entry.replay,
                None,
                save_dir,
            );
            let (touched, touched_inputs) = ran
                .as_ref()
                .map(|outcome| (outcome.touched.clone(), outcome.touched_inputs.clone()))
                .unwrap_or_default();
            let passed = said_outcome(&entry.file, ran);
            if !passed {
                failed += 1;
            }
            played[index].touched = touched;
            played[index].touched_inputs = touched_inputs;
            played[index].failed = !passed;
        }
        eprintln!(
            "{} of {} replay(s) reached by the change, {failed} failed, in {:.1} s",
            again.len(),
            played.len(),
            started.elapsed().as_secs_f64()
        );
        seen = collect_watched(&resident, &played, &mut known);
    }
}

fn help(args: &[String]) -> Result<(), String> {
    let json = args.iter().any(|arg| arg == "--json");
    let Some(name) = args.iter().find(|arg| *arg != "--json") else {
        if json {
            println!(
                "{}",
                serde_json::json!({
                    "reference": entelechy::help::full(),
                    "versions": entelechy_protocol::versions(),
                })
            );
        } else {
            print!("{}", entelechy::help::full());
        }
        return Ok(());
    };
    match entelechy::help::answer(name) {
        Ok(answer) if json => {
            println!("{answer}");
            Ok(())
        }
        Ok(answer) => {
            print!("{}", entelechy::help::text(&answer));
            Ok(())
        }
        Err(refusal) => {
            if json {
                println!("{refusal}");
            }
            Err(refusal["message"]
                .as_str()
                .unwrap_or("nothing named so")
                .to_owned())
        }
    }
}

/// `entelechy trace`: one element of a node, every binding printed.
fn trace(args: &[String]) -> Result<(), String> {
    let mut rest = Vec::new();
    let mut node = None;
    let mut at: Option<[u32; 3]> = None;
    let mut time = 0.0f64;
    let mut iter = args.iter().peekable();
    let number = |text: &str, flag: &str| -> Result<u32, String> {
        text.parse::<u32>()
            .map_err(|_| format!("{flag} takes whole numbers, not `{text}`"))
    };
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--node" => node = iter.next().cloned(),
            "--element" => {
                let text = iter.next().ok_or("--element needs a value")?;
                at = Some([number(text, "--element")?, 0, 0]);
            }
            "--at" => {
                let x = iter.next().ok_or("--at needs <x> <y> [<z>]")?;
                let y = iter.next().ok_or("--at needs <x> <y> [<z>]")?;
                let z = match iter.peek() {
                    Some(next) if !next.starts_with("--") && next.parse::<u32>().is_ok() => {
                        number(iter.next().expect("peeked"), "--at")?
                    }
                    _ => 0,
                };
                at = Some([number(x, "--at")?, number(y, "--at")?, z]);
            }
            "--time" => {
                let text = iter.next().ok_or("--time needs a value")?;
                time = text
                    .parse()
                    .map_err(|_| format!("--time takes seconds, not `{text}`"))?;
            }
            _ => rest.push(arg.clone()),
        }
    }
    let node = node.ok_or("trace needs --node <name>")?;
    let at = at.ok_or("trace needs --element <i> or --at <x> <y> [<z>]")?;
    let options = parse_run(&rest)?;
    let mut session = options.session.open("jit")?;
    let _watch = entelechy_session::watch::watch(session.progress());
    let events = session.sync();
    report_events(&events);
    loaded(&session, &events)?;
    let (size, scale) = options.window.unwrap_or(([0.0, 0.0], 1.0));
    let context = Context {
        time,
        window: size,
        scale,
        ..Context::default()
    };
    let id = entelechy_graph::NodeId(node.clone().into());
    let entelechy_session::Traced {
        trace: traced,
        module,
        kernel,
        place: written_at,
    } = session.trace(&id, at, &context)?;
    let module = &module;
    let scan = module.manifest.mode == entelechy_ir::Mode::Scan;
    let place = if scan {
        format!("step {}", traced.at[0])
    } else if traced.at[2] > 0 {
        format!(
            "element ({}, {}, {})",
            traced.at[0], traced.at[1], traced.at[2]
        )
    } else {
        format!("element ({}, {})", traced.at[0], traced.at[1])
    };
    println!("{node} ({kernel}), {place}, as the evaluation at time {time} runs it");
    for value in &traced.bindings {
        let shown = if value.ran {
            entelechy_protocol::words_text(module, value.ty, &value.words)
        } else {
            "- (not run)".to_owned()
        };
        println!(
            "  {}: {} = {shown}",
            value.name,
            entelechy_protocol::type_name(module, value.ty)
        );
    }
    let show = |value: &entelechy_session::TraceValue, indent: &str, arrow: &str| {
        let shown = if value.ran {
            entelechy_protocol::words_text(module, value.ty, &value.words)
        } else {
            "- (not run)".to_owned()
        };
        println!(
            "{indent}{arrow}{}: {} = {shown}",
            value.name,
            entelechy_protocol::type_name(module, value.ty)
        );
    };
    for (number, call) in traced.calls.iter().enumerate() {
        println!("  call {} #{}", call.function, number + 1);
        for value in &call.bindings {
            show(value, "    ", "");
        }
        for value in &call.results {
            show(value, "    ", "-> ");
        }
    }
    if traced.calls_truncated {
        println!(
            "  ... more calls than the {} recorded",
            entelechy_session::CALL_RECORDS
        );
    }
    for value in &traced.results {
        show(value, "  ", "-> ");
    }
    if let Some(fault) = &traced.fault {
        println!("  failed: {}", fault.message);
        if let Some(place) = &written_at {
            println!("  at {place}");
        }
        if let Some(function) = &fault.function {
            println!("  in `{function}`, as it failed");
            for value in &fault.bindings {
                show(value, "    ", "");
            }
        }
    }
    Ok(())
}

fn report_events(events: &[Event]) {
    if !events.is_empty() {
        entelechy_session::watch::clear();
    }
    for event in events {
        eprintln!("{event}");
    }
}

/// Whether the scene loaded; the error names why it did not.
fn loaded(session: &Session, events: &[Event]) -> Result<(), String> {
    if session.graph().is_some() {
        return Ok(());
    }
    let why: Vec<String> = events
        .iter()
        .filter_map(|event| match event {
            Event::SceneRejected(error) => Some(error.to_string()),
            _ => None,
        })
        .collect();
    Err(if why.is_empty() {
        "the scene did not load".into()
    } else {
        format!("the scene did not load: {}", why.join("; "))
    })
}

fn evaluate_and_export(
    session: &mut Session,
    out: Option<&Path>,
    saves: &[(String, String, PathBuf)],
    time: f64,
    window: Option<([f32; 2], f32)>,
    profile: bool,
) -> bool {
    let started = Instant::now();
    let (size, scale) = window.unwrap_or(([0.0, 0.0], 1.0));
    let context = Context {
        time,
        window: size,
        scale,
        ..Context::default()
    };
    match session.evaluate(&context) {
        Ok(report) => {
            // Wait for the device so the time below is the work.
            session.runtime().settle_device();
            let executed = report
                .executed
                .iter()
                .map(
                    |node| match report.fused.iter().find(|(consumer, _)| consumer == node) {
                        Some((_, absorbed)) => format!(
                            "{node}+{}",
                            absorbed
                                .iter()
                                .map(ToString::to_string)
                                .collect::<Vec<_>>()
                                .join("+")
                        ),
                        None => node.to_string(),
                    },
                )
                .collect::<Vec<_>>()
                .join(", ");
            if profile {
                // A profile of the first frame includes compilation and
                // allocation; `bench --nodes` measures a running scene.
                // The measurement floor
                // (`entelechy_kernel::Backend::measurement_floor`) comes off
                // every line.
                let floor = session.measurement_floor().as_secs_f64() * 1000.0;
                // Each node's placement, the reason when off the main
                // backend, and its Host/device traffic.
                for ((node, took), placed) in report.timings.iter().zip(&report.placements) {
                    let name = node.to_string();
                    let ms = (took.as_secs_f64() * 1000.0 - floor).max(0.0);
                    let time = entelechy_session::bench::NodeTime {
                        node: name.clone(),
                        ms,
                        call: ms,
                        backend: placed.backend.to_owned(),
                        routed: placed.routed.as_deref().map(str::to_owned),
                        uploaded: placed.uploaded,
                        downloaded: placed.downloaded,
                        read_bytes: placed.read_bytes,
                        written_bytes: placed.written_bytes,
                        elements: placed.elements,
                        held_on_device: placed.held_on_device,
                    };
                    eprintln!("  {name:<28} {ms:>9.3} ms  {}", time.placement_text());
                }
                let sum: f64 = report
                    .timings
                    .iter()
                    .map(|(_, took)| (took.as_secs_f64() * 1000.0 - floor).max(0.0))
                    .sum();
                let kind = if session.measures_the_device() {
                    "what the device's own clock said"
                } else {
                    "the call and the wait after it"
                };
                eprintln!(
                    "  {:<28} {sum:>9.3} ms  ({kind}; the first frame, which compiles and allocates, and a node runs alone under a profile — `bench --nodes` measures a scene already running)",
                    "(sum)"
                );
                for line in entelechy_session::watch::preparing_lines(&session.progress().now()) {
                    eprintln!("{line}");
                }
            }
            for (node, port, path) in saves {
                match session.save(&entelechy_graph::NodeId(node.clone().into()), port, path) {
                    Ok(()) => eprintln!("saved {node}.{port} -> {}", path.display()),
                    Err(error) => {
                        eprintln!("error: cannot save {node}.{port}: {error}");
                        return false;
                    }
                }
            }
            for (node, port, kernel) in &report.migrated {
                eprintln!("state of `{node}.{port}` carried into its new layout by {kernel}");
            }
            for (node, port, reason) in &report.reset {
                eprintln!("state of `{node}.{port}` restarted from its initial value: {reason}");
            }
            for refused in &report.refused {
                eprintln!("{refused}");
            }
            let names = |nodes: &[entelechy_graph::NodeId]| {
                nodes
                    .iter()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .join(", ")
            };
            if !report.landed.is_empty() {
                eprintln!("landed from off the frame: [{}]", names(&report.landed));
            }
            if !report.pending.is_empty() {
                eprintln!("still running off the frame: [{}]", names(&report.pending));
            }
            // The picture goes to `--out`; other outputs to `--save`.
            let evaluated = format!(
                "evaluated in {:?}: executed [{executed}], reused {}",
                started.elapsed(),
                report.reused.len()
            );
            let picture = session.picture_of(&report);
            let (Some(picture), Some(out)) = (picture, out) else {
                let why = match (picture, out) {
                    (None, Some(out)) => {
                        format!(
                            "; no output is a picture, so nothing went to {}",
                            out.display()
                        )
                    }
                    (Some(_), None) if saves.is_empty() => {
                        "; nothing written: name a file with `--out <file.png>`".to_owned()
                    }
                    _ => String::new(),
                };
                eprintln!("{evaluated}{why}");
                return true;
            };
            match session.export(picture, out) {
                Ok(()) => {
                    eprintln!("{evaluated} -> {}", out.display());
                    true
                }
                Err(error) => {
                    eprintln!("error: {error}");
                    false
                }
            }
        }
        Err(error) => {
            // Prefix the failing node's source location.
            let at = error
                .node()
                .and_then(|node| session.graph()?.node(node)?.at.clone())
                .map(|at| format!("{at}: "))
                .unwrap_or_default();
            let told = session.told(&error);
            eprintln!("{at}evaluation failed: {told}; last output is kept");
            // Where in the Kernel an element failed, traced again.
            if let Some(place) = session.failure_place(&error, &context) {
                eprintln!("  the failing operation is written at {place}");
            }
            false
        }
    }
}

/// A replay run once for each way of choosing the Kernels that round apart
/// ([`entelechy_session::apart`]), its failures named by the way that found them.
fn rounded_apart(
    replay: &entelechy::replay::Replay,
    resident: &mut entelechy::replay::Resident,
) -> Result<entelechy::replay::Outcome, String> {
    let mut all = entelechy::replay::Outcome::default();
    for split in 0..entelechy_session::apart::SPLITS {
        let outcome = resident.play(replay, Some(split))?;
        // Every way runs the same frames, checks and shows.
        all.frames = outcome.frames;
        all.checks = outcome.checks;
        all.shown = outcome.shown;
        all.refused = outcome.refused;
        all.failures.extend(
            outcome
                .failures
                .into_iter()
                .map(|failure| format!("rounded apart, way {}: {failure}", split + 1)),
        );
    }
    Ok(all)
}

fn inspect_cmd(args: &[String]) -> Result<(), String> {
    let mut options = entelechy::inspect::Options::default();
    let mut files: Vec<PathBuf> = Vec::new();
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--at" => {
                let value = iter
                    .next()
                    .ok_or_else(|| "--at needs an index or coordinate".to_string())?;
                options.at.push(entelechy::inspect::parse_index(value)?);
            }
            "--head" => {
                let value = iter
                    .next()
                    .ok_or_else(|| "--head needs a non-negative integer".to_string())?;
                options.head = value
                    .parse::<usize>()
                    .map_err(|_| format!("--head takes a whole number, found `{value}`"))?;
            }
            "--histogram" => options.histogram = true,
            "--json" => options.json = true,
            other if other.starts_with("--") => return Err(format!("unknown flag {other}")),
            other => files.push(PathBuf::from(other)),
        }
    }
    if files.is_empty() {
        return Err("inspect needs at least one file".into());
    }
    let mut reports = Vec::with_capacity(files.len());
    for file in &files {
        reports.push(entelechy::inspect::inspect_file(file, &options)?);
    }
    if options.json {
        println!("{}", entelechy::inspect::format_json(&reports));
    } else {
        print!("{}", entelechy::inspect::format_text(&reports, &options));
    }
    Ok(())
}
