//! The command line's commands and their flags, as data: `entelechy` prints
//! its usage from this table and refuses, before a command runs, a flag
//! the table does not give that command.

/// One `entelechy` command.
#[derive(Clone, Debug)]
pub struct Command {
    /// What follows `entelechy`: `run`.
    pub name: &'static str,
    /// The positional arguments and the flags a command requires, as the
    /// synopsis shows them; a flag named here is shown here alone.
    pub args: &'static str,
    /// One sentence of what the command does.
    pub summary: &'static str,
    /// The explanatory text, in lines, as the usage shows it.
    pub doc: &'static str,
    /// Every flag the command reads.
    pub flags: Vec<Flag>,
    /// Whether the arguments go to the program beside `entelechy`, unchecked.
    pub passes: bool,
}

/// One flag of a command.
#[derive(Clone, Debug)]
pub struct Flag {
    /// The flag itself: `--out`.
    pub name: &'static str,
    /// The value it takes, as the synopsis shows it; `None` for a switch.
    pub value: Option<&'static str>,
    /// Whether it may be given more than once.
    pub repeats: bool,
    /// One line of what it does.
    pub doc: &'static str,
}

const fn switch(name: &'static str, doc: &'static str) -> Flag {
    Flag {
        name,
        value: None,
        repeats: false,
        doc,
    }
}

const fn valued(name: &'static str, value: &'static str, doc: &'static str) -> Flag {
    Flag {
        name,
        value: Some(value),
        repeats: false,
        doc,
    }
}

const fn repeated(name: &'static str, value: &'static str, doc: &'static str) -> Flag {
    Flag {
        name,
        value: Some(value),
        repeats: true,
        doc,
    }
}

/// The limits `entelechy_session::Limits` reads.
pub fn limit_flags() -> Vec<Flag> {
    vec![
        valued(
            "--memory",
            "<MB>",
            "Mebibytes of Fields the Host may hold at once (2048 by default).",
        ),
        valued(
            "--work",
            "<M>",
            "Million loop iterations one run of a Kernel may take (4000 by default).",
        ),
        valued(
            "--small",
            "<operations>",
            "Operations a run may take, by its elements and its Kernel's typical work, and go to the processor rather than the device (400000 by default; 0 keeps every run on the device).",
        ),
    ]
}

/// The session's flags `entelechy_session::SessionOptions::read` reads.
pub fn session_flags() -> Vec<Flag> {
    let mut flags = vec![
        valued(
            "--library",
            "<dir|file>",
            "Kernels the scene uses beside its own.",
        ),
        repeated(
            "--input",
            "<name>=<path>",
            "Reads the scene's input from the path given, a file or a directory as the input reads; an external the scene leaves to its caller bound to a picture file.",
        ),
        repeated(
            "--output",
            "<name>=<path>",
            "Writes the scene's output to the path given, a file or a directory as the output writes.",
        ),
        repeated("--param", "<name>=<literal>", "Sets a graph parameter."),
        valued("--backend", "cpu|gpu|jit", "The backend the scene runs on."),
        switch(
            "--no-fusion",
            "Runs pointwise producers apart from their consumers.",
        ),
        repeated(
            "--allow",
            "file.read|file.write|file.delete=<dir>|clipboard.read|clipboard.write",
            "Lets the scene read files from, write its outputs into, or remove and rename files in, a directory; or read and write the system's clipboard.",
        ),
        valued(
            "--grant",
            "<capability,...>",
            "The only capabilities a Kernel may be given.",
        ),
    ];
    flags.extend(limit_flags());
    flags
}

fn window_flag() -> Flag {
    valued(
        "--window",
        "<w>x<h>[@<scale>]",
        "The window a scene sized by `window()` fills, in pixels, with its scale factor.",
    )
}

fn save_flag() -> Flag {
    repeated(
        "--save",
        "<node.port>=<file.field|.png|.ppm|.pgm|.wav|.mid|.csv|.json>",
        "Writes a node's output to a file, in the format its extension names.",
    )
}

fn with(mut own: Vec<Flag>, shared: Vec<Flag>) -> Vec<Flag> {
    own.extend(shared);
    own
}

/// Every command `entelechy` runs.
pub fn commands() -> Vec<Command> {
    vec![
        Command {
            name: "check",
            args: "<file.ent|file.esn>...",
            summary: "Compile documents and print their manifests or diagnostics.",
            doc: "\
Parse documents, compile their Kernels, and print manifests or diagnostics.
--ir prints each Kernel's IR as a backend runs it: where its work is
counted (`work spend`) and looked at (`work look`) included.",
            flags: vec![
                switch("--ir", "Prints each Kernel's IR as a backend runs it."),
                repeated(
                    "--input",
                    "<name>=<path>",
                    "Places the scene's input there, as run does: a name it does not read from a file is a problem.",
                ),
                repeated(
                    "--output",
                    "<name>=<path>",
                    "Places the scene's output there, as run does: a name it does not write to a file is a problem.",
                ),
            ],
            passes: false,
        },
        Command {
            name: "run",
            args: "<scene.esn>",
            summary: "Evaluate a scene once, or keep running it as its files change.",
            doc: "\
Evaluate a scene at time zero; write its picture to --out and each --save, in the
format each file's extension names, and nothing else. With --watch, keep running, at
the seconds since it started, and
republish Kernels as their files change; a rejected change keeps the
running version. --window is the window a scene sized by `window()`
would fill, in pixels, with its scale factor.
--memory says how many mebibytes of Fields the Host may hold at once
(2048 by default); a scene of millions of triangles wants more, and
`run`, `render`, `replay`, `serve`, `graph`, `trace` and `bench` all
take it. --work says how many million loop iterations one run of a
Kernel may take, all its elements together (4000 by default), and
the same commands take it.
--profile prints how long each executed node took; it waits for the
device after each one, so a GPU's numbers are the work, not the
submission, and the frame is slower than it would be. What
measuring a node costs before it does anything is taken off every
line; a node runs alone under a profile, so the lines add up to
more than a frame, and the sum says by how much. It also lists each
Kernel's preparing: its compiling and its building on the device.
--allow file.write=<dir> lets the scene's outputs written `to` a file
land in that directory and under it, once an evaluation that changed
them commits; nothing is written without it. --allow
file.delete=<dir> lets an output `to files` remove and rename files
there. --allow file.read=<dir> lets a served scene's inputs read
files there: under `serve`, where an agent composes the scene, a
scene reads only beside its documents without it. `render`, `serve`
and the Player take all three. --allow clipboard.read and --allow
clipboard.write let the Player's scene read and write the system's
clipboard; elsewhere a scene's clipboard is the session's own, which
a replay's `clipboard \"text\"` fills, and needs neither.
--grant field.read,field.write,... names the capabilities a Kernel
may be given, and no others (every one without it): a Kernel that
requires another is refused when it is prepared, and what ran
before goes on running. `render`, `serve`, `bench` and the Player
take it too.",
            flags: with(
                vec![
                    save_flag(),
                    valued(
                        "--out",
                        "<file.png|.ppm|.field>",
                        "Writes the scene's picture to a file.",
                    ),
                    switch(
                        "--watch",
                        "Keeps running and republishes Kernels as their files change.",
                    ),
                    window_flag(),
                    switch("--profile", "Prints how long each executed node took."),
                ],
                session_flags(),
            ),
            passes: false,
        },
        Command {
            name: "render",
            args: "<scene.esn> --frames <n>",
            summary: "Step a scene for a number of frames and write each frame and the sound.",
            doc: "\
Step the scene for n frames at the rate (60 by default) and write each
frame's picture as <dir>/0000.png, 0001.png, ... and the sound output,
block after block, as <dir>/sound.wav at the sound rate (48000 by
default, what Kernels read as rate()); a scene without a picture or a
sound writes none of it. The blocks are joined as they come, whatever
their length: a block of rate() / fps samples keeps the sound in time
with the frames. The clock is the frame count
over the rate, so a render is the same every time; async nodes are
waited for after every frame. ffmpeg makes a video of the directory.
--save writes a node's output after the last frame, as run's does:
how a state trained or settled over many frames is kept.
--profile times every node alone, waiting for the device after each,
over the frames after the first (which compiles and allocates), and
prints each node's milliseconds a frame, the busiest first; and each
Kernel's preparing, its compiling and its building, as run's does.",
            flags: with(
                vec![
                    valued("--frames", "<n>", "How many frames to step."),
                    valued("--rate", "<fps>", "Frames a second (60 by default)."),
                    valued(
                        "--sound-rate",
                        "<hz>",
                        "Sound frames a second (48000 by default).",
                    ),
                    valued(
                        "--out",
                        "<dir|file.wav>",
                        "Where the frames go: a directory for each picture and the sound (`frames` by default), or a `.wav` file for the sound alone.",
                    ),
                    window_flag(),
                    save_flag(),
                    switch(
                        "--profile",
                        "Prints each node's time a frame over the frames after the first.",
                    ),
                ],
                session_flags(),
            ),
            passes: false,
        },
        Command {
            name: "trace",
            args: "<scene.esn> --node <name> (--element <i> | --at <x> <y> [<z>])",
            summary: "Run one element of a node's Kernel and print every binding it makes.",
            doc: "\
Evaluate the scene, then run one element of a node's Kernel (or one
step of a scan) on the interpreter and print every `let` of it with
its value, and the result. Nothing is committed by the trace.",
            flags: with(
                vec![
                    valued("--node", "<name>", "The node whose Kernel is traced."),
                    valued(
                        "--element",
                        "<i>",
                        "The element, or step of a scan, to trace.",
                    ),
                    valued(
                        "--at",
                        "<x> <y> [<z>]",
                        "The element to trace, by its coordinates.",
                    ),
                    valued(
                        "--time",
                        "<seconds>",
                        "The time the traced evaluation runs at (0 by default).",
                    ),
                    window_flag(),
                ],
                session_flags(),
            ),
            passes: false,
        },
        Command {
            name: "player",
            args: "[<scene.esn>] [...]",
            summary: "Run the Player.",
            doc: "\
The Player: `entelechy-player` beside `entelechy`, run with the same arguments,
which `entelechy` does not check.",
            flags: Vec::new(),
            passes: true,
        },
        Command {
            name: "import",
            args: "<file> --out <dir> [...]",
            summary: "Run the importer.",
            doc: "\
The importer: `entelechy-import` beside `entelechy`, run with the same arguments,
which `entelechy` does not check.",
            flags: Vec::new(),
            passes: true,
        },
        Command {
            name: "export",
            args: "<file>... --out <target> [...]",
            summary: "Run the exporter.",
            doc: "\
The exporter: `entelechy-export` beside `entelechy`, run with the same arguments,
which `entelechy` does not check.",
            flags: Vec::new(),
            passes: true,
        },
        Command {
            name: "help",
            args: "[<name>]",
            summary: "Entelechy's syntax and API, layer by layer: all of it, or one name in full.",
            doc: "\
With nothing, the whole reference: every type, builtin, form, capability,
package part, protocol operation, wire part, replay line and command.
With a name, every item of that name in full: a builtin's signatures and
capability, a form's shape, a protocol operation's fields, a command's
flags. --json answers as the protocol's `help` does.",
            flags: vec![switch("--json", "answer as the protocol's `help` does")],
            passes: false,
        },
        Command {
            name: "version",
            args: "",
            summary: "Print the versions of Entelechy and of its contracts.",
            doc: "\
Print Entelechy's release and the versions of the ABI, the language, the IR
and the package format, each its own.",
            flags: Vec::new(),
            passes: false,
        },
        Command {
            name: "package",
            args: "<dir.entpkg|file.entpkg>",
            summary: "Check a package directory or archive and say what it holds.",
            doc: "Check a package directory or single-file `.entpkg` archive as `entelechy check` checks a document: its manifest, the Kernels it uses compiled, and each preset graph read; then say what it holds. A preset's Kernels are found where a scene places it.",
            flags: Vec::new(),
            passes: false,
        },
        Command {
            name: "pack",
            args: "<dir.entpkg> [<file.entpkg>] [--key <file.pqkey>] [--cache]",
            summary: "Write a package directory as a compressed, content-addressed `.entpkg` archive.",
            doc: "Write a package directory as a compressed v2 `.entpkg` archive with canonical `pkg_hash` and declared capability manifest (optionally Post-Quantum signed with `--key`). With `--cache`, stores the verified archive in the local `entpkg://` CAS and mounts it into the local shelf for direct `use` without unpacking.",
            flags: vec![
                valued(
                    "--key",
                    "<file.pqkey>",
                    "Optional post-quantum creator signing key file.",
                ),
                valued(
                    "--out",
                    "<file.entpkg>",
                    "Output archive path (alternative to the positional `<file.entpkg>` argument).",
                ),
                switch(
                    "--cache",
                    "Also store the verified archive in the local `entpkg://` CAS and mounted shelf.",
                ),
            ],
            passes: false,
        },
        Command {
            name: "unpack",
            args: "<file.entpkg|entpkg://hash|http(s)://...> <new dir>",
            summary: "Verify and unpack a package archive into a directory.",
            doc: "Verify a v1 or v2 `.entpkg` archive (local path, `entpkg://<hash>`, or `http(s)://...`)—checking `pkg_hash` and any Post-Quantum signature—and unpack it into a new directory with its manifest checked.",
            flags: Vec::new(),
            passes: false,
        },
        Command {
            name: "replay",
            args: "<file.replay>...",
            summary: "Drive scenes through scripted frames and inputs and check them.",
            doc: "Drive scenes through scripted frames and inputs and check pixels, elements, and intermediate nodes. --save writes a node's output after the last frame, --save-dir <dir> writes only the replay's `save <node.port> <file>` steps into `<dir>` without recording every frame, and --out <dir> writes both the recorded frames and any `save` steps.",
            flags: with(
                vec![
                    valued(
                        "--backend",
                        "cpu|gpu|jit",
                        "The backend the replays run on.",
                    ),
                    save_flag(),
                    valued(
                        "--save-dir",
                        "<dir>",
                        "Writes only the replay's `save` steps into `<dir>`, without recording every frame or sound; combines with `--watch` to re-save on every edit over the kept session.",
                    ),
                    switch(
                        "--round-apart",
                        "Runs each replay three ways, some Kernels rounding as another device might; what fails is a value two Kernels each compute and must hold equal.",
                    ),
                    switch(
                        "--no-fusion",
                        "Runs pointwise producers apart from their consumers.",
                    ),
                    switch(
                        "--profile",
                        "Times each replay's nodes, its outputs evaluated every frame: each node's time a frame over the frames after the first; and each Kernel's preparing, its compiling and its building.",
                    ),
                    switch(
                        "--watch",
                        "Keeps the replays' sessions and plays again, as documents, inputs and replay files change, only the replays a change reaches, those that failed last first.",
                    ),
                    valued(
                        "--out",
                        "<dir|file.wav>",
                        "Records one replay's frames as `render` records its own (and writes any `save` steps into `<dir>`), or a `.wav` file for the sound alone.",
                    ),
                    valued(
                        "--sound-rate",
                        "<hz>",
                        "The rate the recorded sound is written at (48000 by default).",
                    ),
                ],
                limit_flags(),
            ),
            passes: false,
        },
        Command {
            name: "new",
            args: "<dir>",
            summary: "Write a scene that runs, with a replay that checks it.",
            doc: "\
Write a scene that runs: a Kernel, the scene that places it, a replay
that checks what it draws, and a README saying what to change first.
`picture` is one Kernel over the window, `sound` a voice with a
drawing of it, `game` a grid of state the arrow keys move.",
            flags: vec![valued(
                "--kind",
                "picture|sound|game",
                "What the scene makes (`picture` by default).",
            )],
            passes: false,
        },
        Command {
            name: "bench",
            args: "<scene.esn>",
            summary: "Measure a scene's frames on one backend or several.",
            doc: "\
Step the scene for --frames frames --repeat times on each backend and
print the least of the runs, a millisecond a frame. The frames overlap
the device as a window's do: the next is made while the device runs
this one. The first frame of all is thrown away: it compiles and
allocates. --nodes measures
every node as well, native operations included, as a window's
frame-data line does: on a device by its own clock beside the call on
the frame's thread, nothing waiting for either. Where the device keeps
no clock it waits after each node, what measuring a node costs before
it does anything taken off every line, and the sum says how the parts
come to more than the whole, since a node runs alone there and a
frame overlaps them. --json
writes the measurement, and --compare reads one back and prints what
changed since, which is how a change is shown to cost nothing.",
            flags: with(
                vec![
                    valued("--frames", "<n>", "Frames a run steps."),
                    valued("--repeat", "<n>", "Runs on each backend."),
                    valued("--rate", "<fps>", "Frames a second."),
                    repeated(
                        "--backend",
                        "cpu|gpu|jit|all",
                        "A backend to measure on; `all` is every backend this build has.",
                    ),
                    switch("--nodes", "Measures every node as well."),
                    switch(
                        "--jit-notes",
                        "Prints structured JIT/GPU compilation notes, check elisions, and fallbacks.",
                    ),
                    switch(
                        "--compile-notes",
                        "Alias for --jit-notes: prints structured JIT/GPU compilation notes.",
                    ),
                    window_flag(),
                    valued("--json", "<file>", "Writes the measurement to a file."),
                    valued(
                        "--compare",
                        "<file>",
                        "Prints what changed since a measurement written by --json.",
                    ),
                ],
                session_flags()
                    .into_iter()
                    .filter(|flag| flag.name != "--backend")
                    .collect(),
            ),
            passes: false,
        },
        Command {
            name: "graph",
            args: "<scene.esn>",
            summary: "Print the flattened graph and its plan.",
            doc: "\
Print the flattened graph and what would execute, fused groups marked,
and under each group the producers only it reads that run apart from
it, each with why. --window plans what reads the window at that size,
as `run` and `render` give it.",
            flags: with(vec![window_flag()], session_flags()),
            passes: false,
        },
        Command {
            name: "catalog",
            args: "[query...]",
            summary: "Search available packages, Kernels, and preset graphs.",
            doc: "\
Discover packages in ENTELECHY_PACKAGES (and beside --scene), indexing
every Kernel and preset graph without loading them. Filter by free-text
tokens, --package, --kind, --mode, --input, --output, or --requires;
--json prints structured JSON matching the protocol's `catalog` op.",
            flags: vec![
                valued("--package", "<name>", "Filter to one package name or `local`."),
                valued("--kind", "kernel|graph", "Filter to Kernels or preset graphs alone."),
                valued(
                    "--mode",
                    "map|reduce|scan|scatter|prefix|group",
                    "Filter Kernels by execution mode.",
                ),
                valued(
                    "--input",
                    "<type>",
                    "Match entries with an input port of this type (`Image` matches `Grid<Vec4>`).",
                ),
                valued(
                    "--output",
                    "<type>",
                    "Match entries with an output port of this type (`Image` matches `Grid<Vec4>`).",
                ),
                valued(
                    "--requires",
                    "<cap>",
                    "Match entries declaring this capability, or `pure` for no time/input.",
                ),
                valued("--limit", "<n>", "Maximum entries shown (50 by default)."),
                valued(
                    "--scene",
                    "<scene.esn>",
                    "Also include packages and local `.ent` files beside this scene.",
                ),
                switch("--json", "Print structured JSON instead of human-readable lines."),
            ],
            passes: false,
        },
        Command {
            name: "inspect",
            args: "<file>...",
            summary: "Inspect .field, image, audio, MIDI, IES, CSV, or JSON files without running a scene.",
            doc: "\
Decode one or more asset files (`.field`, `.png`, `.ktx2`, `.dds`, `.ppm`,
`.pgm`, `.wav`, `.mid`, `.ies`, `.csv`, `.json`) without compiling a scene
or opening any execution backend. Prints domain, layout, compression, per-column
statistics, discrete value histograms (automatically for low-cardinality `Int`
or `Bool` fields), leading elements, and specific elements queried by `--at`.
`--json` prints a JSON object for one file or an array for several.",
            flags: vec![
                repeated(
                    "--at",
                    "<i|x,y|x,y,z>",
                    "Prints the element at this flat index, 2D Grid coordinate, or 3D Volume coordinate (row index for tables).",
                ),
                valued(
                    "--head",
                    "<n>",
                    "Leading elements or rows to print (4 by default; 0 omits them).",
                ),
                switch(
                    "--histogram",
                    "Prints discrete value counts for `Int`, `Long`, or `Bool` columns (up to 64 distinct values).",
                ),
                switch(
                    "--json",
                    "Prints structured JSON instead of human-readable text.",
                ),
            ],
            passes: false,
        },
        Command {
            name: "serve",
            args: "<scene.esn>",
            summary: "Serve the creation protocol on stdin and stdout and on --listen.",
            doc: "\
Serve the creation protocol: JSON requests on stdin, one response per
line on stdout, and on every connection to --listen, where a client's
quit ends only its connection. A browser's page connects from this
machine; a page elsewhere only from an origin --allow-origin names
(`https://host:port`, or `null` for a page opened from a file). --window is what evaluations that name
no window see. See
docs/PROTOCOL.md.",
            flags: with(
                vec![
                    valued(
                        "--listen",
                        "<host:port>",
                        "Also answers every connection to the address.",
                    ),
                    window_flag(),
                    repeated(
                        "--allow-origin",
                        "<origin>",
                        "A page's origin elsewhere that may connect.",
                    ),
                ],
                session_flags(),
            ),
            passes: false,
        },
        Command {
            name: "lsp",
            args: "",
            summary: "Serve the native Language Server Protocol (LSP) over stdio.",
            doc: "\
Speak Language Server Protocol (JSON-RPC 2.0, Content-Length framed) over
stdin and stdout for `.ent` and `.esn` editing in VS Code, Zed, Cursor, and
Neovim: live multi-file diagnostics over unsaved buffers, quick-fix code
actions, hover signatures and `///` doc comments, go-to-definition across
`use` files and `.entpkg` packages, document symbols, and completion.",
            flags: vec![],
            passes: false,
        },
        Command {
            name: "mcp",
            args: "[<scene.esn>]",
            summary: "Serve the native Model Context Protocol (MCP) over stdio.",
            doc: "\
Speak Model Context Protocol (JSON-RPC 2.0) over stdin and stdout so any
MCP client drives Entelechy natively: warm live sessions, hot-swap Kernel
publishing, scene composition, native PNG frame vision (`frame` / `read`),
per-element `trace`, static `check`/`inspect`, and live co-creation by
attaching to a running `entelechy-player --serve --listen` window via
`--attach <host:port>`. May start without a scene and open or attach on
demand via the `open` and `attach` tools. See docs/PROTOCOL.md.",
            flags: with(
                vec![
                    valued(
                        "--attach",
                        "<host:port>",
                        "Attach directly to a running `entelechy-player --serve --listen` or `entelechy serve --listen` address.",
                    ),
                    switch(
                        "--all-tools",
                        "Advertise all raw Creation Protocol and host tools in `tools/list` instead of the converged 18-tool surface.",
                    ),
                    window_flag(),
                ],
                session_flags(),
            ),
            passes: false,
        },
        Command {
            name: "keygen",
            args: "",
            summary: "Generate a Post-Quantum creator signing keypair (NIST FIPS 204 / 205).",
            doc: "\
Generate a fresh Post-Quantum creator keypair using OS cryptographic entropy.
Supported suites: `ml-dsa-65` (NIST FIPS 204, default), `slh-dsa-128s`
(NIST FIPS 205 compact hash-based), and `slh-dsa-128f` (NIST FIPS 205 fast
hash-based). With --out, writes a self-describing `.pqkey` file (0600 on Unix).",
            flags: vec![
                valued(
                    "--suite",
                    "ml-dsa-65|slh-dsa-128s|slh-dsa-128f",
                    "Post-quantum signature suite (ml-dsa-65 by default).",
                ),
                valued(
                    "--out",
                    "<file.pqkey>",
                    "Writes the keypair to a `.pqkey` file instead of stdout.",
                ),
            ],
            passes: false,
        },
        Command {
            name: "capsule",
            args: "<scene.esn> --key <file.pqkey>",
            summary: "Compile and Post-Quantum sign a scene into a `.entc` World Capsule.",
            doc: "\
Compile a scene into a standalone binary bundle, compute its canonical semantic
`world_hash` and `IrHash` manifest, attach compile-time IR interval/finiteness
proof certificates (unless --no-proofs is set) and signed project sources for
`:fork` (unless --no-source is set), and sign the capsule with a Post-Quantum
creator key. With --cache, stores the verified capsule in the local
`ent://<world_hash>` cache.",
            flags: vec![
                valued("--key", "<file.pqkey>", "Post-quantum creator signing key file."),
                valued(
                    "--out",
                    "<world.entc>",
                    "Output capsule path (defaults to `<scene>.entc`).",
                ),
                valued(
                    "--parent",
                    "<world_hash>",
                    "Optional parent `world_hash` (or `ent://<hash>`) recording fork lineage.",
                ),
                valued("--title", "<name>", "Human-readable world title."),
                switch(
                    "--no-source",
                    "Omit signed project sources (produces a non-forkable executable capsule).",
                ),
                switch(
                    "--strip-symbols",
                    "Anonymize internal Kernel, node, port, helper, struct, and asset symbols in the compiled bundle (implies --no-source and omits package lineage names).",
                ),
                switch(
                    "--no-proofs",
                    "Omit automatic compile-time IR interval/finiteness proof certificates.",
                ),
                switch(
                    "--cache",
                    "Also store the verified capsule in the local `ent://` content-addressed cache.",
                ),
            ],
            passes: false,
        },
        Command {
            name: "unfold",
            args: "<world.entc|ent://hash|http(s)://...>",
            summary: "Verify and unfold a forkable `.entc` World Capsule into a local project directory.",
            doc: "\
Fetch a Post-Quantum `.entc` World Capsule (local file, `ent://<world_hash>`,
or `http(s)://` URL), verify its NIST Post-Quantum signature, embedded IR
modules, `world_hash`, capabilities, budget, and IR safety proofs, and
materialize its signed project sources into a clean local directory ready for
editing, Git workflows, or re-folding as a child capsule (`--parent`). Refuses
`--no-source` capsules and path traversal.",
            flags: vec![
                valued(
                    "--out",
                    "<dir>",
                    "Destination directory (defaults to a slug derived from the capsule title).",
                ),
                switch(
                    "--overwrite",
                    "Allow unfolding into an existing non-empty directory.",
                ),
                switch(
                    "--cache",
                    "Also store the verified capsule in the local `ent://` content-addressed cache.",
                ),
                switch("--json", "Emit structured JSON instead of human-readable lines."),
            ],
            passes: false,
        },
        Command {
            name: "sign-digest",
            args: "<64-hex> --key <file.pqkey>",
            summary: "Sign a 32-byte detached digest offline with a local `.pqkey` for two-phase sealing.",
            doc: "\
Sign a 32-byte hex digest (such as `signing_digest` returned by Web Studio's
`prepare_capsule`) completely offline with a local Post-Quantum `.pqkey`
keypair under a domain context (default `entelechy.capsule.v1`), self-verify
the signature, and emit the hex signature without exposing any secret key bytes.",
            flags: vec![
                valued("--key", "<file.pqkey>", "Post-quantum creator signing key file."),
                valued(
                    "--ctx",
                    "<domain>",
                    "ASCII signing domain context (defaults to `entelechy.capsule.v1`).",
                ),
                switch("--json", "Emit structured JSON instead of human-readable lines."),
            ],
            passes: false,
        },
        Command {
            name: "verify",
            args: "<world.entc|pkg.entpkg|ent://hash|entpkg://hash|http(s)://...|file.entattest>",
            summary: "Verify a PQ World Capsule, Capability Package archive, or Execution Attestation.",
            doc: "\
Verify a `.entc` world capsule (local file, `ent://<world_hash>`, or `http(s)://` URL):
checks the NIST Post-Quantum signature, validates every embedded IR module,
re-derives and compares `world_hash`, `IrHash` list, capabilities, budget, and
cryptographic `.entpkg` dependency lineage, and reports zero-trust sandbox
compatibility. For a `.entpkg` package archive (local file, `entpkg://<pkg_hash>`,
or `http(s)://` URL), verifies its canonical `pkg_hash`, capability manifest, and
optional Post-Quantum signature. With --cache, stores a verified `.entc` capsule
or `.entpkg` package in the local content-addressed cache and mounted shelf.
For a `.entattest` file, verifies its PQ signature and—when --replay is given—
re-executes the replay to confirm a bit-identical final state hash.",
            flags: vec![
                valued(
                    "--replay",
                    "<file.replay>",
                    "Re-execute this replay against a `.entattest` file to verify bit-exact state.",
                ),
                valued(
                    "--backend",
                    "jit|cpu",
                    "Deterministic backend used with --replay (jit by default).",
                ),
                switch(
                    "--cache",
                    "Store a verified `.entc` capsule or `.entpkg` package in the local content-addressed cache and mounted shelf.",
                ),
                switch("--json", "Emit structured JSON instead of human-readable lines."),
            ],
            passes: false,
        },
        Command {
            name: "install",
            args: "<pkg.entpkg|entpkg://hash|http(s)://...>",
            summary: "Verify and install a Capability Package into the local mounted shelf.",
            doc: "\
Fetch a single-file `.entpkg` capability package (local file, `entpkg://<pkg_hash>`,
or `http(s)://` URL),
verify its canonical `pkg_hash`, capability manifest, and optional NIST
Post-Quantum signature, and install it atomically into the local `entpkg://`
content-addressed cache and mounted shelf (`$HOME/.cache/entelechy/packages/shelf`,
or `ENTELECHY_PKG_CACHE`) so any scene can `use \"<name>.entpkg\";` immediately
without unpacking.",
            flags: vec![switch(
                "--json",
                "Emit structured JSON instead of human-readable lines.",
            )],
            passes: false,
        },
        Command {
            name: "attest",
            args: "<file.replay> --key <file.pqkey>",
            summary: "Run a replay deterministically and emit a Post-Quantum `.entattest` proof.",
            doc: "\
Run `<file.replay>` on a bit-exact deterministic backend (`jit` by default, or
`cpu`), verify that all expectations pass, hash the canonical world identity and
final committed `<~` states + outputs, and sign a portable `.entattest` document.",
            flags: vec![
                valued("--key", "<file.pqkey>", "Post-quantum creator signing key file."),
                valued(
                    "--out",
                    "<file.entattest>",
                    "Output path (`-` for stdout; defaults to `<replay>.entattest`).",
                ),
                valued(
                    "--backend",
                    "jit|cpu",
                    "Deterministic backend (jit by default).",
                ),
            ],
            passes: false,
        },
    ]
}

/// The command named `name`.
pub fn command(name: &str) -> Option<Command> {
    commands().into_iter().find(|command| command.name == name)
}

impl Flag {
    /// `[--out <file>]`, `[--input <name>=<file>]...`.
    fn synopsis(&self) -> String {
        let value = self.value.map(|v| format!(" {v}")).unwrap_or_default();
        let repeats = if self.repeats { "..." } else { "" };
        format!("[{}{value}]{repeats}", self.name)
    }
}

impl Command {
    /// Whether the flag is shown in `args`, required.
    fn required(&self, flag: &Flag) -> bool {
        self.args
            .split(|c: char| c.is_whitespace() || "()|".contains(c))
            .any(|word| word == flag.name)
    }

    /// The command's synopsis: `entelechy run <scene.esn> [--out <file>] ...`,
    /// wrapped under its arguments.
    pub fn synopsis(&self) -> String {
        const WIDTH: usize = 88;
        let head = format!("  entelechy {}", self.name);
        let indent = " ".repeat(head.len() + 1);
        let mut lines = vec![head];
        let words = std::iter::once(self.args.to_owned())
            .filter(|args| !args.is_empty())
            .chain(
                self.flags
                    .iter()
                    .filter(|flag| !self.required(flag))
                    .map(Flag::synopsis),
            );
        let mut first = true;
        for word in words {
            let line = lines.last_mut().expect("a line");
            if !first && line.len() + 1 + word.len() > WIDTH {
                lines.push(format!("{indent}{word}"));
            } else {
                line.push(' ');
                line.push_str(&word);
            }
            first = false;
        }
        lines.join("\n")
    }

    /// Refuses a flag in `args` this command does not read; a flag's
    /// value is not a flag.
    pub fn check(&self, args: &[String]) -> Result<(), String> {
        if self.passes {
            return Ok(());
        }
        let mut args = args.iter();
        while let Some(arg) = args.next() {
            if !arg.starts_with("--") {
                continue;
            }
            match self.flags.iter().find(|flag| flag.name == arg) {
                Some(flag) => {
                    if flag.value.is_some() {
                        args.next();
                    }
                }
                None => {
                    let takes = if self.flags.is_empty() {
                        "no flags".to_owned()
                    } else {
                        self.flags
                            .iter()
                            .map(|flag| flag.name)
                            .collect::<Vec<_>>()
                            .join(", ")
                    };
                    return Err(format!(
                        "`entelechy {}` takes {takes}; `{arg}` is not one of them{}",
                        self.name,
                        entelechy_language::did_you_mean(
                            arg,
                            self.flags.iter().map(|flag| flag.name)
                        )
                    ));
                }
            }
        }
        Ok(())
    }
}

/// Every command's synopsis and explanatory text.
pub fn usage() -> String {
    let mut text = String::from("usage:");
    for command in commands() {
        text.push('\n');
        text.push_str(&command.synopsis());
        for line in command.doc.lines() {
            text.push_str("\n      ");
            text.push_str(line);
        }
    }
    text
}
