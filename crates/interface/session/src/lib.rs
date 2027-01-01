//! A live session over one `.esn` document and the libraries it uses.
//!
//! The session reads its documents through `entelechy-documents`, which
//! parses them, publishes their Kernels, follows their `use` items and
//! lowers the Graph. Each [`Session::sync`] republishes only Kernels whose
//! text changed; a rejected replacement leaves the running version.
//!
//! The [session](session) opens the backends, keeps the runtime and
//! evaluator, and orders the documents' sync. What a caller
//! [observes](observe) is read from the parts it is handed.
//!
//! Every interface (command line, Player, C ABI, importer, exporter) opens
//! a [`Session`]. The wire is `entelechy-protocol`; file formats are
//! `entelechy-formats`.

#![warn(missing_docs)]

pub mod apart;
pub mod audio_slice;
#[cfg(feature = "documents")]
pub mod banner;
pub mod bench;
pub mod bundle;
pub mod capsule;
mod clipboard;
mod clocked;
mod devices;
mod memory;
pub mod multiverse;
pub use devices::ShellRoute;

/// What a Shell emitted `to protocol` in a frame report: either UTF-8 JSON
/// request text (`Rows<Int>`) or native structured request row(s) (`Rows<Struct>`)
/// paired with their compiled field names.
#[derive(Clone, Debug)]
pub enum ProtocolOutput {
    /// Raw UTF-8 JSON request line(s) encoded as `Rows<Int>` up to the first `0`.
    Text(String),
    /// Native structured request row(s) (`Rows<Struct>`), avoiding JSON
    /// serialization inside `.ent` Kernels.
    Table {
        /// Materialized row storage.
        data: entelechy_kernel::FieldData,
        /// Flattened field names matching `data.schema()` in layout order.
        names: Vec<String>,
    },
}
pub use multiverse::stage as multiverse_stage;
#[cfg(feature = "documents")]
mod observe;
#[cfg(feature = "documents")]
mod options;
pub use entelechy_pq as pq;
pub mod preparing;
pub mod remember;
#[cfg(feature = "documents")]
pub mod replay;
mod session;
pub mod summary;
pub mod watch;

use std::fmt;
use std::path::PathBuf;

use entelechy_formats::ppm;
#[cfg(feature = "documents")]
use entelechy_kernel::{Generation, KernelId, Validated};

#[cfg(feature = "documents")]
pub use entelechy_documents::history::{Attempt, Change, Origin, Record};
#[cfg(feature = "documents")]
pub use entelechy_documents::inputs::TableElement;
#[cfg(feature = "documents")]
pub use entelechy_documents::ir_cache;

/// One declared `__world__/` Shell input together with its scene name and
/// compiled [`TableElement`] layout for zero-JSON [`entelechy_kernel::FieldData`]
/// projection.
#[cfg(feature = "documents")]
#[derive(Clone, Debug)]
pub struct VirtualWorldInput {
    /// Declared input name in the Shell `.esn` scene (e.g. `"nodes"`).
    pub input_name: String,
    /// Virtual asset file name under `__world__/` (e.g. `"nodes.json"` or `"thumbs.png"`).
    pub file_name: String,
    /// Compiled table element layout when read by a Kernel as structured `Rows<T>`.
    pub table: Option<TableElement>,
}
#[cfg(feature = "documents")]
pub use entelechy_documents::store::{Arrived, FetchFn, FetchLaterFn, Kept, Later, Memory, Parsed};
pub use entelechy_documents::store::{Disk, Store};
#[cfg(feature = "documents")]
pub use entelechy_documents::{
    Allowance, Diagnostic, Event, Fix, Refusal, SourcePlace, catalog, history, overrides, package,
    parse_allow, store,
};
/// How a device is waited for: blocking, or giving a page turns.
pub use entelechy_gpu::Wait;
pub use entelechy_graph::adjoint::{
    BpttConfig, GradSeed, GradTarget, GraphAdjointError, GraphGradients, MAX_BPTT_STEPS, SeedSpec,
};
pub use entelechy_graph::constraint::{
    CausalStage, Constraint, ConstraintOp, ConstraintResidual, OutputRef, SolveResult, SolveStatus,
    StageKind,
};
pub use entelechy_ir::egraph::{
    EquivalenceResult, ProofVerdict, ReduceLawsProof, RewriteMode, SaturateLimits,
};
pub use entelechy_ir::proof::{
    Interval, InvariantProof, OutputBound, ProofAssumptions, ProofCertificate, ScalarBound,
};
#[cfg(feature = "documents")]
pub use entelechy_scene::edit as scene_edit;
#[cfg(feature = "documents")]
pub use entelechy_scene::literal_text as scene_literal_text;
pub use multiverse::{
    DEFAULT_BRANCH, KernelAlphaEquiv, KernelDiff, MAX_STAGE_TILES, MultiverseSharing,
    MultiverseStatus, MultiverseTree, StageBackground, StageConfig, StageFrame, StageStatus,
    StageTileFrame, StageTileSummary, StateDivergence, UniverseAdoptResult, UniverseDiff,
    UniverseDropResult, UniverseId, UniverseNode, UniverseSaveResult, UniverseSleepResult,
    UniverseSpawnRequest, UniverseStepResult, UniverseSummary, stage_grid,
};
#[cfg(feature = "documents")]
pub use options::{SessionOptions, builtin_std_packages_dir, environment_packages};
#[cfg(feature = "documents")]
pub use replay::ReplayLockResult;
pub use session::prove::EGraphOptimizeOutcome;
pub use session::solve::{
    MultiverseSolveReport, SessionSolveRequest, SessionSolveResult, SolveCandidate,
};
#[cfg(feature = "documents")]
pub use session::{ComposeDraft, DraftDocument};

/// The world at one moment, taken for its caller to keep
/// ([`Session::snapshot`]).
#[cfg(feature = "documents")]
#[derive(Clone, Debug, PartialEq)]
pub struct Snapshot {
    /// The revision it was taken at.
    pub revision: u64,
    /// The frames the revision had run.
    pub frame: u64,
    /// Every published Kernel: id, generation and source, readable
    /// without the session.
    pub laws: Vec<(KernelId, Generation, String)>,
    /// Every port's committed state.
    pub states: Vec<StateCopy>,
    /// The scene document the running graph was built from, if any.
    pub scene: Option<String>,
    /// Every other `.ent` or `.esn` document under the scene's directory that
    /// the running scene uses or places, as `(relative_path, text)` sorted by
    /// path.
    pub documents: Vec<(PathBuf, String)>,
}

/// One source document belonging to the active scene project
/// ([`Session::project_documents`]).
#[cfg(feature = "documents")]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProjectDocument {
    /// Path relative to the scene directory (forward slashes), e.g.
    /// `"scene.esn"` or `"kernels/foo.ent"`.
    pub relative: String,
    /// Canonical path inside the session's store.
    pub path: PathBuf,
    /// Document text (with live in-memory `publish`ed Kernels folded when
    /// requested).
    pub text: String,
}

/// A live Kernel in the session runtime whose source differs from (or has no)
/// owning project document.
#[cfg(feature = "documents")]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InMemoryKernel {
    /// Kernel identifier (e.g. `"demo.shader@1"`).
    pub id: String,
    /// Live runtime generation.
    pub generation: u64,
    /// Owning project document's relative path, if inside the project directory.
    pub owner: Option<String>,
    /// Live Kernel source text.
    pub source: String,
}

/// Declarative UI and tool metadata extracted from a Kernel's `@tool` / `@param`
/// annotations and `enum` parameter types (stripped before IR lowering; empty in
/// stripped builds without `documents`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct KernelUiMeta {
    /// True when the Kernel carries an explicit `@tool` annotation.
    pub is_tool: bool,
    /// True when the Kernel carries `@internal` / `@hidden` (plumbing helper).
    pub is_internal: bool,
    /// Optional `@tool(category = "...")` label.
    pub tool_category: Option<String>,
    /// Optional `@tool(icon = "...")` semantic icon name.
    pub tool_icon: Option<String>,
    /// Optional `@palette` / `@palette(param = "...")` input port binding:
    /// `(input_port_name, target_param_name)` for live color swatch decks.
    pub palette_input: Option<(String, String)>,
    /// Optional `@toolbox` / `@toolbox(param = "...")` input port binding:
    /// `(input_port_name, target_param_name)` for live dynamic tool arrays.
    pub toolbox_input: Option<(String, String)>,
    /// Optional `@domain(...)` default `.esn` domain expression for visual node spawning.
    pub default_domain: Option<String>,
    /// Per-parameter UI metadata keyed by parameter name.
    pub params: std::collections::BTreeMap<String, ParamUiMeta>,
}

/// Declarative UI metadata for one Kernel parameter (from `@param(...)`,
/// `@color`, `@range(...)`, `@ui(...)`, `@group(...)`, and `enum` types).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ParamUiMeta {
    /// Optional widget hint (`"icons"`, `"pills"`, `"color"`, `"slider"`, ...).
    pub widget: Option<String>,
    /// Optional viewport interaction handle hint declared by `@handle(...)`
    /// (e.g. `"point3d"`, `"radius"`, `"height"`, `"scale"`, `"dir3d"`, `"point2d"`).
    pub handle: Option<String>,
    /// Optional sibling anchor parameter name declared by `@handle(..., at = "...")`.
    pub handle_anchor: Option<String>,
    /// Optional semantic icon name (`@param(icon = "...")`).
    pub icon: Option<String>,
    /// Optional parameter group label (`@param(group = "...")` or `@group("...")`).
    pub group: Option<String>,
    /// Optional lower numeric bound (`min = ...` or `@range(min, max)`).
    pub min: Option<f64>,
    /// Optional upper numeric bound (`max = ...` or `@range(min, max)`).
    pub max: Option<f64>,
    /// Optional step increment (`step = ...`).
    pub step: Option<f64>,
    /// Declared `enum` variant `(name, int_value)` pairs in declaration order.
    pub enum_variants: Vec<(String, i32)>,
    /// Declared `struct` type name when the parameter is a named struct (`None` for arrays).
    pub struct_name: Option<String>,
    /// Declared `struct` field names in layout order (empty for arrays and scalars).
    pub struct_fields: Vec<String>,
}

/// Metadata for a mounted read-only Creation Organ base paired with a
/// differential editable overlay (`Kept`).
#[cfg(feature = "documents")]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OrganInfo {
    /// Organ identifier (e.g. `"mesh_stage"` or directory stem).
    pub id: String,
    /// Human-friendly organ title.
    pub title: String,
    /// Path the read-only organ base was loaded from (archive `.json` or directory).
    pub source: PathBuf,
    /// Number of files in the read-only organ base (0 when backed directly by a directory).
    pub base_files_count: usize,
    /// Relative paths seeded into the editable overlay by default (e.g. `["recipe.txt"]`).
    pub editable_defaults: Vec<String>,
    /// Optional creator/AI quick-start guide bundled with the organ (`guide`
    /// field in manifest/archive or sibling `ORGAN.md` / `GUIDE.md`).
    pub guide: Option<String>,
    /// Count of pre-linked validated IR modules seeded into the shared IR cache
    /// when this organ was mounted.
    pub seeded_ir_modules: usize,
}

/// One declared scene-local Typed Field (`.field`) input discovered by
/// [`Session::project_documents`].
#[cfg(feature = "documents")]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProjectFieldInput {
    /// Declared scene input name (e.g. `"terrain"`).
    pub name: String,
    /// Path relative to the scene directory using forward slashes (e.g. `"data/terrain.field"`).
    pub relative: String,
    /// Canonical or resolved path inside the session store.
    pub path: PathBuf,
}

/// Complete portable snapshot of the active scene project's documents, local
/// assets, and any live in-memory `publish`ed Kernels
/// ([`Session::project_documents`]).
#[cfg(feature = "documents")]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProjectSnapshot {
    /// Scene root path as held by the session.
    pub root: PathBuf,
    /// Root document path relative to the scene directory (e.g. `"scene.esn"`).
    pub root_relative: String,
    /// Whether the scene root lives in memory (`Kept` / `Memory`) rather than
    /// directly on disk.
    pub memory_backed: bool,
    /// Mounted read-only organ metadata, when this session runs over an organ overlay.
    pub organ: Option<OrganInfo>,
    /// Relative paths currently written in the topmost writable `Kept` overlay.
    pub overlay_files: Vec<String>,
    /// All project `.esn`, `.ent`, and `.replay` documents, root scene first.
    pub documents: Vec<ProjectDocument>,
    /// Declared scene-local editable text inputs (e.g. `recipe.txt`, `themes.csv`).
    pub editable_inputs: Vec<ProjectDocument>,
    /// Declared scene-local binary Typed Field (`.field`) inputs.
    pub field_inputs: Vec<ProjectFieldInput>,
    /// Local data asset paths relative to the scene directory referenced by
    /// the scene (files or directories inside the project folder).
    pub assets: Vec<String>,
    /// Kernel ids folded from live in-memory `publish` into their owning
    /// project documents.
    pub folded_kernels: Vec<String>,
    /// Live in-memory `publish`ed Kernels not folded into project documents.
    pub in_memory_kernels: Vec<InMemoryKernel>,
}

/// What structure a restored snapshot runs in.
#[cfg(feature = "documents")]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Structure {
    /// The scene as it stands.
    #[default]
    Current,
    /// The snapshot's scene and local documents, written back first.
    Snapshot,
}

/// What laws a restored snapshot runs under.
#[cfg(feature = "documents")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Laws {
    /// The running laws; state migrates where a layout changed.
    Current,
    /// The snapshot's own Kernels, published back.
    Snapshot,
}

/// One port's committed state in a snapshot.
#[cfg(feature = "documents")]
#[derive(Clone, Debug, PartialEq)]
pub struct StateCopy {
    /// The producing node.
    pub node: String,
    /// Its port.
    pub port: String,
    /// The element layout.
    pub schema: entelechy_kernel::Schema,
    /// The extent.
    pub domain: entelechy_kernel::Domain,
    /// The Kernel's words, one per scalar.
    pub words: Vec<u32>,
}
pub use clocked::DeviceTimes;
pub use memory::{HeldBytes, MemoryMap};
pub use remember::Warm;
pub use session::{Session, StepError, StepOutcome, StepStop};

/// Dynamically loads a shared AOT library (`.dylib`, `.so`, or `.dll`)
/// exporting `entelechy_aot_registry` and registers its precompiled native
/// Kernels for [`Session`]s running on the `aot` backend (or as the ordered
/// processor backend beside GPU).
#[cfg(all(
    not(target_arch = "wasm32"),
    any(
        feature = "jit",
        feature = "native-jit",
        feature = "cranelift",
        feature = "cpu",
        feature = "aot",
        target_os = "ios"
    )
))]
pub fn register_aot_library(path: &std::path::Path) -> Result<usize, String> {
    entelechy_jit::aot::load_aot_library(path)
}

/// Dynamically loads a shared AOT library (unavailable when the native AOT
/// runtime is omitted from this build).
#[cfg(not(all(
    not(target_arch = "wasm32"),
    any(
        feature = "jit",
        feature = "native-jit",
        feature = "cranelift",
        feature = "cpu",
        feature = "aot",
        target_os = "ios"
    )
)))]
pub fn register_aot_library(path: &std::path::Path) -> Result<usize, String> {
    Err(format!(
        "the AOT runtime is not included in this build (cannot load {})",
        path.display()
    ))
}

#[cfg(feature = "documents")]
pub use entelechy_documents::package::{
    collect_package_files, package_capabilities, package_lineage, parse_package_id,
};
#[cfg(feature = "documents")]
pub use entelechy_documents::sources::{
    Declarations, PACKAGE_VERSION, declarations_for, declarations_within, locate_document,
    package_manifest, read_document, used_documents,
};
#[cfg(feature = "documents")]
pub use observe::{
    FieldTarget, parse_field_target, parse_field_target_index, parse_target, parse_target_index,
};
pub use summary::ElementIndex;

/// What `trace` returns: the reference interpreter's record of one
/// element, re-exported so interfaces read it here.
#[cfg(feature = "documents")]
pub use entelechy_cpu::{CALL_RECORDS, Trace, TraceFault, TraceValue};

/// A traced element: the trace, the Kernel it ran, and where its failure,
/// if any, is written.
#[cfg(feature = "documents")]
#[derive(Clone, Debug)]
pub struct Traced {
    /// What the interpreter recorded.
    pub trace: Trace,
    /// The module it ran: the trace's types name its structs.
    pub module: Validated,
    /// The node's Kernel.
    pub kernel: KernelId,
    /// Where the element's failure is written, when it failed and a
    /// document owns the Kernel.
    pub place: Option<SourcePlace>,
}

pub use clipboard::{Clipboard, Held};

#[cfg(feature = "documents")]
pub use entelechy_documents::check::{
    Checked, LARGE, check_document, check_document_with, large, large_past,
};

/// A runtime built for a session ([`Session::build`]).
pub struct Built {
    /// The runtime.
    pub runtime: entelechy_kernel::Runtime,
    /// The device's display, when the backend has one.
    pub display: Option<entelechy_gpu::present::Display>,
    /// The backends tried first and passed over, as `name: why`.
    pub passed_over: Vec<String>,
}

/// A `publish` being prepared ([`Session::publish_later`]), finished by
/// [`Session::publishing`].
#[cfg(feature = "documents")]
pub struct Publishing {
    ticket: entelechy_kernel::Ticket,
    expect: entelechy_kernel::Expect,
    source: String,
}

#[cfg(feature = "documents")]
struct PublishingItem {
    ticket: entelechy_kernel::Ticket,
    expect: entelechy_kernel::Expect,
    source: String,
    prepared: Option<Result<entelechy_kernel::Candidate, String>>,
}

/// An atomic multi-Kernel `publish` batch being prepared
/// ([`Session::publish_batch_later`]), finished by [`Session::publishing_batch`].
/// Every Kernel in the batch compiles, prepares, and passes its `expect`
/// check before any Kernel swaps in — all land together or none do.
#[cfg(feature = "documents")]
pub struct PublishingBatch {
    items: Vec<PublishingItem>,
}

/// A session opened and its scene read ([`Session::open_loaded`]).
#[cfg(feature = "documents")]
pub struct Loaded {
    /// The session, its scene loaded.
    pub session: Session,
    /// Shared backend pool so a self-hosted Shell can mount on the same device
    /// with zero-copy resident sharing.
    pub warm: Warm,
    /// The device's display, when the backend has one.
    pub display: Option<entelechy_gpu::present::Display>,
    /// What reading the scene said.
    pub events: Vec<Event>,
    /// The backends tried first and passed over, as `name: why`.
    pub passed_over: Vec<String>,
}

/// An isolated shadow session opened over in-memory document changes
/// ([`Session::shadow_for`]), never writing to the underlying store.
#[cfg(feature = "documents")]
pub struct ShadowOpen {
    /// The isolated shadow session, synced and ready to evaluate.
    pub session: Session,
    /// Present when committed `<~` state from the live session could not be
    /// carried into the shadow (e.g. a layout changed without a migration
    /// Kernel) and the shadow started from its initial state instead.
    pub state_warning: Option<String>,
}

/// A session opened over a compiled [`bundle::Bundle`] ([`Session::open_bundle`]).
pub struct LoadedBundle {
    /// The session, its bundle loaded or preparing in turns.
    pub session: Session,
    /// Shared backend pool so a self-hosted Shell can mount over a bundle or
    /// signed `.entc` capsule on the same device with zero-copy resident sharing.
    #[cfg(feature = "documents")]
    pub warm: Warm,
    /// The device's display, when the backend has one.
    pub display: Option<entelechy_gpu::present::Display>,
    /// What opening the bundle said.
    pub said: Vec<String>,
    /// The backends tried first and passed over, as `name: why`.
    pub passed_over: Vec<String>,
}

/// Parses a window given on a command line: `<w>x<h>` or `<w>x<h>@<scale>`,
/// returning the size in pixels and the scale factor (one when absent).
pub fn parse_window(text: &str) -> Result<([f32; 2], f32), String> {
    let (size, scale) = match text.split_once('@') {
        Some((size, scale)) => (
            size,
            scale
                .parse::<f32>()
                .ok()
                .filter(|s| *s > 0.0)
                .ok_or_else(|| "--window's scale must be a positive number".to_string())?,
        ),
        None => (text, 1.0),
    };
    let (w, h) = size
        .split_once('x')
        .ok_or_else(|| "--window needs <w>x<h> or <w>x<h>@<scale>".to_string())?;
    let side = |text: &str| {
        text.parse::<u32>()
            .ok()
            .filter(|n| *n > 0)
            .map(|n| n as f32)
            .ok_or_else(|| "--window's sides must be positive integers".to_string())
    };
    Ok(([side(w)?, side(h)?], scale))
}

/// The most pixels a side of the pointer's picture may have: what a
/// browser takes for a page's pointer.
pub const POINTER_MOST: u32 = 128;

/// The default word budget of a session's Host: two gibibytes. It is a
/// net that stops a runaway scene before the machine swaps; `--memory`
/// raises it.
pub const DEFAULT_BUDGET_WORDS: usize = 512 * 1024 * 1024;

/// The words in a number of mebibytes, which is how `--memory` asks.
pub fn budget_of_megabytes(megabytes: usize) -> usize {
    megabytes.saturating_mul(1024 * 1024 / 4)
}

/// What a session's Host may hold and spend: Field words held at once
/// (`--memory`), loop iterations one Kernel run may take across all its
/// elements (`--work`), and the operations a run may take and go to the
/// processor when the main backend is a device (`--small`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    /// Words the Host may hold at once.
    pub words: usize,
    /// Loop iterations one run may take.
    pub work: u64,
    /// Operations a run may take, by its elements and its Kernel's
    /// typical work, and go to the ordered backend; zero keeps every run
    /// on the main one.
    pub small: u64,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            words: DEFAULT_BUDGET_WORDS,
            work: entelechy_kernel::DEFAULT_WORK,
            small: entelechy_kernel::DEFAULT_SMALL,
        }
    }
}

impl Limits {
    /// Whether `flag` sets a limit: `--memory`, `--work` or `--small`.
    pub fn takes(flag: &str) -> bool {
        matches!(flag, "--memory" | "--work" | "--small")
    }

    /// Sets the limit `flag` names from its value: `--memory <MB>` in
    /// whole mebibytes, `--work <M>` in millions of iterations, `--small
    /// <operations>` in operations, zero allowed.
    pub fn read(&mut self, flag: &str, text: &str) -> Result<(), String> {
        let whole = |unit: &str| -> Result<u64, String> {
            text.parse::<u64>().ok().filter(|n| *n > 0).ok_or_else(|| {
                format!("{flag} takes a whole number of {unit}, at least one, found `{text}`")
            })
        };
        match flag {
            "--memory" => self.words = budget_of_megabytes(whole("mebibytes")? as usize),
            "--work" => {
                let millions = whole("millions of iterations")?;
                let most = entelechy_kernel::MAX_WORK / 1_000_000;
                if millions > most {
                    return Err(format!(
                        "--work is at most {most} million iterations, found {millions}"
                    ));
                }
                self.work = millions * 1_000_000;
            }
            "--small" => {
                self.small = text.parse::<u64>().map_err(|_| {
                    format!("--small takes a whole number of operations, found `{text}`")
                })?;
            }
            _ => return Err(format!("{flag} sets no limit")),
        }
        Ok(())
    }
}

/// Session-level failures.
#[derive(Debug)]
pub enum SessionError {
    /// A file could not be read or written.
    Io(PathBuf, std::io::Error),
    /// An external image could not be imported or the output exported.
    Image(PathBuf, ppm::PpmError),
    /// No scene has been loaded successfully.
    NoScene,
    /// The Host rejected an import.
    Host(entelechy_kernel::HostError),
    /// A resident image could not be brought back for observation.
    Observe(String),
    /// The file's extension names no format that takes the Field.
    Unwritable(PathBuf, String),
}

impl fmt::Display for SessionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(path, error) => write!(f, "{}: {error}", path.display()),
            Self::Image(path, error) => write!(f, "{}: {error}", path.display()),
            Self::NoScene => f.write_str("no scene has been loaded"),
            Self::Host(error) => write!(f, "{error}"),
            Self::Observe(message) => write!(f, "cannot observe image: {message}"),
            Self::Unwritable(path, why) => write!(f, "cannot write {}: {why}", path.display()),
        }
    }
}

impl std::error::Error for SessionError {}
