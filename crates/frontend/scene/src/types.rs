//! Public scene lowering types, file contracts, and shared helper routines.

use std::collections::BTreeMap;
use std::fmt;
use std::ops::Range;
use std::path::{Path, PathBuf};

use entelechy_abi::Value;
use entelechy_graph::{DomainExpr, DomainSpec, Graph, NodeId, Source};
use entelechy_ir::KernelId;
use entelechy_language::{Kernel, NodeDecl, ParseError, SourceRef, Span};

use crate::domain::domain_expr;

/// The port type an alias stands for, following aliases to the end.
pub(crate) fn resolved(ty: &str, aliases: &[entelechy_language::TypeAlias]) -> String {
    let mut ty = ty.to_owned();
    for _ in 0..8 {
        match aliases.iter().find(|alias| alias.name.value == ty) {
            // An enum is an `Int`.
            Some(alias) if alias.variants().is_some() => return "Int".to_owned(),
            Some(alias) => ty = alias.target.value.clone(),
            None => break,
        }
    }
    ty
}

/// The default fill of a Field of this port type: the zero of its
/// element, for element types a parameter can hold.
pub(crate) fn zero_of(ty: &str) -> Option<Value> {
    if ty == "Image" {
        return Some(Value::Vec4([0.0; 4]));
    }
    let element = ty
        .split_once('<')
        .and_then(|(_, rest)| rest.strip_suffix('>'))?;
    let element = element.split(" as ").next().unwrap_or(element);
    match element {
        "Float" => Some(Value::Float(0.0)),
        "Int" => Some(Value::Int(0)),
        "Bool" => Some(Value::Bool(false)),
        "Vec2" => Some(Value::Vec2([0.0; 2])),
        "Vec3" => Some(Value::Vec3([0.0; 3])),
        "Vec4" => Some(Value::Vec4([0.0; 4])),
        "Double" => Some(Value::Double(0.0)),
        "Long" => Some(Value::Long(0)),
        "DVec2" => Some(Value::DVec2([0.0; 2])),
        "DVec3" => Some(Value::DVec3(Box::new([0.0; 3]))),
        "DVec4" => Some(Value::DVec4(Box::new([0.0; 4]))),
        _ => None,
    }
}

/// A document does not parse or does not describe a valid graph.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DocumentError {
    /// Where the problem is.
    pub span: Span,
    /// What is wrong.
    pub message: String,
}

impl fmt::Display for DocumentError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.span.is_placed() {
            write!(f, "{}: {}", self.span, self.message)
        } else {
            f.write_str(&self.message)
        }
    }
}

impl std::error::Error for DocumentError {}

impl From<ParseError> for DocumentError {
    fn from(error: ParseError) -> Self {
        Self {
            span: error.span,
            message: error.message,
        }
    }
}

/// Reads a document at a path a placement writes: where the file is
/// (one path for one file, however it is written or reached) and its
/// text.
pub type Loader<'a> = dyn FnMut(&Path) -> Result<(PathBuf, String), String> + 'a;

/// Resolves a document's `use` items, given its directory and what it
/// declares itself, to the structs, type aliases and functions every
/// Kernel of the document sees, and the names it writes qualified by a
/// package. The caller reads the files.
pub type Declare<'a> = dyn FnMut(
        &Path,
        &[entelechy_language::Use],
        entelechy_language::Own<'_>,
    ) -> Result<entelechy_language::Declarations, String>
    + 'a;

/// A Kernel written inside a node, for the loader to publish.
#[derive(Clone, Debug, PartialEq)]
pub struct InlineKernel {
    /// The flattened node that carries it.
    pub node: NodeId,
    /// The id it publishes as: its own, or an anonymous one.
    pub id: KernelId,
    /// The parsed Kernel, with graph-param defaults resolved to literals.
    pub kernel: Kernel,
    /// Its source text.
    pub text: String,
    /// The document it was written in.
    pub document: PathBuf,
}

/// An external a document reads from a file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Asset {
    /// The input's name.
    pub name: String,
    /// The file, resolved against the document's directory.
    pub path: PathBuf,
    /// The type, aliases resolved: it decides how a picture file comes in
    /// and how the Field keeps it (`Grid<Vec4 as unorm8>`).
    pub ty: String,
    /// Whether the file comes in as its bytes, one per element of a
    /// `Rows<Int>`.
    pub bytes: bool,
}

/// A file output: `output name <- source to "file";`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Write {
    /// The output's name.
    pub output: String,
    /// The file, resolved against the document's directory.
    pub path: PathBuf,
    /// Whether the Field goes out as its bytes, one per element of a
    /// `Rows<Int>`, instead of in the extension's format.
    pub bytes: bool,
    /// Whether the Field is a list of operations on the files under the
    /// directory `path` (`to files "dir/"`).
    pub files: bool,
}

/// An input a Host device feeds: `input name: Type = device;`. The device
/// is a name the Host's table knows (`entelechy_documents::devices`); the
/// scene knows none.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Feed {
    /// The input's name.
    pub input: String,
    /// The device, as written.
    pub device: String,
    /// The input's type, aliases resolved: the device gives one structure.
    pub ty: String,
    /// Where the device's name is written: a fault in it is said there.
    pub at: Span,
}

/// An output a Host device takes: `output name <- source to device;`. The
/// device is a name the Host's table knows (`entelechy_documents::devices`);
/// the scene knows none.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Present {
    /// The output's name.
    pub output: String,
    /// The device, as written.
    pub device: String,
    /// Where the device's name is written: a fault in it is said there.
    pub at: Span,
}

/// A scene's file contract: inputs read from files, directories read as
/// frames, and outputs written. The session carries them out.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Files {
    /// Externals read from files, loaded and watched by the session.
    pub assets: Vec<Asset>,
    /// Externals read frame by frame from a directory: name, resolved
    /// directory, type as written, and frames per second of session time.
    pub sequences: Vec<(String, PathBuf, String, u32)>,
    /// Externals holding what the language finds wrong in the documents
    /// of a file or a directory, as text: name, resolved path. The session
    /// checks them again when one changes.
    pub checks: Vec<(String, PathBuf)>,
    /// Externals holding every file under a directory, its path and its
    /// bytes: name, resolved directory. The session reads them again when
    /// one changes, or which there are.
    pub files: Vec<(String, PathBuf)>,
    /// Externals holding what the documents of a file or a directory
    /// define, as text: name, resolved path. The session reads them again
    /// when one changes.
    pub outlines: Vec<(String, PathBuf)>,
    /// Externals a Host device feeds, the root's only: `= clipboard`,
    /// `= progress`. The session reads each again when its device changes.
    pub feeds: Vec<Feed>,
    /// The root document's file outputs, written after a committed
    /// evaluation that changed them.
    pub writes: Vec<Write>,
    /// The root document's outputs a Host device takes, one an output.
    pub presented: Vec<Present>,
    /// Font nodes, at every level: the session reads their fonts and
    /// gives each the glyphs of the characters its `codes` held when last
    /// evaluated.
    pub fonts: Vec<FontNode>,
    /// Files nodes, at every level: the session lists their directories
    /// and gives each the files its `paths` named when last evaluated.
    pub file_nodes: Vec<FilesNode>,
    /// Fields nodes, at every level: the session reads, off the frames,
    /// the Field files each node's `paths` named when last evaluated.
    pub field_nodes: Vec<FieldsNode>,
}

impl Files {
    /// The inputs device `device` feeds, by name.
    pub fn fed_by(&self, device: &str) -> Vec<String> {
        self.feeds
            .iter()
            .filter(|feed| feed.device == device)
            .map(|feed| feed.input.clone())
            .collect()
    }
}

/// A `font` node: `node g: font "x.ttf" { codes <- c.result; }`. It is
/// three externals the session fills, `glyphs`, `outlines` and `metrics`
/// in the layouts `entelechy import` writes a font's Fields in, read as
/// `g.glyphs` and the others.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FontNode {
    /// The node's id, placed.
    pub node: String,
    /// The font file, resolved against the document's directory.
    pub path: PathBuf,
    /// Where the characters wanted come from, read as last evaluated.
    pub codes: Source,
    /// Each output's port and the external that holds it.
    pub outputs: Vec<(String, String)>,
}

/// A font node's outputs, in order.
pub const FONT_OUTPUTS: [&str; 3] = ["glyphs", "outlines", "metrics"];

/// A `files` node: `node d: files "dir/" { paths <- p.result; }`. It is two
/// externals the session fills: `listing`, every file under the directory
/// that is not ignored, its path and size, and `opened`, the files `paths`
/// named when last evaluated, their bytes, in the layouts of
/// `entelechy_formats::directory`; read as `d.listing` and `d.opened`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FilesNode {
    /// The node's id, placed.
    pub node: String,
    /// The directory, resolved against the document's directory.
    pub dir: PathBuf,
    /// Where the paths wanted come from, read as last evaluated.
    pub paths: Source,
    /// Each output's port and the external that holds it.
    pub outputs: Vec<(String, String)>,
}

/// A files node's outputs, in order.
pub const FILES_OUTPUTS: [&str; 2] = ["listing", "opened"];

/// A `fields` node: `node near: Rows<Vertex> fields "chunks/" { paths <-
/// p.result; }`. It is two externals the session fills: `result`, the
/// elements of the Field files `paths` named when last evaluated that are
/// in, in the order named, and `ranges`, a row a path, where its elements
/// start in `result` and how many there are (-1 and 0 for one not in);
/// read as `near.result` and `near.ranges`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FieldsNode {
    /// The node's id, placed.
    pub node: String,
    /// The directory, resolved against the document's directory.
    pub dir: PathBuf,
    /// The type of `result`, aliases resolved: `Rows` of the element.
    pub ty: String,
    /// Where the paths wanted come from, read as last evaluated.
    pub paths: Source,
    /// Each output's port and the external that holds it.
    pub outputs: Vec<(String, String)>,
}

/// A fields node's outputs, in order.
pub const FIELDS_OUTPUTS: [&str; 2] = ["result", "ranges"];

/// A lowered document: the graph plus everything the loader must publish
/// and watch.
#[derive(Clone, Debug, PartialEq)]
pub struct Lowered {
    /// The graph.
    pub graph: Graph,
    /// The document's file contract, carried out by the session.
    pub files: Files,
    /// Inline Kernels from every level, in document order.
    pub inline: Vec<InlineKernel>,
    /// `use` targets from every level, resolved, with whether the path
    /// named a directory.
    pub uses: Vec<(PathBuf, bool)>,
    /// Sub-graph documents that were loaded, resolved.
    pub documents: Vec<PathBuf>,
}

/// An inline Kernel's text as `publish` takes it: the node's Kernel with
/// its `domain` statement and input wiring removed, graph-param defaults
/// replaced by `edits` (document byte ranges and their text), and the
/// node's id written in when it has none.
pub fn publishable_text(
    document: &str,
    kernel: &Kernel,
    id: &KernelId,
    mut edits: Vec<(Range<usize>, String)>,
) -> String {
    let Some(mut text) = document.get(kernel.range.clone()).map(str::to_owned) else {
        return String::new();
    };
    let base = kernel.range.start;
    if let Some(range) = &kernel.domain_range {
        let (a, b) = (range.start - base, range.end - base);
        // A statement alone on its line takes the line.
        let line_start = text[..a].rfind('\n').map_or(0, |i| i + 1);
        let line_end = text[b..].find('\n').map_or(text.len(), |i| b + i + 1);
        let alone = text[line_start..a].trim().is_empty() && text[b..line_end].trim().is_empty();
        let cut = if alone { line_start..line_end } else { a..b };
        edits.push((cut.start + base..cut.end + base, String::new()));
    }
    for port in &kernel.inputs {
        if let Some(range) = &port.binding_range {
            // The space before the arrow goes with it: `input x: Image;`.
            let mut start = range.start;
            while start > base && document.as_bytes()[start - 1] == b' ' {
                start -= 1;
            }
            edits.push((start..range.end, String::new()));
        }
    }
    // Later ranges first, so earlier offsets stay valid.
    edits.sort_by_key(|a| std::cmp::Reverse(a.0.start));
    for (range, replacement) in edits {
        text.replace_range(range.start - base..range.end - base, &replacement);
    }
    if kernel.id.is_none() {
        text = format!("kernel {id}{}", &text["kernel".len()..]);
    }
    text
}

/// An anonymous inline Kernel's id: document and node names, lowercased
/// with unsupported characters replaced, at version 1.
pub fn anonymous_id(document: &str, node: &str) -> KernelId {
    let segment = |text: &str| {
        let mut out: String = text
            .chars()
            .map(|c| match c.to_ascii_lowercase() {
                c @ ('a'..='z' | '0'..='9' | '_') => c,
                _ => '_',
            })
            .collect();
        if out.is_empty() || out.starts_with(|c: char| c.is_ascii_digit()) {
            out.insert(0, 'n');
        }
        out
    };
    KernelId::new(&format!("{}.{}", segment(document), segment(node)), 1)
        .expect("sanitized segments form a valid id")
}

pub(crate) fn error(span: Span, message: impl Into<String>) -> DocumentError {
    DocumentError {
        span,
        message: message.into(),
    }
}

/// A compiler's error as the document's: where the compiler placed it, else
/// at `span`, said once.
pub(crate) fn compiled(span: Span, e: entelechy_compiler::CompileError) -> DocumentError {
    match e {
        entelechy_compiler::CompileError::Semantic {
            span: placed,
            message,
            ..
        } if placed.is_placed() => error(placed, message),
        other => error(span, other.to_string()),
    }
}

/// A compiler's error in a struct another document declares, said with
/// that document and the place in it; the caller places it in the scene.
pub(crate) fn declared_elsewhere(
    structs: &[entelechy_language::StructDecl],
    e: entelechy_compiler::CompileError,
) -> Result<DocumentError, entelechy_compiler::CompileError> {
    let Some(origin) = e
        .declaration()
        .and_then(|name| structs.iter().find(|d| d.name.value == name))
        .and_then(|d| d.origin.as_ref())
    else {
        return Err(e);
    };
    let (place, message) = match &e {
        entelechy_compiler::CompileError::Semantic { span, message, .. } => {
            (*span, message.clone())
        }
        other => (Span::default(), other.to_string()),
    };
    let at = if place.is_placed() {
        format!("{}:{place}", origin.document)
    } else {
        origin.document.to_string()
    };
    Ok(error(
        Span::default(),
        format!("struct `{}` ({at}): {message}", origin.name),
    ))
}

/// A node's `domain`: a literal resolves now, an expression when the
/// node binds.
pub(crate) fn domain_spec(expr: &entelechy_language::Expr) -> Result<DomainSpec, DocumentError> {
    spec_of(domain_expr(expr)?, expr.span)
}

/// A parameter's value as a domain term, when it is a number.
pub(crate) fn number(value: &Value) -> Option<DomainExpr> {
    match value {
        Value::Int(v) => Some(DomainExpr::Int(i64::from(*v))),
        Value::Long(v) => Some(DomainExpr::Int(*v)),
        Value::Float(v) => Some(DomainExpr::Float(f64::from(*v))),
        Value::Double(v) => Some(DomainExpr::Float(*v)),
        _ => None,
    }
}

/// A domain expression as a node keeps it: an extent when constant, the
/// expression otherwise.
pub(crate) fn spec_of(domain: DomainExpr, span: Span) -> Result<DomainSpec, DocumentError> {
    if domain.is_constant() {
        let literal = domain
            .resolve(&|_| None, &|_| None, &|_| None, &|_, _| None)
            .map_err(|e| error(span, e.message))?;
        Ok(DomainSpec::Literal(literal))
    } else {
        Ok(DomainSpec::Expr(domain))
    }
}

/// A document's nodes and outputs after `times` expansion.
pub(crate) type Expanded = (
    Vec<NodeDecl>,
    Vec<(entelechy_language::Spanned<String>, SourceRef)>,
    BTreeMap<String, String>,
);

/// The most nodes one scene places, every level of `times` and sub-graph
/// placement together, bounding the loader's memory and work.
pub const MAX_PLACED: usize = 1 << 16;

/// A place in a document, as the `file:line:column` of Kernel
/// diagnostics.
pub(crate) fn written_at(path: &Path, span: entelechy_language::Span) -> String {
    format!("{}:{}:{}", path.display(), span.line, span.column)
}
