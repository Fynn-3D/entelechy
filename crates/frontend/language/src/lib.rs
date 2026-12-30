#![warn(missing_docs)]
//! Entelechy language frontend (L5).
//!
//! One grammar, two file roles: a `.ent` file holds Kernels; a `.esn`
//! file is a graph that uses libraries, declares inputs and outputs, and
//! places nodes, each referencing a Kernel by id or carrying one inline.
//!
//! ```text
//! use "kernels/";
//!
//! input photo: Image;
//!
//! node gray: image.grayscale@1 {
//!     source <- photo;
//!     amount = 1.0;
//! }
//! node trail: kernel {
//!     requires { field.read; field.write; }
//!     input current: Image <- gray.result;
//!     input previous: Image <~ trail.result from gray.result;
//!     output result: Image;
//!     compute { ... }
//! }
//!
//! output result <- trail.result;
//! ```
//!
//! Wiring sits at the consumer: `port <- source` reads this evaluation's
//! value, `port <~ source from initial` the previous commit's. A source is
//! a graph input or `node.port`.
//!
//! Kernel syntax:
//!
//! ```text
//! kernel image.grayscale@1 {
//!     requires { field.read; field.write; }
//!     input source: Image;
//!     param amount: Float = 1.0;
//!     output result: Image;
//!     fn luma(c: Vec4) -> Float {
//!         return c.r * 0.2126 + c.g * 0.7152 + c.b * 0.0722;
//!     }
//!     compute {
//!         let c = sample(source);
//!         let g = luma(c);
//!         return mix(c, vec4(g, g, g, c.a), amount);
//!     }
//! }
//! ```

pub mod doc;
mod lexer;
pub use lexer::quoted;
mod parser;
mod reach;
mod rename;
mod scope;

use std::fmt;
use std::ops::Range;

pub use entelechy_abi::names::{did_you_mean, edit_distance, nearest, suggestion};
pub use parser::{RESERVED, outline, parse, parse_document, parse_literal};
pub use reach::Reached;
pub use rename::renamed_type;
pub use scope::{Declarations, Qualified, Source, qualified, scope, written_name};

/// The version of the Kernel language and the document format.
pub const LANGUAGE_VERSION: u32 = 3;

/// `package name@version { language = N; ir = N; }`: a package manifest.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackageDecl {
    /// The package's id, `name@version`.
    pub id: Spanned<String>,
    /// The least language version it needs.
    pub language: u32,
    /// The least IR version it needs.
    pub ir: u32,
}

/// A whole file. For a `.esn` the file is the graph; for a `.ent` only
/// `kernels` is populated; a package's `package.esn` has `package`.
#[derive(Clone, Debug, PartialEq)]
pub struct Document {
    /// The package this document is the manifest of, if it is one.
    pub package: Option<PackageDecl>,
    /// Files or directories whose Kernels this document uses.
    pub uses: Vec<Use>,
    /// Top-level struct types, seen by every Kernel before its own.
    pub structs: Vec<StructDecl>,
    /// Top-level port type aliases, shared the same way.
    pub types: Vec<TypeAlias>,
    /// Top-level functions, shared the same way; one with a Field
    /// parameter is instantiated per port it is called with.
    pub functions: Vec<FnDecl>,
    /// Kernels defined at the top level, document structs already prepended.
    pub kernels: Vec<Kernel>,
    /// External images the caller supplies: `input name: Image;`.
    pub inputs: Vec<PortDecl>,
    /// Graph parameters: `param name: Type = default;`, overridable by a
    /// parent graph or the caller.
    pub params: Vec<ParamDecl>,
    /// What the graph's parameters must hold: `require name: a <= b;`.
    pub requires: Vec<RequireDecl>,
    /// Named results: `output name <- source;`.
    pub outputs: Vec<(Spanned<String>, SourceRef)>,
    /// Outputs also written to a file: `output name <- source to "file";`.
    pub writes: Vec<WriteDecl>,
    /// Outputs a Host device takes: `output name <- source to sound;`.
    pub presents: Vec<PresentDecl>,
    /// Nodes in document order.
    pub nodes: Vec<NodeDecl>,
}

/// Where each statement of a document sits in its text: what an edit
/// names and the bytes it replaces.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Outline {
    /// Top-level statements in document order.
    pub statements: Vec<Statement>,
}

/// One top-level statement: its kind, the name it declares, and its bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Statement {
    /// What it declares.
    pub kind: StatementKind,
    /// The name it declares as written (a `use`'s path, a Kernel's id);
    /// empty for `package`.
    pub name: String,
    /// From its first token to its last, the `;` or `}` included.
    pub range: Range<usize>,
    /// A reference node's block of members.
    pub block: Option<NodeBlock>,
}

/// The kinds of top-level statement.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StatementKind {
    /// `use "path";`
    Use,
    /// `package name@version { ... }`
    Package,
    /// `struct Name { ... }`
    Struct,
    /// `type Name = ...;`
    Type,
    /// `fn name(...) { ... }`
    Fn,
    /// `kernel id@version { ... }`
    Kernel,
    /// `input name: Type ...;`
    Input,
    /// `param name: Type = value;`
    Param,
    /// `require name: condition;`
    Require,
    /// `output name <- source ...;`
    Output,
    /// `node name: ...`
    Node,
}

impl StatementKind {
    /// The keyword that begins it.
    pub fn keyword(self) -> &'static str {
        match self {
            Self::Use => "use",
            Self::Package => "package",
            Self::Struct => "struct",
            Self::Type => "type",
            Self::Fn => "fn",
            Self::Kernel => "kernel",
            Self::Input => "input",
            Self::Param => "param",
            Self::Require => "require",
            Self::Output => "output",
            Self::Node => "node",
        }
    }
}

/// Where a node's `{ ... }` and the members in it were written.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NodeBlock {
    /// The byte of its `{`.
    pub open: usize,
    /// The byte of its `}`.
    pub close: usize,
    /// Its members in order.
    pub members: Vec<NodeMemberAt>,
}

/// Where one member of a node's block was written.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NodeMemberAt {
    /// The parameter or port it sets or wires.
    pub name: String,
    /// From its first token to its `;`.
    pub range: Range<usize>,
}

/// `to name` after an output, a bare name: the Host device its Field goes
/// to. The language knows no device; the Host's table of them does
/// (`entelechy_documents::devices`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PresentDecl {
    /// The output presented.
    pub output: String,
    /// The device, as written.
    pub device: Spanned<String>,
}

/// `to "file"`, `to bytes "file"` or `to files "dir/"` after an output:
/// the file, relative to the document, the output's Field is written to,
/// or the directory its operations act in.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WriteDecl {
    /// The output written.
    pub output: String,
    /// The file.
    pub path: Spanned<String>,
    /// Written as bytes, one per `Rows<Int>` element; otherwise in the
    /// format the file's extension names.
    pub bytes: bool,
    /// The Field is a list of operations on the files under the directory
    /// `path`: each written, removed or renamed.
    pub files: bool,
}

impl Document {
    /// Every source reference the document writes, in no set order: node
    /// wiring, inline Kernel inputs, outputs and input fallbacks. Where a
    /// reference found wanting after lowering is found again.
    pub fn source_refs(&self) -> Vec<&SourceRef> {
        let mut refs = Vec::new();
        for node in &self.nodes {
            for member in &node.members {
                match member {
                    NodeMember::Bind(_, source) => refs.push(source),
                    NodeMember::Previous {
                        source, initial, ..
                    } => refs.extend([source, initial]),
                    NodeMember::Set(..) | NodeMember::Carry(..) => {}
                }
            }
            if let NodeKind::Inline(kernel) = &node.kind {
                for input in &kernel.inputs {
                    match &input.binding {
                        Some(BindingDecl::Now(source)) => refs.push(source),
                        Some(BindingDecl::Previous {
                            source, initial, ..
                        }) => refs.extend([source, initial]),
                        None => {}
                    }
                }
            }
        }
        refs.extend(self.outputs.iter().map(|(_, source)| source));
        refs.extend(
            self.inputs
                .iter()
                .filter_map(|input| input.otherwise.as_ref()),
        );
        refs
    }

    /// Puts the declarations a document's `use` items bring in (see
    /// [`scope`]) in front of every Kernel's own and its document's, the
    /// Kernel's own the innermost: see [`scope::resolve`].
    pub fn resolve(&mut self, used: (&[StructDecl], &[TypeAlias], &[FnDecl])) {
        scope::resolve(self, used);
    }

    /// Each name this document writes qualified by a package
    /// (`random::fbm2`) written by the name the declaration it
    /// reaches holds, as [`scope`] found it: done before its functions are
    /// checked or it is resolved.
    pub fn unqualify(&mut self, qualified: &Qualified) {
        scope::unqualify(self, qualified);
    }
}

/// The declarations a Kernel holds, by the names it knows them by: its
/// own, its document's, and those it inherits, each of these knowing
/// where it was written.
#[derive(Clone, Copy, Debug)]
pub struct Held<'a> {
    /// Its functions.
    pub functions: &'a [FnDecl],
    /// Its structs.
    pub structs: &'a [StructDecl],
    /// Its types.
    pub types: &'a [TypeAlias],
}

impl<'a> Held<'a> {
    /// What `kernel` holds.
    pub fn of(kernel: &'a Kernel) -> Self {
        Self {
            functions: &kernel.functions,
            structs: &kernel.structs,
            types: &kernel.types,
        }
    }

    /// Where the declaration the Kernel knows as `name` was written, when
    /// another document than the Kernel's; an instance of a function taking
    /// a Field is named for its function, `name<binding>`.
    pub fn origin_of(&self, name: &str) -> Option<&'a Origin> {
        let name = name.split('<').next().unwrap_or(name);
        self.functions
            .iter()
            .find(|d| d.name.value == name)
            .map(|d| &d.origin)
            .or_else(|| {
                self.structs
                    .iter()
                    .find(|d| d.name.value == name)
                    .map(|d| &d.origin)
            })
            .or_else(|| {
                self.types
                    .iter()
                    .find(|d| d.name.value == name)
                    .map(|d| &d.origin)
            })
            .and_then(Option::as_ref)
    }

    /// `text` with each name the Kernel knows an inherited declaration by
    /// written as that declaration was written, and each name a document
    /// does not see ([`written_name`]) as it wrote it.
    pub fn written(&self, text: &str) -> String {
        let renamed = self
            .functions
            .iter()
            .map(|d| (&d.name.value, &d.origin))
            .chain(self.structs.iter().map(|d| (&d.name.value, &d.origin)))
            .chain(self.types.iter().map(|d| (&d.name.value, &d.origin)))
            .filter_map(|(name, origin)| Some((name, &origin.as_ref()?.name)))
            .filter(|(name, written)| name != written);
        let mut out = text.to_owned();
        for (name, written) in renamed {
            for end in ['`', '<'] {
                out = out.replace(&format!("`{name}{end}"), &format!("`{written}{end}"));
            }
        }
        out.replace("@`", "`")
    }
}

/// What a document declares itself, which a name it uses reaches before
/// any used document's declaration of the name.
#[derive(Clone, Copy, Debug)]
pub struct Own<'a> {
    /// Its functions.
    pub functions: &'a [FnDecl],
    /// Its structs.
    pub structs: &'a [StructDecl],
    /// Its types.
    pub types: &'a [TypeAlias],
    /// The document, whose own code says which names it reaches for
    /// ([`Document::mentions`]); none, and every name is taken as
    /// mentioned.
    pub document: Option<&'a Document>,
}

impl<'a> Own<'a> {
    /// What `document` declares itself.
    pub fn of(document: &'a Document) -> Self {
        Self {
            functions: &document.functions,
            structs: &document.structs,
            types: &document.types,
            document: Some(document),
        }
    }
}

/// `use "path";`: a file of Kernels, or a directory when it ends with `/`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Use {
    /// The path as written, relative to the document.
    pub path: Spanned<String>,
}

/// `node name: kernel@1 { ... }` or `node name: kernel [id@1] { ... }`.
#[derive(Clone, Debug, PartialEq)]
pub struct NodeDecl {
    /// Node name.
    pub name: Spanned<String>,
    /// What the node executes.
    pub kind: NodeKind,
    /// Members of a reference node's block; empty for an inline Kernel,
    /// which wires on its `input` lines.
    pub members: Vec<NodeMember>,
}

/// How a node gets its Kernel.
#[derive(Clone, Debug, PartialEq)]
pub enum NodeKind {
    /// A published Kernel, by id as written.
    Reference(Spanned<String>),
    /// A Kernel written in place, published under its id if it has one;
    /// the loader names an anonymous one after the document and node.
    Inline(Box<Kernel>),
    /// Another `.esn` document as a node: `node fx: graph "path";`, wired
    /// and set like a Kernel.
    SubGraph(Spanned<String>),
    /// A filled Field of a type: zeros, or `value = 0.5;`; its element a
    /// scalar or vector, or an alias of one.
    Fill(Spanned<String>),
    /// A font file's glyphs as the Host reads them: `node g: font
    /// "x.ttf" { codes <- c.result; }`, its outputs `glyphs`, `outlines`
    /// and `metrics` for the characters `codes` holds.
    Font(Spanned<String>),
    /// A directory's files as the Host lists and reads them: `node d:
    /// files "dir/" { paths <- p.result; }`, its outputs `listing` (every
    /// file's path and size) and `opened` (the files `paths` names).
    Files(Spanned<String>),
    /// A directory's Field files of one element as the Host reads them
    /// off the frames: `node near: Rows<Vertex> fields "chunks/" { paths
    /// <- p.result; }`, its outputs `result` (the files `paths` names that
    /// are in, their elements in the order named) and `ranges` (where
    /// each path's are).
    Fields {
        /// The type its `result` is, as written.
        ty: Spanned<String>,
        /// The directory.
        dir: Spanned<String>,
    },
    /// Reverse-mode automatic differentiation over the active single-frame
    /// subgraph: `node g: grad { of <- loss.result; wrt <- weights.result; }`.
    Grad,
}

/// One line inside a reference node's block.
#[derive(Clone, Debug, PartialEq)]
pub enum NodeMember {
    /// `name = expr;`: a parameter value, or the reserved `domain`.
    Set(Spanned<String>, Expr),
    /// `port <- source;`
    Bind(Spanned<String>, SourceRef),
    /// `carry port <- output;`: with `times = N;`, each time after the
    /// first reads the previous time's output.
    Carry(Spanned<String>, Spanned<String>),
    /// `port <~ source from initial [migrate kernel.id@v];`
    Previous {
        /// The port.
        port: Spanned<String>,
        /// The node output read from the last commit.
        source: SourceRef,
        /// What feeds the port before the first commit.
        initial: SourceRef,
        /// The Kernel (`id@version`) that migrates committed state into
        /// this port's layout when the layouts differ.
        migration: Option<Spanned<String>>,
    },
}

/// Wiring attached to an inline Kernel's `input` line.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BindingDecl {
    /// `<- source`
    Now(SourceRef),
    /// `<~ source from initial [migrate kernel.id@v]`
    Previous {
        /// The node output read from the last commit.
        source: SourceRef,
        /// What feeds the port before the first commit.
        initial: SourceRef,
        /// The Kernel (`id@version`) that migrates committed state into
        /// this port's layout when the layouts differ.
        migration: Option<Spanned<String>>,
    },
}

/// `name` (a graph input) or `node.port`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SourceRef {
    /// The node, when the reference is `node.port`.
    pub node: Option<String>,
    /// The graph input name or the port.
    pub name: String,
    /// Where it was written.
    pub span: Span,
}

/// A position in the source, 1-based; line 0 (the default) is no place,
/// for what belongs to the document as a whole.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Span {
    /// Line number.
    pub line: u32,
    /// Column number in characters.
    pub column: u32,
}

impl Span {
    /// Whether it names a place in the source.
    pub fn is_placed(self) -> bool {
        self.line > 0
    }
}

impl fmt::Display for Span {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{}", self.line, self.column)
    }
}

/// A value with the position it came from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Spanned<T> {
    /// The value.
    pub value: T,
    /// Where it was written.
    pub span: Span,
}

/// A declarative compile-time metadata annotation on a Kernel, parameter, or port:
/// `@tool`, `@color`, `@range(1, 8)`, `@param(widget = "icons", min = 1, max = 8)`.
///
/// Annotations carry structured UI, tool, or catalog metadata and are stripped
/// before IR lowering, adding zero runtime, backend, or exported-capsule overhead.
#[derive(Clone, Debug, PartialEq)]
pub struct Annotation {
    /// Annotation name without the leading `@` (e.g. `"tool"`, `"param"`, `"color"`).
    pub name: Spanned<String>,
    /// Optional positional or `key = value` literal arguments inside `(...)`.
    pub args: Vec<AnnotationArg>,
    /// Byte range covering `@name` through the closing `)` if present.
    pub range: Range<usize>,
}

/// One argument inside an [`Annotation`]: positional (`1`, `"icons"`) or named (`min = 1`).
#[derive(Clone, Debug, PartialEq)]
pub struct AnnotationArg {
    /// Argument name (`min` in `min = 1`), or `None` for positional arguments.
    pub key: Option<Spanned<String>>,
    /// Constant literal value.
    pub value: AnnotationValue,
}

/// Constant literal value permitted inside an [`Annotation`].
#[derive(Clone, Debug, PartialEq)]
pub enum AnnotationValue {
    /// Quoted string literal (`"icons"`, `"pixel"`).
    Str(String),
    /// Bare identifier (`icons`, `color`).
    Ident(String),
    /// Signed integer literal (`1`, `-4`).
    Int(i64),
    /// Floating-point literal (`0.5`, `-1.0`).
    Float(f64),
    /// Boolean literal (`true`, `false`).
    Bool(bool),
}

/// A parsed Kernel.
#[derive(Clone, Debug, PartialEq)]
pub struct Kernel {
    /// Byte range of the whole `kernel ... }` item in its document (including
    /// any leading `@...` annotations).
    pub range: Range<usize>,
    /// Declarative `@...` annotations attached to this Kernel.
    pub annotations: Vec<Annotation>,
    /// The raw id text, e.g. `image.grayscale@1`; `None` for an anonymous
    /// inline Kernel.
    pub id: Option<Spanned<String>>,
    /// `domain = expr;`, allowed only in an inline node Kernel.
    pub domain: Option<Expr>,
    /// Byte range of the `domain = expr;` statement in its document.
    pub domain_range: Option<Range<usize>>,
    /// Declared capability names.
    pub requires: Vec<Spanned<String>>,
    /// `budget N;`: the loop iterations an element may run.
    pub budget: Option<Spanned<u32>>,
    /// Inputs in declaration order.
    pub inputs: Vec<PortDecl>,
    /// Parameters in declaration order.
    pub params: Vec<ParamDecl>,
    /// Outputs in declaration order.
    pub outputs: Vec<PortDecl>,
    /// Memories in declaration order: `memory ram: Rows<Int>;`, a port an
    /// ordered Kernel reads and writes step by step.
    pub memories: Vec<PortDecl>,
    /// Struct types in declaration order.
    pub structs: Vec<StructDecl>,
    /// Port type aliases in declaration order.
    pub types: Vec<TypeAlias>,
    /// Helper functions in declaration order.
    pub functions: Vec<FnDecl>,
    /// `over name`: the input a scan, scatter, prefix or reduction walks,
    /// one body run per element of it, after its mode's word.
    pub over: Option<Spanned<String>>,
    /// The per-element body.
    pub compute: Block,
    /// `merge(a, b) { ... }`: a reduction's fold of two results.
    pub merge: Option<MergeDecl>,
    /// `scan over input with name = init { ... }`: a scan's value carried through
    /// the elements in order.
    pub carry: Option<CarryDecl>,
    /// `scatter over input into base with combine { ... }`: a scatter,
    /// whose `compute` yields an address and a value per walked element.
    pub scatter: Option<ScatterDecl>,
    /// `prefix over input with combine { ... }`: a prefix fold.
    pub prefix: Option<PrefixDecl>,
    /// `group N { ... }`: elements in groups of `N` that hand each other
    /// values through `exchange`.
    pub group: Option<GroupDecl>,
    /// Compile-time `require <expr>;` preconditions (`(source_text, parsed_expr)`).
    pub contract_requires: Vec<(Spanned<String>, Expr)>,
    /// Compile-time `ensure <expr>;` postconditions / invariants (`(source_text, parsed_expr)`).
    pub contract_ensures: Vec<(Spanned<String>, Expr)>,
}

/// `group N { ... }`: how many elements a group holds, each a lane of it,
/// `lane()` its place, `exchange(v, k)` lane `k`'s `v` at that point.
#[derive(Clone, Debug, PartialEq)]
pub struct GroupDecl {
    /// The lanes in a group, 1 to 256.
    pub size: Spanned<u32>,
    /// Where `group` was written.
    pub span: Span,
}

/// `prefix with combine { ... }`: the rule an element's value meets
/// everything before it with.
#[derive(Clone, Debug, PartialEq)]
pub struct PrefixDecl {
    /// `sum`, `min`, or `max`.
    pub combine: Spanned<String>,
    /// Where `prefix` was written.
    pub span: Span,
}

/// `scatter over input into base with combine { ... }`.
#[derive(Clone, Debug, PartialEq)]
pub struct ScatterDecl {
    /// The input port the output starts from.
    pub into: Spanned<String>,
    /// `sum`, `min`, `max`, or `last`.
    pub combine: Spanned<String>,
    /// Where `scatter` was written.
    pub span: Span,
}

/// The carried value of a scan.
#[derive(Clone, Debug, PartialEq)]
pub struct CarryDecl {
    /// Name of the carried value inside the body.
    pub name: Spanned<String>,
    /// Its value before the first element; evaluated once.
    pub init: Expr,
    /// Where `scan` was written.
    pub span: Span,
}

/// `merge(a, b) { ... }`: the fold of a reduce Kernel. Both arguments and
/// the result have the output's element type.
#[derive(Clone, Debug, PartialEq)]
pub struct MergeDecl {
    /// Name of the first value.
    pub a: Spanned<String>,
    /// Name of the second value.
    pub b: Spanned<String>,
    /// Body yielding the merged value.
    pub body: Block,
    /// Where `merge` was written.
    pub span: Span,
}

/// If `param` is a `const` generic parameter (`"const N"`), returns its name (`"N"`).
pub fn const_generic_name(param: &str) -> Option<&str> {
    param.strip_prefix("const ").map(str::trim)
}

/// `type Name<T, const N> = Shape<Element>;` or `type Name<T> = enum { ... };`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TypeAlias {
    /// Alias name; must start with an uppercase letter.
    pub name: Spanned<String>,
    /// Optional type and `const` generic parameters (`T`, `const N`).
    pub generics: Vec<Spanned<String>>,
    /// The port type or enum summary it stands for, as written.
    pub target: Spanned<String>,
    /// Structured variants when any enum variant carries a payload; `None`
    /// for unit-only enums (which lower to `Type::Int`) and port aliases.
    pub payload_enum: Option<Vec<EnumVariantDecl>>,
    /// Where it was written, when another document than the Kernel's.
    pub origin: Option<Origin>,
}

/// One variant of a payloaded `enum` declaration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EnumVariantDecl {
    /// Variant name; starts with an uppercase letter.
    pub name: Spanned<String>,
    /// Discriminant tag (`0, 1, 2, ...`).
    pub tag: i32,
    /// Payload carried by this variant.
    pub payload: EnumPayload,
}

/// Payload shape of a variant in a payloaded `enum`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EnumPayload {
    /// Unit variant with no payload (`Miss`).
    Unit,
    /// Positional tuple payload (`Circle(Float)`, `Box(Vec2, Float)`).
    Tuple(Vec<Spanned<String>>),
    /// Named struct payload (`Node { id: Int; dist: Float; }`).
    Struct(Vec<(Spanned<String>, Spanned<String>)>),
}

/// Where a declaration a Kernel inherits was written: the document, as the
/// loader names it, and the name it was written with, which the Kernel may
/// know it by under another.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Origin {
    /// The document it is written in.
    pub document: std::sync::Arc<str>,
    /// The name it is written with.
    pub name: String,
}

impl TypeAlias {
    /// The variants a unit-only `enum` names, in order, each with its number;
    /// `None` for a port type or payloaded `enum`.
    pub fn variants(&self) -> Option<Vec<(&str, i32)>> {
        if self.payload_enum.is_some() {
            return None;
        }
        let inner = self
            .target
            .value
            .strip_prefix("enum {")?
            .strip_suffix('}')?;
        inner
            .split(',')
            .map(|variant| {
                let (name, number) = variant.split_once('=')?;
                Some((name.trim(), number.trim().parse().ok()?))
            })
            .collect()
    }

    /// Formats a payloaded enum's variants as a canonical `enum { ... }` summary.
    pub(crate) fn format_payload_enum(variants: &[EnumVariantDecl]) -> String {
        let parts: Vec<String> = variants
            .iter()
            .map(|v| match &v.payload {
                EnumPayload::Unit => format!("{} = {}", v.name.value, v.tag),
                EnumPayload::Tuple(tys) => {
                    let inner: Vec<&str> = tys.iter().map(|t| t.value.as_str()).collect();
                    format!("{}({}) = {}", v.name.value, inner.join(", "), v.tag)
                }
                EnumPayload::Struct(fields) => {
                    let inner: Vec<String> = fields
                        .iter()
                        .map(|(n, t)| format!("{}: {}", n.value, t.value))
                        .collect();
                    format!("{} {{ {} }} = {}", v.name.value, inner.join("; "), v.tag)
                }
            })
            .collect();
        format!("enum {{ {} }}", parts.join(", "))
    }

    /// Retypes all payload field types of a payloaded enum with `rename`.
    pub(crate) fn retyped_payload(
        &self,
        rename: &dyn Fn(&str) -> Option<String>,
    ) -> Option<Vec<EnumVariantDecl>> {
        let variants = self.payload_enum.as_ref()?;
        let retype = |ty: &Spanned<String>| Spanned {
            value: renamed_type(&ty.value, rename),
            span: ty.span,
        };
        Some(
            variants
                .iter()
                .map(|v| EnumVariantDecl {
                    name: v.name.clone(),
                    tag: v.tag,
                    payload: match &v.payload {
                        EnumPayload::Unit => EnumPayload::Unit,
                        EnumPayload::Tuple(tys) => {
                            EnumPayload::Tuple(tys.iter().map(retype).collect())
                        }
                        EnumPayload::Struct(fields) => EnumPayload::Struct(
                            fields.iter().map(|(n, t)| (n.clone(), retype(t))).collect(),
                        ),
                    },
                })
                .collect(),
        )
    }

    /// Visits every type string referenced by payload variants.
    pub(crate) fn visit_payload_types<'a>(&'a self, mut seen: impl FnMut(&'a str)) {
        let Some(variants) = &self.payload_enum else {
            return;
        };
        for v in variants {
            match &v.payload {
                EnumPayload::Unit => {}
                EnumPayload::Tuple(tys) => {
                    for ty in tys {
                        seen(&ty.value);
                    }
                }
                EnumPayload::Struct(fields) => {
                    for (_, ty) in fields {
                        seen(&ty.value);
                    }
                }
            }
        }
    }
}

/// `struct Name<T, const N> { field: Type; ... }`
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StructDecl {
    /// Struct name; must start with an uppercase letter.
    pub name: Spanned<String>,
    /// Optional type and `const` generic parameters (`T`, `const N`).
    pub generics: Vec<Spanned<String>>,
    /// Fields as `(name, type)`; an array type is written `[Type; N]`.
    pub fields: Vec<(Spanned<String>, Spanned<String>)>,
    /// Where it was written, when another document than the Kernel's.
    pub origin: Option<Origin>,
}

/// `input name: Type;` or `output name: Type;`, with wiring on inline
/// Kernel inputs: `input name: Type <- source;`.
#[derive(Clone, Debug, PartialEq)]
pub struct PortDecl {
    /// Declarative `@...` annotations attached to this port.
    pub annotations: Vec<Annotation>,
    /// Port name.
    pub name: Spanned<String>,
    /// Type name as written.
    pub ty: Spanned<String>,
    /// Wiring, only on inline Kernel inputs.
    pub binding: Option<BindingDecl>,
    /// Document inputs only: a file read, `= "atlas.ppm"`.
    pub file: Option<Spanned<String>>,
    /// Document inputs only: text held as character codes, `= text "ENTELECHY"`.
    pub text: Option<Spanned<String>>,
    /// Document inputs only: a directory read frame by frame,
    /// `= frames "clip/" at 30`.
    pub frames: Option<FramesDecl>,
    /// Document inputs only: a file read as bytes, one per element,
    /// `= bytes "level.bin"`.
    pub bytes: Option<Spanned<String>>,
    /// Document inputs only: what the language finds wrong in the
    /// documents of a file or a directory, as text, `= checks "src/"`.
    pub checks: Option<Spanned<String>>,
    /// Document inputs only: every file under a directory, its path and
    /// its bytes, `= files "project/"`.
    pub files: Option<Spanned<String>>,
    /// Document inputs only: what the documents of a file or a directory
    /// define, as text, `= outline "src/"`.
    pub outline: Option<Spanned<String>>,
    /// Document inputs only: a Host device it reads, a bare name after `=`
    /// (`= clipboard`, `= progress`). The language knows no device; the
    /// Host's table does (`entelechy_documents::devices`).
    pub device: Option<Spanned<String>>,
    /// What a file input reads while its file is unreadable:
    /// `... else fresh.result`.
    pub otherwise: Option<SourceRef>,
    /// Byte range of the wiring (`<- source`, `<~ source from initial`)
    /// in the document.
    pub binding_range: Option<Range<usize>>,
}

/// `frames "dir/" at N`: a directory's files in name order, one per frame
/// at `rate` frames per second of session time.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FramesDecl {
    /// The directory, as written.
    pub dir: Spanned<String>,
    /// Frames a second.
    pub rate: u32,
}

/// `require name: condition;`: a comparison of counts over the graph's
/// parameters and the window, which must hold for the graph to run.
#[derive(Clone, Debug, PartialEq)]
pub struct RequireDecl {
    /// Its name.
    pub name: Spanned<String>,
    /// The comparison as written.
    pub condition: Expr,
}

/// `param name: Type = default;`
#[derive(Clone, Debug, PartialEq)]
pub struct ParamDecl {
    /// Declarative `@...` annotations attached to this parameter.
    pub annotations: Vec<Annotation>,
    /// Parameter name.
    pub name: Spanned<String>,
    /// Type name as written.
    pub ty: Spanned<String>,
    /// Default value expression.
    pub default: Expr,
    /// Byte range of the default expression in the document.
    pub default_range: Range<usize>,
}

/// `fn name<T, const N>(arg: Type, ...) -> Type [requires e] [ensures e] { ... }`
#[derive(Clone, Debug, PartialEq)]
pub struct FnDecl {
    /// Function name.
    pub name: Spanned<String>,
    /// Type and `const` parameters as written, `fn twice<T>(v: T) -> T` or `fn sum<const N>(...)`.
    pub generics: Vec<Spanned<String>>,
    /// Arguments as `(name, type)`.
    pub args: Vec<(Spanned<String>, Spanned<String>)>,
    /// Return type name as written.
    pub ret: Spanned<String>,
    /// Compile-time `requires <expr>` preconditions (`(source_text, parsed_expr)`).
    pub requires: Vec<(Spanned<String>, Expr)>,
    /// Compile-time `ensures <expr>` postconditions (`(source_text, parsed_expr)`).
    pub ensures: Vec<(Spanned<String>, Expr)>,
    /// Body, shared: every Kernel that inherits the function holds the
    /// one body.
    pub body: std::sync::Arc<Block>,
    /// Where it was written, when another document than the Kernel's.
    pub origin: Option<Origin>,
}

/// How deep an expression or block may nest, counting enclosing nodes and
/// chained operators (`a + b + c` is three deep at `c`). A deeper document
/// is refused with an error, so no Kernel can exhaust the compiling
/// thread's stack.
pub const MAX_NESTING: usize = 256;

/// The stack of a thread that reads or compiles a document: room for a
/// tree [`MAX_NESTING`] deep through every recursive pass, in a debug
/// build too. Reserved, committed only as touched.
pub const DEEP_STACK: usize = 256 << 20;

thread_local! {
    /// Whether this thread is one [`on_a_deep_stack`] made.
    static DEEP: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Runs `work` on a thread with [`DEEP_STACK`] of stack and waits for it;
/// runs it here when this thread is one already or none can be spawned.
/// Reading and compiling go through here, so the nesting limit is the
/// same whichever thread asks.
pub fn on_a_deep_stack<T: Send>(work: impl FnOnce() -> T + Send) -> T {
    if DEEP.with(std::cell::Cell::get) {
        return work();
    }
    let mut work = Some(work);
    let spawned = std::thread::scope(|scope| {
        let work = &mut work;
        std::thread::Builder::new()
            .name("entelechy-compile".into())
            .stack_size(DEEP_STACK)
            .spawn_scoped(scope, move || {
                DEEP.with(|deep| deep.set(true));
                (work.take().expect("run once"))()
            })
            .map(|handle| {
                handle
                    .join()
                    .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
            })
            .ok()
    });
    match spawned {
        Some(done) => done,
        None => (work.take().expect("not run"))(),
    }
}

/// `let` bindings ending in a result, written `return expr;` or as a tail
/// expression, in any block.
#[derive(Clone, Debug, PartialEq)]
pub struct Block {
    /// Bindings in order.
    pub lets: Vec<(Spanned<String>, Expr)>,
    /// The resulting expression.
    pub result: Expr,
}

/// Binary operators.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BinaryOp {
    /// `+`
    Add,
    /// `-`
    Sub,
    /// `*`
    Mul,
    /// `/`
    Div,
    /// `%`: the remainder, truncated like `/`
    Rem,
    /// `<`
    Less,
    /// `<=`
    LessEqual,
    /// `>`
    Greater,
    /// `>=`
    GreaterEqual,
    /// `==`
    Equal,
    /// `!=`
    NotEqual,
    /// `&&`
    And,
    /// `||`
    Or,
    /// `&` on integers
    BitAnd,
    /// `|` on integers
    BitOr,
    /// `^` on integers
    BitXor,
    /// `<<` on integers
    Shl,
    /// `>>` on integers, arithmetic
    Shr,
    /// `>>>` on integers, logical
    Ushr,
}

/// An expression.
#[derive(Clone, Debug, PartialEq)]
pub struct Expr {
    /// The expression.
    pub kind: ExprKind,
    /// Where it starts.
    pub span: Span,
}

/// Expression forms.
#[derive(Clone, Debug, PartialEq)]
pub enum ExprKind {
    /// A float literal such as `1.0`, exact as written: a `Float`, or a
    /// `Double` where one is wanted.
    Float(f64),
    /// An integer literal such as `8`: an `Int`, or a `Long` where one
    /// is wanted or the value needs 64 bits.
    Int(i64),
    /// A float literal written with `d`, such as `0.1d`: a `Double`.
    Double(f64),
    /// An integer literal written with `l`, such as `8l`: a `Long`.
    Long(i64),
    /// `true` or `false`.
    Bool(bool),
    /// A reference to an input, parameter, argument, or binding.
    Name(String),
    /// A call to a builtin, intrinsic, or helper function.
    Call(String, Vec<Expr>),
    /// Component access such as `c.r`, or a struct field such as `hit.distance`.
    Member(Box<Expr>, String),
    /// `[a, b, c]`: an array of the listed elements, all of one type.
    Array(Vec<Expr>),
    /// `[value; n]`: an array of `n` copies of a value (`n` is a literal or `const N`).
    Repeat(Box<Expr>, Spanned<ArrayCount>),
    /// `[each n { body }]`: an array built element by element, the body
    /// run once per element with `index()` its position.
    Each(Spanned<ArrayCount>, Box<Block>),
    /// `array[index]`: the element at an `Int` index, clamped into the
    /// array; a literal index is checked when compiled.
    Subscript(Box<Expr>, Box<Expr>),
    /// `Name { field: expr, ..base }`.
    Struct {
        /// The struct name.
        name: Spanned<String>,
        /// The value supplying unlisted fields.
        base: Option<Box<Expr>>,
        /// Listed fields.
        fields: Vec<(Spanned<String>, Expr)>,
    },
    /// `{ name: expr, ... }`: each output once by name, the result of a
    /// multi-output Kernel's `compute`.
    Record(Vec<(Spanned<String>, Expr)>),
    /// Negation.
    Neg(Box<Expr>),
    /// Logical not.
    Not(Box<Expr>),
    /// Binary arithmetic, comparison, or logic.
    Binary(BinaryOp, Box<Expr>, Box<Expr>),
    /// `if condition { then } else { otherwise }`.
    If {
        /// The condition.
        condition: Box<Expr>,
        /// Block taken when the condition holds.
        then: Box<Block>,
        /// Block taken otherwise.
        otherwise: Box<Block>,
    },
    /// `match value { 1 => a, 2 | 3 => { ... }, _ => b }` on an `Int`, or
    /// `match phase { Phase.Idle => a, Phase.Walk => b }` naming an enum's
    /// variants.
    Match {
        /// The `Int` matched.
        scrutinee: Box<Expr>,
        /// The arms in order, each with the values it takes.
        arms: Vec<MatchArm>,
        /// The `_` arm; none where every arm names variants.
        otherwise: Option<Box<Block>>,
    },
    /// `(a, b)` or `(a, b, c)`: a fixed-size tuple value.
    Tuple(Vec<Expr>),
    /// `var name [: Type] = value;`: a block-local mutable SSA binding.
    VarDecl {
        /// Binding name.
        name: Spanned<String>,
        /// Optional explicit type annotation.
        ty: Option<Spanned<String>>,
        /// Initial value expression.
        value: Box<Expr>,
    },
    /// `(expr : Type)` produced by `let name: Type = expr;`.
    Typed(Box<Expr>, Spanned<String>),
    /// `target = value;` or `target op= value;` on a mutable `var` binding.
    Assign {
        /// Destination variable and optional `.field`/`.0`/`[index]` path.
        target: AssignTarget,
        /// Optional compound operator (`+`, `-`, `*`, `/`).
        op: Option<BinaryOp>,
        /// Right-hand value expression.
        value: Box<Expr>,
    },
    /// `break expr;` in an expression loop or `break;` in a statement loop.
    Break(Option<Box<Expr>>),
    /// Fallthrough of a statement-level `if` arm that gives no value:
    /// execution continues past the `if`.
    Fall,
    /// A statement-level `if` whose branches may exit the enclosing block
    /// early on some paths and fall through to `after` on the rest.
    Guard {
        /// The `if` / `else if` / `else` tree whose paths end in an early
        /// exit (`return` or `break`) or [`ExprKind::Fall`].
        branch: Box<Block>,
        /// The rest of the enclosing block, run on paths that reach
        /// [`ExprKind::Fall`].
        after: Box<Block>,
    },
    /// `loop count with name = init until done { body }` or multi-carry
    /// `loop count with (a = init_a, b = init_b) until done { body }`.
    Loop {
        /// The iteration count, an `Int` read once before the loop.
        count: Box<Expr>,
        /// Name of the first carried value inside `until` and `body`.
        name: Spanned<String>,
        /// Initial value of the first carried binding.
        init: Box<Expr>,
        /// Additional carried `(name, init)` pairs for multi-carry loops.
        more: Vec<(Spanned<String>, Expr)>,
        /// Optional exit test evaluated before each iteration.
        until: Option<Box<Expr>>,
        /// The body, yielding the next carried value (or tuple).
        body: Box<Block>,
    },
    /// `loop count [until done] { ... }`: statement-level loop threading
    /// mutated outer `var` bindings automatically into `Op::Loop`.
    StmtLoop {
        /// The iteration count, an `Int` read once before the loop.
        count: Box<Expr>,
        /// Optional exit test evaluated before each iteration.
        until: Option<Box<Expr>>,
        /// Statement body (`Fall` or `Break(None)` paths).
        body: Box<Block>,
    },
    /// `Enum.Variant(a, b)`: constructs a tuple-payloaded enum variant.
    VariantTuple {
        /// Enum type name.
        enum_name: Spanned<String>,
        /// Variant name.
        variant: Spanned<String>,
        /// Positional payload expressions.
        args: Vec<Expr>,
    },
    /// `Enum.Variant { field: expr, ... }`: constructs a struct-payloaded enum variant.
    VariantStruct {
        /// Enum type name.
        enum_name: Spanned<String>,
        /// Variant name.
        variant: Spanned<String>,
        /// Named payload field expressions.
        fields: Vec<(Spanned<String>, Expr)>,
    },
    /// `|x, y| expr` or `|x: Float| { ... }`: non-escaping compile-time lambda
    /// specialized at call sites taking a `fn(...) -> ...` parameter.
    Lambda {
        /// Parameter names with optional explicit type annotations.
        params: Vec<(Spanned<String>, Option<Spanned<String>>)>,
        /// Lambda body block.
        body: Box<Block>,
    },
}

/// Compile-time array count: either a positive integer literal or a `const`
/// generic parameter name (`const N`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ArrayCount {
    /// Positive integer literal count (`4`).
    Literal(u32),
    /// Const generic parameter name (`N`).
    Const(String),
}

/// Assignment destination: a mutable `var` root followed by optional
/// field, tuple-index, or array-index projection steps.
#[derive(Clone, Debug, PartialEq)]
pub struct AssignTarget {
    /// Root mutable variable name.
    pub root: Spanned<String>,
    /// Projection steps from the root to the mutated leaf.
    pub steps: Vec<AssignStep>,
}

/// One projection step in an [`AssignTarget`].
#[derive(Clone, Debug, PartialEq)]
pub enum AssignStep {
    /// Struct field, vector component, or tuple element index (`.x`, `.0`).
    Field(Spanned<String>),
    /// Array, vector, or matrix subscript (`[index]`).
    Index(Expr),
}

/// Payload bindings attached to an enum `match` arm.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VariantBindings {
    /// No payload bindings (`Hit.Miss` or unit enum `Phase.Idle`).
    Unit,
    /// Positional bindings (`Hit.Circle(r)`, `Hit.Box(pos, _)`).
    Tuple(Vec<Spanned<String>>),
    /// Named struct bindings (`Hit.Node { id, dist: d }`).
    Struct(Vec<(Spanned<String>, Spanned<String>)>),
}

/// One arm of a `match`: the values it takes and what it yields.
#[derive(Clone, Debug, PartialEq)]
pub struct MatchArm {
    /// The `Int` values, as written, `1 | 2 | 3`.
    pub values: Vec<Spanned<i32>>,
    /// The variants named, `Phase.Idle | Phase.Walk`, as enum and variant.
    pub variants: Vec<(Spanned<String>, Spanned<String>)>,
    /// Payload bindings for a destructured enum variant arm.
    pub bindings: VariantBindings,
    /// The arm's block: `{ lets; value }`, or a bare expression.
    pub body: Block,
}

/// A parse failure with a position.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParseError {
    /// Where the problem was detected.
    pub span: Span,
    /// What went wrong.
    pub message: String,
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.span.is_placed() {
            write!(f, "{}: {}", self.span, self.message)
        } else {
            f.write_str(&self.message)
        }
    }
}

impl std::error::Error for ParseError {}

/// One thing a document defines: where its name is written, what it is,
/// its name, and what it takes and gives as written.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Definition {
    /// Where the name is written.
    pub span: Span,
    /// `fn`, `kernel`, `struct`, `type`, `input`, `param`, `output` or `node`.
    pub kind: &'static str,
    /// The name; a Kernel's id.
    pub name: String,
    /// A function's arguments and result, a Kernel's ports, a struct's
    /// fields, an alias's type, an input's or a param's type, a node's
    /// Kernel, graph or type; empty for an output.
    pub signature: String,
}

/// What `document` defines, in the order its names are written: its own
/// functions, structs and aliases, its Kernels (and theirs), its scene's
/// inputs, params, outputs and nodes.
pub fn definitions(document: &Document) -> Vec<Definition> {
    let mut found = Vec::new();
    let own = |origin: &Option<Origin>| origin.is_none();
    let fns = |found: &mut Vec<Definition>, functions: &[FnDecl]| {
        for f in functions.iter().filter(|f| own(&f.origin)) {
            let generics = if f.generics.is_empty() {
                String::new()
            } else {
                let names: Vec<&str> = f.generics.iter().map(|g| g.value.as_str()).collect();
                format!("<{}>", names.join(", "))
            };
            let args: Vec<String> = f
                .args
                .iter()
                .map(|(name, ty)| format!("{}: {}", name.value, ty.value))
                .collect();
            found.push(Definition {
                span: f.name.span,
                kind: "fn",
                name: f.name.value.clone(),
                signature: format!("{generics}({}) -> {}", args.join(", "), f.ret.value),
            });
        }
    };
    let structs = |found: &mut Vec<Definition>, structs: &[StructDecl]| {
        for s in structs.iter().filter(|s| own(&s.origin)) {
            let fields: Vec<String> = s
                .fields
                .iter()
                .map(|(name, ty)| format!("{}: {}", name.value, ty.value))
                .collect();
            found.push(Definition {
                span: s.name.span,
                kind: "struct",
                name: s.name.value.clone(),
                signature: format!("{{ {} }}", fields.join("; ")),
            });
        }
    };
    let types = |found: &mut Vec<Definition>, types: &[TypeAlias]| {
        for t in types.iter().filter(|t| own(&t.origin)) {
            found.push(Definition {
                span: t.name.span,
                kind: "type",
                name: t.name.value.clone(),
                signature: t.target.value.clone(),
            });
        }
    };
    let ports = |ports: &[PortDecl]| -> String {
        ports
            .iter()
            .map(|p| format!("{}: {}", p.name.value, p.ty.value))
            .collect::<Vec<_>>()
            .join(", ")
    };
    fns(&mut found, &document.functions);
    structs(&mut found, &document.structs);
    types(&mut found, &document.types);
    let kernels = document
        .kernels
        .iter()
        .chain(document.nodes.iter().filter_map(|node| match &node.kind {
            NodeKind::Inline(kernel) => Some(kernel.as_ref()),
            _ => None,
        }));
    for kernel in kernels {
        if let Some(id) = &kernel.id {
            let params: Vec<String> = kernel
                .params
                .iter()
                .map(|p| format!("{}: {}", p.name.value, p.ty.value))
                .collect();
            let mut parts = Vec::new();
            if !kernel.inputs.is_empty() {
                parts.push(format!("in {}", ports(&kernel.inputs)));
            }
            if !params.is_empty() {
                parts.push(format!("param {}", params.join(", ")));
            }
            parts.push(format!("out {}", ports(&kernel.outputs)));
            found.push(Definition {
                span: id.span,
                kind: "kernel",
                name: id.value.clone(),
                signature: parts.join("; "),
            });
        }
        fns(&mut found, &kernel.functions);
        structs(&mut found, &kernel.structs);
        types(&mut found, &kernel.types);
    }
    for input in &document.inputs {
        found.push(Definition {
            span: input.name.span,
            kind: "input",
            name: input.name.value.clone(),
            signature: input.ty.value.clone(),
        });
    }
    for param in &document.params {
        found.push(Definition {
            span: param.name.span,
            kind: "param",
            name: param.name.value.clone(),
            signature: param.ty.value.clone(),
        });
    }
    for (name, _) in &document.outputs {
        found.push(Definition {
            span: name.span,
            kind: "output",
            name: name.value.clone(),
            signature: String::new(),
        });
    }
    for node in &document.nodes {
        let signature = match &node.kind {
            NodeKind::Reference(id) => id.value.clone(),
            NodeKind::Inline(kernel) => kernel
                .id
                .as_ref()
                .map_or_else(String::new, |id| id.value.clone()),
            NodeKind::SubGraph(path) => format!("graph \"{}\"", path.value),
            NodeKind::Font(path) => format!("font \"{}\"", path.value),
            NodeKind::Files(path) => format!("files \"{}\"", path.value),
            NodeKind::Fields { ty, dir } => format!("{} fields \"{}\"", ty.value, dir.value),
            NodeKind::Fill(ty) => ty.value.clone(),
            NodeKind::Grad => "grad".to_owned(),
        };
        found.push(Definition {
            span: node.name.span,
            kind: "node",
            name: node.name.value.clone(),
            signature,
        });
    }
    found.sort_by_key(|d| (d.span.line, d.span.column));
    found.dedup_by(|a, b| a.span == b.span && a.kind == b.kind);
    found
}
