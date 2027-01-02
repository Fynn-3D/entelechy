//! `entelechy check`: a document checked through a store, without a session.

use std::collections::{HashMap, HashSet};
use std::ffi::{OsStr, OsString};
use std::path::Path;

use crate::sources::{held, located, said, written_in};
use crate::sources::{locate_document, used_documents};
use crate::store::{DocumentError, Store};

/// The words a Kernel may carry through its branches before it is said
/// to be large ([`entelechy_ir::carried`]): a device's compiler takes long over
/// more (seconds, past in proportion), or fails on it.
pub const LARGE: u64 = 5_000;

/// What makes a Kernel large, when it is ([`LARGE`]): the words it carries
/// through its branches, the structs they are, and the functions that
/// carry most, each with the calls that reach it.
pub fn large(module: &entelechy_ir::Validated) -> Option<String> {
    large_past(module, LARGE)
}

/// [`large`], past `limit` words.
pub fn large_past(module: &entelechy_ir::Validated, limit: u64) -> Option<String> {
    let carried = entelechy_ir::carried(module);
    if carried.total <= limit {
        return None;
    }
    let mut by_struct: Vec<usize> = (0..carried.structs.len())
        .filter(|&s| carried.structs[s] > 0)
        .collect();
    let words = |s: usize| {
        entelechy_ir::words(&module.structs, entelechy_ir::Type::Struct(s as u32)) as u64
    };
    by_struct.sort_by_key(|&s| std::cmp::Reverse(carried.structs[s] * words(s)));
    let structs: Vec<String> = by_struct
        .into_iter()
        .take(3)
        .map(|s| {
            format!(
                "`{}` ({} words) {} times",
                module.structs[s].name,
                words(s),
                carried.structs[s]
            )
        })
        .collect();
    let sizes = entelechy_ir::sizes(module);
    let name = |f: u32| module.functions[f as usize].name.clone();
    let mut by_function: Vec<usize> = (0..carried.functions.len())
        .filter(|&f| carried.functions[f] > 0)
        .collect();
    by_function.sort_by_key(|&f| std::cmp::Reverse(carried.functions[f]));
    let mut most: Vec<(u64, String)> = by_function
        .into_iter()
        .take(3)
        .map(|f| {
            let way: Vec<String> = sizes.way_to(f as u32).into_iter().map(name).collect();
            let by = if way.len() <= 1 {
                "called by the Kernel itself".to_owned()
            } else {
                format!("by {}", way.join(" → "))
            };
            (
                carried.functions[f],
                format!("`{}` ({}, {by})", name(f as u32), carried.functions[f]),
            )
        })
        .collect();
    if carried.roots > 0 {
        most.push((
            carried.roots,
            format!("the Kernel's own body ({})", carried.roots),
        ));
    }
    most.sort_by_key(|(words, _)| std::cmp::Reverse(*words));
    let most: Vec<String> = most.into_iter().take(3).map(|(_, said)| said).collect();
    Some(format!(
        "`{}` carries {} words through its branches, past the {limit} a device's compiler takes in comfort: {}; most in {}. A narrower struct, or state kept in several rows, carries fewer",
        module.manifest.id,
        carried.total,
        structs.join(", "),
        most.join(", ")
    ))
}

/// The Kernels each document of a scene publishes that no node of its
/// graph uses, by document: each is compiled and prepared with the scene
/// all the same. A package's are left out: they are its verbs, used or
/// not.
pub fn idle(
    store: &dyn Store,
    graph: &entelechy_graph::Graph,
    published: impl IntoIterator<Item = (std::path::PathBuf, Vec<entelechy_ir::KernelId>)>,
) -> Vec<(std::path::PathBuf, Vec<entelechy_ir::KernelId>)> {
    let bound: std::collections::BTreeSet<&entelechy_ir::KernelId> =
        graph.nodes.iter().map(|node| &node.kernel).collect();
    published
        .into_iter()
        .filter(|(path, _)| crate::sources::package_holding(store, path).is_none())
        .filter_map(|(path, ids)| {
            let ids: Vec<entelechy_ir::KernelId> =
                ids.into_iter().filter(|id| !bound.contains(id)).collect();
            (!ids.is_empty()).then_some((path, ids))
        })
        .collect()
}

/// How [`idle`] Kernels are said.
pub(crate) fn idle_said(path: &Path, ids: &[entelechy_ir::KernelId]) -> String {
    let ids: Vec<String> = ids.iter().map(|id| format!("`{id}`")).collect();
    format!(
        "{}: publishes {}, which no node of the scene uses: compiled and prepared with it all the same",
        path.display(),
        ids.join(", ")
    )
}

/// What checking a document found: the lines to report, in order.
#[derive(Debug, Default)]
pub struct Checked {
    /// Each line, and whether it is a problem.
    pub lines: Vec<(bool, String)>,
    /// The change that mends a problem, by the problem's line, where one
    /// change does.
    pub fixes: Vec<(String, crate::Fix)>,
}

impl Checked {
    /// How many problems were found.
    pub fn problems(&self) -> usize {
        self.lines.iter().filter(|(problem, _)| *problem).count()
    }
}

/// What the language finds wrong in `documents` (those of `root`, a
/// file or a directory, each checked as [`check_document`] checks it), a
/// line a problem: `file:line:column: message`, the file relative to
/// `root` (to its directory when it is a file), a problem with no place at
/// line and column 0; in order of file and place, each once. A newline
/// alone when there is none, as a Field holds one character at least.
pub(crate) fn problems_text(
    store: &dyn Store,
    root: &Path,
    documents: &[std::path::PathBuf],
) -> String {
    let base = if store.kind(root) == Some(crate::store::Kind::File) {
        root.parent().unwrap_or(root)
    } else {
        root
    };
    // Compared by their one name: a document a `use` reaches is said by
    // it, a link read through.
    let named = |path: &Path| store.canonical(path).unwrap_or_else(|_| store.whole(path));
    let base = named(base);
    let mut found = std::collections::BTreeSet::new();
    // The documents are checked against one file system: what each used
    // one was found to be, by whichever used it first, holds for all.
    let pass = Pass::default();
    for document in documents {
        let checked = check_in(
            store,
            document,
            false,
            &crate::overrides::Overrides::default(),
            Some(&pass),
        );
        for (problem, line) in checked.lines {
            if !problem {
                continue;
            }
            let (file, at, message) = placed(&line);
            // A document that fails where it is used is said after its
            // user's name: `user.ent:/path/used.ent`. Scan right-to-left so a
            // Windows drive colon (`C:\...`) inside the used path is skipped.
            let file = file
                .rmatch_indices(':')
                .map(|(colon, _)| &file[colon + 1..])
                .find(|used| store.exists(Path::new(used)))
                .unwrap_or(&file);
            let file = named(Path::new(file));
            let file = match file.strip_prefix(&base) {
                Ok(relative) => relative.display().to_string().replace('\\', "/"),
                Err(_) => file.display().to_string(),
            };
            found.insert((file, at.0, at.1, message));
        }
    }
    if found.is_empty() {
        return "\n".to_owned();
    }
    found
        .into_iter()
        .map(|(file, line, column, message)| format!("{file}:{line}:{column}: {message}\n"))
        .collect()
}

/// What `documents` define (those of `root`, a file or a directory), a
/// line a definition: `file:line:column: kind name: signature`
/// ([`entelechy_language::definitions`]), the file relative to `root`
/// (to its directory when it is a file), `: signature` left out when
/// there is none; in order of file and place. A document that does not
/// parse defines nothing. A newline alone when there is nothing, as a
/// Field holds one character at least.
pub(crate) fn outline_text(
    store: &dyn Store,
    root: &Path,
    documents: &[std::path::PathBuf],
) -> String {
    let base = if store.kind(root) == Some(crate::store::Kind::File) {
        root.parent().unwrap_or(root)
    } else {
        root
    };
    let named = |path: &Path| store.canonical(path).unwrap_or_else(|_| store.whole(path));
    let base = named(base);
    let mut text = String::new();
    for document in documents {
        let file = named(document);
        let file = match file.strip_prefix(&base) {
            Ok(relative) => relative.display().to_string().replace('\\', "/"),
            Err(_) => file.display().to_string(),
        };
        // Parsed once per stamp: a document unchanged is not parsed again.
        let Ok(parsed) = store.document(document) else {
            continue;
        };
        for d in entelechy_language::definitions(&parsed) {
            let signature = if d.signature.is_empty() {
                String::new()
            } else {
                format!(": {}", d.signature)
            };
            text.push_str(&format!(
                "{file}:{}:{}: {} {}{signature}\n",
                d.span.line, d.span.column, d.kind, d.name
            ));
        }
    }
    if text.is_empty() {
        return "\n".to_owned();
    }
    text
}

/// A problem's line as [`check_document`] says it, taken apart: its
/// file, its line and column (0 and 0 when it has no place), its message.
fn placed(line: &str) -> (String, (u32, u32), String) {
    let place = |rest: &str| -> Option<(u32, u32, String)> {
        let (line, rest) = rest.split_once(':')?;
        let (column, message) = rest.split_once(": ")?;
        Some((line.parse().ok()?, column.parse().ok()?, message.to_owned()))
    };
    let colons = line.match_indices(':').map(|(at, _)| at);
    for at in colons.clone() {
        if let Some((l, c, message)) = place(&line[at + 1..]) {
            return (line[..at].to_owned(), (l, c), message);
        }
    }
    for at in colons {
        if let Some(message) = line[at + 1..].strip_prefix(' ') {
            return (line[..at].to_owned(), (0, 0), message.to_owned());
        }
    }
    (String::new(), (0, 0), line.to_owned())
}

/// Checks that the document at `path` parses, lowers with what it
/// reaches, compiles with the documents it uses, binds each node to its
/// Kernel's ports ([`entelechy_graph::binding_fault`]), and orders its graph.
/// `show_ir` also reports each Kernel's accounted IR.
pub fn check_document(store: &dyn Store, path: &Path, show_ir: bool) -> Checked {
    check_document_with(
        store,
        path,
        show_ir,
        &crate::overrides::Overrides::default(),
    )
}

/// [`check_document`], the scene's inputs and outputs placed as
/// `overrides` say (`--input`, `--output`): a name it does not read or
/// write from a file is a problem.
pub fn check_document_with(
    store: &dyn Store,
    path: &Path,
    show_ir: bool,
    overrides: &crate::overrides::Overrides,
) -> Checked {
    check_in(store, path, show_ir, overrides, None)
}

/// What a check of many documents at once ([`problems_text`]) found of
/// each document they use, by the document and whether its Kernels were
/// published: the file system holds still while it runs, so a document
/// used by many is looked at once.
#[derive(Default)]
struct Pass {
    used: std::sync::RwLock<HashMap<(std::path::PathBuf, bool), UsedChecked>>,
}

/// [`check_document_with`], within `pass` when it is one of many.
fn check_in(
    store: &dyn Store,
    path: &Path,
    show_ir: bool,
    overrides: &crate::overrides::Overrides,
    pass: Option<&Pass>,
) -> Checked {
    // A check walks the same files from every document it reaches: a run
    // of the store's ([`Store::sync_begins`]), whichever way it returns.
    struct Run<'a>(&'a dyn Store);
    impl Drop for Run<'_> {
        fn drop(&mut self) {
            self.0.sync_ends();
        }
    }
    store.sync_begins();
    let _run = Run(store);
    let mut checked = Checked::default();
    let file = path.display().to_string();
    let file = file.as_str();
    macro_rules! say {
        // One fault in one place is one problem, however many Kernels
        // meet it.
        (problem, $($arg:tt)*) => {{
            let line = format!($($arg)*);
            if !checked.lines.iter().any(|(problem, had)| *problem && *had == line) {
                checked.lines.push((true, line));
            }
        }};
        (note, $($arg:tt)*) => { checked.lines.push((false, format!($($arg)*))) };
    }
    // A problem said with the change that mends it.
    macro_rules! say_mended {
        ($fix:expr, $($arg:tt)*) => {{
            let line = format!($($arg)*);
            if let Some(fix) = $fix {
                checked.fixes.push((line.clone(), fix));
            }
            say!(problem, "{line}");
        }};
    }
    let (text, document) = match store.document_with_text(path) {
        Ok((text, document)) => (text, (*document).clone()),
        Err(DocumentError::Io(error)) => {
            say!(problem, "{file}: {error}");
            return checked;
        }
        Err(DocumentError::Parse(error)) => {
            say!(problem, "{file}:{error}");
            return checked;
        }
    };
    let name = path
        .file_stem()
        .and_then(|stem| stem.to_str())
        .unwrap_or("scene");
    let base = path.parent().unwrap_or_else(|| Path::new("."));
    let mut loader = |path: &Path| locate_document(store, path);
    // The scene's own reach, which its functions are checked against
    // below, is named once with its places'.
    let naming = crate::sources::Naming::new(store);
    let mut declare =
        |base: &Path, uses: &[entelechy_language::Use], own: entelechy_language::Own<'_>| {
            naming.declare(base, uses, own)
        };
    let mut lowered =
        match entelechy_scene::load_with(&document, &text, name, base, &mut loader, &mut declare) {
            Ok(lowered) => lowered,
            Err(error) => {
                say!(problem, "{file}:{error}");
                return checked;
            }
        };
    // Each read where it is: through a package's name, inside it.
    crate::sources::placed_reads(store, &mut lowered.files);
    if let Err(error) = overrides.apply(&mut lowered.files.clone(), &lowered.graph.externals) {
        say!(problem, "{file}: {error}");
    }
    let mut document = document;
    let keyed = naming.keyed(base, &document.uses, entelechy_language::Own::of(&document));
    if let Ok((
        entelechy_language::Declarations {
            structs,
            types,
            functions,
            qualified,
        },
        reach,
    )) = keyed
    {
        document.unqualify(&qualified);
        for error in functions_checked(
            store,
            path,
            reach.as_deref(),
            &document,
            (&structs, &types, &functions),
        ) {
            let held = held((&structs, &types, &functions));
            let at = written_in(path, held, &error);
            let said = located(store, said(held, &error), &at, path, &[]);
            say_mended!(said.fix.as_deref().cloned(), "{}:{said}", at.display());
        }
        document.resolve((&structs, &types, &functions));
    }
    // Each Kernel compiled, its manifest and structs, which the nodes
    // binding it are held to.
    let mut manifests: Vec<Compiled> = Vec::new();
    let mut kernels: Vec<(Option<entelechy_ir::KernelId>, &entelechy_language::Kernel)> = document
        .kernels
        .iter()
        .map(|kernel| (None, kernel))
        .collect();
    kernels.extend(
        lowered
            .inline
            .iter()
            .map(|inline| (Some(inline.id.clone()), &inline.kernel)),
    );
    for (id, kernel) in kernels {
        // The document's own Kernels as a session compiles them; an inline
        // one, which no session reads from a document, as it is.
        let module = match &id {
            Some(id) => entelechy_compiler::compile_kernel(kernel, Some(id)),
            None => crate::kernels::compiled_in(store, path, &text, kernel),
        };
        match module {
            Ok(module) => {
                manifests.push((
                    module.manifest.clone(),
                    module.structs.clone(),
                    first_counted_against(&module),
                    entelechy_ir::input_usage(&module),
                ));
                if let Some(large) = large(&module) {
                    say!(note, "{file}: {large}");
                }
                say!(
                    note,
                    "{file}: {}\n{}",
                    module.manifest.id,
                    module
                        .manifest
                        .named(&module.structs)
                        .to_string()
                        .trim_end()
                );
                // The accounted module, as a backend runs it.
                if show_ir {
                    match entelechy_ir::account(&module) {
                        Ok(run) => say!(note, "{run}"),
                        Err(error) => say!(note, "{file}: accounting: {error}"),
                    }
                }
            }
            Err(error) => {
                let held = entelechy_language::Held::of(kernel);
                let at = written_in(path, held, &error);
                let said = located(store, said(held, &error), &at, path, &[]);
                say_mended!(said.fix.as_deref().cloned(), "{}:{said}", at.display());
            }
        }
    }
    let root = path;
    let own_compiled = manifests.len();
    // The documents whose Kernels the scene publishes, as a session
    // publishes them: those its `use` items name. Of a document those use
    // in turn, the declarations are checked, which Kernels inherit, and
    // its Kernels are not the scene's.
    let published = crate::sources::Expanded::of(store, lowered.uses.clone()).files;
    let canonical = |path: &Path| store.canonical(path).unwrap_or_else(|_| path.to_path_buf());
    let published_canonical: Vec<std::path::PathBuf> =
        published.iter().map(|file| canonical(file)).collect();
    let published_set: HashSet<&OsStr> = published_canonical
        .iter()
        .map(|file| file.as_os_str())
        .collect();
    let publishes = |path: &Path| published_set.contains(canonical(path).as_os_str());
    // A Kernel id is one Kernel: one the scene publishes from two
    // documents, a session publishes from the first and refuses from the
    // second.
    let mut owners: HashMap<entelechy_ir::KernelId, std::path::PathBuf> = HashMap::new();
    let root_canonical = canonical(path);
    for id in document
        .kernels
        .iter()
        .filter_map(|kernel| crate::sources::named_id(kernel).ok())
    {
        owners.entry(id).or_insert_with(|| root_canonical.clone());
    }
    for (file, file_canonical) in published.iter().zip(&published_canonical) {
        let Ok(parsed) = store.document(file) else {
            continue;
        };
        for id in parsed
            .kernels
            .iter()
            .filter_map(|kernel| crate::sources::named_id(kernel).ok())
        {
            match owners.get(&id) {
                Some(owner) if owner != file_canonical => say!(
                    problem,
                    "{}: {id} is already published by {}; kernel ids are unique",
                    file_canonical.display(),
                    owner.display()
                ),
                Some(_) => {}
                None => {
                    owners.insert(id, file_canonical.clone());
                }
            }
        }
    }
    // The used documents, each with its own declarations: those the
    // scene's `use` items reach, and those the graphs it places use,
    // whose Kernels a session publishes as it publishes the scene's.
    match used_documents(store, base, &document.uses) {
        Ok(mut used) => {
            let mut used_seen: HashSet<OsString> = used
                .iter()
                .map(|reached| canonical(reached).into_os_string())
                .collect();
            for (file, key) in published.iter().zip(&published_canonical) {
                if used_seen.insert(key.as_os_str().to_os_string()) {
                    used.push(file.clone());
                }
            }
            // Each used document checked on its own, all at once; what
            // each found is said in their order.
            let found = crate::spread::map(&used, |used_path| {
                let published = publishes(used_path);
                let Some(pass) = pass else {
                    return check_used(store, &naming, used_path, root, published, show_ir);
                };
                let key = (used_path.to_path_buf(), published);
                let kept = pass
                    .used
                    .read()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .get(&key)
                    .cloned();
                kept.unwrap_or_else(|| {
                    let found = check_used(store, &naming, used_path, root, published, show_ir);
                    pass.used
                        .write()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .insert(key, found.clone());
                    found
                })
            });
            for (lines, modules, fixes) in found {
                manifests.extend(modules);
                checked.fixes.extend(fixes);
                for (problem, line) in lines {
                    if problem {
                        say!(problem, "{line}");
                    } else {
                        say!(note, "{line}");
                    }
                }
            }
            if !used.is_empty() {
                say!(
                    note,
                    "{file}: {} kernel(s) compiled from {} used document(s)",
                    manifests.len() - own_compiled,
                    used.len()
                );
            }
        }
        Err(error) => {
            say!(problem, "{file}: {error}");
        }
    }
    // Each node's Kernel published by the scene, as a session publishes
    // it: its own, its inline ones, those of the documents it uses.
    let own: Vec<entelechy_ir::KernelId> = document
        .kernels
        .iter()
        .filter_map(|kernel| crate::sources::named_id(kernel).ok())
        .chain(lowered.inline.iter().map(|inline| inline.id.clone()))
        .collect();
    let unpublished = crate::sources::unpublished(store, path, &lowered.graph, &lowered.uses, &own);
    // Each node held to its Kernel's ports, as an evaluation binds it: a
    // Kernel the scene publishes, or one of the backend's natives.
    let natives: Vec<Compiled> = entelechy_kernel::NativeOp::ALL
        .iter()
        .map(|op| {
            let manifest = op.manifest();
            let usage = manifest
                .inputs
                .iter()
                .map(|port| {
                    let lanes = port
                        .element()
                        .lanes()
                        .filter(|&(n, _)| n <= 4)
                        .map_or(0, |(n, _)| (1u8 << n) - 1);
                    entelechy_ir::PortUsage {
                        read: true,
                        metadata: true,
                        written: false,
                        lanes,
                        dead_reads: false,
                    }
                })
                .collect();
            (manifest, op.structs(), false, usage)
        })
        .collect();
    let mut by_kernel: HashMap<&entelechy_ir::KernelId, &Compiled> =
        HashMap::with_capacity(manifests.len() + natives.len());
    for entry in manifests.iter().chain(&natives) {
        by_kernel.entry(&entry.0.id).or_insert(entry);
    }
    // What a source is, as far as a check can know it: a node's output by
    // its Kernel's port, an input read from a file by the shape it is
    // declared.
    type CheckedKernel = (
        entelechy_ir::Manifest,
        Vec<entelechy_ir::StructDef>,
        bool,
        Vec<entelechy_ir::PortUsage>,
    );
    fn bound_of(
        lowered: &entelechy_scene::Lowered,
        by_kernel: &std::collections::HashMap<&entelechy_ir::KernelId, &CheckedKernel>,
        source: &entelechy_graph::Source,
        depth: usize,
    ) -> Option<entelechy_graph::Bound> {
        if depth > 16 {
            return None;
        }
        match source {
            entelechy_graph::Source::Node { node, port } => {
                let producer = lowered.graph.node(node)?;
                if lowered.graph.adjoint(&producer.id).is_some() {
                    let target = entelechy_graph::Graph::adjoint_target(producer, port)?;
                    return bound_of(lowered, by_kernel, target, depth + 1);
                }
                let (manifest, _, _, _) = by_kernel.get(&producer.kernel)?;
                let output = manifest.outputs.iter().find(|o| o.name == *port)?;
                Some((output.ty.shape, Some(output.ty.schema.clone())))
            }
            entelechy_graph::Source::External(name) => {
                // What a check finds is text, as bytes are, and a
                // directory's files, listed or read, are words.
                if lowered
                    .files
                    .checks
                    .iter()
                    .chain(&lowered.files.files)
                    .chain(&lowered.files.outlines)
                    .any(|(checked, _)| checked == name)
                    || lowered
                        .files
                        .file_nodes
                        .iter()
                        .flat_map(|node| &node.outputs)
                        .any(|(_, external)| external == name)
                {
                    return Some((
                        entelechy_ir::Shape::Rows,
                        entelechy_ir::schema_of(entelechy_ir::Type::Int, &[]),
                    ));
                }
                // A fields node's ranges, two Ints a path, and its result,
                // rows (or volume layers) of its element.
                if let Some((node, port)) = lowered.files.field_nodes.iter().find_map(|node| {
                    let (port, _) = node.outputs.iter().find(|(_, external)| external == name)?;
                    Some((node, port))
                }) {
                    if port == "ranges" {
                        return Some((
                            entelechy_ir::Shape::Rows,
                            entelechy_ir::schema_of(entelechy_ir::Type::IVec2, &[]),
                        ));
                    }
                    return crate::devices::declared(&node.ty, false);
                }
                let asset = lowered.files.assets.iter().find(|a| a.name == *name)?;
                crate::devices::declared(&asset.ty, asset.bytes)
            }
        }
    }
    let bound = |source: &entelechy_graph::Source| -> Option<entelechy_graph::Bound> {
        bound_of(&lowered, &by_kernel, source, 0)
    };
    let missing_output_port = |source: &entelechy_graph::Source,
                               at: &str,
                               context: &str|
     -> Option<String> {
        let entelechy_graph::Source::Node { node: prod, port } = source else {
            return None;
        };
        if unpublished.iter().any(|(id, _, _)| id == prod) {
            return None;
        }
        let prod_node = lowered.graph.node(prod)?;
        if lowered.graph.adjoint(&prod_node.id).is_some() {
            if entelechy_graph::Graph::adjoint_target(prod_node, port).is_none() {
                return Some(format!(
                    "{at}: {context}: grad node `{prod}` has no output `{port}`"
                ));
            }
            return None;
        }
        let (manifest, _, _, _) = by_kernel.get(&prod_node.kernel)?;
        if manifest.outputs.iter().any(|o| o.name == *port) {
            return None;
        }
        let valid: Vec<&str> = manifest.outputs.iter().map(|o| o.name.as_str()).collect();
        let valid_list = if valid.is_empty() {
            "none".to_owned()
        } else {
            valid
                .iter()
                .map(|name| format!("`{name}`"))
                .collect::<Vec<_>>()
                .join(", ")
        };
        Some(format!(
            "{at}: {context}: node `{prod}` has no output `{port}`; its outputs are {valid_list}"
        ))
    };
    for node in &lowered.graph.nodes {
        if let Some(adj) = lowered.graph.adjoint(&node.id) {
            let at = node.at.clone().unwrap_or_else(|| file.to_owned());
            match entelechy_graph::Graph::adjoint_of(node) {
                Some(entelechy_graph::Source::Node { node: prod, port }) => {
                    if let Some(prod_node) = lowered.graph.node(prod)
                        && let Some((manifest, structs, _, _)) = by_kernel.get(&prod_node.kernel)
                    {
                        if let Some(out) = manifest.outputs.iter().find(|o| o.name == *port) {
                            if let Some(field) = &adj.field {
                                let names = entelechy_ir::number_names(out.ty.element, structs)
                                    .unwrap_or_default();
                                let is_vec4 = names.len() == 4
                                    && names[0] == "x"
                                    && names[1] == "y"
                                    && names[2] == "z"
                                    && names[3] == "w";
                                let is_vec3 = names.len() == 3
                                    && names[0] == "x"
                                    && names[1] == "y"
                                    && names[2] == "z";
                                let idx = names.iter().position(|n| n == field).or({
                                    if is_vec4 || is_vec3 {
                                        match field.as_str() {
                                            "r" => Some(0),
                                            "g" => Some(1),
                                            "b" => Some(2),
                                            "a" if is_vec4 => Some(3),
                                            _ => None,
                                        }
                                    } else {
                                        None
                                    }
                                });
                                if let Some(idx) = idx {
                                    let mut logical = Vec::new();
                                    let raw = out.ty.schema.scalars();
                                    let mut w = 0;
                                    while w < raw.len() {
                                        logical.push(raw[w]);
                                        w += raw[w].words();
                                    }
                                    if let Some(scalar) = logical.get(idx)
                                        && !matches!(
                                            scalar,
                                            entelechy_ir::Scalar::Float
                                                | entelechy_ir::Scalar::Double
                                        )
                                    {
                                        say!(
                                            problem,
                                            "{at}: grad node `{}`: `field = {field}` on `{prod}.{port}` is `{scalar:?}`, which is discrete and not differentiable",
                                            node.id
                                        );
                                    }
                                } else {
                                    say!(
                                        problem,
                                        "{at}: grad node `{}`: `{field}` is not a field of `{prod}.{port}`",
                                        node.id
                                    );
                                }
                            }
                        } else {
                            say!(
                                problem,
                                "{at}: grad node `{}`: `{prod}` has no output `{port}`",
                                node.id
                            );
                        }
                    }
                    if let Some(cot) = entelechy_graph::Graph::adjoint_cotangent(node)
                        && let (Some((of_shape, of_sch)), Some((cot_shape, cot_sch))) = (
                            bound(&entelechy_graph::Source::Node {
                                node: prod.clone(),
                                port: port.clone(),
                            }),
                            bound(cot),
                        )
                        && (of_shape != cot_shape || of_sch != cot_sch)
                    {
                        say!(
                            problem,
                            "{at}: grad node `{}`: `cotangent` layout ({cot_shape}) does not match `of` ({of_shape})",
                            node.id
                        );
                    }
                }
                Some(entelechy_graph::Source::External(ext)) => {
                    say!(
                        problem,
                        "{at}: grad node `{}`: `of` must reference a node output, not external input `{ext}`",
                        node.id
                    );
                }
                None => {}
            }
            continue;
        }
        if unpublished.iter().any(|(id, _, _)| id == &node.id) {
            continue;
        }
        let Some((manifest, structs, counted, _)) = by_kernel.get(&node.kernel) else {
            continue;
        };
        let node_at = node.at.clone().unwrap_or_else(|| file.to_owned());
        for (input_name, binding) in &node.inputs {
            match binding {
                entelechy_graph::Binding::Now(src) => {
                    if let Some(msg) = missing_output_port(
                        src,
                        &node_at,
                        &format!("node `{}` input `{input_name}`", node.id),
                    ) {
                        say!(problem, "{msg}");
                    }
                }
                entelechy_graph::Binding::Previous {
                    source, initial, ..
                } => {
                    if let Some(msg) = missing_output_port(
                        source,
                        &node_at,
                        &format!("node `{}` state `{input_name}`", node.id),
                    ) {
                        say!(problem, "{msg}");
                    }
                    if let Some(msg) = missing_output_port(
                        initial,
                        &node_at,
                        &format!("node `{}` initial state `{input_name}`", node.id),
                    ) {
                        say!(problem, "{msg}");
                    }
                }
            }
        }
        if let Err(error) = entelechy_graph::binding_fault(&lowered.graph, node, manifest, structs)
        {
            say!(problem, "{node_at}: {error}");
        } else if let Err(error) =
            entelechy_graph::type_fault(&lowered.graph, node, manifest, structs, &bound)
        {
            say!(problem, "{node_at}: {error}");
        }
        if let Some(why) = defaulted_domain(node, manifest, *counted) {
            say!(note, "{node_at}: {why}");
        }
        if let Some((port, output, first)) =
            entelechy_graph::borrowed_domain(&lowered.graph, node, manifest)
        {
            say!(
                note,
                "{node_at}: node `{}` carries its own `{output}` back through `{port}` and has no `domain`: it runs over its first input `{first}`, so its state takes that input's size; write its `domain`, or make `{port}` its first input",
                node.id
            );
        }
    }
    // Every scene output, fallback, and file/font source naming a node output
    // must reference an output port that producer's Kernel actually declares.
    for (name, source) in &lowered.graph.outputs {
        if let Some(msg) = missing_output_port(source, file, &format!("output `{name}`")) {
            say!(problem, "{msg}");
        }
    }
    for (name, source) in &lowered.graph.fallbacks {
        if let Some(msg) =
            missing_output_port(source, file, &format!("fallback for input `{name}`"))
        {
            say!(problem, "{msg}");
        }
    }
    for font in &lowered.files.fonts {
        if let Some(msg) =
            missing_output_port(&font.codes, file, &format!("font `{}` codes", font.node))
        {
            say!(problem, "{msg}");
        }
    }
    for fnode in &lowered.files.file_nodes {
        if let Some(msg) =
            missing_output_port(&fnode.paths, file, &format!("files `{}` paths", fnode.node))
        {
            say!(problem, "{msg}");
        }
    }
    for fnode in &lowered.files.field_nodes {
        if let Some(msg) = missing_output_port(
            &fnode.paths,
            file,
            &format!("fields `{}` paths", fnode.node),
        ) {
            say!(problem, "{msg}");
        }
    }
    // Each output given to a device is one the Host's table knows, of the
    // structure that device takes ([`crate::devices`]).
    for present in &lowered.files.presented {
        let at = format!("{file}:{}:{}", present.at.line, present.at.column);
        let source = lowered
            .graph
            .outputs
            .iter()
            .find(|(name, _)| *name == present.output)
            .map(|(_, source)| source);
        let why = match crate::devices::named(&present.device) {
            Err(why) => Some(why),
            Ok(_) => source.and_then(bound).and_then(|(shape, schema)| {
                crate::devices::fault(&present.device, shape, schema.as_ref()?)
            }),
        };
        if let Some(why) = why {
            say!(problem, "{at}: output `{}`: {why}", present.output);
        }
    }
    // A frame runs what something reads: a node nothing reads (no output,
    // state, input's fallback while its file is absent, font node's codes
    // or files node's paths) never runs.
    let fallbacks = lowered
        .graph
        .fallbacks
        .iter()
        .map(|(_, source)| source)
        .chain(lowered.files.fonts.iter().map(|font| &font.codes))
        .chain(lowered.files.file_nodes.iter().map(|node| &node.paths))
        .chain(lowered.files.field_nodes.iter().map(|node| &node.paths))
        .filter_map(|source| match source {
            entelechy_graph::Source::Node { node, .. } => Some(node.clone()),
            entelechy_graph::Source::External(_) => None,
        });
    let read = lowered.graph.read_through(fallbacks);
    // Said once a chain, at its top: a node only an unread one reads goes
    // with it.
    let read_at_all: std::collections::BTreeSet<&entelechy_graph::NodeId> = lowered
        .graph
        .nodes
        .iter()
        .flat_map(|node| node.inputs.values())
        .filter_map(|binding| match binding {
            entelechy_graph::Binding::Now(entelechy_graph::Source::Node { node, .. }) => Some(node),
            _ => None,
        })
        .collect();
    for node in lowered
        .graph
        .nodes
        .iter()
        .filter(|node| !read.contains(&node.id) && !read_at_all.contains(&node.id))
    {
        let at = node.at.clone().unwrap_or_else(|| file.to_owned());
        say!(
            note,
            "{at}: nothing reads node `{}` (no output or state reaches it), so a frame does not run it, nor what only it reads; a replay or a reader that pins it runs it",
            node.id
        );
    }
    let manifest_of = |id: &entelechy_ir::KernelId| -> Option<&entelechy_ir::Manifest> {
        by_kernel.get(id).map(|(m, _, _, _)| m)
    };
    for warning in cross_device_pulls(&lowered.graph, &read, &manifest_of, file) {
        say!(note, "{warning}");
    }
    if !document.nodes.is_empty() {
        for note_line in input_asset_notes(
            &document,
            &lowered.graph,
            &lowered.files,
            &read,
            &by_kernel,
            file,
        ) {
            say!(note, "{note_line}");
        }
    }
    for (node, kernel, why) in unpublished {
        let at = lowered
            .graph
            .node(&node)
            .and_then(|n| n.at.clone())
            .unwrap_or_else(|| file.to_owned());
        match why {
            Some((why, fix)) => say_mended!(
                Some(fix),
                "{at}: node `{node}` binds `{kernel}`, which the scene does not publish; {why}"
            ),
            None => say!(
                problem,
                "{at}: node `{node}` binds `{kernel}`, which nothing the scene uses publishes"
            ),
        }
    }
    // A Kernel the scene publishes and no node uses is compiled and
    // prepared with it all the same: the scene's own, and those of every
    // document it publishes, its placed graphs' included.
    if !document.nodes.is_empty() {
        let own: Vec<entelechy_ir::KernelId> = document
            .kernels
            .iter()
            .filter_map(|kernel| crate::sources::named_id(kernel).ok())
            .collect();
        // A file reached by more than one spelling of its path, once.
        let mut files = published_canonical;
        files.sort();
        files.dedup();
        let theirs = files.iter().map(|file| {
            let ids = store
                .document(file)
                .ok()
                .map(|used| {
                    used.kernels
                        .iter()
                        .filter_map(|kernel| crate::sources::named_id(kernel).ok())
                        .collect()
                })
                .unwrap_or_default();
            (file.clone(), ids)
        });
        let scene = std::iter::once((path.to_path_buf(), own)).chain(theirs);
        for (at, ids) in idle(store, &lowered.graph, scene) {
            say!(note, "{}", idle_said(&at, &ids));
        }
    }
    if !document.nodes.is_empty() {
        match lowered.graph.order() {
            Ok(order) => say!(
                note,
                "{file}: graph `{}` with {} node(s), {} use(s)",
                lowered.graph.name,
                order.len(),
                document.uses.len()
            ),
            Err(error) => match crate::scene::graph_diagnostic(&document, &error) {
                placed if placed.at.is_some() => say!(problem, "{file}:{placed}"),
                unplaced => say!(problem, "{file}: {unplaced}"),
            },
        }
    }
    checked
}

/// What checking one document a scene uses found, in order, and the
/// Kernels that compiled, each its manifest and structs: its declarations, and its Kernels when the
/// scene publishes them (`published`).
/// A compiled Kernel's manifest, the structs its ports name, whether
/// it weighs its element against its first input's count
/// ([`first_counted_against`]), and how its body uses each input port.
pub(crate) type Compiled = (
    entelechy_ir::Manifest,
    Vec<entelechy_ir::StructDef>,
    bool,
    Vec<entelechy_ir::PortUsage>,
);
/// What checking a used document found ([`check_used`]): its lines, and its
/// Kernels compiled.
pub(crate) type UsedChecked = (
    Vec<(bool, String)>,
    Vec<Compiled>,
    Vec<(String, crate::Fix)>,
);

/// Whether `module` compares its element with its first input's count
/// (`element() < count(first)`, as a join of two rows does): a test that,
/// run over that input (a node with no `domain`), is always decided the
/// same way.
pub fn first_counted_against(module: &entelechy_ir::Module) -> bool {
    use entelechy_ir::{BinaryOp, Op};
    fn walk(
        body: &[entelechy_ir::Instruction],
        elements: &mut Vec<entelechy_ir::ValueId>,
        counts: &mut Vec<entelechy_ir::ValueId>,
        tests: &mut Vec<(entelechy_ir::ValueId, entelechy_ir::ValueId)>,
    ) {
        for instruction in body {
            match &instruction.op {
                Op::Element => elements.push(instruction.id),
                Op::Count(0) => counts.push(instruction.id),
                Op::Binary(
                    BinaryOp::Less
                    | BinaryOp::LessEqual
                    | BinaryOp::Greater
                    | BinaryOp::GreaterEqual
                    | BinaryOp::Equal
                    | BinaryOp::NotEqual,
                    a,
                    b,
                ) => tests.push((*a, *b)),
                op => {
                    for block in op.blocks() {
                        walk(&block.body, elements, counts, tests);
                    }
                }
            }
        }
    }
    if module.manifest.inputs.is_empty() {
        return false;
    }
    let (mut elements, mut counts, mut tests) = (Vec::new(), Vec::new(), Vec::new());
    walk(&module.entry.body, &mut elements, &mut counts, &mut tests);
    tests.iter().any(|(a, b)| {
        (elements.contains(a) && counts.contains(b)) || (elements.contains(b) && counts.contains(a))
    })
}

/// What to say of a node with no `domain`, which runs over its first input,
/// when its Kernel compares its element with that input's count
/// (`counted`): the elements past it, which such a test is for, are never
/// run, as a join's second input would not be.
pub fn defaulted_domain(
    node: &entelechy_graph::Node,
    manifest: &entelechy_ir::Manifest,
    counted: bool,
) -> Option<String> {
    if node.domain.is_some() || !counted || manifest.mode == entelechy_ir::Mode::Reduce {
        return None;
    }
    let first = &manifest.inputs.first()?.name;
    Some(format!(
        "node `{}` has no `domain`, so it runs over its first input `{first}`, one element each; its Kernel compares `element()` with `count({first})`, which over that domain is decided the same way every element, so elements past `{first}`'s are never run; write its `domain`",
        node.id
    ))
}

/// Static scale inferred for a node during `check`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NodeScale {
    /// Small 1D control node (`<= FEW_ELEMENTS`, 64 elements).
    SmallRows(u32),
    /// Large computed `Grid` or `Volume` expected to execute on the device.
    LargeDevice(entelechy_ir::Shape),
    Other,
}

/// Minimum literal `Grid` or `Volume` element count considered a large device
/// Field by `cross_device_pulls` (above 64×64 so tiny board/table grids stay
/// quiet).
const LARGE_DEVICE_ELEMENTS: u64 = 4096;

/// Warnings for reachable small 1D control nodes (`<= 64` elements) that read a
/// large computed `Grid` or `Volume` produced by another graph node: on a
/// device this holds the small node and its downstream control chain on the
/// device or triggers a mid-frame GPU->CPU sync.
fn cross_device_pulls<'a>(
    graph: &entelechy_graph::Graph,
    read: &std::collections::BTreeSet<entelechy_graph::NodeId>,
    manifest_of: &impl Fn(&entelechy_ir::KernelId) -> Option<&'a entelechy_ir::Manifest>,
    file: &str,
) -> Vec<String> {
    use entelechy_graph::{Binding, Domain, DomainSpec, NodeId, Source};
    use entelechy_ir::{Mode, Shape};
    use std::collections::{BTreeMap, BTreeSet, VecDeque};

    let order: Vec<&entelechy_graph::Node> = match graph.order() {
        Ok(indices) => indices.into_iter().map(|i| &graph.nodes[i]).collect(),
        Err(_) => graph.nodes.iter().collect(),
    };
    let mut scales: BTreeMap<&NodeId, NodeScale> = BTreeMap::new();
    for node in &order {
        let Some(manifest) = manifest_of(&node.kernel) else {
            scales.insert(&node.id, NodeScale::Other);
            continue;
        };
        let large_output_shape = manifest
            .outputs
            .iter()
            .find_map(|o| matches!(o.ty.shape, Shape::Grid | Shape::Volume).then_some(o.ty.shape));
        let inherited = |port_index: usize| -> NodeScale {
            let Some(input) = manifest.inputs.get(port_index) else {
                return NodeScale::Other;
            };
            let source = match node.inputs.get(&input.name) {
                Some(Binding::Now(src)) => Some(src),
                Some(Binding::Previous {
                    source, initial, ..
                }) => match source {
                    Source::Node { node: prev, .. } if prev == &node.id => Some(initial),
                    other => Some(other),
                },
                None => None,
            };
            match source {
                Some(Source::Node { node: producer, .. }) => {
                    scales.get(producer).copied().unwrap_or(NodeScale::Other)
                }
                _ => NodeScale::Other,
            }
        };
        let scale = match manifest.mode {
            Mode::Reduce | Mode::Prefix { .. } => NodeScale::Other,
            Mode::Scatter { base, .. } => match inherited(base as usize) {
                NodeScale::LargeDevice(shape) => NodeScale::LargeDevice(shape),
                _ => NodeScale::Other,
            },
            Mode::Map | Mode::Scan | Mode::Group { .. } => match &node.domain {
                Some(DomainSpec::Literal(Domain::Rows(n)))
                    if u64::from(*n) <= entelechy_kernel::FEW_ELEMENTS =>
                {
                    NodeScale::SmallRows(*n)
                }
                Some(DomainSpec::Literal(Domain::Grid(w, h)))
                    if u64::from(*w) * u64::from(*h) > LARGE_DEVICE_ELEMENTS =>
                {
                    NodeScale::LargeDevice(Shape::Grid)
                }
                Some(DomainSpec::Literal(Domain::Volume(w, h, d)))
                    if u64::from(*w) * u64::from(*h) * u64::from(*d) > LARGE_DEVICE_ELEMENTS =>
                {
                    NodeScale::LargeDevice(Shape::Volume)
                }
                Some(DomainSpec::Expr(_)) => large_output_shape
                    .map(NodeScale::LargeDevice)
                    .unwrap_or(NodeScale::Other),
                None => inherited(0),
                _ => NodeScale::Other,
            },
        };
        scales.insert(&node.id, scale);
    }

    // Adjacency map of reachable small control consumers for counting how many
    // downstream small nodes a root cross-device read pulls along.
    let mut small_consumers: BTreeMap<&NodeId, Vec<&NodeId>> = BTreeMap::new();
    for node in &graph.nodes {
        if !read.contains(&node.id) {
            continue;
        }
        let Some(manifest) = manifest_of(&node.kernel) else {
            continue;
        };
        if !matches!(manifest.mode, Mode::Map | Mode::Scan)
            || !matches!(scales.get(&node.id), Some(NodeScale::SmallRows(_)))
        {
            continue;
        }
        for binding in node.inputs.values() {
            let src = match binding {
                Binding::Now(src) => src,
                Binding::Previous { source, .. } => source,
            };
            if let Source::Node { node: producer, .. } = src
                && producer != &node.id
                && read.contains(producer)
            {
                small_consumers.entry(producer).or_default().push(&node.id);
            }
        }
    }

    let mut warnings = Vec::new();
    for node in &graph.nodes {
        if !read.contains(&node.id) {
            continue;
        }
        let Some(manifest) = manifest_of(&node.kernel) else {
            continue;
        };
        if !matches!(manifest.mode, Mode::Map | Mode::Scan) {
            continue;
        }
        let Some(NodeScale::SmallRows(elems)) = scales.get(&node.id).copied() else {
            continue;
        };
        let culprit = manifest.inputs.iter().find_map(|input| {
            let binding = node.inputs.get(&input.name)?;
            let src = match binding {
                Binding::Now(src) => src,
                Binding::Previous { source, .. } => source,
            };
            let Source::Node {
                node: producer,
                port: out_port,
            } = src
            else {
                return None;
            };
            if producer == &node.id {
                return None;
            }
            let Some(NodeScale::LargeDevice(_)) = scales.get(producer).copied() else {
                return None;
            };
            let prod_node = graph.node(producer)?;
            let prod_manifest = manifest_of(&prod_node.kernel)?;
            let out_shape = prod_manifest
                .outputs
                .iter()
                .find(|o| o.name == *out_port)?
                .ty
                .shape;
            matches!(out_shape, Shape::Grid | Shape::Volume).then_some((
                &input.name,
                producer,
                out_port,
                out_shape,
            ))
        });
        let Some((port, producer, out_port, shape)) = culprit else {
            continue;
        };
        let mut visited: BTreeSet<&NodeId> = BTreeSet::new();
        let mut queue: VecDeque<&NodeId> = VecDeque::new();
        visited.insert(&node.id);
        queue.push_back(&node.id);
        while let Some(cur) = queue.pop_front() {
            if let Some(nexts) = small_consumers.get(cur) {
                for &next in nexts {
                    if visited.insert(next) {
                        queue.push_back(next);
                    }
                }
            }
        }
        let downstream = visited.len().saturating_sub(1);
        let kind = match shape {
            Shape::Grid => "Grid",
            Shape::Volume => "Volume",
            Shape::Rows => "Rows",
        };
        let chain = if downstream > 0 {
            format!(" and {downstream} downstream small node(s)")
        } else {
            String::new()
        };
        let at = node.at.clone().unwrap_or_else(|| file.to_owned());
        warnings.push(format!(
            "{at}: warning: small node `{}` ({elems} element(s)) reads computed {kind} `{producer}.{out_port}` through `{port}`; on a device this pulls `{}`{chain} onto the device or triggers a mid-frame sync",
            node.id, node.id
        ));
    }
    warnings
}

/// Static asset-efficiency notes for file-backed scene inputs: flags file
/// inputs no reachable node reads, bound inputs whose reads are statically
/// dead (dropped or multiplied by zero), and `Grid`/`Volume` vector textures
/// whose reachable consumers only ever sample 1 or 2 channels.
fn input_asset_notes(
    document: &entelechy_language::Document,
    graph: &entelechy_graph::Graph,
    files: &entelechy_scene::Files,
    read: &std::collections::BTreeSet<entelechy_graph::NodeId>,
    by_kernel: &HashMap<&entelechy_ir::KernelId, &Compiled>,
    file: &str,
) -> Vec<String> {
    use entelechy_graph::{Binding, DomainExpr, DomainSpec, Source};
    use entelechy_ir::{Mode, PortUsage, Shape};

    #[derive(Default)]
    struct AssetUse {
        bound: bool,
        usage: PortUsage,
        conservative: bool,
    }

    let mut uses: HashMap<&str, AssetUse> = HashMap::new();
    fn mark_conservative<'a>(uses: &mut HashMap<&'a str, AssetUse>, source: &'a Source) {
        if let Source::External(name) = source {
            let entry = uses.entry(name.as_str()).or_default();
            entry.bound = true;
            entry.usage.read = true;
            entry.conservative = true;
        }
    }

    for (_, source) in &graph.outputs {
        mark_conservative(&mut uses, source);
    }
    for (_, source) in &graph.fallbacks {
        mark_conservative(&mut uses, source);
    }
    for font in &files.fonts {
        mark_conservative(&mut uses, &font.codes);
    }
    for fnode in &files.file_nodes {
        mark_conservative(&mut uses, &fnode.paths);
    }
    for fnode in &files.field_nodes {
        mark_conservative(&mut uses, &fnode.paths);
    }

    fn walk_domain_expr<'a>(
        expr: &'a DomainExpr,
        node: &'a entelechy_graph::Node,
        uses: &mut HashMap<&'a str, AssetUse>,
    ) {
        let mut mark_port = |port: &str, value_read: bool| {
            let Some(binding) = node.inputs.get(port) else {
                return;
            };
            let sources: [Option<&Source>; 2] = match binding {
                Binding::Now(s) => [Some(s), None],
                Binding::Previous {
                    source, initial, ..
                } => [Some(source), Some(initial)],
            };
            for src in sources.into_iter().flatten() {
                if let Source::External(name) = src {
                    let entry = uses.entry(name.as_str()).or_default();
                    entry.bound = true;
                    if value_read {
                        entry.usage.read = true;
                        entry.conservative = true;
                    } else {
                        entry.usage.metadata = true;
                    }
                }
            }
        };
        match expr {
            DomainExpr::Count(port) | DomainExpr::Size(port) => mark_port(port, false),
            DomainExpr::Value(port, _) => mark_port(port, true),
            DomainExpr::Vector(parts) | DomainExpr::Call(_, parts) => {
                for part in parts {
                    walk_domain_expr(part, node, uses);
                }
            }
            DomainExpr::Neg(inner) => walk_domain_expr(inner, node, uses),
            DomainExpr::Binary(_, a, b) => {
                walk_domain_expr(a, node, uses);
                walk_domain_expr(b, node, uses);
            }
            DomainExpr::Int(_)
            | DomainExpr::Float(_)
            | DomainExpr::Name(_)
            | DomainExpr::Context(_) => {}
        }
    }

    for node in &graph.nodes {
        if !read.contains(&node.id) {
            continue;
        }
        for awake in &node.awake {
            mark_conservative(&mut uses, &awake.source);
        }
        let Some((manifest, _, _, port_usages)) = by_kernel.get(&node.kernel) else {
            for binding in node.inputs.values() {
                match binding {
                    Binding::Now(s) => mark_conservative(&mut uses, s),
                    Binding::Previous {
                        source, initial, ..
                    } => {
                        mark_conservative(&mut uses, source);
                        mark_conservative(&mut uses, initial);
                    }
                }
            }
            continue;
        };
        match &node.domain {
            Some(DomainSpec::Expr(expr)) => walk_domain_expr(expr, node, &mut uses),
            None if manifest.mode != Mode::Reduce => {
                if let Some(first) = manifest.inputs.first()
                    && let Some(binding) = node.inputs.get(&first.name)
                {
                    let sources: [Option<&Source>; 2] = match binding {
                        Binding::Now(s) => [Some(s), None],
                        Binding::Previous {
                            source, initial, ..
                        } => [Some(source), Some(initial)],
                    };
                    for src in sources.into_iter().flatten() {
                        if let Source::External(name) = src {
                            let entry = uses.entry(name.as_str()).or_default();
                            entry.bound = true;
                            entry.usage.metadata = true;
                        }
                    }
                }
            }
            _ => {}
        }

        for (port_name, binding) in &node.inputs {
            let sources: [Option<&Source>; 2] = match binding {
                Binding::Now(s) => [Some(s), None],
                Binding::Previous {
                    source, initial, ..
                } => [Some(source), Some(initial)],
            };
            let port_idx = manifest.inputs.iter().position(|p| p.name == *port_name);
            for src in sources.into_iter().flatten() {
                let Source::External(name) = src else {
                    continue;
                };
                let entry = uses.entry(name.as_str()).or_default();
                entry.bound = true;
                let Some(idx) = port_idx else {
                    entry.usage.read = true;
                    entry.conservative = true;
                    continue;
                };
                if let Some(&pu) = port_usages.get(idx) {
                    entry.usage.merge(pu);
                    if pu.read && manifest.inputs[idx].element().lanes().is_none() {
                        entry.conservative = true;
                    }
                } else {
                    entry.usage.read = true;
                    entry.conservative = true;
                }
            }
        }
    }

    let mut notes = Vec::new();
    let mut seen: HashSet<&str> = HashSet::new();
    for asset in &files.assets {
        if asset.bytes || !seen.insert(asset.name.as_str()) {
            continue;
        }
        let decl = document.inputs.iter().find(|d| d.name.value == asset.name);
        let at = decl
            .map(|d| format!("{file}:{}:{}", d.name.span.line, d.name.span.column))
            .unwrap_or_else(|| file.to_owned());
        let label = decl
            .and_then(|d| d.file.as_ref().map(|s| s.value.clone()))
            .or_else(|| {
                asset
                    .path
                    .file_name()
                    .and_then(|s| s.to_str())
                    .map(str::to_owned)
            })
            .unwrap_or_else(|| asset.path.display().to_string());

        let Some(info) = uses.get(asset.name.as_str()) else {
            notes.push(format!(
                "{at}: nothing reads input `{}` (`{label}`), so loading it does no work",
                asset.name
            ));
            continue;
        };
        if !info.bound {
            notes.push(format!(
                "{at}: nothing reads input `{}` (`{label}`), so loading it does no work",
                asset.name
            ));
            continue;
        }
        if !info.usage.is_live() {
            if info.usage.dead_reads {
                notes.push(format!(
                    "{at}: input `{}` (`{label}`) is bound, but every read of it is dead (unused or multiplied by zero)",
                    asset.name
                ));
            } else {
                notes.push(format!(
                    "{at}: input `{}` (`{label}`) is bound, but no reachable Kernel reads it",
                    asset.name
                ));
            }
            continue;
        }
        if !info.usage.read || info.usage.written || info.conservative {
            continue;
        }
        let Some((shape, elem_ty, enc_name)) = parse_vector_grid_type(&asset.ty) else {
            continue;
        };
        let Some((n, scalar_ty)) = elem_ty.lanes() else {
            continue;
        };
        let n = usize::from(n);
        if !(2..=4).contains(&n) {
            continue;
        }
        let used_mask = info.usage.lanes & ((1u8 << n) - 1);
        let used_count = used_mask.count_ones() as usize;
        // Hardware GPU textures have no 3-channel color format (Vec4/BC7 is already the
        // narrowest color format, and dct+zlib omits opaque alpha automatically).
        if used_count == 0 || used_count >= n || (n == 4 && used_count == 3) {
            continue;
        }
        const NAMES: [&str; 4] = [".x", ".y", ".z", ".w"];
        const FLAGS: [&str; 4] = ["r", "g", "b", "a"];
        let active: Vec<&str> = (0..n)
            .filter(|&k| (used_mask & (1u8 << k)) != 0)
            .map(|k| NAMES[k])
            .collect();
        let shape_name = match shape {
            Shape::Grid => "Grid",
            Shape::Volume => "Volume",
            Shape::Rows => "Rows",
        };
        let enc_suffix = enc_name.map(|e| format!(" as {e}")).unwrap_or_default();
        let elem_name = match (scalar_ty, used_count) {
            (entelechy_ir::Type::Float, 1) => "Float",
            (entelechy_ir::Type::Float, 2) => "Vec2",
            (entelechy_ir::Type::Int, 1) => "Int",
            (entelechy_ir::Type::Int, 2) => "IVec2",
            (entelechy_ir::Type::Double, 1) => "Double",
            (entelechy_ir::Type::Double, 2) => "DVec2",
            _ => continue,
        };
        let narrow_ty = format!("{shape_name}<{elem_name}{enc_suffix}>");
        if used_count == 1 {
            let k = used_mask.trailing_zeros() as usize;
            let import_hint =
                if scalar_ty == entelechy_ir::Type::Float && enc_name == Some("unorm8") {
                    format!(
                        " (e.g. `entelechy-import --container field --channel {}`)",
                        FLAGS[k]
                    )
                } else {
                    String::new()
                };
            notes.push(format!(
                "{at}: input `{}` (`{}`) only reads channel {} (1 of {n}); narrowing to `{narrow_ty}`{import_hint} cuts storage and VRAM",
                asset.name, asset.ty, active[0]
            ));
        } else {
            notes.push(format!(
                "{at}: input `{}` (`{}`) only reads channels {} ({used_count} of {n}); narrowing to `{narrow_ty}` cuts storage and VRAM",
                asset.name,
                asset.ty,
                active.join(", ")
            ));
        }
    }

    notes
}

fn parse_vector_grid_type(
    ty: &str,
) -> Option<(entelechy_ir::Shape, entelechy_ir::Type, Option<&str>)> {
    use entelechy_ir::{Shape, Type};
    let ty = ty.trim();
    if ty == "Image" {
        return Some((Shape::Grid, Type::Vec4, None));
    }
    let (shape, inner) =
        if let Some(rest) = ty.strip_prefix("Grid<").and_then(|s| s.strip_suffix('>')) {
            (Shape::Grid, rest.trim())
        } else {
            let rest = ty
                .strip_prefix("Volume<")
                .and_then(|s| s.strip_suffix('>'))?;
            (Shape::Volume, rest.trim())
        };
    let (elem_str, enc_str) = match inner.split_once(" as ") {
        Some((e, enc)) => (e.trim(), Some(enc.trim())),
        None => (inner, None),
    };
    let elem_ty = elem_str.parse::<Type>().ok()?;
    Some((shape, elem_ty, enc_str))
}

/// What the compiler finds wrong in `document`'s functions (the one at
/// `path`), its inherited declarations given: kept by the document's
/// stamp and its reach's key (every document it reaches with its stamp,
/// [`crate::sources::declarations_keyed`]) where the store keeps what it
/// works out, so a check of many documents using one checks its functions
/// once, and a document unchanged since the last check, with all it
/// reaches, is not checked again.
fn functions_checked(
    store: &dyn Store,
    path: &Path,
    reach: Option<&str>,
    document: &entelechy_language::Document,
    inherited: (
        &[entelechy_language::StructDecl],
        &[entelechy_language::TypeAlias],
        &[entelechy_language::FnDecl],
    ),
) -> Vec<entelechy_compiler::CompileError> {
    if document.functions.is_empty() {
        return Vec::new();
    }
    let key = store
        .stamp(path)
        .zip(reach)
        .map(|(stamp, reach)| format!("{}@{stamp:?}|{reach}", path.display()));
    let kept = |parsed: &crate::store::Parsed, key: &String| {
        parsed
            .functions_checked
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(key)
            .cloned()
    };
    if let (Some(parsed), Some(key)) = (store.parsed(), &key)
        && let Some(errors) = kept(parsed, key)
    {
        return errors;
    }
    // Persistent cross-process content-addressed clean-verdict lookup:
    // keyed strictly by portable (path-independent) AST definitions so
    // editing one file skips re-checking functions in unchanged imports.
    let own_s: Vec<&_> = document.structs.iter().collect();
    let own_t: Vec<&_> = document.types.iter().collect();
    let own_f: Vec<&_> = document.functions.iter().collect();
    let inh_s: Vec<&_> = inherited.0.iter().collect();
    let inh_t: Vec<&_> = inherited.1.iter().collect();
    let inh_f: Vec<&_> = inherited.2.iter().collect();
    let own_key = crate::sources::portable_decls_slice_key(store, &own_s, &own_t, &own_f);
    let inh_key = crate::sources::portable_decls_slice_key(store, &inh_s, &inh_t, &inh_f);
    let digest = crate::ir_cache::fn_check_key(&own_key, &inh_key);
    if crate::ir_cache::fn_check_hit(&digest) {
        if let (Some(parsed), Some(key)) = (store.parsed(), key) {
            let mut checked = parsed
                .functions_checked
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if checked.len() >= 4096 {
                checked.clear();
            }
            checked.insert(key, Vec::new());
        }
        return Vec::new();
    }
    let errors = entelechy_compiler::check_functions_each(document, inherited);
    if errors.is_empty() {
        crate::ir_cache::fn_check_put(digest);
    }
    if let (Some(parsed), Some(key)) = (store.parsed(), key) {
        let mut checked = parsed
            .functions_checked
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        // A long session's edits leave keys behind; they go when there
        // are many.
        if checked.len() >= 4096 {
            checked.clear();
        }
        checked.insert(key, errors.clone());
    }
    errors
}

/// What checking `path`, a document a checked document uses, finds: what
/// the compiler finds wrong in its functions and, when `published`, its
/// Kernels, said from `root`. Kept where the store keeps what it works out,
/// by the document, its stamp, its reach's key and how it is said, so a
/// document used by many is checked once, and again only when it or what
/// it reaches changes.
fn check_used(
    store: &dyn Store,
    naming: &crate::sources::Naming<'_>,
    path: &Path,
    root: &Path,
    published: bool,
    show_ir: bool,
) -> UsedChecked {
    let mut lines = Vec::new();
    let mut compiled = Vec::new();
    let mut fixes = Vec::new();
    // Parsed once per stamp, reusing both cached text and AST.
    let (text, parsed) = match store.document_with_text(path) {
        Ok(pair) => pair,
        Err(DocumentError::Io(error)) => {
            lines.push((true, format!("{}: {error}", path.display())));
            return (lines, compiled, fixes);
        }
        Err(DocumentError::Parse(_)) => {
            return (lines, compiled, fixes); // reported by `used_documents`
        }
    };
    let dir = path.parent().unwrap_or_else(|| Path::new("."));
    let checked_key = |reach: &str| {
        store.stamp(path).map(|stamp| {
            format!(
                "{}@{stamp:?}|{reach}|{}|{published}|{show_ir}",
                path.display(),
                root.display()
            )
        })
    };
    // Walk `uses` once: check `used_checked` first, and on a miss scope from
    // the already-walked reach without walking the `use` graph a second time.
    let walked = naming.reach(
        Some(path),
        dir,
        &parsed.uses,
        entelechy_language::Own::of(&parsed),
    );
    if let Ok(ref walked) = walked
        && let Some(reach) = walked.key()
        && let (Some(stored), Some(key)) = (store.parsed(), checked_key(reach))
        && let Some(found) = stored
            .used_checked
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&key)
    {
        return found.clone();
    }
    let mut used_document = (*parsed).clone();
    let mut key = None;
    let scoped = walked.and_then(|walked| {
        let reach_key = walked.key().map(str::to_owned);
        naming
            .scope(entelechy_language::Own::of(&used_document), &walked)
            .map(|declarations| (declarations, reach_key))
    });
    match scoped {
        Ok((
            entelechy_language::Declarations {
                structs,
                types,
                functions,
                qualified,
            },
            reach,
        )) => {
            used_document.unqualify(&qualified);
            key = reach.as_deref().and_then(checked_key);
            for error in functions_checked(
                store,
                path,
                reach.as_deref(),
                &used_document,
                (&structs, &types, &functions),
            ) {
                let held = held((&structs, &types, &functions));
                let at = written_in(path, held, &error);
                let said = located(store, said(held, &error), &at, root, &[]);
                let line = format!("{}:{said}", at.display());
                if let Some(fix) = said.fix.as_deref().cloned() {
                    fixes.push((line.clone(), fix));
                }
                lines.push((true, line));
            }
            used_document.resolve((&structs, &types, &functions))
        }
        Err(error) => lines.push((true, format!("{}: {error}", path.display()))),
    }
    let kernels: &[entelechy_language::Kernel] = if published {
        &used_document.kernels
    } else {
        &[]
    };
    for kernel in kernels {
        match crate::kernels::compiled_in(store, path, &text, kernel) {
            Ok(module) => {
                compiled.push((
                    module.manifest.clone(),
                    module.structs.clone(),
                    first_counted_against(&module),
                    entelechy_ir::input_usage(&module),
                ));
                if let Some(large) = large(&module) {
                    lines.push((false, format!("{}: {large}", path.display())));
                }
                if show_ir {
                    lines.push((
                        false,
                        format!("{}: {}\n{module}", path.display(), module.manifest.id),
                    ));
                }
            }
            Err(error) => {
                let held = entelechy_language::Held::of(kernel);
                let at = written_in(path, held, &error);
                let said = located(store, said(held, &error), &at, root, &[]);
                let line = format!("{}:{said}", at.display());
                if let Some(fix) = said.fix.as_deref().cloned() {
                    fixes.push((line.clone(), fix));
                }
                lines.push((true, line));
            }
        }
    }
    if let (Some(parsed), Some(key)) = (store.parsed(), key) {
        let mut kept = parsed
            .used_checked
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        // A long session's edits leave keys behind; they go when there
        // are many.
        if kept.len() >= 4096 {
            kept.clear();
        }
        kept.insert(key, (lines.clone(), compiled.clone(), fixes.clone()));
    }
    (lines, compiled, fixes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::Memory;

    #[test]
    fn check_flags_unused_dead_zeroed_and_narrowable_texture_inputs_without_rgb_false_positives() {
        let mem = Memory::default();
        let scene = r#"
fn unpack_xy(v: Vec4) -> Vec2 {
    let t = v * 2.0 - 1.0;
    return vec2(t.x, t.y);
}

kernel demo.shade@1 {
    requires { field.read; field.write; }
    input albedo: Grid<Vec4 as unorm8>;
    input normal_rgba: Grid<Vec4 as unorm8>;
    input sss_rgba: Grid<Vec4 as unorm8>;
    input dead_tex: Grid<Vec4 as unorm8>;
    output out: Grid<Vec4>;
    compute {
        let uv = coord() + vec2(0.5, 0.5);
        let alb = at_linear(albedo, uv);
        let nxy = unpack_xy(at_linear(normal_rgba, uv));
        let sss = at_linear(sss_rgba, uv).z;
        let dead = at_linear(dead_tex, uv * size(dead_tex));
        let rgb = vec3(alb.x + nxy.x + dead.x * 0.0, alb.y + nxy.y, alb.z * sss);
        return vec4(rgb, 1.0);
    }
}

input albedo: Grid<Vec4 as unorm8> = "albedo.field";
input normal_rgba: Grid<Vec4 as unorm8> = "normal.field";
input sss_rgba: Grid<Vec4 as unorm8> = "sss.field";
input dead_tex: Grid<Vec4 as unorm8> = "dead.field";
input orphan: Grid<Float as unorm8> = "orphan.field";

node shade: demo.shade@1 {
    albedo <- albedo;
    normal_rgba <- normal_rgba;
    sss_rgba <- sss_rgba;
    dead_tex <- dead_tex;
    domain = vec2(16, 16);
}
output result <- shade.out;
"#;
        mem.put(Path::new("scene.esn"), scene.as_bytes().to_vec());
        let checked = check_document(&mem, Path::new("scene.esn"), false);
        assert_eq!(
            checked.problems(),
            0,
            "unexpected problems: {:?}",
            checked.lines
        );

        let notes: Vec<&str> = checked
            .lines
            .iter()
            .filter(|(problem, _)| !*problem)
            .map(|(_, line)| line.as_str())
            .collect();
        let joined = notes.join("\n");

        assert!(
            notes
                .iter()
                .any(|l| l.contains("nothing reads input `orphan`")),
            "expected orphan unused-input note in:\n{joined}"
        );
        assert!(
            notes
                .iter()
                .any(|l| l.contains("input `dead_tex`") && l.contains("every read of it is dead")),
            "expected dead_tex zeroed-read note in:\n{joined}"
        );
        assert!(
            notes.iter().any(|l| {
                l.contains("input `sss_rgba`")
                    && l.contains("only reads channel .z (1 of 4)")
                    && l.contains("Grid<Float as unorm8>")
                    && l.contains("--channel b")
            }),
            "expected sss_rgba single-channel narrowing note in:\n{joined}"
        );
        assert!(
            notes.iter().any(|l| {
                l.contains("input `normal_rgba`")
                    && l.contains("only reads channels .x, .y (2 of 4)")
                    && l.contains("Grid<Vec2 as unorm8>")
            }),
            "expected normal_rgba 2-channel narrowing note in:\n{joined}"
        );
        assert!(
            !notes.iter().any(|l| l.contains("input `albedo`")),
            "RGB Vec4 texture must not produce a false-positive channel warning:\n{joined}"
        );
    }

    #[test]
    fn check_rejects_unknown_producer_output_port_on_outputs_and_bindings() {
        let store = crate::store::Memory::default();
        store.put(
            Path::new("kernels/k.ent"),
            br#"kernel test.src@1 {
    requires { field.write; }
    output result: Image;
    compute { return vec4(1.0, 0.0, 0.0, 1.0); }
}
kernel test.dst@1 {
    requires { field.read; field.write; }
    input img: Image;
    output out: Image;
    compute { return sample(img); }
}
"#
            .to_vec(),
        );
        store.put(
            Path::new("scene_bad_out.esn"),
            br#"use "kernels/k.ent";
node a: test.src@1 { domain = vec2(8, 8); }
output picture <- a.wrong_port;
"#
            .to_vec(),
        );
        let checked_out = check_document(&store, Path::new("scene_bad_out.esn"), false);
        assert!(
            checked_out.lines.iter().any(|(problem, line)| {
                *problem
                    && line.contains("node `a` has no output `wrong_port`")
                    && line.contains("`result`")
            }),
            "expected missing output port diagnostic, got: {:?}",
            checked_out.lines
        );

        store.put(
            Path::new("scene_bad_edge.esn"),
            br#"use "kernels/k.ent";
node a: test.src@1 { domain = vec2(8, 8); }
node b: test.dst@1 { img <- a.nope; domain = vec2(8, 8); }
output picture <- b.out;
"#
            .to_vec(),
        );
        let checked_edge = check_document(&store, Path::new("scene_bad_edge.esn"), false);
        assert!(
            checked_edge.lines.iter().any(|(problem, line)| {
                *problem
                    && line.contains("node `a` has no output `nope`")
                    && line.contains("`result`")
            }),
            "expected missing edge producer output port diagnostic, got: {:?}",
            checked_edge.lines
        );
    }
}
