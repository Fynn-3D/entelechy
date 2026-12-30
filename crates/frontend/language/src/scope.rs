//! The names a document sees through `use`. The loader finds the
//! documents and which uses which; the names are the language's.
//!
//! Functions, structs and types are scoped by document: a name reaches
//! what its own document declares, or else the one declaration of that
//! name in the documents its own `use` items name, not what those use in
//! turn (a struct or type several declare alike, each name in it reaching
//! the same declarations, is one). The using document's own declarations are its own; a
//! declaration it sees by a name keeps the name, and any other of that
//! name is renamed `name@source`, each gathered declaration naming what
//! its own document sees. A function of a builtin's name stands for it in
//! its own document only.
//!
//! A name qualified by a package, `random::fbm2`, reaches the one
//! declaration of that name in the documents of that package the writing
//! document uses: two packages may declare one name, and a document using
//! both names each by its package. The qualified name is written by the
//! name the declaration it reaches holds, so it never reaches the IR.

use std::cell::{OnceCell, RefCell};
use std::collections::{BTreeSet, HashMap, HashSet};

use crate::reach::{Slot, index_slots};
use crate::rename::{visit_block_until, visit_type_words, visit_type_words_until};
use crate::{
    Document, FnDecl, Kernel, NodeKind, Origin, Own, Spanned, StructDecl, TypeAlias, renamed_type,
};

/// What a document's `use` items bring in: structs, type aliases and
/// functions, each under the name the using document's view gives it; and
/// the names the using document writes qualified by a package, each with
/// the name the declaration it reaches holds.
#[derive(Clone, Debug, Default)]
pub struct Declarations {
    /// The structs.
    pub structs: Vec<StructDecl>,
    /// The type aliases.
    pub types: Vec<TypeAlias>,
    /// The functions.
    pub functions: Vec<FnDecl>,
    /// The qualified names the using document writes.
    pub qualified: Qualified,
}

impl Declarations {
    /// The structs, types and functions, as a Kernel holds them.
    pub fn held(&self) -> (&[StructDecl], &[TypeAlias], &[FnDecl]) {
        (&self.structs, &self.types, &self.functions)
    }
}

/// Names a document writes qualified by a package (`random::fbm2`),
/// each with the name of the declaration it reaches: a function called,
/// or a struct or type named.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Qualified {
    /// Functions called.
    pub calls: Vec<(String, String)>,
    /// Structs and types named.
    pub types: Vec<(String, String)>,
}

impl Qualified {
    /// The name the declaration `name` reaches holds, called (`call`) or
    /// named as a type; none for a name not qualified.
    pub fn of(&self, name: &str, call: bool) -> Option<String> {
        let names = if call { &self.calls } else { &self.types };
        names
            .iter()
            .find(|(written, _)| written == name)
            .map(|(_, held)| held.clone())
    }

    /// Whether it holds no name.
    pub fn is_empty(&self) -> bool {
        self.calls.is_empty() && self.types.is_empty()
    }
}

/// Qualified names as written, each with the name the declaration it
/// reaches holds.
type QualifiedNames = Vec<(String, String)>;

/// A name qualified by a package, `random::fbm2`, as the package's name
/// and the name it declares.
pub fn qualified(name: &str) -> Option<(&str, &str)> {
    name.split_once("::")
}

/// Why the qualified `name`, written by `writer` (a document as a message
/// writes it) that uses `uses`, reaches no declaration of its `kind`:
/// the document uses no package of that name, or the package declares
/// none, the nearest of what it declares (`declared`) said.
fn unreached(
    sources: &[Source<'_>],
    uses: &BTreeSet<usize>,
    writer: &str,
    name: &str,
    declared: &dyn Fn(&Source<'_>) -> Vec<String>,
) -> String {
    let (package, plain) = qualified(name).unwrap_or(("", name));
    let theirs: Vec<&Source<'_>> = uses
        .iter()
        .map(|&f| &sources[f])
        .filter(|source| source.package.as_deref() == Some(package))
        .collect();
    if theirs.is_empty() {
        return format!(
            "`{name}` names the package `{package}`, which {writer} does not use: `use \"{package}.entpkg\";` brings it in"
        );
    }
    let known: Vec<String> = theirs.iter().flat_map(|source| declared(source)).collect();
    let near = crate::did_you_mean(plain, known.iter().map(String::as_str));
    format!("`{name}`: the package `{package}` declares no `{plain}`{near}")
}

/// Every name a source declares, functions, structs and types.
fn every_name(source: &Source<'_>) -> Vec<String> {
    source
        .functions
        .iter()
        .map(|d| d.name.value.clone())
        .chain(source.structs.iter().map(|d| d.name.value.clone()))
        .chain(source.types.iter().map(|d| d.name.value.clone()))
        .collect()
}

/// A document reached through `use`, as the loader found it: the name a
/// message and a scoped name write it by, what it declares, and the
/// documents it uses directly, by their place among the sources.
pub struct Source<'a> {
    /// How the document is written in messages and scoped names.
    pub name: String,
    /// Its functions.
    pub functions: &'a [FnDecl],
    /// Its structs.
    pub structs: &'a [StructDecl],
    /// Its types.
    pub types: &'a [TypeAlias],
    /// The sources it uses directly.
    pub uses: Vec<usize>,
    /// The package it belongs to, by name; none outside a package. A name
    /// qualified by a package (`random::fbm2`) reaches what that
    /// package's documents declare.
    pub package: Option<String>,
}

/// The name a declaration of the source written `source` takes where
/// another holds its own name.
fn scoped_name(name: &str, source: &str) -> String {
    format!("{name}@{source}")
}

/// The name a call to `name` takes where its document sees no
/// declaration of it: one no declaration holds, written `name` again in
/// a message ([`written_name`]).
fn unseen_name(name: &str) -> String {
    format!("{name}@")
}

/// A name as its source writes it: a scoped or unseen name without what
/// follows its `@`.
pub fn written_name(name: &str) -> &str {
    name.split('@').next().unwrap_or(name)
}

/// The declarations the using document reaches. `sources` are every
/// document reached, each after the ones it uses (as a walk of the `use`
/// items finds them); `direct` the ones the using document's own `use`
/// items name; `own` what it declares itself; `is_builtin` the language's
/// builtins by name.
pub fn scope(
    sources: &[Source<'_>],
    direct: &[usize],
    own: Own<'_>,
    is_builtin: &dyn Fn(&str) -> bool,
) -> Result<Declarations, String> {
    let mut reach = Reach::of(sources);
    // What the document's own code mentions: a declaration it does not
    // see stays out of its way by a name of its own only when the
    // document reaches for that name; one it never mentions is left as
    // it is, and the names stay plain.
    let mentioned = OnceCell::new();
    let mentions = |name: &str| match own.document {
        Some(document) => mentioned
            .get_or_init(|| document.mention_refs())
            .contains(name),
        None => true,
    };
    // The names the using document writes qualified by a package.
    let mut written: Vec<String> = match own.document {
        Some(document) => mentioned
            .get_or_init(|| document.mention_refs())
            .iter()
            .filter(|name| qualified(name).is_some())
            .map(|&name| name.to_owned())
            .collect(),
        None => Vec::new(),
    };
    written.sort_unstable();
    let (structs, types, qualified_types) = scoped_types(
        reach.declared,
        &mut reach.functions,
        sources,
        direct,
        own,
        &mentions,
        &written,
    )?;
    let (functions, qualified_calls) = scoped(
        reach.functions,
        sources,
        direct,
        own.functions,
        is_builtin,
        &mentions,
        &written,
    )?;
    // Each qualified name reaches a function, or a struct or type.
    if let Some(name) = written.iter().find(|name| {
        !qualified_calls.iter().any(|(q, _)| q == *name)
            && !qualified_types.iter().any(|(q, _)| q == *name)
    }) {
        let mut top = BTreeSet::new();
        closure(direct, &mut top);
        return Err(unreached(sources, &top, "this document", name, &every_name));
    }
    Ok(Declarations {
        structs,
        types,
        functions,
        qualified: Qualified {
            calls: qualified_calls,
            types: qualified_types,
        },
    })
}

/// A struct or a type a document declares.
#[derive(Clone)]
enum Declared {
    Struct(StructDecl),
    Type(TypeAlias),
}

/// Borrowed view of a [`Declared`], avoiding clones when comparing against
/// the using document's own declarations.
#[derive(Clone, Copy)]
enum DeclaredRef<'a> {
    Struct(&'a StructDecl),
    Type(&'a TypeAlias),
}

impl Declared {
    fn as_ref(&self) -> DeclaredRef<'_> {
        match self {
            Declared::Struct(d) => DeclaredRef::Struct(d),
            Declared::Type(d) => DeclaredRef::Type(d),
        }
    }

    fn name(&self) -> &str {
        match self {
            Declared::Struct(d) => &d.name.value,
            Declared::Type(d) => &d.name.value,
        }
    }

    /// Whether `other` declares the same: a struct with the same fields in
    /// the same order, or a type of the same target.
    fn same(&self, other: &Declared) -> bool {
        self.same_ref(other.as_ref())
    }

    fn same_ref(&self, other: DeclaredRef<'_>) -> bool {
        match (self, other) {
            (Declared::Struct(a), DeclaredRef::Struct(b)) => {
                a.generics
                    .iter()
                    .map(|g| &g.value)
                    .eq(b.generics.iter().map(|g| &g.value))
                    && a.fields
                        .iter()
                        .map(|(name, ty)| (&name.value, &ty.value))
                        .eq(b.fields.iter().map(|(name, ty)| (&name.value, &ty.value)))
            }
            (Declared::Type(a), DeclaredRef::Type(b)) => {
                a.generics
                    .iter()
                    .map(|g| &g.value)
                    .eq(b.generics.iter().map(|g| &g.value))
                    && a.target.value == b.target.value
            }
            _ => false,
        }
    }

    /// Visits the names it writes for types: its fields' types, or its target's;
    /// an enum's variants name none.
    fn visit_names<'a>(&'a self, mut seen: impl FnMut(&'a str)) {
        match self {
            Declared::Struct(d) => {
                for (_, ty) in &d.fields {
                    visit_type_words(&ty.value, &mut seen);
                }
            }
            Declared::Type(d) if d.payload_enum.is_some() => {
                d.visit_payload_types(|ty| visit_type_words(ty, &mut seen));
            }
            Declared::Type(d) if d.variants().is_none() => {
                visit_type_words(&d.target.value, seen);
            }
            Declared::Type(_) => {}
        }
    }

    /// Like [`Declared::visit_names`], stopping early as soon as `predicate`
    /// returns `true`.
    fn visit_names_until<'a>(&'a self, mut predicate: impl FnMut(&'a str) -> bool) -> bool {
        match self {
            Declared::Struct(d) => d
                .fields
                .iter()
                .any(|(_, ty)| visit_type_words_until(&ty.value, &mut predicate)),
            Declared::Type(d) if d.payload_enum.is_some() => {
                let mut found = false;
                d.visit_payload_types(|ty| {
                    if !found && visit_type_words_until(ty, &mut predicate) {
                        found = true;
                    }
                });
                found
            }
            Declared::Type(d) if d.variants().is_none() => {
                visit_type_words_until(&d.target.value, predicate)
            }
            Declared::Type(_) => false,
        }
    }

    /// This declaration as written in `document`.
    fn written_in(&self, document: std::sync::Arc<str>) -> Declared {
        let origin = |name: &Spanned<String>| {
            Some(Origin {
                document,
                name: name.value.clone(),
            })
        };
        match self {
            Declared::Struct(d) => Declared::Struct(StructDecl {
                origin: origin(&d.name),
                ..d.clone()
            }),
            Declared::Type(d) => Declared::Type(TypeAlias {
                origin: origin(&d.name),
                ..d.clone()
            }),
        }
    }

    /// This declaration named `name`, each struct or type named in it that
    /// `rename` maps written by the new name.
    fn renamed(&self, name: String, rename: &dyn Fn(&str) -> Option<String>) -> Declared {
        let retype = |ty: &Spanned<String>| Spanned {
            value: renamed_type(&ty.value, rename),
            span: ty.span,
        };
        match self {
            Declared::Struct(d) => Declared::Struct(StructDecl {
                origin: d.origin.clone(),
                name: Spanned {
                    value: name,
                    span: d.name.span,
                },
                generics: d.generics.clone(),
                fields: d
                    .fields
                    .iter()
                    .map(|(field, ty)| (field.clone(), retype(ty)))
                    .collect(),
            }),
            // A unit enum's variants name no type; a payloaded enum retypes its payload fields.
            Declared::Type(d) => {
                let payload_enum = d.retyped_payload(rename);
                let target = if let Some(variants) = &payload_enum {
                    Spanned {
                        value: TypeAlias::format_payload_enum(variants),
                        span: d.target.span,
                    }
                } else if d.variants().is_some() {
                    d.target.clone()
                } else {
                    retype(&d.target)
                };
                Declared::Type(TypeAlias {
                    origin: d.origin.clone(),
                    name: Spanned {
                        value: name,
                        span: d.name.span,
                    },
                    generics: d.generics.clone(),
                    target,
                    payload_enum,
                })
            }
        }
    }
}

/// Whether `decl`'s signature or body names a struct or type matching
/// `predicate`, visiting the exact names [`FnDecl::retyped`] consults and
/// stopping early.
fn fn_retype_names_until<'a>(decl: &'a FnDecl, mut predicate: impl FnMut(&'a str) -> bool) -> bool {
    decl.args
        .iter()
        .any(|(_, ty)| visit_type_words_until(&ty.value, &mut predicate))
        || visit_type_words_until(&decl.ret.value, &mut predicate)
        || visit_block_until(&decl.body, &mut |name, call| !call && predicate(name))
        || decl
            .requires
            .iter()
            .chain(&decl.ensures)
            .any(|(_, cond)| crate::rename::visit_until(cond, &mut |name, call| !call && predicate(name)))
}

/// The declarations among `candidates` (those of one name) the document `file`
/// reaches, by their place in `declared`: its own, or else those of the
/// documents it uses.
fn reaching_from_candidates(
    declared: &[(Declared, Vec<usize>)],
    candidates: &[usize],
    sources: &[Source<'_>],
    file: usize,
) -> Vec<usize> {
    let of = |within: &dyn Fn(usize) -> bool| -> Vec<usize> {
        candidates
            .iter()
            .copied()
            .filter(|&i| declared[i].1.iter().any(|&f| within(f)))
            .collect()
    };
    let own = of(&|f| f == file);
    if own.is_empty() {
        of(&|f| sources[file].uses.contains(&f))
    } else {
        own
    }
}

/// Whether the declaration at `at` is alike to the using document's own
/// `mine`: written alike, and each name it writes reaching, from every
/// document that writes it, what that name reaches from the using
/// document, which sees its own declarations (`own_by_name`) or else those of
/// the documents it uses (`direct`).
#[allow(clippy::too_many_arguments)]
fn alike_to_own(
    declared: &[(Declared, Vec<usize>)],
    by_name: &HashMap<&str, Slot>,
    sources: &[Source<'_>],
    direct: &[usize],
    own_by_name: &HashMap<&str, DeclaredRef<'_>>,
    at: usize,
    mine: DeclaredRef<'_>,
    depth: usize,
) -> bool {
    let (decl, files) = &declared[at];
    if depth > 16 || !decl.same_ref(mine) {
        return false;
    }
    !decl.visit_names_until(|name| {
        let candidates = by_name.get(name).map_or(&[][..], Slot::as_slice);
        let used: Vec<usize> = candidates
            .iter()
            .copied()
            .filter(|&i| declared[i].1.iter().any(|f| direct.contains(f)))
            .collect();
        let theirs = own_by_name.get(name).copied();
        !files.iter().all(|&file| {
            let reached = reaching_from_candidates(declared, candidates, sources, file);
            match theirs {
                Some(own) => matches!(reached.as_slice(), [one]
                    if alike_to_own(declared, by_name, sources, direct, own_by_name, *one, own, depth + 1)),
                None => reached == used,
            }
        })
    })
}

/// Every source's functions, dependencies first, and each distinct struct
/// or type with every source that declares it.
struct Reach {
    functions: Vec<(FnDecl, usize)>,
    declared: Vec<(Declared, Vec<usize>)>,
}

impl Reach {
    fn of(sources: &[Source<'_>]) -> Self {
        let mut functions = Vec::new();
        let mut declared: Vec<(Declared, Vec<usize>)> = Vec::new();
        let mut by_name: HashMap<String, Vec<usize>> = HashMap::new();
        for (file, source) in sources.iter().enumerate() {
            // Each declaration knows where it was written, and as what.
            let document: std::sync::Arc<str> = source.name.as_str().into();
            let origin = |name: &Spanned<String>| {
                Some(Origin {
                    document: document.clone(),
                    name: name.value.clone(),
                })
            };
            for decl in source.functions {
                functions.push((
                    FnDecl {
                        origin: origin(&decl.name),
                        ..decl.clone()
                    },
                    file,
                ));
            }
            let mine = source
                .structs
                .iter()
                .map(|d| {
                    Declared::Struct(StructDecl {
                        origin: origin(&d.name),
                        ..d.clone()
                    })
                })
                .chain(source.types.iter().map(|d| {
                    Declared::Type(TypeAlias {
                        origin: origin(&d.name),
                        ..d.clone()
                    })
                }));
            for decl in mine {
                let existing = by_name.get(decl.name()).and_then(|indices| {
                    indices.iter().copied().find(|&i| declared[i].0.same(&decl))
                });
                match existing {
                    Some(i) => {
                        let files = &mut declared[i].1;
                        if !files.contains(&file) {
                            files.push(file);
                        }
                    }
                    None => {
                        let index = declared.len();
                        by_name
                            .entry(decl.name().to_owned())
                            .or_default()
                            .push(index);
                        declared.push((decl, vec![file]));
                    }
                }
            }
        }
        // Declarations written alike are one only where each name they
        // write reaches the same declarations from every document that
        // writes them: those that reach others are another declaration.
        while let Some((at, apart)) = (0..declared.len()).find_map(|at| {
            let (decl, files) = &declared[at];
            if files.len() < 2 {
                return None;
            }
            let mut names: Vec<&str> = Vec::new();
            decl.visit_names(|name| names.push(name));
            let reached = |file: usize| -> Vec<Vec<usize>> {
                names
                    .iter()
                    .map(|name| {
                        let candidates = by_name.get(*name).map_or(&[][..], Vec::as_slice);
                        reaching_from_candidates(&declared, candidates, sources, file)
                    })
                    .collect()
            };
            let first = reached(files[0]);
            let apart: Vec<usize> = files[1..]
                .iter()
                .copied()
                .filter(|&file| reached(file) != first)
                .collect();
            (!apart.is_empty()).then_some((at, apart))
        }) {
            declared[at].1.retain(|file| !apart.contains(file));
            let document: std::sync::Arc<str> = sources[apart[0]].name.as_str().into();
            let decl = declared[at].0.written_in(document);
            let index = declared.len();
            if let Some(indices) = by_name.get_mut(decl.name()) {
                indices.push(index);
            }
            declared.push((decl, apart));
        }
        Self {
            functions,
            declared,
        }
    }
}

/// The sources `from` names: what a document sees is what it uses, not
/// what those use in turn.
fn closure(from: &[usize], out: &mut BTreeSet<usize>) {
    out.extend(from.iter().copied());
}

/// The gathered structs and types, each under one name in the using
/// document's reach, as [`scoped`] names functions: a name two distinct
/// declarations share, or one the using document declares itself, is
/// the using document's own, or else the one it reaches; every other
/// declaration of it is renamed `name@source`; the using document's own
/// declaration alike to the one it reaches is that one, and no clash.
/// Each gathered declaration, and each gathered function, then names the
/// structs and types its own document sees. A name a document reaches
/// two declarations of, and declares neither, is refused where that
/// document names it.
fn scoped_types(
    declared: Vec<(Declared, Vec<usize>)>,
    functions: &mut Vec<(FnDecl, usize)>,
    sources: &[Source<'_>],
    direct: &[usize],
    own: Own<'_>,
    mentions: &dyn Fn(&str) -> bool,
    written: &[String],
) -> Result<(Vec<StructDecl>, Vec<TypeAlias>, QualifiedNames), String> {
    let split = |declared: Vec<Declared>| {
        let mut structs = Vec::new();
        let mut types = Vec::new();
        for decl in declared {
            match decl {
                Declared::Struct(d) => structs.push(d),
                Declared::Type(d) => types.push(d),
            }
        }
        (structs, types)
    };
    enum ScopedTypes {
        Fast(Vec<bool>),
        Slow {
            out: Vec<Declared>,
            functions: Vec<(FnDecl, usize)>,
            qualified: QualifiedNames,
        },
    }
    let outcome = {
        let by_name = index_slots(&declared, |(d, _)| d.name());
        let named = |name: &str| by_name.get(name).map_or(0, |slot| slot.as_slice().len());
        // What the using document declares itself of a name, if anything: a
        // declaration alike to the one it reaches is that one.
        let mut own_by_name: HashMap<&str, DeclaredRef<'_>> =
            HashMap::with_capacity(own.structs.len() + own.types.len());
        for d in own.structs {
            own_by_name
                .entry(d.name.value.as_str())
                .or_insert(DeclaredRef::Struct(d));
        }
        for d in own.types {
            own_by_name
                .entry(d.name.value.as_str())
                .or_insert(DeclaredRef::Type(d));
        }
        let alike = |at: usize, mine: DeclaredRef<'_>| {
            alike_to_own(
                &declared,
                &by_name,
                sources,
                direct,
                &own_by_name,
                at,
                mine,
                0,
            )
        };
        let own_differs = |name: &str| {
            own_by_name.get(name).is_some_and(|&mine| {
                by_name
                    .get(name)
                    .is_some_and(|slot| slot.as_slice().iter().any(|&at| !alike(at, mine)))
            })
        };
        let clashing = |name: &str| named(name) > 1 || own_differs(name);
        // A reached declaration the using document makes alike itself is its
        // own, and is not gathered again.
        let own_alike = |at: usize| {
            own_by_name
                .get(declared[at].0.name())
                .is_some_and(|&mine| alike(at, mine))
        };
        let mut top = BTreeSet::new();
        closure(direct, &mut top);
        let reaches: Vec<OnceCell<BTreeSet<usize>>> =
            (0..sources.len()).map(|_| OnceCell::new()).collect();
        let reached_for = |file: usize| -> &BTreeSet<usize> {
            reaches[file].get_or_init(|| {
                let mut reached = BTreeSet::new();
                closure(&sources[file].uses, &mut reached);
                reached
            })
        };
        // The declarations of `name` a set of documents reaches.
        let reaching = |name: &str, reached: &BTreeSet<usize>| -> Vec<usize> {
            let Some(slot) = by_name.get(name) else {
                return Vec::new();
            };
            slot.as_slice()
                .iter()
                .copied()
                .filter(|&i| declared[i].1.iter().any(|file| reached.contains(file)))
                .collect()
        };
        // The declarations a name qualified by a package reaches from a set of
        // documents: those of its name in that package's documents among them.
        let reaching_qualified = |name: &str, reached: &BTreeSet<usize>| -> Vec<usize> {
            let Some((package, plain)) = qualified(name) else {
                return Vec::new();
            };
            let Some(slot) = by_name.get(plain) else {
                return Vec::new();
            };
            slot.as_slice()
                .iter()
                .copied()
                .filter(|&i| {
                    declared[i].1.iter().any(|&file| {
                        reached.contains(&file) && sources[file].package.as_deref() == Some(package)
                    })
                })
                .collect()
        };
        // A name a gathered document declares, which a gathered declaration
        // or function names from a document that neither declares nor sees it.
        let unseen = |file: usize, name: &str| {
            let Some(slot) = by_name.get(name) else {
                return false;
            };
            let indices = slot.as_slice();
            if indices.iter().any(|&i| declared[i].1.contains(&file)) {
                return false;
            }
            let reached = reached_for(file);
            !indices
                .iter()
                .any(|&i| declared[i].1.iter().any(|f| reached.contains(f)))
        };
        // Nothing declared twice, nothing the using document declares, and
        // nothing it mentions but does not see: every name is plain, as
        // written.
        let seen = |files: &[usize]| files.iter().any(|file| top.contains(file));
        let fast = written.is_empty()
            && !declared
                .iter()
                .any(|(d, files)| clashing(d.name()) || (!seen(files) && mentions(d.name())))
            && !declared.iter().any(|(decl, files)| {
                let file = files[0];
                decl.visit_names_until(|name| qualified(name).is_some() || unseen(file, name))
            })
            && !functions.iter().any(|(decl, file)| {
                let file = *file;
                fn_retype_names_until(decl, |name| qualified(name).is_some() || unseen(file, name))
            });
        if fast {
            Ok(ScopedTypes::Fast(
                (0..declared.len()).map(|at| !own_alike(at)).collect(),
            ))
        } else {
            // Plain: the one the using document sees by its name, or the only
            // one of its name, which the document neither declares nor mentions.
            let plain = |i: usize| {
                let name = declared[i].0.name();
                (!own_differs(name) && reaching(name, &top) == [i])
                    || (named(name) == 1 && !own_by_name.contains_key(name) && !mentions(name))
            };
            let out_names: Vec<String> = (0..declared.len())
                .map(|i| {
                    let name = declared[i].0.name();
                    if plain(i) {
                        name.to_owned()
                    } else {
                        scoped_name(name, &sources[declared[i].1[0]].name)
                    }
                })
                .collect();
            // How a document names what it sees: the declaration it makes itself,
            // or the one it reaches; two it reaches and neither its own is refused.
            let refused: RefCell<Option<String>> = RefCell::new(None);
            let view = |file: usize, name: &str| -> Option<String> {
                // A qualified name: the one declaration of its name in that
                // package's documents this one uses.
                if qualified(name).is_some() {
                    let reached = reached_for(file);
                    return match reaching_qualified(name, reached).as_slice() {
                        [one] => Some(out_names[*one].clone()),
                        _ => {
                            refused.borrow_mut().get_or_insert_with(|| {
                                unreached(sources, reached, &sources[file].name, name, &|source| {
                                    source
                                        .structs
                                        .iter()
                                        .map(|d| d.name.value.clone())
                                        .chain(source.types.iter().map(|d| d.name.value.clone()))
                                        .collect()
                                })
                            });
                            None
                        }
                    };
                }
                let slot = by_name.get(name)?;
                let indices = slot.as_slice();
                let target = match indices
                    .iter()
                    .copied()
                    .find(|&i| declared[i].1.contains(&file))
                {
                    Some(i) => i,
                    None => {
                        let reached = reached_for(file);
                        let mut found = indices
                            .iter()
                            .copied()
                            .filter(|&i| declared[i].1.iter().any(|f| reached.contains(f)));
                        match (found.next(), found.next()) {
                            // Declared by a gathered document this one does not
                            // see: a name no declaration holds.
                            (None, _) => return Some(unseen_name(name)),
                            (Some(one), None) => one,
                            (Some(first), Some(second)) => {
                                let mut files = vec![
                                    sources[declared[first].1[0]].name.as_str(),
                                    sources[declared[second].1[0]].name.as_str(),
                                ];
                                files
                                    .extend(found.map(|i| sources[declared[i].1[0]].name.as_str()));
                                refused.borrow_mut().get_or_insert_with(|| {
                                    format!(
                                        "`{name}` is declared differently by {}, which {} uses: declare `{name}` in it, or rename one of them",
                                        files.join(" and "),
                                        sources[file].name
                                    )
                                });
                                return None;
                            }
                        }
                    }
                };
                let renamed = out_names[target].as_str();
                (renamed != name).then(|| renamed.to_owned())
            };
            let mut out = Vec::with_capacity(declared.len());
            for (i, (decl, files)) in declared.iter().enumerate() {
                if own_alike(i) {
                    continue;
                }
                let rename = |name: &str| view(files[0], name);
                out.push(decl.renamed(out_names[i].clone(), &rename));
            }
            let retyped_functions: Vec<(FnDecl, usize)> = functions
                .iter()
                .map(|(decl, file)| {
                    let rename = |name: &str| view(*file, name);
                    (decl.retyped(&rename), *file)
                })
                .collect();
            // The using document's own qualified names: the declaration each
            // reaches from what it uses, by the name it holds there.
            let mut qualified_names = Vec::new();
            for name in written {
                match reaching_qualified(name, &top).as_slice() {
                    [one] => qualified_names.push((name.clone(), out_names[*one].clone())),
                    [] => {}
                    many => {
                        let files: Vec<&str> = many
                            .iter()
                            .map(|&i| sources[declared[i].1[0]].name.as_str())
                            .collect();
                        refused.borrow_mut().get_or_insert_with(|| {
                            format!(
                                "`{name}` is declared differently by {}, of one package",
                                files.join(" and ")
                            )
                        });
                    }
                }
            }
            if let Some(refused) = refused.into_inner() {
                Err(refused)
            } else {
                Ok(ScopedTypes::Slow {
                    out,
                    functions: retyped_functions,
                    qualified: qualified_names,
                })
            }
        }
    }?;
    match outcome {
        ScopedTypes::Fast(keep) => {
            let (structs, types) = split(
                declared
                    .into_iter()
                    .zip(keep)
                    .filter_map(|((d, _), keep)| keep.then_some(d))
                    .collect(),
            );
            Ok((structs, types, Vec::new()))
        }
        ScopedTypes::Slow {
            out,
            functions: retyped,
            qualified,
        } => {
            *functions = retyped;
            let (structs, types) = split(out);
            Ok((structs, types, qualified))
        }
    }
}

/// The gathered functions, each under one name in the using document's
/// reach. Each document sees its own functions and those of every
/// document it uses itself; a name two of those declare is
/// the document's own, or else ambiguous. The using document's view
/// keeps plain names: each function it sees by name keeps that name,
/// every other is renamed `name@source`, and each body's calls follow
/// its own document's view. A function of a builtin's name stands for it
/// in its own document only: everywhere else the name is the builtin's.
fn scoped(
    functions: Vec<(FnDecl, usize)>,
    sources: &[Source<'_>],
    direct: &[usize],
    own: &[FnDecl],
    is_builtin: &dyn Fn(&str) -> bool,
    mentions: &dyn Fn(&str) -> bool,
    written: &[String],
) -> Result<(Vec<FnDecl>, QualifiedNames), String> {
    let slow = {
        // Which documents declare each name.
        let mut declaring: HashMap<&str, Slot> = HashMap::with_capacity(functions.len());
        for (decl, file) in &functions {
            declaring
                .entry(decl.name.value.as_str())
                .and_modify(|slot| slot.push_unique(*file))
                .or_insert(Slot::One(*file));
        }
        let own_names: HashSet<&str> = own.iter().map(|f| f.name.value.as_str()).collect();
        let hides = |name: &str| is_builtin(name);
        // Nothing declared twice, nothing the user shadows and no builtin
        // hidden: every name is plain, as written.
        let clashing = |name: &str| {
            declaring
                .get(name)
                .is_some_and(|files| files.as_slice().len() > 1)
                || own_names.contains(name)
                || hides(name)
        };
        // What the using document sees: what it uses.
        let mut top = BTreeSet::new();
        closure(direct, &mut top);
        // The document a name reaches from `reached`: one declaring it.
        let resolve = |name: &str, reached: &BTreeSet<usize>| -> Option<usize> {
            let mut matches = declaring
                .get(name)?
                .as_slice()
                .iter()
                .copied()
                .filter(|file| reached.contains(file));
            let first = matches.next()?;
            matches.next().is_none().then_some(first)
        };
        let reaches: Vec<OnceCell<BTreeSet<usize>>> =
            (0..sources.len()).map(|_| OnceCell::new()).collect();
        let reached_for = |file: usize| -> &BTreeSet<usize> {
            reaches[file].get_or_init(|| {
                let mut reached = BTreeSet::new();
                closure(&sources[file].uses, &mut reached);
                reached
            })
        };
        // A call a gathered function makes to a name a gathered document
        // declares, which its own document neither declares nor sees: it
        // reaches no declaration, wherever the function is called from.
        let unseen = |name: &str, file: usize| {
            declaring
                .get(name)
                .is_some_and(|files| !files.as_slice().contains(&file))
                && !hides(name)
                && resolve(name, reached_for(file)).is_none()
        };
        let fast = written.is_empty()
            && !functions.iter().any(|(decl, file)| {
                clashing(&decl.name.value) || (!top.contains(file) && mentions(&decl.name.value))
            })
            && !functions.iter().any(|(decl, file)| {
                let file = *file;
                visit_block_until(&decl.body, &mut |name, call| {
                    call && (qualified(name).is_some() || unseen(name, file))
                })
            });
        if fast {
            None
        } else {
            // The document a qualified call reaches from `reached`: the one of
            // that package's documents among them declaring its name; `Err` when
            // none or several do.
            let resolve_qualified =
                |name: &str, reached: &BTreeSet<usize>| -> Result<usize, Vec<usize>> {
                    let (package, plain) = qualified(name).unwrap_or(("", name));
                    let files: Vec<usize> = declaring
                        .get(plain)
                        .map(|files| {
                            files
                                .as_slice()
                                .iter()
                                .copied()
                                .filter(|&file| {
                                    reached.contains(&file)
                                        && sources[file].package.as_deref() == Some(package)
                                })
                                .collect()
                        })
                        .unwrap_or_default();
                    match files.as_slice() {
                        [one] => Ok(*one),
                        _ => Err(files),
                    }
                };
            let functions_of = |source: &Source<'_>| -> Vec<String> {
                source
                    .functions
                    .iter()
                    .map(|d| d.name.value.clone())
                    .collect()
            };
            let refused: RefCell<Option<String>> = RefCell::new(None);
            let seen_by_user = |name: &str, file: usize| {
                !hides(name) && !own_names.contains(name) && resolve(name, &top) == Some(file)
            };
            // A function the using document neither sees, nor mentions, nor
            // shares a name with another of keeps its name: nothing reaches for
            // it by that name but the documents that see it.
            let unique_unmentioned = |name: &str| {
                declaring
                    .get(name)
                    .is_some_and(|files| files.as_slice().len() == 1)
                    && !own_names.contains(name)
                    && !hides(name)
                    && !mentions(name)
            };
            let keeps_plain =
                |name: &str, file: usize| seen_by_user(name, file) || unique_unmentioned(name);
            let internal = |name: &str, file: usize| {
                if keeps_plain(name, file) {
                    name.to_owned()
                } else {
                    scoped_name(name, &sources[file].name)
                }
            };
            let mut out = Vec::with_capacity(functions.len());
            for (decl, file) in &functions {
                let file = *file;
                let reached = reached_for(file);
                let declares = |name: &str| {
                    declaring
                        .get(name)
                        .is_some_and(|files| files.as_slice().contains(&file))
                };
                let rename = |name: &str| -> Option<String> {
                    if let Some((_, plain)) = qualified(name) {
                        return match resolve_qualified(name, reached) {
                            Ok(target) => Some(internal(plain, target)),
                            Err(_) => {
                                refused.borrow_mut().get_or_insert_with(|| {
                                    unreached(
                                        sources,
                                        reached,
                                        &sources[file].name,
                                        name,
                                        &functions_of,
                                    )
                                });
                                None
                            }
                        };
                    }
                    let target = if declares(name) {
                        file
                    } else if hides(name) {
                        return None;
                    } else if unseen(name, file) {
                        return Some(unseen_name(name));
                    } else {
                        resolve(name, reached)?
                    };
                    (!keeps_plain(name, target)).then(|| scoped_name(name, &sources[target].name))
                };
                out.push(decl.renamed(internal(&decl.name.value, file), &rename));
            }
            if let Some(refused) = refused.into_inner() {
                return Err(refused);
            }
            // The using document's own qualified calls, by the name each function
            // it reaches holds.
            let mut calls = Vec::new();
            for name in written {
                match resolve_qualified(name, &top) {
                    Ok(target) => {
                        let plain = qualified(name).map_or(name.as_str(), |(_, plain)| plain);
                        calls.push((name.clone(), internal(plain, target)));
                    }
                    Err(files) if files.len() > 1 => {
                        let names: Vec<&str> =
                            files.iter().map(|&f| sources[f].name.as_str()).collect();
                        return Err(format!(
                            "`{name}` is declared by {}, of one package",
                            names.join(" and ")
                        ));
                    }
                    Err(_) => {}
                }
            }
            Some((out, calls))
        }
    };
    match slow {
        Some(result) => Ok(result),
        None => Ok((
            functions.into_iter().map(|(decl, _)| decl).collect(),
            Vec::new(),
        )),
    }
}
/// A document's own declarations, put in front of each of its Kernels'
/// own: every Kernel of a document sees what its document declares, with
/// one layout. A Kernel's own function, struct or type is the innermost
/// scope, as over what a document uses ([`resolve`]). The parser gives
/// each Kernel so.
pub(crate) fn document_scope(document: &mut Document) {
    if document.structs.is_empty() && document.types.is_empty() && document.functions.is_empty() {
        return;
    }
    let (structs, types, functions) = (
        document.structs.clone(),
        document.types.clone(),
        document.functions.clone(),
    );
    for_each_kernel(document, &|kernel| {
        put_before(kernel, (&structs, &types, &functions), "document")
    });
}

/// The declarations `used` (what a document's `use` items bring in, as
/// [`scope`] names them) put in front of every Kernel's own and its
/// document's, so a shared struct or type has one layout everywhere. A
/// Kernel's own function, struct or type is the innermost scope: the
/// shared one of its name is renamed out of its way, and the shared
/// declarations that name it follow it, so a library keeps calling and
/// naming its own.
pub(crate) fn resolve(document: &mut Document, used: (&[StructDecl], &[TypeAlias], &[FnDecl])) {
    let (structs, types, functions) = used;
    if structs.is_empty() && types.is_empty() && functions.is_empty() {
        return;
    }
    for_each_kernel(document, &|kernel| {
        put_before(kernel, (structs, types, functions), SHARED)
    });
}

/// Each name `document` writes qualified by a package written by the name
/// the declaration it reaches holds (see [`Qualified`]).
pub(crate) fn unqualify(document: &mut Document, qualified: &Qualified) {
    if qualified.is_empty() {
        return;
    }
    // A Kernel declaring a name itself holds the shared declaration of
    // that name as `name@shared` ([`resolve`]): what it writes qualified
    // reaches that one.
    let kernel = |kernel: &mut Kernel| {
        let own = |held: String, declared: bool| {
            if declared {
                format!("{held}@{SHARED}")
            } else {
                held
            }
        };
        let functions: HashSet<String> = kernel
            .functions
            .iter()
            .map(|f| f.name.value.clone())
            .collect();
        let types: HashSet<String> = kernel
            .structs
            .iter()
            .map(|d| d.name.value.clone())
            .chain(kernel.types.iter().map(|d| d.name.value.clone()))
            .collect();
        kernel.rename_all(
            &|name| {
                qualified.of(name, true).map(|held| {
                    let declared = functions.contains(&held);
                    own(held, declared)
                })
            },
            &|name| {
                qualified.of(name, false).map(|held| {
                    let declared = types.contains(&held);
                    own(held, declared)
                })
            },
        );
    };
    for_each_kernel(document, &kernel);
    document.rename_all(&|name| qualified.of(name, true), &|name| {
        qualified.of(name, false)
    });
}

/// The suffix a shared declaration takes in a Kernel declaring its name.
const SHARED: &str = "shared";

/// `change` made to every Kernel of `document`, its inline ones too.
fn for_each_kernel(document: &mut Document, change: &dyn Fn(&mut Kernel)) {
    for kernel in &mut document.kernels {
        change(kernel);
    }
    for node in &mut document.nodes {
        if let NodeKind::Inline(kernel) = &mut node.kind {
            change(kernel);
        }
    }
}

/// `outer`'s declarations put in front of `kernel`'s own; one of a name
/// the Kernel declares itself is renamed `name@suffix` out of its way,
/// and the declarations that name it follow it. Every declaration is
/// put, so a fault in one is found wherever it is written; a function
/// the Kernel does not reach by name ([`crate::reach::reached_by_name`])
/// is put with its name and signature renamed and its body as it was: nothing
/// the Kernel holds calls it, so its body is never lowered, and renaming
/// a body is what putting costs.
fn put_before(kernel: &mut Kernel, outer: (&[StructDecl], &[TypeAlias], &[FnDecl]), suffix: &str) {
    let (structs, types, functions) = outer;
    let own_fns: HashSet<&str> = kernel
        .functions
        .iter()
        .map(|f| f.name.value.as_str())
        .collect();
    // Only a name the shared declarations hold too is renamed:
    // one the using document declares alike is not passed, and the
    // shared functions name the Kernel's own.
    let own_types: HashSet<&str> = if kernel.structs.is_empty() && kernel.types.is_empty() {
        HashSet::new()
    } else {
        let outer_types: HashSet<&str> = structs
            .iter()
            .map(|d| d.name.value.as_str())
            .chain(types.iter().map(|d| d.name.value.as_str()))
            .collect();
        kernel
            .structs
            .iter()
            .map(|s| s.name.value.as_str())
            .chain(kernel.types.iter().map(|t| t.name.value.as_str()))
            .filter(|name| outer_types.contains(name))
            .collect()
    };
    // Nothing in the Kernel shadows any outer declaration: prepend directly
    // without walking ASTs or scanning type strings.
    if own_fns.is_empty() && own_types.is_empty() {
        let mut all = structs.to_vec();
        all.append(&mut kernel.structs);
        kernel.structs = all;
        let mut aliases = types.to_vec();
        aliases.append(&mut kernel.types);
        kernel.types = aliases;
        let mut shared = functions.to_vec();
        shared.append(&mut kernel.functions);
        kernel.functions = shared;
        return;
    }
    let mut names: HashSet<&str> = HashSet::new();
    kernel.visit_names(&mut |name| {
        names.insert(name);
    });
    let reached: HashSet<*const FnDecl> = crate::reach::reached_by_name(names, outer)
        .2
        .into_iter()
        .map(std::ptr::from_ref)
        .collect();
    let has_fn_shadow = !own_fns.is_empty();
    let has_type_shadow = !own_types.is_empty();
    let call = |name: &str| own_fns.contains(name).then(|| format!("{name}@{suffix}"));
    let ty = |name: &str| own_types.contains(name).then(|| format!("{name}@{suffix}"));
    let spanned = |old: &Spanned<String>, value: String| Spanned {
        value,
        span: old.span,
    };
    let mut all: Vec<StructDecl> = if has_type_shadow {
        structs
            .iter()
            .map(|decl| StructDecl {
                origin: decl.origin.clone(),
                name: spanned(
                    &decl.name,
                    ty(&decl.name.value).unwrap_or_else(|| decl.name.value.clone()),
                ),
                generics: decl.generics.clone(),
                fields: decl
                    .fields
                    .iter()
                    .map(|(name, t)| (name.clone(), spanned(t, renamed_type(&t.value, &ty))))
                    .collect(),
            })
            .collect()
    } else {
        structs.to_vec()
    };
    let mut aliases: Vec<TypeAlias> = if has_type_shadow {
        types
            .iter()
            .map(|alias| {
                let payload_enum = alias.retyped_payload(&ty);
                let target = if let Some(variants) = &payload_enum {
                    spanned(&alias.target, TypeAlias::format_payload_enum(variants))
                } else if alias.variants().is_some() {
                    alias.target.clone()
                } else {
                    spanned(&alias.target, renamed_type(&alias.target.value, &ty))
                };
                TypeAlias {
                    origin: alias.origin.clone(),
                    name: spanned(
                        &alias.name,
                        ty(&alias.name.value).unwrap_or_else(|| alias.name.value.clone()),
                    ),
                    generics: alias.generics.clone(),
                    target,
                    payload_enum,
                }
            })
            .collect()
    } else {
        types.to_vec()
    };
    let mut shared: Vec<FnDecl> = functions
        .iter()
        .map(|f| {
            if !reached.contains(&std::ptr::from_ref(f)) {
                let mut unreached = if has_type_shadow {
                    f.signature_retyped(&ty)
                } else {
                    f.clone()
                };
                if has_fn_shadow && let Some(name) = call(&f.name.value) {
                    unreached.name.value = name;
                }
                return unreached;
            }
            match (has_fn_shadow, has_type_shadow) {
                (true, true) => f
                    .renamed(
                        call(&f.name.value).unwrap_or_else(|| f.name.value.clone()),
                        &call,
                    )
                    .retyped(&ty),
                (true, false) => f.renamed(
                    call(&f.name.value).unwrap_or_else(|| f.name.value.clone()),
                    &call,
                ),
                (false, true) => f.retyped(&ty),
                (false, false) => unreachable!(),
            }
        })
        .collect();
    all.append(&mut kernel.structs);
    kernel.structs = all;
    aliases.append(&mut kernel.types);
    kernel.types = aliases;
    shared.append(&mut kernel.functions);
    kernel.functions = shared;
}
