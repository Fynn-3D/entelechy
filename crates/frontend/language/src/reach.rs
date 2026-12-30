//! What a Kernel reaches of the declarations it holds: the functions it
//! calls, and those they call in turn; the structs and types it names,
//! and those their fields and targets name. What it does not reach
//! cannot change what it compiles to, so a session that knows what a
//! Kernel reaches compiles it again only when that changes.

use std::collections::{BTreeSet, HashMap, HashSet};

use crate::rename::{visit, visit_block, visit_type_words};
use crate::{Document, FnDecl, Kernel, NodeKind, NodeMember, StructDecl, TypeAlias};

/// Inline-first index bucket avoiding heap `Vec` allocation for unique names.
pub(crate) enum Slot {
    One(usize),
    Many(Vec<usize>),
}

impl Slot {
    pub(crate) fn push(&mut self, index: usize) {
        match self {
            Self::One(first) => {
                let first = *first;
                *self = Self::Many(vec![first, index]);
            }
            Self::Many(list) => list.push(index),
        }
    }

    pub(crate) fn push_unique(&mut self, index: usize) {
        match self {
            Self::One(first) => {
                if *first != index {
                    let first = *first;
                    *self = Self::Many(vec![first, index]);
                }
            }
            Self::Many(list) => {
                if !list.contains(&index) {
                    list.push(index);
                }
            }
        }
    }

    pub(crate) fn as_slice(&self) -> &[usize] {
        match self {
            Self::One(index) => std::slice::from_ref(index),
            Self::Many(list) => list.as_slice(),
        }
    }
}

pub(crate) fn index_slots<'a, T>(
    decls: &'a [T],
    name: impl Fn(&'a T) -> &'a str,
) -> HashMap<&'a str, Slot> {
    let mut by: HashMap<&'a str, Slot> = HashMap::with_capacity(decls.len());
    for (i, decl) in decls.iter().enumerate() {
        by.entry(name(decl))
            .and_modify(|slot| slot.push(i))
            .or_insert(Slot::One(i));
    }
    by
}

/// The declarations a Kernel reaches, each once, in the order it holds
/// them.
pub struct Reached<'a> {
    /// The functions it calls, directly or through another.
    pub functions: Vec<&'a FnDecl>,
    /// The structs it names, directly or through another declaration.
    pub structs: Vec<&'a StructDecl>,
    /// The types it names, directly or through another declaration.
    pub types: Vec<&'a TypeAlias>,
}

impl Kernel {
    /// Visits every name this Kernel's own parts mention (`call` true when in
    /// call position, false when named as a type/value): its ports, params,
    /// memories and domain, and the blocks it computes with.
    fn visit_roots<'a>(&'a self, mut seen: impl FnMut(&'a str, bool)) {
        visit_block(&self.compute, &mut seen);
        if let Some(domain) = &self.domain {
            visit(domain, &mut seen);
        }
        for param in &self.params {
            visit(&param.default, &mut seen);
        }
        if let Some(merge) = &self.merge {
            visit_block(&merge.body, &mut seen);
        }
        if let Some(carry) = &self.carry {
            visit(&carry.init, &mut seen);
        }
        for port in self
            .inputs
            .iter()
            .chain(&self.outputs)
            .chain(&self.memories)
        {
            visit_type_words(&port.ty.value, |word| seen(word, false));
        }
        for param in &self.params {
            visit_type_words(&param.ty.value, |word| seen(word, false));
        }
        if let Some(scatter) = &self.scatter {
            seen(scatter.into.value.as_str(), false);
            seen(scatter.combine.value.as_str(), true);
        }
        if let Some(prefix) = &self.prefix {
            seen(prefix.combine.value.as_str(), true);
        }
        for (_, cond) in &self.contract_requires {
            visit(cond, &mut seen);
        }
        for (_, cond) in &self.contract_ensures {
            visit(cond, &mut seen);
        }
    }

    /// The declarations this Kernel reaches from its own parts
    /// ([`Kernel::visit_roots`]); then through each function reached, its
    /// signature and body, and each struct or type reached, its fields
    /// and target.
    pub fn reached(&self) -> Reached<'_> {
        let by_function = index_slots(&self.functions, |d| d.name.value.as_str());
        let by_struct = index_slots(&self.structs, |d| d.name.value.as_str());
        let by_type = index_slots(&self.types, |d| d.name.value.as_str());

        let mut called: Vec<&str> = Vec::new();
        let mut named: Vec<&str> = Vec::new();
        let mut called_seen: HashSet<&str> = HashSet::new();
        let mut named_seen: HashSet<&str> = HashSet::new();

        self.visit_roots(|name, call| {
            if call {
                if called_seen.insert(name) {
                    called.push(name);
                }
            } else if named_seen.insert(name) {
                named.push(name);
            }
        });

        let mut functions = vec![false; self.functions.len()];
        let mut structs = vec![false; self.structs.len()];
        let mut types = vec![false; self.types.len()];

        while !called.is_empty() || !named.is_empty() {
            while let Some(name) = called.pop() {
                let Some(slot) = by_function.get(name) else {
                    continue;
                };
                for &i in slot.as_slice() {
                    if functions[i] {
                        continue;
                    }
                    functions[i] = true;
                    let function = &self.functions[i];
                    visit_block(&function.body, &mut |name, call| {
                        if call {
                            if called_seen.insert(name) {
                                called.push(name);
                            }
                        } else if named_seen.insert(name) {
                            named.push(name);
                        }
                    });
                    for (_, cond) in function.requires.iter().chain(&function.ensures) {
                        visit(cond, &mut |name, call| {
                            if call {
                                if called_seen.insert(name) {
                                    called.push(name);
                                }
                            } else if named_seen.insert(name) {
                                named.push(name);
                            }
                        });
                    }
                    for (_, ty) in &function.args {
                        visit_type_words(&ty.value, |word| {
                            if named_seen.insert(word) {
                                named.push(word);
                            }
                        });
                    }
                    visit_type_words(&function.ret.value, |word| {
                        if named_seen.insert(word) {
                            named.push(word);
                        }
                    });
                    for generic in &function.generics {
                        let g = generic.value.as_str();
                        if named_seen.insert(g) {
                            named.push(g);
                        }
                    }
                }
            }
            while let Some(name) = named.pop() {
                if let Some(slot) = by_struct.get(name) {
                    for &i in slot.as_slice() {
                        if structs[i] {
                            continue;
                        }
                        structs[i] = true;
                        for (_, ty) in &self.structs[i].fields {
                            visit_type_words(&ty.value, |word| {
                                if named_seen.insert(word) {
                                    named.push(word);
                                }
                            });
                        }
                    }
                }
                if let Some(slot) = by_type.get(name) {
                    for &i in slot.as_slice() {
                        if types[i] {
                            continue;
                        }
                        types[i] = true;
                        let decl = &self.types[i];
                        if decl.payload_enum.is_some() {
                            decl.visit_payload_types(|ty| {
                                visit_type_words(ty, |word| {
                                    if named_seen.insert(word) {
                                        named.push(word);
                                    }
                                });
                            });
                        } else if decl.variants().is_none() {
                            visit_type_words(&decl.target.value, |word| {
                                if named_seen.insert(word) {
                                    named.push(word);
                                }
                            });
                        }
                    }
                }
                // A function passed by name, as a scan's or a fold's rule.
                if by_function.contains_key(name) && called_seen.insert(name) {
                    called.push(name);
                }
            }
        }
        Reached {
            functions: self
                .functions
                .iter()
                .enumerate()
                .filter_map(|(i, d)| functions[i].then_some(d))
                .collect(),
            structs: self
                .structs
                .iter()
                .enumerate()
                .filter_map(|(i, d)| structs[i].then_some(d))
                .collect(),
            types: self
                .types
                .iter()
                .enumerate()
                .filter_map(|(i, d)| types[i].then_some(d))
                .collect(),
        }
    }
}

impl Kernel {
    /// This Kernel holding only the declarations it reaches
    /// ([`Kernel::reached`]): it compiles to what it compiled to, and keeps
    /// none of the rest of its document.
    pub fn trimmed(&self) -> Kernel {
        let reached = self.reached();
        let functions = reached.functions.into_iter().cloned().collect();
        let structs = reached.structs.into_iter().cloned().collect();
        let types = reached.types.into_iter().cloned().collect();
        Kernel {
            functions,
            structs,
            types,
            ..self.clone()
        }
    }
}

/// Visits each name a type as written may hold, scoped ones (`Ray@a.ent`) whole
/// and in their words: more than [`words`] finds, never less.
fn visit_type_names<'a>(ty: &'a str, mut seen: impl FnMut(&'a str)) {
    for word in ty.split(|c: char| c.is_whitespace() || "<>[];,()".contains(c)) {
        if !word.is_empty() {
            seen(word);
        }
    }
    visit_type_words(ty, seen);
}

/// The declarations of `outer` reached by name from `names`, in the order
/// `outer` holds them: each declaration a name names, and what its
/// signature, body, fields or target name in turn. A name more than one
/// declaration holds is followed into each, so what is reached holds all
/// a Kernel naming only `names` reaches ([`Kernel::reached`]), whichever
/// of them its names come to stand for.
pub(crate) fn reached_by_name<'a, 'b>(
    names: impl IntoIterator<Item = &'b str>,
    outer: (&'a [StructDecl], &'a [TypeAlias], &'a [FnDecl]),
) -> (Vec<&'a StructDecl>, Vec<&'a TypeAlias>, Vec<&'a FnDecl>) {
    let (structs, types, functions) = outer;
    let by_struct = index_slots(structs, |d| d.name.value.as_str());
    let by_type = index_slots(types, |d| d.name.value.as_str());
    let by_function = index_slots(functions, |d| d.name.value.as_str());

    let mut found_structs = vec![false; structs.len()];
    let mut found_types = vec![false; types.len()];
    let mut found_functions = vec![false; functions.len()];
    let mut followed: HashSet<&'a str> = HashSet::new();
    let mut pending: Vec<&'a str> = Vec::new();

    for name in names {
        let canonical = by_function
            .get_key_value(name)
            .or_else(|| by_struct.get_key_value(name))
            .or_else(|| by_type.get_key_value(name))
            .map(|(&key, _)| key);
        if let Some(key) = canonical
            && followed.insert(key)
        {
            pending.push(key);
        }
    }

    while let Some(key) = pending.pop() {
        if let Some(slot) = by_function.get(key) {
            for &i in slot.as_slice() {
                if found_functions[i] {
                    continue;
                }
                found_functions[i] = true;
                let function = &functions[i];
                visit_block(&function.body, &mut |n, _| {
                    if followed.insert(n) {
                        pending.push(n);
                    }
                });
                for (_, cond) in function.requires.iter().chain(&function.ensures) {
                    visit(cond, &mut |n, _| {
                        if followed.insert(n) {
                            pending.push(n);
                        }
                    });
                }
                for (_, ty) in &function.args {
                    visit_type_names(&ty.value, |n| {
                        if followed.insert(n) {
                            pending.push(n);
                        }
                    });
                }
                visit_type_names(&function.ret.value, |n| {
                    if followed.insert(n) {
                        pending.push(n);
                    }
                });
                for g in &function.generics {
                    let n = g.value.as_str();
                    if followed.insert(n) {
                        pending.push(n);
                    }
                }
            }
        }
        if let Some(slot) = by_struct.get(key) {
            for &i in slot.as_slice() {
                if found_structs[i] {
                    continue;
                }
                found_structs[i] = true;
                for (_, ty) in &structs[i].fields {
                    visit_type_names(&ty.value, |n| {
                        if followed.insert(n) {
                            pending.push(n);
                        }
                    });
                }
            }
        }
        if let Some(slot) = by_type.get(key) {
            for &i in slot.as_slice() {
                if found_types[i] {
                    continue;
                }
                found_types[i] = true;
                if types[i].payload_enum.is_some() {
                    types[i].visit_payload_types(|ty| {
                        visit_type_names(ty, |n| {
                            if followed.insert(n) {
                                pending.push(n);
                            }
                        });
                    });
                } else {
                    visit_type_names(&types[i].target.value, |n| {
                        if followed.insert(n) {
                            pending.push(n);
                        }
                    });
                }
            }
        }
    }
    (
        structs
            .iter()
            .enumerate()
            .filter_map(|(i, d)| found_structs[i].then_some(d))
            .collect(),
        types
            .iter()
            .enumerate()
            .filter_map(|(i, d)| found_types[i].then_some(d))
            .collect(),
        functions
            .iter()
            .enumerate()
            .filter_map(|(i, d)| found_functions[i].then_some(d))
            .collect(),
    )
}

impl Kernel {
    /// Visits every name this Kernel's own code mentions, called or named: its
    /// parts ([`Kernel::visit_roots`]) and every declaration it holds, whether
    /// its parts reach it or not.
    pub(crate) fn visit_names<'a>(&'a self, seen: &mut impl FnMut(&'a str)) {
        self.visit_roots(|name, _| seen(name));
        for function in &self.functions {
            visit_function_names(function, seen);
        }
        for decl in &self.structs {
            for (_, ty) in &decl.fields {
                visit_type_words(&ty.value, &mut *seen);
            }
        }
        for decl in &self.types {
            if decl.payload_enum.is_some() {
                decl.visit_payload_types(|ty| visit_type_words(ty, &mut *seen));
            } else {
                visit_type_words(&decl.target.value, &mut *seen);
            }
        }
    }
}

fn visit_function_names<'a>(function: &'a FnDecl, seen: &mut impl FnMut(&'a str)) {
    visit_block(&function.body, &mut |name, _| seen(name));
    for (_, cond) in function.requires.iter().chain(&function.ensures) {
        visit(cond, &mut |name, _| seen(name));
    }
    for (_, ty) in &function.args {
        visit_type_words(&ty.value, &mut *seen);
    }
    visit_type_words(&function.ret.value, &mut *seen);
}

impl Document {
    /// Borrowed set of every name this document's own code mentions, avoiding
    /// intermediate `String` allocations.
    pub(crate) fn mention_refs<'a>(&'a self) -> HashSet<&'a str> {
        let mut out: HashSet<&'a str> = HashSet::new();
        let mut seen = |name: &'a str| {
            out.insert(name);
        };
        for function in &self.functions {
            visit_function_names(function, &mut seen);
        }
        for decl in &self.structs {
            for (_, ty) in &decl.fields {
                visit_type_words(&ty.value, &mut seen);
            }
        }
        for decl in &self.types {
            visit_type_words(&decl.target.value, &mut seen);
        }
        for kernel in &self.kernels {
            kernel.visit_names(&mut seen);
        }
        for port in &self.inputs {
            visit_type_words(&port.ty.value, &mut seen);
        }
        for param in &self.params {
            visit_type_words(&param.ty.value, &mut seen);
            visit(&param.default, &mut |name, _| seen(name));
        }
        for require in &self.requires {
            visit(&require.condition, &mut |name, _| seen(name));
        }
        for node in &self.nodes {
            match &node.kind {
                NodeKind::Inline(kernel) => kernel.visit_names(&mut seen),
                NodeKind::Fill(ty) | NodeKind::Fields { ty, .. } => {
                    visit_type_words(&ty.value, &mut seen);
                }
                NodeKind::Reference(_)
                | NodeKind::SubGraph(_)
                | NodeKind::Font(_)
                | NodeKind::Files(_)
                | NodeKind::Grad => {}
            }
            for member in &node.members {
                if let NodeMember::Set(_, value) = member {
                    visit(value, &mut |name, _| seen(name));
                }
            }
        }
        out
    }

    /// Every name this document's own code mentions, called or named: its
    /// functions, structs and types, its Kernels (inline in its nodes
    /// too), its inputs and params, its requirements, its nodes' values
    /// and the types they fill. A name it does not mention, it cannot
    /// reach for, whether or not it sees it.
    pub fn mentions(&self) -> BTreeSet<String> {
        self.mention_refs().into_iter().map(str::to_owned).collect()
    }
}

#[cfg(test)]
mod tests {
    use crate::parse_document;

    #[test]
    fn a_kernel_reaches_what_it_calls_and_names_through_them_alone() {
        let document = parse_document(
            "struct Hit { at: Inner; }
struct Inner { v: Float; }
struct Apart { v: Float; }
type Hits = Rows<Hit>;
fn deep() -> Hit { return Hit { at: Inner { v: 1.0 } }; }
fn mid() -> Float { return deep().at.v; }
fn unused() -> Apart { return Apart { v: 2.0 }; }
kernel t.k@1 { requires { field.read; field.write; } input hits: Hits; output result: Rows<Float>; compute { return mid(); } }
",
        )
        .unwrap();
        // The document's declarations, as a Kernel holds them once resolved.
        let mut kernel = document.kernels[0].clone();
        kernel.functions = document.functions.clone();
        kernel.structs = document.structs.clone();
        kernel.types = document.types.clone();
        let reached = kernel.reached();
        let names = |list: Vec<&String>| list.into_iter().cloned().collect::<Vec<_>>();
        assert_eq!(
            names(reached.functions.iter().map(|f| &f.name.value).collect()),
            ["deep", "mid"]
        );
        assert_eq!(
            names(reached.structs.iter().map(|d| &d.name.value).collect()),
            ["Hit", "Inner"]
        );
        assert_eq!(
            names(reached.types.iter().map(|d| &d.name.value).collect()),
            ["Hits"]
        );
        // Trimmed, it holds those alone, its own parts as they were.
        let trimmed = kernel.trimmed();
        assert_eq!(
            names(trimmed.functions.iter().map(|f| &f.name.value).collect()),
            ["deep", "mid"]
        );
        assert_eq!(
            names(trimmed.structs.iter().map(|d| &d.name.value).collect()),
            ["Hit", "Inner"]
        );
        assert_eq!(trimmed.compute, kernel.compute);
    }

    #[test]
    fn a_document_mentions_what_its_own_code_names() {
        let document = parse_document(
            "use \"lib.ent\";
fn own() -> Float { return helper(); }
kernel t.k@1 { requires { field.write; } output result: Rows<Shape>; compute { return Shape { v: own() }; } }
",
        )
        .unwrap();
        let mentions = document.mentions();
        for name in ["helper", "own", "Shape", "Rows", "Float"] {
            assert!(mentions.contains(name), "{name}: {mentions:?}");
        }
        assert!(!mentions.contains("deep"));
    }

    #[test]
    fn reached_follows_functions_passed_by_name_and_preserves_order_with_duplicates() {
        let document = parse_document(
            "struct First { a: Float; }
struct Unused { x: Float; }
struct Second { b: First; }
fn rule(a: Float, b: Float) -> Float { return a + b; }
fn unused_fn() -> Unused { return Unused { x: 0.0 }; }
fn entry(v: Second) -> Float { return fold(rule, v.b.a); }
kernel t.k@1 { requires { field.read; field.write; } input s: Rows<Second>; output result: Rows<Float>; compute { return entry(s[0]); } }
",
        )
        .unwrap();
        let mut kernel = document.kernels[0].clone();
        // Include a duplicate declaration of `rule` to verify Slot::Many handling
        // preserves every matching declaration in original order.
        kernel.functions = document.functions.clone();
        kernel.functions.push(document.functions[0].clone());
        kernel.structs = document.structs.clone();
        kernel.types = document.types.clone();

        let reached = kernel.reached();
        let fn_names: Vec<&str> = reached
            .functions
            .iter()
            .map(|f| f.name.value.as_str())
            .collect();
        let struct_names: Vec<&str> = reached
            .structs
            .iter()
            .map(|s| s.name.value.as_str())
            .collect();
        assert_eq!(fn_names, ["rule", "entry", "rule"]);
        assert_eq!(struct_names, ["First", "Second"]);
    }
}
