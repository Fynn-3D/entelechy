//! Names renamed: how a document's functions keep calling the functions
//! they see, and naming the structs and types they see, when another
//! document in the same reach declares the same name.

use crate::{
    Block, Document, Expr, ExprKind, FnDecl, Kernel, MatchArm, NodeKind, NodeMember, Spanned,
};

/// What a rename maps: a function's name when it is called, or a struct's
/// or type's name wherever a type is named.
#[derive(Clone, Copy)]
struct Renames<'a> {
    call: &'a dyn Fn(&str) -> Option<String>,
    ty: &'a dyn Fn(&str) -> Option<String>,
}

fn keep(_: &str) -> Option<String> {
    None
}

impl FnDecl {
    /// This function named `name`, each call in its body to a name
    /// `rename` maps called by the new name instead. The body is shared
    /// when nothing in it changes.
    pub fn renamed(&self, name: String, rename: &dyn Fn(&str) -> Option<String>) -> FnDecl {
        let renames = Renames {
            call: rename,
            ty: &keep,
        };
        let body = if block_names(&self.body, renames) {
            std::sync::Arc::new(block(&self.body, renames))
        } else {
            self.body.clone()
        };
        let requires = self
            .requires
            .iter()
            .map(|(text, e)| (text.clone(), expr(e, renames)))
            .collect();
        let ensures = self
            .ensures
            .iter()
            .map(|(text, e)| (text.clone(), expr(e, renames)))
            .collect();
        FnDecl {
            name: Spanned {
                value: name,
                span: self.name.span,
            },
            requires,
            ensures,
            body,
            ..self.clone()
        }
    }

    /// This function with each struct or type name `rename` maps, in its
    /// signature and its body (a struct built, an enum's variant), named
    /// by the new name instead. The body is shared when nothing in it
    /// changes.
    pub fn retyped(&self, rename: &dyn Fn(&str) -> Option<String>) -> FnDecl {
        let renames = Renames {
            call: &keep,
            ty: rename,
        };
        let body = if block_names(&self.body, renames) {
            std::sync::Arc::new(block(&self.body, renames))
        } else {
            self.body.clone()
        };
        let retype = |ty: &Spanned<String>| Spanned {
            value: renamed_type(&ty.value, rename),
            span: ty.span,
        };
        let requires = self
            .requires
            .iter()
            .map(|(text, e)| (text.clone(), expr(e, renames)))
            .collect();
        let ensures = self
            .ensures
            .iter()
            .map(|(text, e)| (text.clone(), expr(e, renames)))
            .collect();
        FnDecl {
            args: self
                .args
                .iter()
                .map(|(name, ty)| (name.clone(), retype(ty)))
                .collect(),
            ret: retype(&self.ret),
            requires,
            ensures,
            body,
            ..self.clone()
        }
    }

    /// [`FnDecl::retyped`] in its signature alone, the body shared as it
    /// is: for a function held where nothing calls it, whose body is
    /// never lowered.
    pub(crate) fn signature_retyped(&self, rename: &dyn Fn(&str) -> Option<String>) -> FnDecl {
        let retype = |ty: &Spanned<String>| Spanned {
            value: renamed_type(&ty.value, rename),
            span: ty.span,
        };
        FnDecl {
            args: self
                .args
                .iter()
                .map(|(name, ty)| (name.clone(), retype(ty)))
                .collect(),
            ret: retype(&self.ret),
            ..self.clone()
        }
    }
}

/// Whether `c` is part of a name in a type as written: a word's letters,
/// digits and `_`, and the `::` of a name qualified by its package.
pub(crate) fn in_name(c: char) -> bool {
    c.is_alphanumeric() || c == '_' || c == ':'
}

/// Visits each name word in a type as written (`Rows<Ray>`, `[Ray; 4]`) using
/// the exact boundaries of [`renamed_type`].
pub(crate) fn visit_type_words<'a>(ty: &'a str, mut seen: impl FnMut(&'a str)) {
    for word in ty.split(|c: char| !in_name(c)) {
        if !word.is_empty() {
            seen(word);
        }
    }
}

/// Like [`visit_type_words`], stopping early as soon as `predicate` returns `true`.
pub(crate) fn visit_type_words_until<'a>(
    ty: &'a str,
    mut predicate: impl FnMut(&'a str) -> bool,
) -> bool {
    ty.split(|c: char| !in_name(c))
        .any(|word| !word.is_empty() && predicate(word))
}

/// A type as written, `Rows<Ray>` or `[Ray; 4]`, with each name in it
/// that `rename` maps written by the new name instead.
pub fn renamed_type(ty: &str, rename: &dyn Fn(&str) -> Option<String>) -> String {
    let mut out = String::with_capacity(ty.len());
    let mut word_start: Option<usize> = None;
    for (idx, c) in ty.char_indices() {
        if in_name(c) {
            if word_start.is_none() {
                word_start = Some(idx);
            }
        } else {
            if let Some(start) = word_start.take() {
                let word = &ty[start..idx];
                match rename(word) {
                    Some(new) => out.push_str(&new),
                    None => out.push_str(word),
                }
            }
            out.push(c);
        }
    }
    if let Some(start) = word_start {
        let word = &ty[start..];
        match rename(word) {
            Some(new) => out.push_str(&new),
            None => out.push_str(word),
        }
    }
    out
}

/// Whether a block names anything `renames` maps: a call, a struct built,
/// or an enum named.
fn block_names(block: &Block, renames: Renames<'_>) -> bool {
    visit_block_until(block, &mut |name, called| {
        let rename = if called { renames.call } else { renames.ty };
        rename(name).is_some()
    })
}

pub(crate) fn visit_block<'a, F: FnMut(&'a str, bool)>(block: &'a Block, seen: &mut F) {
    for (_, value) in &block.lets {
        visit(value, seen);
    }
    visit(&block.result, seen);
}

pub(crate) fn visit<'a, F: FnMut(&'a str, bool)>(expr: &'a Expr, seen: &mut F) {
    match &expr.kind {
        ExprKind::Float(_)
        | ExprKind::Int(_)
        | ExprKind::Double(_)
        | ExprKind::Long(_)
        | ExprKind::Bool(_)
        | ExprKind::Fall => {}
        ExprKind::Name(name) => seen(name.as_str(), false),
        ExprKind::Call(name, args) => {
            seen(name.as_str(), true);
            for arg in args {
                visit(arg, seen);
            }
        }
        ExprKind::Member(inner, _)
        | ExprKind::Repeat(inner, _)
        | ExprKind::Neg(inner)
        | ExprKind::Not(inner) => visit(inner, seen),
        ExprKind::Break(inner) => {
            if let Some(inner) = inner {
                visit(inner, seen);
            }
        }
        ExprKind::Array(items) | ExprKind::Tuple(items) => {
            for item in items {
                visit(item, seen);
            }
        }
        ExprKind::VarDecl { ty, value, .. } => {
            if let Some(ty) = ty {
                visit_type_words(&ty.value, |w| seen(w, false));
            }
            visit(value, seen);
        }
        ExprKind::Typed(value, ty) => {
            visit_type_words(&ty.value, |w| seen(w, false));
            visit(value, seen);
        }
        ExprKind::Assign { target, value, .. } => {
            for step in &target.steps {
                if let crate::AssignStep::Index(idx) = step {
                    visit(idx, seen);
                }
            }
            visit(value, seen);
        }
        ExprKind::Each(_, body) => visit_block(body, seen),
        ExprKind::Subscript(array, index) | ExprKind::Binary(_, array, index) => {
            visit(array, seen);
            visit(index, seen);
        }
        ExprKind::Struct { name, base, fields } => {
            visit_type_words(&name.value, |w| seen(w, false));
            if let Some(base) = base {
                visit(base, seen);
            }
            for (_, value) in fields {
                visit(value, seen);
            }
        }
        ExprKind::Record(fields) => {
            for (_, value) in fields {
                visit(value, seen);
            }
        }
        ExprKind::If {
            condition,
            then,
            otherwise,
        } => {
            visit(condition, seen);
            visit_block(then, seen);
            visit_block(otherwise, seen);
        }
        ExprKind::Guard { branch, after } => {
            visit_block(branch, seen);
            visit_block(after, seen);
        }
        ExprKind::Match {
            scrutinee,
            arms,
            otherwise,
        } => {
            visit(scrutinee, seen);
            for arm in arms {
                for (enum_name, _) in &arm.variants {
                    visit_type_words(&enum_name.value, |w| seen(w, false));
                }
                visit_block(&arm.body, seen);
            }
            if let Some(otherwise) = otherwise {
                visit_block(otherwise, seen);
            }
        }
        ExprKind::Loop {
            count,
            init,
            more,
            until,
            body,
            ..
        } => {
            visit(count, seen);
            visit(init, seen);
            for (_, extra) in more {
                visit(extra, seen);
            }
            if let Some(until) = until {
                visit(until, seen);
            }
            visit_block(body, seen);
        }
        ExprKind::StmtLoop { count, until, body } => {
            visit(count, seen);
            if let Some(until) = until {
                visit(until, seen);
            }
            visit_block(body, seen);
        }
        ExprKind::VariantTuple {
            enum_name, args, ..
        } => {
            visit_type_words(&enum_name.value, |w| seen(w, false));
            for arg in args {
                visit(arg, seen);
            }
        }
        ExprKind::VariantStruct {
            enum_name, fields, ..
        } => {
            visit_type_words(&enum_name.value, |w| seen(w, false));
            for (_, value) in fields {
                visit(value, seen);
            }
        }
        ExprKind::Lambda { params, body } => {
            for (_, ty) in params {
                if let Some(ty) = ty {
                    visit_type_words(&ty.value, |w| seen(w, false));
                }
            }
            visit_block(body, seen);
        }
    }
}

/// Like [`visit_block`], stopping early as soon as `predicate` returns `true`.
pub(crate) fn visit_block_until<'a, F: FnMut(&'a str, bool) -> bool>(
    block: &'a Block,
    predicate: &mut F,
) -> bool {
    for (_, value) in &block.lets {
        if visit_until(value, predicate) {
            return true;
        }
    }
    visit_until(&block.result, predicate)
}

pub(crate) fn visit_until<'a, F: FnMut(&'a str, bool) -> bool>(
    expr: &'a Expr,
    predicate: &mut F,
) -> bool {
    match &expr.kind {
        ExprKind::Float(_)
        | ExprKind::Int(_)
        | ExprKind::Double(_)
        | ExprKind::Long(_)
        | ExprKind::Bool(_)
        | ExprKind::Fall => false,
        ExprKind::Name(name) => {
            if name.contains('<') {
                visit_type_words_until(name, |w| predicate(w, false))
            } else {
                predicate(name.as_str(), false)
            }
        }
        ExprKind::Call(name, args) => {
            predicate(name.as_str(), true) || args.iter().any(|arg| visit_until(arg, predicate))
        }
        ExprKind::Member(inner, _)
        | ExprKind::Repeat(inner, _)
        | ExprKind::Neg(inner)
        | ExprKind::Not(inner) => visit_until(inner, predicate),
        ExprKind::Break(inner) => inner.as_deref().is_some_and(|i| visit_until(i, predicate)),
        ExprKind::Array(items) | ExprKind::Tuple(items) => {
            items.iter().any(|item| visit_until(item, predicate))
        }
        ExprKind::VarDecl { ty, value, .. } => {
            ty.as_ref()
                .is_some_and(|t| visit_type_words_until(&t.value, |w| predicate(w, false)))
                || visit_until(value, predicate)
        }
        ExprKind::Typed(value, ty) => {
            visit_type_words_until(&ty.value, |w| predicate(w, false))
                || visit_until(value, predicate)
        }
        ExprKind::Assign { target, value, .. } => {
            target.steps.iter().any(|step| match step {
                crate::AssignStep::Field(_) => false,
                crate::AssignStep::Index(idx) => visit_until(idx, predicate),
            }) || visit_until(value, predicate)
        }
        ExprKind::Each(_, body) => visit_block_until(body, predicate),
        ExprKind::Subscript(array, index) | ExprKind::Binary(_, array, index) => {
            visit_until(array, predicate) || visit_until(index, predicate)
        }
        ExprKind::Struct { name, base, fields } => {
            visit_type_words_until(&name.value, |w| predicate(w, false))
                || base.as_deref().is_some_and(|b| visit_until(b, predicate))
                || fields
                    .iter()
                    .any(|(_, value)| visit_until(value, predicate))
        }
        ExprKind::Record(fields) => fields
            .iter()
            .any(|(_, value)| visit_until(value, predicate)),
        ExprKind::If {
            condition,
            then,
            otherwise,
        } => {
            visit_until(condition, predicate)
                || visit_block_until(then, predicate)
                || visit_block_until(otherwise, predicate)
        }
        ExprKind::Guard { branch, after } => {
            visit_block_until(branch, predicate) || visit_block_until(after, predicate)
        }
        ExprKind::Match {
            scrutinee,
            arms,
            otherwise,
        } => {
            visit_until(scrutinee, predicate)
                || arms.iter().any(|arm| {
                    arm.variants
                        .iter()
                        .any(|(enum_name, _)| {
                            visit_type_words_until(&enum_name.value, |w| predicate(w, false))
                        })
                        || visit_block_until(&arm.body, predicate)
                })
                || otherwise
                    .as_ref()
                    .is_some_and(|o| visit_block_until(o, predicate))
        }
        ExprKind::Loop {
            count,
            init,
            more,
            until,
            body,
            ..
        } => {
            visit_until(count, predicate)
                || visit_until(init, predicate)
                || more.iter().any(|(_, e)| visit_until(e, predicate))
                || until.as_deref().is_some_and(|u| visit_until(u, predicate))
                || visit_block_until(body, predicate)
        }
        ExprKind::StmtLoop { count, until, body } => {
            visit_until(count, predicate)
                || until.as_deref().is_some_and(|u| visit_until(u, predicate))
                || visit_block_until(body, predicate)
        }
        ExprKind::VariantTuple {
            enum_name, args, ..
        } => {
            visit_type_words_until(&enum_name.value, |w| predicate(w, false))
                || args.iter().any(|arg| visit_until(arg, predicate))
        }
        ExprKind::VariantStruct {
            enum_name, fields, ..
        } => {
            visit_type_words_until(&enum_name.value, |w| predicate(w, false))
                || fields
                    .iter()
                    .any(|(_, value)| visit_until(value, predicate))
        }
        ExprKind::Lambda { params, body } => {
            params.iter().any(|(_, ty)| {
                ty.as_ref()
                    .is_some_and(|t| visit_type_words_until(&t.value, |w| predicate(w, false)))
            }) || visit_block_until(body, predicate)
        }
    }
}

fn block(block_: &Block, rename: Renames<'_>) -> Block {
    Block {
        lets: block_
            .lets
            .iter()
            .map(|(name, value)| (name.clone(), expr(value, rename)))
            .collect(),
        result: expr(&block_.result, rename),
    }
}

fn boxed(inner: &Expr, rename: Renames<'_>) -> Box<Expr> {
    Box::new(expr(inner, rename))
}

fn expr(e: &Expr, rename: Renames<'_>) -> Expr {
    let kind = match &e.kind {
        ExprKind::Call(name, args) => ExprKind::Call(
            (rename.call)(name).unwrap_or_else(|| name.clone()),
            args.iter().map(|arg| expr(arg, rename)).collect(),
        ),
        ExprKind::Member(inner, field) => ExprKind::Member(boxed(inner, rename), field.clone()),
        ExprKind::Repeat(inner, n) => ExprKind::Repeat(boxed(inner, rename), n.clone()),
        ExprKind::Neg(inner) => ExprKind::Neg(boxed(inner, rename)),
        ExprKind::Not(inner) => ExprKind::Not(boxed(inner, rename)),
        ExprKind::Break(inner) => ExprKind::Break(inner.as_ref().map(|i| boxed(i, rename))),
        ExprKind::Array(items) => ExprKind::Array(items.iter().map(|i| expr(i, rename)).collect()),
        ExprKind::Tuple(items) => ExprKind::Tuple(items.iter().map(|i| expr(i, rename)).collect()),
        ExprKind::VarDecl { name, ty, value } => ExprKind::VarDecl {
            name: name.clone(),
            ty: ty.as_ref().map(|t| Spanned {
                value: renamed_type(&t.value, rename.ty),
                span: t.span,
            }),
            value: boxed(value, rename),
        },
        ExprKind::Typed(value, ty) => ExprKind::Typed(
            boxed(value, rename),
            Spanned {
                value: renamed_type(&ty.value, rename.ty),
                span: ty.span,
            },
        ),
        ExprKind::Assign { target, op, value } => ExprKind::Assign {
            target: crate::AssignTarget {
                root: target.root.clone(),
                steps: target
                    .steps
                    .iter()
                    .map(|step| match step {
                        crate::AssignStep::Field(f) => crate::AssignStep::Field(f.clone()),
                        crate::AssignStep::Index(idx) => {
                            crate::AssignStep::Index(expr(idx, rename))
                        }
                    })
                    .collect(),
            },
            op: *op,
            value: boxed(value, rename),
        },
        ExprKind::Each(n, body) => ExprKind::Each(n.clone(), Box::new(block(body, rename))),
        ExprKind::Subscript(array, index) => {
            ExprKind::Subscript(boxed(array, rename), boxed(index, rename))
        }
        ExprKind::Binary(op, a, b) => ExprKind::Binary(*op, boxed(a, rename), boxed(b, rename)),
        ExprKind::Struct { name, base, fields } => ExprKind::Struct {
            name: Spanned {
                value: renamed_type(&name.value, rename.ty),
                span: name.span,
            },
            base: base.as_ref().map(|base| boxed(base, rename)),
            fields: fields
                .iter()
                .map(|(field, value)| (field.clone(), expr(value, rename)))
                .collect(),
        },
        ExprKind::Record(fields) => ExprKind::Record(
            fields
                .iter()
                .map(|(field, value)| (field.clone(), expr(value, rename)))
                .collect(),
        ),
        ExprKind::If {
            condition,
            then,
            otherwise,
        } => ExprKind::If {
            condition: boxed(condition, rename),
            then: Box::new(block(then, rename)),
            otherwise: Box::new(block(otherwise, rename)),
        },
        ExprKind::Guard { branch, after } => ExprKind::Guard {
            branch: Box::new(block(branch, rename)),
            after: Box::new(block(after, rename)),
        },
        ExprKind::Match {
            scrutinee,
            arms,
            otherwise,
        } => ExprKind::Match {
            scrutinee: boxed(scrutinee, rename),
            arms: arms
                .iter()
                .map(|arm| MatchArm {
                    variants: arm
                        .variants
                        .iter()
                        .map(|(enum_name, variant)| {
                            (
                                Spanned {
                                    value: renamed_type(&enum_name.value, rename.ty),
                                    span: enum_name.span,
                                },
                                variant.clone(),
                            )
                        })
                        .collect(),
                    body: block(&arm.body, rename),
                    ..arm.clone()
                })
                .collect(),
            otherwise: otherwise
                .as_ref()
                .map(|otherwise| Box::new(block(otherwise, rename))),
        },
        ExprKind::Loop {
            count,
            name,
            init,
            more,
            until,
            body,
        } => ExprKind::Loop {
            count: boxed(count, rename),
            name: name.clone(),
            init: boxed(init, rename),
            more: more
                .iter()
                .map(|(n, e)| (n.clone(), expr(e, rename)))
                .collect(),
            until: until.as_ref().map(|until| boxed(until, rename)),
            body: Box::new(block(body, rename)),
        },
        ExprKind::StmtLoop { count, until, body } => ExprKind::StmtLoop {
            count: boxed(count, rename),
            until: until.as_ref().map(|until| boxed(until, rename)),
            body: Box::new(block(body, rename)),
        },
        ExprKind::VariantTuple {
            enum_name,
            variant,
            args,
        } => ExprKind::VariantTuple {
            enum_name: Spanned {
                value: renamed_type(&enum_name.value, rename.ty),
                span: enum_name.span,
            },
            variant: variant.clone(),
            args: args.iter().map(|arg| expr(arg, rename)).collect(),
        },
        ExprKind::VariantStruct {
            enum_name,
            variant,
            fields,
        } => ExprKind::VariantStruct {
            enum_name: Spanned {
                value: renamed_type(&enum_name.value, rename.ty),
                span: enum_name.span,
            },
            variant: variant.clone(),
            fields: fields
                .iter()
                .map(|(field, value)| (field.clone(), expr(value, rename)))
                .collect(),
        },
        ExprKind::Lambda { params, body } => ExprKind::Lambda {
            params: params
                .iter()
                .map(|(pname, pty)| {
                    (
                        pname.clone(),
                        pty.as_ref().map(|t| Spanned {
                            value: renamed_type(&t.value, rename.ty),
                            span: t.span,
                        }),
                    )
                })
                .collect(),
            body: Box::new(block(body, rename)),
        },
        ExprKind::Float(_)
        | ExprKind::Int(_)
        | ExprKind::Double(_)
        | ExprKind::Long(_)
        | ExprKind::Bool(_)
        | ExprKind::Fall => e.kind.clone(),
        // A name a rename maps is an enum's, as in `Mat.Air` or `Option<Mat>.Some`.
        ExprKind::Name(name) => ExprKind::Name(if name.contains('<') {
            renamed_type(name, rename.ty)
        } else {
            (rename.ty)(name).unwrap_or_else(|| name.clone())
        }),
    };
    Expr { kind, span: e.span }
}

/// A type as written, renamed in place by `ty`.
fn retype(written: &mut Spanned<String>, ty: &dyn Fn(&str) -> Option<String>) {
    written.value = renamed_type(&written.value, ty);
}

/// `function` with each call `call` maps and each type `ty` maps named by
/// the new name.
fn function(
    function: &FnDecl,
    call: &dyn Fn(&str) -> Option<String>,
    ty: &dyn Fn(&str) -> Option<String>,
) -> FnDecl {
    let name = function.name.value.clone();
    function.renamed(name, call).retyped(ty)
}

impl Kernel {
    /// This Kernel with each call `call` maps and each struct or type `ty`
    /// maps, in every part and declaration it holds, named by the new name.
    pub(crate) fn rename_all(
        &mut self,
        call: &dyn Fn(&str) -> Option<String>,
        ty: &dyn Fn(&str) -> Option<String>,
    ) {
        let renames = Renames { call, ty };
        self.compute = block(&self.compute, renames);
        if let Some(domain) = &mut self.domain {
            *domain = expr(domain, renames);
        }
        if let Some(merge) = &mut self.merge {
            merge.body = block(&merge.body, renames);
        }
        if let Some(carry) = &mut self.carry {
            carry.init = expr(&carry.init, renames);
        }
        for port in self
            .inputs
            .iter_mut()
            .chain(&mut self.outputs)
            .chain(&mut self.memories)
        {
            retype(&mut port.ty, ty);
        }
        for param in &mut self.params {
            retype(&mut param.ty, ty);
            param.default = expr(&param.default, renames);
        }
        if let Some(scatter) = &mut self.scatter {
            retype(&mut scatter.into, ty);
            if let Some(new) = call(&scatter.combine.value) {
                scatter.combine.value = new;
            }
        }
        if let Some(prefix) = &mut self.prefix
            && let Some(new) = call(&prefix.combine.value)
        {
            prefix.combine.value = new;
        }
        for f in &mut self.functions {
            *f = function(f, call, ty);
        }
        for decl in &mut self.structs {
            for (_, field) in &mut decl.fields {
                retype(field, ty);
            }
        }
        for decl in &mut self.types {
            retype(&mut decl.target, ty);
        }
    }
}

impl Document {
    /// This document with each call `call` maps and each struct or type
    /// `ty` maps, wherever its own code outside its Kernels names it (see
    /// [`Document::mentions`]), named by the new name.
    pub(crate) fn rename_all(
        &mut self,
        call: &dyn Fn(&str) -> Option<String>,
        ty: &dyn Fn(&str) -> Option<String>,
    ) {
        let renames = Renames { call, ty };
        for f in &mut self.functions {
            *f = function(f, call, ty);
        }
        for decl in &mut self.structs {
            for (_, field) in &mut decl.fields {
                retype(field, ty);
            }
        }
        for decl in &mut self.types {
            retype(&mut decl.target, ty);
        }
        for port in &mut self.inputs {
            retype(&mut port.ty, ty);
        }
        for param in &mut self.params {
            retype(&mut param.ty, ty);
            param.default = expr(&param.default, renames);
        }
        for require in &mut self.requires {
            require.condition = expr(&require.condition, renames);
        }
        for node in &mut self.nodes {
            match &mut node.kind {
                NodeKind::Fill(written) | NodeKind::Fields { ty: written, .. } => {
                    retype(written, ty)
                }
                NodeKind::Inline(_)
                | NodeKind::Reference(_)
                | NodeKind::SubGraph(_)
                | NodeKind::Font(_)
                | NodeKind::Files(_)
                | NodeKind::Grad => {}
            }
            for member in &mut node.members {
                if let NodeMember::Set(_, value) = member {
                    *value = expr(value, renames);
                }
            }
        }
    }
}
