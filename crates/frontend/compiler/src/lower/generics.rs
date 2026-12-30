//! Generic type/const substitution, structural generic unification,
//! compile-time higher-order `fn` parameter / lambda capture helpers,
//! and compile-time contract verification wiring.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use entelechy_ir::proof::{
    ContractViolationKind, FnContractSpec, ProofAssumptions, prove_module, verify_fn_contracts,
};
use entelechy_ir::egraph::{ProofVerdict, SaturateLimits};
use entelechy_ir::{Type, Validated};
use entelechy_language::{
    BinaryOp, Block, Expr, ExprKind, FnDecl, Kernel, Span, Spanned, const_generic_name,
};

use crate::{CompileError, SourcePlaces};

use super::ssa::{split_top_level, wrapped_in_parens};
use super::{Structs, describe, resolve_type, semantic};

/// Compile-time binding of a higher-order `fn(P0, ...) -> R` parameter on a
/// specialized function instance. Zero runtime closures ever reach the IR.
#[derive(Clone, Debug)]
pub(super) enum FnArgBinding {
    /// A named function or builtin passed by name (e.g. `square`, `sin`).
    Named(String),
    /// A non-escaping lambda `|x| expr` inlined at every call site inside the
    /// specialized function, with caller-captured lexical variables passed as
    /// extra `Op::Arg(arg_idx)` values on the specialized function.
    Lambda {
        params: Vec<(Spanned<String>, Option<Spanned<String>>)>,
        body: Block,
        /// `(name, callee_arg_index, ir_type)` for each lexically captured variable.
        captures: Vec<(String, u32, Type)>,
    },
}

/// Recorded `requires` / `ensures` clauses of one lowered IR function, paired
/// with source spans for compile-time contract verification.
#[derive(Clone, Debug)]
pub(crate) struct RecordedFnContract {
    pub(crate) fn_index: usize,
    pub(crate) name: String,
    pub(crate) arg_names: Vec<String>,
    pub(crate) requires: Vec<Spanned<String>>,
    pub(crate) ensures: Vec<Spanned<String>>,
}

/// Splits `"Base<Arg0, Arg1>"` into `("Base", "Arg0, Arg1")` only when the
/// first `<` matches the final `>` of `ty`.
pub(super) fn split_generic_type(ty: &str) -> Option<(&str, &str)> {
    let ty = ty.trim();
    if !ty.ends_with('>') {
        return None;
    }
    let open = ty.find('<')?;
    let base = ty[..open].trim();
    if base.is_empty()
        || base.contains([' ', '[', '(', ','])
        || base.starts_with("fn(")
    {
        return None;
    }
    let mut depth = 0i32;
    for (idx, ch) in ty[open..].char_indices() {
        match ch {
            '<' => depth += 1,
            '>' => {
                depth -= 1;
                if depth == 0 {
                    if open + idx == ty.len() - 1 {
                        return Some((base, &ty[open + 1..ty.len() - 1]));
                    }
                    return None;
                }
            }
            _ => {}
        }
    }
    None
}

/// Parses `"fn(P0, P1) -> Ret"` into `(vec!["P0", "P1"], "Ret")`.
pub(super) fn parse_fn_type(ty: &str) -> Option<(Vec<String>, String)> {
    let rest = ty.trim().strip_prefix("fn(")?;
    let mut depth = 1i32;
    let mut close = None;
    for (idx, ch) in rest.char_indices() {
        match ch {
            '(' => depth += 1,
            ')' => {
                depth -= 1;
                if depth == 0 {
                    close = Some(idx);
                    break;
                }
            }
            _ => {}
        }
    }
    let close = close?;
    let params_str = rest[..close].trim();
    let after = rest[close + 1..].trim().strip_prefix("->")?.trim();
    if after.is_empty() {
        return None;
    }
    let params = if params_str.is_empty() {
        Vec::new()
    } else {
        split_top_level(params_str, ',')
            .into_iter()
            .map(|p| p.trim().to_owned())
            .collect()
    };
    Some((params, after.to_owned()))
}

/// Extracts generic parameter names into `(type_params, const_params)`.
pub(super) fn split_generic_params(generics: &[Spanned<String>]) -> (Vec<String>, Vec<String>) {
    let mut types = Vec::new();
    let mut consts = Vec::new();
    for g in generics {
        if let Some(cname) = const_generic_name(&g.value) {
            consts.push(cname.to_owned());
        } else {
            types.push(g.value.clone());
        }
    }
    (types, consts)
}

/// Whether `ty` mentions any type or const parameter declared in `generics`.
pub(super) fn mentions_generic(ty: &str, generics: &[Spanned<String>]) -> bool {
    if generics.is_empty() {
        return false;
    }
    let names: Vec<&str> = generics
        .iter()
        .map(|g| const_generic_name(&g.value).unwrap_or(g.value.as_str()))
        .collect();
    let bytes = ty.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i].is_ascii_alphabetic() || bytes[i] == b'_' {
            let start = i;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let word = &ty[start..i];
            if names.contains(&word) {
                return true;
            }
        } else {
            i += 1;
        }
    }
    false
}

/// Token-aware substitution of type and const parameters inside a written type
/// string (e.g. `Pair<T, [U; N]>` -> `Pair<Int, [Float; 4]>`).
pub(super) fn substitute_type(
    ty: &str,
    type_env: &HashMap<String, String>,
    const_env: &HashMap<String, u32>,
) -> String {
    if type_env.is_empty() && const_env.is_empty() {
        return ty.to_owned();
    }
    let mut out = String::with_capacity(ty.len());
    let bytes = ty.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i].is_ascii_alphabetic() || bytes[i] == b'_' {
            let start = i;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let word = &ty[start..i];
            // Do not replace a word that is part of a package path (`pkg::Name`) or scoped (`@file`).
            let prev_is_colon = start >= 2 && &ty[start - 2..start] == "::";
            let prev_is_at = start >= 1 && bytes[start - 1] == b'@';
            if !prev_is_colon && !prev_is_at {
                if let Some(rep) = type_env.get(word) {
                    out.push_str(rep);
                    continue;
                }
                if let Some(val) = const_env.get(word) {
                    out.push_str(&val.to_string());
                    continue;
                }
            }
            out.push_str(word);
        } else {
            let ch = ty[i..].chars().next().expect("valid utf8");
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}

/// Structurally unifies a generic type pattern (`T`, `[T; N]`, `(A, B)`,
/// `Pair<A, B>`, `Option<T>`) against a concrete IR `Type`, populating
/// `type_env` and `const_env` and checking consistency when a parameter is
/// bound more than once.
#[allow(clippy::too_many_arguments)]
pub(super) fn unify_type_pattern(
    fn_name: &str,
    pat: &str,
    actual: Type,
    type_params: &[String],
    const_params: &[String],
    type_env: &mut HashMap<String, Type>,
    const_env: &mut HashMap<String, u32>,
    structs: &Structs,
    span: Span,
) -> Result<(), CompileError> {
    let pat = pat.trim();

    // 1. Bare type parameter `T`.
    if type_params.iter().any(|p| p == pat) {
        if let Some(&bound) = type_env.get(pat) {
            if bound != actual {
                return Err(semantic(
                    span,
                    format!(
                        "`{fn_name}` takes `{pat}` as {} here, but as {} for an earlier argument",
                        describe(actual, &structs.borrow()),
                        describe(bound, &structs.borrow())
                    ),
                ));
            }
        } else {
            type_env.insert(pat.to_owned(), actual);
        }
        return Ok(());
    }

    // 2. Tuple pattern `(A, B, ...)`.
    if wrapped_in_parens(pat) {
        let inner = &pat[1..pat.len() - 1];
        let parts = split_top_level(inner, ',');
        if parts.len() >= 2 {
            let elem_tys: Option<Vec<Type>> = match actual {
                Type::Struct(idx) => {
                    let table = structs.borrow();
                    let def = &table[idx as usize];
                    if def.element.is_none()
                        && def.fields.len() == parts.len()
                        && def
                            .fields
                            .iter()
                            .enumerate()
                            .all(|(i, f)| f.name == i.to_string())
                    {
                        Some(def.fields.iter().map(|f| f.ty).collect())
                    } else {
                        None
                    }
                }
                _ => None,
            };
            let Some(elem_tys) = elem_tys else {
                return Err(semantic(
                    span,
                    format!(
                        "`{fn_name}` expects a tuple `{pat}` here, found {}",
                        describe(actual, &structs.borrow())
                    ),
                ));
            };
            for (p, ty) in parts.into_iter().zip(elem_tys) {
                unify_type_pattern(
                    fn_name,
                    p,
                    ty,
                    type_params,
                    const_params,
                    type_env,
                    const_env,
                    structs,
                    span,
                )?;
            }
            return Ok(());
        }
    }

    // 3. Array pattern `[Elem; N]`.
    if let Some(inner) = pat.strip_prefix('[').and_then(|s| s.strip_suffix(']'))
        && let Some((elem_pat, count_pat)) = inner.rsplit_once(';')
    {
        let arr_info = match actual {
            Type::Struct(idx) => {
                let table = structs.borrow();
                let def = &table[idx as usize];
                def.element.map(|el| (el, def.fields.len() as u32))
            }
            _ => None,
        };
        let Some((elem_ty, len)) = arr_info else {
            return Err(semantic(
                span,
                format!(
                    "`{fn_name}` expects an array `{pat}` here, found {}",
                    describe(actual, &structs.borrow())
                ),
            ));
        };
        unify_type_pattern(
            fn_name,
            elem_pat.trim(),
            elem_ty,
            type_params,
            const_params,
            type_env,
            const_env,
            structs,
            span,
        )?;
        let count_pat = count_pat.trim();
        if const_params.iter().any(|p| p == count_pat) {
            if let Some(&bound) = const_env.get(count_pat) {
                if bound != len {
                    return Err(semantic(
                        span,
                        format!(
                            "`{fn_name}` takes `const {count_pat}` as {len} here, but as {bound} for an earlier argument"
                        ),
                    ));
                }
            } else {
                const_env.insert(count_pat.to_owned(), len);
            }
        } else if let Ok(expected_len) = count_pat.parse::<u32>()
            && expected_len != len
        {
            return Err(semantic(
                span,
                format!(
                    "`{fn_name}` expects an array of {expected_len} element(s), found {len}"
                ),
            ));
        }
        return Ok(());
    }

    // 4. Generic nominal type pattern `Base<A, B, N>`.
    if let Some((base, args_str)) = split_generic_type(pat) {
        let pat_args = split_top_level(args_str, ',');
        let actual_name = match actual {
            Type::Struct(idx) => structs.borrow()[idx as usize].name.clone(),
            _ => String::new(),
        };
        let Some((actual_base, actual_args_str)) = split_generic_type(&actual_name) else {
            return Err(semantic(
                span,
                format!(
                    "`{fn_name}` expects `{pat}` here, found {}",
                    describe(actual, &structs.borrow())
                ),
            ));
        };
        let actual_args = split_top_level(actual_args_str, ',');
        if actual_base != base || actual_args.len() != pat_args.len() {
            return Err(semantic(
                span,
                format!(
                    "`{fn_name}` expects `{pat}` here, found {}",
                    describe(actual, &structs.borrow())
                ),
            ));
        }
        for (p_arg, a_arg) in pat_args.into_iter().zip(actual_args) {
            let p_arg = p_arg.trim();
            let a_arg = a_arg.trim();
            if const_params.iter().any(|p| p == p_arg) {
                let Ok(val) = a_arg.parse::<u32>() else {
                    return Err(semantic(
                        span,
                        format!(
                            "`{fn_name}` expects a positive integer for `const {p_arg}`, found `{a_arg}`"
                        ),
                    ));
                };
                if let Some(&bound) = const_env.get(p_arg) {
                    if bound != val {
                        return Err(semantic(
                            span,
                            format!(
                                "`{fn_name}` takes `const {p_arg}` as {val} here, but as {bound} for an earlier argument"
                            ),
                        ));
                    }
                } else {
                    const_env.insert(p_arg.to_owned(), val);
                }
            } else if let Ok(expected_n) = p_arg.parse::<u32>() {
                if a_arg.parse::<u32>().ok() != Some(expected_n) {
                    return Err(semantic(
                        span,
                        format!("`{fn_name}` expects `{pat}` here, found `{actual_name}`"),
                    ));
                }
            } else {
                let a_ty = resolve_type(
                    &Spanned {
                        value: a_arg.to_owned(),
                        span,
                    },
                    structs,
                )?;
                unify_type_pattern(
                    fn_name,
                    p_arg,
                    a_ty,
                    type_params,
                    const_params,
                    type_env,
                    const_env,
                    structs,
                    span,
                )?;
            }
        }
        return Ok(());
    }

    // 5. Concrete pattern (with no remaining generic parameters).
    let type_names: HashMap<String, String> = type_env
        .iter()
        .map(|(k, v)| (k.clone(), describe(*v, &structs.borrow())))
        .collect();
    let sub = substitute_type(pat, &type_names, const_env);
    let expected = resolve_type(&Spanned { value: sub, span }, structs)?;
    if expected != actual {
        return Err(semantic(
            span,
            format!(
                "`{fn_name}` expects {} here, found {}",
                describe(expected, &structs.borrow()),
                describe(actual, &structs.borrow())
            ),
        ));
    }
    Ok(())
}

/// Collects free variable names referenced inside `block` that are not bound
/// by `initial_bound` or inner `let`/`var`/`loop`/`match` bindings. Preserves
/// deterministic discovery order without duplicates.
pub(super) fn free_vars_in_block(block: &Block, initial_bound: &[String]) -> Vec<String> {
    let mut bound: BTreeSet<String> = initial_bound.iter().cloned().collect();
    let mut seen: BTreeSet<String> = BTreeSet::new();
    let mut out = Vec::new();
    scan_free_block(block, &mut bound, &mut seen, &mut out);
    out
}

fn scan_free_block(
    block: &Block,
    bound: &mut BTreeSet<String>,
    seen: &mut BTreeSet<String>,
    out: &mut Vec<String>,
) {
    let mut local_bound = bound.clone();
    for (name, expr) in &block.lets {
        if name.value == "_" {
            if let ExprKind::VarDecl {
                name: vname,
                value,
                ..
            } = &expr.kind
            {
                scan_free_expr(value, &local_bound, seen, out);
                local_bound.insert(vname.value.clone());
                continue;
            }
            scan_free_expr(expr, &local_bound, seen, out);
            continue;
        }
        scan_free_expr(expr, &local_bound, seen, out);
        local_bound.insert(name.value.clone());
    }
    scan_free_expr(&block.result, &local_bound, seen, out);
}

fn scan_free_expr(
    expr: &Expr,
    bound: &BTreeSet<String>,
    seen: &mut BTreeSet<String>,
    out: &mut Vec<String>,
) {
    match &expr.kind {
        ExprKind::Name(n) => {
            if !bound.contains(n) && seen.insert(n.clone()) {
                out.push(n.clone());
            }
        }
        ExprKind::Float(_)
        | ExprKind::Int(_)
        | ExprKind::Double(_)
        | ExprKind::Long(_)
        | ExprKind::Bool(_)
        | ExprKind::Fall => {}
        ExprKind::Neg(inner)
        | ExprKind::Not(inner)
        | ExprKind::Member(inner, _)
        | ExprKind::Repeat(inner, _)
        | ExprKind::Typed(inner, _) => scan_free_expr(inner, bound, seen, out),
        ExprKind::Break(Some(inner)) => scan_free_expr(inner, bound, seen, out),
        ExprKind::Break(None) => {}
        ExprKind::Binary(_, a, b) | ExprKind::Subscript(a, b) => {
            scan_free_expr(a, bound, seen, out);
            scan_free_expr(b, bound, seen, out);
        }
        ExprKind::Call(_, args)
        | ExprKind::Array(args)
        | ExprKind::Tuple(args)
        | ExprKind::VariantTuple { args, .. } => {
            for a in args {
                scan_free_expr(a, bound, seen, out);
            }
        }
        ExprKind::VariantStruct { fields, .. } => {
            for (_, v) in fields {
                scan_free_expr(v, bound, seen, out);
            }
        }
        ExprKind::Struct { base, fields, .. } => {
            if let Some(b) = base {
                scan_free_expr(b, bound, seen, out);
            }
            for (_, v) in fields {
                scan_free_expr(v, bound, seen, out);
            }
        }
        ExprKind::Record(fields) => {
            for (_, v) in fields {
                scan_free_expr(v, bound, seen, out);
            }
        }
        ExprKind::If {
            condition,
            then,
            otherwise,
        } => {
            scan_free_expr(condition, bound, seen, out);
            scan_free_block(then, &mut bound.clone(), seen, out);
            scan_free_block(otherwise, &mut bound.clone(), seen, out);
        }
        ExprKind::Match {
            scrutinee,
            arms,
            otherwise,
        } => {
            scan_free_expr(scrutinee, bound, seen, out);
            for arm in arms {
                let mut arm_bound = bound.clone();
                match &arm.bindings {
                    entelechy_language::VariantBindings::Unit => {}
                    entelechy_language::VariantBindings::Tuple(names) => {
                        for n in names {
                            if n.value != "_" {
                                arm_bound.insert(n.value.clone());
                            }
                        }
                    }
                    entelechy_language::VariantBindings::Struct(fields) => {
                        for (_, n) in fields {
                            if n.value != "_" {
                                arm_bound.insert(n.value.clone());
                            }
                        }
                    }
                }
                scan_free_block(&arm.body, &mut arm_bound, seen, out);
            }
            if let Some(other) = otherwise {
                scan_free_block(other, &mut bound.clone(), seen, out);
            }
        }
        ExprKind::Loop {
            count,
            name,
            init,
            more,
            until,
            body,
        } => {
            scan_free_expr(count, bound, seen, out);
            scan_free_expr(init, bound, seen, out);
            for (_, e) in more {
                scan_free_expr(e, bound, seen, out);
            }
            let mut loop_bound = bound.clone();
            loop_bound.insert(name.value.clone());
            for (n, _) in more {
                loop_bound.insert(n.value.clone());
            }
            if let Some(u) = until {
                scan_free_expr(u, &loop_bound, seen, out);
            }
            scan_free_block(body, &mut loop_bound, seen, out);
        }
        ExprKind::StmtLoop { count, until, body } => {
            scan_free_expr(count, bound, seen, out);
            if let Some(u) = until {
                scan_free_expr(u, bound, seen, out);
            }
            scan_free_block(body, &mut bound.clone(), seen, out);
        }
        ExprKind::Each(_, body) => scan_free_block(body, &mut bound.clone(), seen, out),
        ExprKind::Guard { branch, after } => {
            scan_free_block(branch, &mut bound.clone(), seen, out);
            scan_free_block(after, &mut bound.clone(), seen, out);
        }
        ExprKind::VarDecl { value, .. } => scan_free_expr(value, bound, seen, out),
        ExprKind::Assign { target, value, .. } => {
            if !bound.contains(&target.root.value) && seen.insert(target.root.value.clone()) {
                out.push(target.root.value.clone());
            }
            for step in &target.steps {
                if let entelechy_language::AssignStep::Index(idx) = step {
                    scan_free_expr(idx, bound, seen, out);
                }
            }
            scan_free_expr(value, bound, seen, out);
        }
        ExprKind::Lambda { params, body } => {
            let mut inner_bound = bound.clone();
            for (p, _) in params {
                inner_bound.insert(p.value.clone());
            }
            scan_free_block(body, &mut inner_bound, seen, out);
        }
    }
}

/// Whether `decl` has any higher-order `fn(...) -> ...` parameter.
pub(super) fn has_fn_param(decl: &FnDecl) -> bool {
    decl.args
        .iter()
        .any(|(_, ty)| ty.value.trim_start().starts_with("fn("))
}

/// Extracts interval range assumptions from a Kernel's `require <cond>;` clauses
/// for [`prove_module`] and [`verify_fn_contracts`].
pub(crate) fn assumptions_from_requires(
    requires: &[(Spanned<String>, Expr)],
) -> Result<ProofAssumptions, CompileError> {
    let mut bounds: BTreeMap<String, (f64, f64)> = BTreeMap::new();
    for (_, expr) in requires {
        collect_assumption_expr(expr, &mut bounds)?;
    }
    Ok(ProofAssumptions { ranges: bounds })
}

const FINITE_ENVELOPE: f64 = 1.0e18;

fn collect_assumption_expr(
    expr: &Expr,
    bounds: &mut BTreeMap<String, (f64, f64)>,
) -> Result<(), CompileError> {
    match &expr.kind {
        ExprKind::Binary(BinaryOp::And, a, b) => {
            collect_assumption_expr(a, bounds)?;
            collect_assumption_expr(b, bounds)?;
            Ok(())
        }
        ExprKind::Binary(op, lhs, rhs)
            if matches!(
                op,
                BinaryOp::Greater
                    | BinaryOp::GreaterEqual
                    | BinaryOp::Less
                    | BinaryOp::LessEqual
                    | BinaryOp::Equal
            ) =>
        {
            if let (Some(path), Some((c, is_int))) = (expr_path(lhs), expr_const(rhs)) {
                apply_bound(bounds, &path, *op, c, is_int);
                return Ok(());
            }
            if let (Some((c, is_int)), Some(path)) = (expr_const(lhs), expr_path(rhs)) {
                let flipped = match op {
                    BinaryOp::Greater => BinaryOp::Less,
                    BinaryOp::GreaterEqual => BinaryOp::LessEqual,
                    BinaryOp::Less => BinaryOp::Greater,
                    BinaryOp::LessEqual => BinaryOp::GreaterEqual,
                    BinaryOp::Equal => BinaryOp::Equal,
                    _ => unreachable!(),
                };
                apply_bound(bounds, &path, flipped, c, is_int);
                return Ok(());
            }
            Err(semantic(
                expr.span,
                "kernel `require` assumptions must bound a port or parameter against a constant (e.g. `require src.a >= 0.0;`)",
            ))
        }
        _ => Err(semantic(
            expr.span,
            "kernel `require` assumptions must be comparisons (`>=`, `<=`, `>`, `<`, `==`) or `&&` conjunctions",
        )),
    }
}

fn apply_bound(
    bounds: &mut BTreeMap<String, (f64, f64)>,
    path: &str,
    op: BinaryOp,
    c: f64,
    is_int: bool,
) {
    let step = if is_int { 1.0 } else { 1.0e-12 };
    let entry = bounds
        .entry(path.to_owned())
        .or_insert((-FINITE_ENVELOPE, FINITE_ENVELOPE));
    match op {
        BinaryOp::GreaterEqual => entry.0 = entry.0.max(c),
        BinaryOp::Greater => entry.0 = entry.0.max(c + step),
        BinaryOp::LessEqual => entry.1 = entry.1.min(c),
        BinaryOp::Less => entry.1 = entry.1.min(c - step),
        BinaryOp::Equal => {
            entry.0 = entry.0.max(c);
            entry.1 = entry.1.min(c);
        }
        _ => {}
    }
}

fn expr_path(expr: &Expr) -> Option<String> {
    match &expr.kind {
        ExprKind::Name(n) => Some(n.clone()),
        ExprKind::Member(inner, field) => Some(format!("{}.{field}", expr_path(inner)?)),
        _ => None,
    }
}

fn expr_const(expr: &Expr) -> Option<(f64, bool)> {
    match &expr.kind {
        ExprKind::Int(i) => Some((*i as f64, true)),
        ExprKind::Long(l) => Some((*l as f64, true)),
        ExprKind::Float(f) => Some((*f, false)),
        ExprKind::Double(d) => Some((*d, false)),
        ExprKind::Neg(inner) => expr_const(inner).map(|(v, is_int)| (-v, is_int)),
        _ => None,
    }
}

/// Verifies every declared `kernel` `require`/`ensure` contract and every
/// lowered `fn` `requires`/`ensures` contract at compile time against the
/// unoptimized validated IR (so call-site `ValueId`s map directly to `places`).
pub(crate) fn verify_contracts(
    kernel: &Kernel,
    validated: &Validated,
    places: &SourcePlaces,
    fn_contracts: &[RecordedFnContract],
) -> Result<(), CompileError> {
    let has_kernel_contracts =
        !kernel.contract_requires.is_empty() || !kernel.contract_ensures.is_empty();
    if !has_kernel_contracts && fn_contracts.is_empty() {
        return Ok(());
    }

    let assumptions = assumptions_from_requires(&kernel.contract_requires)?;

    // 1. Verify kernel `ensure` conservation & inequality laws via `prove_module`.
    if !kernel.contract_ensures.is_empty() {
        let clauses: Vec<String> = kernel
            .contract_ensures
            .iter()
            .map(|(text, _)| text.value.clone())
            .collect();
        let cert = prove_module(validated, &assumptions, &clauses, SaturateLimits::default());
        for ((text, _), proof) in kernel.contract_ensures.iter().zip(&cert.invariants) {
            match &proof.verdict {
                ProofVerdict::Proved { .. } => {}
                ProofVerdict::Disproved { reason } => {
                    return Err(semantic(
                        text.span,
                        format!(
                            "kernel `ensure {}` disproved at compile time: {reason}",
                            text.value
                        ),
                    ));
                }
                ProofVerdict::Unknown { reason } => {
                    return Err(semantic(
                        text.span,
                        format!(
                            "kernel `ensure {}` could not be proved at compile time: {reason}",
                            text.value
                        ),
                    ));
                }
            }
        }
    }

    // 2. Verify all lowered `fn` `requires` / `ensures` contracts.
    if !fn_contracts.is_empty() {
        let specs: Vec<FnContractSpec> = fn_contracts
            .iter()
            .map(|c| FnContractSpec {
                fn_index: c.fn_index,
                name: c.name.clone(),
                arg_names: c.arg_names.clone(),
                requires: c.requires.iter().map(|s| s.value.clone()).collect(),
                ensures: c.ensures.iter().map(|s| s.value.clone()).collect(),
            })
            .collect();
        let violations =
            verify_fn_contracts(validated, &assumptions, &specs, SaturateLimits::default());
        if let Some(v) = violations.into_iter().next() {
            let contract = &fn_contracts[v.spec_index];
            match v.kind {
                ContractViolationKind::Postcondition { clause_index } => {
                    let span = contract
                        .ensures
                        .get(clause_index)
                        .map(|s| s.span)
                        .unwrap_or_default();
                    return Err(semantic(
                        span,
                        format!(
                            "function `{}` postcondition `ensures {}` failed at compile time: {}",
                            v.fn_name, v.clause, v.reason
                        ),
                    )
                    .in_declaration(&v.fn_name));
                }
                ContractViolationKind::PreconditionAtCall {
                    caller_fn,
                    call_site,
                    clause_index,
                } => {
                    let span = match caller_fn {
                        None => places.entry.get(&call_site).copied(),
                        Some(fidx) => places
                            .functions
                            .get(fidx)
                            .and_then(|p| p.get(&call_site).copied()),
                    }
                    .or_else(|| contract.requires.get(clause_index).map(|s| s.span))
                    .unwrap_or_default();
                    return Err(semantic(
                        span,
                        format!(
                            "call to `{}` violates precondition `requires {}`: {}",
                            v.fn_name, v.clause, v.reason
                        ),
                    ));
                }
            }
        }
    }

    Ok(())
}
