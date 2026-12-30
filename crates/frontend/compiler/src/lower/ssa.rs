//! Pure-SSA lowering for local `var` bindings, path assignments, tuples, and
//! statement-level control flow (`if`, `match`, `loop`).
//!
//! Every form in this module compiles down to existing Entelechy IR ops
//! (`Op::Construct`, `Op::Extract`, `Op::Subscript`, `Op::Each`, `Op::If`,
//! `Op::Match`, `Op::Loop`), adding zero new IR opcodes and keeping full
//! compatibility with CPU, JIT, Wasm, GPU, `grad`, and the proof engine.

use std::collections::BTreeSet;

use entelechy_ir::{
    BinaryOp, Block as IrBlock, Field, MAX_BUDGET, MAX_LOOP_COUNT, Op, StructDef, Type, Value,
    ValueId,
};
use entelechy_language::{AssignStep, AssignTarget, Block, Expr, ExprKind, Span, Spanned};

use crate::CompileError;

use super::declare::component_index;
use super::{Builder, ExitTarget, Local, Structs, describe, fits, semantic, subscript_element};

/// State of an enclosing statement `loop count [until cond] { ... }` while
/// lowering its body.
#[derive(Clone)]
pub(super) struct StmtLoopCtx {
    /// Outer `Local::Var` slot indices mutated inside the loop body.
    pub(super) vars: Vec<usize>,
    /// Carried payload type (single var type, tuple of mutated vars, or `Int` if none).
    pub(super) carried_ty: Type,
    /// `(carried_ty, stopped: Bool)` when the body contains `break;`.
    pub(super) pair: Option<Type>,
}

/// One pre-resolved projection step along an assignment or nested-update path.
/// Any dynamic index expression is evaluated once during resolution.
pub(super) enum ResolvedStep {
    /// Struct field or tuple element (`.field`, `.0`).
    StructField {
        field_idx: u32,
        field_ty: Type,
        container_ty: Type,
        field_count: usize,
    },
    /// Constant element index on an array, vector, or matrix (`[k]`, `.x`).
    ConstIndex {
        idx: u32,
        elem_ty: Type,
        container_ty: Type,
        len: usize,
    },
    /// Non-repeating multi-component vector swizzle (`.xy`, `.rgb`).
    VecSwizzle {
        lanes: Vec<u8>,
        vec_ty: Type,
        lane_ty: Type,
        lane_count: usize,
    },
    /// Dynamic runtime `Int` index on an array, vector, or matrix (`[i]`).
    DynamicIndex {
        index_id: ValueId,
        elem_ty: Type,
        container_ty: Type,
        len: usize,
        is_array: bool,
    },
}

/// Splits `text` on `sep` at nesting depth 0 across `()`, `[]`, and `<>`.
pub(super) fn split_top_level(text: &str, sep: char) -> Vec<&str> {
    let mut parts = Vec::new();
    let mut depth = 0usize;
    let mut start = 0usize;
    for (idx, ch) in text.char_indices() {
        match ch {
            '(' | '[' | '<' => depth += 1,
            ')' | ']' | '>' => depth = depth.saturating_sub(1),
            c if c == sep && depth == 0 => {
                parts.push(&text[start..idx]);
                start = idx + c.len_utf8();
            }
            _ => {}
        }
    }
    parts.push(&text[start..]);
    parts
}

/// Returns true when `text` starts with `(` and ends with the matching `)`.
pub(super) fn wrapped_in_parens(text: &str) -> bool {
    if !text.starts_with('(') || !text.ends_with(')') {
        return false;
    }
    let mut depth = 0usize;
    for (idx, ch) in text.char_indices() {
        match ch {
            '(' => depth += 1,
            ')' => {
                depth = depth.saturating_sub(1);
                if depth == 0 && idx + 1 < text.len() {
                    return false;
                }
            }
            _ => {}
        }
    }
    depth == 0
}

/// Interns a fixed-size tuple `(T0, T1, ...)` as a `StructDef::record` with
/// fields `"0"`, `"1"`, ... so it works natively across all backends and `grad`.
pub(super) fn tuple_type(
    structs: &Structs,
    elems: &[Type],
    span: Span,
) -> Result<Type, CompileError> {
    let existing = structs.borrow().iter().position(|def| {
        !def.is_array()
            && def.fields.len() == elems.len()
            && def
                .fields
                .iter()
                .enumerate()
                .all(|(i, f)| f.ty == elems[i] && f.name == i.to_string())
    });
    if let Some(index) = existing {
        return Ok(Type::Struct(index as u32));
    }
    let name = {
        let table = structs.borrow();
        let names: Vec<String> = elems.iter().map(|ty| describe(*ty, &table)).collect();
        format!("({})", names.join(", "))
    };
    let fields = elems
        .iter()
        .enumerate()
        .map(|(i, &ty)| Field {
            name: i.to_string(),
            ty,
        })
        .collect();
    let def = StructDef::record(name, fields);
    fits(&structs.borrow(), &def, span)?;
    let mut table = structs.borrow_mut();
    table.push(def);
    Ok(Type::Struct((table.len() - 1) as u32))
}

/// Collects variable names assigned anywhere in `block` that are not shadowed
/// by an inner `let`, `var`, or loop carry inside `block`.
pub(super) fn assigned_vars_in_block(block: &Block) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    let mut shadowed = BTreeSet::new();
    scan_block(block, &mut shadowed, &mut out);
    out
}

fn scan_block(block: &Block, shadowed: &mut BTreeSet<String>, out: &mut BTreeSet<String>) {
    let mut local_shadow = shadowed.clone();
    for (name, expr) in &block.lets {
        if name.value == "_" {
            match &expr.kind {
                ExprKind::VarDecl {
                    name: vname, value, ..
                } => {
                    scan_expr(value, &local_shadow, out);
                    local_shadow.insert(vname.value.clone());
                }
                ExprKind::Assign { target, value, .. } => {
                    for step in &target.steps {
                        if let AssignStep::Index(idx) = step {
                            scan_expr(idx, &local_shadow, out);
                        }
                    }
                    scan_expr(value, &local_shadow, out);
                    if !local_shadow.contains(&target.root.value) {
                        out.insert(target.root.value.clone());
                    }
                }
                _ => scan_expr(expr, &local_shadow, out),
            }
        } else {
            scan_expr(expr, &local_shadow, out);
            local_shadow.insert(name.value.clone());
        }
    }
    scan_expr(&block.result, &local_shadow, out);
}

fn scan_expr(expr: &Expr, shadowed: &BTreeSet<String>, out: &mut BTreeSet<String>) {
    match &expr.kind {
        ExprKind::If {
            condition,
            then,
            otherwise,
        } => {
            scan_expr(condition, shadowed, out);
            scan_block(then, &mut shadowed.clone(), out);
            scan_block(otherwise, &mut shadowed.clone(), out);
        }
        ExprKind::Match {
            scrutinee,
            arms,
            otherwise,
        } => {
            scan_expr(scrutinee, shadowed, out);
            for arm in arms {
                let mut inner = shadowed.clone();
                match &arm.bindings {
                    entelechy_language::VariantBindings::Unit => {}
                    entelechy_language::VariantBindings::Tuple(names) => {
                        for n in names {
                            if n.value != "_" {
                                inner.insert(n.value.clone());
                            }
                        }
                    }
                    entelechy_language::VariantBindings::Struct(fields) => {
                        for (_, b) in fields {
                            if b.value != "_" {
                                inner.insert(b.value.clone());
                            }
                        }
                    }
                }
                scan_block(&arm.body, &mut inner, out);
            }
            if let Some(otherwise) = otherwise {
                scan_block(otherwise, &mut shadowed.clone(), out);
            }
        }
        ExprKind::VariantTuple { args, .. } => {
            for arg in args {
                scan_expr(arg, shadowed, out);
            }
        }
        ExprKind::VariantStruct { fields, .. } => {
            for (_, value) in fields {
                scan_expr(value, shadowed, out);
            }
        }
        ExprKind::Guard { branch, after } => {
            scan_block(branch, &mut shadowed.clone(), out);
            scan_block(after, &mut shadowed.clone(), out);
        }
        ExprKind::StmtLoop { count, until, body } => {
            scan_expr(count, shadowed, out);
            if let Some(until) = until {
                scan_expr(until, shadowed, out);
            }
            scan_block(body, &mut shadowed.clone(), out);
        }
        ExprKind::Assign { target, value, .. } => {
            for step in &target.steps {
                if let AssignStep::Index(idx) = step {
                    scan_expr(idx, shadowed, out);
                }
            }
            scan_expr(value, shadowed, out);
            if !shadowed.contains(&target.root.value) {
                out.insert(target.root.value.clone());
            }
        }
        ExprKind::VarDecl { value, .. } => scan_expr(value, shadowed, out),
        ExprKind::Loop {
            count,
            name,
            init,
            more,
            until,
            body,
        } => {
            scan_expr(count, shadowed, out);
            scan_expr(init, shadowed, out);
            for (_, e) in more {
                scan_expr(e, shadowed, out);
            }
            let mut inner = shadowed.clone();
            inner.insert(name.value.clone());
            for (n, _) in more {
                inner.insert(n.value.clone());
            }
            if let Some(until) = until {
                scan_expr(until, &inner, out);
            }
            scan_block(body, &mut inner, out);
        }
        ExprKind::Each(_, body) => scan_block(body, &mut shadowed.clone(), out),
        ExprKind::Call(_, args) | ExprKind::Array(args) | ExprKind::Tuple(args) => {
            for arg in args {
                scan_expr(arg, shadowed, out);
            }
        }
        ExprKind::Member(inner, _)
        | ExprKind::Repeat(inner, _)
        | ExprKind::Neg(inner)
        | ExprKind::Not(inner)
        | ExprKind::Typed(inner, _) => scan_expr(inner, shadowed, out),
        ExprKind::Break(Some(inner)) => scan_expr(inner, shadowed, out),
        ExprKind::Subscript(a, b) | ExprKind::Binary(_, a, b) => {
            scan_expr(a, shadowed, out);
            scan_expr(b, shadowed, out);
        }
        ExprKind::Struct { base, fields, .. } => {
            if let Some(base) = base {
                scan_expr(base, shadowed, out);
            }
            for (_, value) in fields {
                scan_expr(value, shadowed, out);
            }
        }
        ExprKind::Record(fields) => {
            for (_, value) in fields {
                scan_expr(value, shadowed, out);
            }
        }
        ExprKind::Lambda { params, body } => {
            let mut inner = shadowed.clone();
            for (p, _) in params {
                inner.insert(p.value.clone());
            }
            scan_block(body, &mut inner, out);
        }
        ExprKind::Float(_)
        | ExprKind::Int(_)
        | ExprKind::Double(_)
        | ExprKind::Long(_)
        | ExprKind::Bool(_)
        | ExprKind::Name(_)
        | ExprKind::Break(None)
        | ExprKind::Fall => {}
    }
}

/// Whether `block` contains a `break` targeting the enclosing `StmtLoop`
/// (not inside a nested loop).
pub(super) fn breaks_stmt(block: &Block) -> bool {
    fn of(expr: &Expr) -> bool {
        match &expr.kind {
            ExprKind::Break(_) => true,
            ExprKind::If {
                then, otherwise, ..
            } => breaks_stmt(then) || breaks_stmt(otherwise),
            ExprKind::Match {
                arms, otherwise, ..
            } => {
                arms.iter().any(|arm| breaks_stmt(&arm.body))
                    || otherwise.as_deref().is_some_and(breaks_stmt)
            }
            ExprKind::Guard { branch, after } => breaks_stmt(branch) || breaks_stmt(after),
            _ => false,
        }
    }
    of(&block.result)
}

impl Builder<'_> {
    /// Captures the current `ValueId` of every `Local::Var` slot in `self.locals`.
    pub(super) fn snapshot_vars(&self) -> Vec<(usize, ValueId)> {
        self.locals
            .iter()
            .enumerate()
            .filter_map(|(idx, (_, local))| match local {
                Local::Var(id) => Some((idx, *id)),
                _ => None,
            })
            .collect()
    }

    /// Restores `Local::Var` slots from a snapshot taken by [`Self::snapshot_vars`].
    pub(super) fn restore_vars(&mut self, snapshot: &[(usize, ValueId)]) {
        for &(idx, id) in snapshot {
            if let Some((_, Local::Var(slot))) = self.locals.get_mut(idx) {
                *slot = id;
            }
        }
    }

    /// Returns the sorted indices of outer `Local::Var` slots (`>= self.var_floor`)
    /// mutated inside `names`.
    pub(super) fn resolve_mutated_slots(&self, names: &BTreeSet<String>) -> Vec<usize> {
        let mut slots = Vec::new();
        for name in names {
            if let Some(slot) = self.locals.iter().rposition(|(local, _)| local == name)
                && slot >= self.var_floor
                && matches!(self.locals[slot].1, Local::Var(_))
            {
                slots.push(slot);
            }
        }
        slots.sort_unstable();
        slots.dedup();
        slots
    }

    /// Returns the sorted outer `Local::Var` slots mutated inside `block`.
    pub(super) fn mutated_vars_in_block(&self, block: &Block) -> Vec<usize> {
        self.resolve_mutated_slots(&assigned_vars_in_block(block))
    }

    /// Returns the current `ValueId` of a `Local::Var` slot.
    pub(super) fn var_value(&self, slot: usize) -> ValueId {
        match self.locals[slot].1 {
            Local::Var(id) => id,
            _ => unreachable!("slot {slot} is a Local::Var"),
        }
    }

    /// Packs the current values of `slots` into `state_ty` (single value if
    /// 1 slot, tuple if multiple, `Int(0)` if empty).
    pub(super) fn pack_vars(&mut self, slots: &[usize], state_ty: Type) -> ValueId {
        match slots {
            [] => self.emit(Type::Int, Op::Const(Value::Int(0))),
            [slot] => self.var_value(*slot),
            many => {
                let parts: Vec<ValueId> = many.iter().map(|&slot| self.var_value(slot)).collect();
                self.emit(state_ty, Op::Construct(parts))
            }
        }
    }

    /// Unpacks `packed` back into `slots` in `self.locals`.
    pub(super) fn unpack_vars(&mut self, slots: &[usize], packed: ValueId) {
        match slots {
            [] => {}
            [slot] => {
                self.locals[*slot].1 = Local::Var(packed);
            }
            many => {
                for (k, &slot) in many.iter().enumerate() {
                    let ty = self.ty(self.var_value(slot));
                    let val = self.emit(ty, Op::Extract(packed, k as u32));
                    self.locals[slot].1 = Local::Var(val);
                }
            }
        }
    }

    /// Computes the state type carrying `slots` (single var type, tuple, or `Int`).
    pub(super) fn vars_state_type(
        &self,
        slots: &[usize],
        span: Span,
    ) -> Result<Type, CompileError> {
        match slots {
            [] => Ok(Type::Int),
            [slot] => Ok(self.ty(self.var_value(*slot))),
            many => {
                let types: Vec<Type> = many
                    .iter()
                    .map(|&slot| self.ty(self.var_value(slot)))
                    .collect();
                tuple_type(self.shared.structs, &types, span)
            }
        }
    }

    /// The struct a partial-exit `Guard` yields when `branch` also mutates
    /// `mutated` outer `var`s: `(value, exited, var0, var1, ...)`.
    /// When `mutated` is empty, reuses [`Self::exit_pair_type`].
    pub(super) fn guard_state_type(
        &self,
        value: Type,
        mutated: &[usize],
        span: Span,
    ) -> Result<Type, CompileError> {
        if mutated.is_empty() {
            return Ok(self.exit_pair_type(value));
        }
        let mut fields = Vec::with_capacity(2 + mutated.len());
        fields.push(Field {
            name: "value".into(),
            ty: value,
        });
        fields.push(Field {
            name: "exited".into(),
            ty: Type::Bool,
        });
        let mut desc = vec![self.describe(value), "exited".to_owned()];
        for (k, &slot) in mutated.iter().enumerate() {
            let ty = self.ty(self.var_value(slot));
            desc.push(self.describe(ty));
            fields.push(Field {
                name: format!("v{k}"),
                ty,
            });
        }
        let name = format!("({})", desc.join(", "));
        if let Some(index) = self.shared.structs.find(&name) {
            return Ok(Type::Struct(index));
        }
        let def = StructDef::record(name, fields);
        fits(&self.structs(), &def, span)?;
        let mut table = self.shared.structs.borrow_mut();
        table.push(def);
        Ok(Type::Struct((table.len() - 1) as u32))
    }

    /// Lowers a statement stored under `_` in `block.lets`: `var` declaration,
    /// assignment, statement `if` / `match` / `loop`, or effect expression.
    pub(super) fn lower_stmt(&mut self, expr: &Expr) -> Result<(), CompileError> {
        match &expr.kind {
            ExprKind::VarDecl { name, ty, value } => self.lower_var_decl(name, ty.as_ref(), value),
            ExprKind::Assign { target, op, value } => {
                self.lower_assign(target, *op, value, expr.span)
            }
            ExprKind::If {
                condition,
                then,
                otherwise,
            } => self.lower_stmt_if(condition, then, otherwise, expr.span),
            ExprKind::Match {
                scrutinee,
                arms,
                otherwise,
            } => self.lower_stmt_match(scrutinee, arms, otherwise.as_deref(), expr.span),
            ExprKind::StmtLoop { count, until, body } => {
                self.lower_stmt_loop(count, until.as_deref(), body, expr.span)
            }
            _ => {
                self.value(expr)?;
                Ok(())
            }
        }
    }

    fn lower_var_decl(
        &mut self,
        name: &Spanned<String>,
        ty_ann: Option<&Spanned<String>>,
        value: &Expr,
    ) -> Result<(), CompileError> {
        if self
            .bound
            .last()
            .expect("a scope is open")
            .contains(&name.value)
        {
            return Err(semantic(
                name.span,
                format!(
                    "`{}` is already declared in this block; assign to it with `{} = ...;`",
                    name.value, name.value
                ),
            ));
        }
        let mut id = self.value(value)?;
        if let Some(ty_name) = ty_ann {
            let expected = self.resolve_type(ty_name)?;
            id = self.adapt(id, expected);
            if self.ty(id) != expected {
                return Err(semantic(
                    value.span,
                    format!(
                        "`var {}: {}` expects {}, found {}",
                        name.value,
                        ty_name.value,
                        self.describe(expected),
                        self.describe(self.ty(id))
                    ),
                ));
            }
        }
        self.fix_width(id)?;
        self.bindings.push((id, name.value.clone()));
        self.bound
            .last_mut()
            .expect("a scope is open")
            .insert(name.value.clone());
        self.locals.push((name.value.clone(), Local::Var(id)));
        Ok(())
    }

    fn lower_assign(
        &mut self,
        target: &AssignTarget,
        op: Option<entelechy_language::BinaryOp>,
        value: &Expr,
        span: Span,
    ) -> Result<(), CompileError> {
        let root_name = &target.root.value;
        let Some(slot) = self.locals.iter().rposition(|(n, _)| n == root_name) else {
            if self.args.iter().any(|(a, _)| a == root_name) {
                return Err(semantic(
                    target.root.span,
                    format!(
                        "cannot assign to function parameter `{root_name}`; copy it into a `var` first"
                    ),
                ));
            }
            if self.manifest.params.iter().any(|p| p.name == *root_name) {
                return Err(semantic(
                    target.root.span,
                    format!("cannot assign to kernel parameter `{root_name}`"),
                ));
            }
            let known: Vec<&str> = self
                .locals
                .iter()
                .map(|(n, _)| n.as_str())
                .chain(self.args.iter().map(|(a, _)| a.as_str()))
                .chain(self.manifest.params.iter().map(|p| p.name.as_str()))
                .collect();
            return Err(semantic(
                target.root.span,
                format!(
                    "`{root_name}` is not defined{}",
                    entelechy_language::did_you_mean(root_name, known)
                ),
            ));
        };
        let root_id = match &self.locals[slot].1 {
            Local::Var(id) => {
                if slot < self.var_floor {
                    return Err(semantic(
                        target.root.span,
                        format!(
                            "cannot assign to outer `var` `{root_name}` inside this expression; move the update to a statement or use a `loop` / `if` statement"
                        ),
                    ));
                }
                *id
            }
            Local::Value(_) | Local::Carried { .. } => {
                return Err(semantic(
                    target.root.span,
                    format!(
                        "cannot assign to immutable binding `{root_name}`; declare it with `var {root_name} = ...;` to reassign it"
                    ),
                ));
            }
        };

        let root_ty = self.ty(root_id);
        let (resolved, leaf_ty) = self.resolve_assign_steps(root_ty, &target.steps)?;

        let new_leaf = match op {
            None => {
                let id = self.value(value)?;
                let id = self.adapt(id, leaf_ty);
                if self.ty(id) != leaf_ty {
                    return Err(semantic(
                        value.span,
                        format!(
                            "cannot assign {} to `{root_name}` (which has type {})",
                            self.describe(self.ty(id)),
                            self.describe(leaf_ty)
                        ),
                    ));
                }
                self.fix_width(id)?;
                id
            }
            Some(ast_op) => {
                let ir_op = match ast_op {
                    entelechy_language::BinaryOp::Add => BinaryOp::Add,
                    entelechy_language::BinaryOp::Sub => BinaryOp::Sub,
                    entelechy_language::BinaryOp::Mul => BinaryOp::Mul,
                    entelechy_language::BinaryOp::Div => BinaryOp::Div,
                    _ => unreachable!("parser only produces +, -, *, / for compound assignment"),
                };
                let lhs = self.read_resolved_path(root_id, &resolved);
                let rhs = self.value(value)?;
                let mut pair = [lhs, rhs];
                self.adapt_all(&mut pair);
                let [lhs, rhs] = pair;
                let computed = if ir_op == BinaryOp::Mul
                    && let Some(product) = self.matrix_product(lhs, rhs)
                {
                    product
                } else {
                    let res_ty =
                        ir_op
                            .result_type(self.ty(lhs), self.ty(rhs))
                            .ok_or_else(|| {
                                semantic(
                                    span,
                                    format!(
                                        "cannot apply `{}=` to {} and {}",
                                        ir_op.symbol(),
                                        self.describe(self.ty(lhs)),
                                        self.describe(self.ty(rhs))
                                    ),
                                )
                            })?;
                    self.emit(res_ty, Op::Binary(ir_op, lhs, rhs))
                };
                if self.ty(computed) != leaf_ty {
                    return Err(semantic(
                        span,
                        format!(
                            "`{}=` produces {}, which does not match target type {}",
                            ir_op.symbol(),
                            self.describe(self.ty(computed)),
                            self.describe(leaf_ty)
                        ),
                    ));
                }
                self.fix_width(computed)?;
                computed
            }
        };

        let new_root = self.update_resolved_path(root_id, &resolved, new_leaf);
        self.locals[slot].1 = Local::Var(new_root);
        Ok(())
    }

    /// Resolves a chain of field / tuple-index / subscript steps against `start_ty`,
    /// evaluating any dynamic index expressions once.
    pub(super) fn resolve_assign_steps(
        &mut self,
        start_ty: Type,
        steps: &[AssignStep],
    ) -> Result<(Vec<ResolvedStep>, Type), CompileError> {
        let mut resolved = Vec::with_capacity(steps.len());
        let mut cur_ty = start_ty;
        for step in steps {
            match step {
                AssignStep::Field(field) => {
                    if let Type::Struct(index) = cur_ty {
                        if let Some(adt) = self.shared.structs.adt_by_struct(index) {
                            return Err(semantic(
                                field.span,
                                format!(
                                    "`{}` is an enum; reassign the variable with a variant constructor instead of `.{}`",
                                    adt.name, field.value
                                ),
                            ));
                        }
                        let table = self.structs();
                        let def = &table[index as usize];
                        if def.is_array() {
                            return Err(semantic(
                                field.span,
                                format!(
                                    "`{}` is an array; assign an element with `[index]`",
                                    def.name
                                ),
                            ));
                        }
                        let field_idx = def
                            .fields
                            .iter()
                            .position(|f| f.name == field.value)
                            .ok_or_else(|| {
                                semantic(
                                    field.span,
                                    format!("`{}` has no field `{}`", def.name, field.value),
                                )
                            })?;
                        let field_ty = def.fields[field_idx].ty;
                        let field_count = def.fields.len();
                        drop(table);
                        resolved.push(ResolvedStep::StructField {
                            field_idx: field_idx as u32,
                            field_ty,
                            container_ty: cur_ty,
                            field_count,
                        });
                        cur_ty = field_ty;
                    } else if let Some((count, lane)) = cur_ty.lanes() {
                        let letters: Vec<(u8, bool)> = field
                            .value
                            .chars()
                            .map(component_index)
                            .collect::<Option<Vec<_>>>()
                            .filter(|letters| {
                                (1..=4).contains(&letters.len())
                                    && letters.iter().all(|(_, color)| *color == letters[0].1)
                            })
                            .ok_or_else(|| {
                                semantic(
                                    field.span,
                                    format!(
                                        "`.{}` is not a component or swizzle; use x, y, z, w or r, g, b, a",
                                        field.value
                                    ),
                                )
                            })?;
                        if let Some((component, _)) = letters.iter().find(|(c, _)| *c >= count) {
                            let letter = field
                                .value
                                .chars()
                                .find(|l| component_index(*l).is_some_and(|(c, _)| c == *component))
                                .unwrap_or('?');
                            return Err(semantic(
                                field.span,
                                format!("{cur_ty} has no component `.{letter}`"),
                            ));
                        }
                        if letters.len() == 1 {
                            resolved.push(ResolvedStep::ConstIndex {
                                idx: u32::from(letters[0].0),
                                elem_ty: lane,
                                container_ty: cur_ty,
                                len: count as usize,
                            });
                            cur_ty = lane;
                        } else {
                            let lanes: Vec<u8> = letters.iter().map(|(c, _)| *c).collect();
                            for i in 0..lanes.len() {
                                if lanes[i + 1..].contains(&lanes[i]) {
                                    return Err(semantic(
                                        field.span,
                                        format!(
                                            "cannot assign to repeated component in `.{}`",
                                            field.value
                                        ),
                                    ));
                                }
                            }
                            let swiz_ty =
                                Type::vector(lane, lanes.len() as u8).ok_or_else(|| {
                                    semantic(
                                        field.span,
                                        format!("`.{}` is not a valid vector type", field.value),
                                    )
                                })?;
                            resolved.push(ResolvedStep::VecSwizzle {
                                lanes,
                                vec_ty: cur_ty,
                                lane_ty: lane,
                                lane_count: count as usize,
                            });
                            cur_ty = swiz_ty;
                        }
                    } else {
                        return Err(semantic(
                            field.span,
                            format!(
                                "cannot access `.{}` on {}",
                                field.value,
                                self.describe(cur_ty)
                            ),
                        ));
                    }
                }
                AssignStep::Index(index_expr) => {
                    let Some((elem_ty, count)) = subscript_element(cur_ty, &self.structs()) else {
                        return Err(semantic(
                            index_expr.span,
                            format!(
                                "`[index]` requires an array, matrix, or vector, found {}",
                                self.describe(cur_ty)
                            ),
                        ));
                    };
                    let literal = match &index_expr.kind {
                        ExprKind::Int(v) => Some(*v),
                        ExprKind::Neg(inner) => match &inner.kind {
                            ExprKind::Int(v) => Some(v.wrapping_neg()),
                            _ => None,
                        },
                        _ => None,
                    };
                    if let Some(literal) = literal {
                        if literal < 0 || literal as usize >= count {
                            return Err(semantic(
                                index_expr.span,
                                format!(
                                    "index {literal} is outside {}, whose indices are 0 to {}",
                                    self.describe(cur_ty),
                                    count - 1
                                ),
                            ));
                        }
                        resolved.push(ResolvedStep::ConstIndex {
                            idx: literal as u32,
                            elem_ty,
                            container_ty: cur_ty,
                            len: count,
                        });
                    } else {
                        let index_id = self.value(index_expr)?;
                        if self.ty(index_id) != Type::Int {
                            return Err(semantic(
                                index_expr.span,
                                format!(
                                    "an array takes an Int index, found {}",
                                    self.describe(self.ty(index_id))
                                ),
                            ));
                        }
                        resolved.push(ResolvedStep::DynamicIndex {
                            index_id,
                            elem_ty,
                            container_ty: cur_ty,
                            len: count,
                            is_array: matches!(cur_ty, Type::Struct(_)),
                        });
                    }
                    cur_ty = elem_ty;
                }
            }
        }
        Ok((resolved, cur_ty))
    }

    fn read_resolved_step(&mut self, current: ValueId, step: &ResolvedStep) -> ValueId {
        match step {
            ResolvedStep::StructField {
                field_idx,
                field_ty,
                ..
            } => self.emit(*field_ty, Op::Extract(current, *field_idx)),
            ResolvedStep::ConstIndex { idx, elem_ty, .. } => {
                self.emit(*elem_ty, Op::Extract(current, *idx))
            }
            ResolvedStep::VecSwizzle { lanes, lane_ty, .. } => {
                let swiz_ty = Type::vector(*lane_ty, lanes.len() as u8).expect("valid swizzle");
                let parts = lanes
                    .iter()
                    .map(|&lane| self.emit(*lane_ty, Op::Extract(current, u32::from(lane))))
                    .collect();
                self.emit(swiz_ty, Op::Construct(parts))
            }
            ResolvedStep::DynamicIndex {
                index_id, elem_ty, ..
            } => self.emit(*elem_ty, Op::Subscript(current, *index_id)),
        }
    }

    fn read_resolved_path(&mut self, root: ValueId, steps: &[ResolvedStep]) -> ValueId {
        let mut current = root;
        for step in steps {
            current = self.read_resolved_step(current, step);
        }
        current
    }

    /// Rebuilds `current` functionally with the leaf reached by `steps`
    /// replaced by `new_leaf`.
    pub(super) fn update_resolved_path(
        &mut self,
        current: ValueId,
        steps: &[ResolvedStep],
        new_leaf: ValueId,
    ) -> ValueId {
        let Some((first, rest)) = steps.split_first() else {
            return new_leaf;
        };
        let updated_child = if rest.is_empty() {
            new_leaf
        } else {
            let old_child = self.read_resolved_step(current, first);
            self.update_resolved_path(old_child, rest, new_leaf)
        };
        match first {
            ResolvedStep::StructField {
                field_idx,
                container_ty,
                field_count,
                ..
            } => {
                let Type::Struct(struct_idx) = *container_ty else {
                    unreachable!()
                };
                let field_types: Vec<Type> = self.structs()[struct_idx as usize]
                    .fields
                    .iter()
                    .map(|f| f.ty)
                    .collect();
                let mut parts = Vec::with_capacity(*field_count);
                for (i, &fty) in field_types.iter().enumerate() {
                    if i as u32 == *field_idx {
                        parts.push(updated_child);
                    } else {
                        parts.push(self.emit(fty, Op::Extract(current, i as u32)));
                    }
                }
                self.emit(*container_ty, Op::Construct(parts))
            }
            ResolvedStep::ConstIndex {
                idx,
                elem_ty,
                container_ty,
                len,
            } => {
                let mut parts = Vec::with_capacity(*len);
                for i in 0..*len {
                    if i as u32 == *idx {
                        parts.push(updated_child);
                    } else {
                        parts.push(self.emit(*elem_ty, Op::Extract(current, i as u32)));
                    }
                }
                self.emit(*container_ty, Op::Construct(parts))
            }
            ResolvedStep::VecSwizzle {
                lanes,
                vec_ty,
                lane_ty,
                lane_count,
            } => {
                let mut parts = Vec::with_capacity(*lane_count);
                for k in 0..*lane_count {
                    if let Some(pos) = lanes.iter().position(|&lane| usize::from(lane) == k) {
                        parts.push(self.emit(*lane_ty, Op::Extract(updated_child, pos as u32)));
                    } else {
                        parts.push(self.emit(*lane_ty, Op::Extract(current, k as u32)));
                    }
                }
                self.emit(*vec_ty, Op::Construct(parts))
            }
            ResolvedStep::DynamicIndex {
                index_id,
                elem_ty,
                container_ty,
                len,
                is_array,
            } => {
                if *is_array && *len > 4 {
                    // Use O(1) IR `Op::Each` for array dynamic writes; Octagon
                    // proves `0 <= Op::Index < len`, eliding the inner subscript clamp.
                    let id = self.reserve(*container_ty);
                    self.buffers.push(Vec::new());
                    let idx = self.emit(Type::Int, Op::Index);
                    let cond = self.emit(Type::Bool, Op::Binary(BinaryOp::Equal, idx, *index_id));
                    let if_id = self.reserve(*elem_ty);
                    let then_block = IrBlock {
                        body: Vec::new(),
                        result: updated_child,
                    };
                    self.buffers.push(Vec::new());
                    let old_elem = self.emit(*elem_ty, Op::Subscript(current, idx));
                    let else_body = self.buffers.pop().expect("buffer open");
                    let else_block = IrBlock {
                        body: else_body,
                        result: old_elem,
                    };
                    let elem = self.place(
                        if_id,
                        *elem_ty,
                        Op::If {
                            condition: cond,
                            then: then_block,
                            otherwise: else_block,
                        },
                    );
                    let each_body = self.buffers.pop().expect("buffer open");
                    self.place(
                        id,
                        *container_ty,
                        Op::Each {
                            count: *len as u32,
                            body: IrBlock {
                                body: each_body,
                                result: elem,
                            },
                        },
                    )
                } else {
                    // Small arrays, vectors, and matrices: direct elementwise select.
                    let mut parts = Vec::with_capacity(*len);
                    for k in 0..*len {
                        let k_const = self.emit(Type::Int, Op::Const(Value::Int(k as i32)));
                        let cond =
                            self.emit(Type::Bool, Op::Binary(BinaryOp::Equal, *index_id, k_const));
                        let old_k = self.emit(*elem_ty, Op::Extract(current, k as u32));
                        let selected = self.emit(
                            *elem_ty,
                            Op::If {
                                condition: cond,
                                then: IrBlock {
                                    body: Vec::new(),
                                    result: updated_child,
                                },
                                otherwise: IrBlock {
                                    body: Vec::new(),
                                    result: old_k,
                                },
                            },
                        );
                        parts.push(selected);
                    }
                    self.emit(*container_ty, Op::Construct(parts))
                }
            }
        }
    }

    /// Lowers a fallthrough statement `if` (`all_fall`) and threads any outer
    /// `var` bindings mutated inside its branches through the merged IR `Op::If`.
    fn lower_stmt_if(
        &mut self,
        condition: &Expr,
        then: &Block,
        otherwise: &Block,
        span: Span,
    ) -> Result<(), CompileError> {
        let mut names = assigned_vars_in_block(then);
        names.extend(assigned_vars_in_block(otherwise));
        let mutated = self.resolve_mutated_slots(&names);
        let state_ty = self.vars_state_type(&mutated, span)?;
        let merged = self.lower_fall_if(condition, then, otherwise, &mutated, state_ty)?;
        self.unpack_vars(&mutated, merged);
        Ok(())
    }

    /// Lowers a fallthrough statement `match` (`all_fall`) and threads any outer
    /// `var` bindings mutated inside its arms through the merged IR `Op::Match`.
    fn lower_stmt_match(
        &mut self,
        scrutinee: &Expr,
        arms: &[entelechy_language::MatchArm],
        otherwise: Option<&Block>,
        span: Span,
    ) -> Result<(), CompileError> {
        let mut names = BTreeSet::new();
        for arm in arms {
            names.extend(assigned_vars_in_block(&arm.body));
        }
        if let Some(otherwise) = otherwise {
            names.extend(assigned_vars_in_block(otherwise));
        }
        let mutated = self.resolve_mutated_slots(&names);
        let state_ty = self.vars_state_type(&mutated, span)?;
        let merged = self.lower_fall_match(scrutinee, arms, otherwise, span, &mutated, state_ty)?;
        self.unpack_vars(&mutated, merged);
        Ok(())
    }

    fn lower_fall_if(
        &mut self,
        condition: &Expr,
        then: &Block,
        otherwise: &Block,
        mutated: &[usize],
        state_ty: Type,
    ) -> Result<ValueId, CompileError> {
        let condition_id = self.value(condition)?;
        if self.ty(condition_id) != Type::Bool {
            return Err(semantic(
                condition.span,
                format!(
                    "`if` needs a Bool condition, found {}",
                    self.ty(condition_id)
                ),
            ));
        }
        let id = self.reserve(state_ty);
        let saved = self.snapshot_vars();
        let then_block = self.nested_fall_block(then, mutated, state_ty)?;
        self.restore_vars(&saved);
        let otherwise_block = self.nested_fall_block(otherwise, mutated, state_ty)?;
        self.restore_vars(&saved);
        Ok(self.place(
            id,
            state_ty,
            Op::If {
                condition: condition_id,
                then: then_block,
                otherwise: otherwise_block,
            },
        ))
    }

    fn lower_fall_match(
        &mut self,
        scrutinee: &Expr,
        arms: &[entelechy_language::MatchArm],
        otherwise: Option<&Block>,
        span: Span,
        mutated: &[usize],
        state_ty: Type,
    ) -> Result<ValueId, CompileError> {
        let plan = self.prepare_match(scrutinee, arms, otherwise, span)?;
        let id = self.reserve(state_ty);
        let saved = self.snapshot_vars();
        let mut lowered = Vec::with_capacity(plan.arms.len());
        for (values, bindings, body) in plan.arms {
            self.restore_vars(&saved);
            let block = self.with_match_bindings(plan.scrutinee_id, &bindings, |b| {
                b.scoped(body, |b, res| b.lower_fall_tail(res, mutated, state_ty))
            })?;
            lowered.push((values, block));
        }
        self.restore_vars(&saved);
        let (other_bindings, other_body) = plan.otherwise;
        let otherwise_block =
            self.with_match_bindings(plan.scrutinee_id, &other_bindings, |b| {
                b.scoped(other_body, |b, res| {
                    b.lower_fall_tail(res, mutated, state_ty)
                })
            })?;
        self.restore_vars(&saved);
        Ok(self.place(
            id,
            state_ty,
            Op::Match {
                scrutinee: plan.tag_id,
                arms: lowered,
                otherwise: otherwise_block,
            },
        ))
    }

    fn nested_fall_block(
        &mut self,
        block: &Block,
        mutated: &[usize],
        state_ty: Type,
    ) -> Result<IrBlock, CompileError> {
        self.buffers.push(Vec::new());
        let result = self.scoped(block, |builder, res| {
            builder.lower_fall_tail(res, mutated, state_ty)
        });
        let body = self.buffers.pop().expect("the nested buffer is open");
        Ok(IrBlock {
            body,
            result: result?,
        })
    }

    fn lower_fall_tail(
        &mut self,
        expr: &Expr,
        mutated: &[usize],
        state_ty: Type,
    ) -> Result<ValueId, CompileError> {
        match &expr.kind {
            ExprKind::Fall => Ok(self.pack_vars(mutated, state_ty)),
            ExprKind::If {
                condition,
                then,
                otherwise,
            } => self.lower_fall_if(condition, then, otherwise, mutated, state_ty),
            ExprKind::Match {
                scrutinee,
                arms,
                otherwise,
            } => self.lower_fall_match(
                scrutinee,
                arms,
                otherwise.as_deref(),
                expr.span,
                mutated,
                state_ty,
            ),
            _ => {
                self.value(expr)?;
                Ok(self.pack_vars(mutated, state_ty))
            }
        }
    }

    /// Lowers a statement `loop count [until cond] { ... }` by automatically
    /// packing all outer `var`s mutated inside `body` into `Op::Loop`'s carried
    /// value, threading `break;` through `(state, stopped: Bool)`, and unpacking
    /// the final `var` values back into `self.locals`.
    fn lower_stmt_loop(
        &mut self,
        count: &Expr,
        until: Option<&Expr>,
        body: &Block,
        span: Span,
    ) -> Result<(), CompileError> {
        let (bound, run_time) = match &count.kind {
            ExprKind::Int(literal) => {
                let literal = *literal as u32;
                if literal > MAX_LOOP_COUNT {
                    return Err(semantic(
                        count.span,
                        format!("`loop` bound {literal} exceeds {MAX_LOOP_COUNT}"),
                    ));
                }
                (literal, None)
            }
            ExprKind::Name(cname) if self.const_env.contains_key(cname) => {
                let literal = self.const_env[cname];
                if literal > MAX_LOOP_COUNT {
                    return Err(semantic(
                        count.span,
                        format!("`loop` bound {literal} exceeds {MAX_LOOP_COUNT}"),
                    ));
                }
                (literal, None)
            }
            _ => {
                let id = self.value(count)?;
                if self.ty(id) != Type::Int {
                    return Err(semantic(
                        count.span,
                        format!(
                            "`loop` takes an Int count, found {}",
                            self.describe(self.ty(id))
                        ),
                    ));
                }
                (MAX_BUDGET, Some(id))
            }
        };

        let mutated = self.mutated_vars_in_block(body);
        let carried_ty = self.vars_state_type(&mutated, span)?;
        let has_break = breaks_stmt(body);
        let pair = has_break.then(|| self.pair_type(carried_ty));
        let held = pair.unwrap_or(carried_ty);

        let init_state = self.pack_vars(&mutated, carried_ty);
        let init_id = match pair {
            None => init_state,
            Some(pair_ty) => {
                let running = self.emit(Type::Bool, Op::Const(Value::Bool(false)));
                self.emit(pair_ty, Op::Construct(vec![init_state, running]))
            }
        };

        // Snapshot any enclosing loop's (or scan's) carried values before opening
        // this inner `Op::Loop`, so reading them inside refers to their value
        // on entry to this loop.
        let outer_carried: Vec<super::expr::OuterCarried> = {
            let mut seen = BTreeSet::new();
            self.locals
                .iter()
                .rev()
                .filter_map(|(local_name, local)| match local {
                    Local::Carried {
                        depth,
                        ty,
                        pair,
                        field,
                    } if *depth == self.loops.len() => seen
                        .insert(local_name.clone())
                        .then(|| (local_name.clone(), *ty, *pair, *field)),
                    Local::Value(_) | Local::Var(_) => {
                        seen.insert(local_name.clone());
                        None
                    }
                    _ => None,
                })
                .collect()
        };
        let shadows = outer_carried.len();
        for (outer_name, ty, outer_pair, outer_field) in outer_carried {
            let value = self.read_carried(ty, outer_pair, outer_field);
            self.locals.push((outer_name, Local::Value(value)));
        }

        let id = self.reserve(held);
        self.loops.push(held);
        let saved_vars = self.snapshot_vars();
        let prev_stmt_loop = self.stmt_loop.replace(StmtLoopCtx {
            vars: mutated.clone(),
            carried_ty,
            pair,
        });

        let lowered: Result<_, CompileError> = (|| {
            // 1. Lower `until` block (with mutated vars bound from `Op::Carried`).
            let until_block = match (pair, until) {
                (None, None) => None,
                (None, Some(until_expr)) => {
                    self.buffers.push(Vec::new());
                    let prev_floor = self.var_floor;
                    let until_res = (|| {
                        let carried_val = self.emit(carried_ty, Op::Carried);
                        self.unpack_vars(&mutated, carried_val);
                        self.var_floor = self.locals.len();
                        let cond = self.value(until_expr)?;
                        if self.ty(cond) != Type::Bool {
                            return Err(semantic(
                                until_expr.span,
                                format!("`until` needs a Bool, found {}", self.ty(cond)),
                            ));
                        }
                        Ok(cond)
                    })();
                    self.var_floor = prev_floor;
                    self.restore_vars(&saved_vars);
                    let ubody = self.buffers.pop().expect("buffer open");
                    Some(IrBlock {
                        body: ubody,
                        result: until_res?,
                    })
                }
                (Some(pair_ty), until_opt) => {
                    self.buffers.push(Vec::new());
                    let prev_floor = self.var_floor;
                    let until_res = (|| {
                        let carried_pair = self.emit(pair_ty, Op::Carried);
                        let stopped = self.emit(Type::Bool, Op::Extract(carried_pair, 1));
                        let Some(until_expr) = until_opt else {
                            return Ok(stopped);
                        };
                        let state = self.emit(carried_ty, Op::Extract(carried_pair, 0));
                        self.unpack_vars(&mutated, state);
                        self.var_floor = self.locals.len();
                        let if_id = self.reserve(Type::Bool);
                        let then_b = self.constant_block(true);
                        let else_b = self.nested_expr(until_expr)?;
                        if self.ty(else_b.result) != Type::Bool {
                            return Err(semantic(
                                until_expr.span,
                                format!("`until` needs a Bool, found {}", self.ty(else_b.result)),
                            ));
                        }
                        Ok(self.place(
                            if_id,
                            Type::Bool,
                            Op::If {
                                condition: stopped,
                                then: then_b,
                                otherwise: else_b,
                            },
                        ))
                    })();
                    self.var_floor = prev_floor;
                    self.restore_vars(&saved_vars);
                    let ubody = self.buffers.pop().expect("buffer open");
                    Some(IrBlock {
                        body: ubody,
                        result: until_res?,
                    })
                }
            };

            // 2. Lower `body` block: unpack `Op::Carried` into `mutated` `Local::Var`s.
            self.buffers.push(Vec::new());
            let body_res = {
                let carried_val = self.emit(held, Op::Carried);
                let state = match pair {
                    None => carried_val,
                    Some(_) => self.emit(carried_ty, Op::Extract(carried_val, 0)),
                };
                self.unpack_vars(&mutated, state);
                self.block_with(body, ExitTarget::StmtLoop)
            };
            self.restore_vars(&saved_vars);
            let bbody = self.buffers.pop().expect("buffer open");
            let body_block = IrBlock {
                body: bbody,
                result: body_res?,
            };
            Ok((until_block, body_block))
        })();

        self.stmt_loop = prev_stmt_loop;
        self.restore_vars(&saved_vars);
        self.locals.truncate(self.locals.len() - shadows);
        self.loops.pop();

        let (until_block, body_block) = lowered?;
        let loop_val = self.place(
            id,
            held,
            Op::Loop {
                count: bound,
                bound: run_time,
                init: init_id,
                until: until_block,
                body: body_block,
            },
        );
        let final_state = match pair {
            None => loop_val,
            Some(_) => self.emit(carried_ty, Op::Extract(loop_val, 0)),
        };
        self.unpack_vars(&mutated, final_state);
        Ok(())
    }

    /// Lowers the tail of a `StmtLoop` body, yielding `carried_ty` or
    /// `(carried_ty, stopped: Bool)` across `Fall`, `Break(None)`, `If`, `Match`,
    /// and `Guard`.
    pub(super) fn stmt_loop_tail(&mut self, expr: &Expr) -> Result<ValueId, CompileError> {
        let ctx = self
            .stmt_loop
            .clone()
            .expect("ExitTarget::StmtLoop requires an active StmtLoopCtx");
        let res_ty = ctx.pair.unwrap_or(ctx.carried_ty);
        match &expr.kind {
            ExprKind::Fall => {
                let state = self.pack_vars(&ctx.vars, ctx.carried_ty);
                Ok(match ctx.pair {
                    None => state,
                    Some(pair_ty) => {
                        let running = self.emit(Type::Bool, Op::Const(Value::Bool(false)));
                        self.emit(pair_ty, Op::Construct(vec![state, running]))
                    }
                })
            }
            ExprKind::Break(None) => {
                let pair_ty = ctx
                    .pair
                    .expect("a StmtLoop with `break;` always has a stopped pair");
                let state = self.pack_vars(&ctx.vars, ctx.carried_ty);
                let stopped = self.emit(Type::Bool, Op::Const(Value::Bool(true)));
                Ok(self.emit(pair_ty, Op::Construct(vec![state, stopped])))
            }
            ExprKind::Break(Some(_)) => Err(semantic(
                expr.span,
                "a statement `loop count { ... }` takes `break;` with no value; to yield a value, use `loop count with acc = init { ... }`",
            )),
            ExprKind::If {
                condition,
                then,
                otherwise,
            } => {
                let condition_id = self.value(condition)?;
                if self.ty(condition_id) != Type::Bool {
                    return Err(semantic(
                        condition.span,
                        format!(
                            "`if` needs a Bool condition, found {}",
                            self.ty(condition_id)
                        ),
                    ));
                }
                let id = self.reserve(res_ty);
                let saved = self.snapshot_vars();
                let then_block = self.nested_with(then, ExitTarget::StmtLoop)?;
                self.restore_vars(&saved);
                let otherwise_block = self.nested_with(otherwise, ExitTarget::StmtLoop)?;
                self.restore_vars(&saved);
                Ok(self.place(
                    id,
                    res_ty,
                    Op::If {
                        condition: condition_id,
                        then: then_block,
                        otherwise: otherwise_block,
                    },
                ))
            }
            ExprKind::Match {
                scrutinee,
                arms,
                otherwise,
            } => {
                let plan = self.prepare_match(scrutinee, arms, otherwise.as_deref(), expr.span)?;
                let id = self.reserve(res_ty);
                let saved = self.snapshot_vars();
                let mut lowered = Vec::with_capacity(plan.arms.len());
                for (values, bindings, body) in plan.arms {
                    self.restore_vars(&saved);
                    let block = self.with_match_bindings(plan.scrutinee_id, &bindings, |b| {
                        b.block_with(body, ExitTarget::StmtLoop)
                    })?;
                    lowered.push((values, block));
                }
                self.restore_vars(&saved);
                let (other_bindings, other_body) = plan.otherwise;
                let otherwise_block =
                    self.with_match_bindings(plan.scrutinee_id, &other_bindings, |b| {
                        b.block_with(other_body, ExitTarget::StmtLoop)
                    })?;
                self.restore_vars(&saved);
                Ok(self.place(
                    id,
                    res_ty,
                    Op::Match {
                        scrutinee: plan.tag_id,
                        arms: lowered,
                        otherwise: otherwise_block,
                    },
                ))
            }
            ExprKind::Guard { branch, after } => {
                self.lower_guard(branch, after, ExitTarget::StmtLoop)
            }
            _ => Err(semantic(
                expr.span,
                "a statement `loop count { ... }` cannot `return` directly from inside the loop; assign to a `var` and `break;` instead",
            )),
        }
    }
}
