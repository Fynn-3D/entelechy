//! Expressions to instructions: every form of the language, typed and
//! diagnosed as it lowers.

use entelechy_ir::{
    BinaryOp, Block as IrBlock, MAX_BUDGET, MAX_LOOP_COUNT, Op, Type, UnaryOp, Value, ValueId,
};
use entelechy_language::{Block, Expr, ExprKind, MatchArm, Span};

use crate::CompileError;

use super::declare::component_index;
use super::{Builder, ExitKind, ExitTarget, Local, semantic, subscript_element};

/// Lowering parameters shared across every arm of one partial-exit `Guard`.
#[derive(Clone, Copy)]
struct PartialCtx<'a> {
    value_ty: Type,
    exit_pair: Type,
    adapt: bool,
    kind: ExitKind,
    break_ctx: Option<(Type, Type)>,
    stmt_loop: bool,
    mutated: &'a [usize],
}

/// Extracted payload binding `(binding_name, struct_slot, slot_type)`.
pub(super) type MatchBinding = (entelechy_language::Spanned<String>, u32, Type);

/// Resolved arm `(tags, payload_bindings, body)` in a `MatchPlan`.
pub(super) type MatchArmPlan<'m> = (Vec<i32>, Vec<MatchBinding>, &'m Block);

/// One carried variable `(name, type, optional (tuple_field, tuple_type))` for `loop`.
type CarriedBinding = (String, Type, Option<(u32, Type)>);

/// Enclosing loop carried binding snapshot `(name, type, optional pair, optional tuple field)`.
pub(super) type OuterCarried = (String, Type, Option<Type>, Option<(u32, Type)>);

/// Resolved `match` dispatch plan supporting both `Int`/unit-enum and
/// payloaded-enum destructuring.
pub(super) struct MatchPlan<'m> {
    pub(super) tag_id: ValueId,
    pub(super) scrutinee_id: ValueId,
    pub(super) arms: Vec<MatchArmPlan<'m>>,
    pub(super) otherwise: (Vec<MatchBinding>, &'m Block),
}

impl Builder<'_> {
    /// Lowers a block's tail expression against `target`, propagating the
    /// enclosing exit target to `Guard`, `If`, and `Match` results.
    pub(super) fn tail(
        &mut self,
        expr: &Expr,
        target: ExitTarget,
    ) -> Result<ValueId, CompileError> {
        let id = match target {
            ExitTarget::Break { carried, pair } => self.result_with_break(expr, carried, pair)?,
            ExitTarget::StmtLoop => self.stmt_loop_tail(expr)?,
            _ => match &expr.kind {
                ExprKind::Guard { branch, after } => self.lower_guard(branch, after, target)?,
                ExprKind::If {
                    condition,
                    then,
                    otherwise,
                } => self.lower_if(condition, then, otherwise, target)?,
                ExprKind::Match {
                    scrutinee,
                    arms,
                    otherwise,
                } => self.lower_match(scrutinee, arms, otherwise.as_deref(), expr.span, target)?,
                _ => self.value_here(expr)?,
            },
        };
        self.places.entry(id).or_insert(expr.span);
        Ok(id)
    }

    /// Lowers an expression that must produce a plain value (not an image).
    pub(super) fn value(&mut self, expr: &Expr) -> Result<ValueId, CompileError> {
        let id = self.value_here(expr)?;
        // Where the value is written, the first expression that makes it.
        self.places.entry(id).or_insert(expr.span);
        Ok(id)
    }

    /// [`Builder::value`], its place unrecorded.
    /// Keeps common leaf, binary, and call expressions in a small frame while
    /// outlining compound forms so `MAX_NESTING` recursive calls stay well
    /// inside Wasm32's 1 MiB shadow stack.
    fn value_here(&mut self, expr: &Expr) -> Result<ValueId, CompileError> {
        match &expr.kind {
            ExprKind::Float(value) => {
                let id = self.written(entelechy_ir::Number::Double(*value));
                self.mark_large(id, expr.span);
                Ok(id)
            }
            ExprKind::Int(value) => Ok(self.written(entelechy_ir::Number::Long(*value))),
            ExprKind::Double(value) => {
                Ok(self.emit(Type::Double, Op::Const(Value::Double(*value))))
            }
            ExprKind::Long(value) => Ok(self.emit(Type::Long, Op::Const(Value::Long(*value)))),
            ExprKind::Bool(value) => Ok(self.emit(Type::Bool, Op::Const(Value::Bool(*value)))),
            ExprKind::Name(name) => self.name(name, expr.span),
            ExprKind::Neg(inner) => self.unary(UnaryOp::Neg, "-", inner, expr.span),
            ExprKind::Not(inner) => self.unary(UnaryOp::Not, "!", inner, expr.span),
            ExprKind::Binary(op, left, right)
                if !matches!(
                    op,
                    entelechy_language::BinaryOp::And | entelechy_language::BinaryOp::Or
                ) =>
            {
                self.lower_binary(*op, left, right, expr.span)
            }
            ExprKind::Call(name, args) => self.call(name, args, expr.span),
            _ => self.value_here_complex(expr),
        }
    }

    #[inline(never)]
    fn value_here_complex(&mut self, expr: &Expr) -> Result<ValueId, CompileError> {
        match &expr.kind {
            // `&&` and `||` short-circuit, lowered as an `if` whose one
            // arm runs: `n != 0 && x / n > 1` divides only when `n` is
            // not zero.
            ExprKind::Binary(
                op @ (entelechy_language::BinaryOp::And | entelechy_language::BinaryOp::Or),
                left,
                right,
            ) => {
                let and = matches!(op, entelechy_language::BinaryOp::And);
                let symbol = if and { "&&" } else { "||" };
                let condition = self.value(left)?;
                if self.ty(condition) != Type::Bool {
                    return Err(semantic(
                        left.span,
                        format!(
                            "`{symbol}` takes Bool on the left, found {}",
                            self.describe(self.ty(condition))
                        ),
                    ));
                }
                // The IR numbers the value before its blocks, and the
                // blocks in written order.
                let id = self.reserve(Type::Bool);
                let prev_floor = self.var_floor;
                self.var_floor = self.locals.len();
                let branch_res = if and {
                    let other = self.nested_expr(right);
                    other.map(|other| (other, self.constant_block(false)))
                } else {
                    let settled = self.constant_block(true);
                    self.nested_expr(right).map(|other| (settled, other))
                };
                self.var_floor = prev_floor;
                let (then, otherwise) = branch_res?;
                let other = if and { &then } else { &otherwise };
                if self.ty(other.result) != Type::Bool {
                    return Err(semantic(
                        right.span,
                        format!(
                            "`{symbol}` takes Bool on the right, found {}",
                            self.describe(self.ty(other.result))
                        ),
                    ));
                }
                Ok(self.place(
                    id,
                    Type::Bool,
                    Op::If {
                        condition,
                        then,
                        otherwise,
                    },
                ))
            }
            ExprKind::Member(inner, member) => {
                // An enum's variant: unit-only `Phase.Walk` is an `Int`;
                // a payloaded enum's unit variant `Hit.Miss` constructs the tagged record.
                if let ExprKind::Name(name) = &inner.kind
                    && !self.binds(name)
                {
                    if self.shared.structs.is_enum(name) {
                        let value =
                            super::variant_of(self.shared.structs, name, member, expr.span)?;
                        return Ok(self.emit(Type::Int, Op::Const(Value::Int(value))));
                    }
                    if let Some(adt) = self.resolve_adt(&entelechy_language::Spanned {
                        value: name.clone(),
                        span: inner.span,
                    })? {
                        let variant =
                            adt.variants
                                .iter()
                                .find(|v| v.name == *member)
                                .ok_or_else(|| {
                                    semantic(
                                        expr.span,
                                        format!(
                                            "`{name}` has no variant `{member}`{}",
                                            entelechy_language::did_you_mean(
                                                member,
                                                adt.variants.iter().map(|v| v.name.as_str())
                                            )
                                        ),
                                    )
                                })?;
                        match &variant.payload {
                            super::AdtPayload::Unit => {
                                return Ok(self.build_adt_variant(&adt, variant.tag, &[]));
                            }
                            super::AdtPayload::Tuple(slots) => {
                                return Err(semantic(
                                    expr.span,
                                    format!(
                                        "`{name}.{member}` takes {} argument(s); write `{name}.{member}(...)`",
                                        slots.len()
                                    ),
                                ));
                            }
                            super::AdtPayload::Struct(_) => {
                                return Err(semantic(
                                    expr.span,
                                    format!(
                                        "`{name}.{member}` is a struct variant; write `{name}.{member} {{ ... }}`"
                                    ),
                                ));
                            }
                        }
                    }
                }
                // A capitalized name no value holds, before a member, names
                // an enum this Kernel does not reach; any other is a value
                // misspelled, and keeps its suggestion.
                let inner = match self.value(inner) {
                    Err(error)
                        if matches!(&inner.kind, ExprKind::Name(name) if name.starts_with(char::is_uppercase))
                            && error.to_string().contains("is not defined") =>
                    {
                        let ExprKind::Name(name) = &inner.kind else {
                            unreachable!()
                        };
                        return Err(semantic(
                            inner.span,
                            format!(
                                "`{name}` is not an enum or a value; `{name}.{member}` names a variant of an enum this document sees"
                            ),
                        ));
                    }
                    other => other?,
                };
                let ty = self.ty(inner);
                if let Type::Struct(index) = ty {
                    if let Some(adt) = self.shared.structs.adt_by_struct(index) {
                        return Err(semantic(
                            expr.span,
                            format!(
                                "`{}` is an enum; inspect its variants with `match`",
                                adt.name
                            ),
                        ));
                    }
                    let table = self.structs();
                    let def = &table[index as usize];
                    if def.is_array() {
                        return Err(semantic(
                            expr.span,
                            format!("`{}` is an array; take an element with `[index]`", def.name),
                        ));
                    }
                    let field = def
                        .fields
                        .iter()
                        .position(|field| &field.name == member)
                        .ok_or_else(|| {
                            semantic(expr.span, format!("`{}` has no field `{member}`", def.name))
                        })?;
                    let field_ty = def.fields[field].ty;
                    drop(table);
                    return Ok(self.emit(field_ty, Op::Extract(inner, field as u32)));
                }
                if ty.order().is_some() {
                    return Err(semantic(
                        expr.span,
                        format!("{ty} is a matrix; take a column with `[index]`"),
                    ));
                }
                let (count, lane) = ty.lanes().ok_or_else(|| {
                    semantic(
                        expr.span,
                        format!(
                            "`.{member}` needs a vector or struct, found {}",
                            self.describe(ty)
                        ),
                    )
                })?;
                // One letter is a component; two to four are a swizzle
                // from one alphabet (xyzw or rgba).
                let letters: Vec<(u8, bool)> = member
                    .chars()
                    .map(component_index)
                    .collect::<Option<Vec<_>>>()
                    .filter(|letters| {
                        (1..=4).contains(&letters.len())
                            && letters.iter().all(|(_, color)| *color == letters[0].1)
                    })
                    .ok_or_else(|| {
                        semantic(
                            expr.span,
                            format!(
                                "`.{member}` is not a component or a swizzle; use x, y, z, w or r, g, b, a, one to four of one alphabet"
                            ),
                        )
                    })?;
                if let Some((component, _)) = letters.iter().find(|(c, _)| *c >= count) {
                    let letter = member
                        .chars()
                        .find(|l| component_index(*l).is_some_and(|(c, _)| c == *component))
                        .unwrap_or('?');
                    return Err(semantic(
                        expr.span,
                        format!("{ty} has no component `.{letter}`"),
                    ));
                }
                if letters.len() == 1 {
                    return Ok(self.emit(lane, Op::Extract(inner, u32::from(letters[0].0))));
                }
                let result = match Type::vector(lane, letters.len() as u8) {
                    Some(result) => result,
                    None => {
                        return Err(semantic(
                            expr.span,
                            format!(
                                "`.{member}` would be a vector of four {lane}s, which there is none"
                            ),
                        ));
                    }
                };
                let parts = letters
                    .iter()
                    .map(|(component, _)| {
                        self.emit(lane, Op::Extract(inner, u32::from(*component)))
                    })
                    .collect();
                Ok(self.emit(result, Op::Construct(parts)))
            }
            ExprKind::Array(elements) => {
                let mut ids = Vec::with_capacity(elements.len());
                for element in elements {
                    ids.push(self.value(element)?);
                }
                self.unify(&ids, &mut []);
                let first = self.ty(ids[0]);
                for (id, element) in ids.iter().zip(elements) {
                    if self.ty(*id) != first {
                        return Err(semantic(
                            element.span,
                            format!(
                                "an array's elements are all one type: this one is {}, the first {}",
                                self.describe(self.ty(*id)),
                                self.describe(first)
                            ),
                        ));
                    }
                }
                let ty = self.array_type(first, ids.len() as u32, expr.span)?;
                Ok(self.emit(ty, Op::Construct(ids)))
            }
            ExprKind::Repeat(element, count) => {
                let count_val = self.resolve_array_count(count)?;
                let id = self.value(element)?;
                let ty = self.array_type(self.ty(id), count_val, count.span)?;
                Ok(self.emit(ty, Op::Construct(vec![id; count_val as usize])))
            }
            ExprKind::Each(count, body) => {
                let count_val = self.resolve_array_count(count)?;
                // The count is checked before the first copy, and the
                // running total of copies as they are written, since
                // nested builders multiply.
                super::check_array_count(count_val, count.span)?;
                // The body once, run per element; the optimizer writes a
                // short one out.
                let mark = self.types.len();
                let id = self.reserve(Type::Int);
                let prev_floor = self.var_floor;
                self.var_floor = self.locals.len();
                self.each.push((None, self.loops.len()));
                let once = self.nested(body);
                self.each.pop();
                self.var_floor = prev_floor;
                let once = once?;
                if !self.is_written(once.result) {
                    // Its runs are no loop's iterations, so it is held to
                    // what writing it out would hold.
                    let runs = u64::from(count_val).saturating_mul(written_out(&once.body));
                    if runs > super::MAX_UNROLLED_VALUES as u64 {
                        return Err(super::semantic(
                            count.span,
                            format!(
                                "this `[each ...]` writes its body out past {} values; nest fewer or smaller builders, or use a loop",
                                super::MAX_UNROLLED_VALUES
                            ),
                        ));
                    }
                    let ty = self.array_type(self.ty(once.result), count_val, count.span)?;
                    return Ok(self.place(
                        id,
                        ty,
                        Op::Each {
                            count: count_val,
                            body: once,
                        },
                    ));
                }
                // Written numbers take their kind from the whole array, so
                // the body is written out here, `index()` a literal.
                self.forget_from(mark);
                let mut ids = Vec::with_capacity(count_val as usize);
                for position in 0..count_val {
                    let prev_floor = self.var_floor;
                    self.var_floor = self.locals.len();
                    self.each.push((Some(position), self.loops.len()));
                    let id = self.block(body);
                    self.each.pop();
                    self.var_floor = prev_floor;
                    ids.push(id?);
                    if self.types.len() > super::MAX_UNROLLED_VALUES {
                        return Err(super::semantic(
                            count.span,
                            format!(
                                "this `[each ...]` writes its body out past {} values; nest fewer or smaller builders, or use a loop",
                                super::MAX_UNROLLED_VALUES
                            ),
                        ));
                    }
                }
                let ty = self.array_type(self.ty(ids[0]), count_val, count.span)?;
                Ok(self.emit(ty, Op::Construct(ids)))
            }
            ExprKind::Subscript(array, index) => {
                let array_id = self.value(array)?;
                let array_ty = self.ty(array_id);
                let Some((element, count)) = subscript_element(array_ty, &self.structs()) else {
                    return Err(semantic(
                        array.span,
                        format!(
                            "`[index]` takes an element of an array, a column of a matrix or a component of a vector, found {}",
                            self.describe(array_ty)
                        ),
                    ));
                };
                // A literal index is a field, checked here.
                let literal = match &index.kind {
                    ExprKind::Int(value) => Some(*value),
                    ExprKind::Neg(inner) => match &inner.kind {
                        ExprKind::Int(value) => Some(value.wrapping_neg()),
                        _ => None,
                    },
                    _ => None,
                };
                if let Some(literal) = literal {
                    if literal < 0 || literal as usize >= count {
                        return Err(semantic(
                            index.span,
                            format!(
                                "index {literal} is outside {}, whose indices are 0 to {}",
                                self.describe(array_ty),
                                count - 1
                            ),
                        ));
                    }
                    return Ok(self.emit(element, Op::Extract(array_id, literal as u32)));
                }
                let index_id = self.value(index)?;
                if self.ty(index_id) != Type::Int {
                    return Err(semantic(
                        index.span,
                        format!(
                            "an array takes an Int index, found {}",
                            self.describe(self.ty(index_id))
                        ),
                    ));
                }
                Ok(self.emit(element, Op::Subscript(array_id, index_id)))
            }
            ExprKind::Float(_)
            | ExprKind::Int(_)
            | ExprKind::Double(_)
            | ExprKind::Long(_)
            | ExprKind::Bool(_)
            | ExprKind::Name(_)
            | ExprKind::Neg(_)
            | ExprKind::Not(_)
            | ExprKind::Binary(..)
            | ExprKind::Call(..) => unreachable!("handled in value_here"),
            ExprKind::Struct { name, base, fields } => {
                if self.resolve_adt(name)?.is_some() {
                    return Err(semantic(
                        name.span,
                        format!(
                            "`{}` is an enum; construct a variant with `{}.Variant(...)` or `{}.Variant {{ ... }}`",
                            name.value, name.value, name.value
                        ),
                    ));
                }
                let index = if name.value.contains('<') || self.type_env.contains_key(&name.value) {
                    match self.resolve_type(name)? {
                        Type::Struct(idx) if self.shared.structs.adt_by_struct(idx).is_none() => {
                            idx as usize
                        }
                        Type::Struct(idx) => {
                            let adt_name = self
                                .shared
                                .structs
                                .adt_by_struct(idx)
                                .map(|a| a.name)
                                .unwrap_or_else(|| name.value.clone());
                            return Err(semantic(
                                name.span,
                                format!(
                                    "`{adt_name}` is an enum; construct a variant with `{adt_name}.Variant(...)` or `{adt_name}.Variant {{ ... }}`"
                                ),
                            ));
                        }
                        _ => {
                            return Err(semantic(
                                name.span,
                                format!("`{}` is not a struct", name.value),
                            ));
                        }
                    }
                } else {
                    self.shared
                        .structs
                        .find(&name.value)
                        .map(|index| index as usize)
                        .ok_or_else(|| {
                            // A struct its document does not see is written as
                            // its source writes it, and not offered as itself.
                            let written = entelechy_language::written_name(&name.value);
                            let structs = self.structs();
                            let known: Vec<&str> = structs
                                .iter()
                                .map(|def| def.name.as_str())
                                .filter(|known| *known != written)
                                .collect();
                            semantic(
                                name.span,
                                format!(
                                    "`{written}` is not a struct{}",
                                    entelechy_language::did_you_mean(written, known)
                                ),
                            )
                        })?
                };
                let ty = Type::Struct(index as u32);
                let base_id = match base {
                    Some(base) => {
                        let id = self.value(base)?;
                        if self.ty(id) != ty {
                            return Err(semantic(
                                base.span,
                                format!(
                                    "`..base` must be a `{}`, found {}",
                                    name.value,
                                    self.describe(self.ty(id))
                                ),
                            ));
                        }
                        Some(id)
                    }
                    None => None,
                };
                let has_nested = fields.iter().any(|(field, _)| field.value.contains('.'));
                if has_nested {
                    let Some(mut current) = base_id else {
                        let first_dotted = fields
                            .iter()
                            .find(|(f, _)| f.value.contains('.'))
                            .expect("has_nested");
                        return Err(semantic(
                            first_dotted.0.span,
                            format!(
                                "`{}` needs `..base` to update a nested field like `{}`",
                                name.value, first_dotted.0.value
                            ),
                        ));
                    };
                    let mut seen = std::collections::BTreeSet::new();
                    for (field, value) in fields {
                        if !seen.insert(field.value.as_str()) {
                            return Err(semantic(
                                field.span,
                                format!("field `{}` is set twice", field.value),
                            ));
                        }
                        let steps: Vec<entelechy_language::AssignStep> = field
                            .value
                            .split('.')
                            .map(|seg| {
                                entelechy_language::AssignStep::Field(entelechy_language::Spanned {
                                    value: seg.to_owned(),
                                    span: field.span,
                                })
                            })
                            .collect();
                        let (resolved, expected) = self.resolve_assign_steps(ty, &steps)?;
                        let id = self.value(value)?;
                        let id = self.adapt(id, expected);
                        if self.ty(id) != expected {
                            return Err(semantic(
                                value.span,
                                format!(
                                    "`{}.{}` expects {}, found {}",
                                    name.value,
                                    field.value,
                                    self.describe(expected),
                                    self.describe(self.ty(id))
                                ),
                            ));
                        }
                        current = self.update_resolved_path(current, &resolved, id);
                    }
                    return Ok(current);
                }
                let field_count = self.structs()[index].fields.len();
                let mut given: Vec<Option<ValueId>> = vec![None; field_count];
                for (field, value) in fields {
                    let position = self.structs()[index]
                        .fields
                        .iter()
                        .position(|f| f.name == field.value)
                        .ok_or_else(|| {
                            semantic(
                                field.span,
                                format!("`{}` has no field `{}`", name.value, field.value),
                            )
                        })?;
                    if given[position].is_some() {
                        return Err(semantic(
                            field.span,
                            format!("field `{}` is set twice", field.value),
                        ));
                    }
                    let id = self.value(value)?;
                    let expected = self.structs()[index].fields[position].ty;
                    let id = self.adapt(id, expected);
                    if self.ty(id) != expected {
                        return Err(semantic(
                            value.span,
                            format!(
                                "`{}.{}` expects {}, found {}",
                                name.value,
                                field.value,
                                self.describe(expected),
                                self.describe(self.ty(id))
                            ),
                        ));
                    }
                    given[position] = Some(id);
                }
                let mut parts = Vec::with_capacity(field_count);
                for (position, slot) in given.into_iter().enumerate() {
                    let id = match (slot, base_id) {
                        (Some(id), _) => id,
                        (None, Some(base)) => {
                            let field_ty = self.structs()[index].fields[position].ty;
                            self.emit(field_ty, Op::Extract(base, position as u32))
                        }
                        (None, None) => {
                            return Err(semantic(
                                name.span,
                                format!(
                                    "`{}` needs field `{}`; set it or start from `..base`",
                                    name.value,
                                    self.structs()[index].fields[position].name
                                ),
                            ));
                        }
                    };
                    parts.push(id);
                }
                Ok(self.emit(ty, Op::Construct(parts)))
            }
            ExprKind::Record(fields) => {
                let manifest = self.shared.manifest;
                let Some(record) = self.shared.record else {
                    let why = match manifest.outputs.len() {
                        0 | 1 => "this Kernel has one output, and gives its value".to_owned(),
                        _ => format!(
                            "several outputs are a map's, and this Kernel is {}",
                            super::a(manifest.mode.name())
                        ),
                    };
                    return Err(semantic(
                        expr.span,
                        format!("`{{ name: .. }}` gives a Kernel's outputs by name; {why}"),
                    ));
                };
                let names: Vec<&str> = manifest.outputs.iter().map(|p| p.name.as_str()).collect();
                let mut given: Vec<Option<ValueId>> = vec![None; names.len()];
                for (field, value) in fields {
                    let Some(position) = names.iter().position(|name| *name == field.value) else {
                        return Err(semantic(
                            field.span,
                            format!(
                                "`{}` is not an output of this Kernel{}",
                                field.value,
                                entelechy_language::did_you_mean(
                                    &field.value,
                                    names.iter().copied()
                                )
                            ),
                        ));
                    };
                    if given[position].is_some() {
                        return Err(semantic(
                            field.span,
                            format!("output `{}` is given twice", field.value),
                        ));
                    }
                    let id = self.value(value)?;
                    let expected = manifest.outputs[position].element();
                    let id = self.adapt(id, expected);
                    if self.ty(id) != expected {
                        return Err(semantic(
                            value.span,
                            format!(
                                "output `{}` needs {} per element, found {}",
                                field.value,
                                super::a(&self.describe(expected)),
                                self.describe(self.ty(id))
                            ),
                        ));
                    }
                    given[position] = Some(id);
                }
                let mut parts = Vec::with_capacity(names.len());
                for (position, slot) in given.into_iter().enumerate() {
                    let Some(id) = slot else {
                        return Err(semantic(
                            expr.span,
                            format!(
                                "every output is given once; `{}` is missing",
                                names[position]
                            ),
                        ));
                    };
                    parts.push(id);
                }
                Ok(self.emit(Type::Struct(record), Op::Construct(parts)))
            }
            ExprKind::Tuple(elements) => {
                let mut ids = Vec::with_capacity(elements.len());
                let mut elem_types = Vec::with_capacity(elements.len());
                for element in elements {
                    let id = self.value(element)?;
                    self.fix_width(id)?;
                    elem_types.push(self.ty(id));
                    ids.push(id);
                }
                let ty = super::ssa::tuple_type(self.shared.structs, &elem_types, expr.span)?;
                Ok(self.emit(ty, Op::Construct(ids)))
            }
            ExprKind::Typed(inner, ty_name) => {
                let expected = self.resolve_type(ty_name)?;
                let id = self.value(inner)?;
                let id = self.adapt(id, expected);
                if self.ty(id) != expected {
                    return Err(semantic(
                        inner.span,
                        format!(
                            "type annotation `{}` expects {}, found {}",
                            ty_name.value,
                            self.describe(expected),
                            self.describe(self.ty(id))
                        ),
                    ));
                }
                Ok(id)
            }
            ExprKind::Lambda { .. } => Err(semantic(
                expr.span,
                "lambdas `|x| ...` are compile-time arguments to higher-order `fn(...) -> ...` parameters; they cannot be stored as runtime values",
            )),
            ExprKind::VarDecl { .. } | ExprKind::Assign { .. } | ExprKind::StmtLoop { .. } => {
                Err(semantic(
                    expr.span,
                    "a statement (`var`, assignment, or statement `loop`) cannot be used as a value expression",
                ))
            }
            ExprKind::VariantTuple {
                enum_name,
                variant,
                args,
            } => self.lower_variant_tuple(enum_name, variant, args, expr.span),
            ExprKind::VariantStruct {
                enum_name,
                variant,
                fields,
            } => self.lower_variant_struct(enum_name, variant, fields, expr.span),
            ExprKind::If {
                condition,
                then,
                otherwise,
            } => {
                let prev_floor = self.var_floor;
                self.var_floor = self.locals.len();
                let res = self.lower_if(condition, then, otherwise, ExitTarget::Infer);
                self.var_floor = prev_floor;
                res
            }
            ExprKind::Match {
                scrutinee,
                arms,
                otherwise,
            } => {
                let prev_floor = self.var_floor;
                self.var_floor = self.locals.len();
                let res = self.lower_match(
                    scrutinee,
                    arms,
                    otherwise.as_deref(),
                    expr.span,
                    ExitTarget::Infer,
                );
                self.var_floor = prev_floor;
                res
            }
            ExprKind::Break(_) => Err(semantic(
                expr.span,
                "`break` gives a `loop` its value; write it among a loop body's statements, as `if done { break x; }`",
            )),
            ExprKind::Fall => Ok(self.emit(Type::Int, Op::Const(Value::Int(0)))),
            ExprKind::Guard { branch, after } => self.lower_guard(branch, after, ExitTarget::Infer),
            ExprKind::Loop {
                count,
                name,
                init,
                more,
                until,
                body,
            } => {
                // A literal or `const N` count is the static bound; any other
                // `Int` is read once and runs as given, the element's budget its bound.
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
                let (carried, init_id, carried_bindings): (Type, ValueId, Vec<CarriedBinding>) =
                    if more.is_empty() {
                        let init_id = self.value(init)?;
                        let carried = self.ty(init_id);
                        (carried, init_id, vec![(name.value.clone(), carried, None)])
                    } else {
                        let mut seen_names = std::collections::BTreeSet::new();
                        let mut ids = Vec::with_capacity(1 + more.len());
                        let mut types = Vec::with_capacity(1 + more.len());
                        let mut names = Vec::with_capacity(1 + more.len());
                        for (binding, init_expr) in std::iter::once((name, init.as_ref()))
                            .chain(more.iter().map(|(n, e)| (n, e)))
                        {
                            if !seen_names.insert(binding.value.as_str()) {
                                return Err(semantic(
                                    binding.span,
                                    format!("loop carries `{}` twice", binding.value),
                                ));
                            }
                            let val_id = self.value(init_expr)?;
                            self.fix_width(val_id)?;
                            types.push(self.ty(val_id));
                            ids.push(val_id);
                            names.push(binding.value.clone());
                        }
                        let carried =
                            super::ssa::tuple_type(self.shared.structs, &types, name.span)?;
                        let init_tuple = self.emit(carried, Op::Construct(ids));
                        let bindings = names
                            .into_iter()
                            .zip(types)
                            .enumerate()
                            .map(|(i, (n, ty))| (n, ty, Some((i as u32, carried))))
                            .collect();
                        (carried, init_tuple, bindings)
                    };
                // A body that breaks carries the value and whether the
                // loop stopped; the `until` test reads the second, so a
                // `break` exists only in the compiler.
                let pair = breaks(body).then(|| self.pair_type(carried));
                let init_id = match pair {
                    None => init_id,
                    Some(pair) => {
                        let running = self.emit(Type::Bool, Op::Const(Value::Bool(false)));
                        self.emit(pair, Op::Construct(vec![init_id, running]))
                    }
                };
                let held = pair.unwrap_or(carried);
                // The enclosing loop's (or scan's) carried values are read
                // before this loop and stand under their names inside it;
                // `Carried` inside means this loop's own value.
                let outer: Vec<OuterCarried> = {
                    let mut seen = std::collections::BTreeSet::new();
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
                let shadows = outer.len();
                for (outer_name, ty, pair, field) in outer {
                    let value = self.read_carried(ty, pair, field);
                    self.locals.push((outer_name, Local::Value(value)));
                }
                let id = self.reserve(held);
                self.loops.push(held);
                let carried_count = carried_bindings.len();
                for (binding_name, binding_ty, field) in carried_bindings {
                    self.locals.push((
                        binding_name,
                        Local::Carried {
                            depth: self.loops.len(),
                            ty: binding_ty,
                            pair,
                            field,
                        },
                    ));
                }
                let prev_floor = self.var_floor;
                self.var_floor = self.locals.len();
                let lowered = (|| {
                    let until_block = match pair {
                        None => match until {
                            Some(until) => {
                                let block = self.nested_expr(until)?;
                                if self.ty(block.result) != Type::Bool {
                                    return Err(semantic(
                                        until.span,
                                        format!(
                                            "`until` needs a Bool, found {}",
                                            self.ty(block.result)
                                        ),
                                    ));
                                }
                                Some(block)
                            }
                            None => None,
                        },
                        Some(pair) => Some(self.until_or_stopped(until.as_deref(), pair)?),
                    };
                    let body_block = match pair {
                        None => {
                            let body_block = self.nested_with(
                                body,
                                ExitTarget::Known {
                                    ty: carried,
                                    adapt: false,
                                    kind: ExitKind::Loop,
                                },
                            )?;
                            let next = self.ty(body_block.result);
                            if next != carried {
                                return Err(semantic(
                                    body.result.span,
                                    format!(
                                        "loop carries {} but the body gives {}",
                                        self.describe(carried),
                                        self.describe(next)
                                    ),
                                ));
                            }
                            body_block
                        }
                        Some(pair) => self.nested_with_break(body, carried, pair)?,
                    };
                    Ok((until_block, body_block))
                })();
                self.var_floor = prev_floor;
                self.locals.truncate(self.locals.len() - carried_count);
                self.locals.truncate(self.locals.len() - shadows);
                self.loops.pop();
                let (until_block, body_block) = lowered?;
                let value = self.place(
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
                Ok(match pair {
                    None => value,
                    Some(_) => self.emit(carried, Op::Extract(value, 0)),
                })
            }
        }
    }

    /// The exit test of a loop whose body breaks: stopped, or the written
    /// `until`.
    fn until_or_stopped(
        &mut self,
        until: Option<&Expr>,
        pair: Type,
    ) -> Result<IrBlock, CompileError> {
        self.buffers.push(Vec::new());
        let built = (|| {
            let carried = self.emit(pair, Op::Carried);
            let stopped = self.emit(Type::Bool, Op::Extract(carried, 1));
            let Some(until) = until else {
                return Ok(stopped);
            };
            let id = self.reserve(Type::Bool);
            let then = self.constant_block(true);
            let otherwise = self.nested_expr(until)?;
            if self.ty(otherwise.result) != Type::Bool {
                return Err(semantic(
                    until.span,
                    format!("`until` needs a Bool, found {}", self.ty(otherwise.result)),
                ));
            }
            Ok(self.place(
                id,
                Type::Bool,
                Op::If {
                    condition: stopped,
                    then,
                    otherwise,
                },
            ))
        })();
        let body = self.buffers.pop().expect("the nested buffer is open");
        Ok(IrBlock {
            body,
            result: built?,
        })
    }

    /// A loop body that may `break`, lowered into its own block giving the
    /// next carried value and whether the loop stopped.
    fn nested_with_break(
        &mut self,
        block: &Block,
        carried: Type,
        pair: Type,
    ) -> Result<IrBlock, CompileError> {
        self.buffers.push(Vec::new());
        let result = self.scoped(block, |builder, result| {
            builder.result_with_break(result, carried, pair)
        });
        let body = self.buffers.pop().expect("the nested buffer is open");
        Ok(IrBlock {
            body,
            result: result?,
        })
    }

    /// The result of a loop body that may `break`: every path gives the
    /// carried value and whether it stopped, one type across paths.
    fn result_with_break(
        &mut self,
        expr: &Expr,
        carried: Type,
        pair: Type,
    ) -> Result<ValueId, CompileError> {
        match &expr.kind {
            ExprKind::Break(value) => {
                let Some(value) = value else {
                    return Err(semantic(
                        expr.span,
                        "loop with a carried value needs `break value;`, not bare `break;`",
                    ));
                };
                let id = self.value(value)?;
                let id = self.adapt(id, carried);
                if self.ty(id) != carried {
                    return Err(semantic(
                        value.span,
                        format!(
                            "loop carries {} but `break` gives {}",
                            self.describe(carried),
                            self.describe(self.ty(id))
                        ),
                    ));
                }
                let stopped = self.emit(Type::Bool, Op::Const(Value::Bool(true)));
                Ok(self.emit(pair, Op::Construct(vec![id, stopped])))
            }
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
                let id = self.reserve(pair);
                let saved = self.snapshot_vars();
                let then_block = self.nested_with_break(then, carried, pair)?;
                self.restore_vars(&saved);
                let otherwise_block = self.nested_with_break(otherwise, carried, pair)?;
                self.restore_vars(&saved);
                Ok(self.place(
                    id,
                    pair,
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
                let id = self.reserve(pair);
                let saved = self.snapshot_vars();
                let mut lowered = Vec::with_capacity(plan.arms.len());
                for (values, bindings, body) in plan.arms {
                    self.restore_vars(&saved);
                    let block = self.with_match_bindings(plan.scrutinee_id, &bindings, |b| {
                        b.scoped(body, |b, res| b.result_with_break(res, carried, pair))
                    })?;
                    lowered.push((values, block));
                }
                self.restore_vars(&saved);
                let (other_bindings, other_body) = plan.otherwise;
                let otherwise_block =
                    self.with_match_bindings(plan.scrutinee_id, &other_bindings, |b| {
                        b.scoped(other_body, |b, res| b.result_with_break(res, carried, pair))
                    })?;
                self.restore_vars(&saved);
                Ok(self.place(
                    id,
                    pair,
                    Op::Match {
                        scrutinee: plan.tag_id,
                        arms: lowered,
                        otherwise: otherwise_block,
                    },
                ))
            }
            ExprKind::Guard { branch, after } => {
                self.lower_guard(branch, after, ExitTarget::Break { carried, pair })
            }
            _ => {
                let id = self.value(expr)?;
                if self.ty(id) != carried {
                    return Err(semantic(
                        expr.span,
                        format!(
                            "loop carries {} but the body gives {}",
                            self.describe(carried),
                            self.describe(self.ty(id))
                        ),
                    ));
                }
                let running = self.emit(Type::Bool, Op::Const(Value::Bool(false)));
                Ok(self.emit(pair, Op::Construct(vec![id, running])))
            }
        }
    }

    fn lower_if(
        &mut self,
        condition: &Expr,
        then: &Block,
        otherwise: &Block,
        target: ExitTarget,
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
        let id = self.reserve(Type::Bool);
        let saved = self.snapshot_vars();
        let mut then_block = self.nested_with(then, target)?;
        self.restore_vars(&saved);
        let mut otherwise_block = self.nested_with(otherwise, target)?;
        self.restore_vars(&saved);
        let results = [then_block.result, otherwise_block.result];
        self.unify(&results, &mut [&mut then_block, &mut otherwise_block]);
        if let ExitTarget::Known {
            ty, adapt: true, ..
        } = target
        {
            self.adapt_in(&results, ty, &mut [&mut then_block, &mut otherwise_block]);
        }
        let (a, b) = (self.ty(then_block.result), self.ty(otherwise_block.result));
        if a != b {
            return Err(semantic(
                otherwise.result.span,
                format!(
                    "`if` branches give {} and {}; they must agree",
                    self.describe(a),
                    self.describe(b)
                ),
            ));
        }
        Ok(self.place(
            id,
            a,
            Op::If {
                condition: condition_id,
                then: then_block,
                otherwise: otherwise_block,
            },
        ))
    }

    fn lower_match(
        &mut self,
        scrutinee: &Expr,
        arms: &[MatchArm],
        otherwise: Option<&Block>,
        span: Span,
        target: ExitTarget,
    ) -> Result<ValueId, CompileError> {
        let plan = self.prepare_match(scrutinee, arms, otherwise, span)?;
        let id = self.reserve(Type::Int);
        let saved = self.snapshot_vars();
        let mut blocks = Vec::with_capacity(plan.arms.len());
        for (_, bindings, body) in &plan.arms {
            self.restore_vars(&saved);
            blocks.push(self.with_match_bindings(plan.scrutinee_id, bindings, |b| {
                b.block_with(body, target)
            })?);
        }
        self.restore_vars(&saved);
        let (other_bindings, other_body) = plan.otherwise;
        let mut otherwise_block =
            self.with_match_bindings(plan.scrutinee_id, &other_bindings, |b| {
                b.block_with(other_body, target)
            })?;
        self.restore_vars(&saved);
        {
            let mut results: Vec<ValueId> = blocks.iter().map(|block| block.result).collect();
            results.push(otherwise_block.result);
            let mut all: Vec<&mut IrBlock> = blocks.iter_mut().collect();
            all.push(&mut otherwise_block);
            self.unify(&results, &mut all);
            if let ExitTarget::Known {
                ty, adapt: true, ..
            } = target
            {
                self.adapt_in(&results, ty, &mut all);
            }
        }
        let mut lowered = Vec::with_capacity(plan.arms.len());
        let mut ty: Option<(Type, Span)> = None;
        for ((values, _, body), block) in plan.arms.into_iter().zip(blocks) {
            let arm_ty = self.ty(block.result);
            if let Some((first, _)) = ty
                && first != arm_ty
            {
                return Err(semantic(
                    body.result.span,
                    format!(
                        "`match` arms give {} and {}; they must agree",
                        self.describe(first),
                        self.describe(arm_ty)
                    ),
                ));
            }
            ty = Some((arm_ty, body.result.span));
            lowered.push((values, block));
        }
        let otherwise_ty = self.ty(otherwise_block.result);
        if let Some((first, _)) = ty
            && first != otherwise_ty
        {
            return Err(semantic(
                other_body.result.span,
                format!(
                    "`match` arms give {} and {}; they must agree",
                    self.describe(first),
                    self.describe(otherwise_ty)
                ),
            ));
        }
        Ok(self.place(
            id,
            otherwise_ty,
            Op::Match {
                scrutinee: plan.tag_id,
                arms: lowered,
                otherwise: otherwise_block,
            },
        ))
    }

    /// Lowers a partial-exit statement `if` or `match` (`branch`) followed by
    /// the rest of its enclosing block (`after`) to `(value, exited: Bool, vars...)`
    /// + one `Op::If` dispatching to `after` only on fallthrough, keeping IR size O(N).
    pub(super) fn lower_guard(
        &mut self,
        branch: &Block,
        after: &Block,
        target: ExitTarget,
    ) -> Result<ValueId, CompileError> {
        let (value_ty, adapt, kind, break_ctx, stmt_loop, after_target) = match target {
            ExitTarget::Known { ty, adapt, kind } => (ty, adapt, kind, None, false, target),
            ExitTarget::Break { carried, pair } => (
                pair,
                false,
                ExitKind::Loop,
                Some((carried, pair)),
                false,
                target,
            ),
            ExitTarget::StmtLoop => {
                let sctx = self
                    .stmt_loop
                    .as_ref()
                    .expect("ExitTarget::StmtLoop requires active StmtLoopCtx");
                let ty = sctx.pair.unwrap_or(sctx.carried_ty);
                (ty, false, ExitKind::Loop, None, true, target)
            }
            ExitTarget::Infer => {
                let ty = self.probe_guard_type(branch, after)?;
                (
                    ty,
                    true,
                    ExitKind::Inferred,
                    None,
                    false,
                    ExitTarget::Known {
                        ty,
                        adapt: true,
                        kind: ExitKind::Inferred,
                    },
                )
            }
        };
        let mutated = self.mutated_vars_in_block(branch);
        let exit_pair = self.guard_state_type(value_ty, &mutated, branch.result.span)?;
        let ctx = PartialCtx {
            value_ty,
            exit_pair,
            adapt,
            kind,
            break_ctx,
            stmt_loop,
            mutated: &mutated,
        };
        let saved = self.snapshot_vars();
        let pair_id = self.lower_partial_block(branch, ctx)?;
        self.restore_vars(&saved);
        let exited = self.emit(Type::Bool, Op::Extract(pair_id, 1));
        let id = self.reserve(value_ty);
        self.buffers.push(Vec::new());
        let extracted = self.emit(value_ty, Op::Extract(pair_id, 0));
        let then_body = self.buffers.pop().expect("the nested buffer is open");
        let then_block = IrBlock {
            body: then_body,
            result: extracted,
        };
        self.buffers.push(Vec::new());
        let after_result = (|| {
            for (k, &slot) in mutated.iter().enumerate() {
                let var_ty = self.ty(self.var_value(slot));
                let updated = self.emit(var_ty, Op::Extract(pair_id, (2 + k) as u32));
                self.locals[slot].1 = Local::Var(updated);
            }
            let res = self.block_with(after, after_target)?;
            if ctx.break_ctx.is_some() || ctx.stmt_loop {
                return Ok(res);
            }
            let res = if ctx.adapt {
                self.adapt(res, ctx.value_ty)
            } else {
                res
            };
            let actual = self.ty(res);
            if actual != ctx.value_ty {
                return Err(self.exit_type_error(
                    after.result.span,
                    ctx.value_ty,
                    actual,
                    ctx.kind,
                ));
            }
            Ok(res)
        })();
        self.restore_vars(&saved);
        let otherwise_body = self.buffers.pop().expect("the nested buffer is open");
        let otherwise_block = IrBlock {
            body: otherwise_body,
            result: after_result?,
        };
        Ok(self.place(
            id,
            value_ty,
            Op::If {
                condition: exited,
                then: then_block,
                otherwise: otherwise_block,
            },
        ))
    }

    fn lower_partial_block(
        &mut self,
        block: &Block,
        ctx: PartialCtx<'_>,
    ) -> Result<ValueId, CompileError> {
        self.scoped(block, |builder, result| {
            builder.lower_partial_expr(result, ctx)
        })
    }

    fn nested_partial(
        &mut self,
        block: &Block,
        ctx: PartialCtx<'_>,
    ) -> Result<IrBlock, CompileError> {
        self.buffers.push(Vec::new());
        let result = self.lower_partial_block(block, ctx);
        let body = self.buffers.pop().expect("the nested buffer is open");
        Ok(IrBlock {
            body,
            result: result?,
        })
    }

    fn emit_partial_state(&mut self, val: ValueId, exited: bool, ctx: PartialCtx<'_>) -> ValueId {
        let flag = self.emit(Type::Bool, Op::Const(Value::Bool(exited)));
        let mut parts = Vec::with_capacity(2 + ctx.mutated.len());
        parts.push(val);
        parts.push(flag);
        for &slot in ctx.mutated {
            parts.push(self.var_value(slot));
        }
        self.emit(ctx.exit_pair, Op::Construct(parts))
    }

    /// Lowers a branch of a partial-exit `Guard` to `(value, exited: Bool, vars...)`.
    fn lower_partial_expr(
        &mut self,
        expr: &Expr,
        ctx: PartialCtx<'_>,
    ) -> Result<ValueId, CompileError> {
        let id = match &expr.kind {
            ExprKind::Fall => {
                let zero = self.zero_value(ctx.value_ty);
                self.emit_partial_state(zero, false, ctx)
            }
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
                let id = self.reserve(ctx.exit_pair);
                let saved = self.snapshot_vars();
                let then_block = self.nested_partial(then, ctx)?;
                self.restore_vars(&saved);
                let otherwise_block = self.nested_partial(otherwise, ctx)?;
                self.restore_vars(&saved);
                self.place(
                    id,
                    ctx.exit_pair,
                    Op::If {
                        condition: condition_id,
                        then: then_block,
                        otherwise: otherwise_block,
                    },
                )
            }
            ExprKind::Match {
                scrutinee,
                arms,
                otherwise,
            } => {
                let plan = self.prepare_match(scrutinee, arms, otherwise.as_deref(), expr.span)?;
                let id = self.reserve(ctx.exit_pair);
                let saved = self.snapshot_vars();
                let mut lowered = Vec::with_capacity(plan.arms.len());
                for (values, bindings, body) in plan.arms {
                    self.restore_vars(&saved);
                    let block = self.with_match_bindings(plan.scrutinee_id, &bindings, |b| {
                        b.lower_partial_block(body, ctx)
                    })?;
                    lowered.push((values, block));
                }
                self.restore_vars(&saved);
                let (other_bindings, other_body) = plan.otherwise;
                let otherwise_block =
                    self.with_match_bindings(plan.scrutinee_id, &other_bindings, |b| {
                        b.lower_partial_block(other_body, ctx)
                    })?;
                self.restore_vars(&saved);
                self.place(
                    id,
                    ctx.exit_pair,
                    Op::Match {
                        scrutinee: plan.tag_id,
                        arms: lowered,
                        otherwise: otherwise_block,
                    },
                )
            }
            ExprKind::Guard { branch, after } => {
                let saved = self.snapshot_vars();
                let inner_pair = self.lower_partial_block(branch, ctx)?;
                self.restore_vars(&saved);
                let exited = self.emit(Type::Bool, Op::Extract(inner_pair, 1));
                let id = self.reserve(ctx.exit_pair);
                let then_block = IrBlock {
                    body: Vec::new(),
                    result: inner_pair,
                };
                self.buffers.push(Vec::new());
                let after_res = {
                    for (k, &slot) in ctx.mutated.iter().enumerate() {
                        let var_ty = self.ty(self.var_value(slot));
                        let updated = self.emit(var_ty, Op::Extract(inner_pair, (2 + k) as u32));
                        self.locals[slot].1 = Local::Var(updated);
                    }
                    self.lower_partial_block(after, ctx)
                };
                self.restore_vars(&saved);
                let otherwise_body = self.buffers.pop().expect("the nested buffer is open");
                let otherwise_block = IrBlock {
                    body: otherwise_body,
                    result: after_res?,
                };
                self.place(
                    id,
                    ctx.exit_pair,
                    Op::If {
                        condition: exited,
                        then: then_block,
                        otherwise: otherwise_block,
                    },
                )
            }
            ExprKind::Break(value) => {
                if ctx.stmt_loop {
                    if value.is_some() {
                        return Err(semantic(
                            expr.span,
                            "a statement `loop count { ... }` takes `break;` with no value; to yield a value, use `loop count with acc = init { ... }`",
                        ));
                    }
                    let sctx = self
                        .stmt_loop
                        .clone()
                        .expect("stmt_loop requires StmtLoopCtx");
                    let pair_ty = sctx.pair.expect("StmtLoop with break has stopped pair");
                    let state = self.pack_vars(&sctx.vars, sctx.carried_ty);
                    let stopped = self.emit(Type::Bool, Op::Const(Value::Bool(true)));
                    let break_val = self.emit(pair_ty, Op::Construct(vec![state, stopped]));
                    self.emit_partial_state(break_val, true, ctx)
                } else {
                    let Some((carried, break_pair)) = ctx.break_ctx else {
                        return Err(semantic(
                            expr.span,
                            "`break` gives a `loop` its value; write it among a loop body's statements, as `if done { break x; }`",
                        ));
                    };
                    let Some(value) = value else {
                        return Err(semantic(
                            expr.span,
                            "loop with a carried value needs `break value;`, not bare `break;`",
                        ));
                    };
                    let val = self.value(value)?;
                    let val = self.adapt(val, carried);
                    if self.ty(val) != carried {
                        return Err(semantic(
                            value.span,
                            format!(
                                "loop carries {} but `break` gives {}",
                                self.describe(carried),
                                self.describe(self.ty(val))
                            ),
                        ));
                    }
                    let stopped = self.emit(Type::Bool, Op::Const(Value::Bool(true)));
                    let break_val = self.emit(break_pair, Op::Construct(vec![val, stopped]));
                    self.emit_partial_state(break_val, true, ctx)
                }
            }
            _ => {
                if ctx.stmt_loop {
                    return Err(semantic(
                        expr.span,
                        "a statement `loop count { ... }` cannot `return` directly from inside the loop; assign to a `var` and `break;` instead",
                    ));
                }
                let val = if let Some((carried, break_pair)) = ctx.break_ctx {
                    self.result_with_break(expr, carried, break_pair)?
                } else {
                    let val = self.value(expr)?;
                    let val = if ctx.adapt {
                        self.adapt(val, ctx.value_ty)
                    } else {
                        val
                    };
                    let actual = self.ty(val);
                    if actual != ctx.value_ty {
                        return Err(self.exit_type_error(
                            expr.span,
                            ctx.value_ty,
                            actual,
                            ctx.kind,
                        ));
                    }
                    val
                };
                self.emit_partial_state(val, true, ctx)
            }
        };
        self.places.entry(id).or_insert(expr.span);
        Ok(id)
    }

    /// Discovers the value type of a `Guard` when no enclosing target type is
    /// declared (`scatter`, `if`-expression arm, `match` arm, `[each ...]`).
    /// Runs once at the outermost `Guard` in a scratch buffer and rolls back
    /// every temporary id before real lowering begins.
    fn probe_guard_type(&mut self, branch: &Block, after: &Block) -> Result<Type, CompileError> {
        let mark = self.types.len();
        let saved = self.snapshot_vars();
        let mut candidate: Option<(Type, bool)> = None;
        self.buffers.push(Vec::new());
        let probed: Result<(), CompileError> = (|| {
            self.probe_partial_block(branch, &mut candidate)?;
            self.restore_vars(&saved);
            if !matches!(candidate, Some((_, false))) {
                self.probe_partial_block(after, &mut candidate)?;
            }
            Ok(())
        })();
        self.buffers.pop();
        self.restore_vars(&saved);
        self.forget_from(mark);
        probed?;
        Ok(candidate.expect("a guard has at least one value path").0)
    }

    fn probe_partial_block(
        &mut self,
        block: &Block,
        candidate: &mut Option<(Type, bool)>,
    ) -> Result<(), CompileError> {
        if matches!(candidate, Some((_, false))) {
            return Ok(());
        }
        self.scoped(block, |builder, result| {
            builder.probe_partial_expr(result, candidate)?;
            Ok(ValueId(0))
        })
        .map(|_| ())
    }

    fn probe_partial_expr(
        &mut self,
        expr: &Expr,
        candidate: &mut Option<(Type, bool)>,
    ) -> Result<(), CompileError> {
        if matches!(candidate, Some((_, false))) {
            return Ok(());
        }
        match &expr.kind {
            ExprKind::Fall => Ok(()),
            ExprKind::If {
                then, otherwise, ..
            } => {
                self.probe_partial_block(then, candidate)?;
                self.probe_partial_block(otherwise, candidate)
            }
            ExprKind::Guard { branch, after } => {
                self.probe_partial_block(branch, candidate)?;
                self.probe_partial_block(after, candidate)
            }
            ExprKind::Match {
                scrutinee,
                arms,
                otherwise,
            } => {
                let plan = self.prepare_match(scrutinee, arms, otherwise.as_deref(), expr.span)?;
                let saved = self.snapshot_vars();
                for (_, bindings, body) in plan.arms {
                    self.restore_vars(&saved);
                    self.with_match_bindings(plan.scrutinee_id, &bindings, |b| {
                        b.probe_partial_block(body, candidate)?;
                        Ok(ValueId(0))
                    })?;
                }
                self.restore_vars(&saved);
                let (other_bindings, other_body) = plan.otherwise;
                self.with_match_bindings(plan.scrutinee_id, &other_bindings, |b| {
                    b.probe_partial_block(other_body, candidate)?;
                    Ok(ValueId(0))
                })?;
                self.restore_vars(&saved);
                Ok(())
            }
            _ => {
                let id = self.value(expr)?;
                let ty = self.ty(id);
                let written = self.is_written(id);
                if !written || candidate.is_none() {
                    *candidate = Some((ty, written));
                }
                Ok(())
            }
        }
    }

    /// Emits `Op::Construct` for a payloaded enum variant, setting `$tag` to
    /// `tag`, filling `assigned` payload slots, and zero-initializing unused slots.
    fn build_adt_variant(
        &mut self,
        adt: &super::AdtDef,
        tag: i32,
        assigned: &[(u32, ValueId)],
    ) -> ValueId {
        let mut parts = Vec::with_capacity(adt.field_types.len());
        parts.push(self.emit(Type::Int, Op::Const(Value::Int(tag))));
        for (slot, &ty) in adt.field_types.iter().enumerate().skip(1) {
            if let Some((_, val)) = assigned.iter().find(|(s, _)| *s as usize == slot) {
                parts.push(*val);
            } else {
                parts.push(self.zero_value(ty));
            }
        }
        self.emit(Type::Struct(adt.struct_idx), Op::Construct(parts))
    }

    fn lower_variant_tuple(
        &mut self,
        enum_name: &entelechy_language::Spanned<String>,
        variant: &entelechy_language::Spanned<String>,
        args: &[Expr],
        span: Span,
    ) -> Result<ValueId, CompileError> {
        if self.shared.structs.is_enum(&enum_name.value) {
            return Err(semantic(
                span,
                format!(
                    "`{}.{}` carries no payload; write `{}.{}`",
                    enum_name.value, variant.value, enum_name.value, variant.value
                ),
            ));
        }
        let Some(adt) = self.resolve_adt(enum_name)? else {
            return Err(semantic(
                enum_name.span,
                format!("`{}` is not a payloaded enum", enum_name.value),
            ));
        };
        let v = adt
            .variants
            .iter()
            .find(|v| v.name == variant.value)
            .ok_or_else(|| {
                semantic(
                    variant.span,
                    format!(
                        "`{}` has no variant `{}`{}",
                        adt.name,
                        variant.value,
                        entelechy_language::did_you_mean(
                            &variant.value,
                            adt.variants.iter().map(|v| v.name.as_str())
                        )
                    ),
                )
            })?;
        let super::AdtPayload::Tuple(slots) = &v.payload else {
            let hint = match &v.payload {
                super::AdtPayload::Unit => format!("write `{}.{}`", adt.name, v.name),
                super::AdtPayload::Struct(_) => {
                    format!("write `{}.{} {{ ... }}`", adt.name, v.name)
                }
                super::AdtPayload::Tuple(_) => unreachable!(),
            };
            return Err(semantic(
                variant.span,
                format!("`{}.{}` is not a tuple variant; {hint}", adt.name, v.name),
            ));
        };
        if args.len() != slots.len() {
            return Err(semantic(
                span,
                format!(
                    "`{}.{}` takes {} argument(s), found {}",
                    adt.name,
                    v.name,
                    slots.len(),
                    args.len()
                ),
            ));
        }
        let mut assigned = Vec::with_capacity(slots.len());
        for ((slot, expected), arg) in slots.iter().zip(args) {
            let id = self.value(arg)?;
            let id = self.adapt(id, *expected);
            if self.ty(id) != *expected {
                return Err(semantic(
                    arg.span,
                    format!(
                        "`{}.{}` expects {}, found {}",
                        adt.name,
                        v.name,
                        self.describe(*expected),
                        self.describe(self.ty(id))
                    ),
                ));
            }
            self.fix_width(id)?;
            assigned.push((*slot, id));
        }
        Ok(self.build_adt_variant(&adt, v.tag, &assigned))
    }

    fn lower_variant_struct(
        &mut self,
        enum_name: &entelechy_language::Spanned<String>,
        variant: &entelechy_language::Spanned<String>,
        fields: &[(entelechy_language::Spanned<String>, Expr)],
        span: Span,
    ) -> Result<ValueId, CompileError> {
        if self.shared.structs.is_enum(&enum_name.value) {
            return Err(semantic(
                span,
                format!(
                    "`{}.{}` carries no payload; write `{}.{}`",
                    enum_name.value, variant.value, enum_name.value, variant.value
                ),
            ));
        }
        let Some(adt) = self.resolve_adt(enum_name)? else {
            return Err(semantic(
                enum_name.span,
                format!("`{}` is not a payloaded enum", enum_name.value),
            ));
        };
        let v = adt
            .variants
            .iter()
            .find(|v| v.name == variant.value)
            .ok_or_else(|| {
                semantic(
                    variant.span,
                    format!(
                        "`{}` has no variant `{}`{}",
                        adt.name,
                        variant.value,
                        entelechy_language::did_you_mean(
                            &variant.value,
                            adt.variants.iter().map(|v| v.name.as_str())
                        )
                    ),
                )
            })?;
        let super::AdtPayload::Struct(fspecs) = &v.payload else {
            let hint = match &v.payload {
                super::AdtPayload::Unit => format!("write `{}.{}`", adt.name, v.name),
                super::AdtPayload::Tuple(_) => format!("write `{}.{}(...)`", adt.name, v.name),
                super::AdtPayload::Struct(_) => unreachable!(),
            };
            return Err(semantic(
                variant.span,
                format!("`{}.{}` is not a struct variant; {hint}", adt.name, v.name),
            ));
        };
        let mut given: Vec<Option<ValueId>> = vec![None; fspecs.len()];
        for (fname, fexpr) in fields {
            let pos = fspecs
                .iter()
                .position(|(declared, _, _)| declared == &fname.value)
                .ok_or_else(|| {
                    semantic(
                        fname.span,
                        format!(
                            "`{}.{}` has no field `{}`{}",
                            adt.name,
                            v.name,
                            fname.value,
                            entelechy_language::did_you_mean(
                                &fname.value,
                                fspecs.iter().map(|(n, _, _)| n.as_str())
                            )
                        ),
                    )
                })?;
            if given[pos].is_some() {
                return Err(semantic(
                    fname.span,
                    format!("field `{}` is set twice", fname.value),
                ));
            }
            let expected = fspecs[pos].2;
            let id = self.value(fexpr)?;
            let id = self.adapt(id, expected);
            if self.ty(id) != expected {
                return Err(semantic(
                    fexpr.span,
                    format!(
                        "`{}.{}.{}` expects {}, found {}",
                        adt.name,
                        v.name,
                        fname.value,
                        self.describe(expected),
                        self.describe(self.ty(id))
                    ),
                ));
            }
            self.fix_width(id)?;
            given[pos] = Some(id);
        }
        let mut assigned = Vec::with_capacity(fspecs.len());
        for ((declared, slot, _), val) in fspecs.iter().zip(given) {
            let Some(id) = val else {
                return Err(semantic(
                    span,
                    format!("`{}.{}` needs field `{declared}`", adt.name, v.name),
                ));
            };
            assigned.push((*slot, id));
        }
        Ok(self.build_adt_variant(&adt, v.tag, &assigned))
    }

    /// Evaluates `scrutinee`, checks exhaustiveness and pattern bindings across
    /// both `Int`/unit-enum and payloaded-enum `match` expressions, and returns
    /// the tag value id plus per-arm payload extraction plans.
    pub(super) fn prepare_match<'m>(
        &mut self,
        scrutinee: &Expr,
        arms: &'m [MatchArm],
        otherwise: Option<&'m Block>,
        span: Span,
    ) -> Result<MatchPlan<'m>, CompileError> {
        let scrutinee_id = self.value(scrutinee)?;
        let scrutinee_ty = self.ty(scrutinee_id);
        if scrutinee_ty == Type::Int {
            for arm in arms {
                if !matches!(arm.bindings, entelechy_language::VariantBindings::Unit) {
                    return Err(semantic(
                        span,
                        "cannot destructure payload bindings on an `Int` or unit-only enum",
                    ));
                }
            }
            let (arms, otherwise) = self.arms(arms, otherwise, span)?;
            return Ok(MatchPlan {
                tag_id: scrutinee_id,
                scrutinee_id,
                arms: arms
                    .into_iter()
                    .map(|(vals, body)| (vals, Vec::new(), body))
                    .collect(),
                otherwise: (Vec::new(), otherwise),
            });
        }
        let Type::Struct(struct_idx) = scrutinee_ty else {
            return Err(semantic(
                scrutinee.span,
                format!(
                    "`match` takes an Int or an enum, found {}",
                    self.describe(scrutinee_ty)
                ),
            ));
        };
        let Some(adt) = self.shared.structs.adt_by_struct(struct_idx) else {
            return Err(semantic(
                scrutinee.span,
                format!(
                    "`match` takes an Int or an enum, found {}",
                    self.describe(scrutinee_ty)
                ),
            ));
        };
        let tag_id = self.emit(Type::Int, Op::Extract(scrutinee_id, 0));
        let mut seen = std::collections::BTreeSet::new();
        let mut resolved: Vec<MatchArmPlan<'m>> = Vec::with_capacity(arms.len());
        for arm in arms {
            if let Some(val) = arm.values.first() {
                return Err(semantic(
                    val.span,
                    format!(
                        "`match` on `{}` takes `{}.Variant` patterns, not integer `{}`",
                        adt.name, adt.name, val.value
                    ),
                ));
            }
            let mut tags = Vec::with_capacity(arm.variants.len());
            let mut bindings = Vec::new();
            for (enum_name, variant_name) in &arm.variants {
                let arm_matches = if enum_name.value == adt.name {
                    true
                } else if let Some(base) = adt.name.split('<').next()
                    && !enum_name.value.contains('<')
                    && enum_name.value == base
                {
                    true
                } else if let Ok(Type::Struct(arm_idx)) = self.resolve_type(enum_name) {
                    arm_idx == struct_idx
                } else {
                    false
                };
                if !arm_matches {
                    return Err(semantic(
                        enum_name.span,
                        format!(
                            "scrutinee has type `{}`, but arm matches `{}.{}`",
                            adt.name, enum_name.value, variant_name.value
                        ),
                    ));
                }
                let v = adt
                    .variants
                    .iter()
                    .find(|v| v.name == variant_name.value)
                    .ok_or_else(|| {
                        semantic(
                            variant_name.span,
                            format!(
                                "`{}` has no variant `{}`{}",
                                adt.name,
                                variant_name.value,
                                entelechy_language::did_you_mean(
                                    &variant_name.value,
                                    adt.variants.iter().map(|v| v.name.as_str())
                                )
                            ),
                        )
                    })?;
                if !seen.insert(v.tag) {
                    return Err(semantic(
                        variant_name.span,
                        format!("`match` already has an arm for `{}.{}`", adt.name, v.name),
                    ));
                }
                tags.push(v.tag);
                match (&arm.bindings, &v.payload) {
                    (entelechy_language::VariantBindings::Unit, super::AdtPayload::Unit) => {}
                    (
                        entelechy_language::VariantBindings::Unit,
                        super::AdtPayload::Tuple(slots),
                    ) => {
                        return Err(semantic(
                            variant_name.span,
                            format!(
                                "`{}.{}` carries {} value(s); bind or ignore them, e.g. `{}.{}({})`",
                                adt.name,
                                v.name,
                                slots.len(),
                                adt.name,
                                v.name,
                                vec!["_"; slots.len()].join(", ")
                            ),
                        ));
                    }
                    (entelechy_language::VariantBindings::Unit, super::AdtPayload::Struct(_)) => {
                        return Err(semantic(
                            variant_name.span,
                            format!(
                                "`{}.{}` is a struct variant; match its fields with `{}.{} {{ ... }}`",
                                adt.name, v.name, adt.name, v.name
                            ),
                        ));
                    }
                    (
                        entelechy_language::VariantBindings::Tuple(names),
                        super::AdtPayload::Tuple(slots),
                    ) => {
                        if names.len() != slots.len() {
                            return Err(semantic(
                                variant_name.span,
                                format!(
                                    "`{}.{}` carries {} value(s), but pattern binds {}",
                                    adt.name,
                                    v.name,
                                    slots.len(),
                                    names.len()
                                ),
                            ));
                        }
                        let mut bound_names = std::collections::BTreeSet::new();
                        for (bname, &(slot, ty)) in names.iter().zip(slots) {
                            if bname.value == "_" {
                                continue;
                            }
                            if !bound_names.insert(bname.value.as_str()) {
                                return Err(semantic(
                                    bname.span,
                                    format!("binding `{}` is named twice in pattern", bname.value),
                                ));
                            }
                            bindings.push((bname.clone(), slot, ty));
                        }
                    }
                    (entelechy_language::VariantBindings::Tuple(_), _) => {
                        return Err(semantic(
                            variant_name.span,
                            format!("`{}.{}` is not a tuple variant", adt.name, v.name),
                        ));
                    }
                    (
                        entelechy_language::VariantBindings::Struct(field_binds),
                        super::AdtPayload::Struct(fspecs),
                    ) => {
                        let mut seen_fields = std::collections::BTreeSet::new();
                        let mut bound_names = std::collections::BTreeSet::new();
                        for (fname, bname) in field_binds {
                            if !seen_fields.insert(fname.value.as_str()) {
                                return Err(semantic(
                                    fname.span,
                                    format!("field `{}` is matched twice", fname.value),
                                ));
                            }
                            let (_, slot, ty) = fspecs
                                .iter()
                                .find(|(declared, _, _)| declared == &fname.value)
                                .ok_or_else(|| {
                                    semantic(
                                        fname.span,
                                        format!(
                                            "`{}.{}` has no field `{}`{}",
                                            adt.name,
                                            v.name,
                                            fname.value,
                                            entelechy_language::did_you_mean(
                                                &fname.value,
                                                fspecs.iter().map(|(n, _, _)| n.as_str())
                                            )
                                        ),
                                    )
                                })?;
                            if bname.value == "_" {
                                continue;
                            }
                            if !bound_names.insert(bname.value.as_str()) {
                                return Err(semantic(
                                    bname.span,
                                    format!("binding `{}` is named twice in pattern", bname.value),
                                ));
                            }
                            bindings.push((bname.clone(), *slot, *ty));
                        }
                    }
                    (entelechy_language::VariantBindings::Struct(_), _) => {
                        return Err(semantic(
                            variant_name.span,
                            format!("`{}.{}` is not a struct variant", adt.name, v.name),
                        ));
                    }
                }
            }
            resolved.push((tags, bindings, &arm.body));
        }
        if let Some(otherwise) = otherwise {
            return Ok(MatchPlan {
                tag_id,
                scrutinee_id,
                arms: resolved,
                otherwise: (Vec::new(), otherwise),
            });
        }
        let missing: Vec<String> = adt
            .variants
            .iter()
            .filter(|v| !seen.contains(&v.tag))
            .map(|v| format!("`{}.{}`", adt.name, v.name))
            .collect();
        if !missing.is_empty() {
            return Err(semantic(
                span,
                format!(
                    "this `match` leaves out {}; name every variant, or end with `_ => ...`",
                    missing.join(", ")
                ),
            ));
        }
        let (_, last_bindings, last_body) = resolved.pop().expect("a `match` has an arm");
        Ok(MatchPlan {
            tag_id,
            scrutinee_id,
            arms: resolved,
            otherwise: (last_bindings, last_body),
        })
    }

    /// Lowers one `match` arm inside its own IR block with extracted payload
    /// pattern bindings in scope.
    pub(super) fn with_match_bindings<F>(
        &mut self,
        scrutinee_id: ValueId,
        bindings: &[(entelechy_language::Spanned<String>, u32, Type)],
        body: F,
    ) -> Result<IrBlock, CompileError>
    where
        F: FnOnce(&mut Self) -> Result<ValueId, CompileError>,
    {
        self.buffers.push(Vec::new());
        let start = self.locals.len();
        self.scopes.push(start);
        self.bound.push(std::collections::BTreeSet::new());
        let res = {
            for (bname, slot, ty) in bindings {
                let extracted = self.emit(*ty, Op::Extract(scrutinee_id, *slot));
                self.bindings.push((extracted, bname.value.clone()));
                self.bound
                    .last_mut()
                    .expect("scope open")
                    .insert(bname.value.clone());
                self.locals
                    .push((bname.value.clone(), Local::Value(extracted)));
            }
            body(self)
        };
        self.scopes.pop();
        self.bound.pop();
        self.locals.truncate(start);
        let ir_body = self.buffers.pop().expect("the nested buffer is open");
        Ok(IrBlock {
            body: ir_body,
            result: res?,
        })
    }

    /// A `match`'s arms, each with the values it takes, and the block a
    /// value no arm takes runs: the `_` arm, or, where the arms name every
    /// variant of one enum, the last arm, which takes the values that are
    /// no variant too. A value taken twice, and a variant left out, are
    /// refused.
    #[allow(clippy::type_complexity)]
    pub(super) fn arms<'m>(
        &self,
        arms: &'m [entelechy_language::MatchArm],
        otherwise: Option<&'m Block>,
        span: Span,
    ) -> Result<(Vec<(Vec<i32>, &'m Block)>, &'m Block), CompileError> {
        let mut seen = std::collections::BTreeSet::new();
        // The enum the arms name.
        let mut named: Option<&str> = None;
        let mut resolved = Vec::with_capacity(arms.len());
        for arm in arms {
            let mut values: Vec<(i32, Span, String)> = arm
                .values
                .iter()
                .map(|value| (value.value, value.span, value.value.to_string()))
                .collect();
            for (name, variant) in &arm.variants {
                if let Some(first) = named
                    && first != name.value
                {
                    return Err(semantic(
                        name.span,
                        format!(
                            "a `match` names the variants of one enum, and these are of `{first}` and `{}`",
                            name.value
                        ),
                    ));
                }
                named = Some(&name.value);
                let value = super::variant_of(
                    self.shared.structs,
                    &name.value,
                    &variant.value,
                    variant.span,
                )?;
                values.push((
                    value,
                    variant.span,
                    format!("{}.{}", name.value, variant.value),
                ));
            }
            for (value, span, written) in &values {
                if !seen.insert(*value) {
                    return Err(semantic(
                        *span,
                        format!("`match` already has an arm for {written}"),
                    ));
                }
            }
            resolved.push((
                values.into_iter().map(|(value, ..)| value).collect(),
                &arm.body,
            ));
        }
        if let Some(otherwise) = otherwise {
            return Ok((resolved, otherwise));
        }
        let name = named.expect("the parser keeps a `_` arm where no arm names a variant");
        let variants = self
            .shared
            .structs
            .variants(name)
            .expect("its variants were found above");
        let missing: Vec<String> = variants
            .iter()
            .filter(|(_, number)| !seen.contains(number))
            .map(|(variant, _)| format!("`{name}.{variant}`"))
            .collect();
        if !missing.is_empty() {
            return Err(semantic(
                span,
                format!(
                    "this `match` leaves out {}; name every variant, or end with `_ => ...`",
                    missing.join(", ")
                ),
            ));
        }
        let (_, last) = resolved.pop().expect("a `match` has an arm");
        Ok((resolved, last))
    }

    /// A constant truth-value block: the settled arm of `&&` or `||`.
    pub(super) fn constant_block(&mut self, value: bool) -> IrBlock {
        self.buffers.push(Vec::new());
        let result = self.emit(Type::Bool, Op::Const(entelechy_ir::Value::Bool(value)));
        let body = self.buffers.pop().expect("the nested buffer is open");
        IrBlock { body, result }
    }

    /// A float constant.
    pub(super) fn constant(&mut self, value: f32) -> ValueId {
        self.emit(Type::Float, Op::Const(entelechy_ir::Value::Float(value)))
    }

    /// A constant of a float kind: a `Float`, or a `Double` exact.
    pub(super) fn number(&mut self, kind: Type, value: f64) -> ValueId {
        match kind {
            Type::Double => self.emit(Type::Double, Op::Const(entelechy_ir::Value::Double(value))),
            _ => self.constant(value as f32),
        }
    }

    pub(super) fn unary(
        &mut self,
        op: UnaryOp,
        symbol: &str,
        inner: &Expr,
        span: Span,
    ) -> Result<ValueId, CompileError> {
        let inner = self.value(inner)?;
        // A negated written number stays written: `-0.1` beside a
        // `Double` is the double nearest minus a tenth.
        if op == UnaryOp::Neg
            && let Some(negated) = self.negate_written(inner)
        {
            self.mark_large(negated, span);
            return Ok(negated);
        }
        let ty = self.ty(inner);
        let result = op
            .result_type(ty)
            .ok_or_else(|| semantic(span, format!("cannot apply `{symbol}` to {ty}")))?;
        Ok(self.emit(result, Op::Unary(op, inner)))
    }

    #[inline(never)]
    fn lower_binary(
        &mut self,
        op: entelechy_language::BinaryOp,
        left: &Expr,
        right: &Expr,
        span: Span,
    ) -> Result<ValueId, CompileError> {
        let op = match op {
            entelechy_language::BinaryOp::Add => BinaryOp::Add,
            entelechy_language::BinaryOp::Sub => BinaryOp::Sub,
            entelechy_language::BinaryOp::Mul => BinaryOp::Mul,
            entelechy_language::BinaryOp::Div => BinaryOp::Div,
            entelechy_language::BinaryOp::Rem => BinaryOp::Rem,
            entelechy_language::BinaryOp::Less => BinaryOp::Less,
            entelechy_language::BinaryOp::LessEqual => BinaryOp::LessEqual,
            entelechy_language::BinaryOp::Greater => BinaryOp::Greater,
            entelechy_language::BinaryOp::GreaterEqual => BinaryOp::GreaterEqual,
            entelechy_language::BinaryOp::Equal => BinaryOp::Equal,
            entelechy_language::BinaryOp::NotEqual => BinaryOp::NotEqual,
            entelechy_language::BinaryOp::And => BinaryOp::And,
            entelechy_language::BinaryOp::Or => BinaryOp::Or,
            entelechy_language::BinaryOp::BitAnd => BinaryOp::BitAnd,
            entelechy_language::BinaryOp::BitOr => BinaryOp::BitOr,
            entelechy_language::BinaryOp::BitXor => BinaryOp::BitXor,
            entelechy_language::BinaryOp::Shl => BinaryOp::Shl,
            entelechy_language::BinaryOp::Shr => BinaryOp::Shr,
            entelechy_language::BinaryOp::Ushr => BinaryOp::Ushr,
        };
        let left = self.value(left)?;
        let right = self.value(right)?;
        // Written numbers meet as their exact values.
        if let Some(folded) = self.fold_written(op, left, right) {
            self.mark_large(folded, span);
            return Ok(folded);
        }
        // What was written, for a refusal to name.
        let written = (self.ty(left), self.ty(right));
        let mut pair = [left, right];
        self.adapt_all(&mut pair);
        let [left, right] = pair;
        // A product of matrices is its formula.
        if op == BinaryOp::Mul
            && let Some(product) = self.matrix_product(left, right)
        {
            return Ok(product);
        }
        let Some(ty) = op.result_type(self.ty(left), self.ty(right)) else {
            return Err(self.binary_type_error(op, left, right, written, span));
        };
        Ok(self.emit(ty, Op::Binary(op, left, right)))
    }

    #[cold]
    #[inline(never)]
    fn binary_type_error(
        &self,
        op: BinaryOp,
        left: ValueId,
        right: ValueId,
        written: (Type, Type),
        span: Span,
    ) -> CompileError {
        let (a, b) = written;
        // Two widths of one kind meet through a conversion.
        let widths = [a.scalar(), b.scalar()];
        let hint = self.truncated_hint(&[left, right]);
        // Two kinds of number meet through a conversion:
        // each that makes the operation hold is named, a
        // scalar beside a vector converting alone.
        let convert = |ty: Option<Type>| match ty {
            Some(Type::Float) => Some("float"),
            Some(Type::Int) => Some("int"),
            Some(Type::Double) => Some("double"),
            Some(Type::Long) => Some("long"),
            _ => None,
        };
        let vector = |ty: Type| ty.scalar() != Some(ty);
        let called = |ty: Type| match convert(Some(ty)) {
            Some(name) => name.to_owned(),
            None => ty.to_string(),
        };
        // `from` converted to `kind`, where `op` then holds.
        let joins = |from: Type, other: Type, kind: Type, first: bool| {
            let to = from.with_scalar(kind)?;
            let (x, y) = if first { (to, other) } else { (other, to) };
            op.result_type(x, y)?;
            Some(format!(
                "`{}(..)` the {}",
                convert(Some(kind))?,
                called(from)
            ))
        };
        let hint = match (widths[0], widths[1]) {
            _ if !hint.is_empty() => hint.to_owned(),
            (Some(x), Some(y))
                if x != y && convert(Some(x)).is_some() && convert(Some(y)).is_some() =>
            {
                let mut ways = Vec::new();
                if !vector(b) || vector(a) {
                    ways.extend(joins(b, a, x, false));
                }
                if !vector(a) || vector(b) {
                    ways.extend(joins(a, b, y, true));
                }
                match ways.as_slice() {
                    [] => String::new(),
                    [one] => format!("; convert: {one}"),
                    [one, other, ..] => {
                        format!("; they meet through a conversion: {one}, or {other}")
                    }
                }
            }
            _ => String::new(),
        };
        semantic(
            span,
            format!("cannot apply `{}` to {a} and {b}{hint}", op.symbol()),
        )
    }
}

/// Whether a block's result, or an arm of the `if`s and `match`es it
/// ends in, may `break`. A nested `loop` holds its own breaks.
fn breaks(block: &Block) -> bool {
    fn of(expr: &Expr) -> bool {
        match &expr.kind {
            ExprKind::Break(_) => true,
            ExprKind::If {
                then, otherwise, ..
            } => breaks(then) || breaks(otherwise),
            ExprKind::Match {
                arms, otherwise, ..
            } => {
                arms.iter().any(|arm| breaks(&arm.body)) || otherwise.as_deref().is_some_and(breaks)
            }
            ExprKind::Guard { branch, after } => breaks(branch) || breaks(after),
            _ => false,
        }
    }
    of(&block.result)
}

/// The values a block holds with its `each` builders written out.
fn written_out(body: &[entelechy_ir::Instruction]) -> u64 {
    body.iter().fold(0u64, |sum, instruction| {
        let nested = match &instruction.op {
            Op::Each { count, body } => u64::from(*count).saturating_mul(written_out(&body.body)),
            op => op.blocks().iter().fold(0u64, |sum, block| {
                sum.saturating_add(written_out(&block.body))
            }),
        };
        sum.saturating_add(1).saturating_add(nested)
    })
}
