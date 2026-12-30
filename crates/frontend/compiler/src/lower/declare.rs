//! A Kernel's declarations, checked into its manifest: structs, aliases,
//! ports and layouts, parameters and defaults, the execution mode; and
//! the names reserved from functions.

use std::str::FromStr;

use entelechy_ir::{
    Capability, Combine, Field, KernelId, Manifest, Mode, Param, Port, PortType, Shape, StructDef,
    Type, Value, schema_of,
};
use entelechy_language::{Expr, ExprKind, Kernel, Span, Spanned};

use crate::CompileError;

use super::{Structs, describe, resolve_type, semantic};

/// The Kernel's declared types: its unit-only enums, then its structs and
/// payloaded enums in dependency order so structs and enums may reference
/// one another freely while rejecting cycles.
pub(super) fn structs(kernel: &Kernel) -> Result<Structs, CompileError> {
    let structs = Structs::default();
    for decl in &kernel.types {
        if let Some(variants) = decl.variants() {
            let name = &decl.name.value;
            if !decl.generics.is_empty() {
                return Err(semantic(
                    decl.name.span,
                    format!(
                        "unit-only enum `{name}` cannot take generic parameters; add a payload variant"
                    ),
                )
                .in_declaration(name));
            }
            if name == "Image" || Type::from_str(name).is_ok() {
                return Err(
                    semantic(decl.name.span, format!("`{name}` is already a type name"))
                        .in_declaration(name),
                );
            }
            if structs.is_enum(name) {
                return Err(
                    semantic(decl.name.span, format!("type `{name}` is defined twice"))
                        .in_declaration(name),
                );
            }
            structs.declare_enum(
                name.clone(),
                variants
                    .into_iter()
                    .map(|(variant, number)| (variant.to_owned(), number))
                    .collect(),
            );
        } else if !decl.generics.is_empty() {
            let name = &decl.name.value;
            if name == "Image" || Type::from_str(name).is_ok() {
                return Err(
                    semantic(decl.name.span, format!("`{name}` is already a type name"))
                        .in_declaration(name),
                );
            }
            if structs.has_generic_type(name) || structs.is_enum(name) {
                return Err(
                    semantic(decl.name.span, format!("type `{name}` is defined twice"))
                        .in_declaration(name),
                );
            }
            if decl.payload_enum.is_some() {
                structs.declare_generic_adt(decl.clone());
            } else {
                structs.declare_generic_alias(decl.clone());
            }
        }
    }
    let mut concrete_structs = Vec::new();
    for decl in &kernel.structs {
        if !decl.generics.is_empty() {
            let name = &decl.name.value;
            if name == "Image" || Type::from_str(name).is_ok() {
                return Err(
                    semantic(decl.name.span, format!("`{name}` is a builtin type name"))
                        .in_declaration(name),
                );
            }
            if structs.has_generic_type(name) || structs.is_enum(name) {
                return Err(
                    semantic(decl.name.span, format!("struct `{name}` is defined twice"))
                        .in_declaration(name),
                );
            }
            structs.declare_generic_struct(decl.clone());
        } else {
            concrete_structs.push(decl.clone());
        }
    }
    let payload_enums: Vec<&entelechy_language::TypeAlias> = kernel
        .types
        .iter()
        .filter(|decl| decl.payload_enum.is_some() && decl.generics.is_empty())
        .collect();
    if payload_enums.is_empty() {
        return struct_table_in(structs, &concrete_structs);
    }
    nominal_table_in(structs, &concrete_structs, &payload_enums)
}

/// The struct table the declarations make, in order.
pub(super) fn struct_table(
    decls: &[entelechy_language::StructDecl],
) -> Result<Structs, CompileError> {
    struct_table_in(Structs::default(), decls)
}

/// `structs` with the declared structs appended, each after the structs
/// its fields name: in the order written where that order already holds,
/// so a struct may name one declared after it.
fn struct_table_in(
    structs: Structs,
    decls: &[entelechy_language::StructDecl],
) -> Result<Structs, CompileError> {
    for decl in dependency_order(decls)? {
        struct_entry(&structs, decl).map_err(|error| error.in_declaration(&decl.name.value))?;
    }
    Ok(structs)
}

enum NominalDecl<'a> {
    Struct(&'a entelechy_language::StructDecl),
    Adt(&'a entelechy_language::TypeAlias),
}

impl<'a> NominalDecl<'a> {
    fn name(&self) -> &'a str {
        match self {
            Self::Struct(d) => &d.name.value,
            Self::Adt(d) => &d.name.value,
        }
    }

    fn span(&self) -> Span {
        match self {
            Self::Struct(d) => d.name.span,
            Self::Adt(d) => d.name.span,
        }
    }

    fn field_type_strings(&self) -> Vec<&'a str> {
        match self {
            Self::Struct(d) => d.fields.iter().map(|(_, ty)| ty.value.as_str()).collect(),
            Self::Adt(d) => {
                let mut out = Vec::new();
                if let Some(variants) = &d.payload_enum {
                    for v in variants {
                        match &v.payload {
                            entelechy_language::EnumPayload::Unit => {}
                            entelechy_language::EnumPayload::Tuple(tys) => {
                                out.extend(tys.iter().map(|t| t.value.as_str()));
                            }
                            entelechy_language::EnumPayload::Struct(fields) => {
                                out.extend(fields.iter().map(|(_, t)| t.value.as_str()));
                            }
                        }
                    }
                }
                out
            }
        }
    }
}

/// Lowers structs and payloaded enums together in topological dependency order,
/// rejecting direct or indirect recursive cycles.
fn nominal_table_in(
    structs: Structs,
    struct_decls: &[entelechy_language::StructDecl],
    adt_decls: &[&entelechy_language::TypeAlias],
) -> Result<Structs, CompileError> {
    let items: Vec<NominalDecl<'_>> = adt_decls
        .iter()
        .copied()
        .map(NominalDecl::Adt)
        .chain(struct_decls.iter().map(NominalDecl::Struct))
        .collect();
    let mut state = vec![0u8; items.len()];
    let mut order: Vec<usize> = Vec::with_capacity(items.len());
    fn deps(items: &[NominalDecl<'_>], item: &NominalDecl<'_>) -> Vec<usize> {
        let mut out = Vec::new();
        for ty_str in item.field_type_strings() {
            for word in ty_str
                .split(|c: char| !(c.is_alphanumeric() || c == '_'))
                .filter(|w| !w.is_empty() && *w != item.name())
            {
                if let Some(i) = items.iter().position(|d| d.name() == word)
                    && !out.contains(&i)
                {
                    out.push(i);
                }
            }
        }
        out
    }
    fn visit(
        items: &[NominalDecl<'_>],
        i: usize,
        state: &mut [u8],
        order: &mut Vec<usize>,
        walk: &mut Vec<usize>,
    ) -> Result<(), CompileError> {
        match state[i] {
            2 => return Ok(()),
            1 => {
                let at = walk.iter().position(|&w| w == i).unwrap_or(0);
                let names: Vec<String> = walk[at..]
                    .iter()
                    .map(|&w| format!("`{}`", items[w].name()))
                    .collect();
                return Err(semantic(
                    items[i].span(),
                    format!("types {} contain one another", names.join(" and ")),
                )
                .in_declaration(items[i].name()));
            }
            _ => {}
        }
        state[i] = 1;
        walk.push(i);
        for j in deps(items, &items[i]) {
            visit(items, j, state, order, walk)?;
        }
        walk.pop();
        state[i] = 2;
        order.push(i);
        Ok(())
    }
    for i in 0..items.len() {
        visit(&items, i, &mut state, &mut order, &mut Vec::new())?;
    }
    for idx in order {
        match items[idx] {
            NominalDecl::Struct(decl) => {
                struct_entry(&structs, decl)
                    .map_err(|error| error.in_declaration(&decl.name.value))?;
            }
            NominalDecl::Adt(decl) => {
                adt_entry(&structs, decl)
                    .map_err(|error| error.in_declaration(&decl.name.value))?;
            }
        }
    }
    Ok(structs)
}

/// Lowers one payloaded enum into a compact flat `StructDef` `{ $tag: Int, ... }`
/// reusing payload slots of identical IR `Type` across distinct variants.
pub(super) fn adt_entry(
    structs: &Structs,
    decl: &entelechy_language::TypeAlias,
) -> Result<(), CompileError> {
    let name = &decl.name.value;
    if name == "Image" || Type::from_str(name).is_ok() {
        return Err(semantic(
            decl.name.span,
            format!("`{name}` is already a type name"),
        ));
    }
    if structs.is_enum(name) || structs.adt(name).is_some() || structs.find(name).is_some() {
        return Err(semantic(
            decl.name.span,
            format!("type `{name}` is defined twice"),
        ));
    }
    let variants_ast = decl.payload_enum.as_ref().expect("payloaded enum");
    let mut fields: Vec<Field> = vec![Field {
        name: "$tag".into(),
        ty: Type::Int,
    }];
    let mut field_types: Vec<Type> = vec![Type::Int];
    fn alloc_slot(
        ty: Type,
        field_types: &mut Vec<Type>,
        fields: &mut Vec<Field>,
        used: &mut Vec<bool>,
    ) -> u32 {
        for slot in 1..field_types.len() {
            if !used[slot] && field_types[slot] == ty {
                used[slot] = true;
                return slot as u32;
            }
        }
        let slot = field_types.len();
        fields.push(Field {
            name: format!("$p{}", slot - 1),
            ty,
        });
        field_types.push(ty);
        used.push(true);
        slot as u32
    }
    let mut variants = Vec::with_capacity(variants_ast.len());
    for v in variants_ast {
        let mut used = vec![false; field_types.len()];
        used[0] = true;
        let payload = match &v.payload {
            entelechy_language::EnumPayload::Unit => super::AdtPayload::Unit,
            entelechy_language::EnumPayload::Tuple(tys) => {
                let mut slots = Vec::with_capacity(tys.len());
                for ty_name in tys {
                    if ty_name.value == *name {
                        return Err(semantic(
                            ty_name.span,
                            format!("enum `{name}` cannot contain itself"),
                        ));
                    }
                    let ty = resolve_type(ty_name, structs)?;
                    let slot = alloc_slot(ty, &mut field_types, &mut fields, &mut used);
                    slots.push((slot, ty));
                }
                super::AdtPayload::Tuple(slots)
            }
            entelechy_language::EnumPayload::Struct(vfields) => {
                let mut slots = Vec::with_capacity(vfields.len());
                for (fname, ty_name) in vfields {
                    if ty_name.value == *name {
                        return Err(semantic(
                            ty_name.span,
                            format!("enum `{name}` cannot contain itself"),
                        ));
                    }
                    let ty = resolve_type(ty_name, structs)?;
                    let slot = alloc_slot(ty, &mut field_types, &mut fields, &mut used);
                    slots.push((fname.value.clone(), slot, ty));
                }
                super::AdtPayload::Struct(slots)
            }
        };
        variants.push(super::AdtVariant {
            name: v.name.value.clone(),
            tag: v.tag,
            payload,
        });
    }
    let def = StructDef::record(name.clone(), fields);
    super::fits(&structs.borrow(), &def, decl.name.span)?;
    let struct_idx = {
        let mut table = structs.borrow_mut();
        table.push(def);
        (table.len() - 1) as u32
    };
    structs.declare_adt(super::AdtDef {
        name: name.clone(),
        struct_idx,
        field_types,
        variants,
    });
    Ok(())
}

/// The declarations a type written `ty` names, and those their fields
/// name in turn, in the order declared.
fn reached_by(
    decls: &[entelechy_language::StructDecl],
    ty: &str,
) -> Vec<entelechy_language::StructDecl> {
    let words = |ty: &str| -> Vec<String> {
        ty.split(|c: char| !(c.is_alphanumeric() || c == '_'))
            .filter(|word| !word.is_empty())
            .map(str::to_owned)
            .collect()
    };
    let mut reached = vec![false; decls.len()];
    let mut named = words(ty);
    while let Some(word) = named.pop() {
        for (i, decl) in decls.iter().enumerate() {
            if !reached[i] && decl.name.value == word {
                reached[i] = true;
                for (_, field) in &decl.fields {
                    named.extend(words(&field.value));
                }
            }
        }
    }
    decls
        .iter()
        .zip(reached)
        .filter(|(_, r)| *r)
        .map(|(d, _)| d.clone())
        .collect()
}

/// The declarations, each after those its fields name (a depth-first walk
/// in the order written); two that contain each other are refused.
fn dependency_order(
    decls: &[entelechy_language::StructDecl],
) -> Result<Vec<&entelechy_language::StructDecl>, CompileError> {
    // 0 unvisited, 1 on the walk, 2 placed.
    let mut state = vec![0u8; decls.len()];
    let mut order = Vec::with_capacity(decls.len());
    fn named(
        decls: &[entelechy_language::StructDecl],
        decl: &entelechy_language::StructDecl,
    ) -> Vec<usize> {
        let mut out = Vec::new();
        for (_, ty) in &decl.fields {
            for word in ty
                .value
                .split(|c: char| !(c.is_alphanumeric() || c == '_'))
                .filter(|word| !word.is_empty() && *word != decl.name.value)
            {
                if let Some(i) = decls.iter().position(|d| d.name.value == word)
                    && !out.contains(&i)
                {
                    out.push(i);
                }
            }
        }
        out
    }
    fn visit<'d>(
        decls: &'d [entelechy_language::StructDecl],
        i: usize,
        state: &mut [u8],
        order: &mut Vec<&'d entelechy_language::StructDecl>,
        walk: &mut Vec<usize>,
    ) -> Result<(), CompileError> {
        match state[i] {
            2 => return Ok(()),
            1 => {
                let at = walk.iter().position(|&w| w == i).unwrap_or(0);
                let names: Vec<String> = walk[at..]
                    .iter()
                    .map(|&w| format!("`{}`", decls[w].name.value))
                    .collect();
                return Err(semantic(
                    decls[i].name.span,
                    format!("structs {} contain one another", names.join(" and ")),
                )
                .in_declaration(&decls[i].name.value));
            }
            _ => {}
        }
        state[i] = 1;
        walk.push(i);
        for j in named(decls, &decls[i]) {
            visit(decls, j, state, order, walk)?;
        }
        walk.pop();
        state[i] = 2;
        order.push(&decls[i]);
        Ok(())
    }
    for i in 0..decls.len() {
        visit(decls, i, &mut state, &mut order, &mut Vec::new())?;
    }
    Ok(order)
}

/// One struct appended to `structs`.
pub(super) fn struct_entry(
    structs: &Structs,
    decl: &entelechy_language::StructDecl,
) -> Result<(), CompileError> {
    if structs.is_enum(&decl.name.value) || structs.adt(&decl.name.value).is_some() {
        return Err(semantic(
            decl.name.span,
            format!("`{}` is already an enum", decl.name.value),
        ));
    }
    if structs.find(&decl.name.value).is_some() {
        return Err(semantic(
            decl.name.span,
            format!("struct `{}` is defined twice", decl.name.value),
        ));
    }
    if Type::from_str(&decl.name.value).is_ok() {
        return Err(semantic(
            decl.name.span,
            format!("`{}` is a builtin type name", decl.name.value),
        ));
    }
    let mut fields: Vec<Field> = Vec::new();
    for (name, ty_name) in &decl.fields {
        if fields.iter().any(|field| field.name == name.value) {
            return Err(semantic(
                name.span,
                format!("field `{}` is declared twice", name.value),
            ));
        }
        if ty_name.value == decl.name.value {
            return Err(semantic(ty_name.span, "a struct cannot contain itself"));
        }
        let ty = resolve_type(ty_name, structs)?;
        fields.push(Field {
            name: name.value.clone(),
            ty,
        });
    }
    let def = StructDef::record(decl.name.value.clone(), fields);
    super::fits(&structs.borrow(), &def, decl.name.span)?;
    structs.borrow_mut().push(def);
    Ok(())
}

/// Evaluates an untyped literal: integers stay `Int`; a struct literal
/// is refused, with no struct declared.
pub(crate) fn literal(expr: &Expr) -> Result<Value, CompileError> {
    literal_in(expr, &|_| None)
}

/// Evaluates an untyped literal of any Kernel value: numbers (`Int`, or
/// `Long` when too big; suffixes `d` and `l` say `Double` and `Long`),
/// booleans, vector and matrix constructors and their `d`/`l` kin,
/// `[a, b]`, `[v; N]`, and `Name { field: .. }` with fields in the order
/// `fields_of` gives. An array or struct is a record of its members;
/// [`entelechy_ir::value_as`] shapes it into a type.
pub(crate) fn literal_in(
    expr: &Expr,
    fields_of: &dyn Fn(&str) -> Option<Vec<String>>,
) -> Result<Value, CompileError> {
    literal_with(expr, fields_of, false)
}

/// Evaluates a literal a type will shape, keeping written floats exact
/// (as `Double`) until the type sets their width: `0.1` for a `Double`
/// is the double nearest a tenth.
pub(crate) fn literal_exact(
    expr: &Expr,
    fields_of: &dyn Fn(&str) -> Option<Vec<String>>,
) -> Result<Value, CompileError> {
    literal_with(expr, fields_of, true)
}

/// An integer as written: an `Int` where it fits, else a `Long`.
pub(crate) fn integer(value: i64) -> Value {
    i32::try_from(value).map_or(Value::Long(value), Value::Int)
}

fn literal_with(
    expr: &Expr,
    fields_of: &dyn Fn(&str) -> Option<Vec<String>>,
    exact: bool,
) -> Result<Value, CompileError> {
    let fail = |message: String| semantic(expr.span, message);
    let literal_in = |expr: &Expr, fields_of: &dyn Fn(&str) -> Option<Vec<String>>| {
        literal_with(expr, fields_of, exact)
    };
    match &expr.kind {
        ExprKind::Float(value) if exact => Ok(Value::Double(*value)),
        ExprKind::Float(value) if (*value as f32).is_infinite() => Err(fail(format!(
            "`{value:e}` is past the largest `Float`; write it as a `Double`, `{value:e}d`"
        ))),
        ExprKind::Float(value) => Ok(Value::Float(*value as f32)),
        ExprKind::Int(value) => Ok(integer(*value)),
        ExprKind::Double(value) => Ok(Value::Double(*value)),
        ExprKind::Long(value) => Ok(Value::Long(*value)),
        ExprKind::Bool(value) => Ok(Value::Bool(*value)),
        ExprKind::Neg(inner) => {
            let value = literal_in(inner, fields_of)?;
            negated(&value).ok_or_else(|| match value {
                Value::Int(_) => fail("integer literal overflows when negated".into()),
                other => fail(format!("cannot negate `{other}`")),
            })
        }
        ExprKind::Array(elements) | ExprKind::Tuple(elements) => Ok(Value::Record(
            elements
                .iter()
                .map(|element| literal_in(element, fields_of))
                .collect::<Result<_, _>>()?,
        )),
        ExprKind::Repeat(element, count) => {
            let n = match &count.value {
                entelechy_language::ArrayCount::Literal(n) => *n as usize,
                entelechy_language::ArrayCount::Const(name) => {
                    return Err(semantic(
                        count.span,
                        format!(
                            "const generic parameter `{name}` cannot be used in a literal outside a generic `fn`"
                        ),
                    ));
                }
            };
            let value = literal_in(element, fields_of)?;
            Ok(Value::Record(vec![value; n]))
        }
        ExprKind::Struct { name, base, fields } => {
            if base.is_some() {
                return Err(fail(
                    "a literal struct lists its fields; `..base` belongs in a Kernel".into(),
                ));
            }
            let order = fields_of(&name.value).ok_or_else(|| {
                semantic(
                    name.span,
                    format!(
                        "`{}` is not a struct declared where this literal is read",
                        name.value
                    ),
                )
            })?;
            let mut given: Vec<Option<Value>> = vec![None; order.len()];
            for (field, value) in fields {
                let Some(at) = order.iter().position(|f| *f == field.value) else {
                    return Err(semantic(
                        field.span,
                        format!("`{}` has no field `{}`", name.value, field.value),
                    ));
                };
                if given[at].is_some() {
                    return Err(semantic(
                        field.span,
                        format!("field `{}` is set twice", field.value),
                    ));
                }
                given[at] = Some(literal_in(value, fields_of)?);
            }
            let members = given
                .into_iter()
                .zip(&order)
                .map(|(value, field)| {
                    value.ok_or_else(|| {
                        semantic(
                            name.span,
                            format!("`{}` needs field `{field}`", name.value),
                        )
                    })
                })
                .collect::<Result<_, _>>()?;
            Ok(Value::Record(members))
        }
        ExprKind::Call(name, args) => {
            // A constructor of doubles takes its numbers exact.
            let exact = exact || name.starts_with("dvec") || name.starts_with("dmat");
            let values = args
                .iter()
                .map(|arg| literal_with(arg, fields_of, exact))
                .collect::<Result<Vec<_>, _>>()?;
            constructed(name, &values).ok_or_else(|| {
                fail(format!(
                    "`{name}(..)` is not a literal of numbers; a literal is a number, `true`/`false`, a vector, a matrix, or an array or struct of them"
                ))
            })
        }
        _ => Err(fail(
            "expected a literal: a number, `true`/`false`, a vector, a matrix, or an array or struct of them"
                .into(),
        )),
    }
}

/// A numeric literal negated component by component.
fn negated(value: &Value) -> Option<Value> {
    fn floats<T: std::ops::Neg<Output = T> + Copy, const N: usize>(v: &[T; N]) -> [T; N] {
        v.map(|x| -x)
    }
    fn ints<T: num::CheckedNeg + Copy + Default, const N: usize>(v: &[T; N]) -> Option<[T; N]> {
        let mut out = [T::default(); N];
        for (slot, x) in out.iter_mut().zip(v) {
            *slot = x.checked_neg()?;
        }
        Some(out)
    }
    Some(match value {
        Value::Float(v) => Value::Float(-v),
        Value::Int(v) => Value::Int(v.checked_neg()?),
        Value::Double(v) => Value::Double(-v),
        Value::Long(v) => Value::Long(v.checked_neg()?),
        Value::Bool(_) => return None,
        Value::Vec2(v) => Value::Vec2(floats(v)),
        Value::Vec3(v) => Value::Vec3(floats(v)),
        Value::Vec4(v) => Value::Vec4(floats(v)),
        Value::IVec2(v) => Value::IVec2(ints(v)?),
        Value::IVec3(v) => Value::IVec3(ints(v)?),
        Value::IVec4(v) => Value::IVec4(ints(v)?),
        Value::Mat2(v) => Value::Mat2(floats(v)),
        Value::Mat3(v) => Value::Mat3(Box::new(floats(v))),
        Value::Mat4(v) => Value::Mat4(Box::new(floats(v))),
        Value::DVec2(v) => Value::DVec2(floats(v)),
        Value::DVec3(v) => Value::DVec3(Box::new(floats(v))),
        Value::DVec4(v) => Value::DVec4(Box::new(floats(v))),
        Value::LVec2(v) => Value::LVec2(ints(v)?),
        Value::LVec3(v) => Value::LVec3(Box::new(ints(v)?)),
        Value::DMat2(v) => Value::DMat2(Box::new(floats(v))),
        Value::DMat3(v) => Value::DMat3(Box::new(floats(v))),
        Value::DMat4(v) => Value::DMat4(Box::new(floats(v))),
        Value::Record(members) => {
            Value::Record(members.iter().map(negated).collect::<Option<Vec<_>>>()?)
        }
    })
}

/// Integer negation checked for overflow.
mod num {
    pub(super) trait CheckedNeg: Sized {
        fn checked_neg(self) -> Option<Self>;
    }
    impl CheckedNeg for i32 {
        fn checked_neg(self) -> Option<Self> {
            i32::checked_neg(self)
        }
    }
    impl CheckedNeg for i64 {
        fn checked_neg(self) -> Option<Self> {
            i64::checked_neg(self)
        }
    }
}

/// A constructor of literals: `vec3(1, 0, 0)` with integers widened,
/// `ivec2(3, 4)`, `mat3(c0, c1, c2)` from columns, `mat3(1.0)` down the
/// diagonal, and their double and long kin.
fn constructed(name: &str, args: &[Value]) -> Option<Value> {
    use entelechy_ir::{Number, Scalar};
    let (scalar, n, matrix) = match name {
        "vec2" => (Scalar::Float, 2, false),
        "vec3" => (Scalar::Float, 3, false),
        "vec4" => (Scalar::Float, 4, false),
        "ivec2" => (Scalar::Int, 2, false),
        "ivec3" => (Scalar::Int, 3, false),
        "ivec4" => (Scalar::Int, 4, false),
        "dvec2" => (Scalar::Double, 2, false),
        "dvec3" => (Scalar::Double, 3, false),
        "dvec4" => (Scalar::Double, 4, false),
        "lvec2" => (Scalar::Long, 2, false),
        "lvec3" => (Scalar::Long, 3, false),
        "mat2" => (Scalar::Float, 2, true),
        "mat3" => (Scalar::Float, 3, true),
        "mat4" => (Scalar::Float, 4, true),
        "dmat2" => (Scalar::Double, 2, true),
        "dmat3" => (Scalar::Double, 3, true),
        "dmat4" => (Scalar::Double, 4, true),
        _ => return None,
    };
    let kind = match scalar {
        Scalar::Float => Type::Float,
        Scalar::Int => Type::Int,
        Scalar::Double => Type::Double,
        _ => Type::Long,
    };
    // An integer constructor takes integers only.
    let number = |value: &Value| -> Option<Number> {
        let [number] = value.numbers()[..] else {
            return None;
        };
        let integral = matches!(number, Number::Int(_) | Number::Long(_));
        if matches!(scalar, Scalar::Int | Scalar::Long) && !integral {
            return None;
        }
        number.as_kind(scalar)
    };
    let numbers: Vec<Number> = if !matrix {
        if args.len() != n {
            return None;
        }
        args.iter().map(number).collect::<Option<_>>()?
    } else if let [diagonal] = args {
        let d = number(diagonal)?;
        let zero = Number::Int(0).as_kind(scalar)?;
        (0..n * n)
            .map(|k| if k % (n + 1) == 0 { d } else { zero })
            .collect()
    } else {
        if args.len() != n {
            return None;
        }
        let column = Type::vector(kind, n as u8)?;
        let mut entries = Vec::with_capacity(n * n);
        for part in args {
            if part.ty() != Some(column) {
                return None;
            }
            entries.extend(part.numbers());
        }
        entries
    };
    let ty = if matrix {
        column_matrix(kind, n)?
    } else {
        Type::vector(kind, n as u8)?
    };
    let mut words = Vec::new();
    for number in numbers {
        number.push_words(&mut words);
    }
    Some(entelechy_ir::template(ty, &[]).rebuilt(&mut words.into_iter()))
}

/// The matrix of order `n` of `kind`.
fn column_matrix(kind: Type, n: usize) -> Option<Type> {
    Type::vector(kind, n as u8)?.matrix_of()
}

/// The builtins a function cannot be named after: the Field, memory,
/// context and construction ones, whose forms the language owns. A
/// function named after a math builtin stands for it in its document.
pub(super) const RESERVED_BUILTINS: [&str; 52] = [
    "put",
    "emit",
    "lane",
    "exchange",
    "sample",
    "at",
    "fetch",
    "at_linear",
    "at_repeat",
    "count",
    "size",
    "isize",
    "element",
    "coord",
    "icoord",
    "domain",
    "idomain",
    "time",
    "clock",
    "rate",
    "queued",
    "window",
    "scale",
    "pointer",
    "pointer_down",
    "button",
    "wheel",
    "stick",
    "key",
    "typed",
    "index",
    "vec2",
    "vec3",
    "vec4",
    "ivec2",
    "ivec3",
    "ivec4",
    "mat2",
    "mat3",
    "mat4",
    "dvec2",
    "dvec3",
    "dvec4",
    "lvec2",
    "lvec3",
    "dmat2",
    "dmat3",
    "dmat4",
    "float",
    "int",
    "double",
    "long",
];

/// The letters that name components, two ways.
pub(super) fn component_index(letter: char) -> Option<(u8, bool)> {
    match letter {
        'x' => Some((0, false)),
        'y' => Some((1, false)),
        'z' => Some((2, false)),
        'w' => Some((3, false)),
        'r' => Some((0, true)),
        'g' => Some((1, true)),
        'b' => Some((2, true)),
        'a' => Some((3, true)),
        _ => None,
    }
}

/// Whether a type is numbers all the way down: floats and ints, no Bool.
pub(super) fn numeric(ty: &Type, structs: &[StructDef]) -> bool {
    match ty {
        Type::Struct(index) => structs[*index as usize]
            .fields
            .iter()
            .all(|field| numeric(&field.ty, structs)),
        other => other.scalar() != Some(Type::Bool),
    }
}

/// Whether a type holds a float anywhere, making a `sum` depend on its
/// fold order.
pub(super) fn holds_float(ty: &Type, structs: &[StructDef]) -> bool {
    match ty {
        Type::Struct(index) => structs[*index as usize]
            .fields
            .iter()
            .any(|field| holds_float(&field.ty, structs)),
        other => other.is_float_kind(),
    }
}

/// The port type a written name stands for. `Image` and aliases spell a
/// shape and an element; checks compare the structure.
pub(super) fn port_type(
    text: &Spanned<String>,
    structs: &Structs,
    aliases: &[(String, PortType)],
) -> Result<PortType, CompileError> {
    let name = text.value.as_str();
    if name == "Image" {
        return Ok(PortType::image());
    }
    if let Some((_, ty)) = aliases.iter().find(|(alias, _)| alias == name) {
        return Ok(ty.clone());
    }
    let Some((shape, element)) = name
        .split_once('<')
        .and_then(|(shape, rest)| rest.strip_suffix('>').map(|element| (shape, element)))
    else {
        return Err(semantic(
            text.span,
            format!(
                "`{name}` is not a port type; use `Image`, `Rows<Element>`, `Grid<Element>`, `Volume<Element>`, or a declared `type`"
            ),
        ));
    };
    let shape = match shape {
        "Rows" => Shape::Rows,
        "Grid" => Shape::Grid,
        "Volume" => Shape::Volume,
        "Field" => {
            return Err(semantic(
                text.span,
                "`Rows<...>` names the concept; spell the shape: `Rows<Element>`, `Grid<Element>`, or `Volume<Element>`",
            ));
        }
        other => {
            return Err(semantic(
                text.span,
                format!("`{other}` is not a shape; use `Rows`, `Grid`, or `Volume`"),
            ));
        }
    };
    // `Element as encoding`: the element a Kernel sees, and how the Field
    // stores its scalars.
    let (element, kept) = match element.split_once(" as ") {
        Some((element, kept)) => (element, Some(kept)),
        None => (element, None),
    };
    let element = resolve_type(
        &Spanned {
            value: element.to_owned(),
            span: text.span,
        },
        structs,
    )?;
    let schema = schema_of(element, &structs.borrow()).ok_or_else(|| {
        semantic(
            text.span,
            format!(
                "`{}` cannot be an element type",
                describe(element, &structs.borrow())
            ),
        )
    })?;
    let schema = match kept {
        None => schema,
        Some(kept) => {
            let Some(encoding) = entelechy_ir::Encoding::parse(kept) else {
                let names: Vec<&str> = entelechy_ir::Encoding::NARROW
                    .iter()
                    .map(|e| e.name())
                    .collect();
                return Err(semantic(
                    text.span,
                    format!(
                        "`{kept}` is not an encoding; a Field keeps scalars as {}",
                        names.join(", ")
                    ),
                ));
            };
            schema.with_encoding(encoding).map_err(|why| {
                semantic(
                    text.span,
                    format!(
                        "`{}` cannot be kept as `{kept}`: {why}",
                        describe(element, &structs.borrow())
                    ),
                )
            })?
        }
    };
    Ok(PortType {
        element,
        shape,
        schema,
    })
}

/// Resolves the Kernel's `type` aliases in order; an alias names a shape
/// form directly, never another alias.
pub(super) fn aliases(
    kernel: &Kernel,
    structs: &Structs,
) -> Result<Vec<(String, PortType)>, CompileError> {
    let mut aliases: Vec<(String, PortType)> = Vec::new();
    for decl in &kernel.types {
        // An enum or generic type is resolved through `Structs`.
        if decl.variants().is_some() || decl.payload_enum.is_some() || !decl.generics.is_empty() {
            continue;
        }
        let ty = alias_entry(decl, structs, &aliases)
            .map_err(|error| error.in_declaration(&decl.name.value))?;
        aliases.push((decl.name.value.clone(), ty));
    }
    Ok(aliases)
}

/// One alias's shape, checked against what is declared before it.
fn alias_entry(
    decl: &entelechy_language::TypeAlias,
    structs: &Structs,
    aliases: &[(String, PortType)],
) -> Result<PortType, CompileError> {
    let name = &decl.name.value;
    if structs.is_enum(name) || structs.adt(name).is_some() {
        return Err(semantic(
            decl.name.span,
            format!("type `{name}` is defined twice"),
        ));
    }
    if name == "Image"
        || Type::from_str(name).is_ok()
        || structs.borrow().iter().any(|s| &s.name == name)
    {
        return Err(semantic(
            decl.name.span,
            format!("`{name}` is already a type name"),
        ));
    }
    if aliases.iter().any(|(existing, _)| existing == name) {
        return Err(semantic(
            decl.name.span,
            format!("type `{name}` is defined twice"),
        ));
    }
    if aliases
        .iter()
        .any(|(existing, _)| *existing == decl.target.value)
    {
        return Err(semantic(
            decl.target.span,
            "an alias names a shape directly, not another alias",
        ));
    }
    port_type(&decl.target, structs, &[])
}

pub(super) fn manifest(
    kernel: &Kernel,
    given: Option<&KernelId>,
    structs: &Structs,
    aliases: &[(String, PortType)],
) -> Result<Manifest, CompileError> {
    let id = match (&kernel.id, given) {
        (Some(written), _) => KernelId::from_str(&written.value)
            .map_err(|error| semantic(written.span, error.to_string()))?,
        (None, Some(given)) => given.clone(),
        (None, None) => {
            return Err(semantic(
                Span::default(),
                "an anonymous kernel can only live inside a node",
            ));
        }
    };
    let requires: entelechy_ir::Capabilities = kernel
        .requires
        .iter()
        .map(|name| {
            Capability::from_str(&name.value).map_err(|error| {
                let hint = match name.value.as_str() {
                    "field.read" => "; an image is a Field, so this is `field.read`",
                    "field.write" => "; an image is a Field, so this is `field.write`",
                    _ => "",
                };
                semantic(name.span, format!("{error}{hint}"))
            })
        })
        .collect::<Result<_, _>>()?;
    let ports = |decls: &[entelechy_language::PortDecl]| {
        decls
            .iter()
            .map(|decl| {
                Ok(Port {
                    name: decl.name.value.clone(),
                    ty: port_type(&decl.ty, structs, aliases)?,
                })
            })
            .collect::<Result<Vec<_>, CompileError>>()
    };
    let mut inputs = ports(&kernel.inputs)?;
    // A scan, a scatter, a prefix and a reduction run once per element of
    // an input the Kernel names after its mode's word; the IR takes the
    // walked input first, so it is moved there.
    let walking = [
        kernel.carry.as_ref().map(|c| ("scan", c.span)),
        kernel.scatter.as_ref().map(|c| ("scatter", c.span)),
        kernel.prefix.as_ref().map(|c| ("prefix", c.span)),
        kernel.merge.as_ref().map(|c| ("compute", c.span)),
    ]
    .into_iter()
    .flatten()
    .next();
    match (walking, &kernel.over) {
        (Some((word, span)), None) => {
            let what = match word {
                "compute" => "a reduction",
                "scan" => "a scan",
                "scatter" => "a scatter",
                _ => "a prefix",
            };
            let Some(first) = kernel.inputs.first() else {
                return Err(semantic(
                    span,
                    format!(
                        "{what} runs once per element of an input it names after `{word}`; declare one"
                    ),
                ));
            };
            let named = first.name.value.as_str();
            let written = match word {
                "scan" => format!("scan over {named} with y = init {{ ... }}"),
                "scatter" => format!("scatter over {named} into target with sum {{ ... }}"),
                "prefix" => format!("prefix over {named} with sum {{ ... }}"),
                _ => format!("compute over {named} {{ ... }} merge(a, b) {{ ... }}"),
            };
            return Err(semantic(
                span,
                format!(
                    "{what} runs once per element of an input it names after `{word}`: `{written}`"
                ),
            ));
        }
        (Some(_), Some(over)) => {
            let Some(at) = inputs.iter().position(|input| input.name == over.value) else {
                if kernel
                    .memories
                    .iter()
                    .any(|memory| memory.name.value == over.value)
                {
                    return Err(semantic(
                        over.span,
                        format!(
                            "`{}` is a memory, which the steps write and cannot be walked; walk an input",
                            over.value
                        ),
                    ));
                }
                return Err(semantic(
                    over.span,
                    format!(
                        "`{}` is not an input; `over` names the input whose elements the body runs once each",
                        over.value
                    ),
                ));
            };
            let walked = inputs.remove(at);
            inputs.insert(0, walked);
        }
        (None, Some(over)) => {
            return Err(semantic(
                over.span,
                "`over` names what a scan, a scatter, a prefix or a reduction walks; a map runs over its node's domain",
            ));
        }
        (None, None) => {}
    }
    // A reduction's output may be written as its element type:
    // `output result: Loss;` is `Rows<Loss>`.
    let mut outputs = kernel
        .outputs
        .iter()
        .map(|decl| {
            let ty = match port_type(&decl.ty, structs, aliases) {
                Ok(ty) => ty,
                Err(error) if kernel.merge.is_some() && !decl.ty.value.contains('<') => {
                    let rows = Spanned {
                        value: format!("Rows<{}>", decl.ty.value),
                        span: decl.ty.span,
                    };
                    port_type(&rows, structs, aliases).map_err(|_| error)?
                }
                Err(error) => return Err(error),
            };
            Ok(Port {
                name: decl.name.value.clone(),
                ty,
            })
        })
        .collect::<Result<Vec<_>, CompileError>>()?;
    // A memory is bound like an input and read like an output: it joins
    // both lists, last.
    let memory_ports = ports(&kernel.memories)?;
    let memories: Vec<String> = memory_ports.iter().map(|p| p.name.clone()).collect();
    if let Some(first) = kernel.memories.first()
        && kernel.carry.is_none()
    {
        return Err(semantic(
            first.name.span,
            "a memory is written step by step, which needs ordered work: use `scan`",
        ));
    }
    inputs.extend(memory_ports.iter().cloned());
    outputs.extend(memory_ports);
    if let (Some(merge), Some(_)) = (&kernel.merge, &kernel.carry) {
        return Err(semantic(
            merge.span,
            "a kernel is a reduction (`merge`) or a scan (`scan`), not both",
        ));
    }
    if let (Some(merge), Some(_)) = (&kernel.merge, &kernel.scatter) {
        return Err(semantic(
            merge.span,
            "a kernel is a reduction (`merge`) or a scatter (`scatter`), not both",
        ));
    }
    let mode = if let Some(scatter) = &kernel.scatter {
        let Some(base) = inputs
            .iter()
            .position(|input| input.name == scatter.into.value)
        else {
            return Err(semantic(
                scatter.into.span,
                format!(
                    "`{}` is not an input; a scatter starts from an input port",
                    scatter.into.value
                ),
            ));
        };
        let Some(combine) = Combine::parse(&scatter.combine.value) else {
            return Err(semantic(
                scatter.combine.span,
                format!(
                    "`{}` is not a combine rule; scatter with `sum`, `min`, `max`, or `last`",
                    scatter.combine.value
                ),
            ));
        };
        match outputs.first() {
            Some(port) if outputs.len() == 1 && port.ty == inputs[base].ty => {}
            _ => {
                return Err(semantic(
                    scatter.span,
                    format!(
                        "a scatter produces one output shaped and laid out like `{}`, the input it scatters into",
                        scatter.into.value
                    ),
                ));
            }
        }
        if combine != Combine::Last && !numeric(&inputs[base].element(), &structs.borrow()) {
            return Err(semantic(
                scatter.combine.span,
                format!(
                    "`{}` combines numbers, and the element holds a Bool; scatter with `last`",
                    combine.name()
                ),
            ));
        }
        Mode::Scatter {
            base: base as u32,
            combine,
        }
    } else if let Some(prefix) = &kernel.prefix {
        let Some(combine) = Combine::parse(&prefix.combine.value) else {
            return Err(semantic(
                prefix.combine.span,
                format!(
                    "`{}` is not a combine rule; a prefix folds with `sum`, `min`, or `max`",
                    prefix.combine.value
                ),
            ));
        };
        if combine == Combine::Last {
            return Err(semantic(
                prefix.combine.span,
                "a prefix with `last` is every element's own value; write a `compute` block",
            ));
        }
        match (inputs.first(), outputs.first()) {
            (Some(first), Some(port))
                if outputs.len() == 1
                    && first.shape() == Shape::Rows
                    && port.shape() == Shape::Rows => {}
            _ => {
                return Err(semantic(
                    prefix.span,
                    "a prefix runs over a `Rows<T>` input, the one it names, and produces one `Rows` output of the same count",
                ));
            }
        }
        let element = outputs[0].element();
        let structs = structs.borrow();
        if !numeric(&element, &structs) {
            return Err(semantic(
                prefix.combine.span,
                format!(
                    "`{}` combines numbers, and the element holds a Bool",
                    combine.name()
                ),
            ));
        }
        // A prefix's fold is order-free: every backend groups it its own
        // way and matches the reference's words.
        if combine == Combine::Sum && holds_float(&element, &structs) {
            return Err(semantic(
                prefix.combine.span,
                "a prefix folds in whatever grouping a backend finds cheapest, and a float `sum` does not give one answer that way; walk it with `scan` instead",
            ));
        }
        drop(structs);
        Mode::Prefix { combine }
    } else if let Some(group) = &kernel.group {
        Mode::Group {
            size: group.size.value,
        }
    } else if let Some(carry) = &kernel.carry {
        match (inputs.first(), outputs.first()) {
            (Some(first), Some(port))
                if first.shape() == Shape::Rows && port.shape() == Shape::Rows => {}
            _ => {
                return Err(semantic(
                    carry.span,
                    "a scan runs over a `Rows<T>` input, the one it names, and produces a `Rows` output of the same count",
                ));
            }
        }
        Mode::Scan
    } else if let Some(merge) = &kernel.merge {
        match outputs.first() {
            Some(port) if port.shape() == Shape::Rows => {}
            _ => {
                return Err(semantic(
                    merge.span,
                    "a reduction produces one element: its output must be `Rows<T>` (the node needs no `domain`)",
                ));
            }
        }
        Mode::Reduce
    } else {
        Mode::Map
    };
    if let Some(decl) = kernel.outputs.first()
        && !requires.contains(Capability::FieldWrite)
    {
        return Err(semantic(
            decl.name.span,
            "writing an output needs `field.write`; add it to `requires`",
        ));
    }
    // Only a map, a group or a scan writes a narrow output, an element at
    // a time; the other modes fold in place.
    if !matches!(mode, Mode::Map | Mode::Group { .. } | Mode::Scan)
        && let Some((decl, _)) = kernel
            .outputs
            .iter()
            .zip(&outputs)
            .find(|(_, port)| !port.ty.schema.is_wide())
    {
        return Err(semantic(
            decl.ty.span,
            format!(
                "a {} folds into its output in place, in whole words; keep `{}` wide, and narrow it in a map after",
                mode.name(),
                decl.name.value
            ),
        ));
    }
    // Only a map or a group has several outputs, each its own Field over
    // one domain; other modes give several results as one struct.
    if let Some(second) = kernel.outputs.get(1) {
        if !matches!(mode, Mode::Map | Mode::Group { .. }) {
            let (what, form) = match mode {
                Mode::Reduce => ("a reduction folds one element", "its output's element"),
                Mode::Scan => ("a scan carries one value", "the carried value"),
                Mode::Prefix { .. } => ("a prefix folds one element", "its output's element"),
                _ => ("a scatter writes into one target", "the target's element"),
            };
            return Err(semantic(
                second.name.span,
                format!(
                    "{what}, so it has one output; several results belong in one struct as {form}, or in a map, which may write several outputs"
                ),
            ));
        }
        let shape = outputs[0].shape();
        for (decl, port) in kernel.outputs.iter().zip(&outputs).skip(1) {
            if port.shape() != shape {
                return Err(semantic(
                    decl.ty.span,
                    format!(
                        "a map writes all its outputs over one domain, so they share a shape; `{}` is a `{}` and `{}` a `{}`",
                        outputs[0].name,
                        shape.name(),
                        port.name,
                        port.shape().name()
                    ),
                ));
            }
        }
    }
    let params = kernel
        .params
        .iter()
        .map(|decl| {
            // Any Kernel value type crosses as its words.
            let ty = resolve_type(&decl.ty, structs)?;
            let with_unit = with_variants(&decl.default, &|name| structs.variants(name))?;
            let expanded = expand_adt_literals(&with_unit, structs)?;
            let default = constant(&expanded, ty, &structs.borrow())?;
            Ok::<_, CompileError>(Param {
                name: decl.name.value.clone(),
                ty,
                default,
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    let mut seen = std::collections::BTreeSet::new();
    let names = kernel
        .inputs
        .iter()
        .map(|d| &d.name)
        .chain(kernel.params.iter().map(|d| &d.name))
        .chain(kernel.outputs.iter().map(|d| &d.name))
        .chain(kernel.memories.iter().map(|d| &d.name));
    for name in names {
        if !seen.insert(&name.value) {
            return Err(semantic(
                name.span,
                format!("`{}` is declared twice", name.value),
            ));
        }
    }
    let budget = match &kernel.budget {
        None => entelechy_ir::DEFAULT_BUDGET,
        Some(declared) if (1..=entelechy_ir::MAX_BUDGET).contains(&declared.value) => {
            declared.value
        }
        Some(declared) => {
            return Err(semantic(
                declared.span,
                format!(
                    "a Kernel's budget is 1 to {} loop iterations an element, found {}",
                    entelechy_ir::MAX_BUDGET,
                    declared.value
                ),
            ));
        }
    };
    Ok(Manifest {
        id,
        mode,
        requires,
        inputs,
        params,
        outputs,
        memories,
        budget,
    })
}

/// A literal read exact and shaped into the type `ty` names, over the
/// structs `decls` declare that `ty` reaches; a double keeps every digit
/// written.
pub(crate) fn literal_of_type(
    expr: &Expr,
    ty: &Spanned<String>,
    decls: &[entelechy_language::StructDecl],
) -> Result<Value, CompileError> {
    let table = struct_table(&reached_by(decls, &ty.value))?;
    let ty = resolve_type(ty, &table)?;
    let structs = table.into_inner();
    constant(expr, ty, &structs)
}

/// Evaluates a parameter default at compile time as a value of `ty`,
/// shaped into its layout; an integer may stand for a float.
pub(super) fn constant(
    expr: &Expr,
    ty: Type,
    structs: &[StructDef],
) -> Result<Value, CompileError> {
    let fields_of = |name: &str| {
        structs
            .iter()
            .find(|def| def.name == name && !def.is_array())
            .map(|def| def.fields.iter().map(|field| field.name.clone()).collect())
    };
    let value = literal_exact(expr, &fields_of)?;
    entelechy_ir::value_as(&value, ty, structs).ok_or_else(|| {
        // A literal past its width says so.
        let value = match literal_in(expr, &fields_of) {
            Ok(written) => written,
            Err(past) => return past,
        };
        semantic(expr.span, {
            let name = super::a(&describe(ty, structs));
            format!("{name} default must be a literal of that type; `{value}` is not")
        })
    })
}

/// `expr` with each enum variant it names (`Phase.Walk`) written as its
/// `Int`, as a literal takes it; `variants_of` gives an enum's variants by
/// its name.
pub(crate) fn with_variants(
    expr: &Expr,
    variants_of: &dyn Fn(&str) -> Option<crate::Variants>,
) -> Result<Expr, CompileError> {
    let each = |exprs: &[Expr]| -> Result<Vec<Expr>, CompileError> {
        exprs
            .iter()
            .map(|expr| with_variants(expr, variants_of))
            .collect()
    };
    let kind = match &expr.kind {
        ExprKind::Member(base, variant) => match &base.kind {
            ExprKind::Name(name) => match variants_of(name) {
                Some(variants) => ExprKind::Int(i64::from(super::variant_in(
                    &variants, name, variant, expr.span,
                )?)),
                None => expr.kind.clone(),
            },
            _ => expr.kind.clone(),
        },
        ExprKind::Neg(inner) => ExprKind::Neg(Box::new(with_variants(inner, variants_of)?)),
        ExprKind::Array(elements) => ExprKind::Array(each(elements)?),
        ExprKind::Tuple(elements) => ExprKind::Tuple(each(elements)?),
        ExprKind::Repeat(element, count) => ExprKind::Repeat(
            Box::new(with_variants(element, variants_of)?),
            count.clone(),
        ),
        ExprKind::Call(name, args) => ExprKind::Call(name.clone(), each(args)?),
        ExprKind::Struct { name, base, fields } => ExprKind::Struct {
            name: name.clone(),
            base: match base {
                Some(base) => Some(Box::new(with_variants(base, variants_of)?)),
                None => None,
            },
            fields: fields
                .iter()
                .map(|(field, value)| Ok((field.clone(), with_variants(value, variants_of)?)))
                .collect::<Result<_, CompileError>>()?,
        },
        other => other.clone(),
    };
    Ok(Expr {
        kind,
        span: expr.span,
    })
}

/// Converts payloaded enum literal constructors (`Hit.Miss`, `Hit.Circle(1.0)`,
/// `Hit.Node { id: 1, dist: 0.5 }`) into positional record literals (`Tuple`)
/// matching the backing `StructDef` layout so `param` defaults work seamlessly.
fn expand_adt_literals(expr: &Expr, structs: &Structs) -> Result<Expr, CompileError> {
    let span = expr.span;
    let build = |adt: &super::AdtDef, tag: i32, assigned: &[(u32, Expr)]| -> Expr {
        let table = structs.borrow();
        let mut parts = Vec::with_capacity(adt.field_types.len());
        parts.push(Expr {
            kind: ExprKind::Int(i64::from(tag)),
            span,
        });
        for (slot, &ty) in adt.field_types.iter().enumerate().skip(1) {
            if let Some((_, val)) = assigned.iter().find(|(s, _)| *s as usize == slot) {
                parts.push(val.clone());
            } else {
                parts.push(zero_expr(ty, &table, span));
            }
        }
        Expr {
            kind: ExprKind::Tuple(parts),
            span,
        }
    };
    let kind = match &expr.kind {
        ExprKind::Member(base, variant) => {
            if let ExprKind::Name(name) = &base.kind {
                if name.contains('<') {
                    let _ = resolve_type(
                        &Spanned {
                            value: name.clone(),
                            span: base.span,
                        },
                        structs,
                    );
                }
                if let Some(adt) = structs.adt(name) {
                    let v = adt
                        .variants
                        .iter()
                        .find(|v| v.name == *variant)
                        .ok_or_else(|| {
                            semantic(span, format!("`{name}` has no variant `{variant}`"))
                        })?;
                    if !matches!(v.payload, super::AdtPayload::Unit) {
                        return Err(semantic(
                            span,
                            format!("`{name}.{variant}` requires payload arguments"),
                        ));
                    }
                    return Ok(build(&adt, v.tag, &[]));
                }
            }
            expr.kind.clone()
        }
        ExprKind::VariantTuple {
            enum_name,
            variant,
            args,
        } => {
            if enum_name.value.contains('<') {
                let _ = resolve_type(enum_name, structs);
            }
            let Some(adt) = structs.adt(&enum_name.value) else {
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
                        format!("`{}` has no variant `{}`", adt.name, variant.value),
                    )
                })?;
            let super::AdtPayload::Tuple(slots) = &v.payload else {
                return Err(semantic(
                    variant.span,
                    format!("`{}.{}` is not a tuple variant", adt.name, v.name),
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
            for ((slot, _), arg) in slots.iter().zip(args) {
                assigned.push((*slot, expand_adt_literals(arg, structs)?));
            }
            return Ok(build(&adt, v.tag, &assigned));
        }
        ExprKind::VariantStruct {
            enum_name,
            variant,
            fields,
        } => {
            if enum_name.value.contains('<') {
                let _ = resolve_type(enum_name, structs);
            }
            let Some(adt) = structs.adt(&enum_name.value) else {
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
                        format!("`{}` has no variant `{}`", adt.name, variant.value),
                    )
                })?;
            let super::AdtPayload::Struct(fspecs) = &v.payload else {
                return Err(semantic(
                    variant.span,
                    format!("`{}.{}` is not a struct variant", adt.name, v.name),
                ));
            };
            let mut given: Vec<Option<Expr>> = vec![None; fspecs.len()];
            for (fname, fexpr) in fields {
                let pos = fspecs
                    .iter()
                    .position(|(d, _, _)| d == &fname.value)
                    .ok_or_else(|| {
                        semantic(
                            fname.span,
                            format!("`{}.{}` has no field `{}`", adt.name, v.name, fname.value),
                        )
                    })?;
                if given[pos].is_some() {
                    return Err(semantic(
                        fname.span,
                        format!("field `{}` is set twice", fname.value),
                    ));
                }
                given[pos] = Some(expand_adt_literals(fexpr, structs)?);
            }
            let mut assigned = Vec::with_capacity(fspecs.len());
            for ((declared, slot, _), val) in fspecs.iter().zip(given) {
                let Some(val) = val else {
                    return Err(semantic(
                        span,
                        format!("`{}.{}` needs field `{declared}`", adt.name, v.name),
                    ));
                };
                assigned.push((*slot, val));
            }
            return Ok(build(&adt, v.tag, &assigned));
        }
        ExprKind::Neg(inner) => ExprKind::Neg(Box::new(expand_adt_literals(inner, structs)?)),
        ExprKind::Array(elements) => ExprKind::Array(
            elements
                .iter()
                .map(|e| expand_adt_literals(e, structs))
                .collect::<Result<_, _>>()?,
        ),
        ExprKind::Tuple(elements) => ExprKind::Tuple(
            elements
                .iter()
                .map(|e| expand_adt_literals(e, structs))
                .collect::<Result<_, _>>()?,
        ),
        ExprKind::Repeat(element, count) => ExprKind::Repeat(
            Box::new(expand_adt_literals(element, structs)?),
            count.clone(),
        ),
        ExprKind::Struct { name, base, fields } => ExprKind::Struct {
            name: name.clone(),
            base: match base {
                Some(b) => Some(Box::new(expand_adt_literals(b, structs)?)),
                None => None,
            },
            fields: fields
                .iter()
                .map(|(f, v)| Ok((f.clone(), expand_adt_literals(v, structs)?)))
                .collect::<Result<_, CompileError>>()?,
        },
        other => other.clone(),
    };
    Ok(Expr { kind, span })
}

fn zero_expr(ty: Type, structs: &[StructDef], span: Span) -> Expr {
    let kind = match ty {
        Type::Int => ExprKind::Int(0),
        Type::Long => ExprKind::Long(0),
        Type::Float => ExprKind::Float(0.0),
        Type::Double => ExprKind::Double(0.0),
        Type::Bool => ExprKind::Bool(false),
        Type::Vec2 => ExprKind::Call(
            "vec2".into(),
            vec![
                Expr {
                    kind: ExprKind::Float(0.0),
                    span
                };
                2
            ],
        ),
        Type::Vec3 => ExprKind::Call(
            "vec3".into(),
            vec![
                Expr {
                    kind: ExprKind::Float(0.0),
                    span
                };
                3
            ],
        ),
        Type::Vec4 => ExprKind::Call(
            "vec4".into(),
            vec![
                Expr {
                    kind: ExprKind::Float(0.0),
                    span
                };
                4
            ],
        ),
        Type::IVec2 => ExprKind::Call(
            "ivec2".into(),
            vec![
                Expr {
                    kind: ExprKind::Int(0),
                    span
                };
                2
            ],
        ),
        Type::IVec3 => ExprKind::Call(
            "ivec3".into(),
            vec![
                Expr {
                    kind: ExprKind::Int(0),
                    span
                };
                3
            ],
        ),
        Type::IVec4 => ExprKind::Call(
            "ivec4".into(),
            vec![
                Expr {
                    kind: ExprKind::Int(0),
                    span
                };
                4
            ],
        ),
        Type::DVec2 => ExprKind::Call(
            "dvec2".into(),
            vec![
                Expr {
                    kind: ExprKind::Double(0.0),
                    span
                };
                2
            ],
        ),
        Type::DVec3 => ExprKind::Call(
            "dvec3".into(),
            vec![
                Expr {
                    kind: ExprKind::Double(0.0),
                    span
                };
                3
            ],
        ),
        Type::DVec4 => ExprKind::Call(
            "dvec4".into(),
            vec![
                Expr {
                    kind: ExprKind::Double(0.0),
                    span
                };
                4
            ],
        ),
        Type::LVec2 => ExprKind::Call(
            "lvec2".into(),
            vec![
                Expr {
                    kind: ExprKind::Long(0),
                    span
                };
                2
            ],
        ),
        Type::LVec3 => ExprKind::Call(
            "lvec3".into(),
            vec![
                Expr {
                    kind: ExprKind::Long(0),
                    span
                };
                3
            ],
        ),
        Type::Mat2 => ExprKind::Call(
            "mat2".into(),
            vec![Expr {
                kind: ExprKind::Float(0.0),
                span,
            }],
        ),
        Type::Mat3 => ExprKind::Call(
            "mat3".into(),
            vec![Expr {
                kind: ExprKind::Float(0.0),
                span,
            }],
        ),
        Type::Mat4 => ExprKind::Call(
            "mat4".into(),
            vec![Expr {
                kind: ExprKind::Float(0.0),
                span,
            }],
        ),
        Type::DMat2 => ExprKind::Call(
            "dmat2".into(),
            vec![Expr {
                kind: ExprKind::Double(0.0),
                span,
            }],
        ),
        Type::DMat3 => ExprKind::Call(
            "dmat3".into(),
            vec![Expr {
                kind: ExprKind::Double(0.0),
                span,
            }],
        ),
        Type::DMat4 => ExprKind::Call(
            "dmat4".into(),
            vec![Expr {
                kind: ExprKind::Double(0.0),
                span,
            }],
        ),
        Type::Struct(idx) => {
            let def = &structs[idx as usize];
            ExprKind::Tuple(
                def.fields
                    .iter()
                    .map(|f| zero_expr(f.ty, structs, span))
                    .collect(),
            )
        }
        _ => ExprKind::Int(0),
    };
    Expr { kind, span }
}
