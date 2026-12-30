//! Semantic analysis and lowering from AST to IR.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::str::FromStr;

use entelechy_ir::{
    Block as IrBlock, Capability, Field, Function, Instruction, Intrinsic, KernelId,
    MAX_ARRAY_COUNT, Manifest, Mode, Module, Op, Port, PortType, Shape, StructDef, Type, ValueId,
};
use entelechy_language::{Block, Expr, ExprKind, FnDecl, Kernel, Span, Spanned};

use crate::{CompileError, Variants};

mod builtins;

/// Every builtin name a call resolves to, by the tables that resolve it:
/// the Field, memory, context and construction builtins, the ones composed
/// from other operations, the formulas, and the IR's intrinsics; what
/// help's list is held to.
#[cfg(test)]
pub(crate) fn callable() -> Vec<&'static str> {
    let mut names: Vec<&'static str> = declare::RESERVED_BUILTINS
        .iter()
        .chain(builtins::COMPOSED.iter())
        .chain(builtins::YIELDING.iter())
        .chain(builtins::FORMULAS.iter())
        .copied()
        .chain(entelechy_ir::Intrinsic::ALL.iter().map(|(_, name)| *name))
        .collect();
    names.sort_unstable();
    names.dedup();
    names
}
mod composite;
mod declare;
mod expr;
mod generics;
mod matrix;
mod ssa;
mod written;

use declare::{RESERVED_BUILTINS, aliases, manifest, port_type, structs};
pub(crate) use declare::{literal, literal_exact, literal_in, literal_of_type, with_variants};
pub(crate) use generics::{RecordedFnContract, verify_contracts};

/// A name with its article: "an Int", "a Float", "a u8".
fn a(name: &str) -> String {
    let article = if name.starts_with(['A', 'E', 'I', 'O', 'a', 'e', 'i', 'o']) {
        "an"
    } else {
        "a"
    };
    format!("{article} {name}")
}

fn semantic(span: Span, message: impl Into<String>) -> CompileError {
    CompileError::Semantic {
        span,
        message: message.into(),
        declaration: None,
    }
}

fn parse_type(name: &Spanned<String>) -> Result<Type, CompileError> {
    Type::from_str(&name.value).map_err(|error| {
        // Asked whether a name is a value type at all, a failure says no
        // more; one that is told is made whole by `resolve_type`.
        if QUIET.get() {
            return semantic(name.span, error.to_string());
        }
        let known: Vec<&str> = Type::NAMED.iter().map(|(_, name)| *name).collect();
        semantic(
            name.span,
            format!(
                "{error}{}",
                entelechy_language::did_you_mean(&name.value, known)
            ),
        )
    })
}

/// Metadata for a payloaded fixed-size `enum` lowered to a flat `StructDef`.
#[derive(Clone, Debug)]
pub(super) struct AdtDef {
    pub(super) name: String,
    pub(super) struct_idx: u32,
    /// Layout of the backing `StructDef`: `[Type::Int ($tag), payload slots...]`.
    pub(super) field_types: Vec<Type>,
    pub(super) variants: Vec<AdtVariant>,
}

/// One variant of a payloaded `enum`.
#[derive(Clone, Debug)]
pub(super) struct AdtVariant {
    pub(super) name: String,
    pub(super) tag: i32,
    pub(super) payload: AdtPayload,
}

/// Slot mapping for one variant's payload fields inside the backing `StructDef`.
#[derive(Clone, Debug)]
pub(super) enum AdtPayload {
    Unit,
    Tuple(Vec<(u32, Type)>),
    Struct(Vec<(String, u32, Type)>),
}

/// The struct table while a Kernel lowers, with its names indexed: a
/// struct is looked up by name in constant time. The table only grows,
/// so the index catches up with what was appended when it is asked.
#[derive(Default)]
struct Structs {
    table: RefCell<Vec<StructDef>>,
    index: RefCell<std::collections::HashMap<String, u32>>,
    indexed: std::cell::Cell<usize>,
    /// The declared unit-only enums, each with its variants in order and the
    /// `Int` each is.
    enums: RefCell<Vec<(String, Variants)>>,
    /// Each unit-only enum's variants by name, for a variant found without a walk.
    numbers: RefCell<std::collections::HashMap<String, std::collections::HashMap<String, i32>>>,
    /// Declared payloaded enums by name.
    adts: RefCell<std::collections::HashMap<String, AdtDef>>,
    /// Reverse lookup from backing `StructDef` index to payloaded enum name.
    adt_by_struct: RefCell<std::collections::HashMap<u32, String>>,
    /// Generic struct declarations (`struct Pair<A, B> { ... }`), monomorphized on demand.
    generic_structs: RefCell<std::collections::HashMap<String, entelechy_language::StructDecl>>,
    /// Generic payloaded enum declarations (`type Option<T> = enum { ... };`), monomorphized on demand.
    generic_adts: RefCell<std::collections::HashMap<String, entelechy_language::TypeAlias>>,
    /// Generic type aliases (`type VecBuf<const N> = [Float; N];`), expanded on demand.
    generic_aliases: RefCell<std::collections::HashMap<String, entelechy_language::TypeAlias>>,
    /// Active generic instantiations stack for cycle and infinite-expansion rejection.
    instantiating: RefCell<Vec<String>>,
}

impl std::ops::Deref for Structs {
    type Target = RefCell<Vec<StructDef>>;

    fn deref(&self) -> &Self::Target {
        &self.table
    }
}

impl Structs {
    /// The table, the index let go.
    fn into_inner(self) -> Vec<StructDef> {
        self.table.into_inner()
    }

    /// Declares the unit-only enum `name` with its variants in order.
    fn declare_enum(&self, name: String, variants: Variants) {
        self.numbers.borrow_mut().insert(
            name.clone(),
            variants
                .iter()
                .map(|(variant, number)| (variant.clone(), *number))
                .collect(),
        );
        self.enums.borrow_mut().push((name, variants));
    }

    /// Declares a payloaded enum backed by `def.struct_idx`.
    fn declare_adt(&self, def: AdtDef) {
        self.adt_by_struct
            .borrow_mut()
            .insert(def.struct_idx, def.name.clone());
        self.adts.borrow_mut().insert(def.name.clone(), def);
    }

    fn declare_generic_struct(&self, decl: entelechy_language::StructDecl) {
        self.generic_structs
            .borrow_mut()
            .insert(decl.name.value.clone(), decl);
    }

    fn declare_generic_adt(&self, decl: entelechy_language::TypeAlias) {
        self.generic_adts
            .borrow_mut()
            .insert(decl.name.value.clone(), decl);
    }

    fn declare_generic_alias(&self, decl: entelechy_language::TypeAlias) {
        self.generic_aliases
            .borrow_mut()
            .insert(decl.name.value.clone(), decl);
    }

    fn has_generic_type(&self, name: &str) -> bool {
        self.generic_structs.borrow().contains_key(name)
            || self.generic_adts.borrow().contains_key(name)
            || self.generic_aliases.borrow().contains_key(name)
    }

    /// Looks up a payloaded enum by name.
    fn adt(&self, name: &str) -> Option<AdtDef> {
        self.adts.borrow().get(name).cloned()
    }

    /// Looks up a payloaded enum by its backing `StructDef` index.
    fn adt_by_struct(&self, struct_idx: u32) -> Option<AdtDef> {
        let name = self.adt_by_struct.borrow().get(&struct_idx)?.clone();
        self.adts.borrow().get(&name).cloned()
    }

    /// Whether a unit-only enum named `name` is declared.
    fn is_enum(&self, name: &str) -> bool {
        self.numbers.borrow().contains_key(name)
    }

    /// The variants of the unit-only enum named `name`, when one is declared.
    fn variants(&self, name: &str) -> Option<Variants> {
        self.enums
            .borrow()
            .iter()
            .find(|(declared, _)| declared == name)
            .map(|(_, variants)| variants.clone())
    }

    /// The struct named `name`, the first of the name.
    fn find(&self, name: &str) -> Option<u32> {
        let table = self.table.borrow();
        let mut index = self.index.borrow_mut();
        for at in self.indexed.get()..table.len() {
            index.entry(table[at].name.clone()).or_insert(at as u32);
        }
        self.indexed.set(table.len());
        index.get(name).copied()
    }
}

/// The `Int` an enum's variant is.
fn variant_of(
    structs: &Structs,
    name: &str,
    variant: &str,
    span: Span,
) -> Result<i32, CompileError> {
    let found = structs
        .numbers
        .borrow()
        .get(name)
        .map(|numbers| numbers.get(variant).copied());
    match found {
        None => Err(semantic(span, format!("`{name}` is not an enum"))),
        Some(Some(number)) => Ok(number),
        // A variant it lacks: the error names the nearest.
        Some(None) => variant_in(
            &structs.variants(name).unwrap_or_default(),
            name,
            variant,
            span,
        ),
    }
}

/// The `Int` the variant `variant` of the enum `name`, whose variants are
/// `variants`, is.
fn variant_in(
    variants: &[(String, i32)],
    name: &str,
    variant: &str,
    span: Span,
) -> Result<i32, CompileError> {
    variants
        .iter()
        .find(|(declared, _)| declared == variant)
        .map(|(_, number)| *number)
        .ok_or_else(|| {
            semantic(
                span,
                format!(
                    "`{name}` has no variant `{variant}`{}",
                    entelechy_language::did_you_mean(
                        variant,
                        variants.iter().map(|(declared, _)| declared.as_str())
                    )
                ),
            )
        })
}

thread_local! {
    /// Set while [`names_value_type`] asks, so a failure builds no
    /// suggestion it would only drop.
    static QUIET: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether `name` names a value type (not a Field's).
fn names_value_type(name: &Spanned<String>, structs: &Structs) -> bool {
    QUIET.set(true);
    let named = resolve_type(name, structs).is_ok();
    QUIET.set(false);
    named
}

/// Resolves a type name: a plain type, a struct, a generic `struct`/`enum`
/// instantiation (`Pair<Int, Float>`, `Option<Vec2>`, `TextBuf<64>`), a tuple
/// `(A, B)`, or `[Type; N]` (interned).
fn resolve_type(name: &Spanned<String>, structs: &Structs) -> Result<Type, CompileError> {
    if name.value.trim_start().starts_with("fn(") {
        return Err(semantic(
            name.span,
            "function types `fn(...) -> ...` are compile-time parameters on `fn` only",
        ));
    }
    if ssa::wrapped_in_parens(&name.value) {
        let inner = &name.value[1..name.value.len() - 1];
        let parts = ssa::split_top_level(inner, ',');
        if parts.len() >= 2 {
            let mut elems = Vec::with_capacity(parts.len());
            for part in parts {
                elems.push(resolve_type(
                    &Spanned {
                        value: part.trim().to_owned(),
                        span: name.span,
                    },
                    structs,
                )?);
            }
            return ssa::tuple_type(structs, &elems, name.span);
        }
    }
    if let Some(inner) = name.value.strip_prefix('[') {
        let Some((element, count)) = inner
            .strip_suffix(']')
            .and_then(|inner| inner.rsplit_once(';'))
        else {
            return Err(semantic(
                name.span,
                format!(
                    "`{}` is not a type; an array is `[Type; count]`",
                    name.value
                ),
            ));
        };
        let element = resolve_type(
            &Spanned {
                value: element.trim().to_owned(),
                span: name.span,
            },
            structs,
        )?;
        let count: u32 = count.trim().parse().map_err(|_| {
            semantic(
                name.span,
                format!(
                    "`{}` is not a type; an array is `[Type; count]`",
                    name.value
                ),
            )
        })?;
        return array_type(structs, element, count, name.span);
    }
    // An enum's value is the `Int` of its variant's position.
    if structs.is_enum(&name.value) {
        return Ok(Type::Int);
    }
    if let Some(index) = structs.find(&name.value) {
        return Ok(Type::Struct(index));
    }
    // On-demand monomorphization of generic structs, generic payloaded enums,
    // and generic type aliases (`Pair<Int, Float>`, `Option<Vec2>`, `Buf<64>`).
    if let Some((base, args_str)) = generics::split_generic_type(&name.value) {
        return instantiate_generic_type(base, args_str, name.span, structs);
    }
    if structs.has_generic_type(&name.value) {
        return Err(semantic(
            name.span,
            format!(
                "`{}` is a generic type and requires type/const arguments, e.g. `{}<...>`",
                name.value, name.value
            ),
        ));
    }
    parse_type(name)
}

/// Monomorphizes a generic `struct`, payloaded `enum`, or `type` alias into
/// a concrete IR `StructDef` (or resolved type) on first use.
fn instantiate_generic_type(
    base: &str,
    args_str: &str,
    span: Span,
    structs: &Structs,
) -> Result<Type, CompileError> {
    let raw_args = ssa::split_top_level(args_str, ',');
    let g_struct = structs.generic_structs.borrow().get(base).cloned();
    let g_adt = structs.generic_adts.borrow().get(base).cloned();
    let g_alias = structs.generic_aliases.borrow().get(base).cloned();

    let params: &[Spanned<String>] = if let Some(ref d) = g_struct {
        &d.generics
    } else if let Some(ref d) = g_adt {
        &d.generics
    } else if let Some(ref d) = g_alias {
        &d.generics
    } else {
        return Err(semantic(span, format!("`{base}` is not a generic type")));
    };

    if raw_args.len() != params.len() {
        return Err(semantic(
            span,
            format!(
                "`{base}` takes {} generic argument(s), found {}",
                params.len(),
                raw_args.len()
            ),
        ));
    }

    let mut type_env: std::collections::HashMap<String, String> = std::collections::HashMap::new();
    let mut const_env: std::collections::HashMap<String, u32> = std::collections::HashMap::new();
    let mut canon_args: Vec<String> = Vec::with_capacity(params.len());

    for (param, arg) in params.iter().zip(raw_args) {
        let arg = arg.trim();
        if let Some(cname) = entelechy_language::const_generic_name(&param.value) {
            let val: u32 = arg.parse().map_err(|_| {
                semantic(
                    span,
                    format!(
                        "`{base}` expects a positive integer for `const {cname}`, found `{arg}`"
                    ),
                )
            })?;
            if val == 0 {
                return Err(semantic(
                    span,
                    format!("`{base}` expects a positive integer for `const {cname}`, found 0"),
                ));
            }
            const_env.insert(cname.to_owned(), val);
            canon_args.push(val.to_string());
        } else {
            let resolved = resolve_type(
                &Spanned {
                    value: arg.to_owned(),
                    span,
                },
                structs,
            )?;
            let desc = describe(resolved, &structs.borrow());
            type_env.insert(param.value.clone(), desc.clone());
            canon_args.push(desc);
        }
    }

    let canonical = format!("{base}<{}>", canon_args.join(", "));
    if let Some(idx) = structs.find(&canonical) {
        return Ok(Type::Struct(idx));
    }

    {
        let stack = structs.instantiating.borrow();
        if stack.contains(&canonical) || stack.len() >= 16 {
            return Err(semantic(
                span,
                format!("recursive generic type `{canonical}` has no fixed size"),
            ));
        }
    }
    structs.instantiating.borrow_mut().push(canonical.clone());

    let result = if let Some(mut decl) = g_struct {
        decl.name = Spanned {
            value: canonical.clone(),
            span: decl.name.span,
        };
        decl.generics.clear();
        for (_, fty) in &mut decl.fields {
            fty.value = generics::substitute_type(&fty.value, &type_env, &const_env);
        }
        declare::struct_entry(structs, &decl).map(|()| {
            Type::Struct(
                structs
                    .find(&canonical)
                    .expect("instantiated struct was pushed"),
            )
        })
    } else if let Some(mut decl) = g_adt {
        decl.name = Spanned {
            value: canonical.clone(),
            span: decl.name.span,
        };
        decl.generics.clear();
        if let Some(ref mut variants) = decl.payload_enum {
            for v in variants.iter_mut() {
                match &mut v.payload {
                    entelechy_language::EnumPayload::Unit => {}
                    entelechy_language::EnumPayload::Tuple(tys) => {
                        for t in tys.iter_mut() {
                            t.value = generics::substitute_type(&t.value, &type_env, &const_env);
                        }
                    }
                    entelechy_language::EnumPayload::Struct(fields) => {
                        for (_, t) in fields.iter_mut() {
                            t.value = generics::substitute_type(&t.value, &type_env, &const_env);
                        }
                    }
                }
            }
        }
        declare::adt_entry(structs, &decl).map(|()| {
            Type::Struct(
                structs
                    .find(&canonical)
                    .expect("instantiated enum was pushed"),
            )
        })
    } else if let Some(decl) = g_alias {
        let substituted = generics::substitute_type(&decl.target.value, &type_env, &const_env);
        resolve_type(
            &Spanned {
                value: substituted,
                span,
            },
            structs,
        )
    } else {
        unreachable!()
    };

    structs.instantiating.borrow_mut().pop();
    result
}

/// The most values a function's `[each ...]` builders may unroll: one
/// body copy per element, multiplied through nested builders.
pub(crate) const MAX_UNROLLED_VALUES: usize = 1 << 18;

/// Whether an array may have `count` elements.
pub(crate) fn check_array_count(count: u32, span: Span) -> Result<(), CompileError> {
    if count == 0 || count > MAX_ARRAY_COUNT {
        return Err(semantic(
            span,
            format!("an array has 1 to {MAX_ARRAY_COUNT} elements, not {count}"),
        ));
    }
    Ok(())
}

/// The array type `[element; count]`, interned in the struct table.
fn array_type(
    structs: &Structs,
    element: Type,
    count: u32,
    span: Span,
) -> Result<Type, CompileError> {
    check_array_count(count, span)?;
    let existing = structs
        .borrow()
        .iter()
        .position(|def| def.element == Some(element) && def.fields.len() == count as usize);
    if let Some(index) = existing {
        return Ok(Type::Struct(index as u32));
    }
    let name = describe(element, &structs.borrow());
    let def = StructDef::array(element, &name, count);
    fits(&structs.borrow(), &def, span)?;
    let mut table = structs.borrow_mut();
    table.push(def);
    Ok(Type::Struct((table.len() - 1) as u32))
}

/// Whether a value of the struct `def`, over the types in `table`, is
/// within the bounds every value is.
pub(crate) fn fits(table: &[StructDef], def: &StructDef, span: Span) -> Result<(), CompileError> {
    let measured = entelechy_ir::measure_struct(def, &|ty| entelechy_ir::measure(table, ty));
    match entelechy_ir::too_large(measured) {
        Some(why) => Err(semantic(
            span,
            format!("`{}` is too large: {why}", def.name),
        )),
        None => Ok(()),
    }
}

/// What `[index]` takes from a type, and how many: an array's element, a
/// matrix's column, a vector's component.
fn subscript_element(ty: Type, structs: &[StructDef]) -> Option<(Type, usize)> {
    match ty {
        Type::Struct(index) => {
            let def = &structs[index as usize];
            def.element.map(|element| (element, def.fields.len()))
        }
        _ => ty
            .column()
            .map(|column| (column, ty.order().unwrap_or(0) as usize))
            .or_else(|| ty.lanes().map(|(n, lane)| (lane, n as usize))),
    }
}

/// Human-readable type for diagnostics, naming structs.
fn describe(ty: Type, structs: &[StructDef]) -> String {
    entelechy_ir::type_name(ty, structs)
}

/// Registers the record of a map's or a group's several outputs: a
/// struct named `{ color, depth }` whose fields are their elements in
/// declaration order, laid out as every backend writes an element.
fn outputs_record(manifest: &Manifest, structs: &Structs) -> Option<u32> {
    if manifest.outputs.len() < 2 || !matches!(manifest.mode, Mode::Map | Mode::Group { .. }) {
        return None;
    }
    let names: Vec<&str> = manifest
        .outputs
        .iter()
        .map(|port| port.name.as_str())
        .collect();
    let fields = manifest
        .outputs
        .iter()
        .map(|port| Field {
            name: port.name.clone(),
            ty: port.element(),
        })
        .collect();
    let mut table = structs.borrow_mut();
    table.push(StructDef::record(
        format!("{{ {} }}", names.join(", ")),
        fields,
    ));
    Some((table.len() - 1) as u32)
}

/// Lowers `kernel`. Each function lowers where it is first called, so a
/// Kernel lowers only the functions it reaches; `checked` names functions
/// lowered whether called or not, which is how a document's own functions
/// are checked once.
pub(crate) fn lower(
    kernel: &Kernel,
    id: Option<&KernelId>,
    checked: &[String],
) -> Result<Module, CompileError> {
    lower_placed(kernel, id, checked).map(|(module, _)| module)
}

/// Each function `checked` names lowered on its own, as [`lower`] checks
/// them: every fault found, each once, rather than the first.
pub(crate) fn check_each(kernel: &Kernel, checked: &[String]) -> Vec<CompileError> {
    let setup = (|| {
        let structs = structs(kernel)?;
        let aliases = aliases(kernel, &structs)?;
        let manifest = manifest(kernel, None, &structs, &aliases)?;
        Ok::<_, CompileError>((structs, aliases, manifest))
    })();
    let (structs, aliases, manifest) = match setup {
        Ok(setup) => setup,
        Err(error) => return vec![error],
    };
    let record = outputs_record(&manifest, &structs);
    let shared = match shared_of(kernel, &manifest, &structs, &aliases, record) {
        Ok(shared) => shared,
        Err(error) => return vec![error],
    };
    let checking = Builder::new(&shared, false, "", Vec::new());
    let mut faults: Vec<CompileError> = Vec::new();
    for name in checked {
        if let Err(error) = checking.function_index(name, Span::default())
            && !faults.iter().any(|seen| {
                seen.to_string() == error.to_string() && seen.declaration() == error.declaration()
            })
        {
            faults.push(error);
        }
    }
    faults
}

/// Each template `checked` names, lowered once with its Field parameters
/// bound to ports of their declared types: what a Kernel holds a
/// template to where it calls it, held here where none does. The ports
/// are a scan's memories, so a template may `put` to them, as one a scan
/// calls does; whether the caller is a scan is the caller's to hold. A
/// template with a type parameter has no type to lower with until a call
/// binds one. A fault [`check_each`] says of the Kernel itself is not
/// said again here.
pub(crate) fn check_templates(kernel: &Kernel, checked: &[String]) -> Vec<CompileError> {
    let Ok((structs, aliases, manifest)) = (|| {
        let structs = structs(kernel)?;
        let aliases = aliases(kernel, &structs)?;
        let manifest = manifest(kernel, None, &structs, &aliases)?;
        Ok::<_, CompileError>((structs, aliases, manifest))
    })() else {
        return Vec::new();
    };
    let mut faults = Vec::new();
    for declaration in &kernel.functions {
        if !checked.contains(&declaration.name.value)
            || !declaration.generics.is_empty()
            || generics::has_fn_param(declaration)
        {
            continue;
        }
        let mut ports = Vec::new();
        for (param, ty) in &declaration.args {
            if !names_value_type(ty, &structs)
                && let Ok(ty) = port_type(ty, &structs, &aliases)
            {
                ports.push(Port {
                    name: param.value.clone(),
                    ty,
                });
            }
        }
        if ports.is_empty() {
            continue;
        }
        // A scan's first input is not a memory: one of the Kernel's own
        // output's type stands before the memories, so a template sees
        // the shape a plain function is checked with.
        let mut scan = manifest.clone();
        scan.mode = Mode::Scan;
        scan.inputs = std::iter::once(Port {
            name: String::new(),
            ty: manifest.outputs[0].ty.clone(),
        })
        .chain(ports.iter().cloned())
        .collect();
        scan.memories = ports.iter().map(|port| port.name.clone()).collect();
        scan.outputs.extend(ports.iter().cloned());
        let shared = match shared_of(kernel, &scan, &structs, &aliases, None) {
            Ok(shared) => shared,
            Err(_) => return faults,
        };
        let fields = ports
            .iter()
            .enumerate()
            .map(|(index, port)| (port.name.clone(), index as u32 + 1))
            .collect();
        let name = declaration.name.value.as_str();
        if let Err(error) = lower_function(
            &shared,
            declaration,
            fields,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            name,
        ) {
            faults.push(error);
        }
    }
    faults
}

/// [`lower`], and where each value of it is written.
pub(crate) fn lower_placed(
    kernel: &Kernel,
    id: Option<&KernelId>,
    checked: &[String],
) -> Result<(Module, crate::SourcePlaces), CompileError> {
    lower_full(kernel, id, checked).map(|(module, places, _)| (module, places))
}

/// [`lower_placed`], plus every lowered function's declared `requires`/`ensures`
/// contracts for compile-time proof verification.
pub(crate) fn lower_full(
    kernel: &Kernel,
    id: Option<&KernelId>,
    checked: &[String],
) -> Result<(Module, crate::SourcePlaces, Vec<RecordedFnContract>), CompileError> {
    let structs = structs(kernel)?;
    let aliases = aliases(kernel, &structs)?;
    let manifest = manifest(kernel, id, &structs, &aliases)?;
    let record = outputs_record(&manifest, &structs);
    let shared = shared_of(kernel, &manifest, &structs, &aliases, record)?;
    {
        let checking = Builder::new(&shared, false, "", Vec::new());
        for name in checked {
            checking.function_index(name, Span::default())?;
        }
    }
    let expected = match manifest.outputs.first() {
        Some(port) => port.element(),
        None => {
            return Err(semantic(
                kernel.id.as_ref().map(|id| id.span).unwrap_or_default(),
                "kernel declares no output; add `output result: Image;`",
            ));
        }
    };
    let mut places = crate::SourcePlaces::default();
    let entry = {
        let mut builder = Builder::new(&shared, true, "compute", Vec::new());
        if let Some(carry) = &kernel.carry {
            builder.locals.push((
                carry.name.value.clone(),
                Local::Carried {
                    depth: 0,
                    ty: expected,
                    pair: None,
                    field: None,
                },
            ));
        }
        let entry_target = if matches!(manifest.mode, Mode::Scatter { .. }) {
            ExitTarget::Infer
        } else if let Some(record) = shared.record {
            ExitTarget::Known {
                ty: Type::Struct(record),
                adapt: false,
                kind: ExitKind::MultiOutput,
            }
        } else {
            ExitTarget::Known {
                ty: expected,
                adapt: true,
                kind: ExitKind::Output,
            }
        };
        let mut result = builder.block_with(&kernel.compute, entry_target)?;
        if shared.record.is_none() && !matches!(manifest.mode, Mode::Scatter { .. }) {
            result = builder.adapt(result, expected);
        }
        let mut split: Option<Vec<ValueId>> = None;
        let actual = builder.ty(result);
        if let Mode::Scatter { .. } = manifest.mode {
            result = builder.scatter_pair(result, kernel.compute.result.span)?;
        } else if let Some(record) = shared.record {
            // Several outputs: the body gives their record, and the entry
            // gives each output its field, in declaration order.
            if actual != Type::Struct(record) {
                let named: Vec<String> = manifest
                    .outputs
                    .iter()
                    .map(|port| format!("{}: ..", port.name))
                    .collect();
                return Err(semantic(
                    kernel.compute.result.span,
                    format!(
                        "a Kernel with several outputs gives them by name, `{{ {} }}`, but the body gives {}",
                        named.join(", "),
                        describe(actual, &structs.borrow())
                    ),
                ));
            }
            let results = manifest
                .outputs
                .iter()
                .enumerate()
                .map(|(position, port)| {
                    builder.emit(port.element(), Op::Extract(result, position as u32))
                })
                .collect();
            split = Some(results);
        } else if actual != expected {
            return Err(semantic(
                kernel.compute.result.span,
                format!(
                    "output `{}` needs {} per element, but the body gives {}",
                    manifest.outputs[0].name,
                    a(&describe(expected, &structs.borrow())),
                    describe(actual, &structs.borrow())
                ),
            ));
        }
        places.entry = std::mem::take(&mut builder.places);
        builder.finish(split.unwrap_or_else(|| vec![result]))?
    };
    let merge = match &kernel.merge {
        None => None,
        Some(decl) => {
            let mut builder = Builder::new(&shared, false, "merge", Vec::new());
            if decl.a.value == decl.b.value {
                return Err(semantic(
                    decl.b.span,
                    format!("`merge` names both values `{}`", decl.a.value),
                ));
            }
            builder.args.push((decl.a.value.clone(), expected));
            builder.args.push((decl.b.value.clone(), expected));
            let result = builder.block_with(
                &decl.body,
                ExitTarget::Known {
                    ty: expected,
                    adapt: true,
                    kind: ExitKind::Merge,
                },
            )?;
            let result = builder.adapt(result, expected);
            let actual = builder.ty(result);
            if actual != expected {
                return Err(semantic(
                    decl.body.result.span,
                    format!(
                        "`merge` must give {} like `compute`, but the body gives {}",
                        a(&describe(expected, &structs.borrow())),
                        describe(actual, &structs.borrow())
                    ),
                ));
            }
            places.others.push(std::mem::take(&mut builder.places));
            Some(builder.finish(vec![result])?)
        }
    };
    let init = match &kernel.carry {
        None => None,
        Some(carry) => {
            let mut builder = Builder::new(&shared, false, "init", Vec::new());
            let result = builder.value(&carry.init)?;
            let result = builder.adapt(result, expected);
            let actual = builder.ty(result);
            if actual != expected {
                return Err(semantic(
                    carry.init.span,
                    format!(
                        "`scan` carries {} like its output, but the initial value is {}",
                        a(&describe(expected, &structs.borrow())),
                        describe(actual, &structs.borrow())
                    ),
                ));
            }
            places.others.push(std::mem::take(&mut builder.places));
            Some(builder.finish(vec![result])?)
        }
    };
    let Shared {
        functions,
        places: function_places,
        fn_contracts,
        ..
    } = shared;
    places.functions = function_places.into_inner();
    let functions: Vec<Function> = functions.into_inner().into_iter().map(|(_, f)| f).collect();
    let contracts = fn_contracts.into_inner();
    let module = Module {
        manifest,
        structs: structs.into_inner(),
        functions,
        entry,
        merge,
        init,
    };
    // A group's exchanges, each where every lane reaches it alike, said
    // where the exchange is written.
    if let Some((at, why)) = entelechy_ir::group_fault(&module) {
        let span = places
            .entry
            .get(&at)
            .copied()
            .or_else(|| kernel.group.as_ref().map(|group| group.span))
            .unwrap_or_default();
        return Err(semantic(span, why));
    }
    Ok((module, places, contracts))
}

/// What every block of `kernel` resolves names against: its functions
/// registered, a function with a Field, type, const, or `fn(...)` parameter as a template.
fn shared_of<'a>(
    kernel: &'a Kernel,
    manifest: &'a Manifest,
    structs: &'a Structs,
    aliases: &'a [(String, PortType)],
    record: Option<u32>,
) -> Result<Shared<'a>, CompileError> {
    // A function with a Field, generic, or `fn(...)` parameter is a template,
    // instantiated per binding; the others lower where first called. A function
    // may call any other, whatever their order, so long as no chain of calls
    // reaches back to it.
    let mut shared = Shared {
        manifest,
        structs,
        aliases,
        functions: RefCell::new(Vec::new()),
        templates: std::collections::HashMap::new(),
        plain: std::collections::HashMap::new(),
        calls: std::cell::Cell::new(0),
        places: RefCell::new(Vec::new()),
        last_places: RefCell::new(crate::Places::new()),
        fn_contracts: RefCell::new(Vec::new()),
        last_contract: RefCell::new(None),
        lowered: RefCell::new(BTreeMap::new()),
        instances: RefCell::new(BTreeMap::new()),
        lowering: RefCell::new(Vec::new()),
        needs: RefCell::new(BTreeMap::new()),
        record,
    };
    let mut seen = BTreeSet::new();
    for (position, declaration) in kernel.functions.iter().enumerate() {
        if RESERVED_BUILTINS.contains(&declaration.name.value.as_str()) {
            return Err(semantic(
                declaration.name.span,
                format!(
                    "`{}` is a builtin of the language; a function cannot take its name (a math builtin's, like `step`, it can, and stands for it here)",
                    declaration.name.value
                ),
            ));
        }
        if !seen.insert(declaration.name.value.as_str()) {
            return Err(semantic(
                declaration.name.span,
                format!("function `{}` is defined twice", declaration.name.value),
            ));
        }
        let mut is_template = !declaration.generics.is_empty();
        for (_, ty) in &declaration.args {
            if ty.value.trim_start().starts_with("fn(") {
                if generics::parse_fn_type(&ty.value).is_none() {
                    return Err(semantic(
                        ty.span,
                        format!(
                            "`{}` is not a valid function type; write `fn(T, ...) -> U`",
                            ty.value
                        ),
                    )
                    .in_declaration(&declaration.name.value));
                }
                is_template = true;
                continue;
            }
            if generics::mentions_generic(&ty.value, &declaration.generics) {
                continue;
            }
            if !names_value_type(ty, structs) {
                port_type(ty, structs, aliases).map_err(|_| {
                    semantic(ty.span, format!("`{}` is not a type", ty.value))
                        .in_declaration(&declaration.name.value)
                })?;
                is_template = true;
            }
        }
        if is_template {
            shared
                .templates
                .insert(declaration.name.value.as_str(), (position, declaration));
        } else {
            shared
                .plain
                .insert(declaration.name.value.as_str(), (position, declaration));
        }
    }
    Ok(shared)
}

/// What every block of a Kernel resolves names against.
struct Shared<'a> {
    manifest: &'a Manifest,
    structs: &'a Structs,
    aliases: &'a [(String, PortType)],
    functions: RefCell<Vec<(String, Function)>>,
    /// Functions with a Field, generic, or `fn(...)` parameter, by their
    /// position among the Kernel's functions.
    templates: std::collections::HashMap<&'a str, (usize, &'a FnDecl)>,
    /// The other functions by name, with their position; each lowers
    /// where first called.
    plain: std::collections::HashMap<&'a str, (usize, &'a FnDecl)>,
    /// How deep the function being lowered is called, at most
    /// [`entelechy_language::MAX_NESTING`], so a chain of calls cannot exhaust
    /// the compiling thread's stack.
    calls: std::cell::Cell<usize>,
    /// Each function's places, by its index in `functions`.
    places: RefCell<Vec<crate::Places>>,
    /// The places of the function lowered last, until it is added.
    last_places: RefCell<crate::Places>,
    /// Recorded contracts for lowered functions that declare `requires`/`ensures`.
    fn_contracts: RefCell<Vec<RecordedFnContract>>,
    /// Contract of the function lowered last, until its index is assigned.
    last_contract: RefCell<Option<RecordedFnContract>>,
    /// Each plain function lowered so far, by position, to its index in
    /// `functions`.
    lowered: RefCell<BTreeMap<usize, u32>>,
    /// Instantiated templates by binding, to function index.
    instances: RefCell<BTreeMap<Instance, u32>>,
    /// The functions being lowered, the outermost first: a call to one of
    /// them is a chain of calls back to it, which a Kernel, having no
    /// stack, cannot make.
    lowering: RefCell<Vec<String>>,
    /// What each function needs, by its index in `functions`: each
    /// capability with the builtin that needs it, checked where a
    /// Kernel's own code calls the function.
    needs: RefCell<BTreeMap<u32, Vec<(Capability, String)>>>,
    /// The record of a map's several outputs, which `{ name: .., ... }`
    /// builds and `compute` gives.
    record: Option<u32>,
}

/// Lowers a function body. `fields` binds a template's Field parameters
/// to input ports; `generics`/`consts`/`fn_args` bind type, const, and
/// compile-time higher-order function parameters; `extra_args` supplies
/// caller-captured values for inlined lambdas; `name` names the result.
#[allow(clippy::too_many_arguments)]
fn lower_function(
    shared: &Shared<'_>,
    declaration: &FnDecl,
    fields: Vec<(String, u32)>,
    generics: Vec<(String, Type)>,
    consts: Vec<(String, u32)>,
    fn_args: Vec<(String, generics::FnArgBinding)>,
    extra_args: Vec<(String, Type)>,
    name: &str,
) -> Result<(Function, Vec<(Capability, String)>), CompileError> {
    // A function lowers where first called, inside its caller's lowering.
    let depth = shared.calls.get() + 1;
    if depth > entelechy_language::MAX_NESTING {
        return Err(semantic(
            declaration.name.span,
            format!(
                "calls nest more than {} deep to reach `{}`; a chain of calls that long is a loop",
                entelechy_language::MAX_NESTING,
                declaration.name.value
            ),
        ));
    }
    shared.calls.set(depth);
    shared
        .lowering
        .borrow_mut()
        .push(declaration.name.value.clone());
    let lowered = lower_function_body(
        shared,
        declaration,
        fields,
        generics,
        consts,
        fn_args,
        extra_args,
        name,
    )
    .map_err(|error| error.in_declaration(&declaration.name.value));
    shared.lowering.borrow_mut().pop();
    shared.calls.set(depth - 1);
    lowered
}

#[allow(clippy::too_many_arguments)]
fn lower_function_body(
    shared: &Shared<'_>,
    declaration: &FnDecl,
    fields: Vec<(String, u32)>,
    generics: Vec<(String, Type)>,
    consts: Vec<(String, u32)>,
    fn_args: Vec<(String, generics::FnArgBinding)>,
    extra_args: Vec<(String, Type)>,
    name: &str,
) -> Result<(Function, Vec<(Capability, String)>), CompileError> {
    let structs = shared.structs;
    let mut builder = Box::new(Builder::new(shared, false, name, fields));
    builder.needs = Some(RefCell::new(Vec::new()));
    builder.type_env = generics.into_iter().collect();
    builder.const_env = consts.into_iter().collect();
    builder.fn_args = fn_args.into_iter().collect();
    for (param_name, ty) in &declaration.args {
        if builder
            .fields
            .iter()
            .any(|(field, _)| field == &param_name.value)
            || builder.fn_args.contains_key(&param_name.value)
        {
            continue;
        }
        let ty = builder.resolve_type(ty)?;
        if builder
            .args
            .iter()
            .any(|(existing, _)| existing == &param_name.value)
        {
            return Err(semantic(
                param_name.span,
                format!("argument `{}` is declared twice", param_name.value),
            ));
        }
        builder.args.push((param_name.value.clone(), ty));
    }
    let declared_arg_names: Vec<String> = builder.args.iter().map(|(n, _)| n.clone()).collect();
    for (cap_name, cap_ty) in extra_args {
        builder.args.push((cap_name, cap_ty));
    }
    let ret = match builder.resolve_type(&declaration.ret) {
        Ok(ty) => ty,
        Err(err) => {
            if declaration
                .generics
                .iter()
                .any(|parameter| parameter.value == declaration.ret.value)
                && !builder.type_env.contains_key(&declaration.ret.value)
            {
                return Err(semantic(
                    declaration.ret.span,
                    format!(
                        "`{}` returns `{}`, which no argument binds; a type parameter is bound by an argument's type",
                        declaration.name.value, declaration.ret.value
                    ),
                ));
            }
            return Err(err);
        }
    };
    let result = builder.block_with(
        &declaration.body,
        ExitTarget::Known {
            ty: ret,
            adapt: true,
            kind: ExitKind::Function,
        },
    )?;
    let result = builder.adapt(result, ret);
    let actual = builder.ty(result);
    if actual != ret {
        return Err(semantic(
            declaration.body.result.span,
            format!(
                "function `{}` returns {} but the body gives {}",
                declaration.name.value,
                describe(ret, &structs.borrow()),
                describe(actual, &structs.borrow())
            ),
        ));
    }
    // Type-check `requires` / `ensures` contract clauses in scratch buffers and
    // roll them back so zero contract code enters the runtime IR.
    if !declaration.requires.is_empty() || !declaration.ensures.is_empty() {
        for (_, cond) in &declaration.requires {
            let mark = builder.types.len();
            builder.buffers.push(Vec::new());
            let checked = builder.value(cond);
            builder.buffers.pop();
            let id = match checked {
                Ok(id) => id,
                Err(err) => {
                    builder.forget_from(mark);
                    return Err(err);
                }
            };
            let cond_ty = builder.ty(id);
            builder.forget_from(mark);
            if cond_ty != Type::Bool {
                return Err(semantic(
                    cond.span,
                    format!(
                        "`requires` clause must be a Bool, found {}",
                        describe(cond_ty, &structs.borrow())
                    ),
                ));
            }
        }
        for (_, cond) in &declaration.ensures {
            let mark = builder.types.len();
            builder.buffers.push(Vec::new());
            let start = builder.locals.len();
            builder.scopes.push(start);
            builder.bound.push(BTreeSet::new());
            builder
                .locals
                .push(("result".to_owned(), Local::Value(result)));
            let checked = builder.value(cond);
            builder.scopes.pop();
            builder.bound.pop();
            builder.locals.truncate(start);
            builder.buffers.pop();
            let id = match checked {
                Ok(id) => id,
                Err(err) => {
                    builder.forget_from(mark);
                    return Err(err);
                }
            };
            let cond_ty = builder.ty(id);
            builder.forget_from(mark);
            if cond_ty != Type::Bool {
                return Err(semantic(
                    cond.span,
                    format!(
                        "`ensures` clause must be a Bool, found {}",
                        describe(cond_ty, &structs.borrow())
                    ),
                ));
            }
        }
        shared.last_contract.replace(Some(RecordedFnContract {
            fn_index: 0,
            name: name.to_owned(),
            arg_names: declared_arg_names,
            requires: declaration
                .requires
                .iter()
                .map(|(s, _)| s.clone())
                .collect(),
            ensures: declaration.ensures.iter().map(|(s, _)| s.clone()).collect(),
        }));
    } else {
        shared.last_contract.replace(None);
    }
    let needs = builder
        .needs
        .take()
        .map(RefCell::into_inner)
        .unwrap_or_default();
    // The function's places, taken by whoever adds it to `functions`.
    shared
        .last_places
        .replace(std::mem::take(&mut builder.places));
    Ok((builder.finish(vec![result])?, needs))
}

/// A template instance: its name, the input ports bound to its Field
/// parameters, its type parameters, its const integer parameters, and its
/// higher-order function argument keys.
type Instance = (String, Vec<u32>, Vec<String>, Vec<u32>, Vec<String>);

/// Where an enclosing block's result is headed, for error wording when a
/// nested early-exit path gives the wrong type.
#[derive(Clone, Copy)]
pub(super) enum ExitKind {
    Function,
    Output,
    MultiOutput,
    Merge,
    Loop,
    Inferred,
}

/// What a block's early-exit values are lowered against.
#[derive(Clone, Copy)]
pub(super) enum ExitTarget {
    /// Known block result type (`fn`, `compute`, `scan`, `prefix`, `group`,
    /// `merge`, or a non-breaking `loop` body).
    Known {
        ty: Type,
        adapt: bool,
        kind: ExitKind,
    },
    /// A `loop` body that may `break`, yielding `(carried, stopped)`.
    Break { carried: Type, pair: Type },
    /// A statement `loop count [until cond] { ... }` body yielding packed
    /// mutated outer `var` values (and optional `stopped: Bool`).
    StmtLoop,
    /// A block whose result type is inferred from its own leaves (`scatter`,
    /// `if`-expression arm, `match` arm, or `[each ...]`).
    Infer,
}

/// What a name resolves to inside a block.
#[derive(Clone)]
enum Local {
    Value(ValueId),
    /// A mutable SSA local variable bound by `var`.
    Var(ValueId),
    /// The carried value of the loop that introduced the name.
    Carried {
        depth: usize,
        ty: Type,
        /// For a loop that may `break`: the struct of the value and
        /// whether it stopped; the name is its first field.
        pair: Option<Type>,
        /// For multi-carry `loop count with (a = ..., b = ...)`: the field
        /// index inside the carried tuple and the tuple's type.
        field: Option<(u32, Type)>,
    },
}

struct Builder<'a> {
    manifest: &'a Manifest,
    shared: &'a Shared<'a>,
    is_entry: bool,
    /// In a function's body, what it needs, each capability with the
    /// builtin that needs it; a Kernel's own code needs its `requires`.
    needs: Option<RefCell<Vec<(Capability, String)>>>,
    name: String,
    args: Vec<(String, Type)>,
    /// Field parameters bound to input ports, for a template's instance.
    fields: Vec<(String, u32)>,
    /// Generic type parameters bound in this function instance (`T` -> `Type::Float`).
    type_env: std::collections::HashMap<String, Type>,
    /// Generic const integer parameters bound in this function instance (`N` -> `4`).
    const_env: std::collections::HashMap<String, u32>,
    /// Higher-order compile-time `fn(...) -> ...` parameters bound in this instance.
    fn_args: std::collections::HashMap<String, generics::FnArgBinding>,
    /// Visible bindings, innermost last.
    locals: Vec<(String, Local)>,
    /// Minimum index in `locals` that an assignment may mutate; bumped when
    /// entering pure expression contexts so outer `var`s cannot be mutated there.
    var_floor: usize,
    /// Active statement loop context when lowering a `StmtLoop` body.
    stmt_loop: Option<ssa::StmtLoopCtx>,
    /// Index into `locals` where each open block scope starts.
    scopes: Vec<usize>,
    /// The names bound in each open block scope, so a repeated name in
    /// one block is found in logarithmic time.
    bound: Vec<BTreeSet<String>>,
    /// Instruction buffers, one per open block; the last is current.
    buffers: Vec<Vec<Instruction>>,
    /// Type of every emitted value by id.
    types: Vec<Type>,
    /// Carried types of enclosing loops, innermost last.
    loops: Vec<Type>,
    /// Open `[each ...]` builders: the element's position where the
    /// body is written out per element (`None` where it runs once per
    /// element) and the loop depth at the builder, so `index()` is the
    /// builder's position unless a loop opened since.
    each: Vec<(Option<u32>, usize)>,
    /// Every `let`, in source order, with its value: what a trace shows.
    bindings: Vec<(ValueId, String)>,
    /// Unnamed numbers written without a width, exact (a float as a
    /// `Double`, an integer as a `Long`) until they meet a width.
    literals: std::collections::HashMap<u32, entelechy_ir::Number>,
    /// Unnamed vectors, matrices and arrays of written numbers alone;
    /// each takes the kind it meets as a whole.
    aggregates: BTreeSet<u32>,
    /// Written integers a division truncated (`1 / 2`); a float or
    /// double refuses them.
    truncated: BTreeSet<u32>,
    /// Written numbers past the largest `Float`, where each is written;
    /// one still a `Float` when the function is finished is refused.
    too_large: std::collections::HashMap<u32, Span>,
    /// Where each value is written in the source.
    places: crate::Places,
}

impl<'a> Builder<'a> {
    fn new(shared: &'a Shared<'a>, is_entry: bool, name: &str, fields: Vec<(String, u32)>) -> Self {
        Self {
            manifest: shared.manifest,
            shared,
            is_entry,
            needs: None,
            name: name.to_owned(),
            args: Vec::new(),
            fields,
            type_env: std::collections::HashMap::new(),
            const_env: std::collections::HashMap::new(),
            fn_args: std::collections::HashMap::new(),
            locals: Vec::new(),
            var_floor: 0,
            stmt_loop: None,
            scopes: vec![0],
            bound: vec![BTreeSet::new()],
            buffers: vec![Vec::new()],
            types: Vec::new(),
            loops: Vec::new(),
            each: Vec::new(),
            bindings: Vec::new(),
            literals: std::collections::HashMap::new(),
            aggregates: BTreeSet::new(),
            truncated: BTreeSet::new(),
            too_large: std::collections::HashMap::new(),
            places: crate::Places::new(),
        }
    }

    /// Resolves a written type string in the current generic scope (`type_env`
    /// and `const_env`), monomorphizing generic structs and enums on demand.
    pub(super) fn resolve_type(&self, ty: &Spanned<String>) -> Result<Type, CompileError> {
        if self.type_env.is_empty() && self.const_env.is_empty() {
            return resolve_type(ty, self.shared.structs);
        }
        let type_names: std::collections::HashMap<String, String> = self
            .type_env
            .iter()
            .map(|(k, v)| (k.clone(), self.describe(*v)))
            .collect();
        let sub = generics::substitute_type(&ty.value, &type_names, &self.const_env);
        resolve_type(
            &Spanned {
                value: sub,
                span: ty.span,
            },
            self.shared.structs,
        )
    }

    /// Resolves a payloaded enum name (plain or generic like `Option<T>`) in
    /// the current generic scope, monomorphizing on demand and surfacing real
    /// instantiation errors (such as recursive generic enums).
    pub(super) fn resolve_adt(
        &self,
        name: &Spanned<String>,
    ) -> Result<Option<AdtDef>, CompileError> {
        if let Some(adt) = self.shared.structs.adt(&name.value) {
            return Ok(Some(adt));
        }
        let is_generic_adt = generics::split_generic_type(&name.value)
            .is_some_and(|(base, _)| self.shared.structs.generic_adts.borrow().contains_key(base));
        if is_generic_adt {
            if let Type::Struct(idx) = self.resolve_type(name)? {
                return Ok(self.shared.structs.adt_by_struct(idx));
            }
            return Ok(None);
        }
        if name.value.contains('<') || self.type_env.contains_key(&name.value) {
            QUIET.set(true);
            let res = self.resolve_type(name);
            QUIET.set(false);
            if let Ok(Type::Struct(idx)) = res {
                return Ok(self.shared.structs.adt_by_struct(idx));
            }
        }
        Ok(None)
    }

    /// Resolves an `ArrayCount` literal or `const N` parameter in scope.
    pub(super) fn resolve_array_count(
        &self,
        count: &Spanned<entelechy_language::ArrayCount>,
    ) -> Result<u32, CompileError> {
        match &count.value {
            entelechy_language::ArrayCount::Literal(n) => Ok(*n),
            entelechy_language::ArrayCount::Const(name) => {
                self.const_env.get(name).copied().ok_or_else(|| {
                    semantic(
                        count.span,
                        format!("`{name}` is not a `const` generic parameter in scope"),
                    )
                })
            }
        }
    }

    /// A scalar converted to `kind` when it differs, as a constructor
    /// converts a component.
    fn converted(&mut self, id: ValueId, kind: Type) -> ValueId {
        let from = self.ty(id);
        if from == kind {
            return id;
        }
        let intrinsic = match kind {
            Type::Float => Intrinsic::ToFloat,
            Type::Int => Intrinsic::ToInt,
            Type::Double => Intrinsic::ToDouble,
            _ => Intrinsic::ToLong,
        };
        self.emit(kind, Op::Intrinsic(intrinsic, vec![id]))
    }

    fn finish(mut self, results: Vec<ValueId>) -> Result<Function, CompileError> {
        // A written number past the largest `Float` that stayed one.
        let mut large: Vec<(u32, Span)> = self
            .too_large
            .iter()
            .map(|(id, span)| (*id, *span))
            .collect();
        large.sort_by_key(|(_, span)| (span.line, span.column));
        for (id, _) in large {
            self.refuse_large(ValueId(id))?;
        }
        let body = self.buffers.pop().unwrap_or_default();
        Ok(Function {
            name: self.name,
            args: self.args.into_iter().map(|(_, ty)| ty).collect(),
            body,
            results,
            bindings: self.bindings,
        })
    }

    /// Fixes a written value's width as it stands: it is no longer
    /// retyped by what it meets.
    fn fix_width(&mut self, id: ValueId) -> Result<(), CompileError> {
        self.refuse_large(id)?;
        self.literals.remove(&id.0);
        self.aggregates.remove(&id.0);
        self.truncated.remove(&id.0);
        Ok(())
    }

    /// Refuses a written number past the largest `Float` that is a
    /// `Float`.
    fn refuse_large(&self, id: ValueId) -> Result<(), CompileError> {
        let (Some(span), Some(entelechy_ir::Number::Double(written))) =
            (self.too_large.get(&id.0), self.literals.get(&id.0))
        else {
            return Ok(());
        };
        if self.types[id.0 as usize] != Type::Float {
            return Ok(());
        }
        Err(semantic(
            *span,
            format!(
                "`{written:e}` is past the largest `Float`; write it as a `Double`, `{written:e}d`"
            ),
        ))
    }

    /// Reserves the next value id; `place` emits into it.
    /// Forgets the values from `mark` on, lowered and set aside.
    fn forget_from(&mut self, mark: usize) {
        let kept = |id: u32| (id as usize) < mark;
        self.types.truncate(mark);
        self.literals.retain(|id, _| kept(*id));
        self.aggregates.retain(|id| kept(*id));
        self.truncated.retain(|id| kept(*id));
        self.too_large.retain(|id, _| kept(*id));
        self.places.retain(|id, _| kept(id.0));
        self.bindings.retain(|(id, _)| kept(id.0));
    }

    fn reserve(&mut self, ty: Type) -> ValueId {
        self.types.push(ty);
        ValueId((self.types.len() - 1) as u32)
    }

    fn place(&mut self, id: ValueId, ty: Type, op: Op) -> ValueId {
        self.types[id.0 as usize] = ty;
        if let Op::Construct(parts) = &op
            && !matches!(ty, Type::Struct(index) if !self.structs()[index as usize].is_array())
            && parts.iter().all(|part| self.is_written(*part))
        {
            self.aggregates.insert(id.0);
        }
        self.buffers
            .last_mut()
            .expect("a block is open")
            .push(Instruction { id, ty, op });
        id
    }

    fn emit(&mut self, ty: Type, op: Op) -> ValueId {
        let id = self.reserve(ty);
        self.place(id, ty, op)
    }

    fn ty(&self, id: ValueId) -> Type {
        self.types[id.0 as usize]
    }

    /// A scatter's pair, from the body or `emit`: a struct of an address
    /// into the target and a value of its element. An integer address is
    /// converted to float, exact for every Field coordinate.
    fn scatter_pair(&mut self, pair: ValueId, span: Span) -> Result<ValueId, CompileError> {
        let Mode::Scatter { base, .. } = self.manifest.mode else {
            return Ok(pair);
        };
        let expected = self.manifest.outputs[0].element();
        let actual = self.ty(pair);
        let mut pair = pair;
        let target = &self.manifest.inputs[base as usize];
        let address = target.ty.index_type();
        let table = self.shared.structs.borrow();
        let fields = match actual {
            Type::Struct(index) if !table[index as usize].is_array() => {
                Some(&table[index as usize].fields)
            }
            _ => None,
        };
        let well_formed = fields.is_some_and(|fields| {
            fields.len() == 2 && fields[0].ty == address && fields[1].ty == expected
        });
        // An integer address, such as `IVec2` into a grid.
        let integer_address = fields.is_some_and(|fields| {
            fields.len() == 2
                && fields[0].ty.other_kind() == Some(address)
                && fields[1].ty == expected
        });
        if integer_address {
            let integer = fields.map(|fields| fields[0].ty).unwrap_or(address);
            let name = format!(
                "({}, {})",
                describe(address, &table),
                describe(expected, &table)
            );
            let existing = table.iter().position(|def| def.name == name);
            drop(table);
            let normal = match existing {
                Some(index) => Type::Struct(index as u32),
                None => {
                    let mut table = self.shared.structs.borrow_mut();
                    table.push(StructDef::record(
                        name,
                        vec![
                            Field {
                                name: "address".into(),
                                ty: address,
                            },
                            Field {
                                name: "value".into(),
                                ty: expected,
                            },
                        ],
                    ));
                    Type::Struct((table.len() - 1) as u32)
                }
            };
            let at = self.emit(integer, Op::Extract(pair, 0));
            let at = self.emit(address, Op::Intrinsic(Intrinsic::ToFloat, vec![at]));
            let value = self.emit(expected, Op::Extract(pair, 1));
            pair = self.emit(normal, Op::Construct(vec![at, value]));
        } else if !well_formed {
            // A struct given is shown with its fields' types.
            let given = match fields {
                Some(fields) => format!(
                    "{} {{ {} }}",
                    describe(actual, &table),
                    fields
                        .iter()
                        .map(|f| format!("{}: {}", f.name, describe(f.ty, &table)))
                        .collect::<Vec<_>>()
                        .join(", ")
                ),
                None => describe(actual, &table),
            };
            return Err(semantic(
                span,
                format!(
                    "a scatter into `{}` gives a struct of two fields per element, an address ({}) and a value ({}), but the body gives {given}",
                    target.name,
                    describe(address, &table),
                    describe(expected, &table),
                ),
            ));
        }
        Ok(pair)
    }

    fn describe(&self, ty: Type) -> String {
        describe(ty, &self.structs())
    }

    /// Reads the current loop's carried value, or its field when the loop
    /// carries a tuple or may `break`.
    pub(super) fn read_carried(
        &mut self,
        ty: Type,
        pair: Option<Type>,
        field: Option<(u32, Type)>,
    ) -> ValueId {
        match (pair, field) {
            (None, None) => self.emit(ty, Op::Carried),
            (Some(pair), None) => {
                let carried = self.emit(pair, Op::Carried);
                self.emit(ty, Op::Extract(carried, 0))
            }
            (None, Some((idx, tuple_ty))) => {
                let carried = self.emit(tuple_ty, Op::Carried);
                self.emit(ty, Op::Extract(carried, idx))
            }
            (Some(pair), Some((idx, tuple_ty))) => {
                let carried = self.emit(pair, Op::Carried);
                let tuple = self.emit(tuple_ty, Op::Extract(carried, 0));
                self.emit(ty, Op::Extract(tuple, idx))
            }
        }
    }

    /// The struct a loop with a `break` carries, `(value, stopped)`,
    /// made once per value type.
    pub(super) fn pair_type(&self, value: Type) -> Type {
        let name = format!("({}, stopped)", self.describe(value));
        if let Some(index) = self.shared.structs.find(&name) {
            return Type::Struct(index);
        }
        let mut table = self.shared.structs.borrow_mut();
        table.push(StructDef::record(
            name,
            vec![
                Field {
                    name: "value".into(),
                    ty: value,
                },
                Field {
                    name: "stopped".into(),
                    ty: Type::Bool,
                },
            ],
        ));
        Type::Struct((table.len() - 1) as u32)
    }

    /// The struct a partial-exit statement `if` yields, `(value, exited)`,
    /// made once per value type.
    pub(super) fn exit_pair_type(&self, value: Type) -> Type {
        let name = format!("({}, exited)", self.describe(value));
        if let Some(index) = self.shared.structs.find(&name) {
            return Type::Struct(index);
        }
        let mut table = self.shared.structs.borrow_mut();
        table.push(StructDef::record(
            name,
            vec![
                Field {
                    name: "value".into(),
                    ty: value,
                },
                Field {
                    name: "exited".into(),
                    ty: Type::Bool,
                },
            ],
        ));
        Type::Struct((table.len() - 1) as u32)
    }

    /// Emits a zero placeholder value of `ty`, never emitting a constant
    /// record (which the IR forbids). Arrays reuse one zero element.
    pub(super) fn zero_value(&mut self, ty: Type) -> ValueId {
        match ty {
            Type::Struct(index) => {
                let (element, fields) = {
                    let table = self.structs();
                    let def = &table[index as usize];
                    (
                        def.element.map(|elem| (elem, def.fields.len())),
                        def.fields.iter().map(|f| f.ty).collect::<Vec<_>>(),
                    )
                };
                if let Some((elem, count)) = element {
                    let zero = self.zero_value(elem);
                    return self.emit(ty, Op::Construct(vec![zero; count]));
                }
                let parts = fields
                    .into_iter()
                    .map(|field| self.zero_value(field))
                    .collect();
                self.emit(ty, Op::Construct(parts))
            }
            other => {
                let value = { entelechy_ir::template(other, &self.structs()) };
                self.emit(other, Op::Const(value))
            }
        }
    }

    /// Diagnostic when a path inside a partial-exit block yields `actual`
    /// instead of `expected`.
    pub(super) fn exit_type_error(
        &self,
        span: Span,
        expected: Type,
        actual: Type,
        kind: ExitKind,
    ) -> CompileError {
        let message = match kind {
            ExitKind::Function => format!(
                "function `{}` returns {} but this path gives {}",
                self.name,
                self.describe(expected),
                self.describe(actual)
            ),
            ExitKind::Output => format!(
                "output `{}` needs {} per element, but this path gives {}",
                self.manifest.outputs[0].name,
                a(&self.describe(expected)),
                self.describe(actual)
            ),
            ExitKind::MultiOutput => {
                let named: Vec<String> = self
                    .manifest
                    .outputs
                    .iter()
                    .map(|port| format!("{}: ..", port.name))
                    .collect();
                format!(
                    "a Kernel with several outputs gives them by name, `{{ {} }}`, but this path gives {}",
                    named.join(", "),
                    self.describe(actual)
                )
            }
            ExitKind::Merge => format!(
                "`merge` must give {} like `compute`, but this path gives {}",
                a(&self.describe(expected)),
                self.describe(actual)
            ),
            ExitKind::Loop => format!(
                "loop carries {} but this path gives {}",
                self.describe(expected),
                self.describe(actual)
            ),
            ExitKind::Inferred => format!(
                "`if` branches give {} and {}; they must agree",
                self.describe(expected),
                self.describe(actual)
            ),
        };
        semantic(span, message)
    }

    /// The struct table, borrowed for the Kernel's lifetime so a value
    /// read through it may be emitted at once.
    fn structs(&self) -> std::cell::Ref<'a, Vec<StructDef>> {
        self.shared.structs.borrow()
    }

    /// The array type `[element; count]`.
    fn array_type(&self, element: Type, count: u32, span: Span) -> Result<Type, CompileError> {
        array_type(self.shared.structs, element, count, span)
    }

    /// Lowers a block into a fresh buffer and returns it with its result.
    fn nested(&mut self, block: &Block) -> Result<IrBlock, CompileError> {
        self.nested_with(block, ExitTarget::Infer)
    }

    /// Lowers a block into a fresh buffer against `target`.
    pub(super) fn nested_with(
        &mut self,
        block: &Block,
        target: ExitTarget,
    ) -> Result<IrBlock, CompileError> {
        self.buffers.push(Vec::new());
        let result = self.block_with(block, target);
        let body = self.buffers.pop().expect("the nested buffer is open");
        Ok(IrBlock {
            body,
            result: result?,
        })
    }

    /// Lowers a single expression as a block (for `else if` and `until`).
    fn nested_expr(&mut self, expr: &Expr) -> Result<IrBlock, CompileError> {
        self.buffers.push(Vec::new());
        let result = self.value(expr);
        let body = self.buffers.pop().expect("the nested buffer is open");
        Ok(IrBlock {
            body,
            result: result?,
        })
    }

    fn block(&mut self, block: &Block) -> Result<ValueId, CompileError> {
        self.block_with(block, ExitTarget::Infer)
    }

    pub(super) fn block_with(
        &mut self,
        block: &Block,
        target: ExitTarget,
    ) -> Result<ValueId, CompileError> {
        self.scoped(block, |builder, result| builder.tail(result, target))
    }

    /// Lowers a block's bindings in their own scope, then its result
    /// through `result`, since a loop body's result may `break`.
    pub(super) fn scoped<F>(&mut self, block: &Block, result: F) -> Result<ValueId, CompileError>
    where
        F: FnOnce(&mut Self, &Expr) -> Result<ValueId, CompileError>,
    {
        self.scopes.push(self.locals.len());
        self.bound.push(BTreeSet::new());
        let lowered = (|| {
            for (name, value) in &block.lets {
                // A statement for its effect or SSA mutation: `var`, assignment,
                // statement `if` / `match` / `loop`, `put(...)`, or `let _ = ...`.
                if name.value == "_" {
                    self.lower_stmt(value)?;
                    continue;
                }
                if self
                    .bound
                    .last()
                    .expect("a scope is open")
                    .contains(&name.value)
                {
                    return Err(semantic(
                        name.span,
                        format!(
                            "`{}` is already bound in this block; bindings are immutable",
                            name.value
                        ),
                    ));
                }
                let id = self.value(value)?;
                // A name fixes a number's width: every use sees one value.
                self.fix_width(id)?;
                if name.value != "_" {
                    self.bindings.push((id, name.value.clone()));
                }
                self.bound
                    .last_mut()
                    .expect("a scope is open")
                    .insert(name.value.clone());
                self.locals.push((name.value.clone(), Local::Value(id)));
            }
            result(self, &block.result)
        })();
        let start = self.scopes.pop().expect("a scope is open");
        self.bound.pop();
        self.locals.truncate(start);
        lowered
    }

    /// Whether `name` is bound here: a local, an argument, a const generic, or a parameter.
    fn binds(&self, name: &str) -> bool {
        self.locals.iter().any(|(local, _)| local == name)
            || self.args.iter().any(|(arg, _)| arg == name)
            || self.const_env.contains_key(name)
            || self.manifest.params.iter().any(|param| param.name == name)
    }

    /// Whether `name` is a local value, function argument, or const generic
    /// that a lambda must capture from its enclosing lexical scope.
    fn binds_capture(&self, name: &str) -> bool {
        self.locals.iter().any(|(local, _)| local == name)
            || self.args.iter().any(|(arg, _)| arg == name)
            || self.const_env.contains_key(name)
    }

    fn name(&mut self, name: &str, span: Span) -> Result<ValueId, CompileError> {
        if let Some((_, local)) = self.locals.iter().rev().find(|(local, _)| local == name) {
            return match local.clone() {
                Local::Value(id) | Local::Var(id) => Ok(id),
                Local::Carried {
                    depth,
                    ty,
                    pair,
                    field,
                } => {
                    if depth != self.loops.len() {
                        return Err(semantic(
                            span,
                            format!(
                                "`{name}` is carried by an outer loop; pass it through this loop's carried value"
                            ),
                        ));
                    }
                    Ok(self.read_carried(ty, pair, field))
                }
            };
        }
        if let Some(index) = self.args.iter().position(|(arg, _)| arg == name) {
            let ty = self.args[index].1;
            return Ok(self.emit(ty, Op::Arg(index as u32)));
        }
        if let Some(&val) = self.const_env.get(name) {
            return Ok(self.emit(Type::Int, Op::Const(entelechy_ir::Value::Int(val as i32))));
        }
        if let Some(index) = self.manifest.params.iter().position(|p| p.name == name) {
            let ty = self.manifest.params[index].ty;
            return Ok(self.emit(ty, Op::Param(index as u32)));
        }
        if self.manifest.inputs.iter().any(|input| input.name == name) {
            return Err(semantic(
                span,
                format!(
                    "`{name}` is an input port; read it with sample({name}), fetch({name}, coord), size({name}), at({name}, i) or count({name})"
                ),
            ));
        }
        if self
            .manifest
            .outputs
            .iter()
            .any(|output| output.name == name)
        {
            return Err(semantic(
                span,
                format!("`{name}` is the output; produce it with `return`"),
            ));
        }
        // Every name in reach, for a near-miss suggestion.
        let known: Vec<&str> = self
            .locals
            .iter()
            .map(|(local, _)| local.as_str())
            .chain(self.args.iter().map(|(arg, _)| arg.as_str()))
            .chain(self.const_env.keys().map(String::as_str))
            .chain(self.manifest.params.iter().map(|p| p.name.as_str()))
            .chain(self.manifest.inputs.iter().map(|port| port.name.as_str()))
            .collect();
        Err(semantic(
            span,
            format!(
                "`{name}` is not defined{}",
                entelechy_language::did_you_mean(name, known)
            ),
        ))
    }

    /// Calls a template: binds Field parameters, structurally unifies generic
    /// type and `const N` parameters, and specializes compile-time higher-order
    /// `fn(...) -> ...` parameters (named functions or lexically capturing
    /// non-escaping lambdas) into plain IR `Op::Call`.
    fn instantiate(
        &mut self,
        template: &FnDecl,
        args: &[Expr],
        span: Span,
    ) -> Result<ValueId, CompileError> {
        let name = template.name.value.as_str();
        self.arity(name, args, template.args.len(), span)?;
        let (type_params, const_params) = generics::split_generic_params(&template.generics);

        let mut fields = Vec::new();
        let mut indices = Vec::new();
        let mut values = Vec::new();
        let mut type_env: std::collections::HashMap<String, Type> =
            std::collections::HashMap::new();
        let mut const_env: std::collections::HashMap<String, u32> =
            std::collections::HashMap::new();
        let mut deferred_fn_args: Vec<(&Spanned<String>, &Spanned<String>, &Expr)> = Vec::new();

        // Pass 1: Bind all value and Field parameters so input generic type/const
        // parameters are known before checking higher-order `fn(...) -> ...` args.
        for ((param, ty), arg) in template.args.iter().zip(args) {
            if ty.value.trim_start().starts_with("fn(") {
                deferred_fn_args.push((param, ty, arg));
                continue;
            }
            if generics::mentions_generic(&ty.value, &template.generics) {
                let id = self.value(arg)?;
                self.fix_width(id)?;
                let actual = self.ty(id);
                generics::unify_type_pattern(
                    name,
                    &ty.value,
                    actual,
                    &type_params,
                    &const_params,
                    &mut type_env,
                    &mut const_env,
                    self.shared.structs,
                    arg.span,
                )?;
                values.push(id);
                continue;
            }
            match resolve_type(ty, self.shared.structs) {
                Ok(expected) => {
                    let id = self.value(arg)?;
                    let id = self.adapt(id, expected);
                    if self.ty(id) != expected {
                        return Err(semantic(
                            arg.span,
                            format!(
                                "`{name}` expects {} here, found {}",
                                self.describe(expected),
                                self.describe(self.ty(id))
                            ),
                        ));
                    }
                    values.push(id);
                }
                Err(_) => {
                    let declared = port_type(ty, self.shared.structs, self.shared.aliases)?;
                    let (index, port) = self.input_index(arg, name)?;
                    if port.ty.shape != declared.shape || port.ty.schema != declared.schema {
                        return Err(semantic(
                            arg.span,
                            format!(
                                "`{name}` expects {} for `{}`, but `{}` is {}",
                                ty.value,
                                param.value,
                                port.name,
                                entelechy_ir::port_type_name(&port.ty, &self.structs())
                            ),
                        ));
                    }
                    fields.push((param.value.clone(), index));
                    indices.push(index);
                }
            }
        }

        // Pass 2: Resolve higher-order `fn(P0, ...) -> R` arguments (named
        // functions, forwarded `fn` params, or non-escaping capturing lambdas).
        let mut fn_args: Vec<(String, generics::FnArgBinding)> = Vec::new();
        let mut fn_arg_keys: Vec<String> = Vec::new();
        let mut extra_args: Vec<(String, Type)> = Vec::new();

        for (param, ty, arg) in deferred_fn_args {
            let Some((param_pats, ret_pat)) = generics::parse_fn_type(&ty.value) else {
                return Err(semantic(
                    ty.span,
                    format!("`{}` is not a valid function type", ty.value),
                ));
            };
            // Resolve parameter types of `fn(P0, ...) -> R` using Pass-1 bindings
            // (and optional explicit lambda parameter annotations).
            let mut fn_param_tys = Vec::with_capacity(param_pats.len());
            for (pi, p_pat) in param_pats.iter().enumerate() {
                if let ExprKind::Lambda { params, .. } = &arg.kind
                    && let Some((_, Some(ann))) = params.get(pi)
                {
                    let ann_ty = self.resolve_type(ann)?;
                    generics::unify_type_pattern(
                        name,
                        p_pat,
                        ann_ty,
                        &type_params,
                        &const_params,
                        &mut type_env,
                        &mut const_env,
                        self.shared.structs,
                        ann.span,
                    )?;
                }
                let type_names: std::collections::HashMap<String, String> = type_env
                    .iter()
                    .map(|(k, v)| (k.clone(), self.describe(*v)))
                    .collect();
                let sub = generics::substitute_type(p_pat, &type_names, &const_env);
                let resolved = resolve_type(
                    &Spanned {
                        value: sub,
                        span: arg.span,
                    },
                    self.shared.structs,
                )
                .map_err(|_| {
                    semantic(
                        arg.span,
                        format!(
                            "`{name}` cannot infer `{p_pat}` for `{}`; annotate the lambda parameter or pass a typed argument",
                            param.value
                        ),
                    )
                })?;
                fn_param_tys.push(resolved);
            }

            let (binding, key, probed_ret) = match &arg.kind {
                ExprKind::Name(fn_name) => {
                    if let Some(forwarded) = self.fn_args.get(fn_name).cloned() {
                        match forwarded {
                            generics::FnArgBinding::Named(target) => {
                                let ret_ty =
                                    self.probe_named_fn(&target, &fn_param_tys, arg.span)?;
                                let key = format!("fn:{target}");
                                (generics::FnArgBinding::Named(target), key, ret_ty)
                            }
                            generics::FnArgBinding::Lambda {
                                params,
                                body,
                                captures,
                            } => {
                                if params.len() != fn_param_tys.len() {
                                    return Err(semantic(
                                        arg.span,
                                        format!(
                                            "`{}` expects {} argument(s), found {}",
                                            param.value,
                                            fn_param_tys.len(),
                                            params.len()
                                        ),
                                    ));
                                }
                                let mut remapped = Vec::with_capacity(captures.len());
                                let mut probe_caps = Vec::with_capacity(captures.len());
                                let mut cap_sig = Vec::with_capacity(captures.len());
                                for (cname, old_idx, cty) in captures {
                                    let val = self.emit(cty, Op::Arg(old_idx));
                                    let new_idx = values.len() as u32;
                                    values.push(val);
                                    extra_args.push((format!("$cap_{}", extra_args.len()), cty));
                                    remapped.push((cname.clone(), new_idx, cty));
                                    probe_caps.push((cname, val));
                                    cap_sig.push(format!("{cty:?}"));
                                }
                                let ret_ty =
                                    self.probe_lambda(&params, &fn_param_tys, &probe_caps, &body)?;
                                let key = format!(
                                    "fwd:{}:{}:[{}]",
                                    arg.span.line,
                                    arg.span.column,
                                    cap_sig.join(",")
                                );
                                (
                                    generics::FnArgBinding::Lambda {
                                        params,
                                        body,
                                        captures: remapped,
                                    },
                                    key,
                                    ret_ty,
                                )
                            }
                        }
                    } else {
                        let ret_ty = self.probe_named_fn(fn_name, &fn_param_tys, arg.span)?;
                        let key = format!("fn:{fn_name}");
                        (generics::FnArgBinding::Named(fn_name.clone()), key, ret_ty)
                    }
                }
                ExprKind::Lambda { params, body } => {
                    if params.len() != fn_param_tys.len() {
                        return Err(semantic(
                            arg.span,
                            format!(
                                "`{}` expects a function of {} argument(s), found lambda with {}",
                                param.value,
                                fn_param_tys.len(),
                                params.len()
                            ),
                        ));
                    }
                    let bound_names: Vec<String> =
                        params.iter().map(|(p, _)| p.value.clone()).collect();
                    let free = generics::free_vars_in_block(body, &bound_names);
                    let mut captures = Vec::new();
                    let mut probe_caps = Vec::new();
                    let mut cap_sig = Vec::new();
                    for fv in free {
                        if self.binds_capture(&fv) {
                            let cap_val = self.name(&fv, arg.span)?;
                            self.fix_width(cap_val)?;
                            let cap_ty = self.ty(cap_val);
                            let cap_idx = values.len() as u32;
                            values.push(cap_val);
                            extra_args.push((format!("$cap_{}", extra_args.len()), cap_ty));
                            captures.push((fv.clone(), cap_idx, cap_ty));
                            probe_caps.push((fv, cap_val));
                            cap_sig.push(format!("{cap_ty:?}"));
                        }
                    }
                    let ret_ty = self.probe_lambda(params, &fn_param_tys, &probe_caps, body)?;
                    let key = format!(
                        "lam:{}:{}:[{}]",
                        arg.span.line,
                        arg.span.column,
                        cap_sig.join(",")
                    );
                    (
                        generics::FnArgBinding::Lambda {
                            params: params.clone(),
                            body: (**body).clone(),
                            captures,
                        },
                        key,
                        ret_ty,
                    )
                }
                _ => {
                    return Err(semantic(
                        arg.span,
                        format!(
                            "`{name}` expects a function name or lambda `|...| ...` for `{}` (`{}`)",
                            param.value, ty.value
                        ),
                    ));
                }
            };

            generics::unify_type_pattern(
                name,
                &ret_pat,
                probed_ret,
                &type_params,
                &const_params,
                &mut type_env,
                &mut const_env,
                self.shared.structs,
                arg.span,
            )?;
            fn_args.push((param.value.clone(), binding));
            fn_arg_keys.push(key);
        }

        // Preserve declared generic parameter order for deterministic instance keys.
        let mut generics_vec: Vec<(String, Type)> = Vec::with_capacity(type_params.len());
        for tp in &type_params {
            let Some(&ty) = type_env.get(tp) else {
                return Err(semantic(
                    span,
                    format!(
                        "`{name}` uses `{tp}`, which no argument binds; a type parameter is bound by an argument's type"
                    ),
                ));
            };
            generics_vec.push((tp.clone(), ty));
        }
        let mut consts_vec: Vec<(String, u32)> = Vec::with_capacity(const_params.len());
        for cp in &const_params {
            let Some(&val) = const_env.get(cp) else {
                return Err(semantic(
                    span,
                    format!(
                        "`{name}` uses `const {cp}`, which no argument binds; a const parameter is bound by an argument's type"
                    ),
                ));
            };
            consts_vec.push((cp.clone(), val));
        }

        let key: Instance = (
            name.to_owned(),
            indices.clone(),
            generics_vec
                .iter()
                .map(|(_, ty)| format!("{ty:?}"))
                .collect::<Vec<_>>(),
            consts_vec.iter().map(|(_, v)| *v).collect::<Vec<_>>(),
            fn_arg_keys.clone(),
        );
        let existing = self.shared.instances.borrow().get(&key).copied();
        let index = match existing {
            Some(index) => index,
            None => {
                self.refuse_cycle(name, span)?;
                let bound = indices
                    .iter()
                    .map(|i| self.manifest.inputs[*i as usize].name.clone())
                    .chain(generics_vec.iter().map(|(_, ty)| self.describe(*ty)))
                    .chain(consts_vec.iter().map(|(_, v)| v.to_string()))
                    .chain(fn_arg_keys.iter().cloned())
                    .collect::<Vec<_>>()
                    .join(", ");
                let instance = lower_function(
                    self.shared,
                    template,
                    fields,
                    generics_vec.clone(),
                    consts_vec.clone(),
                    fn_args,
                    extra_args,
                    &format!("{name}<{bound}>"),
                )
                .map_err(|error| {
                    match (error, generics_vec.is_empty() && consts_vec.is_empty()) {
                        // An error in a generic body names the instance.
                        (
                            CompileError::Semantic {
                                span,
                                message,
                                declaration,
                            },
                            false,
                        ) => {
                            let bound = generics_vec
                                .iter()
                                .map(|(parameter, ty)| {
                                    format!("`{parameter}` as {}", self.describe(*ty))
                                })
                                .chain(consts_vec.iter().map(|(parameter, val)| {
                                    format!("`const {parameter}` as {val}")
                                }))
                                .collect::<Vec<_>>()
                                .join(", ");
                            CompileError::Semantic {
                                span,
                                message: format!("{message} (in `{name}` with {bound})"),
                                declaration,
                            }
                        }
                        (error, _) => error,
                    }
                });
                let (instance, needs) = instance?;
                let index = {
                    let mut functions = self.shared.functions.borrow_mut();
                    functions.push((format!("{name}<{bound}>"), instance));
                    self.shared
                        .places
                        .borrow_mut()
                        .push(self.shared.last_places.take());
                    let idx = (functions.len() - 1) as u32;
                    if let Some(mut contract) = self.shared.last_contract.take() {
                        contract.fn_index = idx as usize;
                        self.shared.fn_contracts.borrow_mut().push(contract);
                    }
                    idx
                };
                self.shared.needs.borrow_mut().insert(index, needs);
                self.shared.instances.borrow_mut().insert(key, index);
                index
            }
        };
        let ret = {
            let functions = self.shared.functions.borrow();
            functions[index as usize].1.result_type()
        };
        self.called(index, span)?;
        Ok(self.emit(ret, Op::Call(index, values)))
    }

    /// Probes calling a named function or builtin with placeholder arguments of
    /// `param_tys` inside a scratch buffer to verify its signature and infer its
    /// return type, leaving zero instructions behind.
    fn probe_named_fn(
        &mut self,
        fn_name: &str,
        param_tys: &[Type],
        span: Span,
    ) -> Result<Type, CompileError> {
        let mark = self.types.len();
        let saved_needs = self.needs.as_ref().map(|n| n.borrow().len());
        self.buffers.push(Vec::new());
        let start = self.locals.len();
        self.scopes.push(start);
        self.bound.push(BTreeSet::new());
        let prev_floor = self.var_floor;
        self.var_floor = self.locals.len();
        let mut dummy_exprs = Vec::with_capacity(param_tys.len());
        for (i, &pty) in param_tys.iter().enumerate() {
            let dname = format!("$fn_probe_{i}");
            let dummy = self.zero_value(pty);
            self.locals.push((dname.clone(), Local::Value(dummy)));
            dummy_exprs.push(Expr {
                kind: ExprKind::Name(dname),
                span,
            });
        }
        let res = self.call(fn_name, &dummy_exprs, span).map(|id| self.ty(id));
        self.var_floor = prev_floor;
        self.scopes.pop();
        self.bound.pop();
        self.locals.truncate(start);
        self.buffers.pop();
        self.forget_from(mark);
        if let (Some(needs), Some(len)) = (&self.needs, saved_needs) {
            needs.borrow_mut().truncate(len);
        }
        res
    }

    /// Probes lowering a lambda body in a scratch buffer to check types and
    /// infer its return type, leaving zero instructions behind.
    fn probe_lambda(
        &mut self,
        params: &[(Spanned<String>, Option<Spanned<String>>)],
        param_tys: &[Type],
        captures: &[(String, ValueId)],
        body: &Block,
    ) -> Result<Type, CompileError> {
        let mark = self.types.len();
        let saved_needs = self.needs.as_ref().map(|n| n.borrow().len());
        self.buffers.push(Vec::new());
        let saved_locals = std::mem::take(&mut self.locals);
        let saved_args = std::mem::take(&mut self.args);
        let saved_scopes = std::mem::replace(&mut self.scopes, vec![0]);
        let saved_bound = std::mem::replace(&mut self.bound, vec![BTreeSet::new()]);
        let saved_floor = self.var_floor;
        let saved_loops = std::mem::take(&mut self.loops);

        for (cname, cid) in captures {
            self.locals.push((cname.clone(), Local::Value(*cid)));
        }
        for ((pname, _), &pty) in params.iter().zip(param_tys) {
            let dummy = self.zero_value(pty);
            self.locals.push((pname.value.clone(), Local::Value(dummy)));
        }
        self.var_floor = self.locals.len();

        let res = self.block(body).map(|id| self.ty(id));

        self.locals = saved_locals;
        self.args = saved_args;
        self.scopes = saved_scopes;
        self.bound = saved_bound;
        self.var_floor = saved_floor;
        self.loops = saved_loops;
        self.buffers.pop();
        self.forget_from(mark);
        if let (Some(needs), Some(len)) = (&self.needs, saved_needs) {
            needs.borrow_mut().truncate(len);
        }
        res
    }

    /// Inlines a compile-time higher-order `fn(...) -> ...` parameter call with
    /// full lexical scoping (lambdas see only their parameters, captured values,
    /// and kernel uniform `param`s — never the callee's internal locals).
    #[inline(never)]
    pub(super) fn call_fn_arg(
        &mut self,
        name: &str,
        binding: generics::FnArgBinding,
        args: &[Expr],
        span: Span,
    ) -> Result<ValueId, CompileError> {
        match binding {
            generics::FnArgBinding::Named(target) => self.call(&target, args, span),
            generics::FnArgBinding::Lambda {
                params,
                body,
                captures,
            } => {
                self.arity(name, args, params.len(), span)?;
                let mut eval_args = Vec::with_capacity(args.len());
                for (arg_expr, (_, ann)) in args.iter().zip(&params) {
                    let mut id = self.value(arg_expr)?;
                    if let Some(ann_ty) = ann {
                        let expected = self.resolve_type(ann_ty)?;
                        id = self.adapt(id, expected);
                        if self.ty(id) != expected {
                            return Err(semantic(
                                arg_expr.span,
                                format!(
                                    "`{name}` expects {} here, found {}",
                                    self.describe(expected),
                                    self.describe(self.ty(id))
                                ),
                            ));
                        }
                    }
                    self.fix_width(id)?;
                    eval_args.push(id);
                }
                let mut cap_vals = Vec::with_capacity(captures.len());
                for (cname, cap_idx, cap_ty) in captures {
                    let val = self.emit(cap_ty, Op::Arg(cap_idx));
                    cap_vals.push((cname, val));
                }

                let saved_locals = std::mem::take(&mut self.locals);
                let saved_args = std::mem::take(&mut self.args);
                let saved_scopes = std::mem::replace(&mut self.scopes, vec![0]);
                let saved_bound = std::mem::replace(&mut self.bound, vec![BTreeSet::new()]);
                let saved_floor = self.var_floor;
                let saved_loops = std::mem::take(&mut self.loops);

                for (cname, cid) in cap_vals {
                    self.locals.push((cname, Local::Value(cid)));
                }
                for ((pname, _), val) in params.iter().zip(eval_args) {
                    self.locals.push((pname.value.clone(), Local::Value(val)));
                }
                self.var_floor = self.locals.len();

                let res = self.block(&body);

                self.locals = saved_locals;
                self.args = saved_args;
                self.scopes = saved_scopes;
                self.bound = saved_bound;
                self.var_floor = saved_floor;
                self.loops = saved_loops;
                res
            }
        }
    }

    fn input_index(&self, expr: &Expr, what: &str) -> Result<(u32, &Port), CompileError> {
        let ExprKind::Name(name) = &expr.kind else {
            return Err(semantic(
                expr.span,
                format!("`{what}` expects an input port name"),
            ));
        };
        // A Field parameter stands for the port it was bound to.
        if let Some((_, index)) = self.fields.iter().find(|(field, _)| field == name) {
            return Ok((*index, &self.manifest.inputs[*index as usize]));
        }
        let index = self
            .manifest
            .inputs
            .iter()
            .position(|input| &input.name == name)
            .ok_or_else(|| {
                let known: Vec<&str> = self
                    .manifest
                    .inputs
                    .iter()
                    .map(|port| port.name.as_str())
                    .collect();
                semantic(
                    expr.span,
                    format!(
                        "`{name}` is not an input{}",
                        entelechy_language::did_you_mean(name, known)
                    ),
                )
            })?;
        Ok((index as u32, &self.manifest.inputs[index]))
    }

    /// The shape the entry point maps over: the output's, or the first
    /// input's for a reduction.
    fn output_shape(&self) -> Shape {
        match self.manifest.mode {
            Mode::Reduce | Mode::Scan | Mode::Scatter { .. } | Mode::Prefix { .. } => self
                .manifest
                .inputs
                .first()
                .map_or(Shape::Rows, Port::shape),
            Mode::Map | Mode::Group { .. } => self
                .manifest
                .outputs
                .first()
                .map_or(Shape::Grid, Port::shape),
        }
    }

    fn entry_only(&self, name: &str, span: Span) -> Result<(), CompileError> {
        if self.is_entry {
            Ok(())
        } else {
            Err(semantic(
                span,
                format!(
                    "`{name}` is only available inside `compute`; pass its value as an argument"
                ),
            ))
        }
    }

    fn require(&self, name: &str, capability: Capability, span: Span) -> Result<(), CompileError> {
        if let Some(needs) = &self.needs {
            let mut needs = needs.borrow_mut();
            if !needs.iter().any(|(had, _)| *had == capability) {
                needs.push((capability, name.to_owned()));
            }
            return Ok(());
        }
        if self.manifest.requires.contains(capability) {
            Ok(())
        } else {
            Err(semantic(
                span,
                format!("`{name}` needs `{capability}`; add it to `requires`"),
            ))
        }
    }

    /// Refuses a call to `name` while it is being lowered: the chain of
    /// calls would reach back to it, and a Kernel has no stack.
    fn refuse_cycle(&self, name: &str, span: Span) -> Result<(), CompileError> {
        let lowering = self.shared.lowering.borrow();
        let Some(start) = lowering.iter().position(|n| n == name) else {
            return Ok(());
        };
        let message = if start + 1 == lowering.len() {
            format!(
                "`{name}` calls itself, and a Kernel has no stack to call into; a `loop` with the work as its carried value is the form"
            )
        } else {
            let chain = lowering[start..]
                .iter()
                .map(String::as_str)
                .chain(std::iter::once(name))
                .collect::<Vec<_>>()
                .join(" -> ");
            format!(
                "`{name}` is reached again through the calls it makes ({chain}), and a Kernel has no stack to call into; a `loop` with the work as its carried value is the form"
            )
        };
        Err(semantic(span, message))
    }

    /// The index in `functions` of the plain function `name`, lowered on
    /// its first call, at `span`.
    fn function_index(&self, name: &str, span: Span) -> Result<Option<u32>, CompileError> {
        let Some(&(position, declaration)) = self.shared.plain.get(name) else {
            return Ok(None);
        };
        if let Some(index) = self.shared.lowered.borrow().get(&position) {
            return Ok(Some(*index));
        }
        self.refuse_cycle(name, span)?;
        let (function, needs) = lower_function(
            self.shared,
            declaration,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            name,
        )?;
        let index = {
            let mut functions = self.shared.functions.borrow_mut();
            functions.push((name.to_owned(), function));
            self.shared
                .places
                .borrow_mut()
                .push(self.shared.last_places.take());
            let idx = (functions.len() - 1) as u32;
            if let Some(mut contract) = self.shared.last_contract.take() {
                contract.fn_index = idx as usize;
                self.shared.fn_contracts.borrow_mut().push(contract);
            }
            idx
        };
        self.shared.needs.borrow_mut().insert(index, needs);
        self.shared.lowered.borrow_mut().insert(position, index);
        Ok(Some(index))
    }

    /// A call to the function at `index`: what it needs is the caller's
    /// to hold, a function's passed on to its own callers.
    fn called(&self, index: u32, span: Span) -> Result<(), CompileError> {
        let needs = self
            .shared
            .needs
            .borrow()
            .get(&index)
            .cloned()
            .unwrap_or_default();
        for (capability, via) in needs {
            if let Some(own) = &self.needs {
                let mut own = own.borrow_mut();
                if !own.iter().any(|(had, _)| *had == capability) {
                    own.push((capability, via));
                }
            } else if !self.manifest.requires.contains(capability) {
                let function = self.shared.functions.borrow()[index as usize].0.clone();
                return Err(semantic(
                    span,
                    format!(
                        "`{function}` calls `{via}`, which needs `{capability}`; add it to `requires`"
                    ),
                ));
            }
        }
        Ok(())
    }

    /// An integer vector address converted to the float one a Field
    /// takes, exact for every Field coordinate; other values pass.
    fn float_address(&mut self, address: ValueId, expected: Type) -> ValueId {
        if self.ty(address).other_kind() == Some(expected) {
            self.emit(expected, Op::Intrinsic(Intrinsic::ToFloat, vec![address]))
        } else {
            address
        }
    }

    fn arity(
        &self,
        name: &str,
        args: &[Expr],
        count: usize,
        span: Span,
    ) -> Result<(), CompileError> {
        if args.len() == count {
            Ok(())
        } else {
            Err(semantic(
                span,
                format!("`{name}` takes {count} argument(s), found {}", args.len()),
            ))
        }
    }
}
