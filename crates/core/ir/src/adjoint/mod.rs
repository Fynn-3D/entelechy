//! Reverse-mode automatic differentiation (`IR -> Adjoint IR`) over validated
//! Entelechy IR [`Module`]s.
//!
//! Given any supported forward [`Validated`] Kernel (`Mode::Map` or additive
//! `Mode::Reduce`), [`adjoint`] synthesizes a standard, backend-neutral
//! validated Entelechy IR VJP (Vector-Jacobian Product) module that executes
//! natively on `cpu`, `jit`, and `gpu` with zero Host extensions and strict
//! cross-backend determinism:
//!
//! - 1-to-1 aligned `sample` reads lower to pure `Mode::Map`.
//! - Broadcast `param` reads lower to `Mode::Reduce` (`Sum`).
//! - Many-to-one random reads (`at`, `at_linear`, `part`) lower to
//!   `Mode::Scatter { combine: Sum }` via `Op::Emit` into a power-of-two
//!   `Rows<IVec4>` fixed-point accumulator (`2^6, 2^-6, 2^-18, 2^-30`),
//!   followed by a lightweight `Mode::Map` reconstruction pass.

mod builder;
mod reverse;

use std::collections::HashMap;
use std::fmt;

use entelechy_abi::{Capabilities, Capability, PortType, Scalar, Schema, Shape, Type};

use crate::{
    BinaryOp, Block, Combine, Field, Function, Instruction, KernelId, MAX_BUDGET, Manifest, Mode,
    Module, Op, Port, Step, StructDef, Validated, ValueId, optimize, validate,
};

use builder::{IrBuilder, float_words, is_diff, renumber_function};
use reverse::{BlockAdjoints, ReplaySubst, RevEnv};

/// Maximum instruction count allowed while flattening non-recursive helper
/// calls before differentiation.
const MAX_FLATTENED_INSTRUCTIONS: usize = 65_536;

/// Which forward input or parameter an [`AdjointKernel`] differentiates with
/// respect to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum AdjointTarget {
    /// Forward input port index.
    Input(u32),
    /// Forward parameter index.
    Param(u32),
}

/// Execution strategy of a synthesized reverse-mode [`AdjointKernel`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AdjointKind {
    /// Direct 1-to-1 `Mode::Map` over the forward execution domain, producing
    /// `d_input` directly.
    PointwiseMap,
    /// `Mode::Reduce` over the forward execution domain, summing per-element
    /// contributions into a 1-element `Rows<param.ty>` gradient Field.
    ParamReduce,
    /// `Mode::Scatter { combine: Sum }` using `Op::Emit` into a zero-filled
    /// `Rows<IVec4>` power-of-two fixed-point accumulator of length
    /// `target_elements * float_words`, followed by [`AdjointKernel::reconstruct`].
    FixedPointScatter {
        /// Number of differentiable floating-point scalar slots per element of
        /// the target input.
        float_words: u32,
    },
}

/// A validated reverse-mode VJP (Vector-Jacobian Product) Kernel synthesized
/// purely as standard Entelechy IR from a forward [`Validated`] module.
#[derive(Clone, Debug)]
pub struct AdjointKernel {
    /// Target input or parameter differentiated by this VJP.
    pub target: AdjointTarget,
    /// Execution shape and accumulation strategy of `vjp`.
    pub kind: AdjointKind,
    /// Whether output cotangents precede forward inputs in `vjp.manifest.inputs`.
    ///
    /// - `true` (forward `Mode::Map`): `[d_out_0..d_out_m, fwd_in_0..fwd_in_k, (acc?)]`
    /// - `false` (forward `Mode::Reduce`): `[fwd_in_0..fwd_in_k, d_out_0..d_out_m, (acc?)]`
    pub cotangents_first: bool,
    /// The validated, optimized reverse-mode VJP module.
    pub vjp: Validated,
    /// For [`AdjointKind::FixedPointScatter`], the `Mode::Map` module that
    /// reconstructs `target_input`'s exact element type and shape from
    /// `Rows<IVec4>` (single input port `0`).
    pub reconstruct: Option<Validated>,
}

impl AdjointKernel {
    /// Assembles the `vjp` invocation input handles in the exact port order
    /// expected by `self.vjp.manifest.inputs`.
    pub fn pack_inputs<H: Copy>(
        &self,
        fwd_inputs: &[H],
        cotangents: &[H],
        grad_acc: Option<H>,
    ) -> Vec<H> {
        let mut out = Vec::with_capacity(
            fwd_inputs.len() + cotangents.len() + usize::from(grad_acc.is_some()),
        );
        if self.cotangents_first {
            out.extend_from_slice(cotangents);
            out.extend_from_slice(fwd_inputs);
        } else {
            out.extend_from_slice(fwd_inputs);
            out.extend_from_slice(cotangents);
        }
        if let Some(acc) = grad_acc {
            out.push(acc);
        }
        out
    }
}

/// Reason a forward module could not be differentiated into an adjoint Kernel.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AdjointError {
    /// Human-readable diagnostic message.
    pub message: String,
}

impl AdjointError {
    /// Builds a new [`AdjointError`].
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

impl fmt::Display for AdjointError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for AdjointError {}

/// Synthesizes a validated reverse-mode VJP [`AdjointKernel`] for `module`
/// with respect to `target`.
pub fn adjoint(module: &Validated, target: AdjointTarget) -> Result<AdjointKernel, AdjointError> {
    let cotangents_first = match module.manifest.mode {
        Mode::Map => true,
        Mode::Reduce => {
            let merge = module
                .merge
                .as_ref()
                .ok_or_else(|| AdjointError::new("reduce module missing `merge` function"))?;
            check_additive_merge(merge, &module.structs)?;
            false
        }
        other => {
            return Err(AdjointError::new(format!(
                "adjoint currently supports `map` and additive `reduce` Kernels, found `{}`",
                other.name()
            )));
        }
    };

    if module.manifest.outputs.is_empty() {
        return Err(AdjointError::new(
            "cannot differentiate a Kernel with no outputs",
        ));
    }

    let flat = flatten_calls(module)?;
    let kind = classify_target(&flat, target)?;

    let fwd_inputs = &flat.manifest.inputs;
    let fwd_outputs = &flat.manifest.outputs;
    let input_shift = if cotangents_first {
        fwd_outputs.len() as u32
    } else {
        0u32
    };

    // Build VJP input ports: cotangents + original forward inputs (+ optional acc).
    // Pick a non-colliding `__d_out_*` prefix when differentiating a VJP Kernel
    // itself (higher-order AD: `grad` of `grad`).
    let mut cot_prefix = "__d_out_".to_owned();
    while fwd_inputs.iter().any(|p| p.name.starts_with(&cot_prefix)) {
        cot_prefix.insert(0, '_');
    }
    let cotangent_ports: Vec<Port> = fwd_outputs
        .iter()
        .enumerate()
        .map(|(k, p)| Port {
            name: format!("{cot_prefix}{k}"),
            ty: if cotangents_first {
                // `Mode::Map`: cotangent matches output shape and element type.
                PortType {
                    element: p.ty.element,
                    shape: p.ty.shape,
                    schema: Schema::new(p.ty.schema.scalars().to_vec()),
                }
            } else {
                // `Mode::Reduce`: reduced output is a 1-element `Rows<element>`.
                PortType {
                    element: p.ty.element,
                    shape: Shape::Rows,
                    schema: Schema::new(p.ty.schema.scalars().to_vec()),
                }
            },
        })
        .collect();

    let mut vjp_inputs = Vec::with_capacity(fwd_inputs.len() + cotangent_ports.len() + 1);
    if cotangents_first {
        vjp_inputs.extend(cotangent_ports);
        vjp_inputs.extend(fwd_inputs.iter().cloned());
    } else {
        vjp_inputs.extend(fwd_inputs.iter().cloned());
        vjp_inputs.extend(cotangent_ports);
    }

    let mut builder = IrBuilder::new(flat.structs.clone());
    let (scatter_base, scatter_pair_ty, target_float_words) = match kind {
        AdjointKind::FixedPointScatter { float_words: fw } => {
            let base = vjp_inputs.len() as u32;
            vjp_inputs.push(Port {
                name: "__grad_acc".to_owned(),
                ty: PortType {
                    element: Type::IVec4,
                    shape: Shape::Rows,
                    schema: Schema::new(vec![Scalar::Int; 4]),
                },
            });
            let pair_ty = builder.intern_record(
                "__grad_pair",
                vec![
                    Field {
                        name: "at".to_owned(),
                        ty: Type::Int,
                    },
                    Field {
                        name: "value".to_owned(),
                        ty: Type::IVec4,
                    },
                ],
            );
            (Some(base), Some(pair_ty), fw)
        }
        _ => (None, None, 0),
    };

    let mut fwd_types = HashMap::new();
    RevEnv::index_types(&flat.entry.body, &mut fwd_types);
    let grad_active = RevEnv::compute_grad_active(&flat.entry);

    let mut entry_body = Vec::new();
    let mut rev = RevEnv {
        b: &mut builder,
        fwd_inputs,
        fwd_params: &flat.manifest.params,
        input_shift,
        target,
        scatter_pair_ty,
        target_float_words,
        fwd_types,
        grad_active,
    };

    // 1. Forward pass replay (capturing live values and loop tapes).
    let (live, tapes) =
        rev.replay_instructions(&flat.entry.body, &ReplaySubst::default(), &mut entry_body)?;

    // 2. Seed output cotangents.
    let mut seed = BlockAdjoints::empty();
    let cotangent_base = if cotangents_first {
        0u32
    } else {
        fwd_inputs.len() as u32
    };
    for (k, (&res_id, out_port)) in flat.entry.results.iter().zip(fwd_outputs).enumerate() {
        if !is_diff(&rev.b.structs, out_port.element()) {
            continue;
        }
        let d_out = if cotangents_first {
            rev.b.push(
                &mut entry_body,
                out_port.element(),
                Op::Sample(cotangent_base + k as u32),
            )
        } else {
            let zero_i = rev.b.i32(&mut entry_body, 0);
            rev.b.push(
                &mut entry_body,
                out_port.element(),
                Op::At(cotangent_base + k as u32, zero_i),
            )
        };
        if let Some(prev) = seed.values.get(&res_id.0).copied() {
            let sum = rev.b.add(&mut entry_body, out_port.element(), prev, d_out);
            seed.values.insert(res_id.0, sum);
        } else {
            seed.values.insert(res_id.0, d_out);
        }
    }

    // 3. Reverse pass over flattened entry.
    let final_adj = rev.diff_instructions(
        &flat.entry.body,
        seed,
        &live,
        &tapes,
        None,
        None,
        &mut entry_body,
    )?;

    // 4. Finalize VJP output, mode, and optional `merge` / `reconstruct`.
    let (vjp_mode, vjp_output, entry_result, merge_fn, reconstruct) = match kind {
        AdjointKind::PointwiseMap => {
            let AdjointTarget::Input(in_idx) = target else {
                unreachable!()
            };
            let target_port = &fwd_inputs[in_idx as usize];
            let grad = final_adj
                .sample
                .unwrap_or_else(|| builder.zero(&mut entry_body, target_port.element()));
            let out_port = Port {
                name: "__grad_out".to_owned(),
                ty: PortType {
                    element: target_port.ty.element,
                    shape: target_port.ty.shape,
                    schema: Schema::new(target_port.ty.schema.scalars().to_vec()),
                },
            };
            (Mode::Map, out_port, grad, None, None)
        }
        AdjointKind::ParamReduce => {
            let AdjointTarget::Param(p_idx) = target else {
                unreachable!()
            };
            let param = &flat.manifest.params[p_idx as usize];
            let grad = final_adj
                .param
                .unwrap_or_else(|| builder.zero(&mut entry_body, param.ty));
            let schema = crate::schema_of(param.ty, &builder.structs)
                .ok_or_else(|| AdjointError::new("parameter type has no storage schema"))?;
            let out_port = Port {
                name: "__grad_out".to_owned(),
                ty: PortType {
                    element: param.ty,
                    shape: Shape::Rows,
                    schema,
                },
            };
            let merge = build_add_merge(&mut builder, param.ty);
            (Mode::Reduce, out_port, grad, Some(merge), None)
        }
        AdjointKind::FixedPointScatter { float_words: fw } => {
            let AdjointTarget::Input(in_idx) = target else {
                unreachable!()
            };
            let target_port = &fwd_inputs[in_idx as usize];
            let base = scatter_base.unwrap();
            let pair_ty = scatter_pair_ty.unwrap();
            // Return out-of-bounds sentinel `(-1, IVec4(0))`; all real terms were
            // emitted via `Op::Emit`.
            let neg_one = builder.i32(&mut entry_body, -1);
            let zero_v = builder.zero(&mut entry_body, Type::IVec4);
            let sentinel = builder.push(
                &mut entry_body,
                pair_ty,
                Op::Construct(vec![neg_one, zero_v]),
            );
            let acc_port = Port {
                name: "__grad_acc_out".to_owned(),
                ty: PortType {
                    element: Type::IVec4,
                    shape: Shape::Rows,
                    schema: Schema::new(vec![Scalar::Int; 4]),
                },
            };
            let recon = build_reconstruct_module(&flat, target_port, in_idx, fw)?;
            (
                Mode::Scatter {
                    base,
                    combine: Combine::Sum,
                },
                acc_port,
                sentinel,
                None,
                Some(recon),
            )
        }
    };

    let mut entry = Function {
        name: "entry".to_owned(),
        args: Vec::new(),
        body: entry_body,
        results: vec![entry_result],
        bindings: Vec::new(),
    };
    renumber_function(&mut entry);

    let mut requires = flat.manifest.requires;
    requires.insert(Capability::FieldRead);
    requires.insert(Capability::FieldWrite);

    let suffix = match target {
        AdjointTarget::Input(i) => format!("in{i}"),
        AdjointTarget::Param(p) => format!("param{p}"),
    };
    let vjp_id = KernelId::new(
        &format!("{}.adjoint_{suffix}", flat.manifest.id.name()),
        flat.manifest.id.version(),
    )
    .map_err(|e| AdjointError::new(e.to_string()))?;

    let vjp_module = Module {
        manifest: Manifest {
            id: vjp_id,
            mode: vjp_mode,
            requires,
            inputs: vjp_inputs,
            params: flat.manifest.params.clone(),
            outputs: vec![vjp_output],
            memories: Vec::new(),
            budget: flat.manifest.budget.saturating_mul(4).min(MAX_BUDGET),
        },
        structs: builder.structs,
        functions: Vec::new(),
        entry,
        merge: merge_fn,
        init: None,
    };

    let validated = validate(vjp_module)
        .map_err(|e| AdjointError::new(format!("synthesized adjoint IR failed validation: {e}")))?;
    let optimized = validate(optimize((*validated).clone()))
        .map_err(|e| AdjointError::new(format!("optimized adjoint IR failed validation: {e}")))?;

    Ok(AdjointKernel {
        target,
        kind,
        cotangents_first,
        vjp: optimized,
        reconstruct,
    })
}

/// Synthesizes reverse-mode VJP [`AdjointKernel`]s for every differentiable
/// input port and parameter of `module`.
pub fn adjoint_all(module: &Validated) -> Result<Vec<AdjointKernel>, AdjointError> {
    let mut out = Vec::new();
    for (i, port) in module.manifest.inputs.iter().enumerate() {
        if is_diff(&module.structs, port.element()) {
            out.push(adjoint(module, AdjointTarget::Input(i as u32))?);
        }
    }
    for (p, param) in module.manifest.params.iter().enumerate() {
        if is_diff(&module.structs, param.ty) {
            out.push(adjoint(module, AdjointTarget::Param(p as u32))?);
        }
    }
    Ok(out)
}

/// Builds a `merge(a, b) { return a + b; }` function for `ParamReduce`.
fn build_add_merge(b: &mut IrBuilder, ty: Type) -> Function {
    let mut body = Vec::new();
    let a = b.push(&mut body, ty, Op::Arg(0));
    let c = b.push(&mut body, ty, Op::Arg(1));
    let sum = b.add(&mut body, ty, a, c);
    let mut func = Function {
        name: "merge".to_owned(),
        args: vec![ty, ty],
        body,
        results: vec![sum],
        bindings: Vec::new(),
    };
    renumber_function(&mut func);
    func
}

/// Builds the lightweight `Mode::Map` module reconstructing `target_port`'s
/// exact element type and shape from the `Rows<IVec4>` fixed-point accumulator.
fn build_reconstruct_module(
    fwd: &Module,
    target_port: &Port,
    in_idx: u32,
    fw: u32,
) -> Result<Validated, AdjointError> {
    let mut b = IrBuilder::new(fwd.structs.clone());
    let mut body = Vec::new();
    let elem = b.push(&mut body, Type::Int, Op::Element);
    let base_slot = if fw <= 1 {
        elem
    } else {
        let stride = b.i32(&mut body, fw as i32);
        b.bin(&mut body, BinaryOp::Mul, elem, stride)
    };
    let mut offset = 0usize;
    let val = b.reconstruct_value_fixed_point(
        &mut body,
        0,
        base_slot,
        target_port.element(),
        &mut offset,
    );
    let mut entry = Function {
        name: "entry".to_owned(),
        args: Vec::new(),
        body,
        results: vec![val],
        bindings: Vec::new(),
    };
    renumber_function(&mut entry);

    let mut requires = Capabilities::none();
    requires.insert(Capability::FieldRead);
    requires.insert(Capability::FieldWrite);

    let id = KernelId::new(
        &format!("{}.adjoint_reconstruct_in{in_idx}", fwd.manifest.id.name()),
        fwd.manifest.id.version(),
    )
    .map_err(|e| AdjointError::new(e.to_string()))?;

    let module = Module {
        manifest: Manifest {
            id,
            mode: Mode::Map,
            requires,
            inputs: vec![
                Port {
                    name: "__grad_acc".to_owned(),
                    ty: PortType {
                        element: Type::IVec4,
                        shape: Shape::Rows,
                        schema: Schema::new(vec![Scalar::Int; 4]),
                    },
                },
                Port {
                    name: "__grad_like".to_owned(),
                    ty: PortType {
                        element: target_port.ty.element,
                        shape: target_port.ty.shape,
                        schema: Schema::new(target_port.ty.schema.scalars().to_vec()),
                    },
                },
            ],
            params: Vec::new(),
            outputs: vec![Port {
                name: "__grad_out".to_owned(),
                ty: PortType {
                    element: target_port.ty.element,
                    shape: target_port.ty.shape,
                    schema: Schema::new(target_port.ty.schema.scalars().to_vec()),
                },
            }],
            memories: Vec::new(),
            budget: crate::DEFAULT_BUDGET,
        },
        structs: b.structs,
        functions: Vec::new(),
        entry,
        merge: None,
        init: None,
    };

    let validated = validate(module).map_err(|e| {
        AdjointError::new(format!(
            "synthesized adjoint reconstruct IR failed validation: {e}"
        ))
    })?;
    validate(optimize((*validated).clone())).map_err(|e| {
        AdjointError::new(format!(
            "optimized adjoint reconstruct IR failed validation: {e}"
        ))
    })
}

/// Classifies how `target` should be differentiated in `flat`.
fn classify_target(flat: &Module, target: AdjointTarget) -> Result<AdjointKind, AdjointError> {
    match target {
        AdjointTarget::Param(p) => {
            let param =
                flat.manifest.params.get(p as usize).ok_or_else(|| {
                    AdjointError::new(format!("parameter index {p} out of bounds"))
                })?;
            if !is_diff(&flat.structs, param.ty) {
                return Err(AdjointError::new(format!(
                    "parameter `{}` has non-differentiable type `{}`",
                    param.name, param.ty
                )));
            }
            Ok(AdjointKind::ParamReduce)
        }
        AdjointTarget::Input(i) => {
            let port = flat
                .manifest
                .inputs
                .get(i as usize)
                .ok_or_else(|| AdjointError::new(format!("input index {i} out of bounds")))?;
            let fw = float_words(&flat.structs, port.element());
            if fw == 0 {
                return Err(AdjointError::new(format!(
                    "input `{}` has non-differentiable element type `{}`",
                    port.name,
                    port.element()
                )));
            }
            let (has_sample, has_random) = scan_input_reads(&flat.entry.body, i);
            let domain_aligned = match flat.manifest.mode {
                Mode::Map => has_sample && !has_random,
                Mode::Reduce => (has_sample || i == 0) && !has_random,
                _ => false,
            };
            if domain_aligned {
                Ok(AdjointKind::PointwiseMap)
            } else {
                Ok(AdjointKind::FixedPointScatter {
                    float_words: fw as u32,
                })
            }
        }
    }
}

fn scan_input_reads(body: &[Instruction], target: u32) -> (bool, bool) {
    let mut has_sample = false;
    let mut has_random = false;
    for inst in body {
        match &inst.op {
            Op::Sample(i) if *i == target => has_sample = true,
            Op::Part {
                input, at: None, ..
            } if *input == target => has_sample = true,
            Op::At(i, _) | Op::AtLinear(i, _) if *i == target => has_random = true,
            Op::Part {
                input, at: Some(_), ..
            } if *input == target => has_random = true,
            Op::AtFiltered { input, .. } if *input == target => has_random = true,
            other => other.for_each_block(|blk| {
                let (s, r) = scan_input_reads(&blk.body, target);
                has_sample |= s;
                has_random |= r;
            }),
        }
    }
    (has_sample, has_random)
}

/// Verifies that a `Mode::Reduce` `merge(a, b)` function is componentwise
/// additive across every differentiable floating-point leaf.
fn check_additive_merge(merge: &Function, structs: &[StructDef]) -> Result<(), AdjointError> {
    if merge.args.len() != 2 || merge.results.len() != 1 {
        return Err(AdjointError::new(
            "reduce `merge` must take two arguments and return one value",
        ));
    }
    #[derive(Clone, Debug, PartialEq, Eq)]
    enum Sym {
        Arg(u32, Vec<u32>),
        Sum(Vec<u32>),
        Record(Vec<Sym>),
        Const,
        Other,
    }
    let mut env: HashMap<u32, Sym> = HashMap::new();
    for inst in &merge.body {
        let sym = match &inst.op {
            Op::Arg(k) => Sym::Arg(*k, Vec::new()),
            Op::Const(_) => Sym::Const,
            Op::Extract(src, k) => match env.get(&src.0) {
                Some(Sym::Arg(a, path)) => {
                    let mut next = path.clone();
                    next.push(*k);
                    Sym::Arg(*a, next)
                }
                Some(Sym::Record(parts)) => parts.get(*k as usize).cloned().unwrap_or(Sym::Other),
                Some(Sym::Const) => Sym::Const,
                _ => Sym::Other,
            },
            Op::Construct(parts) => Sym::Record(
                parts
                    .iter()
                    .map(|p| env.get(&p.0).cloned().unwrap_or(Sym::Other))
                    .collect(),
            ),
            Op::Binary(BinaryOp::Add, a, b) => match (env.get(&a.0), env.get(&b.0)) {
                (Some(Sym::Arg(0, pa)), Some(Sym::Arg(1, pb)))
                | (Some(Sym::Arg(1, pa)), Some(Sym::Arg(0, pb)))
                    if pa == pb =>
                {
                    Sym::Sum(pa.clone())
                }
                _ => Sym::Other,
            },
            _ => Sym::Other,
        };
        env.insert(inst.id.0, sym);
    }

    fn verify(
        sym: &Sym,
        ty: Type,
        path: &mut Vec<u32>,
        structs: &[StructDef],
    ) -> Result<(), AdjointError> {
        if !is_diff(structs, ty) {
            return Ok(());
        }
        match sym {
            Sym::Sum(p) if *p == *path => Ok(()),
            Sym::Const => Ok(()),
            Sym::Record(parts) => match ty {
                Type::Struct(idx) => {
                    let fields = &structs[idx as usize].fields;
                    if parts.len() != fields.len() {
                        return Err(AdjointError::new("non-additive reduce `merge`"));
                    }
                    for (k, (part, field)) in parts.iter().zip(fields).enumerate() {
                        path.push(k as u32);
                        verify(part, field.ty, path, structs)?;
                        path.pop();
                    }
                    Ok(())
                }
                Type::Vector(s, n) if parts.len() == usize::from(n) => {
                    for (k, part) in parts.iter().enumerate() {
                        path.push(k as u32);
                        verify(part, Type::Scalar(s), path, structs)?;
                        path.pop();
                    }
                    Ok(())
                }
                _ => Err(AdjointError::new(
                    "adjoint currently supports only additive reduce `merge` (`a + b`)",
                )),
            },
            _ => Err(AdjointError::new(
                "adjoint currently supports only additive reduce `merge` (`a + b`)",
            )),
        }
    }

    let root = env.get(&merge.results[0].0).cloned().unwrap_or(Sym::Other);
    let mut path = Vec::new();
    verify(&root, merge.args[0], &mut path, structs)
}

/// Flattens every non-recursive `Op::Call` into `module.entry` so the reverse
/// differentiator sees a single structured SSA graph.
fn flatten_calls(module: &Module) -> Result<Module, AdjointError> {
    if module.functions.is_empty() {
        return Ok(module.clone());
    }
    let mut flat_fns: Vec<Function> = Vec::with_capacity(module.functions.len());
    for func in &module.functions {
        let mut next = 0u32;
        let mut count = 0usize;
        let mut out = Vec::new();
        let mut map = HashMap::new();
        inline_block(
            &func.body,
            &flat_fns,
            &[],
            &mut map,
            &mut next,
            &mut count,
            &mut out,
        )?;
        let results = func.results.iter().map(|r| map[&r.0]).collect();
        let mut f = Function {
            name: func.name.clone(),
            args: func.args.clone(),
            body: out,
            results,
            bindings: Vec::new(),
        };
        renumber_function(&mut f);
        flat_fns.push(f);
    }
    let mut next = 0u32;
    let mut count = 0usize;
    let mut entry_out = Vec::new();
    let mut map = HashMap::new();
    inline_block(
        &module.entry.body,
        &flat_fns,
        &[],
        &mut map,
        &mut next,
        &mut count,
        &mut entry_out,
    )?;
    let results = module.entry.results.iter().map(|r| map[&r.0]).collect();
    let mut entry = Function {
        name: module.entry.name.clone(),
        args: module.entry.args.clone(),
        body: entry_out,
        results,
        bindings: Vec::new(),
    };
    renumber_function(&mut entry);
    let mut out = module.clone();
    out.functions.clear();
    out.entry = entry;
    Ok(out)
}

fn inline_block(
    body: &[Instruction],
    fns: &[Function],
    args: &[ValueId],
    map: &mut HashMap<u32, ValueId>,
    next: &mut u32,
    count: &mut usize,
    out: &mut Vec<Instruction>,
) -> Result<(), AdjointError> {
    let take = |id: ValueId, map: &HashMap<u32, ValueId>| map.get(&id.0).copied().unwrap_or(id);
    for inst in body {
        *count += 1;
        if *count > MAX_FLATTENED_INSTRUCTIONS {
            return Err(AdjointError::new(
                "kernel exceeds adjoint call-flattening instruction limit",
            ));
        }
        if let Op::Arg(k) = inst.op
            && let Some(&arg_id) = args.get(k as usize)
        {
            map.insert(inst.id.0, arg_id);
            continue;
        }
        if let Op::Call(callee_idx, ref call_args) = inst.op {
            let callee = &fns[callee_idx as usize];
            let actuals: Vec<ValueId> = call_args.iter().map(|&a| take(a, map)).collect();
            let mut sub_map = HashMap::new();
            inline_block(&callee.body, fns, &actuals, &mut sub_map, next, count, out)?;
            let ret = take(callee.results[0], &sub_map);
            map.insert(inst.id.0, ret);
            continue;
        }
        let fresh = ValueId(*next);
        *next += 1;
        let mut op = inst.op.clone();
        match &mut op {
            Op::If {
                condition,
                then,
                otherwise,
            } => {
                *condition = take(*condition, map);
                *then = inline_nested(then, fns, args, map, next, count)?;
                *otherwise = inline_nested(otherwise, fns, args, map, next, count)?;
            }
            Op::Match {
                scrutinee,
                arms,
                otherwise,
            } => {
                *scrutinee = take(*scrutinee, map);
                for (_, blk) in arms {
                    *blk = inline_nested(blk, fns, args, map, next, count)?;
                }
                *otherwise = inline_nested(otherwise, fns, args, map, next, count)?;
            }
            Op::Loop {
                bound,
                init,
                until,
                body,
                ..
            } => {
                if let Some(b) = bound {
                    *b = take(*b, map);
                }
                *init = take(*init, map);
                if let Some(u) = until {
                    *u = inline_nested(u, fns, args, map, next, count)?;
                }
                *body = inline_nested(body, fns, args, map, next, count)?;
            }
            Op::Each { body, .. } | Op::Lanes { body } => {
                *body = inline_nested(body, fns, args, map, next, count)?;
            }
            other => remap_all_operands(other, &|id| take(id, map)),
        }
        out.push(Instruction {
            id: fresh,
            ty: inst.ty,
            op,
        });
        map.insert(inst.id.0, fresh);
    }
    Ok(())
}

fn inline_nested(
    blk: &Block,
    fns: &[Function],
    args: &[ValueId],
    outer_map: &HashMap<u32, ValueId>,
    next: &mut u32,
    count: &mut usize,
) -> Result<Block, AdjointError> {
    let mut sub_map = outer_map.clone();
    let mut sub_out = Vec::new();
    inline_block(
        &blk.body,
        fns,
        args,
        &mut sub_map,
        next,
        count,
        &mut sub_out,
    )?;
    let result = sub_map.get(&blk.result.0).copied().unwrap_or(blk.result);
    Ok(Block {
        body: sub_out,
        result,
    })
}

fn remap_all_operands(op: &mut Op, map: &impl Fn(ValueId) -> ValueId) {
    match op {
        Op::Unary(_, a) => *a = map(*a),
        Op::Binary(_, a, b) => {
            *a = map(*a);
            *b = map(*b);
        }
        Op::Construct(parts) | Op::Call(_, parts) | Op::Intrinsic(_, parts) => {
            for p in parts {
                *p = map(*p);
            }
        }
        Op::Extract(a, _) => *a = map(*a),
        Op::Subscript(a, b) => {
            *a = map(*a);
            *b = map(*b);
        }
        Op::At(_, a)
        | Op::AtLinear(_, a)
        | Op::Key(a)
        | Op::Typed(a)
        | Op::Button(a)
        | Op::Stick(a)
        | Op::Emit(a)
        | Op::Spend(a) => *a = map(*a),
        Op::Meet(Some(a)) => *a = map(*a),
        Op::AtFiltered { at, lod, grad, .. } => {
            *at = map(*at);
            if let Some(l) = lod {
                *l = map(*l);
            }
            if let Some((dx, dy)) = grad {
                *dx = map(*dx);
                *dy = map(*dy);
            }
        }
        Op::Part { at, path, .. } => {
            if let Some(a) = at {
                *a = map(*a);
            }
            for step in path {
                if let Step::Index(i) = step {
                    *i = map(*i);
                }
            }
        }
        Op::Put(_, a, b) | Op::Exchange(a, b) => {
            *a = map(*a);
            *b = map(*b);
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Intrinsic, Param, Value};

    fn map_module(
        inputs: Vec<Port>,
        params: Vec<Param>,
        output: Port,
        body: Vec<Instruction>,
        result: ValueId,
    ) -> Validated {
        let mut requires = Capabilities::none();
        requires.insert(Capability::FieldRead);
        requires.insert(Capability::FieldWrite);
        let module = Module {
            manifest: Manifest {
                id: KernelId::new("test.ad", 1).unwrap(),
                mode: Mode::Map,
                requires,
                inputs,
                params,
                outputs: vec![output],
                memories: Vec::new(),
                budget: crate::DEFAULT_BUDGET,
            },
            structs: Vec::new(),
            functions: Vec::new(),
            entry: Function {
                name: "entry".to_owned(),
                args: Vec::new(),
                body,
                results: vec![result],
                bindings: Vec::new(),
            },
            merge: None,
            init: None,
        };
        validate(module).unwrap()
    }

    #[test]
    fn validates_pointwise_param_and_scatter_adjoints() {
        let float_port = |name: &str| Port {
            name: name.to_owned(),
            ty: PortType {
                element: Type::Float,
                shape: Shape::Rows,
                schema: Schema::new(vec![Scalar::Float]),
            },
        };
        // y = sin(sample(x) * param(gain) + at(w, 0))
        let fwd = map_module(
            vec![float_port("x"), float_port("w")],
            vec![Param {
                name: "gain".to_owned(),
                ty: Type::Float,
                default: Value::Float(2.0),
            }],
            float_port("out"),
            vec![
                Instruction {
                    id: ValueId(0),
                    ty: Type::Float,
                    op: Op::Sample(0),
                },
                Instruction {
                    id: ValueId(1),
                    ty: Type::Float,
                    op: Op::Param(0),
                },
                Instruction {
                    id: ValueId(2),
                    ty: Type::Float,
                    op: Op::Binary(BinaryOp::Mul, ValueId(0), ValueId(1)),
                },
                Instruction {
                    id: ValueId(3),
                    ty: Type::Int,
                    op: Op::Const(Value::Int(0)),
                },
                Instruction {
                    id: ValueId(4),
                    ty: Type::Float,
                    op: Op::At(1, ValueId(3)),
                },
                Instruction {
                    id: ValueId(5),
                    ty: Type::Float,
                    op: Op::Binary(BinaryOp::Add, ValueId(2), ValueId(4)),
                },
                Instruction {
                    id: ValueId(6),
                    ty: Type::Float,
                    op: Op::Intrinsic(Intrinsic::Sin, vec![ValueId(5)]),
                },
            ],
            ValueId(6),
        );

        let dx = adjoint(&fwd, AdjointTarget::Input(0)).unwrap();
        assert_eq!(dx.kind, AdjointKind::PointwiseMap);
        assert!(dx.reconstruct.is_none());

        let dw = adjoint(&fwd, AdjointTarget::Input(1)).unwrap();
        assert_eq!(dw.kind, AdjointKind::FixedPointScatter { float_words: 1 });
        assert!(dw.reconstruct.is_some());

        let dg = adjoint(&fwd, AdjointTarget::Param(0)).unwrap();
        assert_eq!(dg.kind, AdjointKind::ParamReduce);
        assert!(dg.vjp.merge.is_some());
    }

    #[test]
    fn rejects_unsupported_modes_and_non_diff_targets() {
        let mut requires = Capabilities::none();
        requires.insert(Capability::FieldWrite);
        let group_mod = validate(Module {
            manifest: Manifest {
                id: KernelId::new("test.grp", 1).unwrap(),
                mode: Mode::Group { size: 16 },
                requires,
                inputs: Vec::new(),
                params: Vec::new(),
                outputs: vec![Port {
                    name: "out".to_owned(),
                    ty: PortType {
                        element: Type::Float,
                        shape: Shape::Rows,
                        schema: Schema::new(vec![Scalar::Float]),
                    },
                }],
                memories: Vec::new(),
                budget: crate::DEFAULT_BUDGET,
            },
            structs: Vec::new(),
            functions: Vec::new(),
            entry: Function {
                name: "entry".to_owned(),
                args: Vec::new(),
                body: vec![Instruction {
                    id: ValueId(0),
                    ty: Type::Float,
                    op: Op::Const(Value::Float(1.0)),
                }],
                results: vec![ValueId(0)],
                bindings: Vec::new(),
            },
            merge: None,
            init: None,
        })
        .unwrap();
        assert!(adjoint(&group_mod, AdjointTarget::Input(0)).is_err());

        let int_in = map_module(
            vec![Port {
                name: "idx".to_owned(),
                ty: PortType {
                    element: Type::Int,
                    shape: Shape::Rows,
                    schema: Schema::new(vec![Scalar::Int]),
                },
            }],
            Vec::new(),
            Port {
                name: "out".to_owned(),
                ty: PortType {
                    element: Type::Float,
                    shape: Shape::Rows,
                    schema: Schema::new(vec![Scalar::Float]),
                },
            },
            vec![
                Instruction {
                    id: ValueId(0),
                    ty: Type::Int,
                    op: Op::Sample(0),
                },
                Instruction {
                    id: ValueId(1),
                    ty: Type::Float,
                    op: Op::Intrinsic(Intrinsic::ToFloat, vec![ValueId(0)]),
                },
            ],
            ValueId(1),
        );
        assert!(adjoint(&int_in, AdjointTarget::Input(0)).is_err());
    }

    #[test]
    fn accepts_additive_struct_reduce_merge_and_rejects_non_additive_merge() {
        let mut requires = Capabilities::none();
        requires.insert(Capability::FieldRead);
        requires.insert(Capability::FieldWrite);
        let loss_ty = Type::Struct(0);
        let loss_def = StructDef::record(
            "Loss",
            vec![
                Field {
                    name: "sum".to_owned(),
                    ty: Type::Float,
                },
                Field {
                    name: "count".to_owned(),
                    ty: Type::Int,
                },
            ],
        );
        let make_reduce = |merge_op: BinaryOp| {
            validate(Module {
                manifest: Manifest {
                    id: KernelId::new("test.red_merge", 1).unwrap(),
                    mode: Mode::Reduce,
                    requires,
                    inputs: vec![Port {
                        name: "x".to_owned(),
                        ty: PortType {
                            element: Type::Float,
                            shape: Shape::Rows,
                            schema: Schema::new(vec![Scalar::Float]),
                        },
                    }],
                    params: Vec::new(),
                    outputs: vec![Port {
                        name: "out".to_owned(),
                        ty: PortType {
                            element: loss_ty,
                            shape: Shape::Rows,
                            schema: Schema::new(vec![Scalar::Float, Scalar::Int]),
                        },
                    }],
                    memories: Vec::new(),
                    budget: crate::DEFAULT_BUDGET,
                },
                structs: vec![loss_def.clone()],
                functions: Vec::new(),
                entry: Function {
                    name: "entry".to_owned(),
                    args: Vec::new(),
                    body: vec![
                        Instruction {
                            id: ValueId(0),
                            ty: Type::Float,
                            op: Op::Sample(0),
                        },
                        Instruction {
                            id: ValueId(1),
                            ty: Type::Float,
                            op: Op::Binary(BinaryOp::Mul, ValueId(0), ValueId(0)),
                        },
                        Instruction {
                            id: ValueId(2),
                            ty: Type::Int,
                            op: Op::Const(crate::Value::Int(1)),
                        },
                        Instruction {
                            id: ValueId(3),
                            ty: loss_ty,
                            op: Op::Construct(vec![ValueId(1), ValueId(2)]),
                        },
                    ],
                    results: vec![ValueId(3)],
                    bindings: Vec::new(),
                },
                merge: Some(Function {
                    name: "merge".to_owned(),
                    args: vec![loss_ty, loss_ty],
                    body: vec![
                        Instruction {
                            id: ValueId(0),
                            ty: loss_ty,
                            op: Op::Arg(0),
                        },
                        Instruction {
                            id: ValueId(1),
                            ty: loss_ty,
                            op: Op::Arg(1),
                        },
                        Instruction {
                            id: ValueId(2),
                            ty: Type::Float,
                            op: Op::Extract(ValueId(0), 0),
                        },
                        Instruction {
                            id: ValueId(3),
                            ty: Type::Float,
                            op: Op::Extract(ValueId(1), 0),
                        },
                        Instruction {
                            id: ValueId(4),
                            ty: Type::Float,
                            op: Op::Binary(merge_op, ValueId(2), ValueId(3)),
                        },
                        Instruction {
                            id: ValueId(5),
                            ty: Type::Int,
                            op: Op::Extract(ValueId(0), 1),
                        },
                        Instruction {
                            id: ValueId(6),
                            ty: Type::Int,
                            op: Op::Extract(ValueId(1), 1),
                        },
                        Instruction {
                            id: ValueId(7),
                            ty: Type::Int,
                            op: Op::Binary(BinaryOp::Add, ValueId(5), ValueId(6)),
                        },
                        Instruction {
                            id: ValueId(8),
                            ty: loss_ty,
                            op: Op::Construct(vec![ValueId(4), ValueId(7)]),
                        },
                    ],
                    results: vec![ValueId(8)],
                    bindings: Vec::new(),
                }),
                init: None,
            })
            .unwrap()
        };

        let ok_mod = make_reduce(BinaryOp::Add);
        let all = adjoint_all(&ok_mod).unwrap();
        assert_eq!(all.len(), 1);
        assert_eq!(all[0].kind, AdjointKind::PointwiseMap);

        let bad_mod = make_reduce(BinaryOp::Mul);
        assert!(adjoint(&bad_mod, AdjointTarget::Input(0)).is_err());
    }
}
