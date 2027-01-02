//! Core zero-dependency E-Graph data structure: union-find, hash-consing,
//! congruence closure, constant-folding e-class analysis, proof witness trail,
//! and Bellman-Ford cost-guided extraction.

use std::collections::{BTreeSet, HashMap};

use crate::{BinaryOp, Intrinsic, Type, UnaryOp};

/// Canonical identifier of an equivalence class (e-class) inside an [`EGraph`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Id(pub u32);

/// Exact scalar constant value tracked by e-class analysis.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ConstVal {
    /// IEEE-754 `f32` bit pattern.
    Float(u32),
    /// IEEE-754 `f64` bit pattern.
    Double(u64),
    /// 32-bit signed integer.
    Int(i32),
    /// 64-bit signed integer.
    Long(i64),
    /// Boolean value.
    Bool(bool),
}

impl ConstVal {
    /// Returns the finite `f32` value if this is a finite `Float`.
    pub fn as_finite_f32(self) -> Option<f32> {
        match self {
            Self::Float(bits) => {
                let v = f32::from_bits(bits);
                v.is_finite().then_some(v)
            }
            _ => None,
        }
    }

    /// Returns the finite `f64` value if this is a finite `Double`.
    pub fn as_finite_f64(self) -> Option<f64> {
        match self {
            Self::Double(bits) => {
                let v = f64::from_bits(bits);
                v.is_finite().then_some(v)
            }
            _ => None,
        }
    }

    /// Returns `true` if this constant is exact numeric zero (`0`, `0.0`, `-0.0`).
    pub fn is_zero(self) -> bool {
        match self {
            Self::Float(bits) => f32::from_bits(bits) == 0.0,
            Self::Double(bits) => f64::from_bits(bits) == 0.0,
            Self::Int(v) => v == 0,
            Self::Long(v) => v == 0,
            Self::Bool(_) => false,
        }
    }

    /// Returns `true` if this constant is exact numeric one (`1`, `1.0`).
    pub fn is_one(self) -> bool {
        match self {
            Self::Float(bits) => f32::from_bits(bits) == 1.0,
            Self::Double(bits) => f64::from_bits(bits) == 1.0,
            Self::Int(v) => v == 1,
            Self::Long(v) => v == 1,
            Self::Bool(_) => false,
        }
    }

    /// Returns `true` if this constant is exact numeric negative one (`-1`, `-1.0`).
    pub fn is_neg_one(self) -> bool {
        match self {
            Self::Float(bits) => f32::from_bits(bits) == -1.0,
            Self::Double(bits) => f64::from_bits(bits) == -1.0,
            Self::Int(v) => v == -1,
            Self::Long(v) => v == -1,
            Self::Bool(_) => false,
        }
    }

    /// Returns `true` if this constant is a finite non-zero number.
    pub fn is_nonzero_finite(self) -> bool {
        match self {
            Self::Float(bits) => {
                let v = f32::from_bits(bits);
                v.is_finite() && v != 0.0
            }
            Self::Double(bits) => {
                let v = f64::from_bits(bits);
                v.is_finite() && v != 0.0
            }
            Self::Int(v) => v != 0,
            Self::Long(v) => v != 0,
            Self::Bool(_) => false,
        }
    }

    /// Corresponding [`Type`].
    pub fn ty(self) -> Type {
        match self {
            Self::Float(_) => Type::Float,
            Self::Double(_) => Type::Double,
            Self::Int(_) => Type::Int,
            Self::Long(_) => Type::Long,
            Self::Bool(_) => Type::Bool,
        }
    }
}

/// One typed e-node in the E-Graph representing a pure IR operation or an
/// opaque symbolic leaf.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum ENode {
    /// Constant scalar literal.
    Const(ConstVal),
    /// Manifest parameter by positional index.
    Param(u32),
    /// Function argument by positional index.
    Arg(u32),
    /// `sample(input)` by positional index.
    Sample(u32),
    /// `count(input)` by positional index.
    Count(u32),
    /// `size(input)` by positional index.
    Size(u32),
    /// `coord()`.
    Coord,
    /// `domain()`.
    Domain,
    /// `element()`.
    Element,
    /// `time()`.
    Time,
    /// `clock()`.
    Clock,
    /// `lane()`.
    Lane,
    /// Opaque leaf (control-flow result, memory read, or symbolic variable).
    Opaque(u32),
    /// Unary operation.
    Unary(UnaryOp, Id),
    /// Binary operation.
    Binary(BinaryOp, Id, Id),
    /// Pure math intrinsic.
    Intrinsic(Intrinsic, Vec<Id>),
    /// Vector, matrix, or struct construction.
    Construct(Vec<Id>),
    /// Field or lane extraction at a constant index.
    Extract(Id, u32),
    /// Pure structured conditional `if cond { then } else { otherwise }` (used
    /// during symbolic equivalence proofs; never lowered back to codegen IR).
    If(Id, Id, Id),
}

impl ENode {
    /// Returns a canonicalized copy with all child [`Id`]s resolved via `find`.
    pub fn canonicalize(&self, find: impl Fn(Id) -> Id) -> Self {
        match self {
            Self::Unary(op, a) => Self::Unary(*op, find(*a)),
            Self::Binary(op, a, b) => Self::Binary(*op, find(*a), find(*b)),
            Self::Intrinsic(intr, args) => {
                Self::Intrinsic(*intr, args.iter().map(|&id| find(id)).collect())
            }
            Self::Construct(parts) => Self::Construct(parts.iter().map(|&id| find(id)).collect()),
            Self::Extract(src, idx) => Self::Extract(find(*src), *idx),
            Self::If(c, t, e) => Self::If(find(*c), find(*t), find(*e)),
            other => other.clone(),
        }
    }

    /// Visits every child e-class id of this node.
    pub fn for_each_child(&self, mut f: impl FnMut(Id)) {
        match self {
            Self::Unary(_, a) | Self::Extract(a, _) => f(*a),
            Self::Binary(_, a, b) => {
                f(*a);
                f(*b);
            }
            Self::If(c, t, e) => {
                f(*c);
                f(*t);
                f(*e);
            }
            Self::Intrinsic(_, args) | Self::Construct(args) => {
                for &id in args {
                    f(id);
                }
            }
            _ => {}
        }
    }

    /// Local execution cost model used by cost-guided extraction (lower is
    /// faster on GPU/JIT).
    pub fn local_cost(&self) -> u32 {
        match self {
            Self::Const(_)
            | Self::Param(_)
            | Self::Arg(_)
            | Self::Sample(_)
            | Self::Count(_)
            | Self::Size(_)
            | Self::Coord
            | Self::Domain
            | Self::Element
            | Self::Time
            | Self::Clock
            | Self::Lane
            | Self::Opaque(_) => 1,
            Self::Extract(_, _) | Self::Construct(_) | Self::Unary(_, _) => 2,
            Self::If(_, _, _) => 4,
            Self::Binary(op, _, _) => match op {
                BinaryOp::Add
                | BinaryOp::Sub
                | BinaryOp::Less
                | BinaryOp::LessEqual
                | BinaryOp::Greater
                | BinaryOp::GreaterEqual
                | BinaryOp::Equal
                | BinaryOp::NotEqual
                | BinaryOp::And
                | BinaryOp::Or
                | BinaryOp::BitAnd
                | BinaryOp::BitOr
                | BinaryOp::BitXor
                | BinaryOp::Shl
                | BinaryOp::Shr
                | BinaryOp::Ushr => 2,
                BinaryOp::Mul => 3,
                BinaryOp::Div | BinaryOp::Rem => 12,
            },
            Self::Intrinsic(intr, _) => match intr {
                Intrinsic::Abs
                | Intrinsic::Min
                | Intrinsic::Max
                | Intrinsic::Sign
                | Intrinsic::Floor
                | Intrinsic::Ceil
                | Intrinsic::Round
                | Intrinsic::Trunc
                | Intrinsic::Fract
                | Intrinsic::Step
                | Intrinsic::ToFloat
                | Intrinsic::ToInt
                | Intrinsic::ToDouble
                | Intrinsic::ToLong
                | Intrinsic::AddWrap
                | Intrinsic::SubWrap
                | Intrinsic::MulWrap
                | Intrinsic::Bits
                | Intrinsic::FromBits
                | Intrinsic::StopGrad
                | Intrinsic::Popcount
                | Intrinsic::Clz
                | Intrinsic::Ctz
                | Intrinsic::Rotl
                | Intrinsic::Rotr
                | Intrinsic::Ult
                | Intrinsic::Mulhi
                | Intrinsic::Umulhi => 2,
                Intrinsic::Fma => 4,
                Intrinsic::Clamp | Intrinsic::Mix => 5,
                Intrinsic::Smoothstep => 8,
                Intrinsic::Udiv | Intrinsic::Urem => 12,
                Intrinsic::Sqrt
                | Intrinsic::Sin
                | Intrinsic::Cos
                | Intrinsic::Tan
                | Intrinsic::Asin
                | Intrinsic::Acos
                | Intrinsic::Atan
                | Intrinsic::Atan2
                | Intrinsic::Exp
                | Intrinsic::Exp2
                | Intrinsic::Log
                | Intrinsic::Log2
                | Intrinsic::Pow
                | Intrinsic::Sinh
                | Intrinsic::Cosh
                | Intrinsic::Tanh => 20,
            },
        }
    }
}

/// Key in the hash-consing table: `(Type, canonical ENode)`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct HashKey(Type, ENode);

/// One equivalence class in the E-Graph.
#[derive(Clone, Debug)]
pub struct EClass {
    /// Canonical id of this class.
    pub id: Id,
    /// Common Entelechy IR type of every node in this class.
    pub ty: Type,
    /// Distinct canonical e-nodes in this class.
    pub nodes: Vec<ENode>,
    /// Parent e-nodes referencing this class, paired with the parent's class id.
    parents: Vec<(Type, ENode, Id)>,
    /// Constant value proven for this class (if any).
    pub constant: Option<ConstVal>,
}

/// One node in an extracted acyclic expression tree/DAG.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExtractedNode {
    /// IR type of this node.
    pub ty: Type,
    /// E-node whose child `Id`s refer to indices inside [`ExtractedExpr::nodes`].
    pub op: ENode,
}

/// Extracted minimum-cost expression DAG rooted at the last element.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExtractedExpr {
    /// Nodes in bottom-up topological order; child `Id(i)` indexes `nodes[i]`.
    pub nodes: Vec<ExtractedNode>,
    /// Root index inside `nodes`.
    pub root: Id,
    /// Total extracted cost.
    pub cost: u64,
}

/// Bounded saturation limits preventing exponential blowup on AC rules.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SaturateLimits {
    /// Maximum rewrite iterations.
    pub max_iters: usize,
    /// Maximum distinct e-nodes across all e-classes.
    pub max_nodes: usize,
    /// Maximum distinct e-classes.
    pub max_eclasses: usize,
}

impl Default for SaturateLimits {
    fn default() -> Self {
        Self {
            max_iters: 24,
            max_nodes: 6_000,
            max_eclasses: 3_000,
        }
    }
}

/// Telemetry returned after equality saturation finishes.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SaturationReport {
    /// Iterations executed.
    pub iterations: usize,
    /// Whether the e-graph reached a true fixed point before hitting limits.
    pub saturated: bool,
    /// Total rewrite unions applied.
    pub rewrites_applied: usize,
    /// Live canonical e-classes after saturation.
    pub eclasses: usize,
    /// Total e-nodes across all live e-classes.
    pub enodes: usize,
    /// Distinct rewrite rule names that fired during saturation (proof witness).
    pub rules_fired: Vec<&'static str>,
}

/// Self-contained E-Graph with union-find, hash-consing, congruence closure,
/// and constant-folding analysis.
#[derive(Default)]
pub struct EGraph {
    uf: Vec<u32>,
    classes: HashMap<Id, EClass>,
    hashcons: HashMap<HashKey, Id>,
    pending: Vec<Id>,
    total_nodes: usize,
    rules_fired: BTreeSet<&'static str>,
    rewrites_applied: usize,
}

impl EGraph {
    /// Creates an empty E-Graph.
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of live canonical e-classes.
    pub fn eclass_count(&self) -> usize {
        self.classes.len()
    }

    /// Number of e-nodes currently tracked across live e-classes.
    pub fn enode_count(&self) -> usize {
        self.total_nodes
    }

    /// Distinct rewrite rules that merged at least two classes.
    pub fn rules_fired(&self) -> Vec<&'static str> {
        self.rules_fired.iter().copied().collect()
    }

    /// Total rewrite unions applied.
    pub fn rewrites_applied(&self) -> usize {
        self.rewrites_applied
    }

    /// Finds the canonical representative of `id` without path compression.
    #[inline]
    pub fn find(&self, mut id: Id) -> Id {
        while self.uf[id.0 as usize] != id.0 {
            id = Id(self.uf[id.0 as usize]);
        }
        id
    }

    /// Finds the canonical representative of `id` with path compression.
    #[inline]
    pub fn find_mut(&mut self, id: Id) -> Id {
        let root = self.find(id);
        let mut cur = id.0;
        while self.uf[cur as usize] != root.0 {
            let next = self.uf[cur as usize];
            self.uf[cur as usize] = root.0;
            cur = next;
        }
        root
    }

    /// Whether `a` and `b` currently belong to the same equivalence class.
    #[inline]
    pub fn equiv(&self, a: Id, b: Id) -> bool {
        self.find(a) == self.find(b)
    }

    /// Borrows the canonical e-class of `id`.
    #[inline]
    pub fn class(&self, id: Id) -> &EClass {
        let root = self.find(id);
        &self.classes[&root]
    }

    /// Iterates every live canonical e-class id in deterministic ascending order.
    pub fn class_ids(&self) -> Vec<Id> {
        let mut ids: Vec<Id> = self.classes.keys().copied().collect();
        ids.sort_unstable();
        ids
    }

    /// Inserts a typed e-node, returning its canonical e-class id.
    /// Automatically folds scalar constants when all children are known constants.
    pub fn add(&mut self, ty: Type, node: ENode) -> Id {
        let canon = node.canonicalize(|c| self.find(c));
        let key = HashKey(ty, canon.clone());
        if let Some(&existing) = self.hashcons.get(&key) {
            return self.find_mut(existing);
        }

        let id = Id(self.uf.len() as u32);
        self.uf.push(id.0);

        let constant = self.eval_const(ty, &canon);

        canon.for_each_child(|child| {
            let root = self.find(child);
            if let Some(c) = self.classes.get_mut(&root) {
                c.parents.push((ty, canon.clone(), id));
            }
        });

        self.hashcons.insert(key, id);
        self.total_nodes += 1;
        self.classes.insert(
            id,
            EClass {
                id,
                ty,
                nodes: vec![canon],
                parents: Vec::new(),
                constant,
            },
        );

        // If constant analysis discovered a scalar constant for a non-Const node,
        // add the `Const` node and union them immediately!
        if let Some(val) = constant
            && !matches!(self.classes[&id].nodes[0], ENode::Const(_))
        {
            let cid = self.add(val.ty(), ENode::Const(val));
            self.union_inner(id, cid, "const_fold");
        }
        self.find_mut(id)
    }

    /// Merges two e-classes of matching type, recording `rule` as a proof
    /// witness if the two classes were previously distinct.
    pub fn union(&mut self, a: Id, b: Id, rule: &'static str) -> bool {
        let ra = self.find_mut(a);
        let rb = self.find_mut(b);
        if ra == rb {
            return false;
        }
        if self.classes[&ra].ty != self.classes[&rb].ty {
            return false;
        }
        self.union_inner(ra, rb, rule)
    }

    fn union_inner(&mut self, a: Id, b: Id, rule: &'static str) -> bool {
        let ra = self.find_mut(a);
        let rb = self.find_mut(b);
        if ra == rb {
            return false;
        }
        // Keep the lower id (or larger class) as representative for determinism.
        let (keep, drop_id) = if ra.0 < rb.0 { (ra, rb) } else { (rb, ra) };
        self.uf[drop_id.0 as usize] = keep.0;
        let dropped = self.classes.remove(&drop_id).expect("live class");
        let kept = self.classes.get_mut(&keep).expect("live class");

        for n in dropped.nodes {
            if !kept.nodes.contains(&n) {
                kept.nodes.push(n);
            } else {
                self.total_nodes = self.total_nodes.saturating_sub(1);
            }
        }
        kept.parents.extend(dropped.parents);
        if kept.constant.is_none() {
            kept.constant = dropped.constant;
        }
        self.pending.push(keep);
        self.rules_fired.insert(rule);
        self.rewrites_applied += 1;
        true
    }

    /// Restores the hash-consing and congruence invariants after a batch of
    /// [`EGraph::union`] calls.
    pub fn rebuild(&mut self) {
        while !self.pending.is_empty() {
            let drained = std::mem::take(&mut self.pending);
            let todo: Vec<Id> = drained
                .into_iter()
                .map(|id| self.find_mut(id))
                .collect::<BTreeSet<_>>()
                .into_iter()
                .collect();
            for id in todo {
                self.repair(id);
            }
        }
    }

    fn repair(&mut self, id: Id) {
        let root = self.find_mut(id);
        let parents = match self.classes.get_mut(&root) {
            Some(c) => std::mem::take(&mut c.parents),
            None => return,
        };

        let mut new_parents: HashMap<(Type, ENode), Id> = HashMap::new();
        for (pty, pnode, pclass) in parents {
            self.hashcons.remove(&HashKey(pty, pnode.clone()));
            let canon = pnode.canonicalize(|c| self.find(c));
            let pclass = self.find_mut(pclass);

            if let Some(&existing) = self.hashcons.get(&HashKey(pty, canon.clone())) {
                let existing = self.find_mut(existing);
                self.union_inner(pclass, existing, "congruence");
            } else {
                self.hashcons.insert(HashKey(pty, canon.clone()), pclass);
            }

            let key = (pty, canon);
            if let Some(&other) = new_parents.get(&key) {
                self.union_inner(pclass, other, "congruence");
            }
            let merged = self.find_mut(pclass);
            new_parents.insert(key, merged);
        }

        // Canonicalize nodes inside `root` and attach updated parent list.
        let root = self.find_mut(root);
        let Some((ty, old_nodes, has_const)) = self
            .classes
            .get_mut(&root)
            .map(|c| (c.ty, std::mem::take(&mut c.nodes), c.constant.is_some()))
        else {
            return;
        };
        let mut dedup = Vec::with_capacity(old_nodes.len());
        let mut seen = HashMap::new();
        for node in old_nodes {
            let canon = node.canonicalize(|ch| self.find(ch));
            if seen.insert(canon.clone(), ()).is_none() {
                dedup.push(canon);
            } else {
                self.total_nodes = self.total_nodes.saturating_sub(1);
            }
        }
        let mut const_union: Option<ConstVal> = None;
        if !has_const {
            for node in &dedup {
                if let Some(v) = self.eval_const(ty, node) {
                    const_union = Some(v);
                    break;
                }
            }
        }
        if let Some(c) = self.classes.get_mut(&root) {
            c.nodes = dedup;
            for ((pty, pnode), pclass) in new_parents {
                c.parents.push((pty, pnode, pclass));
            }
            if let Some(v) = const_union {
                c.constant = Some(v);
            }
        }
        if let Some(v) = const_union {
            let cid = self.add(v.ty(), ENode::Const(v));
            self.union_inner(root, cid, "const_fold");
        }
    }

    /// Evaluates constant folding for an e-node if all its operands are known
    /// constants and the operation cannot trap (no div/rem by 0, no int overflow).
    fn eval_const(&self, ty: Type, node: &ENode) -> Option<ConstVal> {
        match node {
            ENode::Const(v) => Some(*v),
            ENode::Unary(op, a) => {
                let ca = self.classes.get(&self.find(*a))?.constant?;
                match (op, ca) {
                    (UnaryOp::Neg, ConstVal::Float(bits)) => {
                        let v = -f32::from_bits(bits);
                        v.is_finite().then(|| ConstVal::Float(v.to_bits()))
                    }
                    (UnaryOp::Neg, ConstVal::Double(bits)) => {
                        let v = -f64::from_bits(bits);
                        v.is_finite().then(|| ConstVal::Double(v.to_bits()))
                    }
                    (UnaryOp::Neg, ConstVal::Int(v)) => v.checked_neg().map(ConstVal::Int),
                    (UnaryOp::Neg, ConstVal::Long(v)) => v.checked_neg().map(ConstVal::Long),
                    (UnaryOp::Not, ConstVal::Bool(b)) => Some(ConstVal::Bool(!b)),
                    _ => None,
                }
            }
            ENode::Binary(op, a, b) => {
                let ca = self.classes.get(&self.find(*a))?.constant?;
                let cb = self.classes.get(&self.find(*b))?.constant?;
                eval_binary_const(ty, *op, ca, cb)
            }
            ENode::Intrinsic(intr, args) => {
                let mut vals = Vec::with_capacity(args.len());
                for &arg in args {
                    vals.push(self.classes.get(&self.find(arg))?.constant?);
                }
                eval_intrinsic_const(*intr, &vals)
            }
            _ => None,
        }
    }

    /// Computes the minimum-cost acyclic node choice for every reachable
    /// e-class using Bellman-Ford fixed-point relaxation.
    pub(crate) fn best_choices(&self) -> HashMap<Id, (u64, ENode, Type)> {
        let mut best: HashMap<Id, (u64, ENode, Type)> = HashMap::new();

        // Fixed-point relaxation guarantees finding minimum-cost acyclic choices
        // even in cyclic e-graphs.
        let ids = self.class_ids();
        let mut changed = true;
        while changed {
            changed = false;
            for &cid in &ids {
                let class = &self.classes[&cid];
                for node in &class.nodes {
                    let mut total = u64::from(node.local_cost());
                    let mut ready = true;
                    node.for_each_child(|ch| {
                        let ch = self.find(ch);
                        if ch == cid {
                            ready = false;
                            return;
                        }
                        if let Some((child_cost, _, _)) = best.get(&ch) {
                            total = total.saturating_add(*child_cost);
                        } else {
                            ready = false;
                        }
                    });
                    if !ready {
                        continue;
                    }
                    let replace = match best.get(&cid) {
                        None => true,
                        Some((prev, _, _)) => total < *prev,
                    };
                    if replace {
                        best.insert(cid, (total, node.clone(), class.ty));
                        changed = true;
                    }
                }
            }
        }
        best
    }

    /// Computes the deduplicated DAG cost across all `roots` under `best`,
    /// charging each shared e-class once.
    pub(crate) fn dag_cost(&self, best: &HashMap<Id, (u64, ENode, Type)>, roots: &[Id]) -> u64 {
        let mut visited: BTreeSet<Id> = BTreeSet::new();
        let mut stack: Vec<Id> = roots.iter().map(|&r| self.find(r)).collect();
        let mut total = 0u64;
        while let Some(cid) = stack.pop() {
            let cid = self.find(cid);
            if !visited.insert(cid) {
                continue;
            }
            if let Some((_, node, _)) = best.get(&cid) {
                total = total.saturating_add(u64::from(node.local_cost()));
                node.for_each_child(|ch| stack.push(self.find(ch)));
            }
        }
        total
    }

    /// Extracts the minimum-cost acyclic expression DAG rooted at `root` using
    /// Bellman-Ford fixed-point relaxation over all e-classes.
    pub fn extract(&self, root: Id) -> ExtractedExpr {
        let root = self.find(root);
        let best = self.best_choices();

        // Materialize a shared bottom-up DAG from `best` starting at `root`.
        let mut nodes = Vec::new();
        let mut memo: HashMap<Id, Id> = HashMap::new();
        let mut visiting: BTreeSet<Id> = BTreeSet::new();

        fn build(
            egraph: &EGraph,
            cid: Id,
            best: &HashMap<Id, (u64, ENode, Type)>,
            nodes: &mut Vec<ExtractedNode>,
            memo: &mut HashMap<Id, Id>,
            visiting: &mut BTreeSet<Id>,
        ) -> Id {
            let cid = egraph.find(cid);
            if let Some(&idx) = memo.get(&cid) {
                return idx;
            }
            let (_, node, ty) = best.get(&cid).expect("reachable eclass has acyclic node");
            assert!(
                visiting.insert(cid),
                "extracted e-graph choice must be acyclic"
            );
            let mapped = match node {
                ENode::Unary(op, a) => {
                    let na = build(egraph, *a, best, nodes, memo, visiting);
                    ENode::Unary(*op, na)
                }
                ENode::Binary(op, a, b) => {
                    let na = build(egraph, *a, best, nodes, memo, visiting);
                    let nb = build(egraph, *b, best, nodes, memo, visiting);
                    ENode::Binary(*op, na, nb)
                }
                ENode::Intrinsic(intr, args) => {
                    let nargs = args
                        .iter()
                        .map(|&a| build(egraph, a, best, nodes, memo, visiting))
                        .collect();
                    ENode::Intrinsic(*intr, nargs)
                }
                ENode::Construct(parts) => {
                    let nparts = parts
                        .iter()
                        .map(|&p| build(egraph, p, best, nodes, memo, visiting))
                        .collect();
                    ENode::Construct(nparts)
                }
                ENode::Extract(src, idx) => {
                    let nsrc = build(egraph, *src, best, nodes, memo, visiting);
                    ENode::Extract(nsrc, *idx)
                }
                ENode::If(c, t, e) => {
                    let nc = build(egraph, *c, best, nodes, memo, visiting);
                    let nt = build(egraph, *t, best, nodes, memo, visiting);
                    let ne = build(egraph, *e, best, nodes, memo, visiting);
                    ENode::If(nc, nt, ne)
                }
                other => other.clone(),
            };
            visiting.remove(&cid);
            let out_id = Id(nodes.len() as u32);
            nodes.push(ExtractedNode {
                ty: *ty,
                op: mapped,
            });
            memo.insert(cid, out_id);
            out_id
        }

        let extracted_root = build(self, root, &best, &mut nodes, &mut memo, &mut visiting);
        let cost = best.get(&root).map_or(0, |(c, _, _)| *c);
        ExtractedExpr {
            nodes,
            root: extracted_root,
            cost,
        }
    }
}

fn eval_binary_const(ty: Type, op: BinaryOp, a: ConstVal, b: ConstVal) -> Option<ConstVal> {
    match (a, b) {
        (ConstVal::Float(ab), ConstVal::Float(bb)) => {
            let x = f32::from_bits(ab);
            let y = f32::from_bits(bb);
            if !x.is_finite() || !y.is_finite() {
                return None;
            }
            match op {
                BinaryOp::Add => finite_f32(x + y),
                BinaryOp::Sub => finite_f32(x - y),
                BinaryOp::Mul => finite_f32(x * y),
                BinaryOp::Div if y != 0.0 => finite_f32(x / y),
                BinaryOp::Rem if y != 0.0 => finite_f32(x % y),
                BinaryOp::Less => Some(ConstVal::Bool(x < y)),
                BinaryOp::LessEqual => Some(ConstVal::Bool(x <= y)),
                BinaryOp::Greater => Some(ConstVal::Bool(x > y)),
                BinaryOp::GreaterEqual => Some(ConstVal::Bool(x >= y)),
                BinaryOp::Equal => Some(ConstVal::Bool(x == y)),
                BinaryOp::NotEqual => Some(ConstVal::Bool(x != y)),
                _ => None,
            }
        }
        (ConstVal::Double(ab), ConstVal::Double(bb)) => {
            let x = f64::from_bits(ab);
            let y = f64::from_bits(bb);
            if !x.is_finite() || !y.is_finite() {
                return None;
            }
            match op {
                BinaryOp::Add => finite_f64(x + y),
                BinaryOp::Sub => finite_f64(x - y),
                BinaryOp::Mul => finite_f64(x * y),
                BinaryOp::Div if y != 0.0 => finite_f64(x / y),
                BinaryOp::Rem if y != 0.0 => finite_f64(x % y),
                BinaryOp::Less => Some(ConstVal::Bool(x < y)),
                BinaryOp::LessEqual => Some(ConstVal::Bool(x <= y)),
                BinaryOp::Greater => Some(ConstVal::Bool(x > y)),
                BinaryOp::GreaterEqual => Some(ConstVal::Bool(x >= y)),
                BinaryOp::Equal => Some(ConstVal::Bool(x == y)),
                BinaryOp::NotEqual => Some(ConstVal::Bool(x != y)),
                _ => None,
            }
        }
        (ConstVal::Int(x), ConstVal::Int(y)) => match op {
            BinaryOp::Add => x.checked_add(y).map(ConstVal::Int),
            BinaryOp::Sub => x.checked_sub(y).map(ConstVal::Int),
            BinaryOp::Mul => x.checked_mul(y).map(ConstVal::Int),
            BinaryOp::Div if y != 0 => x.checked_div(y).map(ConstVal::Int),
            BinaryOp::Rem if y != 0 => x.checked_rem(y).map(ConstVal::Int),
            BinaryOp::BitAnd => Some(ConstVal::Int(x & y)),
            BinaryOp::BitOr => Some(ConstVal::Int(x | y)),
            BinaryOp::BitXor => Some(ConstVal::Int(x ^ y)),
            BinaryOp::Shl => Some(ConstVal::Int(x.wrapping_shl(y as u32))),
            BinaryOp::Shr => Some(ConstVal::Int(x.wrapping_shr(y as u32))),
            BinaryOp::Ushr => Some(ConstVal::Int(((x as u32).wrapping_shr(y as u32)) as i32)),
            BinaryOp::Less => Some(ConstVal::Bool(x < y)),
            BinaryOp::LessEqual => Some(ConstVal::Bool(x <= y)),
            BinaryOp::Greater => Some(ConstVal::Bool(x > y)),
            BinaryOp::GreaterEqual => Some(ConstVal::Bool(x >= y)),
            BinaryOp::Equal => Some(ConstVal::Bool(x == y)),
            BinaryOp::NotEqual => Some(ConstVal::Bool(x != y)),
            _ => None,
        },
        (ConstVal::Long(x), ConstVal::Long(y)) => match op {
            BinaryOp::Add => x.checked_add(y).map(ConstVal::Long),
            BinaryOp::Sub => x.checked_sub(y).map(ConstVal::Long),
            BinaryOp::Mul => x.checked_mul(y).map(ConstVal::Long),
            BinaryOp::Div if y != 0 => x.checked_div(y).map(ConstVal::Long),
            BinaryOp::Rem if y != 0 => x.checked_rem(y).map(ConstVal::Long),
            BinaryOp::BitAnd => Some(ConstVal::Long(x & y)),
            BinaryOp::BitOr => Some(ConstVal::Long(x | y)),
            BinaryOp::BitXor => Some(ConstVal::Long(x ^ y)),
            BinaryOp::Less => Some(ConstVal::Bool(x < y)),
            BinaryOp::LessEqual => Some(ConstVal::Bool(x <= y)),
            BinaryOp::Greater => Some(ConstVal::Bool(x > y)),
            BinaryOp::GreaterEqual => Some(ConstVal::Bool(x >= y)),
            BinaryOp::Equal => Some(ConstVal::Bool(x == y)),
            BinaryOp::NotEqual => Some(ConstVal::Bool(x != y)),
            _ => None,
        },
        (ConstVal::Bool(x), ConstVal::Bool(y)) => match op {
            BinaryOp::And => Some(ConstVal::Bool(x && y)),
            BinaryOp::Or => Some(ConstVal::Bool(x || y)),
            BinaryOp::Equal => Some(ConstVal::Bool(x == y)),
            BinaryOp::NotEqual => Some(ConstVal::Bool(x != y)),
            _ => None,
        },
        _ => {
            let _ = ty;
            None
        }
    }
}

fn eval_intrinsic_const(intr: Intrinsic, args: &[ConstVal]) -> Option<ConstVal> {
    match (intr, args) {
        (Intrinsic::StopGrad, [x]) => Some(*x),
        (Intrinsic::Abs, [ConstVal::Float(b)]) => finite_f32(f32::from_bits(*b).abs()),
        (Intrinsic::Abs, [ConstVal::Int(x)]) => x.checked_abs().map(ConstVal::Int),
        (Intrinsic::Floor, [ConstVal::Float(b)]) => finite_f32(f32::from_bits(*b).floor()),
        (Intrinsic::Ceil, [ConstVal::Float(b)]) => finite_f32(f32::from_bits(*b).ceil()),
        (Intrinsic::Trunc, [ConstVal::Float(b)]) => finite_f32(f32::from_bits(*b).trunc()),
        (Intrinsic::Sqrt, [ConstVal::Float(b)]) => {
            let v = f32::from_bits(*b);
            (v >= 0.0).then(|| finite_f32(v.sqrt())).flatten()
        }
        (Intrinsic::Sin, [ConstVal::Float(b)]) => {
            finite_f32(crate::math::sin_f32(f32::from_bits(*b)))
        }
        (Intrinsic::Cos, [ConstVal::Float(b)]) => {
            finite_f32(crate::math::cos_f32(f32::from_bits(*b)))
        }
        (Intrinsic::Exp, [ConstVal::Float(b)]) => {
            finite_f32(crate::math::exp_f32(f32::from_bits(*b)))
        }
        (Intrinsic::Log, [ConstVal::Float(b)]) => {
            let v = f32::from_bits(*b);
            (v > 0.0)
                .then(|| finite_f32(crate::math::log_f32(v)))
                .flatten()
        }
        (Intrinsic::Min, [ConstVal::Float(a), ConstVal::Float(b)]) => {
            let x = f32::from_bits(*a);
            let y = f32::from_bits(*b);
            (x.is_finite() && y.is_finite()).then(|| ConstVal::Float(x.min(y).to_bits()))
        }
        (Intrinsic::Max, [ConstVal::Float(a), ConstVal::Float(b)]) => {
            let x = f32::from_bits(*a);
            let y = f32::from_bits(*b);
            (x.is_finite() && y.is_finite()).then(|| ConstVal::Float(x.max(y).to_bits()))
        }
        (Intrinsic::Fma, [ConstVal::Float(a), ConstVal::Float(b), ConstVal::Float(c)]) => {
            let x = f32::from_bits(*a);
            let y = f32::from_bits(*b);
            let z = f32::from_bits(*c);
            (x.is_finite() && y.is_finite() && z.is_finite())
                .then(|| finite_f32(x.mul_add(y, z)))
                .flatten()
        }
        (Intrinsic::ToFloat, [ConstVal::Int(x)]) => finite_f32(*x as f32),
        (Intrinsic::ToInt, [ConstVal::Float(b)]) => {
            let v = f32::from_bits(*b);
            (v.is_finite() && v >= i32::MIN as f32 && v < 2_147_483_648.0)
                .then_some(ConstVal::Int(v as i32))
        }
        _ => None,
    }
}

fn finite_f32(v: f32) -> Option<ConstVal> {
    v.is_finite().then(|| ConstVal::Float(v.to_bits()))
}

fn finite_f64(v: f64) -> Option<ConstVal> {
    v.is_finite().then(|| ConstVal::Double(v.to_bits()))
}
