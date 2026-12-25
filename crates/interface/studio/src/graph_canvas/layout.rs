//! Topological layout algorithms (`nebula`, `ring`, `flow`, `seed`) and
//! node-to-parameter extraction helpers for [`super::GraphCanvas`].

use std::collections::{BTreeMap, HashMap, HashSet};

use entelechy_graph::{DomainExpr, DomainSpec, Node, ParamValue};

use super::{CARD_H, GraphEdge, GraphItem, GraphLayoutMode};

/// Collects every `GraphParam` name referenced by a single node's `params` or `domain`.
pub(super) fn collect_node_graph_params(
    node: &Node,
    declared: &HashSet<&str>,
    out: &mut HashSet<String>,
) {
    for val in node.params.values() {
        if let ParamValue::Graph(name) = val
            && declared.contains(name.as_str())
        {
            out.insert(name.clone());
        }
    }
    if let Some(DomainSpec::Expr(expr)) = &node.domain {
        collect_domain_params(expr, declared, out);
    }
}

fn collect_domain_params(expr: &DomainExpr, declared: &HashSet<&str>, out: &mut HashSet<String>) {
    match expr {
        DomainExpr::Name(name) => {
            if declared.contains(name.as_str()) {
                out.insert(name.clone());
            }
        }
        DomainExpr::Vector(items) | DomainExpr::Call(_, items) => {
            for item in items {
                collect_domain_params(item, declared, out);
            }
        }
        DomainExpr::Neg(inner) => collect_domain_params(inner, declared, out),
        DomainExpr::Binary(_, lhs, rhs) => {
            collect_domain_params(lhs, declared, out);
            collect_domain_params(rhs, declared, out);
        }
        DomainExpr::Int(_)
        | DomainExpr::Float(_)
        | DomainExpr::Count(_)
        | DomainExpr::Size(_)
        | DomainExpr::Value(_, _)
        | DomainExpr::Context(_) => {}
    }
}

pub(super) fn subgraph_prefix(node_id: &str) -> Option<&str> {
    let idx = node_id.find('.')?;
    (idx > 0).then_some(&node_id[..idx])
}

pub(super) fn short_kernel_name(kernel: &str) -> String {
    let no_ver = kernel.split('@').next().unwrap_or(kernel);
    no_ver.rsplit('.').next().unwrap_or(no_ver).to_owned()
}

pub(super) fn fnv1a_step(hash: u64, byte: u8) -> u64 {
    (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3)
}

pub(super) fn str_phase(s: &str) -> f32 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for b in s.bytes() {
        h = fnv1a_step(h, b);
    }
    ((h >> 32) as u32 % 10_000) as f32 / 10_000.0
}

pub(super) fn edge_phase(from: &str, to: &str) -> f32 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for b in from.bytes() {
        h = fnv1a_step(h, b);
    }
    h = fnv1a_step(h, b'>');
    for b in to.bytes() {
        h = fnv1a_step(h, b);
    }
    ((h >> 32) as u32 % 10_000) as f32 / 10_000.0
}

/// Deterministic PRNG matching Web Studio's `seededRand(1)` for reproducible constellations.
struct SeededRng(u32);

impl SeededRng {
    fn next_f64(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x6d2b_79f5);
        let mut t = self.0;
        t = (t ^ (t >> 15)).wrapping_mul(t | 1);
        t ^= t.wrapping_add((t ^ (t >> 7)).wrapping_mul(t | 61));
        f64::from(t ^ (t >> 14)) / 4_294_967_296.0
    }
}

/// Computes world-space positions for all 4 layout modes (`Nebula`, `Ring`, `Flow`, `Seed`).
pub(super) fn compute_positions(
    items: &mut [GraphItem],
    edges: &[GraphEdge],
    mode: GraphLayoutMode,
) {
    let n = items.len();
    if n == 0 {
        return;
    }

    // Group and 2-pass barycenter-order layers by topological rank.
    let mut order_by_rank: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (idx, it) in items.iter().enumerate() {
        order_by_rank.entry(it.rank).or_default().push(idx);
    }
    let ranks: Vec<usize> = order_by_rank.keys().copied().collect();
    let mut place = vec![0usize; n];
    for &rk in &ranks {
        for (k, &idx) in order_by_rank[&rk].iter().enumerate() {
            place[idx] = k;
        }
    }
    // Pre-build incoming non-state adjacency list so barycenter sort is O(V + E) instead of O(V * E).
    let mut incoming: Vec<Vec<usize>> = vec![Vec::new(); n];
    for e in edges {
        if !e.state && e.from_idx < n && e.to_idx < n && e.from_idx != e.to_idx {
            incoming[e.to_idx].push(e.from_idx);
        }
    }
    for _ in 0..2 {
        for &rk in &ranks {
            let arr = order_by_rank.get_mut(&rk).expect("rank present");
            arr.sort_by(|&ia, &ib| {
                let avg = |target: usize| -> f64 {
                    let srcs = &incoming[target];
                    if srcs.is_empty() {
                        place[target] as f64
                    } else {
                        let sum: f64 = srcs.iter().map(|&s| place[s] as f64).sum();
                        sum / srcs.len() as f64
                    }
                };
                avg(ia)
                    .partial_cmp(&avg(ib))
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            for (k, &idx) in arr.iter().enumerate() {
                place[idx] = k;
            }
        }
    }

    match mode {
        GraphLayoutMode::Nebula => {
            let mut rng = SeededRng(1);
            let mut by_layer: Vec<usize> = (0..n).collect();
            by_layer.sort_by_key(|&i| (items[i].rank, i));
            let mut x = vec![0.0f64; n];
            let mut y = vec![0.0f64; n];
            for (k, &i) in by_layer.iter().enumerate() {
                let rad = 76.0 * ((k as f64) + 0.5).sqrt();
                let ang = (k as f64) * 2.399_963_2;
                x[i] = rad * ang.cos();
                y[i] = rad * ang.sin();
            }
            let links: Vec<(usize, usize, f64)> = edges
                .iter()
                .filter_map(|e| {
                    (e.from_idx < n && e.to_idx < n && e.from_idx != e.to_idx).then_some((
                        e.from_idx,
                        e.to_idx,
                        if e.state { 0.35 } else { 1.0 },
                    ))
                })
                .collect();

            let spring_l = 148.0;
            let cell = 340.0;
            let steps = 220usize;
            let mut fx = vec![0.0f64; n];
            let mut fy = vec![0.0f64; n];
            let mut grid: HashMap<(i32, i32), Vec<usize>> = HashMap::new();

            for step in 0..steps {
                let heat = 52.0 * (1.0 - step as f64 / steps as f64) + 2.0;
                fx.fill(0.0);
                fy.fill(0.0);
                grid.clear();
                for i in 0..n {
                    let key = ((x[i] / cell).floor() as i32, (y[i] / cell).floor() as i32);
                    grid.entry(key).or_default().push(i);
                }
                for (&(cx, cy), ids) in &grid {
                    for dx_c in -1..=1 {
                        for dy_c in -1..=1 {
                            let Some(nb) = grid.get(&(cx + dx_c, cy + dy_c)) else {
                                continue;
                            };
                            for &i in ids {
                                for &j in nb {
                                    if j <= i {
                                        continue;
                                    }
                                    let mut dx = x[i] - x[j];
                                    let mut dy = y[i] - y[j];
                                    let mut d2 = dx * dx + dy * dy;
                                    if d2 < 1.0 {
                                        dx = rng.next_f64() * 2.0 - 1.0;
                                        dy = rng.next_f64() * 2.0 - 1.0;
                                        d2 = 1.0;
                                    }
                                    if d2 > cell * cell {
                                        continue;
                                    }
                                    let f = (spring_l * spring_l) / d2;
                                    fx[i] += dx * f;
                                    fy[i] += dy * f;
                                    fx[j] -= dx * f;
                                    fy[j] -= dy * f;
                                }
                            }
                        }
                    }
                }
                for &(ia, ib, w) in &links {
                    let dx = x[ib] - x[ia];
                    let dy = y[ib] - y[ia];
                    let d = dx.hypot(dy).max(1.0);
                    let f = (w * d) / spring_l;
                    fx[ia] += dx * f;
                    fy[ia] += dy * f;
                    fx[ib] -= dx * f;
                    fy[ib] -= dy * f;
                }
                for i in 0..n {
                    fx[i] -= x[i] * 0.024;
                    fy[i] -= y[i] * 0.024;
                    let m = fx[i].hypot(fy[i]).max(1.0);
                    let step_s = m.min(heat) / m;
                    x[i] += fx[i] * step_s;
                    y[i] += fy[i] * step_s;
                }
            }

            // Differential spiral arm rotation.
            let far = (0..n).fold(1.0f64, |acc, i| acc.max(x[i].hypot(y[i])));
            for i in 0..n {
                let rad = x[i].hypot(y[i]);
                let ang = y[i].atan2(x[i]) + 2.1 * (rad / far).powf(1.3);
                x[i] = rad * ang.cos();
                y[i] = rad * ang.sin();
            }

            // Non-overlap box push-apart.
            for _ in 0..70 {
                let mut moved = false;
                for i in 0..n {
                    for j in (i + 1)..n {
                        let ox =
                            (f64::from(items[i].w + items[j].w)) * 0.5 + 16.0 - (x[i] - x[j]).abs();
                        let oy = f64::from(CARD_H) + 16.0 - (y[i] - y[j]).abs();
                        if ox <= 0.0 || oy <= 0.0 {
                            continue;
                        }
                        moved = true;
                        if ox * 0.38 < oy {
                            let sx = if x[i] >= x[j] { 1.0 } else { -1.0 };
                            x[i] += sx * ox * 0.5;
                            x[j] -= sx * ox * 0.5;
                        } else {
                            let sy = if y[i] >= y[j] { 1.0 } else { -1.0 };
                            y[i] += sy * oy * 0.5;
                            y[j] -= sy * oy * 0.5;
                        }
                    }
                }
                if !moved {
                    break;
                }
            }

            let cx = x.iter().sum::<f64>() / n as f64;
            let cy = y.iter().sum::<f64>() / n as f64;
            for i in 0..n {
                items[i].base_x = (x[i] - cx) as f32 - items[i].w * 0.5;
                items[i].base_y = (y[i] - cy) as f32 - CARD_H * 0.5;
            }
        }
        GraphLayoutMode::Ring => {
            let mut radius = 0.0f64;
            let mut angles: HashMap<usize, f64> = HashMap::new();
            let gx = 24.0;
            let gy = 44.0;
            for &rk in &ranks {
                let ids = &order_by_rank[&rk];
                let circum: f64 = ids.iter().map(|&i| f64::from(items[i].w) + gx).sum();
                let need = circum / std::f64::consts::TAU;
                let max_w = ids
                    .iter()
                    .map(|&i| f64::from(items[i].w))
                    .fold(80.0f64, f64::max);
                let step = max_w * 0.68 + gy;
                radius = if radius > 0.0 || ids.len() > 1 {
                    (radius + step).max(need)
                } else {
                    need
                };

                let mut want: Vec<(f64, usize)> = ids
                    .iter()
                    .enumerate()
                    .map(|(k, &i)| {
                        let mut sin_s = 0.0;
                        let mut cos_s = 0.0;
                        let mut cnt = 0usize;
                        for &src in &incoming[i] {
                            if let Some(&a) = angles.get(&src) {
                                sin_s += a.sin();
                                cos_s += a.cos();
                                cnt += 1;
                            }
                        }
                        if cnt == 0 {
                            (
                                std::f64::consts::TAU * k as f64 / ids.len().max(1) as f64,
                                i,
                            )
                        } else {
                            let mut a = sin_s.atan2(cos_s);
                            if a < 0.0 {
                                a += std::f64::consts::TAU;
                            }
                            (a, i)
                        }
                    })
                    .collect();
                want.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
                let gaps: Vec<f64> = want
                    .iter()
                    .map(|&(_, i)| (f64::from(items[i].w) + gx) / radius.max(1.0))
                    .collect();
                let mut angs: Vec<f64> = want.iter().map(|&(a, _)| a).collect();
                for _ in 0..(angs.len() * 2) {
                    for k in 1..angs.len() {
                        let least = (gaps[k - 1] + gaps[k]) * 0.5;
                        if angs[k] - angs[k - 1] < least {
                            angs[k] = angs[k - 1] + least;
                        }
                    }
                }
                for (k, &(_, i)) in want.iter().enumerate() {
                    let a = angs[k];
                    angles.insert(i, a);
                    items[i].base_x = (a.sin() * radius) as f32 - items[i].w * 0.5;
                    items[i].base_y = (-a.cos() * radius) as f32 - CARD_H * 0.5;
                }
            }
        }
        GraphLayoutMode::Flow => {
            let mut cur_x = 0.0f32;
            let col_gap = 62.0f32;
            let row_gap = 18.0f32;
            for &rk in &ranks {
                let ids = &order_by_rank[&rk];
                let col_w = ids.iter().map(|&i| items[i].w).fold(92.0f32, f32::max);
                let total_h: f32 = ids.iter().map(|&i| items[i].h).sum::<f32>()
                    + ids.len().saturating_sub(1) as f32 * row_gap;
                let mut cur_y = -total_h * 0.5;
                for &i in ids {
                    items[i].base_x = cur_x;
                    items[i].base_y = cur_y;
                    cur_y += items[i].h + row_gap;
                }
                cur_x += col_w + col_gap;
            }
            let mid_x = (cur_x - col_gap).max(0.0) * 0.5;
            for it in items.iter_mut() {
                it.base_x -= mid_x;
            }
        }
        GraphLayoutMode::Seed => {
            // Bottom-to-top vertical Living Seed DAG: rank 0 roots at the bottom,
            // higher ranks rising upward symmetrically to outputs crowning the top.
            let col_gap = 26.0f32;
            let row_gap = 48.0f32;
            let row_heights: Vec<f32> = ranks
                .iter()
                .map(|rk| {
                    order_by_rank[rk]
                        .iter()
                        .map(|&i| items[i].h)
                        .fold(CARD_H, f32::max)
                })
                .collect();
            let total_h: f32 =
                row_heights.iter().sum::<f32>() + ranks.len().saturating_sub(1) as f32 * row_gap;
            let mut cur_y = total_h * 0.5;
            for (r_idx, &rk) in ranks.iter().enumerate() {
                let ids = &order_by_rank[&rk];
                let rh = row_heights[r_idx];
                cur_y -= rh;
                let row_w: f32 = ids.iter().map(|&i| items[i].w).sum::<f32>()
                    + ids.len().saturating_sub(1) as f32 * col_gap;
                let mut cur_x = -row_w * 0.5;
                for &i in ids {
                    items[i].base_x = cur_x;
                    items[i].base_y = cur_y + (rh - items[i].h) * 0.5;
                    cur_x += items[i].w + col_gap;
                }
                cur_y -= row_gap;
            }
        }
    }
}
