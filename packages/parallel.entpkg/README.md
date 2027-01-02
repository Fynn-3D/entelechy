# parallel

The data-parallel algorithms other packages build on: a stable sort of
integer keys, the compaction of flagged rows, runs of entries laid out
by owner, connected components of nodes joined by edges, a parallel
dynamic slot pool (free-list allocator), and unbounded collision-free
2D/3D spatial hash indexes with variable-length jagged CSR helpers.

**Layer:** Foundation. **Uses:** no other package.

```text
use "parallel.entpkg";
```

## Kernels

- `kernels/compact.ent` — Stream compaction, the three steps, over a row
  of flags where a non-zero flag keeps that element's index. Kernels:
  `parallel.compact_blank@1`, `parallel.compact_offsets@1`,
  `parallel.compact_total@1`, `parallel.compact_gather@1`.
- `kernels/components.ent` — Connected components: the nodes an edge
  joins share a label, the least index of their component, found by
  hooking roots under roots and flattening the trees, a few passes.
  Kernels: `parallel.components_start@1`, `parallel.components_hook@1`,
  `parallel.components_flatten@1`, `parallel.components_apart@1`.
- `kernels/pool.ent` — Parallel dynamic generational slot pool (free-list
  allocator) over a fixed-capacity liveness + generation row: frees
  flagged slots, batch-allocates lowest-index free slots in one
  `prefix with sum` pass, and bumps `gen` on spawn to prevent ABA
  dangling handles (`pool_handle`, `pool_is_live`). Kernels:
  `parallel.pool_survivors@1`, `parallel.pool_free_rank@1`,
  `parallel.pool_alloc@1`.
- `kernels/runs.ent` — Runs. Kernels: `parallel.runs_ends@1`,
  `parallel.runs_entries@1`, `parallel.runs_slots@1`.
- `kernels/sort.ent` — A permutation that puts a row of integer keys in
  order. Kernels: `parallel.sort_identity@1`, `parallel.sort_blank@1`,
  `parallel.sort_next_bit@1`, `parallel.sort_zeros@1`,
  `parallel.sort_place@1`.
- `kernels/sparse.ent` — Unbounded 2D & 3D collision-free spatial hash
  indexes, multi-entity bucket iterators, and dynamic jagged CSR helpers
  (`sparse_hash_2d`, `sparse_hash_3d`, `sparse_bucket_2d`,
  `sparse_bucket_3d`, `sparse_lookup_2d`, `sparse_lookup_3d`,
  `jagged_range`). Kernels: `parallel.sparse_zero@1`,
  `parallel.sparse_keys_2d@1`, `parallel.sparse_keys_3d@1`,
  `parallel.jagged_keys@1`, `parallel.sparse_count_buckets@1`.

## Graph presets

- `graphs/compact.esn` — Filters a row, stream compaction.
- `graphs/components.esn` — Connected components: every node's label,
  the least index of the nodes the edges join it to.
- `graphs/components_pass.esn` — One pass of `components.esn`.
- `graphs/jagged.esn` — Dynamic variable-length jagged CSR builder over
  live `(owners, alive)` rows (`order`, `counts`, `ends`).
- `graphs/pool_step.esn` — One parallel free-and-spawn step over a
  generational slot pool, returning updated `alive` + `gen`, newly
  spawned slots/count, and compacted active IDs/count for indirect
  sparse updates.
- `graphs/runs.esn` — Runs.
- `graphs/sort.esn` — The permutation that orders `keys`, least
  significant bit first.
- `graphs/sort_pass.esn` — One bit of the sort.
- `graphs/sparse_2d.esn` — Unbounded O(1) collision-free 2D spatial
  hash index over live `IVec2` coordinates (`order`, `counts`, `ends`).
- `graphs/sparse_3d.esn` — Unbounded O(1) collision-free 3D spatial
  hash index over live `IVec3` coordinates (`order`, `counts`, `ends`).

## Tests

`tests/` holds scenes and their replays, run on every backend:
`components.replay`, `rows.replay`, `sparse.replay`. Every Kernel of the package is reached by one of them.

Used by the [culled](../../examples/culled/README.md), [physics](../../examples/physics/README.md), [surface](../../examples/surface/README.md), [swarm](../../examples/swarm/README.md) examples.
