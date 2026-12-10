# Entelechy Technical Papers

This directory archives frozen, commit-anchored technical papers documenting Entelechy's runtime architecture, formal semantics, empirical benchmarks, and post-quantum world protocol.

> **Archival Policy.** Unlike the live engineering contracts under [`docs/`](../docs/), each paper in `papers/` is a **dated experimental snapshot** anchored to a specific Git commit and verified measurement suite. When later releases change runtime contracts, live contracts are updated in `docs/`; published papers remain reproducible historical records alongside their commit anchors.

---

## Papers

| # | Title | Focus | Commit Anchor | Zenodo DOI | Formats | License |
| --- | --- | --- | --- | --- | --- | --- |
| **01** | **Entelechy: A Unified Typed-Field Dynamic Kernel Runtime for Differentiable, Verifiable, and Multiverse Interactive Systems** | Seven-layer architecture, CoW Typed Fields, six-mode SSA IR, operational semantics, 4 system theorems, AD/BPTT, E-Graphs & interval proofs, causal solver, 32-way GPU Multiverse, MCP & Atom Pen | `b41a826e` | [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25037803.svg)](https://doi.org/10.5281/zenodo.25037803) | [Markdown](01-entelechy-runtime/paper.md) · [LaTeX](01-entelechy-runtime/paper.tex) · [BibTeX](01-entelechy-runtime/references.bib) | CC BY 4.0 |
| **02** | **PQ-EWP: A Post-Quantum, Proof-Carrying, Zero-Trust Protocol for Content-Addressed Interactive Worlds** | Zero-dependency NIST FIPS 202/204/205 (`ML-DSA-65`, `SLH-DSA-128s/f`), pure zero-I/O `.entc` World Capsules, independent receiver-side IR proof re-derivation, zero-trust sandbox, `:fork` → `:capsule` lineage, C/WASM FFI, `.entattest` cross-backend proofs, decoupled RFC 9110 HTTP 402 | `b41a826e` | [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25039166.svg)](https://doi.org/10.5281/zenodo.25039166) | [Markdown](02-pq-ewp/paper.md) · [LaTeX](02-pq-ewp/paper.tex) · [BibTeX](02-pq-ewp/references.bib) | CC BY 4.0 |

---

## Building the LaTeX Sources

Both `.tex` manuscripts use standard TeX Live / arXiv packages (`amsmath`, `amssymb`, `amsthm`, `booktabs`, `geometry`, `hyperref`, `listings`, `microtype`, `xcolor`, `enumitem`) with zero external style dependencies and compile directly on **Overleaf**, **arXiv**, **TeX Live**, or **Tectonic**:

```sh
# Using Tectonic (single-command compile with automatic BibTeX)
cd papers/01-entelechy-runtime && tectonic paper.tex
cd papers/02-pq-ewp && tectonic paper.tex

# Or standard pdflatex + bibtex
cd papers/01-entelechy-runtime
pdflatex paper.tex && bibtex paper && pdflatex paper.tex && pdflatex paper.tex
```

---

## Reproducing Measurements

Every benchmark, test count, wire-size ablation, and cross-backend execution attestation reported in both papers reproduces directly from commit `b41a826e` using the commands in **Appendix A** of each manuscript:

```sh
git checkout b41a826e
cargo xtask verify
```

---

## Citation

```bibtex
@misc{fynn2026entelechy,
  title     = {Entelechy: A Unified Typed-Field Dynamic Kernel Runtime for Differentiable, Verifiable, and Multiverse Interactive Systems},
  author    = {Fynn (Fynn-3D)},
  year      = {2026},
  version   = {v2.0},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25037803},
  url       = {https://doi.org/10.5281/zenodo.25037803},
  note      = {Anchored to commit b41a826e (https://github.com/Fynn-3D/entelechy)}
}

@misc{fynn2026pqewp,
  title     = {PQ-EWP: A Post-Quantum, Proof-Carrying, Zero-Trust Protocol for Content-Addressed Interactive Worlds},
  author    = {Fynn (Fynn-3D)},
  year      = {2026},
  version   = {v2.0},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25039166},
  url       = {https://doi.org/10.5281/zenodo.25039166},
  note      = {Anchored to commit b41a826e (https://github.com/Fynn-3D/entelechy)}
}
```

## License

The technical papers in `papers/` are licensed under **Creative Commons Attribution 4.0 International (CC BY 4.0)**. Source code in the repository remains under the [MIT License](../LICENSE).
