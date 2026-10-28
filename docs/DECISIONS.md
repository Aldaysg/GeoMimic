# Decisions log

Newest first. Each entry: what was decided, why, and what would reverse it.

## 2026-10-28 — Geometry layer: masked spatial algebra, depth-batched FK, compiled

- **Representation.** Per-dof motion vectors S_d in world-origin Plücker coordinates
  plus static ancestor masks (`body_dof_mask`, `dof_chain`, `subtree_mask`). Body
  Jacobians are mask ⊙ S; M is CRBA with composite inertias from one subtree-mask
  GEMM; RNEA is masked sums. No per-body Python loop except FK, which runs one tree
  depth level at a time (≈10 levels for a humanoid; generic per-body loop kept for
  bodies with several joints, tested equal).
- **Performance lessons (RTX 4000 Ada, batch 4096, X2 Ultra, fwd+bwd):** first version
  167 ms eager. cuBLAS batched GEMM on 10⁵ tiny 3×3/6×6 matrices was ~3 ms per call →
  replaced by broadcast-multiply-sum (`spatial.mm/mv`). Tree contractions as one large
  GEMM (`spatial.tree_mix`) instead of einsum with [B, nbody, nv, 6] intermediates.
  Python-list indexing (H2D copies) and `torch.linalg.cholesky` (error-check sync)
  removed so the layer is CUDA-graph capturable (`cholesky_ex`). Result: 36 ms eager,
  18 ms graphed, ≈7 ms with `torch.compile` + graph. See `docs/gates/P0.3_geometry.md`
  for the gate numbers against the imagined step.
- **Projector regularization.** Λ uses an eigenvalue floor (brief pitfall 7). The
  contact projector instead uses identity rows for inactive contacts and a 1e-8
  relative Tikhonov term for redundant active rows, because eigen-truncation has
  undefined gradients at repeated zero eigenvalues and would sit inside BPTT.
- **Parameter representation.** `BodyParams` stores MuJoCo's own fields (principal
  inertia + `body_iquat`, quats wxyz), not a log-Cholesky vector, so writing them to
  MuJoCo / MJWarp model fields is a copy. Procedural generation (Phase 2) samples in
  log-Cholesky / pseudo-inertia space and converts to this representation.
- **Descriptor (`geom/descriptor.py`).** Implemented per the brief with an explicit
  `DescriptorSpec` (canonical poses, points, subtree groups, slot permutation, IMU).
  M eigenvalues are padded to 38 (6 + 32 slots) so templates with different joint
  counts share one layout. The adapter from MorphMimic's `RobotSpec` (translator,
  tracked bodies) is not written yet — it needs the MorphMimic environment installed.

## 2026-10-27 — Build on MorphMimic, not from scratch

- The awesome-supermimic list (checked 2026-10-27) has no official SuperMimic code,
  but MorphMimic (Yang et al., Apache-2.0, `github.com/lzyang2000/morphmimic`) is
  released: SuperMimic's loop on mjlab / MuJoCo Warp, shared across G1, X2 Ultra, T2,
  with the 29-slot canonical translator, morphology vector, multi-robot gradient
  averaging, actuator delay and SOMA retargeting tools. The brief (§2, pitfall 18)
  says to build on released code and keep its conventions, so GeoMimic depends on
  MorphMimic pinned at commit `aa40fe46` and adds its own modules beside it.
- Other reusable references from the list, for later phases:
  - `zita-ch/supermimic_vibed`, `dhmbb2/supermimic_vibe`, `Breezewrf/supermimic_mjlab`:
    independent LAFAN1 reproductions with ablation logs (0.83–0.85 return) — use as
    sanity references for P0.1 numbers and for known pitfalls (observation choices,
    normalization, LR schedule).
  - `CuboiLeo/SuperMimic-Reproduced`: LAFAN1/BONES-SEED processing.
  - `kaibohex/muscle-supermimic`: a differentiable torch muscle model inside the
    SuperMimic loop — the closest prior example of analytic terms in the WM graph.
- Layout: `src/geomimic/...` (src layout) instead of the brief's top-level
  `geomimic/`; module names follow brief §2.

## Environment notes

- MorphMimic needs Python 3.11, mjlab 1.6.0, mujoco 3.11, warp-lang < 1.18, torch
  2.11 (cu128). A full `uv sync` (which fetches MorphMimic from GitHub) was not run in
  the first session (blocked by the sandbox permission policy); the geometry layer was
  developed in a minimal venv (torch 2.14, mujoco 3.17) and needs re-testing on the
  pinned mujoco 3.11 once the full environment is installed.
- This machine has `gcc-12` but no `cc`; Triton (used by torch for some CUDA
  backward kernels and by `torch.compile`) needs `CC=gcc-12`.
