# GeoMimic — Implementation Brief for Agents

**Audience:** autonomous coding agents (Claude Opus) implementing the GeoMimic research programme.
**Companion document:** `GeoMimic_Refined_Proposal.md` (read it first; this brief assumes it).
**Source material in `research_docs/`:** SuperMimic (CoRL 2026), MorphMimic, the six original proposals A1–A3/B1–B3, and the Fundamentals PDF.
**Status of this brief:** design-complete, code not started. Everything below is a specification plus observations from reading the sources; numbers quoted from papers are cited so you can check them.

---

## 0. One-paragraph summary of what you are building

A cross-embodiment humanoid motion tracker trained with SuperMimic's loop (collect → fit differentiable world model on 8-step windows → improve policy by BPTT over 32-step imagined rollouts with a critic), shared across many humanoid bodies as in MorphMimic, where **the body enters through its Riemannian geometry**: a batched differentiable rigid-body "geometry layer" computes the mass matrix `M(q)`, bias forces, Jacobians, contact projectors and operational-space inertias from per-world parameters, and from them (i) a morphology descriptor, (ii) a coordinate-free effort term `D_act = τᵀ S M̄_c⁻¹ Sᵀ τ`, (iii) analytic inertial/actuator terms inside the world model, and (iv) references via geodesic synergies. Bodies are a continuum of procedurally generated humanoids simulated as **per-world batched model fields in MuJoCo Warp**. The order of work is dictated by risk and value: Phase 0 infra → Phase 1 effort prior → Phase 2 population + descriptor + zero-shot (main result) → Phase 3 structured world model → Phase 4 synergies/retargeting → Phase 5 contact modes → Phase 6 extrapolation/hardware.

---

## 1. Ground truth from the source papers (do not re-derive; cite)

### SuperMimic (Liao et al., CoRL 2026) — the training loop you reproduce
- Simulator: **MuJoCo Warp**, 50 Hz control, 4 substeps of 5 ms. 4096 envs/GPU. Action noise N(0, 0.1²) during collection only.
- World model `f_ω(ŝ_t, a_t, ξ)`: MLP (2048, 2048, 2048); fit on **k=8** autoregressive windows seeded at logged states, loss = state MSE + reward MSE + obs MSE + BCE(termination). Analytic heads carry no loss. ξ = sim context (friction U[0.3,1.2], joint offsets U[±0.01] rad, torso CoM offset U[±0.025, ±0.05, ±0.05] m). Deterministic model; sensor noise re-added outside it.
- Policy: motion encoder MLP (2048,1024,512,256) on K=10 future reference frames → latent z ∈ (−1,1)³² (tanh); shared decoder MLP (2048,1024,512,256) on (z, last 10 obs) → action. Action = normalized joint setpoint about default pose; **low PD gains make it a torque proxy**.
- Imagination: H=32, γ=0.99, GAE λ=0.95, critic MLP (256,128) per interface, soft survival weight c_{t+1}=c_t(1−d̂_{t+1}), critic bootstraps beyond H. Adam, lr 2e-4 (cosine to 0.03× over 250k iters; **from Phase 2: constant 2e-4, Muon on hidden Linear weights + Adam on the rest, Linear→LayerNorm→GELU MLP blocks, as the official SuperMimic code**, `docs/FINDINGS.md` §5), batch 4096 rollouts, grad clip global 1.0 then elementwise 0.1 for the policy. UTD 0.4. 320k iterations. Replay 1000 steps/env.
- Observation (Table A.1): q−q0 (29), q̇ (29), IMU ω (3), projected gravity (3), previous action (29); 10-frame history; noise U[±0.01] rad, U[±0.5] rad/s, U[±0.2] rad/s, U[±0.05].
- Reward (Table A.2): exp kernels on body pos (σ 0.3), body orient (0.4), body lin vel (1.0), body ang vel (3.14), root pos (0.3, w 0.5), root orient (0.4, w 0.5); action smoothness −0.1; joint limit −2; all × Δt=0.02. **No joint-position tracking term** — the reward is task-space on tracked bodies. No self-collision penalty.
- Termination: |e_z| > 0.25 m or tilt > 0.8.
- Reset sampling: 1 s bins; 50% uniform, 40% softmax(−25 G_b/G_max), 10% past weights.
- Results you must reproduce: LAFAN1 (40 clips, 2.45 h) return 0.82 in ~1.2 h on one H100; BONES-SEED filtered 129,514 clips, 25 failures at 3 h / 0 at 9.8 h on 2 GPUs; 8-step prediction error 0.007–0.011 across 1–264 h; world model >10× faster than MJWarp at 2k–16k envs; 64× fewer imagined steps than PPO-WM.
- Failure groups (Table A.8): side rolls (22), flips (44), fire-in-the-hole turns (20), crossed legs (10), lying/resting/standing up (99), broad jumps (24), one dance routine (8).
- Data filters (App. E): name filter (stairs, box, chair, ladder, sit, climb, …) and feasibility filter (elevated support z_min>0.20 m ≥0.6 s; penetration z_min<−0.12 m or <−0.08 m for >80%; floating feet >0.02 m both feet ≥0.5 s while stationary, using `mj_geomDistance`).

### MorphMimic (Yang et al. 2026) — the sharing scheme you reproduce
- Robots: Unitree G1 (33.3 kg), AgiBot X2 Ultra (43.5 kg), Booster T2 (42.0 kg); 29 policy joints each (X2/T2 have 2 extra head joints outside the policy). Thigh/shank (0.341,0.300), (0.327,0.282), (0.347,0.336) m; upper-arm/forearm (0.185,0.184), (0.205,0.203), (0.218,0.212) m.
- Canonical joints: `q^c_j = ε_{b,j}(q_{p_b(j)} − δ_{b,j})` (permutation, sign, offset). Action map: `q_target = q_default + ε α a`, **α = κ_a τ_max / k_p**, κ_a = 0.25 → unit action = 25% of effort limit in proportional torque. Body slots: pelvis(0), 3/leg, torso(7), 3/arm, 14 total.
- Descriptor m_b (125-D): `S([log α, log k_p, log k_d, log τ_max, η])` with η = thigh/shank/upper-arm/forearm lengths, hip width, torso height, total mass, leg and arm subtree masses; scaled to [−1,1] over the 3 robots, constant features → 0. Context ξ_b 33-D.
- World model: residual in pelvis-heading frame F_t, `ŝ_{t+1} = Φ⁻¹(u_t + σ_Δ ⊙ f_ω(x))`, x = [N_s(u), e (gravity + body heights), a, S_ξ ξ, m_b]; output layer init zero; σ_Δ = RMS one-step residual from warm-up replay. Termination = monotone hazard in height/tilt error (eq. 6).
- Policy: encoder on normalized **position-free** goal (K frames: ref joint pos/vel + torso anchor pos in ref heading frame + 6D orientation relative to robot torso); decoder gets (z, obs history, m_b) with **FiLM** (init zero); critic gets m_b and reference anchor positions in robot frame / σ_p.
- Latent alignment: `L_align = mean_i ||z_i^b − sg(z̄_i)||²`, 1024 pairs, weight 0.05. Five-point encoder (pelvis, ankles, wrists = slots 0,3,6,10,13; 465-D input with masks) matched to its own robot's motion latent (weight 0.1), 4096 imagined starts, 0.5 collection share, jitter ±0.05 m xy/±0.01 m z/±0.1 rad rp/±0.2 rad yaw.
- Per-robot: simulator process, replay, normalizers, residual scales, reset sampler; shared grads averaged across robots before clipping. Actuator delay randomized 0–40 ms. Soft joint limits = 90% of range. 40k iterations; unified run 16.3 GPU-h on 3 H100 NVL.
- Results: all shared configs within 0.02 mean return of specialists (Table I). **Zero-shot G1→T2 ≤ 2.1% survival in every setting; moving T2's trunk IMU to the waist-yaw link raises transferred survival to 74–83%** (Table II) — sensing placement is a first-order effect.
- Retargeting: NVIDIA SOMA at 120 Hz → 50 Hz, feasibility filters, soft limits; yields 128,981 X2 and 129,048 T2 clips from 129,398 sources; common set 128,786.

### Klein, Jaquier et al. (IROS 2022) — the segmentation criterion you adopt
- Metric = mass matrix of the MMM human model with de Leva inertias scaled by subject height/mass; CRBA from RBDL extended to return ∂M and ∂²M.
- **Segmentation (their Algorithm 1):** parallel-transport the synergy's initial velocity along the observed path (ODE); compute the Riemannian angle to the observed velocity; cut when angle > Δθ. Direction only — speed may vary. Δθ and dt not published; sweep them.
- Spatial path = Riemannian log map between endpoints; timing = min integrated squared acceleration with observed boundary speeds.
- Retargeting to ARMAR-6 arm: match human synergy endpoints as hand poses (R³×S³, shoulder frame, scaled by arm length), tiny synergies merged, initial velocity found by gradient descent on Riemannian distance of Exp(q̇₀) to target.
- Numbers: mean joint error Riemannian 0.029–0.049 vs Euclidean 0.074–0.427 vs IK 0.393–0.864 (Table I). Limitations: average inertias; no joint limits/collisions in transfer; arm only.

### XHugWBC (arXiv 2602.05791) and ER (arXiv 2509.02815) — randomization you copy
- XHugWBC: 32-slot canonical joint space with zero padding; G1 template + 3 head joints; **Cholesky-parameterized inertia perturbation** (affine stretch/shear/translation + density scaling); hip-axis orientation, joint positions, torque/velocity limits randomized; PD gains and torque limits scale with mass; waist/arm/head joints revolute or fixed → 12–32 active joints; kinematic tree as adjacency matrix → Transformer encoder (beat GCN); critic sees morphology params. Zero-shot on 7 real humanoids, 100% task success; 12 unseen sim robots 100% survival, ~85% of specialist return. Stated limitation: motion tracking needs embodiment-specific retargeting.
- ER: 50 robots (23 humanoids), resample embodiment with p=0.002 per step at top curriculum (~every 10 s) → up to 10M embodiments; randomizes body size/position, mass/inertia/CoM, body & joint axis orientation, **IMU position**, torque/velocity/position limits, damping/friction/armature/stiffness, nominal joint position, PD gains, action scaling — as percentages of URDF nominal values. MJX, PPO, 25,600 envs, 5B steps, ~40 h on one A100. Unseen humanoid sim-to-real still unreliable.

### QWM (arXiv 2604.08780) — why morphology goes through the dynamics
- DreamerV3 RSSM conditioned on a morphology vector in both the encoder tower and the recurrent cell; 8 real quadruped assets; adaptive per-robot reward normalization essential. **Routing μ through learned dynamics generalized to held-out robots; routing μ directly to actions did not.** Hardest case was the "out-of-range" B2.

### GMR (arXiv 2510.02252), SPARK (arXiv 2603.11480)
- GMR: two-stage Mink IK; per-robot body map, weights, non-uniform scale; root scaled uniformly (avoids foot sliding); lowest-body height correction. Retargeting artifacts (foot penetration, self-intersection, velocity spikes) cut tracker success (PHC 17% vs GMR 98% on run stop&go). Needs per-robot setup.
- SPARK (SuperMimic group): human motion → URDF skeleton calibrated to the robot's dimensions, then progressive kinodynamic TO (kinematic → inverse dynamics → full kinodynamic). Use as the verification tool for geodesic references.

### MuJoCo Warp facts (docs, read 2026-10)
- **Not differentiable** (tracked in MJWarp issue #500). MJX is differentiable; `mjx` with `impl='warp'` exposes a subset.
- **Per-world batched model fields**: `put_model(..., batch_sizes=...)`; batched fields indexed by `worldid % field.shape[0]`. Per-world assets (meshes) via variants. No utility for dependent per-world fields — you compute them. Topology (kinematic tree) must be shared within a compiled model.

---

## 2. Repository layout (proposed)

```
geomimic/
  sim/            # MuJoCo Warp wrappers, per-world field randomization, env, reset sampler, replay
  geom/           # geometry layer: batched CRBA/RNEA/Jacobians, projectors, Λ, descriptor, effort
  wm/             # world model (plain + structured), heads, fitting
  policy/         # encoders (dense task-space, synergy, five-point, joint-space), decoder, FiLM, critics
  train/          # SuperMimic loop, multi-body sharing, logging, gates
  data/           # BONES-SEED / LAFAN1 loaders, filters, SMPL-X → human model, retargets (GMR/SOMA import)
  synergy/        # contact labelling, ballistic projection, parallel-transport segmenter, library format
  retarget/       # scaled task-space targets, geodesic BVP (collocation), feasibility audit
  bodies/         # templates (MJCF), canonical maps, procedural generator, validity filter
  eval/           # benchmark protocols, metrics, baselines, Pareto, leave-one-out
  tests/          # numerical tests vs MuJoCo; energy conservation; invariance tests
configs/          # hydra/yaml: robots, population ranges, reward weights, phases
docs/             # this brief, proposal, decisions log, gate reports
```

Framework: **PyTorch** for everything learned and for the geometry layer (so the analytic terms sit inside the BPTT graph). JAX/MJX only if a differentiable simulator path is needed later. If SuperMimic/MorphMimic code is released (check `supermimic.github.io`, `lzyang2000.github.io/morphmimic`), build on it and keep their conventions; otherwise reimplement from the appendices (they are complete enough — see §1).

---

## 3. Module specifications

### 3.1 `bodies/` — templates, canonical layout, procedural population
- **Templates:** one compiled MJCF per topology: G1-29 (+3 head), G1-23, X2 Ultra, T2, and any public humanoid URDF that fits (T1, N1, H1/H1-2, Atom, Oli). Each template ships a `canonical_map.yaml`: 32 joint slots `(slot → native index, sign, offset)`, 14 body slots, foot contact frames (heel/toe/flat), hand/knee/torso contact frames, IMU body, default pose, soft limits (90%), k_p, k_d, τ_max, action scale α (MorphMimic eq. 3). Verify with FK that canonical neutral poses align across templates (MorphMimic does this).
- **Per-world parameter struct** `BodyParams` (torch tensors, leading dim = worlds): link masses, CoM, inertia tensors (store as Cholesky factor of the 4×4 pseudo-inertia or the Rucker–Wensing log-Cholesky vector), parent link transforms, joint axes, armature, damping, k_p, k_d, τ_max, IMU body/offset, foot geom sizes. **One source of truth**: `BodyParams.to_mjwarp_fields()` writes `body_mass, body_inertia, body_ipos, body_iquat, body_pos, jnt_axis, dof_armature, dof_damping, actuator_gainprm/biasprm, geom_size` with `batch_sizes`; `geom/` consumes the same struct.
- **Procedural generator** (`bodies/procgen.py`): sample per template from ranges copied from XHugWBC Tables 2–3 / ER (as % of nominal): link affine stretch (0.7–1.4 per axis), shear (small), density scale (0.6–1.6), inertia perturbation via log-Cholesky noise, joint-axis tilt (±10°), joint-position offsets (±2 cm), k_p/k_d/τ_max ∝ mass scaling with ±30% jitter, armature/damping ±50%, IMU body ∈ {pelvis, waist, torso} + offset, lockable joints (waist yaw/roll/pitch, wrists, head) via range collapse and high damping. Return `BodyParams` + descriptor.
- **Validity filter:** stand test (PD hold at default pose 2 s in MJWarp, |tilt| < 0.1, no fall), descriptor within bounds, joint limits sane; log rejects with reason. Keep rejection rate < 20% by tuning ranges.
- **Population schedule:** ER-style resample on reset with curriculum rate; keep real robots as fixed streams with their own buffers (MorphMimic) and procedural worlds as a shared "population" stream with per-template normalizers.

### 3.2 `geom/` — geometry layer (the core new component)
Batched over worlds (B) and configurations; all ops differentiable in PyTorch; float32 with float64 tests.
- `fk(params, q) → link poses, body-slot poses, contact-frame poses`
- `crba(params, q) → M` (B×n×n). Include armature on the diagonal (MuJoCo does). Free joint: 6 base DoFs with MuJoCo's convention (linear then angular in world/base frame — match `mj_fullM` ordering exactly; test it).
- `rnea(params, q, q̇, q̈=0, gravity=True) → C q̇ + g` and `gravity(params, q) → g` (q̈=0, q̇=0).
- `jac(params, q, frames) → J` (6×n per frame), spatial velocity convention matched to `mj_jac`.
- `lambda_os(params, q, J, floor=1e-3) → Λ, J̄, N` — invert `J M⁻¹ Jᵀ` with a **singular-value floor** (not uniform damping): eigen-decompose the 6×6 (or stacked 30×30) and clamp eigenvalues below `floor·max`. Return log-Cholesky encoding for the descriptor.
- `contact_projector(params, q, mask) → P_c, M̄_c⁻¹` with `M̄_c⁻¹ = M⁻¹ − M⁻¹J_cᵀ(J_cM⁻¹J_cᵀ)⁻¹J_cM⁻¹` for the active contact frames in `mask` (flat foot = 6 rows, edge = 3–5, point = 3). Batched variable mask → work in full coordinates with projectors (B2's advice), never in reduced coordinates.
- `pd_torque(params, q, q̇, a) → τ` with `q_sp = q0 + α a`, `τ = clip(k_p(q_sp − q) − k_d q̇, ±τ_max)`.
- `effort(params, q, q̇, a, mask) → D_act = (Sᵀτ)ᵀ M̄_c⁻¹ (Sᵀτ)`; normalized `D_act / (m g²)`. Variant V2: `M⁻¹` instead of `M̄_c⁻¹`. Diagnostic: discrete Euler–Lagrange residual from three consecutive states (B3 §3).
- `reduced_shape_metric(params, q) → M_ss − M_sb M_bb⁻¹ M_bs` (flight).
- `descriptor(params) → m_b`: log mass; log-eig(M) at 3 canonical poses (stand/crouch/arms-up, defined in canonical joint space); subtree CRB inertias (legs, arms, torso) in pelvis frame (log-Cholesky of 6×6); Λ at 5 canonical points at the 3 poses (log-Cholesky); canonical point positions at stand; log k_p, k_d, τ_max in slot order (zero-padded); IMU slot one-hot + offset. Normalize with running stats over the population.
- **Tests (`tests/test_geom.py`):** vs MuJoCo (`mj_fullM`, `mj_rne`, `qfrc_bias`, `mj_jac`, `mj_jacSubtreeCom`) at 1000 random q per template, rel. err < 1e-6 (float64) / 1e-4 (float32); energy conservation of a Hamiltonian geodesic integrator (< 0.1% drift over 1 s); free-flight trajectory from analytic terms vs MuJoCo with contacts disabled (< 1e-4 m over 0.6 s); **invariance test**: permute/sign-flip/offset joints in a template and check `D_act`, eigenvalues of M, and Λ are unchanged; projector test vs MuJoCo with welded feet. Benchmark: forward+backward time at B=4096×32 vs the 2048-MLP step; budget < 25% of an imagined step.

### 3.3 `sim/` — MuJoCo Warp environment
- Batched env with per-world fields from `BodyParams`; contexts ξ (friction, joint offsets, CoM offset) as SuperMimic; actuator delay 0–40 ms; observation noise; IMU reading from the configured IMU body (randomized).
- Return-based reset sampler per stream; replay buffer of 1000 steps/env storing executed noisy action, state (world frame), obs, reward, termination, ξ, body id.
- Evaluation mode: deterministic physics, friction 1.0, no noise/randomization, each clip once from frame 0 (SuperMimic App. F).

### 3.4 `wm/` — world model
- `PlainWM`: SuperMimic/MorphMimic residual MLP in heading frame with `m_b` concatenated (baseline).
- `StructuredWM`: semi-implicit step: `v' = v + Δt·M⁻¹(Sᵀτ − Cv − g) + Δt·M^{-1/2}·r_ω(x)`, `q' = q ⊕ Δt v'` (quaternion integration for base); `M^{-1/2}` via Cholesky solve `L⁻ᵀ` (apply, never form). Inputs to `r_ω`: heading-frame state, whitened bias force `M^{-1/2}(Cv+g)`, whitened PD torque, a, S_ξ ξ, m_b, foot heights/geom distances. Optional 4 substeps. Heads: obs (analytic from state), reward (analytic from state + reference), termination (hazard head, MorphMimic eq. 6).
- Fit: k=8 windows, loss as SuperMimic eq. 1 (state + termination; obs/reward analytic). Track **8-step normalized prediction error per body** and per held-out body; this is a gate metric.
- Ablation switches: `analytic_terms ∈ {none, Minv_only, full}`, `whiten ∈ {none, Minv_half}`, `substeps ∈ {1,4}`.

### 3.5 `policy/`
- Encoders: `DenseTaskGoalEncoder` (K=10 frames of 14 canonical-body poses + velocities, position-free in ref heading frame; **no joint block**), `JointGoalEncoder` (MorphMimic's full-motion goal, real robots only), `SynergyEncoder` (σ_cur, σ_next, phase, contact mode one-hot, duration), `FivePointEncoder` (MorphMimic). All → z ∈ (−1,1)³².
- Decoder: MorphMimic decoder with FiLM on m_b; outputs 32 canonical slot actions (padded slots masked). Stretch: per-joint token decoder (URMA-style) behind a flag.
- Critics: one per interface, inputs as MorphMimic (+ m_b, ref anchors in robot frame / σ_p).
- Latent alignment: dense↔joint on corresponding frames (MorphMimic eq. 9 with sg on mean); synergy and five-point latents matched to the dense latent of their own body (eq. 11).

### 3.6 `train/`
- Algorithm A.1 of SuperMimic with MorphMimic's multi-stream averaging (eq. 12) before clipping. Interfaces sampled per update; population stream resamples bodies on reset.
- Reward: SuperMimic Table A.2 on canonical bodies, optional Λ-weighting of body-position error behind a flag. `r_geo = −w·D_act/(m g²)` (×0.25 on flight frames) stays implemented but **w = 0 from Phase 2 on** (P1.1 failed; `docs/FINDINGS.md` §4); `D_act` is still logged.
- Contact mask in imagination: from the reference's contact labels at the imagined time index (Phase 1–4); learned contact head later (Phase 5).
- Logging: return, survival, failures per group, 8-step error per body, D_act per group, torque/energy, wall-clock per phase, gate checks. Save gate reports to `docs/gates/`.

### 3.7 `synergy/` and `retarget/`
- Human model: SMPL-X fits (BONES-SEED provides G1 retargets; obtain the source human data or use the retarget as a proxy for the first iteration) → floating-base skeleton with de Leva inertias scaled by height/mass; MJCF export so the geometry layer runs on humans too.
- Contact labelling: geom-to-plane distance < 2 cm and foot speed < 0.1 m/s (SuperMimic's thresholds as a start) per frame for feet/knees/hands/torso; HMM smoothing (min dwell 60 ms); sliding contact = "no constraint" state. Validate on 200 hand-labelled clips.
- Flight detection and **ballistic projection**: for frames with no contact, fit CoM velocity and angular momentum at liftoff; project joint trajectory onto CoM parabola + constant angular momentum (constraints linear in velocity) by a small QP/collocation; re-blend 100 ms into stance; report violation statistics before/after.
- **Segmenter:** parallel-transport ODE along the observed path on Q_c (use projected metric `P_cᵀ M P_c` restricted to tangent) or the reduced shape metric in flight; cut when Riemannian angle > Δθ (sweep 10°–30°) or at mode change; merge synergies shorter than a minimum Riemannian length; output `σ = (X_s, X_e, Ẋ_s, Ẋ_e, T, c, dense task path)`. Robustness test: ±20% human inertia → Jaccard of cut sets > 0.8. Report segments/s and reconstruction error by motion class, with the Euclidean zero-velocity-crossing baseline.
- **Scaled task targets** (any body): skeleton-parameter alignment (limb-length ratios per canonical segment), Froude time scaling `T_b = T_h √(L_b/L_h)` (leg length), uniform root scaling, lowest-body height correction (GMR). Output canonical-body pose/velocity sequences at 50 Hz; these are the dense goals and the reward targets for procedural bodies. **No joint solve.**
- **Geodesic BVP** (anchor bodies): direct collocation (Hermite–Simpson, 25–50 nodes per synergy) in PyTorch (batched L-BFGS / Gauss–Newton with projected constraints) or CasADi/IPOPT for the first version; objective = kinetic energy + λ_eff·D_act + λ_style·task-path tracking; constraints = boundary configs (IK regularized toward a shared canonical posture), `φ_c(q)=0`, joint limits; warm start from GMR retarget. Output joint references + feasibility audit (normal forces ≥ 0, friction cone μ=0.6, foot slide, penetration). Solve lazily for clips sampled in the current epoch; cache.

### 3.8 `eval/`
- Protocols: LAFAN1 40 clips; BONES-SEED filtered 129,514; common multi-robot set 128,786; held-out clips (10% split by clip id); held-out bodies (leave-one-real-out; procedural edge/out-of-range sets fixed by seed).
- Metrics: normalized return (MorphMimic eq. 13), survival, failures per group (SuperMimic Table A.8 groups), zero-shot survival/return, few-shot GPU-h to specialist, 8-step error per body, RMS/peak torque, mechanical energy ∫|τ·q̇|, electrical power on hardware (motor currents), reference-quality metrics, segment statistics.
- Baselines (matched compute, ≥3 seeds for transfer): SuperMimic specialist; MorphMimic unified (hand descriptor, 3 robots); **MorphMimic descriptor + GeoMimic population**; no-descriptor (history-based); joint-space effort penalties tuned per robot; optional ER/URMA PPO at matched GPU-h.

---

## 4. Phase checklist with gates (copy into issues)

- [ ] **P0.1** SuperMimic LAFAN1 reproduction: return 0.82 within ~1.2 h ±10% on one H100.
- [ ] **P0.2** MorphMimic 3-robot unified reproduction: within 0.02 return of specialists on 6 pairs.
- [ ] **P0.3** Geometry layer passes all `tests/test_geom.py`; invariance test passes; overhead < 25% of imagined step.
- [x] **P1.1** `r_geo` V2/V3 Pareto on LAFAN1 ≥ every baseline — **failed** (2026-11-25, `docs/FINDINGS.md` §4: on motor electrical power the tuned torque penalty wins; V2 moves effort from ankles to hips/knees). Fallback taken: `r_geo` off (w = 0) in training, `D_act` kept as retargeting regulariser and diagnostic. **P1.2** dropped (no energy claim). **P1.3** one normalized weight across G1/X2/T2 loses less return than a G1-tuned torque penalty — deferred to after Phase 2.
- [ ] **P2.1** Population engine: per-world fields verified (random world matches a standalone compiled model to 1e-6); reject rate < 20%.
- [ ] **P2.2** Metric descriptor replaces hand descriptor: no regression > 0.01.
- [ ] **P2.3** Zero-shot leave-one-real-out: higher survival than all baselines, ≥3 seeds; held-out 8-step error ≤ 1.5× train bodies. **Main result.**
- [ ] **P3.1** StructuredWM: lower held-out 8-step error at equal compute; **P3.2** zero-shot survival ≥ P2.3.
- [ ] **P4.1** Contact labeller ≥95% / ≥85% frame accuracy; **P4.2** flight audit + projection, >95% within limits; **P4.3** segmenter gate (≥80% locomotion clips within kinematic gap; stable rate; inertia-robust); **P4.4** geodesic refs within 0.02 return of kinematic with lower torque on G1; **P4.5** synergy interface within 0.05 of dense.
- [ ] **P5.1** contact-rich groups: fewer failures than SuperMimic on original references; **P5.2** lower 8-step error on contact-rich clips with mode head.
- [ ] **P6.1** extrapolation set results; **P6.2** hardware: G1 (skip-jump, side roll, flips) + zero-/few-shot on a robot absent from training, with current logging.

---

## 5. Observations, pitfalls and decisions (read before coding)

1. **Conventions will eat weeks.** MuJoCo free-joint velocity ordering, quaternion (w,x,y,z), `qfrc_bias` sign (= C q̇ + g, i.e. what you *subtract*), armature inside `mj_fullM`, Jacobian frames (`mj_jac` gives world-frame linear/angular). Write the MuJoCo comparison tests first, then the layer.
2. **MJWarp is not differentiable; do not plan on gradients through the simulator.** All gradients come from the learned/structured world model (that is SuperMimic's point). MJWarp *is* batchable over per-world model fields — this is the enabler for the population; topology must be fixed per compiled model, so handle joint-count variation by locking joints and by multiple templates.
3. **The structured world model must use the exact same `BodyParams` as the simulator**, including armature, PD gains, torque clipping and the randomized CoM offset in ξ (the torso CoM offset is part of ξ in SuperMimic — feed it into the analytic layer, not only the residual).
4. **Do not compute the effort term from second differences of predicted states for training.** Use the torque route: `τ = pd_torque(q̂, v̂, a)`, `D_act = τᵀ S M̄_c⁻¹ Sᵀ τ` at the predicted state. The finite-difference residual is a diagnostic only (B3's noise risk).
5. **Reward is task-space already** (body poses/velocities). Procedural bodies therefore need only scaled canonical-body targets, never joint references. Keep the joint-space goal encoder for real robots where it may improve tracking; compare.
6. **Gravity is a force, not a metric.** Do not implement the Jacobi metric or the Eisenhart lift on the critical path. Jacobi geodesic integration is allowed as an analysis script for flight.
7. **Λ singularities:** straight knees/elbows happen every step. Use an eigenvalue floor on `J M⁻¹ Jᵀ`; log the fraction of frames floored; report sensitivity to the floor.
8. **Contact masks in imagination** come from the reference's labels; mismatches only perturb a regularizer. Never make a hard constraint depend on noisy labels.
9. **Normalization:** descriptor and residual scales must be population statistics, not 3-robot statistics (MorphMimic maps constant features to zero across 3 robots — with a population nothing is constant). Adaptive per-body reward normalization was essential in QWM; SuperMimic's reward is already normalized per step, but check return scales across bodies of different size.
10. **Sensing is first-order.** MorphMimic's T2 failure was largely the trunk IMU. Randomize IMU body/offset and put it in m_b. Ablate it so you can say how much of zero-shot failure is sensing vs inertia.
11. **Attribute gains correctly.** Always run "MorphMimic descriptor + same population" so the reviewer cannot attribute the zero-shot gain to randomization alone. Keep compute matched and report seeds.
12. **Compute estimate:** CRBA for 35 DoF ≈ 1e5 flop; 4096×32 evaluations/update ≈ 1e10 flop; the 2048-wide MLP ≈ 1.6e12 flop/update. Analytic layer ≈ 1–3% forward, ~3× backward. If you measure > 25%, profile batching (use padded spatial algebra over bodies, not Python loops).
13. **BVP retargeting scale:** 130k clips × ~5 synergies × 200 anchors = 1.3e8 solves if done naively. Do not. Solve only anchors, only clips in the current epoch, warm-started; cache; use GMR as the warm start and the fallback.
14. **Style dial:** report results at λ_style ∈ {0, small, large}; the "geodesic references track as well as kinematic" claim is only meaningful with λ_style small.
15. **Segment explosion is not a failure of the system**, only of the hypothesis for that motion class; report it.
16. **Hypothesis test hygiene:** parallel-transport angle threshold sweep; null model (Euclidean zero-velocity-crossing); robustness to ±20% inertia; report by motion class.
17. **Hardware zero-shot** requires a robot absent from training. Decide early which owned robot is held out; if only a G1 is available, the hardware claim is few-shot/leave-one-out-in-sim and must be stated as such.
18. **Code availability:** verify SuperMimic/MorphMimic releases before reimplementing; if reimplementing, reproduce the LAFAN1 curve before adding anything.
19. **Datasets:** BONES-SEED (HF `bones-studio/seed`, G1 retargets, 142,220 raw clips → 129,514 after SuperMimic filters); LAFAN1 (40 clips). For X2/T2 references use SOMA (MorphMimic commit cbdb2b4) or GMR; for humans you need the SMPL-X source or equivalent — confirm licensing.
20. **Keep A3 (latent pullback metric) out** until Tiers 1–3 are done; it has the lowest expected value and the highest instability risk.
21. **Write every gate result to `docs/gates/` with the config hash and seeds**; a failed gate triggers the listed fallback, not a redesign.

---

## 6. Minimal first week

1. Set up MJWarp + PyTorch env; compile G1 template; implement `BodyParams` and `to_mjwarp_fields`; verify a batch of 8 worlds with perturbed masses reproduces 8 separately compiled models.
2. Implement `fk`, `crba`, `rnea`, `jac` in PyTorch; pass `tests/test_geom.py` against MuJoCo on G1 in float64.
3. Stand up SuperMimic's loop (plain WM) on LAFAN1; confirm return 0.82 trajectory.
4. Add `pd_torque` + `effort` and log `D_act` per motion group on the trained G1 policy (no training change yet) — this is the first "effort map" artifact and validates the layer end to end.
