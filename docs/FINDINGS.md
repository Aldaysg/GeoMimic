# Findings that changed the course of GeoMimic

The few results that changed what the project builds or claims, with the evidence and
what follows from each. Day-to-day decisions and full tables are in
[DECISIONS.md](DECISIONS.md); this file is the short version for anyone picking the
project up. Newest first.

---

## 5. The Phase 2 baseline matches the official SuperMimic code (2026-11-25)

**What changed.** The official SuperMimic code (`HybridRobotics/supermimic`) was
released after the project started on MorphMimic. Three of its training choices differ
from MorphMimic's and had been held back until P1.1 was settled:

| | MorphMimic (P0–P1 runs) | official SuperMimic (Phase 2 on) |
|---|---|---|
| learning rate | 2e-4, cosine to 0.03× at 250k | 2e-4 constant |
| optimizer | Adam | Muon on hidden Linear weights, Adam on the rest |
| MLP block | Linear → ELU (→ LayerNorm in WM and critic) | Linear → LayerNorm → GELU in every MLP |

**Why it matters.** Every Phase 2 comparison (descriptor, population, zero-shot) is
measured against this baseline, so it should be the strongest faithful version
before any new training. The 320k LAFAN1 baseline also lost robustness after the
decayed learning rate fell below ≈ 0.25×. That was later traced mostly to noise
dependence (finding 4), but a constant rate removes the confound.

**Consequence.** All P0–P1 results were measured on the MorphMimic recipe and stay
comparable among themselves, but not with Phase 2 runs. The P1.1 seed replicates
(`scripts/sweep_p11c.sh`) keep the old recipe, so they replicate the sweep they test.

**Result (2026-12-02).** `g1_lafan1_official_w0` (`scripts/sweep_p20.sh`, w = 0, no
action noise, 120k) tracks as well as the old recipe: return 0.842 at both 100k and
120k (old: 0.843 seed 0, 0.830 seed 1), quality while alive 0.850 / 0.849 (old: 0.847 /
0.841), 1–2 of 80 episodes fall, no clip in both repeats. Στ² and mechanical power are
unchanged; V2 is ≈ 10% higher. This run is the Phase 2 reference (one seed).

---

## 4. The effort prior does not lower effort; it is off for Phase 2 (2026-11-25)

**Claim tested (P1.1).** The geodesic-deviation term
`r_geo = −w · D_act/(m g²)`, `D_act = τᵀ M⁻¹ τ` (V2) or its contact-projected form (V3),
gives a better return–effort trade-off than tuned joint-space penalties (Σ τ², Σ |τ q̇|).

**Evidence.** 13 runs on G1/LAFAN1 (control, V2, V3, torque, power at three weights
each, 120k iterations, no collection noise), evaluated on all 40 clips:

1. *Every penalty lowers mainly its own measure.* V2 cuts V2 by up to 56% but Στ² by
   9% and mechanical power by 1%; the torque and power penalties cut their own
   measures by 35% / 23% and leave V3 unchanged. On the geometric measures V2/V3 win,
   which proves nothing (they optimise them).
2. *On a neutral measure the torque penalty wins.* Motor electrical power (copper loss
   b·τ² + positive mechanical power; b measured on a real G1 arm for the ankle and arm
   motors, estimated from motor size for hips and knees): torque 9.6 −24%, V2 0.012
   −16%, V3 0.032 −6%, at equal or better tracking for torque. V2 wins only if the
   real hip/knee copper loss is below ≈ 0.6 of the estimate (break-even below).
3. *Why.* V2 weights torque by the inverse of the inertia it accelerates. The ankle
   moves the light foot, so on the control policy the ankle-pitch joints carry ≈ 70% of
   V2 but only ≈ 17% of Στ² and positive power. V2 cuts ankle power by 70% and raises
   hip and knee power by 12–16%. It moves effort to the heavy proximal joints, where
   the motors spend most of the energy. This is a property of the metric, not of
   tuning, so more sweeps would not fix it.

**Decision.** The Phase 1 gate is failed, and the proposal's own fallback is taken:
- no "lower energy" claim for `r_geo`;
- `r_geo` is off (w = 0) in Phase 2 training;
- `D_act` stays as the retargeting regulariser (Phase 4) and as a logged diagnostic;
- the remaining claim, that one normalised weight transfers across bodies (P1.3), is
  untested rather than refuted. It is deferred to after Phase 2, when the
  multi-robot setup exists anyway.

A motor-aware metric (M⁻¹ replaced by per-actuator loss coefficients) would fix the
energy result but needs per-robot motor constants, giving up the
"only the model file" premise. It is not pursued.

**Seed replicates (2026-12-02).** Seed 1 of the control, V2 0.012 and torque 9.6
(`scripts/sweep_p11c.sh`, old recipe) reproduces the ranking. Own-measure cuts: V2 −52%
(seed 0: −56%), Στ² −32% (−35%). Electrical power at the central estimate, 120k: torque
−19% (−24%), V2 −11% (−16%). V2 again moves load: ankles −65%, hips+knees +19%. At ¼ of
the hip/knee estimate V2 still wins (−21% vs −12%), as before. The control's return
varies by ≈ 0.01 between seeds (0.843 vs 0.830, mean of 100k/120k; seed 1 loses two
clips in both repeats at 120k), as large as either penalty's cost in return, so return
cannot rank methods with two seeds; the effort gaps are well outside the spread.

**Caveats.** Two seeds per setting for the control, V2 0.012 and torque 9.6, one for
the rest; LAFAN1 only, hip/knee motor constants estimated, friction losses left out.

**Break-even (2026-12-06).** Electrical power is linear in the factor s on the
estimated hip/knee coefficients, P = A + s·L, so V2 beats torque 9.6 exactly when
s < s* = (ΔA_τ − ΔA_V2)/(ΔL_V2 − ΔL_τ): s* = 0.56 (seed 0; V2 saves 57.8 W in A but
adds 11.2 W in L, torque saves 27.9 W and 42.5 W) and 0.62 (seed 1). Equivalently,
with the leg estimate kept, the ankle loss coefficient would have to be 1.4–1.5× the
arm-identified value. In ratio terms V2 weights ankle torque 16× hip/knee torque
(V2_j/τ_j²: 105.5 vs 6.5); the estimated motors make it 3.2×; break-even is ≈ 5.5×.
V2 also wins outright if ankle heating is the binding limit: ankle copper loss −69 to
−73% (torque penalty −5 to −18%), ankle-pitch RMS torque 14.2 → 7.1 N·m. Counting
regeneration does not change the verdict (torque 29% vs V2 21%, seed 0). ¼ in earlier
entries was the nearest point of the ¼/1/4 grid, not the threshold.

**What would reverse it.** Measured G1 hip/knee constants (motor-current logs)
below ≈ 0.6 of the estimate, or a robot or limit where ankle losses dominate. (The seed replicates did not overturn the ranking.) P1.3 passing
would restore `r_geo` as a transfer regulariser, but still not as an energy saver.

---

## 3. Collection action noise made the policy depend on noise (2026-11-18)

**Evidence.** The policy observes its previous executed action. With MorphMimic's
N(0, 0.1²) collection noise, the policy learns to rely on the noise it reads back. The
320k control fell to 0.716 return with 26% failed clips when evaluated clean, but
scored 0.845 with 1% failed with the noise put back. Penalising torque or power made
this stronger, and four first-sweep runs collapsed when evaluated clean.

**Consequence.** All training since then uses `--action-noise 0`, as the official
SuperMimic code does. The first P1.1 sweep was discarded and rerun, a week of the RTX
5080. The late "decline" of the 320k baseline was mostly this dependence, not lost skill.

---

## 2. Training metrics cannot pick checkpoints; full-clip evaluation does (2026-11-03)

**Evidence.** Training episodes last ≈ 9 s, while LAFAN1 clips run 2–4.5 min. Collect
return rose steadily to 320k while full-clip failures went from 0.5% (100k) to 26%
(320k). Quality while alive barely moved: the policy loses robustness, not tracking.

**Consequence.** A deterministic full-clip evaluator (every clip from frame 0, no
randomisation, repeats, because the GPU sim is not bit-reproducible) is the only basis
for gates and checkpoint choice. It also reports quality while alive, which separates
tracking cost from failure noise: one failed clip costs ≈ 1% return.

---

## 1. Build on MorphMimic, not from scratch (2026-10-27)

**Evidence.** No official SuperMimic code existed then. MorphMimic (Apache-2.0)
already had SuperMimic's loop on mjlab / MuJoCo Warp across G1, X2 and T2, with the
canonical translator and morphology vector that Phase 2 needs.

**Consequence.** GeoMimic depends on MorphMimic pinned at `aa40fe46` and adds its
modules beside it, patching at run time rather than forking. Fidelity to SuperMimic
is checked against the official code once released (finding 5).
