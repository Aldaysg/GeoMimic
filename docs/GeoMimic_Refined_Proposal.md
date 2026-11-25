---
title: "GeoMimic: Robot-Agnostic Zero-Shot Humanoid Control from a Differentiable World Model and the Riemannian Geometry of the Body"
subtitle: "Refined, unified research proposal"
author: "Prepared for Germán Alday · GeoMimic project"
date: "October 28, 2026"
geometry: margin=2.3cm
fontsize: 10.5pt
colorlinks: true
toc: true
toc-depth: 2
---

# Abstract

Whole-body motion tracking is the dominant route to expressive humanoid control, but every humanoid still gets its own tracker and its own hand-tuned retargeter. SuperMimic showed that one learned differentiable world model trains a tracker on a single GPU in hours; MorphMimic showed one such model and one policy can serve three humanoids; neither transfers to a humanoid it has not seen, and no published method tracks human motion zero-shot on an unseen humanoid. We propose **GeoMimic**, a single controller whose only per-robot input is the robot's model file. Its premise is that the configuration space of a rigid body is a Riemannian manifold with the mass matrix as metric, so every quantity the controller needs about a body — a description, an effort measure, references for new motions, and the inertial part of its dynamics — can be computed from the model file in a form that does not depend on joint naming, ordering, sign or offset conventions.

GeoMimic refines the six proposals of the original programme into one architecture with four parts. (1) A **geometry layer**: a batched, differentiable rigid-body library that, from per-body parameters, returns the mass matrix, bias forces, task-point Jacobians, contact projectors and operational-space inertias, and derives from them a morphology descriptor, a coordinate-free effort functional and analytic terms for the world model. (2) A **structured world model** that keeps SuperMimic's training loop and learned residual, but routes each body's inertia and actuator model through analytic terms, so the shared network learns only what bodies share (contact and unmodelled effects) rather than re-estimating each body's inverse mass matrix from a descriptor vector. (3) A **synergy library** built once from human motion by contact-mode-aware geodesic segmentation, from which references for any body are produced either instantly as scaled task-space synergy goals or, for anchor bodies, by solving a geodesic boundary-value problem on the body's own contact manifold, with a single dial between "robot-geodesic" and "human-style" references. (4) A **geodesic-deviation effort prior**, the inertia-weighted actuation needed to bend the body away from its passive motion, which is the same functional used in retargeting and in the tracking reward and is normalised so one weight serves every body (*rescoped after Phase 1: it does not lower motor energy on the G1 and is kept as a retargeting regulariser and diagnostic, not a training reward; see §3.5 and §7.2*). Training uses SuperMimic's backpropagation-through-time through the structured model, across three or more real humanoids and a continuum of procedurally generated ones simulated as per-world parameter variations in MuJoCo Warp.

Relative to the original programme, we (a) replace the Jacobi metric and pure kinetic-energy geodesics with the contact-constrained kinetic metric plus gravity treated as a known force, which is well defined at every speed and gives an effort measure equal to inertia-weighted actuation; (b) replace shooting-tolerance segmentation with Klein et al.'s parallel-transport velocity-direction criterion; (c) make references for procedurally generated bodies free by moving goals and rewards to a shared task space, reserving boundary-value retargeting for a curated anchor set; (d) compute the effort prior from the commanded torque and the analytic layer rather than from second differences of predicted states; (e) make large-scale morphology randomization a requirement rather than an option, because the evidence from XHugWBC and extreme embodiment randomization shows that body variety, not descriptor quality, is what a zero-shot claim rests on; and (f) demote the latent pullback metric (A3) to an optional analysis. The plan is staged so that each phase ends in a publishable result and a go/no-go gate: a coordinate-free effort prior on one robot; zero-shot interpolation to a held-out real humanoid with matched-compute baselines; the structured world model as the ablation that explains the gain; geodesic synergies as references and as a large-scale test of the geodesic synergy hypothesis; and hardware deployment on at least one robot absent from training.

# 1. The problem and the thesis

**Goal.** One whole-body controller that tracks human motion on any humanoid, including one it was never trained on, given only that robot's model file (URDF/MJCF) — with no per-robot retargeter, descriptor hand-picking or fine-tuning.

**Why now.** Three facts make the goal plausible and one fact shows what is missing.

* Training cost has collapsed. SuperMimic trains a whole-body tracker on one H100 in about 3 hours by backpropagating through a learned differentiable world model, against about 21,000 GPU-hours for the PPO-based SONIC, and fails on 25 of 129,514 benchmark motions after 3 hours (0 after 9.8 hours on two GPUs) [SuperMimic].
* Sharing across a few robots works. MorphMimic trains one world model and one policy for the Unitree G1, AgiBot X2 Ultra and Booster T2, each within 0.02 mean return of a single-robot specialist, in 16.3 GPU-hours [MorphMimic].
* Massive body randomization works for simpler commands. XHugWBC, trained on randomized variants of a G1 template, controls seven real humanoids zero-shot (Booster T1, Fourier N1, G1 23- and 29-DoF, AgiBot X2, Dobot Atom, Unitree H1-2) through a velocity/posture command interface, and reaches about 85% of specialist return in simulation on 12 unseen robots [XHugWBC]. Bohlinger and Peters' extreme embodiment randomization trains one locomotion policy across 50 legged robots and up to 10 million sampled embodiments, though sim-to-real on unseen humanoids remains unreliable [ER].
* Transfer of *motion tracking* to new bodies does not work yet. MorphMimic's G1-trained policy stays below 2% survival on the T2 zero-shot in every setting [MorphMimic]. Any2Any needs about 90 GPU-hours of target-side adaptation and reports no zero-shot result [Any2Any]. X-WBC keeps robot-specific modules [X-WBC]. XHugWBC itself names "motion tracking needs embodiment-specific retargeting" as its open problem [XHugWBC]. Humanoid-GPT's "zero-shot" is across motions on one robot, not across bodies [Humanoid-GPT].

**What is missing.** A description of a body that is physically complete, computable for any body, and used *inside the dynamics* rather than only as a conditioning vector; and references that do not require a hand-tuned retargeter per body. Classical mechanics provides the description: the configuration space is a Riemannian manifold whose metric is the mass matrix. Geodesics of that metric are force-free motions; the geodesic synergy hypothesis proposes that natural movement is composed of them.

**Thesis.** A differentiable world model (cheap, exact gradients of any differentiable function of predicted states) combined with the Riemannian geometry of each body (coordinate-free, physically complete, computable from the model file) yields robot-agnostic references, morphology conditioning that enters through physics, and an effort prior with one weight for all bodies. Together with body variety at scale, these enable zero-shot whole-body tracking on unseen humanoids.

# 2. Theoretical foundations

This section states the mathematics the method rests on and makes explicit where the original programme's choices are changed and why.

## 2.1 The configuration manifold and its metric

For a floating-base humanoid with $n$ joints, the configuration $q$ lives on $Q = SE(3)\times\mathbb{R}^n$ (35 coordinates for the G1: 6 base, 29 joints). The equations of motion

$$M(q)\ddot q + C(q,\dot q)\dot q + g(q) = S^\top \tau + J_c(q)^\top \lambda$$

define the kinetic-energy metric $\langle u,v\rangle_q = u^\top M(q) v$. The Christoffel symbols of this metric are exactly the Coriolis/centrifugal terms: $C(q,\dot q)\dot q = \Gamma_q(\dot q,\dot q)$ with $\Gamma^k_{ij} = \tfrac12 M^{kl}(\partial_i M_{lj}+\partial_j M_{li}-\partial_l M_{ij})$. Hence the **covariant acceleration** $\nabla_{\dot q}\dot q = \ddot q + M^{-1}C\dot q$ satisfies

$$M(q)\,\nabla_{\dot q}\dot q \;=\; S^\top\tau + J_c^\top\lambda - g(q),$$

i.e. the covariant acceleration times the metric equals the **total non-inertial generalized force**. A geodesic ($\nabla_{\dot q}\dot q = 0$) is a motion that needs no force beyond what inertia supplies. Everything below follows from this identity.

**Coordinate invariance.** $M$ transforms as a (0,2)-tensor and $\nabla_{\dot q}\dot q$ as a vector under any reparametrization of joint coordinates, so lengths, kinetic energies, geodesics and the inertia-weighted norm $\|\nabla_{\dot q}\dot q\|_M^2$ are unchanged by renaming, reordering, re-signing or offsetting joints. This is the property that frees a controller from the per-robot joint map that every current cross-embodiment method hand-builds, and it holds for the *scalar* and *tensorial* quantities we use; it does not hold for raw joint vectors, which is why joint-space regularizers need per-robot retuning.

**Scaling.** Under a uniform geometric scaling of a body by $\ell$ with constant density, mass scales as $\ell^3$, inertia as $\ell^5$, and the dynamics are similar (Froude similarity) when time is scaled by $\sqrt{\ell}$ and torque by $\ell^4$. We use this to scale synergy durations between bodies and to normalise effort measures so that one weight serves bodies of different size.

## 2.2 Gravity: force, not metric

The original proposals considered three ways to handle gravity: ignore it (kinetic metric), absorb it into the metric (Jacobi metric $g_J = 2(E-V)M$, exact for conservative motion at fixed energy), or lift to an extended space (Eisenhart). We choose none of these for the core system and instead treat gravity as a **known force**. Reasons:

* The Jacobi metric vanishes as $E - V \to 0$, i.e. whenever the body is slow, which is most of the time for a humanoid; and $E$ is not conserved in stance because actuation and contact change it. It is exact only in flight, where we use the momentum constraints directly (§2.4).
* Gravity-compensated covariant acceleration, $M(\nabla_{\dot q}\dot q) + g(q) = S^\top\tau + J_c^\top\lambda$, is defined at every speed, and its inertia-weighted norm is exactly the force the actuators and contacts must supply. That is the quantity a motor-effort prior should measure.
* The motions that need no actuation are the **passive trajectories** $M\ddot q + C\dot q + g = J_c^\top\lambda$. These are the natural generalisation of "geodesic" to a body in gravity. Our synergies are segments of motion close to passive trajectories on the current contact manifold; our effort is the actuation that separates a motion from them.

Jacobi geodesics are retained only as an analysis tool for flight and as a reference point in the discussion of related work; the Eisenhart lift is dropped.

## 2.3 Contact: constrained manifolds and Gauss's principle

A contact mode $c$ (which bodies touch the ground and how) defines $\phi_c(q)=0$, a submanifold $Q_c$ with tangent space $\ker J_c(q)$. Ideal, workless contacts restrict the metric to $Q_c$ and the passive dynamics to the projected form (Aghili 2005)

$$\ddot q = P_c\, M^{-1}\!\left(S^\top\tau - C\dot q - g\right) - M^{-1}J_c^\top (J_c M^{-1} J_c^\top)^{-1}\dot J_c\dot q,\qquad P_c = I - M^{-1}J_c^\top (J_c M^{-1}J_c^\top)^{-1}J_c .$$

Two classical facts anchor this. First, **Gauss's principle of least constraint**: the constrained acceleration is the one closest, in the $M$-norm, to the unconstrained acceleration among all accelerations compatible with the constraints. Our geodesic deviation functional is therefore literally the Gauss "constraint" measure, and the projector $P_c$ is its minimiser. Second, the **constrained inverse inertia** $\bar M_c^{-1} = M^{-1} - M^{-1}J_c^\top(J_cM^{-1}J_c^\top)^{-1}J_cM^{-1}$ is the metric that an actuation torque sees on $Q_c$: the inertia-weighted actuation norm with contacts held is

$$D_{\mathrm{act}} = (S^\top\tau)^\top\, \bar M_c^{-1}\,(S^\top\tau).$$

This is the primary effort functional of GeoMimic (§3.5). It is zero exactly when the motion is passive on $Q_c$, it is coordinate-free, and it never counts the contact force that holds the body up as effort. Touchdown is an impact map onto the new tangent space, $\dot q^+ = P_{c'}\dot q^-$ for plastic impact; liftoff needs no jump. Rolling contacts (side rolls, getting up from lying) are nonholonomic; we model them as rapid sequences of point contacts and leave sub-Riemannian treatment to future work.

Unilateral and friction limits are not in the metric. They are checked after the fact (normal force positive, inside the friction cone) and, where violated, the constraint is dropped and the clip is flagged. Feasibility is ultimately supplied by the physics simulator the tracker trains in.

## 2.4 Flight: symmetry reduction and momentum

In flight no contact acts, and the system has $SE(3)$ symmetry: the centre of mass follows a parabola and the angular momentum about it is conserved, whatever the joints do. In geometric-mechanics terms the shape (joint) coordinates evolve on the reduced manifold with the *locked-inertia* metric, and the base motion is reconstructed through the mechanical connection (the "falling cat" geometry; Marsden–Ostrowski). Two consequences we use:

* **Ballistic projection** (from B1). A retargeted flight phase that violates the parabola or momentum conservation is physically impossible; projecting it onto the nearest trajectory that satisfies both is exact physics, not modelling. The projection is a small constrained optimisation per flight phase (momentum constraints are linear in velocities) and is applied once to the human source in task space and again per body in joint space.
* **Flight synergies live in shape space.** Within flight, "effortless" means zero joint actuation: the shape coordinates follow geodesics of the reduced metric $M_{ss} - M_{sb}M_{bb}^{-1}M_{bs}$ (the Schur complement of the base block), with the base carried by momentum. The flight segmenter and the effort functional use this reduced metric; this corrects the kinetic-metric treatment in A1, which would spend "effort" on the base motion that gravity provides for free.

## 2.5 Geodesic synergies and segmentation

Neilson, Neilson and Bye (2015) proposed that the nervous system plans coordinated movement as geodesics of the body's inertia metric and composes complex movement from them. Biess, Flash and Liebermann (2011) showed that the minimum-jerk and minimum-torque-change models of arm movement coincide when written in this Riemannian form, which is the formal reason to expect inertia-aware priors to capture natural motion better than coordinate-wise ones. Klein, Jaquier et al. (2022) tested the hypothesis on 7-DoF human arm motions, where a Riemannian piecewise-geodesic model reproduced joint angles with mean error 0.03–0.05 rad against 0.07–0.43 rad for a Euclidean piecewise-linear model, and retargeted each synergy to an 8-DoF ARMAR-6 arm as a geodesic in the robot's own configuration space [Klein].

Two of Klein et al.'s technical choices replace those in proposal A1:

* **Segmentation by velocity direction.** A geodesic parallel-transports its own velocity. Klein et al. segment by parallel-transporting the segment's initial velocity along the observed path and cutting when the Riemannian angle between the transported and observed velocity exceeds a threshold $\Delta\theta$. This tests only direction, so speed may vary along a synergy, and it needs no boundary-value solve; it is cheap enough to run over 264 hours of motion. We add forced cuts at contact-mode changes and run it on $Q_c$ in stance and on the reduced shape manifold in flight.
* **Spatial path and temporal profile are separated.** The spatial path of a synergy is the geodesic between its endpoints (the Riemannian logarithmic map); the timing is a reparametrisation that minimises integrated squared acceleration with the observed boundary speeds. This is why a synergy is a (start, end, duration, boundary speeds) object and why a large robot can execute the same synergy at Froude-scaled timing.

Jaquier and Asfour (2022) argue the framework remains overlooked in robotics and list as open problems exactly the gaps we address: transfer of synergies between bodies with different manifolds, interaction with the environment, and gravity. As of this writing, no published work applies geodesic synergies to floating-base, contact-rich whole-body motion.

## 2.6 Task-space geometry

For canonical body points (pelvis, torso, feet, wrists, head) with stacked Jacobian $J_b(q)$, robot $b$ induces on the shared task space $X$ the operational-space inertia $\Lambda_b = (J_b M_b^{-1} J_b^\top)^{-1}$ (Khatib 1987), the dynamically consistent inverse $\bar J_b = M_b^{-1}J_b^\top\Lambda_b$ and the posture nullspace $N_b = I - \bar J_b J_b$. $\Lambda_b$ is the pullback of the kinetic metric to task space: the same intended task-space synergy curves differently on each body, which is the physically correct form of "same intent, body-specific execution". Near kinematic singularities (straight knee) $\Lambda_b$ is unbounded; we use a singular-value floor on $J_bM_b^{-1}J_b^\top$ rather than uniform damping, so the metric is altered only in the degenerate directions. $\Lambda_b$ at canonical poses, encoded by its log-Cholesky factor, is part of the morphology descriptor; $\Lambda_b(q)$ along a motion is an optional reward weighting.

## 2.7 Discrete mechanics and exact gradients

SuperMimic's policy gradient is the first-order gradient of the imagined return through the world model's Jacobians. Any differentiable function of predicted states — $D_{\mathrm{act}}$, a $\Lambda$-weighted task error, a constraint residual — therefore receives an **exact** gradient with respect to every action in the rollout, while a PPO pipeline sees the same term only as a noisy scalar. Two forms of the effort term are available on predicted states: (i) the **torque route**, evaluating the PD law and the analytic layer at the predicted state, which involves no time differences; and (ii) the **variational-integrator route** of B3, the discrete Euler–Lagrange residual of $L_d(q_t,q_{t+1}) = \tfrac{1}{2\Delta t}(q_{t+1}-q_t)^\top M(\bar q_t)(q_{t+1}-q_t)$ (Marsden and West 2001), which needs three consecutive predicted states and amplifies model error. We use (i) as the training term and (ii) as a diagnostic of what the model thinks the realised non-inertial force was.

## 2.8 Why morphology should enter through the dynamics

The transition map of a body factorises as

$$\dot q_{t+1} = \dot q_t + \Delta t\, M_b(q)^{-1}\!\left[S^\top\tau_b(q,\dot q,a) - C_b\dot q - g_b + f_{\mathrm{contact}} + f_{\mathrm{unmodelled}}\right],$$

where $M_b, C_b, g_b$ and the PD actuator $\tau_b$ are known exactly from the model file, and only the last two terms must be learned. A world model that receives a 125-number descriptor and must learn the map descriptor $\to M_b^{-1}$ from three bodies is being asked to infer a $35\times35$ configuration-dependent matrix field from three samples; nothing in its training signal distinguishes the effect of inertia from the effect of actuation or sensing. The empirical counterpart is QWM's finding on quadrupeds that routing the morphology vector through the learned dynamics generalised to held-out robots where routing it directly to actions did not, and that an "out-of-range" robot (no training robot combined its mass, strength and geometry) was the hardest case [QWM]. GeoMimic takes the next step: the part of the dynamics that *differs* between bodies is supplied analytically, so the shared network learns the part that bodies *share* — contact with flat ground and actuator non-idealities — in inertia-whitened coordinates where a unit residual means the same thing on every body.

# 3. The GeoMimic system

The robot's model file is the only per-robot input. Figure: `model file → geometry layer → {descriptor, effort functional, analytic dynamics terms, task-point Jacobians} → {structured world model, policy decoder, reward} ; human library → synergy library → {task-space synergy goals (any body), geodesic BVP references (anchor bodies)}`. The training loop is SuperMimic's; sharing follows MorphMimic; body variety follows XHugWBC/ER.

## 3.1 Geometry layer

A batched, differentiable rigid-body library (PyTorch, GPU) that takes **per-world** kinematic and inertial parameters (link transforms, joint axes, link masses, centres of mass, inertia tensors, armature, PD gains, torque limits, canonical-body and foot-geometry frames) for a fixed topology template and returns, for a batch of configurations:

* $M(q)$ by the composite rigid-body algorithm; $C(q,\dot q)\dot q + g(q)$ by recursive Newton–Euler; $g(q)$ separately; all with autodiff.
* Jacobians $J_i(q)$ of canonical bodies and contact frames; $\Lambda(q)$ with singular-value floor; $P_c$, $\bar M_c^{-1}$ for a contact mode given as a mask over contact frames.
* The PD actuator torque $\tau = \mathrm{clip}(k_p(q_{sp}-q) - k_d\dot q, \pm\tau_{\max})$ with MorphMimic's action map $q_{sp} = q_0 + \alpha a$, $\alpha = \kappa_a\tau_{\max}/k_p$, so that a unit action changes proportional torque by the same fraction of the effort limit on every body.

Per-world parameters are the *same arrays* that MuJoCo Warp uses for its batched model fields, so the layer and the simulator describe the same body by construction. Validation: $M$, $g$, $J$ match `mj_fullM`, `mj_rne`/`qfrc_bias` and `mj_jac` to numerical precision on random configurations of every template; free-flight trajectories from the analytic terms match MuJoCo's with gravity and no contact. Cost: a 35-DoF CRBA is on the order of $10^5$ flops; at $4096\times32$ imagined steps per update this is about $10^{10}$ flops, two orders of magnitude below the $2048$-wide dynamics MLP, so the concern in the original programme that the analytic terms are expensive "millions of times per update" does not hold at this scale; the backward pass costs about three times the forward. This is measured in Phase 0.

**Morphology descriptor $m_b$** (computed, not hand-picked): log mass; log eigenvalues of $M$ at three canonical poses (stand, crouch, arms raised); composite rigid-body inertia of canonical subtrees (legs, arms, torso) expressed in the pelvis frame; log-Cholesky factors of $\Lambda$ at the canonical points at the same poses; canonical-point positions at the standing pose (limb-length information); log PD gains and torque limits in canonical slot order; IMU body and its offset from the pelvis. Constant features are mapped to zero, as in MorphMimic. The descriptor is normalised with running statistics across the procedural population, not across three robots.

## 3.2 Body population and canonical layout

* **Canonical joint and body slots** (MorphMimic/XHugWBC): a 32-slot canonical joint space with per-joint permutation, sign and offset, zero-padded for absent joints; canonical body slots for pelvis, torso, three bodies per leg and arm, head. Joint-count differences are handled by padding and by the task-space goal interface (§3.4), which never sees joint dimensions. Attention over per-joint tokens (URMA) is a stretch alternative evaluated in Tier 4.
* **Real robots**: G1 (29), X2 Ultra, T2 as in MorphMimic, plus every public humanoid URDF that fits the layout (candidates used by XHugWBC/Any2Any: Booster T1, Fourier N1, Unitree H1/H1-2, Dobot Atom, LimX Oli). More real bodies lower the burden on procedural ones and give more leave-one-out tests.
* **Procedural bodies**: from each real template, sample link affine stretch/shear, density scaling, inertia perturbations in the Cholesky (Rucker–Wensing) parameterisation so every inertia is physically valid, joint-axis tilts, joint position offsets, PD gains and torque limits scaling with mass, armature/damping, IMU placement, and lockable waist/wrist/head joints (XHugWBC Tables 2–3 and ER give tested ranges). In MuJoCo Warp these are **per-world batched model fields** (`body_mass`, `body_inertia`, `body_ipos`, `body_pos`, `geom_size`, `jnt_axis`, actuator gain/bias, `dof_armature`, `dof_damping`), so a batch of 4096 worlds can hold 4096 different humanoids of one topology without recompiling; ER-style resampling on reset gives an effectively continuous population. Topology variants are separate compiled templates.
* **Validity filter**: a body is kept only if it can stand under its PD controller at the default pose for 2 s in simulation and its descriptor lies within set bounds; rejected bodies are logged with the reason. Held-out bodies are drawn at the edges and outside the training ranges to test extrapolation.

## 3.3 Structured world model

SuperMimic's world model is kept — residual prediction in the pelvis-heading frame, 8-step autoregressive fit on logged windows, learned termination hazard, sim-context $\xi$ — with one structural change. The dynamics head predicts in two parts:

$$\dot q_{t+1} = \dot q_t + \Delta t\, M_b^{-1}\!\left[S^\top\tau_b - C_b\dot q_t - g_b\right] \;+\; \Delta t\, M_b^{-1/2}\, r_\omega\!\left(\tilde s_t, a_t, \xi, m_b\right),\qquad q_{t+1} = q_t \oplus \Delta t\,\dot q_{t+1},$$

with a semi-implicit step at the 50 Hz control rate (optionally four 5 ms substeps as MuJoCo). The residual $r_\omega$ is a shared MLP that outputs an inertia-whitened generalized impulse; its input includes the whitened bias force and the state in the heading frame. Terminations, observations and rewards are heads as in SuperMimic. Ablations: (a) plain SuperMimic MLP with $m_b$ concatenated (MorphMimic); (b) analytic $M^{-1}$ only; (c) full analytic terms with whitened residual; (d) (c) with substeps. The leading indicator for zero-shot readiness is **8-step prediction error on held-out bodies**, measured online on policy rollouts: a body the model cannot predict is a body the policy cannot control.

## 3.4 References and goal interfaces

**Synergy library (built once).** Human motion (BONES-SEED, LAFAN1; SMPL-X fits) is lifted to a floating-base human model with anthropometric inertias (de Leva tables scaled by subject height and mass, as Klein et al. did with the MMM model). Per clip: contact modes are labelled from foot/body geometry distances and velocities with HMM smoothing (SuperMimic's feasibility filter already measures exact geom-to-plane distances); flight phases are ballistically projected; then the parallel-transport segmenter runs on $Q_c$ (stance) or the reduced shape manifold (flight). Each synergy is $\sigma = (X_{\mathrm{start}}, X_{\mathrm{end}}, T, c, \dot X_{\mathrm{start}}, \dot X_{\mathrm{end}}, \text{dense path})$ with $X$ the canonical-body poses. Robustness check: segment boundaries must be stable (Jaccard overlap > 0.8) under $\pm20\%$ perturbation of the human inertias; the segmentation statistics (segments per second, reconstruction error by motion class, null model: Euclidean zero-velocity-crossing segmentation) are a scientific result on their own.

**References for any body, instantly.** Canonical-body targets are produced by a skeleton-parameter-aligned scaling (as in SPARK: calibrate the human skeleton to the body's limb lengths), Froude-scaled in time, with the root scaled uniformly to avoid foot sliding, plus foot-height correction. No joint-space solve is required, so references for 10 million procedural bodies are free. Joint-space references are never needed by the reward (SuperMimic's tracking reward is on body poses and velocities only); they are needed only as goal inputs in the joint-space goal variant, which we keep for real robots.

**Geodesic references for anchor bodies.** For real robots and a curated set of 50–200 procedural anchors, each synergy is realised by the boundary-value problem on $Q_c$

$$q_b^\star = \arg\min_{q(\cdot)} \int_0^{T_b}\!\Big[\tfrac12\,\dot q^\top M_b\dot q + \lambda_{\mathrm{eff}}\,D_{\mathrm{act}}(q,\dot q,\ddot q)\Big]dt + \lambda_{\mathrm{style}}\!\int_0^{T_b}\!\|X_b(q)-X_h\|^2dt,\quad q(0)=q^{\mathrm{s}},\ q(T_b)=q^{\mathrm{e}},\ \phi_c(q)=0,\ q\in[q^{\min},q^{\max}],$$

discretised by direct collocation (batched on GPU) and warm-started from a kinematic retarget (GMR/SOMA), with boundary configurations from IK regularised toward a canonical posture shared across bodies to keep correspondence. The **style dial** $\lambda_{\mathrm{style}}$ interpolates between pure robot-geodesic references ($\lambda_{\mathrm{style}}=0$, proposal A1) and kinematic references ($\lambda_{\mathrm{style}}\to\infty$). This removes A1's two main risks at once: segment explosion no longer degrades anything (the dense path term carries the motion when the geodesic prior is wrong), and loss of style is a tunable, measurable quantity. Flight phases are ballistically projected per body. Feasibility (normal forces, friction cone, joint limits, foot slide, penetration) is audited and reported; the tracker in full physics supplies the rest. Note the kinship with SPARK's kinodynamic refinement from the SuperMimic group: GeoMimic's BVP is cheaper (no torque trajectory variables; contacts as holonomic constraints; geodesic prior instead of full inverse dynamics) and coordinate-free, and SPARK-style full kinodynamic refinement is the natural verification tool for the anchor set.

**Two goal interfaces, one decoder.** (i) **Dense task-space goal**: $K=10$ future canonical-body frames, position-free in the reference heading frame (MorphMimic's full-motion goal with the joint block removed), so the interface is independent of joint count. (ii) **Synergy goal**: $(\sigma_{\mathrm{cur}},\sigma_{\mathrm{next}},\text{phase})$, which gives only boundary conditions, contact mode and duration; the policy must itself realise the synergy as a low-effort path on its own body, which it can learn because the geodesic-deviation term is differentiated exactly through the world model. The synergy encoder's latent is aligned to the dense encoder's latent on the same frames (as MorphMimic aligns five-point to motion latents); the five-point teleoperation interface is kept. The synergy interface is the deepest use of the framework and the most interpretable command space (a synergy can be inspected, edited, reordered and composed), but it is not on the critical path for the zero-shot result.

## 3.5 Effort prior and reward

Reward = SuperMimic tracking terms on canonical bodies (optionally $\Lambda_b$-weighted) + regularisers (action smoothness, joint limits) + the geodesic-deviation effort term

$$r_{\mathrm{geo}} = -\,w\,\frac{D_{\mathrm{act}}}{m_b\,g^2}\,,\qquad D_{\mathrm{act}} = (S^\top\tau_b)^\top\,\bar M_{c}^{-1}\,(S^\top\tau_b),$$

which is dimensionless, so one $w$ serves every body. The contact mode $c$ in imagination is read from the reference (it is a regulariser, so mismatch is tolerable); a learned contact head is an upgrade. Variants compared at matched return: gravity-compensated unprojected ($\bar M_c^{-1}\to M^{-1}$, V2 of B3), projected (above, V3), and baselines (squared torque, squared joint acceleration, mechanical power, each tuned per robot). The claim is not that an inertia-weighted torque penalty is new; it is that **the same normalised term and weight transfer across bodies without retuning**, that it beats tuned joint-space penalties on the return–energy Pareto front, and that exact gradients make it cheap to optimise. In flight the weight is lowered per motion group (B3's laziness mitigation).

> **Phase 1 outcome (2026-11-25, `docs/FINDINGS.md` §4).** The return–energy claim is refuted on the G1: each penalty lowers mainly its own measure, and on motor electrical power the tuned torque penalty beats V2/V3 (−24% vs −16% / −6% at equal or better tracking). $M^{-1}$ weights torque by the inverse of the inertia it accelerates, so V2 moves effort from the light distal joints (ankles: ≈70% of $D_{\mathrm{act}}$) to the heavy proximal ones (hips, knees), where the motors spend most of the energy. Rescoped: $r_{\mathrm{geo}}$ is off ($w=0$) in Phase 2 training; $D_{\mathrm{act}}$ remains the regulariser inside retargeting (§3.4) and a logged diagnostic. The transfer claim (one normalised weight across bodies) is untested, not refuted, and is deferred to after Phase 2. No energy claim is made for it.

## 3.6 Training and sharing

SuperMimic's three-phase loop, unchanged: collect with action noise into per-body replay buffers; fit the world model on 8-step windows; improve policy and critic by BPTT over 32-step imagined rollouts. Shared parameters are averaged across body streams before clipping (MorphMimic eq. 12); normalisers, residual scales, limits and default poses stay per body (for procedural bodies, per-template statistics with descriptor-conditioned scaling). Morphology enters the decoder by concatenation and FiLM, the critic by concatenation, and the world model through the analytic layer and $m_b$. The procedural population is resampled on reset at a curriculum-controlled rate. Hyperparameters start from SuperMimic Table A.5 and MorphMimic Appendix B.

# 4. State of the art

| Approach | Training | Body description | Correspondence | References for a new body | Zero-shot to unseen humanoid | Compute |
|---|---|---|---|---|---|---|
| SONIC (Luo et al. 2026) | PPO | none (one robot) | n/a | retarget per robot | no | ~21k GPU-h |
| SuperMimic (Liao et al. 2026) | BPTT through world model | none (one robot) | n/a | retarget per robot | no | ~3 GPU-h to SONIC return |
| Humanoid-GPT (Qi et al. 2026) | PPO experts + DAgger, 2B frames | none (G1) | n/a | retarget | no (zero-shot across motions only) | large |
| URMA / ER (Bohlinger et al. 2025) | PPO, 50 robots, 10M embodiments | per-joint descriptions, attention | learned | locomotion only, no references | yes for locomotion; sim-to-real on unseen humanoids unreliable | ~40 h A100 |
| XHugWBC (Xue et al. 2026) | RL, randomised G1 template | kinematic tree + GCN/Transformer | 32-slot canonical joints | velocity/posture commands only | yes: 7 real humanoids, 100% task success; ~85% specialist return in sim | large |
| Any2Any (Yang et al. 2026) | PPO + LoRA adaptation | source-policy layout | kinematic alignment matrices | GMR per robot | no (≈90 GPU-h adaptation) | ~1% of scratch |
| X-WBC (Zhang et al. 2026) | PPO, 9 sim / 4 real | robot-specific modules | human-centred tokens | retarget per robot | partial (modules) | large |
| QWM (Danesh et al. 2026, quadrupeds) | DreamerV3 imagination | morphology vector in encoder and RSSM | fixed template | n/a | yes, held-out quadrupeds incl. one out-of-range; real Go1/ANYmal-D | moderate |
| MorphMimic (Yang et al. 2026) | BPTT through world model | hand-picked 125-D descriptor, FiLM | canonical joint map + latent alignment | SOMA retarget per robot | no (T2 < 2% survival) | 16.3 GPU-h, 3 robots |
| Klein et al. 2022 | geodesic segmentation + shooting | mass matrix (arm) | synergy endpoints | geodesic realisation on robot arm | fixed-base arm only | n/a |
| SPARK (Wang et al. 2026) | kinodynamic trajectory optimisation | URDF skeleton | skeleton-parameter alignment | yes, per clip per robot | retargeting only | per clip |
| **GeoMimic (proposed)** | BPTT through *structured* world model | mass-matrix field; metric descriptor; analytic inertia in dynamics | shared synergies / task space | scaled synergy goals (any body); geodesic BVP (anchors) | target: interpolation then extrapolation | target: MorphMimic-like per body |

**Reading of the table.** Zero-shot has been achieved only for *command* interfaces (velocity, posture) and only through massive body randomization with a joint-tokenised or canonical-slot policy. Zero-shot *motion tracking* on an unseen humanoid has not been shown; the two obstacles named by the field itself are per-robot retargeting (XHugWBC) and the learned model's accuracy on a new body (MorphMimic). Model-based cross-embodiment work on quadrupeds (QWM) indicates that morphology routed through dynamics generalises where direct conditioning does not. Geodesic synergies have been validated only on fixed-base arms. GeoMimic is the first to combine body randomization, a differentiable world model with analytic inertial structure, and geometry-derived references and priors for whole-body tracking.

**What GeoMimic borrows and what it must beat.** It borrows the canonical-slot layout and the randomization ranges from XHugWBC/ER, the training loop from SuperMimic, the sharing scheme from MorphMimic, the segmentation criterion from Klein et al., and the skeleton alignment idea from SPARK. A fair evaluation must include, under matched compute: MorphMimic's hand descriptor *with* the same procedural population (so gains are not attributed to randomization alone), and at least one history-based or tokenised baseline without geometry.

# 5. Strengths and weaknesses

**Strengths.**

* *Physically complete, automatic body description.* $m_b$ and the analytic terms are computed from any model file; nothing is hand-picked, which is what makes a population of millions of bodies practical.
* *Morphology through physics.* The shared network learns contact and unmodelled effects in whitened coordinates; the body-specific inertia and actuator are exact. This is the most direct answer to MorphMimic's identified failure mode (model error on a new body enters every gradient).
* *References without a per-robot retargeter.* Scaled synergy goals cost nothing per body; geodesic BVP references for anchors are coordinate-free and dynamics-aware, with a measurable style dial.
* *One coordinate-free effort functional.* Normalised, with exact gradients; used as the regulariser inside retargeting. (Phase 1 showed it is not a better energy penalty than a tuned torque penalty on the G1; whether one weight transfers across bodies is deferred.)
* *Staged value.* Each phase (effort prior; zero-shot interpolation; structured model; synergies) is publishable alone, and the geometry layer and population engine are reused by all.
* *Scientific by-product.* Segment statistics across 264 h of whole-body motion are the first large-scale test of the geodesic synergy hypothesis beyond the arm.
* *Interpretable command space.* Synergies can be inspected, edited and composed; this is a better substrate for planners and language interfaces than raw latents.

**Weaknesses.**

* *Geometry says nothing about sensors or actuators beyond their nominal models.* MorphMimic traced much of its T2 failure to a trunk-mounted IMU; only randomization of sensing and actuator non-idealities addresses this, and GeoMimic depends on it as much as XHugWBC does.
* *Contacts remain learned.* The hardest part of the dynamics is still in the residual; the analytic part may buy less than hoped if contact error dominates prediction error.
* *Synergy segmentation inherits the human inertia approximation and may fragment on acrobatic motion.* The style dial contains the damage but the hypothesis test may come out negative for some motion classes.
* *More engineering than the alternatives.* A second dynamics library kept consistent with the simulator, a population engine, a BVP solver, a segmenter. Attention-based randomization methods learn correspondence without any of this.
* *Humanoid layout assumed.* Canonical slots and body points presume a humanoid; non-humanoid topologies are Tier 4.
* *Novelty perception.* The effort prior can be read as "another torque penalty"; the descriptor as "another descriptor". The case rests on transfer with one weight, on the structured model's held-out prediction error, and on references for any URDF — results, not formulation.

# 6. Obstacles, limitations and how to overcome them

**1. Physics versus geometry.** *Obstacle:* kinetic geodesics ignore gravity and contact; the Jacobi metric degenerates at low speed; rolling contact is nonholonomic. *Resolution:* gravity as a known force, contact as holonomic constraints with Gauss-principle projection, flight by symmetry reduction with momentum constraints; rolls as point-contact sequences, flagged as a known limitation; the policy, trained in full physics, supplies feasibility where the geometry is approximate.

**2. World-model error on unseen bodies.** *Obstacle:* every gradient is biased by model error; second differences amplify it. *Resolution:* analytic inertial and actuator terms; whitened residual; effort term via the torque route (no time differences); 8-step held-out-body prediction error as a gate before any zero-shot claim; optional uncertainty-penalised imagination (as RWM-U) if held-out error is high; the procedural population makes "unseen" bodies in-distribution for the residual.

**3. References and correspondence.** *Obstacle:* zero-shot still needs references; BVP retargeting of 130k clips per body is millions of solves; segments may explode. *Resolution:* task-space scaled synergy goals for the population (no solve); BVP only for anchors, batched on GPU, warm-started, and solved lazily for clips used in the current epoch; the style dial bounds the downside; segment statistics reported by motion class with a null model.

**4. Embodiment coverage and sensing.** *Obstacle:* few real humanoids; procedural bodies must be valid; sensing and actuation differences matter as much as inertia; topology differences break slot layouts. *Resolution:* Cholesky-valid inertia sampling with a stand test; randomise IMU body/offset, encoder noise, actuator delay (0–40 ms as MorphMimic), gains and limits; include sensing parameters in $m_b$; lockable joints and multiple compiled templates; collect every public humanoid URDF that fits the layout.

**5. Compute and engineering.** *Obstacle:* analytic terms at every imagined step; a second dynamics library; the BVP at scale. *Resolution:* the flop estimate (§3.1) says the analytic layer is $\sim$1–3% of the MLP cost — measured in Phase 0 with a hard budget (< 25% slowdown of an update); the geometry layer shares parameter arrays with MuJoCo Warp and is validated against it in continuous integration; BVP solves are offline and amortised.

**6. Experimental hygiene.** *Obstacle:* gains attributed to the wrong ingredient; noisy transfer results; benchmark motions are training motions. *Resolution:* matched compute and architectures; the "MorphMimic descriptor + same population" baseline; three or more seeds for every transfer number; held-out clips as well as held-out bodies; pre-registered gates.

**7. Hardware.** *Obstacle:* a zero-shot claim on hardware needs a robot absent from training, with its own sensing. *Resolution:* leave one owned robot out of training (e.g. train on G1 and all others, deploy on T2 or on a borrowed T1/H1-2); if hardware is unavailable, report sim-to-sim leave-one-out across every real template and few-shot cost on the deployed robot; log motor currents for the effort claim.

**What GeoMimic does not claim.** It does not address terrain or object interaction (flat ground only, as SuperMimic), real-world system identification, learning from real-robot data, dexterous hands, or non-humanoid topologies before Tier 4. Task success does not validate the geodesic synergy hypothesis; only the controlled segmentation analysis bears on it.

# 7. Methodology and implementation plan

## 7.1 Tiers and claims

| Tier | Claim | Bodies | Main ingredients | Effort |
|---|---|---|---|---|
| 1 Geometric prior | ~~A coordinate-free effort term improves single-robot tracking on the return–energy front~~ (refuted, §3.5) and transfers across robots with one weight (deferred) | G1; then G1, X2, T2 | geometry layer, $D_{\mathrm{act}}$ | months 1–3 |
| 2 Zero-shot interpolation | One policy controls an unseen humanoid inside the training range; the structured world model explains the gain | 3+ real, 10$^3$–10$^6$ procedural | population engine, metric descriptor, structured world model | months 3–8 |
| 3 Physical references | Geodesic, contact- and flight-consistent references from any URDF; synergy goal interface; hypothesis test | anchors + real | synergy library, BVP retargeter, synergy encoder | months 6–11 |
| 4 Broad embodiment | Transfer across size and joint count; hardware on a robot absent from training; first steps beyond humanoids | wide procedural, different topologies | per-joint tokens, extrapolation set, hardware | months 10–14+ |

## 7.2 Phases, deliverables and gates

**Phase 0 — Infrastructure (weeks 1–4).**
Reproduce SuperMimic on LAFAN1 (target: return 0.82 within ~1.2 h on one H100; if code is unavailable, reimplement from the paper, whose appendices are complete) and MorphMimic's three-robot unified run. Build the geometry layer and its tests. Measure the analytic-layer overhead inside an imagined rollout.
*Gate:* SuperMimic LAFAN1 curve reproduced within 10%; geometry layer matches MuJoCo to $10^{-6}$ relative on $M$, $g$, $J$; overhead < 25% per update.

**Phase 1 — Effort prior on G1, then three robots (weeks 4–11).**
Add $r_{\mathrm{geo}}$ (V2 and V3) and the baselines; sweep weights on LAFAN1; Pareto curves of return versus mechanical energy and torque; full BONES-SEED with the best weight; then one normalised weight across G1, X2, T2 versus a torque penalty tuned on G1 only. Library-wide effort map by motion group (data curation by-product).
*Gate:* V3 on or above every baseline's Pareto curve on LAFAN1; BONES-SEED return within 0.02 of baseline with lower energy on $\ge$ 70% of motion groups; smaller return loss when transferring the weight than the torque penalty. *Fallback:* report invariance and transfer only; keep $D_{\mathrm{act}}$ as the retargeting regulariser.
*Outcome (2026-11-25):* gate P1.1 failed (see §3.5 and `docs/FINDINGS.md` §4); the fallback is taken. P1.2 (BONES-SEED energy) is dropped. P1.3 (weight transfer) is deferred to after Phase 2. Phase 2 trains with $w=0$ on a baseline matched to the official SuperMimic code (constant learning rate, Muon, LayerNorm+GELU blocks).

**Phase 2 — Population engine, descriptor and zero-shot interpolation (weeks 6–20).**
Procedural humanoid generator with Cholesky-valid inertias, per-world MuJoCo Warp fields, stand-test filter, IMU and actuator randomization; metric descriptor replacing MorphMimic's geometry block (gate: no regression beyond 0.01 on the six robot–interface pairs); dense task-space goal interface; train on real + procedural bodies; leave-one-real-robot-out for each real robot; held-out procedural bodies at the edges. Baselines at matched compute: MorphMimic descriptor without population, MorphMimic descriptor *with* population, no descriptor (history-based inference).
*Gate (main result 1):* zero-shot survival on every held-out real robot higher than every baseline, with $\ge$ 3 seeds; prediction error on held-out bodies within 1.5× of training bodies. *Fallback:* report few-shot cost (GPU-hours to specialist return) and which features carry the gain.

**Phase 3 — Structured world model (weeks 14–24).**
Analytic $M^{-1}$, bias and actuator terms with whitened residual; ablations (a)–(d) of §3.3 on held-out bodies' 8-step error and on policy return at equal compute; MuJoCo consistency checks on free flight and on welded-feet stance.
*Gate:* lower held-out prediction error at equal compute, and equal or higher zero-shot survival than Phase 2's model. *Fallback:* plain model with $\Lambda(q)$ and whitened bias as inputs.

**Phase 4 — Synergy library, geodesic references, synergy interface (weeks 18–34).**
Human floating-base model with anthropometric inertias; contact labelling with HMM smoothing (validate on 200 hand-labelled clips: > 95% frame accuracy on locomotion, > 85% multi-contact); ballistic projection and momentum-violation audit of BONES-SEED flight phases; parallel-transport segmenter with forced cuts; robustness to inertia perturbation; segment statistics with null model. Batched collocation BVP on $Q_c$ for G1, X2, T2 and 50–200 anchors with the style dial; feasibility audit; train SuperMimic on geodesic versus kinematic references at several $\lambda_{\mathrm{style}}$. Synergy goal encoder aligned to the dense latent.
*Gates:* segmentation reproduces locomotion clips within the kinematic-retarget gap on $\ge$ 80% of clips at a stable segment rate; geodesic references track within 0.02 return of kinematic ones with lower torque on G1; projected flight references give equal or fewer failures on flips, jumps and rolls at each checkpoint (SuperMimic Table A.8 is the baseline); synergy interface within 0.05 return of the dense interface. *Fallback:* references at $\lambda_{\mathrm{style}}$ large (near-kinematic) with ballistic projection only; the hypothesis test is reported whatever its sign.

**Phase 5 — Contact-mode structure and contact-rich groups (weeks 28–40).**
Mode-conditioned projection in retargeting and reward; mode head for the world model; lying/standing-up/kneeling/crawling groups; rolls as point-contact sequences.
*Gate:* fewer failures on contact-rich groups than SuperMimic on original references; lower prediction error on contact-rich clips. *Fallback:* mode used only in offline references.

**Phase 6 — Extrapolation, hardware and write-up (weeks 36–56).**
Held-out bodies outside the training range (1.5× scale, 2× mass, locked joints, extra joints); per-joint token policy variant; deployment on a physical G1 (locomotion, side roll, flip — SuperMimic's hardware set) and zero-shot on a robot absent from training, with motor-current logging; few-shot cost where zero-shot falls short.
*Gate:* zero-shot or few-shot deployment on a robot not used in training; papers for Tiers 1–3.

Phases 1 and 2 overlap from week 6, Phases 3 and 4 from week 18; two people can run the plan in about 12–14 months with 4–8 H100s for the population runs and single GPUs for ablations.

## 7.3 Evaluation protocol

Benchmarks: LAFAN1 (40 clips, 2.45 h) for iteration; filtered BONES-SEED (129,514 clips, 264 h) and MorphMimic's common multi-robot set (128,786 clips); held-out clips; held-out real robots (leave-one-out) and held-out procedural bodies (edge and out-of-range). Metrics: normalised return; survival and failed motions per group; zero-shot survival and return; few-shot GPU-hours to specialist return; 8-step prediction error on held-out bodies; RMS/peak torque, mechanical energy, electrical power on hardware; reference quality (foot slide, penetration, momentum violation, friction-cone and normal-force feasibility); segment statistics. Baselines: SuperMimic specialists; MorphMimic unified; MorphMimic descriptor with the GeoMimic population; history-based/no-descriptor; joint-space effort penalties tuned at matched return; where feasible, an ER/URMA-style PPO policy at matched GPU-hours. Hygiene: matched compute and architecture; $\ge$ 3 seeds for transfer numbers; pre-registered gates; reporting of negative results.

## 7.4 Open questions the plan answers

Is whole-body motion close to piecewise passive on the contact manifold, and at what segment rate (Phase 4)? Does a physically complete descriptor beat a hand-picked one at equal body counts (Phase 2)? How many bodies are needed for interpolation across commercial humanoids (Phase 2 scaling sweep: 10, 100, 1k, 10k, continuous)? How much of zero-shot failure is inertia versus sensing (Phase 2 ablation of IMU randomization)? Can a shared, structured model stay accurate enough for analytic gradients on an unseen body (Phase 3)? Are geodesic references easier to track than kinematic ones (Phase 4)? Should synergies be commanded as boundary conditions or dense paths (Phase 4)?

# 8. Changes from the original programme, summarised

| Original | Refined | Reason |
|---|---|---|
| Six separate proposals, combination left open | One architecture: geometry layer + structured world model + synergy library + effort prior | A coherent system is needed for a zero-shot claim; the A/B map becomes the ablation plan |
| Kinetic metric (A1), Jacobi metric (B1), Eisenhart lift | Contact-constrained kinetic metric; gravity as known force; flight by symmetry reduction; Jacobi only for analysis | Well defined at all speeds; effort equals actuation; exact in flight |
| Shooting-tolerance segmentation (A1) | Parallel-transport velocity-direction criterion (Klein et al.) with forced contact cuts | Cheaper, better defined, validated on arms |
| BVP retargeting for every clip and every body | Scaled task-space synergy goals for the population; BVP only for anchors; style dial | Makes procedural training feasible; bounds downside of segment explosion and style loss |
| Effort from second differences of predicted states (B3) | Torque route through the analytic layer; discrete-mechanics route as diagnostic | Avoids amplifying world-model error |
| Lagrangian world model as a late option (A2 step 6) | Structured world model as a core component with an explicit ablation | QWM evidence; MorphMimic's failure mode is model error on new bodies |
| Procedural bodies optional | Mandatory, continuous, per-world MuJoCo Warp fields | XHugWBC/ER show variety is what zero-shot rests on |
| Latent pullback metric (A3) | Optional analysis after Tier 3 | Lowest likelihood, no transfer value |
| "Analytic terms are expensive" | Measured budget (< 25% per update); estimate says 1–3% | Flop count at SuperMimic's batch sizes |

# References

* Liao, Shao, Long, Zakka, Horowitz, Abbeel, Sreenath. *SuperMimic: Scaling Humanoid Whole-Body Control with One Differentiable World Model.* CoRL 2026. [arXiv:2610.28480](https://arxiv.org/abs/2610.28480)
* Yang, Xie, Wang, Gan, Yue, Ames. *MorphMimic: Morphology-Conditioned World Model and Policy Sharing Across Humanoids.* 2026.
* Luo et al. *SONIC: Supersizing motion tracking for natural humanoid whole-body control.* Science Robotics 2026.
* Liao et al. *BeyondMimic.* Science Robotics 2026.
* Klein, Jaquier, Meixner, Asfour. *A Riemannian Take on Human Motion Analysis and Retargeting.* IROS 2022. [arXiv:2208.01372](https://arxiv.org/abs/2208.01372)
* Jaquier, Asfour. *Riemannian geometry as a unifying theory for robot motion learning and control.* ISRR 2022. [arXiv:2209.15539](https://arxiv.org/abs/2209.15539)
* Neilson, Neilson, Bye. *A Riemannian geometry theory of human movement: the geodesic synergy hypothesis.* Human Movement Science 44:42–72, 2015.
* Biess, Flash, Liebermann. *Riemannian geometric approach to human arm dynamics, movement optimization, and invariance.* Phys. Rev. E 2011.
* Xue et al. *Scalable and General Whole-Body Control for Cross-Humanoid Locomotion (XHugWBC).* 2026. [arXiv:2602.05791](https://arxiv.org/abs/2602.05791)
* Bohlinger, Peters. *Multi-Embodiment Locomotion at Scale with extreme Embodiment Randomization.* 2025. [arXiv:2509.02815](https://arxiv.org/abs/2509.02815)
* Bohlinger et al. *One policy to run them all (URMA).* CoRL 2024.
* Yang, Yu, Li, Chen. *Any2Any: Efficient Cross-Embodiment Transfer for Humanoid Whole-Body Tracking.* 2026. [arXiv:2605.23733](https://arxiv.org/abs/2605.23733)
* Zhang, Gu, Zhang. *X-WBC: A Cross-Embodiment Foundation Model for Humanoid Whole-Body Control.* CoRL 2026. [arXiv:2609.15213](https://arxiv.org/abs/2609.15213)
* Danesh et al. *Morphology-Conditioned World Model for Cross-Embodiment Quadrupedal Locomotion (QWM).* 2026. [arXiv:2604.08780](https://arxiv.org/abs/2604.08780)
* Qi et al. *Humanoid-GPT: Scaling Data and Structure for Zero-Shot Motion Tracking.* CVPR 2026. [arXiv:2606.03985](https://arxiv.org/abs/2606.03985)
* Wang, Liao, Zhang, Ren, Sreenath, Xiong. *SPARK: Skeleton-Parameter Aligned Retargeting on Humanoid Robots with Kinodynamic Trajectory Optimization.* 2026. [arXiv:2603.11480](https://arxiv.org/abs/2603.11480)
* Araujo et al. *Retargeting Matters: General Motion Retargeting (GMR).* 2025. [arXiv:2510.02252](https://arxiv.org/abs/2510.02252)
* Feng et al. *GenLoco.* CoRL 2022. · Chen, Murali, Gupta. *Hardware conditioned policies.* NeurIPS 2018.
* Khatib. *A unified approach for motion and force control of robot manipulators: the operational space formulation.* IEEE JRA 1987.
* Aghili. *A unified approach for inverse and direct dynamics of constrained multibody systems based on linear projection operator.* IEEE T-RO 2005.
* Marsden, West. *Discrete mechanics and variational integrators.* Acta Numerica 2001.
* Rucker, Wensing. *Smooth parameterization of rigid-body inertia.* IEEE RA-L 2022.
* Lutter, Ritter, Peters. *Deep Lagrangian Networks.* ICLR 2019. · Arvanitidis, Hansen, Hauberg. *Latent Space Oddity.* ICLR 2018.
* Bullo, Lewis. *Geometric Control of Mechanical Systems.* Springer 2005. · Arnold. *Mathematical Methods of Classical Mechanics.* Springer.
* MuJoCo Warp documentation (per-world batched model fields; non-differentiability). [mujoco.readthedocs.io/en/latest/mjwarp](https://mujoco.readthedocs.io/en/latest/mjwarp/)
