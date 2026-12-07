# Decisions log

Newest first. Each entry: what was decided, why, and what would reverse it.
The course-changing findings are summarised in [FINDINGS.md](FINDINGS.md).

## 2026-12-02 — Phase 2 baseline on the official recipe; P1.1 replicates hold

- `g1_lafan1_official_w0` (official SuperMimic recipe, w = 0, 120k) evaluates at
  return 0.842 (100k and 120k), quality while alive 0.850, 1–2 of 80 episodes falling:
  within seed noise of the old recipe. It is the Phase 2 reference checkpoint.
- Seed 1 replicates of the control, V2 0.012 and torque 9.6 repeat the P1.1 ranking:
  electrical power −19% (torque) vs −11% (V2) at the central estimate; V2 ankles −65%,
  hips+knees +19%. The fallback decision stands. Control return differs by ≈ 0.01
  between seeds, so the baseline claim is parity with SuperMimic's 0.82, not a gain.
- Fixed `scripts/eval_sweep.sh` reading a one-line `QUEUE=(...)`: it ran past the line
  and queued shell words from the next lines as runs (they failed harmlessly).
- Reverse if: more seeds of the official baseline fall clearly below the old recipe.

## 2026-11-25 — P1.1 fallback taken; Phase 2 on the official SuperMimic recipe

- P1.1 failed (entries below). The proposal's fallback is taken: no energy claim for
  `r_geo`, w = 0 in Phase 2 training, `D_act` kept as retargeting regulariser and
  logged diagnostic. P1.2 is dropped; P1.3 (weight transfer across G1/X2/T2) is deferred
  to after Phase 2. The proposal (§3.5, §7.1, §7.2, the abstract) and the brief's gates
  and reward spec say so; the proposal PDF is not regenerated and is out of date.
- Seed replicates (`scripts/sweep_p11c.sh`, `--seed 1`, the old recipe): control,
  V2 0.012 and torque 9.6, the runs the verdict rests on, ≈ 42 h on the RTX 5080.
- Official recipe (`HybridRobotics/supermimic` at 5fb9229, read 2026-11-25):
  constant LR 2e-4 for WM, policy and critic; `torch.optim.Muon(hidden, lr,
  adjust_lr_fn="match_rms_adamw")` on every Linear weight of an `nn.Sequential` except
  the first and last, Adam on the rest (policy betas (0.9, 0.95)); every MLP
  Linear → LayerNorm → GELU. `--supermimic-official` (`geomimic.train.official`) sets
  `--lr-final-frac 1 --act gelu`, patches MorphMimic's `mlp` builder while the trainer
  builds its networks, and swaps each Adam for a Muon+Adam pair (G1: Muon on 2 / 6 / 1
  weight matrices of WM / policy / critic). Checkpoints carry the layout
  (`uses_ln_first`); the evaluator builds the policy to match, and resuming with the
  wrong flag stops with a clear message.
- Checked on the RTX 4000 (256 envs, 500 iterations): WM-only and actor-critic phases
  step with no non-finite gradients, checkpoint, resume, and evaluate. Not checked:
  speed at full batch size, and whether the recipe tracks as well as the old one. That
  is the first Phase 2 run, `scripts/sweep_p20.sh` (`g1_lafan1_official_w0`, 120k,
  compared with `g1_lafan1_nn_w0`: 0.847 / 0% at 120k).
- Not ported: the official code's CUDA-graph-captured updates (a speed choice), and
  FiLM ordering — with `--decoder-film` the modulation comes before each LayerNorm,
  which matters only for multi-robot runs.
- Reverse if the official-recipe control is clearly worse than 0.84 / 1% at 120k: then
  find which of the three changes costs return before building Phase 2 on it.

## 2026-11-25 — P1.1 on motor electrical power: V2 moves load from ankles to hips/knees

- Neutral measure: the evaluator now writes per-joint means (`joints.csv`: τ², ±τq̇,
  the joint's share τ_j(M⁻¹τ)_j of V2), and `geomimic.scripts.electrical` turns them
  into P = Σ b_j τ_j² + Σ max(τ_j q̇_j, 0) (copper loss + positive mechanical power,
  no regeneration; friction terms left out, ≈ equal across policies tracking the same
  clips). b_j: 5020 motors 0.36 W/(N·m)², the mean of the values identified on a real
  G1 arm (Deniz et al. 2026, arXiv:2606.15915); ankles and waist roll/pitch (2 × 5020)
  0.18. Unitree publishes no K_t or R; hip/knee motors (7520-14 / 7520-22) are scaled
  from 5020 by size and gear ratio to 0.09 / 0.036, and the analysis is repeated with
  them ×¼ and ×4.
- All 13 runs re-evaluated at 120k (40 clips × 2, `NAME=p11b_joints`). Control: ≈ 290 W
  (75 % copper; ankles 95, hips+knees 151, waist 30, arms 18 W). On the control, the
  ankle-pitch joints carry ≈ 70 % of V2 but ≈ 17 % of Στ² and of positive power.
- Change in total electrical power vs control (best weight of each method; quality
  while alive in brackets, control 0.847):

  | hip/knee b | torque 9.6 (0.841) | power 0.43 (0.838) | v2 0.012 (0.833) | v3 0.032 (0.842) |
  |---|---|---|---|---|
  | ×¼ | −18 % | −13 % | **−26 %** | −11 % |
  | ×1 | **−24 %** | −15 % | −16 % | −6 % |
  | ×4 | **−33 %** | −17 % | −2 % | +2 % |

- V2 cuts ankle power by 70 % but raises hip+knee power by 12–16 % (V3 0.032: −28 % /
  +8 %): it shifts torque to the joints where M⁻¹ is small, i.e. it is cheap for V2 and
  not for the motors. Torque and power lower the hips and knees, where most of the
  electrical power is. V2 beats the torque baseline only if hip/knee copper loss is
  well below the size-scaled estimate.
- Verdict for P1.1: on electrical power the torque penalty matches or beats V2/V3 at
  equal or better tracking unless the hip/knee constants are ≤ ¼ of the estimate. The
  gate "V2/V3 Pareto ≥ every baseline" is not met.
- What would reverse it: measured hip/knee constants (current-sensor logs on hardware,
  or Unitree specs) well below the estimate. Open question for the proposal: the
  geometric metric rewards moving effort to heavy proximal joints; a motor-aware metric
  (M⁻¹ replaced by a per-actuator loss metric) is the obvious fix, but it gives up the
  coordinate-free, body-agnostic property P1.3 relies on.

## 2026-11-25 — P1.1 second sweep: each prior lowers its own measure; gate not met

- Second sweep (`scripts/sweep_p11b.sh`, 13 runs × 120k, `--action-noise 0`) evaluated
  clean, 40 clips × 2 repeats, at it 100k and 120k (`scripts/eval_sweep.sh`, results in
  logs/eval_p11b/). Mean of the two checkpoints; effort change vs the w = 0 control
  (return 0.843, quality while alive 0.847, V2 18.3, V3 6.61, Στ² 0.023, Σ|τq̇| 0.486):

  | run | return | quality alive | fail % | V2 | V3 | Στ² | Σ\|τq̇\| |
  |---|---|---|---|---|---|---|---|
  | v3 0.008 / 0.016 / 0.032 | 0.839 / 0.838 / 0.840 | 0.843 / 0.847 / 0.840 | 0.6 / 1.2 / 0 | −2 / −3 / −19 % | −12 / −19 / −36 % | ≈ 0 | ≈ 0 |
  | v2 0.003 / 0.006 / 0.012 | 0.837 / 0.828 / 0.833 | 0.846 / 0.841 / 0.833 | 1.9 / 1.9 / 0 | −27 / −43 / −56 % | −20 / −34 / −48 % | −7 / −9 / −9 % | −1 % |
  | torque 2.4 / 4.8 / 9.6 | 0.846 / 0.837 / 0.833 | 0.846 / 0.837 / 0.836 | 0 / 0 / 0.6 | −2 / −10 / −18 % | +3 / +2 / 0 % | −17 / −24 / −35 % | −5 / −8 / −12 % |
  | power 0.11 / 0.22 / 0.43 | 0.818 / 0.834 / 0.831 | 0.839 / 0.838 / 0.836 | 3.1 / 0.6 / 1.2 | +4 / −3 / −3 % | +2 / −4 / −6 % | −9 / −9 / −13 % | −8 / −14 / −23 % |

- Without collection noise nothing collapses: every run tracks all 40 clips at 0.82–0.85.
  Return differences are mostly failure noise (one failed clip ≈ −1 % return, and
  failures move between checkpoints); quality while alive is the cleaner cost signal
  and falls steadily with weight, by at most 1.6 % (v2 0.012).
- Each prior lowers mainly its own measure. V2 and V3 cut the geometric measures by
  up to 56 % / 48 % but barely touch Στ² (−9 %) and mechanical power (−1 %); torque and
  power cut theirs by 35 % / 23 % and leave V3 unchanged. On V3, V2 at 0.006 and V3 at
  0.032 sit on about the same front (−34 % / −36 % at 0.7–0.8 % quality); V2 reaches
  further, so V3's contact projection buys nothing here.
- Gate P1.1 ("V2/V3 Pareto ≥ every baseline") holds only on the geometric measures,
  which is circular: on Στ² and Σ|τq̇| the baselines dominate. Not passed as a claim of
  lower effort. Likely cause (unverified): M⁻¹ weights torque at low-inertia distal
  joints, while Στ² and power are dominated by hips and knees.
- Next: a neutral effort measure none of the priors optimise (motor electrical energy:
  per-joint copper loss τ²/K_t² plus positive mechanical work, G1 motor constants),
  then re-read this sweep on it; per-joint breakdown of where V2 removes torque.
- W&B: checkpoint storage was ≈ 190 GB of 200; `geomimic.scripts.wandb_prune` deleted
  167.8 GB of intermediate checkpoints (kept: latest, 100k, 120k, every 20k of the
  `nn_` runs, the baseline's evaluated iterations).

## 2026-11-18 — P1.1 first sweep: collection noise confounds it; rerun without noise

- First sweep (`scripts/sweep_p11.sh`, commit 03a0258, 10 runs × 120k on the RTX
  5080) evaluated deterministically, 40 clips × 5 repeats (follow-ups × 2). The
  evaluator now also reports V3 (`d_act_v3`), with sim foot contacts labelled by the
  reference rule (`sim_foot_contacts`), and takes `--action-noise` to evaluate with
  the training noise. Clean eval, it 100k unless noted:

  | run | return | failed | V2 | V3 | Σ τ²/(m g)² | Σ \|τ q̇\|/(m g) |
  |---|---|---|---|---|---|---|
  | control w = 0 | 0.841 | 0% | 17.6 | 6.56 | 0.022 | 0.486 |
  | **V2 0.006** | **0.842** | **0%** | **11.4** | **4.48** | 0.021 | 0.476 |
  | V3 0.003 / 0.006 / 0.012 | 0.832 / 0.833 / 0.830 | 1.2% | 17.9–18.9 | 6.20 / 6.30 / 6.03 | 0.023 | 0.48–0.49 |
  | torque 2.4 | 0.807 | 6.2% | 18.6 | 6.81 | 0.020 | 0.460 |
  | torque 4.8 / 9.6 | 0.425 / 0.694 | 71% / 22% | — | — | 0.020 / 0.017 | — |
  | power 0.11 | 0.792 | 5.0% | 19.4 | 6.83 | 0.022 | 0.455 |
  | power 0.22 / 0.43 | 0.807 / 0.235 | 2.5% / 95% | — | — | 0.023 / — | 0.42 / — |

  At 120k the collapsed runs get worse clean (torque 4.8 0.130, 9.6 0.281, power 0.22
  0.538, 0.43 0.027) but with the training noise (σ 0.1) they track: torque 4.8
  0.813 / 1.2%, 9.6 0.807 / 1.2%, power 0.22 0.815 / 0%, 0.43 0.823 / 0%, and then
  lower their own measure (torque 9.6 Σ τ² −32%, power 0.43 Σ |τ q̇| −16%).
- **Collection noise.** The 320k control is 0.716 / 26% failed clean but 0.845 / 1%
  with noise: the late decline in the 2026-11-09 entry is dependence on the noise,
  not lost skill. The policy observes its previous executed (noisy) action; the
  official SuperMimic code (`HybridRobotics/supermimic`) removed the
  noise for this reason. Penalizing torque or power strengthens the dependence, so
  the first sweep cannot compare methods fairly.
- **V3 calibration error.** V3 weights were set on V2's scale, but V3 on the control
  is 6.56, not 17.6, so the V3 runs got ≈ 1/2.7 of the intended penalty and moved V3
  by only 4–8%. V2 at 0.006 lowered V3 by 32% at no return cost. Keep both variants
  in the rerun.
- **Second sweep** (`scripts/sweep_p11b.sh`, 13 runs, ≈ 7.5 days on the 5080): every
  run with `--action-noise 0`, including a new w = 0 control. V3 weights
  {0.008, 0.016, 0.032} (×2.7), V2 {0.003, 0.006, 0.012}, torque and power as before.
  Learning-rate schedule and optimizer are unchanged, so only the noise and weights
  differ from the first sweep.
- Other differences in the official SuperMimic code, left for after P1.1 so the gate
  compares one change at a time: constant learning rate (ours decays to 0.03 at
  250k), Muon on hidden layers (reported ≈ 2× faster to the same reward; needs porting
  into MorphMimic's trainer), LayerNorm + GELU MLP blocks (MorphMimic has the option,
  not exposed). Already matching: Adam betas, gradient clipping, critic value clamp,
  future goal window, soft termination, a TD-bootstrapped clip sampler.
- Reverse if the no-noise control is clearly worse than 0.84 / 1% clean at 100k:
  then the noise helps exploration and the eval should use it instead.

## 2026-11-09 — LAFAN1 baseline over 320k iterations; P1.1 sweep design

- Run 60p9aqpn (G1, LAFAN1, w = 0, 2048 envs / 1536 imagined / WM 2048, RTX 5080,
  2.9 it/s, 29 h; resumed from dvm9vuwm it 12k). Training metrics improved to the
  end (collect return 0.86, sampler G_mean 0.86 / G_min 0.61, WM 8-step error
  3.3 mm / 0.012 rad). Deterministic eval (40 clips × 5, RTX 4000 Ada):

  | iteration | return | failed episodes | clips failing any / all | quality while alive | frames completed | D_act/(m g²) | Σ τ²/(m g)² | Σ \|τ q̇\|/(m g) |
  |---|---|---|---|---|---|---|---|---|
  | 12k (dvm9vuwm) | 0.785 | 5.0% | 5 / 0 | 0.799 | 98.3% | — | — | — |
  | 40k | 0.799 | 5.0% | 4 / 1 | 0.824 | 96.9% | 19.3 | 0.023 | 0.485 |
  | 100k | **0.838** | **0.5%** | 1 / 0 | 0.841 | 99.5% | 17.6 | 0.022 | 0.485 |
  | 200k | 0.830 | 1.5% | 2 / 0 | 0.840 | 98.6% | 19.0 | 0.023 | 0.502 |
  | 260k | 0.772 | 12.0% | 12 / 1 | 0.834 | 91.9% | 19.2 | 0.023 | 0.503 |
  | 320k | 0.716 | 26.0% | 19 / 5 | 0.816 | 87.1% | 19.4 | — | — |

- Reading: the policy peaks at ≈ 100k (above SuperMimic's 0.82) and then loses
  robustness on full clips while its tracking quality while upright barely moves:
  failures appear in jumps, sprints, runs and fall-and-get-up first, then walks. The
  decline starts after 200k, when the learning-rate multiplier drops below ≈ 0.25
  (decay to 0.03 at 250k). Training episodes are ≈ 9 s while LAFAN1 clips are
  2–4.5 min, so the training metrics cannot see it. Not yet explained; candidates are
  the hard-bin sampler narrowing the visited states late in training and
  over-fitting to training noise / domain randomization. Until then the full-clip
  eval, not collect return, picks checkpoints.
- P1.1 sweep (`scripts/sweep_p11.sh`): 120k iterations per run, baseline schedule,
  w = 0 control = 60p9aqpn at it 100k/120k. V3 at w ∈ {0.003, 0.006, 0.012}, V2 at
  0.006, and the two hand-tuned baselines added for the gate: `--geo-variant torque`
  (Σ τ²/(m g)²) and `power` (Σ |τ q̇|/(m g)), same PD torque, no contact projection
  or flight scaling. Their weights cost the same mean reward as V2 at each w on the
  100k policy (ratios 800 and 36): torque {2.4, 4.8, 9.6}, power {0.11, 0.22, 0.43}.
  Pareto axes: eval return vs each of the three effort measures (the evaluator now
  reports all of them, training logs `geo/torque_sq`, `geo/abs_power`).
- All 10 runs queue on the RTX 5080 (free to run continuously, ≈ 5 days); the RTX
  4000 Ada stays free for development and evaluates finished checkpoints from W&B.
  One GPU for all runs also keeps wall-clock and it/s comparable.

## 2026-11-03 — Deterministic evaluation; first results

- `geomimic.eval.tracking` / `scripts/evaluate.sh`: SuperMimic App. F protocol on
  MorphMimic's `eval` env (no DR, no noise, friction 1.0, no actuator delay), each clip
  from frame 0 to its end or a failure, envs refilled from a clip queue. The GPU sim
  is not bit-reproducible (same clip: return 0.8242 vs 0.8253; a marginal clip failed
  in one run and finished in another), so clips run `--repeats` times and failures
  are rates. A bookkeeping guard raises if an episode's length does not match its
  clip (it caught a clip-assignment bug during development).
- Results on LAFAN1 (40 clips × 5, RTX 4000 Ada):

  | checkpoint | return | failed episodes | clips failing any / all | quality while alive | frames completed |
  |---|---|---|---|---|---|
  | LAFAN1 baseline, it 12,000 (trained on LAFAN1) | 0.785 | 5.0% | 5 / 0 | 0.799 | 98.3% |
  | BONES-SEED 7h, it 320,000 (never saw LAFAN1) | 0.491 | 63.0% | 30 / 21 | 0.776 | 64.8% |

- Reading: the LAFAN1 policy at 12k (≈ 2 h, half batch) is at 0.785 against
  SuperMimic's 0.82. The 7h policy tracks LAFAN1 almost as precisely while upright
  (0.776 vs 0.799) but does not stay up: all fall-and-get-up clips fail (likely
  absent or filtered from the 7h subset), sprints and fightAndSports fail ≥ 90%, and
  walks fail late (minutes into the clip). LAFAN1 clips are 2–4.5 min against ≈ 7 s
  for BONES-SEED, and the retargeting differs, so this mixes horizon length, motion
  coverage and retargeting shift. The clean generalization test is held-out
  BONES-SEED (`seed:40h-minus-7h`), to run on the RTX 5080 machine with the data.

## 2026-10-28 — Interrupted G1 LAFAN1 baseline (run dvm9vuwm)

- Settings: G1, LAFAN1 (40 clips), 2048 envs, imagination/WM batch 2048, r_geo weight
  0 (D_act logged only), RTX 4000 Ada, 1.67 it/s. Stopped at iteration 13,300
  (≈ 2.2 h) when the machine went down at 15:35 (journal ends without a shutdown,
  OOM or GPU error: power loss or hard freeze, not a training failure). W&B
  checkpoints: it4000, it8000, it12000 (`latest`).
- Training-collection metrics (with action noise and domain randomization, so below a
  deterministic evaluation):

  | iteration | 50 | 1,700 | 3,350 | 6,700 | 10,000 | 13,300 |
  |---|---|---|---|---|---|---|
  | normalized return | 0.37 | 0.55 | 0.65 | 0.73 | 0.76 | 0.78 |
  | mean episode length | 35 | 419 | 446 | 478 | 484 | 482 |
  | failures per 50-it window | 7079 | 103 | 75 | 22 | 13 | 7 |
  | WM 8-step err pelvis (mm) / joints (rad) | 23.7 / .052 | 7.6 / .019 | 7.3 / .021 | 6.3 / .019 | 5.6 / .017 | 5.6 / .017 |
  | D_act/(m g²) mean / max | 11 / 187 | 22 / 185 | 25 / 192 | 25 / 169 | 24 / 141 | 25 / 137 |

- Reading: healthy and still improving (+0.035 return over the last 3.3k
  iterations, failures still falling), no non-finite values. The return trajectory
  is in the range of the community reproductions (0.82–0.85 at 1.3–1.7 h on single
  workstation GPUs, deterministic evaluation) given half the imagination batch and a
  slower GPU; SuperMimic's 0.82 has not been reached on the training metric yet and a
  deterministic full-clip evaluation (SuperMimic App. F) has not been run.
- Effort scale for Phase 1: once the policy tracks, D_act/(m g²) settles at ≈ 25 per
  step (≈ 2× the untrained policy), with per-step maxima ≈ 140–190 that fall as
  training proceeds. With r_geo = −w·dt·D, the effort term per step is ≈ −0.5·w
  against a tracking reward of ≈ 0.078 per step. The brief's starting range
  (0.02–0.1 of the tracking scale) is therefore w ≈ 0.003–0.016; sweep
  w ∈ {0.003, 0.006, 0.012} (w = 0.05 would be ≈ 30% of the reward).

## 2026-10-28 — New-machine install and run scripts

- `scripts/install.sh` (uv env, driver/compiler checks, W&B and HF login prompts,
  LAFAN1 and optional BONES-SEED download + conversion, tests), `scripts/env.sh`
  (compiler for Triton, batch presets by GPU memory), `resume_baseline.sh`,
  `train_new.sh`, `mem_probe.sh`. Tested here end to end on a fresh data dir.
- RTX 5080 has 16 GB, less than this card's 20 GB: preset 2048 envs / 1536 imagined
  rollouts / 2048 WM batch, estimated ≈ 14.4 GB from the two measurements here
  (≈ 3.1 GB per 2048 envs, ≈ 6.2 GB per 1024 imagined rollouts); to be confirmed with
  `mem_probe.sh` on that card. Resuming with other batch sizes only warns
  (`Trainer.load`), and `--wandb-run-id` appends to the original W&B run.
- BONES-SEED full set does not fit a 16–20 GB card (motion library ≈ 25 GB on GPU in
  float16 per MorphMimic); use the 7h / 40h subsets with `--library-dtype float16`.

## 2026-10-28 — W&B monitoring and checkpoints

- MorphMimic already logs every metric to TensorBoard and, with `--wandb`, to W&B.
  `geomimic.train.monitoring` adds, by wrapping the trainer (no fork): GeoMimic's
  settings and git commit in the run config; every checkpoint as a W&B model
  artifact (`<run>-<robot>-ckpt`, aliases `latest`, `it<N>`, `manual`); on-demand
  saves via a trigger file (`geomimic.scripts.ckpt`) or SIGUSR1, save-and-stop via
  `--stop` / SIGUSR2, acted on after the current iteration (outside the compiled
  regions); resume from `wandb:<entity>/<project>/<artifact>:<alias>`.
- Entity `aldaysg-unam`, project `geomimic` (the account's default entity,
  Pumanoids, does not let this key create projects). The W&B host is the account's
  (forge.coreweave.com).
- Tested end to end on LAFAN1: scheduled save at it 30, on-demand save at it 46,
  save-and-stop at it 60, then resume from `:latest` in a new run. Checkpoints are
  226 MB (world model, policy, critic, optimizers, normalizers, RNG); at the default
  `--ckpt-every 4000` a 40k-iteration run uploads ≈ 2.3 GB.

## 2026-10-28 — Env count for the 20 GB card

- Measured (LAFAN1, G1, r_geo V3 on, through the policy phase), peak `nvidia-smi`
  GPU memory and peak host RSS of the training process tree:

  | envs | imag batch | wm batch | GPU peak | RAM peak | result |
  |---|---|---|---|---|---|
  | 4096 | 4096 | 2048 | 20.0 GB | 6.1 GB | OOM when the policy phase starts |
  | 2048 | 2048 | 2048 | 17.0 GB | 6.9 GB | runs, 1.43 it/s |

- The spike is the 32-step BPTT through the 3×2048 world model over the imagination
  batch, not the simulator: the world-model-only warm-up uses 7.45 GB at 4096 envs
  and 4.36 GB at 2048. Each 2048 envs adds ≈ 3 GB, so 3072 envs would sit at
  ≈ 18.5 GB; 2048 keeps a 3 GB margin. Chosen: 2048 / 2048 / 2048.
- Consequence: half SuperMimic's batch of 4096 rollouts; the P0.1 return target
  (0.82 in ~1.2 h on an H100) is not directly comparable on this card.

## 2026-10-28 — LAFAN1 data and first end-to-end runs

- **Data.** BONES-SEED is gated on Hugging Face (login + license acceptance), so the
  first dataset is Unitree's ungated LAFAN1 G1 retarget set
  (`lvhaidong/LAFAN1_Retargeting_Dataset`, 40 clips). `geomimic.data.lafan1` converts
  it through MorphMimic's own pipeline (resample 30→50 Hz, MuJoCo FK, finite-difference
  velocities, same npz keys) to `~/datasets/lafan1_g1_npz50`: 40 clips, 2.45 h, as
  SuperMimic reports. All 40 kept; MorphMimic's feasibility filter flags
  fallAndGetUp1_subject4 (ground penetration) and walk3_subject3 (elevated support).
- **Smoke runs** (RTX 4000 Ada, 512 envs, 100 iterations, `--wm-only-iters 20`):
  everything runs compiled; no non-finite values; `geo/d_act_norm` ≈ 10–12 with an
  untrained policy (max ≈ 150–225). Cost of r_geo V3 in the actor-critic phase:
  0.091 → 0.128 s/it (+41%), whole iteration 3.71 → 3.26 it/s (−12%). At the paper's
  batch 4096 the MLPs dominate more, so the share should drop; measure there.
- **Slow cuSOLVER `cholesky_solve`.** The first integrated run was 11× slower in the
  actor-critic phase (1.02 s/it). Cause: batched `torch.cholesky_solve` under cuSOLVER
  (696 ms vs 49 ms MAGMA for V3 at B=16384). Fixed by Cholesky + triangular solves
  everywhere, and by computing V3 as τᵀM⁻¹τ − uᵀA⁻¹u without forming M̄_c⁻¹ (29 ms,
  equal to the projector form, tested).

## 2026-10-28 — r_geo wired into MorphMimic

- **Hook, not fork.** `install_geo_reward` wraps `trainer.wm.reward` (called by
  `imagination._transition` on the predicted next state) before the trainer compiles;
  `install_geo_logging` wraps `Trainer._snapshot`. MorphMimic stays an unmodified
  pinned dependency. Cost: only `geomimic.scripts.train` (single robot, single GPU)
  installs the hooks; MorphMimic's torchrunx launcher would need a hook to do the same.
- **Geometry from the simulated entity.** `Entity(cfg).spec.compile()`, not the bare
  MJCF: mjlab adds actuator armature there (G1 MJCF has none). Gains, limits and
  action scales per joint by regex over the entity config (actuator order differs
  from joint order; X2 uses software PD with gain-1 motors). Defaults from the entity
  keyframe. PD torque matches MuJoCo's `actuator_force` on G1 to 1e-8.
- **Base at the identity.** The WM state is canonical joints + 14 body poses, not
  qpos. D_act with zero base torque is invariant to the base pose (tested, V2 and
  V3), so qpos is built with an identity base; no base reconstruction needed.
- **Torque at the predicted next state** with the step's action, matching where
  MorphMimic evaluates its reward. Ignores actuator delay and the encoder-bias /
  CoM-offset context entries (listed in `bodies/robots.py`).
- **Contact labels for V3** from a threshold labeller on the reference (sole height
  < 3 cm and foot speed < 0.3 m/s, sole height from the foot geoms' AABBs at the
  default pose); placeholder for the Phase 4 HMM labeller.
- **Scale.** r_geo = −w·dt·s·D_act/(m g²), dt like every MorphMimic term. Near the
  default G1 pose with N(0, 1) actions D_act/(m g²) ≈ 30, so w = 0.05 gives ≈ −0.03
  per step against a tracking maximum of 0.1. Calibrate w from `geo/d_act_norm` of a
  weight-0 run before sweeping.
- **cuSOLVER.** torch 2.11's default batched solver (MAGMA) asserts under CUDA-graph
  replay; the entry point selects cuSOLVER. Compiled + graphed r_geo matches eager.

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
  2.11 (cu128). The geometry layer was first developed on torch 2.14 / mujoco 3.17;
  all tests pass on the pinned versions too.
- This machine has `gcc-12` but no `cc`; Triton (used by torch for some CUDA
  backward kernels and by `torch.compile`) needs `CC=gcc-12`.
