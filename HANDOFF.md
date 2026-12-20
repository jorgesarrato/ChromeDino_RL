# Handoff — Dino RL (increasing-velocity mode)

**Goal:** agent plays well as speed ramps INIT_SPEED=15 → MAX_SPEED=50, for both
coordinate obs and 1D-vision obs. Optional stereo (2-eye) depth experiment.

## Environment
- Python venv (torch CPU + pygame): `~/PersonalProjects/2Dstuff/pygame/bin/python`
- Run everything from `~/PersonalProjects/2Dstuff/ChromeDino_RL`
- Headless training/eval sets `SDL_VIDEODRIVER=dummy` automatically.
- CPU is fine — pygame sim is the bottleneck, not the net. Do NOT use Colab/GPU.

## Results so far (best greedy eval from INIT_SPEED, steps survived)
| Mode | Best eval | Checkpoint | Notes |
|------|-----------|-----------|-------|
| **vision + speed + clear-bonus (mono)** | **20,000 (eval cap)** | `checkpoints/best_vision.pth` | **DEGRADATION SOLVED (2026-07-07).** Re-enabled `+50` obstacle-clear reward (`dino_env.py:140`). Banked ep1200. 30-ep greedy eval (20k cap): median=20,000, mean=18,761, **28/30 clear the full 15→50 ramp to the cap**, only 2 early deaths (~sp29). Old prebonus best backed up at `best_vision_prebonus_2026-07-07.pth`. |
| vision + speed, flat reward (old) | 5,895 *peak* | — (superseded) | Added `speed_norm`, obs 201→202. Peak at ep700 but median only 973/30 — bimodal survive-or-die-early. Flat +1/step reward → flat value fn → noise-dominated argmax. Fixed by clear-bonus above. |
| coords (7 feats) | **5,385** | `checkpoints/best_coords.pth` | done, survives past speed 50. 50× baseline. Obs includes explicit `speed_norm`. |
| vision, speed-blind (old) | 2,299 | — (overwritten) | Prior best before speed feature. Proprio had NO speed → had to infer velocity from 2-frame parallax. Superseded. |
| stereo (2 eyes) | **868** | `checkpoints/best_stereo.pth` | trained 3000 eps 2026-07-06. **2nd eye did not help** — peaked mid-run (868), late evals collapsed to ~100 (overfit once ε floored). Parallax depth hypothesis: negative. Note: stereo proprio also lacks speed — re-run with speed_norm before concluding a 2nd eye is worthless. |

Baseline old model: ~109 steps.

**Vision resume (2026-07-06): FAILED, degraded the model.** 500 eps from `best_vision.pth`
with `--eps 0.1` — peaked at eval 336, never near 2,299. Continuing a converged DQN with
eps=0.1 is catastrophic. Worse: the resume's best-tracker reset to 0, so it **overwrote
`best_vision.pth` with the inferior model** (backed up as `best_vision_speedblind_2026-07-06.pth`,
but the true 2,299 weights are likely lost). Lesson: never resume a converged run to "top up".

**Speed-aware vision (2026-07-07): SUCCESS — 5,895, beats coords (5,385).** Adding one input
(`speed_norm`) took vision 2,299 → 5,895 (+156%). Confirms speed-blindness was the whole gap.
Best weights (ep 700) safe in `best_vision.pth` (a 5,895 *peak*, not a stable floor — see below).

### Late-epoch degradation — DIAGNOSED & partially fixed (2026-07-07)
**The "5,895 peak" was largely a measurement artifact + a real forgetting problem underneath.**

**Diagnosis (evidence, not guesses):**
1. **Phantom peak.** Training evaluated only **5** greedy episodes and picked "best" by **mean**.
   Survival is bimodal (hit the 10k cap, or die early), so the mean is dominated by lucky cap-hits.
   Re-evaluating the "5,895" ep700 model over **30** episodes: median=973, min=75, only **5/30**
   survived past 5000. The 5,895 was never a stable policy level.
2. **NOT Q-overestimation.** Mean max-Q is flat ~98 for the whole run (measured on a fixed
   2,295-state set, ep100→3000) — it never blows up. Double-DQN + soft target updates already work.
3. **Root cause = flat value function → noise-dominated argmax.** Reward is +1/step, γ=0.99, so
   optimal Q≈100 (the survival ceiling) for nearly every state. A survival transition's TD target is
   `1+0.99·98≈98≈Q` → ~zero learning signal on almost every step; only rare deaths carry gradient.
   The value function stays a flat plateau that can't discriminate actions: on the fixed state set the
   greedy argmax flip-flops its dominant action across checkpoints (ep2000 jumps in 92% of states,
   ep3000 *runs* in 84% of the *same* states; median action-gap ≈ 0.1). So the greedy policy drifts
   every gradient step → the bimodal survive-or-die-early distribution.
4. **Degradation = catastrophic forgetting across the speed curriculum.** Per-speed frozen-speed
   greedy survival (median of 10, speed held fixed):
   ```
   ckpt      sp15 sp20 sp25 sp30 sp35 sp40 sp45 sp50
   ep700      147 2000 2000 2000 2000 2000  147 2000   <- fails 2 bands
   ep1500     239 2000 2000 2000 2000 2000  173  134   <- fails 3
   ep3000     261  292  104  175 2000 2000  173  894   <- fails 6
   ```
   The policy progressively loses band coverage. **sp15 (=INIT_SPEED) is a universal blind spot** —
   every checkpoint dies ~150 there. Since eval STARTS at sp15, full-ramp survival is gated by
   squeaking past the weak low-speed start; that gate is the bimodality.

**What did NOT fix it (each a full 1400-ep run, `--patience 0`, isolated ckpt dir):**
- **ε-floor 0.02→0.1** (keep death transitions in replay): medians still oscillated 167–474. Helped
  mins a little; did not consolidate. → not just replay content.
- **γ 0.99→0.95** (sharpen imminent-death credit): still oscillated 85–489, mins still <100.
  → no single hyperparameter consolidates; the instability is robust.

**What IS fixed (shipped in train.py — mode-agnostic, pure wins):**
- Eval now selects **best by median over 15 episodes** (`--eval-episodes`, was mean over 5) — kills
  the phantom peak so "best" tracks real competence.
- **Patience early-stop** (`--patience`, default 8) — banks the max-band-coverage checkpoint and stops
  burning compute forgetting it. This makes degradation *not cost you the model*.
- **`--ckpt-dir`** — experiments write to an isolated dir so they can never clobber a good
  `best_<mode>.pth` (the recurring footgun; see the 2026-07-06 clobber note above).
- Exposed **`--eps-end`** and **`--gamma`** knobs.

**Deeper cure — CONFIRMED FIXED (2026-07-07): state-dependent reward.** Re-enabled the `+50`
obstacle-clear bonus (`dino_env.py:140`, with a corrected clear-detector: bonus fires when the
obstacle's right edge crosses behind the dino's left edge without collision — the old commented
heuristic fired while the obstacle was still *ahead*). One 2000-ep vision run (`--ckpt-dir
checkpoints/exp_clearbonus`, patience-stopped): the bimodal survive-or-die collapsed into a stable
full-ramp clear. 30-ep greedy eval: median=20,000 (cap), 28/30 reach sp50 and cap out, no high-speed
cliff. This validates the flat-value → noise-dominated-argmax diagnosis: giving the value function
per-obstacle structure lets it hold distinct per-speed behaviors. Promoted to `best_vision.pth`.
Note: per-*checkpoint* eval still oscillates (evals after ep1200 ranged 119–478) — the bonus doesn't
make every checkpoint great, but patience banks the peak, which is the point.

**Still open (lower priority now):** true ceiling unknown (eval capped at 20k). The 2 remaining early
deaths (~sp29) are the last failure mode — investigate if reliability past 20k matters. Untried:
**update less often** (learn every ~4 steps) and **per-speed early-stop**. The **sp15 blind spot** from
the flat-reward era may now be moot (eval starts survive fine) — re-check before chasing it.

## Obs modes (`DinoEnv(obs_mode=...)`)
- `coords` — 7 hand features, hidden=128
- `vision` — 33-ray RGB × 2 stacked frames + 4 proprio (incl. speed_norm) = 202, hidden=256
- `stereo` — 2 eyes (±12px vertical offset) + 4 proprio = 400, hidden=256

## Commands
- Train: `python -u train.py --no-render --episodes 3000 --obs <mode>`
  (best-by-median auto-saved to `checkpoints/best_<mode>.pth`; patience early-stop on by default)
  - New flags: `--eval-episodes 15` (per-eval sample), `--patience 8` (0=off),
    `--eps-end 0.02`, `--gamma 0.99`, `--ckpt-dir DIR` (**use a fresh dir for experiments so you
    never clobber a good `best_<mode>.pth`**).
- Eval: `python eval.py --load checkpoints/best_<mode>.pth --obs <mode>`
- Watch: `python play.py --obs <mode>` (loads best_<mode>.pth)

## Final goal & roadmap
**Goal: a vision-like model that clears the full speed ramp (15→50) seamlessly**,
i.e. vision closes the gap to coords (5,385) without hand-fed coordinate features.

**Root cause of the vision↔coords gap (diagnosed 2026-07-06):** the vision proprio
(`_proprio()`, dino_env.py:167) is only `[grounded, jump_progress, y_velocity]` — it
has **no game-speed signal**. Coords obs carries an explicit `speed_norm`
(dino_env.py:234). To time jumps across velocities the vision net must estimate speed
from 2-frame parallax alone — noisy, and exactly what a speed ramp punishes. Stereo
added an eye but NOT speed, so it didn't help (868).

Next steps for a future session (the goal is *hit*; these *refine* it):

1. **[DONE ✓] Add `speed_norm` to the vision proprio.** Result: 2,299 → 5,895, beats coords.
   The core hypothesis is proven. Everything below is refinement.

2. **[DONE ✓] Fix late-epoch degradation.** Solved via the `+50` obstacle-clear bonus (state-dependent
   reward → non-flat value fn). See the CONFIRMED FIXED block up top. best_vision.pth now median 20,000
   with 28/30 full-ramp clears.

3. **[DONE ✓] Instrument per-speed greedy eval.** Shipped in `eval.py` — `evaluate()` now prints an
   end-speed breakdown (bucket → n episodes, median steps) after every run. Confirmed NO high-speed
   cliff on best_vision.pth (28 episodes end at sp50, capped). Adapted to this env's 3-tuple
   `step()` API and greedy-via-eps=0 (the sketch here assumed gym's 4-tuple + `agent.act`).

4. **Only if per-speed eval shows a perception cliff:** raise ray resolution or stack 3 frames
   (more motion history = better implicit speed estimate), or reward-shape high-speed survival.
   Add capacity last, not first.

5. **Re-test stereo with speed_norm.** Stereo's 868 verdict was on the speed-BLIND obs; its
   proprio now also has speed (N_OBS 400). Whether a 2nd eye helps is not actually answered
   until stereo is retrained with the speed feature. Low priority — mono already beats coords.

## Gotchas (see memory)
- Sandboxed `ps` can't see background training procs (different PID namespace).
  Verify via `/proc/[0-9]*/cmdline` unsandboxed, not `ps`. Don't relaunch blindly.
- Cap threads when running >1 training: `OMP_NUM_THREADS=3 MKL_NUM_THREADS=3`.
- RTK hook rewrites bash commands; it mangles `case` statements — use `pgrep -af`.

## Notes
- `checkpoints/ppo_*` and `*_history.json` are from separate PPO work, not this DQN track.
- Logs archived: `logs/train_coords_2026-07-03.log`, `logs/train_vision_2026-07-03.log`.
