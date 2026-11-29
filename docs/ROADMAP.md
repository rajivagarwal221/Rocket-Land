# Rocket-Land — Status and Roadmap

Updated 2026-11-29. Numbers are seeded audits; "held-out" = seeds 90000–90999, never used for tuning.

## Phases
1. **Perfect the policy in simulation** — 2D done; 3D at 99.3% under operating limits (below).
2. Small real rocket.
3. 10-foot rocket.

---

## ✅ Executed

### Phase 1 — 2D (LunarLander)
| Version | What | Result (1000 eps, shield off) |
|---|---|---|
| V20–V23 | SAC + reward recipe, noise curriculum | V23: 96.9% |
| V24, V25 | Fuel penalty / glideslope reward changes | Regressed (79.9%, 91.5%) — reward changes hurt |
| **V27** | Colab: 8-frame stack, [512,512], 8M steps | **99.2% precise — Phase-1 champion** |

### Phase 2 — 3D (MuJoCo, `src/sim3d/`)
| Step | What | Result |
|---|---|---|
| V28 | 6-DOF env, gimballed engine, from-scratch SAC | 0% — learned to hover (reward loopholes); fixed, abandoned |
| V29 baseline | Strict mission rules + observation-only classical guidance | Clean 100%, full envelope 80.5% (200 eps) |
| Wave 1 physics | Fuel burn (mass/inertia), 30% throttle floor, pad tilt ±3°, site air density ±10% | `6f5f15b`; full envelope 78.5% |
| Wind guidance | Gimbal-aware disturbance observer + feedforward, position integral, gust-lull touchdown hold, 8° final-drop lean cap | Held-out 91.7% (old 82.0%) |
| Wave 2 (part) | Position-fix dropouts (20–200 ms bursts) | No measurable cost; robust at 4× rate |
| Residual RL run 1 | SAC correction on top of guidance, gamma 0.99, random-start actor | Regressed 93.5% → 75% (selection seeds, 2M steps) |
| Residual RL run 2 (`d4d0677`) | gamma 0.999, zero-start actor, LR 1e-4, on the RTX 3050 | Regressed 93.5% → 77%. Learned caution (more off-pad and timeouts). **Residual RL dropped**; no checkpoint ever beat classical |
| Wind limit (`37a1f30`) | `evaluate_v29.py --wind-limit`: pre-flight GO/NO-GO, flights above the limit are scrubbed | 4 m/s: 98.5% of flown (754 of 1000 fly) |
| Touchdown release (`ad44bce`) | Release the touchdown hold within 0.2 m (was 0.4 m) | Held-out, wind ≤ 4: 98.9% |
| RTK sensing (`2e09ae4`) | `--nav rtk`: 0.02 m position noise/offset (GPS-grade 0.10 m). Release radius follows sensor: GPS 0.2 m, RTK 0.4 m | **Held-out, wind ≤ 4: 99.3%** (749/754) |
| Simulator fix (`ea2956b`) | Reset baked the previous episode's pad tilt into the collision bounds, so outcomes depended on episode order | Fixed + test. Held-out numbers unchanged |
| Tried, rejected | Touchdown flare (straighten up below 0.2–0.4 m); engine-on hold after contact | Flare: 99.70% / 98.63% vs 99.76% (dev). Hold: never settles |
| Wave 2–3 physics | Every remaining code-only item of the parameter-gap list: air density vs altitude, ground effect (≤8% thrust loss), ground friction 0.5–1.2, CoM rise with burn (≤3 cm), thrust-line drift, sensor delay 2 ± 1 steps, 10% fuel reserve (`LOW_FUEL`), abort zone 40° / 8 m (`ABORT`, set from the envelope of successful flights) | Classical, held-out, wind ≤ 4: **RTK 99.47%** (750/754), GPS 98.54% |
| Neural network (imitation / DAgger) | `src/train_v29_imitation.py`: an MLP (512-512-256, 438,532 weights) learns to fly alone from the classical teacher on every code-only parameter; `scripts\train_v29_nn.bat` on the RTX 3050 | Local check (88k weights, 8 × 200 flights): selection 10% → 95.9%. Full run pending |

### Current held-out results (1000 seeds, every simulated factor on)
| Configuration | Flown | Precise | Wilson 95% |
|---|---|---|---|
| GPS-grade, no wind limit | 1000 | 90.2% | 88.2–91.9% |
| GPS-grade, wind ≤ 4 m/s | 754 | 98.9% | 97.9–99.5% |
| **RTK, wind ≤ 4 m/s** | 754 | **99.3%** | 98.5–99.7% |

Each landing rule on its own (RTK, wind ≤ 4 m/s, 754 flights):

| Rule | Pass |
|---|---|
| Touchdown speed ≤ 1.0 m/s | 100% (worst 0.86 m/s) |
| Tilt at touchdown ≤ 10° | 99.73% |
| Within 0.5 m of pad centre | 99.73% (median 0.15 m) |
| Landed before 20 s | 99.87% |
| Settled on 3 legs | 99.73% |
| No crash / tip-over | 99.73% |
| Fuel left at end | 100% (lowest 0.06 kg) |
| **All rules (precise)** | **99.34%** |

Reproduced exactly on the RTX 3050 desktop (`scripts\audit_v29.bat`).

What limits it now: with GPS-grade sensing, the per-flight position offset (removing it gives 99.81% on dev seeds). With RTK, post-touchdown rollovers: the vehicle lands leaning 4–5° into 3.5–4 m/s wind, the engine cuts and it pivots over a leg past the 10° rule. 8 of 11 remaining dev failures are above 3.5 m/s.

---

## ⏭️ Next

1. **Train the neural network** on the RTX (`scripts\train_v29_nn.bat fresh`, 40 rounds × 600 flights) and audit it (`scripts\audit_v29.bat`); ship it only if it matches the classical teacher held-out.
2. **Decide the operating envelope:** a 3.5 m/s wind limit (code-only test), and whether to buy RTK (paid hardware: module + base station).
3. **Wider leg stance** (vehicle design) to resist post-touchdown rollover.
4. **Bench-measure the real rocket** (thrust curve, motor lag, gimbal servo, IMU noise, sensor latency) and replace placeholders in `RocketParams` and `IMU_NOISE_STD`. Highest-value step before Phase 2 flight.
5. Phase 2: first small-rocket flights. (Camera/VIO observation stub, the last code-only item, waits for Phase-3 vision work.)

## Housekeeping
- Model checkpoints (`models/*.zip`, `*.pkl`) are not tracked; they live locally or on Drive. Old checkpoints remain in git history.
- Seed rules: develop on 30000+, select on 50000+, audit on 90000+, train on 1,000,000+.
