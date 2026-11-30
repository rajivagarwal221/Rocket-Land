# V29 simulation audit follow-up

## 1. Existing matched RTK audit

On seeds 90000–90999, both controllers flew 754 scenarios and scrubbed 246.
Classical guidance recorded 750 precise landings and 1 crash. The standalone
imitation network recorded 696 precise landings and 21 crashes.

| Metric | Classical | Standalone network |
| --- | ---: | ---: |
| Precise per flown scenario | 99.47% | 92.31% |
| Precise per scheduled scenario | 75.0% | 69.6% |
| Scrubbed per scheduled scenario | 24.6% | 24.6% |

The network lost 54 precise outcomes on net. Among the 754 flown scenarios it
could have rescued 0–4 classical failures and regressed on 54–58 classical
successes. These are bounds from the marginal counts. The exact transitions and
paired confidence interval require these two original CSVs:

- `logs/classical_heldout_wind4_rtk.csv`
- `logs/nn_heldout_wind4_rtk.csv`

Run `python scripts/compare_v29_audits.py CLASSICAL.csv LEARNED.csv` once the
original exports from the audit machine are available.

## 2. Frozen confirmation protocol

Use revision `613316ea38347ff8686dc08c1169bbd2c726dca4` and record the simulator
and package versions. Reserve seeds 190000–199999 for this audit. Difficulty 1,
simulated RTK, sensor delay 2 steps, jitter 1 step, noise enabled and dropout
probability 0.005 are fixed for both arms. Run once with a 4 m/s cutoff and once
with no cutoff, using the same seeds. Record the counts and the scoring
configuration in the evaluator's CSV and JSON exports.

After checking out the pinned revision in the evaluation runtime:

```bash
python -u src/evaluate_v29.py --episodes 10000 --seed 190000 --difficulty 1 --delay 2 --jitter 1 --noise --dropout 0.005 --nav rtk --wind-limit 4 --out logs/confirm_rtk_wind4.csv
python -u src/evaluate_v29.py --episodes 10000 --seed 190000 --difficulty 1 --delay 2 --jitter 1 --noise --dropout 0.005 --nav rtk --out logs/confirm_rtk_unrestricted.csv
```

Report precision per flown and per scheduled scenario, the scrub fraction,
outcome counts, and the Wilson interval on flown precision. Apply the stated
99% criterion to the interval's lower bound. This protocol is for simulation
results only.

## 3. Standalone gantry pilot

Each SAC variant trained for 2,000 steps with training seeds 42, 43, and 44.
Each policy was evaluated on the same 200 scenario seeds (90000–90199).
The classical comparator used proportional, velocity, and integral feedback.

| Training seed | Classical docked | Hybrid docked | Standalone docked |
| --- | ---: | ---: | ---: |
| 42 | 200 | 200 | 0 |
| 43 | 200 | 200 | 0 |
| 44 | 200 | 200 | 0 |

The hybrid rescued no additional scenarios. The classical controller already
succeeded on every case in this pilot, so this test cannot establish whether
learning improves docking success on a harder distribution.
