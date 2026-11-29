# 🚀 Rocket-Land — Teaching a Rocket to Land Itself

<p align="center">
  <img src="blender/combined_final.png" alt="Rocket landing scene" width="720"/>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/MuJoCo-4.0-2E7D32?style=for-the-badge" alt="MuJoCo"/>
  <img src="https://img.shields.io/badge/Stable--Baselines3-SAC-1E88E5?style=for-the-badge" alt="SB3"/>
  <img src="https://img.shields.io/badge/Gymnasium-1.4-0C7B93?style=for-the-badge" alt="Gymnasium"/>
  <img src="https://img.shields.io/badge/Blender-5.x-F5792A?style=for-the-badge&logo=blender&logoColor=white" alt="Blender"/>
</p>

> A guidance-and-control stack that lands a gimballed rocket on a pad in a 6-DOF physics simulation, built step by step toward flying a real one.

---

## 🎯 Goal

| Phase | Target | Status |
|---|---|---|
| 1 | Perfect the landing policy in simulation | 2D done (99.2%); 3D at 99.3% held-out (RTK, wind ≤ 4 m/s) |
| 2 | Fly a small real rocket | Not started |
| 3 | Fly a 10-foot rocket | Not started |

Full status and history: [`docs/ROADMAP.md`](docs/ROADMAP.md).

---

## ✨ Where it stands: V29

V29 flies a gimballed rocket in a MuJoCo 6-DOF simulation (`src/sim3d/`) with **classical guidance** (`src/sim3d/guidance.py`). It uses only the 16 sensor values a real vehicle would have and never sees the true mass, wind or simulator state. It includes a gimbal-aware wind disturbance observer, a position integral, and a touchdown hold whose release radius matches the position sensor (0.2 m GPS-grade, 0.4 m RTK).

A learned SAC residual on top of the guidance (`src/train_v29_residual.py`) was trained twice and regressed both times (93.5% → 75% and → 77%), so the shipped controller has no learned weights.

The simulation includes wind and gusts, randomized mass / inertia / thrust, engine and gimbal lag, misalignment, fuel burn, a 30% throttle floor, pad tilt, air density variation, 2-step sensor delay, sensor noise and per-flight bias, and position-fix dropouts.

| Held-out seeds 90000–90999, every factor on | Flown | Precise landings |
|---|---|---|
| GPS-grade sensing, no wind limit | 1000 | 90.2% |
| GPS-grade sensing, wind ≤ 4 m/s (windier flights scrubbed) | 754 | 98.9% |
| **RTK sensing, wind ≤ 4 m/s** | 754 | **99.3%** (95% CI 98.5–99.7%) |

With RTK and the wind limit, every landing rule passes on its own in at least 99.7% of flights (touchdown speed and fuel 100%). Remaining failures are rollovers after touching down leaning into 3.5–4 m/s wind. Details and per-rule results: [`docs/ROADMAP.md`](docs/ROADMAP.md).

V28, a from-scratch SAC policy in the same 3D world, learned to hover instead of land and was abandoned. That is why V29 keeps classical guidance in charge.

---

## 🚀 Quick start (Windows, NVIDIA GPU)

```powershell
scripts\setup_v29.bat          # creates .venv, installs CUDA PyTorch, MuJoCo 4.0.1,
                               # Gymnasium 1.4.0, SB3 2.9.2, then runs the tests
scripts\audit_v29.bat          # held-out audit, 1000 eps: GPS-grade, GPS + 4 m/s wind
                               # limit, RTK + 4 m/s wind limit
```

Or on Colab: [`notebooks/v29_colab.ipynb`](notebooks/v29_colab.ipynb) (setup → classical audit; its residual-training cells are kept for reference).

Run the tests and a single evaluation by hand:

```powershell
python -m unittest discover -s tests -v
python src/evaluate_v29.py --episodes 200 --difficulty 1 --delay 2 --noise --out logs/v29_full.csv
python src/evaluate_v29.py --episodes 1000 --seed 90000 --difficulty 1 --delay 2 --noise --dropout 0.005 --wind-limit 4 --nav rtk
```

More on the V29 interfaces and how to read results: [`docs/V29.md`](docs/V29.md).

### Seed rules

Seeds are split so no result is tuned on the episodes it is judged by:

| Use | Seeds |
|---|---|
| Development | 30000+ |
| Checkpoint selection | 50000–50199 |
| Held-out audit | 90000–90999 |
| Training | 1,000,000+ |

---

## 📁 Repository layout

```
Rocket-Land/
├── src/
│   ├── sim3d/              # V28/V29 MuJoCo env, mission rules, guidance, residual wrapper
│   ├── train_v29_residual.py
│   ├── evaluate_v29.py
│   └── ...                 # 2D LunarLander training / evaluation history (V1–V27)
├── tests/test_v29.py       # V29 unit tests
├── scripts/                # Windows setup / train / audit for V29
├── notebooks/              # Colab notebooks (V27, V28, V29)
├── docs/                   # ROADMAP, V29 notes, results, parameter-gap PDF, design specs
├── models/                 # run manifests (JSON); checkpoints are local only, not in git
├── simulator/              # 2D live Blender viewer (HTTP backend + recorder)
├── blender/                # scenes, previews, rendered episode video
├── research/               # reference papers
└── presentation/
```

Model checkpoints (`models/*.zip`, `*.pkl`) are ignored by git. Training writes them locally or to Google Drive, and each run's `*_manifest.json` (SHA-256, settings, scores) is the record kept in the repo.

---

## 📜 History: Phase 1 in 2D

Before 3D, the project worked through Gymnasium's `LunarLander-v3`: a PPO curriculum (V1–V17) with randomized spawns, gravity, wind, pad position and thrust, then SAC with a tuned reward recipe (V19–V25), ending with **V27** (8-frame stack, [512, 512] network, 8M steps on Colab) at **99.2% precise landings**. The 2D policy can be replayed live in Blender; see [`simulator/README.md`](simulator/README.md).

---

<p align="center">
  <sub>Built with 🤍 and a lot of crashed rockets.</sub>
</p>
