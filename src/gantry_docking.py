"""Simulation benchmark for a Cartesian gantry docking with a fixture."""

import argparse
import json
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
from stable_baselines3 import SAC


SCENE = """
<mujoco model="gantry">
  <option timestep="0.01" gravity="0 0 0"/>
  <worldbody>
    <body name="carriage">
      <joint name="x" type="slide" axis="1 0 0" damping="0.5"/>
      <joint name="y" type="slide" axis="0 1 0" damping="0.5"/>
      <joint name="z" type="slide" axis="0 0 1" damping="0.5"/>
      <geom type="box" size="0.06 0.06 0.06" mass="1"/>
    </body>
    <site name="fixture" pos="0 0 0" size="0.08"/>
  </worldbody>
  <actuator>
    <motor joint="x" ctrlrange="-1 1"/>
    <motor joint="y" ctrlrange="-1 1"/>
    <motor joint="z" ctrlrange="-1 1"/>
  </actuator>
</mujoco>
"""


class GantryDocking(gym.Env):
    """Three rail axes. The policy commands only a fraction of motor authority."""

    def __init__(self, controller="hybrid"):
        super().__init__()
        self.controller = controller
        self.model = mujoco.MjModel.from_xml_string(SCENE)
        self.data = mujoco.MjData(self.model)
        self.action_space = gym.spaces.Box(-1, 1, (3,), np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (9,), np.float32)

    def _observation(self):
        return np.concatenate((self.data.qpos, self.data.qvel, self.integral)).astype(np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = self.np_random.uniform(-0.65, 0.65, 3)
        self.load = self.np_random.uniform(-0.18, 0.18, 3)
        self.steps = self.dwell = 0
        self.integral = np.zeros(3)
        mujoco.mj_forward(self.model, self.data)
        return self._observation(), {}

    def step(self, correction):
        position, velocity = self.data.qpos, self.data.qvel
        self.integral = np.clip(self.integral + 0.05 * position, -0.3, 0.3)
        base = np.clip(-3.0 * position - 2.0 * velocity - 1.2 * self.integral, -1, 1)
        if self.controller == "standalone":
            self.data.ctrl[:] = np.clip(correction, -1, 1)
        else:
            self.data.ctrl[:] = np.clip(base + 0.25 * np.clip(correction, -1, 1), -1, 1)
        self.data.qfrc_applied[:] = self.load
        mujoco.mj_step(self.model, self.data, nstep=5)
        self.steps += 1
        distance = float(np.linalg.norm(position))
        speed = float(np.linalg.norm(velocity))
        self.dwell = self.dwell + 1 if distance <= 0.035 and speed <= 0.04 else 0
        docked = self.dwell >= 8
        timed_out = self.steps >= 160 and not docked
        reward = -distance - 0.1 * speed + (5.0 if docked else 0.0)
        return self._observation(), reward, docked, timed_out, {"distance": distance}


def evaluate(env, policy, episodes, seed_start=90_000):
    successes = []
    errors = []
    for seed in range(seed_start, seed_start + episodes):
        obs, _ = env.reset(seed=seed)
        while True:
            obs, _, docked, timed_out, info = env.step(policy(obs))
            if docked or timed_out:
                successes.append(docked)
                errors.append(info["distance"])
                break
    return {
        "episodes": episodes,
        "docked": sum(successes),
        "timeouts": episodes - sum(successes),
        "median_final_error": float(np.median(errors)),
        "docked_by_seed": successes,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=0, help="Train for this many additional steps")
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--model", type=Path, default=Path("gantry_docking_sac.zip"))
    parser.add_argument("--controller", choices=("standalone", "hybrid"), default="hybrid")
    parser.add_argument("--train-seed", type=int, default=42)
    args = parser.parse_args()
    if args.steps < 0 or args.episodes < 1:
        parser.error("steps must be nonnegative and episodes must be positive")
    env = GantryDocking(args.controller)
    if args.controller == "standalone" and args.model == Path("gantry_docking_sac.zip"):
        args.model = Path("gantry_standalone_sac.zip")
    model = SAC.load(args.model, env=env, device="cpu") if args.model.is_file() else None
    if args.steps:
        if model is None:
            model = SAC("MlpPolicy", env, seed=args.train_seed, device="cpu",
                        policy_kwargs={"net_arch": [64, 64]}, verbose=1)
        model.learn(args.steps, reset_num_timesteps=False)
        args.model.parent.mkdir(parents=True, exist_ok=True)
        model.save(args.model)
    baseline = GantryDocking()
    classical = evaluate(baseline, lambda _: np.zeros(3), args.episodes)
    results = {"classical": classical}
    if model is not None:
        learned = evaluate(
            env, lambda obs: model.predict(obs, deterministic=True)[0], args.episodes
        )
        paired = list(zip(classical["docked_by_seed"], learned["docked_by_seed"]))
        learned["rescues"] = sum(not a and b for a, b in paired)
        learned["regressions"] = sum(a and not b for a, b in paired)
        results[args.controller] = learned
    for result in results.values():
        del result["docked_by_seed"]
    print(json.dumps(results, indent=2))
    baseline.close()
    env.close()


if __name__ == "__main__":
    main()
