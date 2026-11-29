"""Train a neural-network landing policy for the V29 3D mission by imitation (DAgger).

Teacher: the classical guidance in sim3d/guidance.py. Student: an MLP
(sim3d/nn_policy.py, 512-512-256, ~438k weights) that sees only flight-computer inputs.

Why imitation and not RL from scratch: V28 (SAC from scratch) learned to hover,
and two SAC residual runs regressed from 93.5% to 75-77%. Copying a controller
that already lands ~99% under the operating limits is a far stronger signal.

DAgger loop, per iteration:
  1. Fly N training episodes. Iteration 0 is flown by the teacher; later ones
     by the student, with the teacher's action recorded at every step it sees
     (so the student learns to recover from its own mistakes).
  2. Add the (input, teacher action) pairs to the dataset (capped, random keep).
  3. Fit the student for a few epochs.
  4. Score the student on selection seeds 50000+ (wind <= 4 m/s, GPS and RTK)
     and keep the best checkpoint.

Every code-only simulated parameter is on: difficulty 1 (mass, inertia, thrust,
lag, misalignment + drift, CoM offset + shift, wind 0-6 m/s with gusts, air
density with altitude, ground effect, friction, pad tilt, fuel burn, throttle
floor), sensor delay 2 +/- 1 steps, noise and per-flight bias, nav dropouts.
Parameters that need the real rocket stay at their placeholder values.

Usage (resumes automatically; V29_FRESH=1 starts over):
    python src/train_v29_imitation.py
Environment: V29_ITERS (40), V29_EPISODES (600 per iteration), V29_WORKERS,
V29_SELECT (400 selection episodes), V29_CAP (2,000,000 samples), V29_SEED,
V29_HIDDEN ("512,512,256").

Local check (88k-weight net, 8 x 200 episodes): selection score 10% -> 95.9%.
Outputs: models/master_v29_nn_best.pt, models/master_v29_nn_state.pt,
logs/v29_nn_eval.jsonl.
"""
import json
import math
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))

from sim3d.nn_policy import HIDDEN, IN_DIM, PolicyNet, weight_count  # noqa: E402

ITERS = int(os.environ.get('V29_ITERS', 40))
EPISODES = int(os.environ.get('V29_EPISODES', 600))
WORKERS = int(os.environ.get('V29_WORKERS', max(1, (os.cpu_count() or 2) - 2)))
SELECT = int(os.environ.get('V29_SELECT', 400))
CAP = int(os.environ.get('V29_CAP', 2_000_000))
HIDDEN_SIZES = tuple(int(h) for h in os.environ.get('V29_HIDDEN', ','.join(map(str, HIDDEN))).split(','))
SEED = int(os.environ.get('V29_SEED', 2929))
FRESH = os.environ.get('V29_FRESH', '0') == '1'
EPOCHS, BATCH, LR = 4, 4096, 1e-3
TRAIN_SEED0, SELECT_SEED0 = 1_000_000, 50_000
WIND_LIMIT = 4.0
SENSORS = dict(delay=2, jitter=1, noise_scale=1.0, dropout=0.005)

OUT = Path(os.environ.get('V29_OUT', ROOT))
MODELS, LOGS = OUT / 'models', OUT / 'logs'
BEST, STATE, DATA = (MODELS / 'master_v29_nn_best.pt', MODELS / 'master_v29_nn_state.pt',
                     MODELS / 'master_v29_nn_data.npz')
EVAL_LOG = LOGS / 'v29_nn_eval.jsonl'


def _make(nav):
    from sim3d.guidance import LandingController
    from sim3d.mission import MissionEnv
    from sim3d.mission_wrappers import mission_sensors
    raw = MissionEnv(difficulty=1.0)
    env = mission_sensors(raw, nav=nav, **SENSORS)
    return raw, env, LandingController(raw.params, dt=raw.dt_ctrl, nav=nav)


def rollout_chunk(job):
    """Fly a list of (seed, nav) episodes. Returns inputs, teacher actions, outcomes."""
    seeds, state, beta, collect, wind_limit, hidden = job
    sys.path.insert(0, str(ROOT / 'src'))
    torch.set_num_threads(1)
    from sim3d.nn_policy import Features
    net = None
    if state is not None:
        net = PolicyNet(hidden)
        net.load_state_dict(state)
        net.eval()
    envs = {}
    X, Y, results = [], [], []
    for seed, nav in seeds:
        if nav not in envs:
            envs[nav] = _make(nav)
        raw, env, teacher = envs[nav]
        obs, meta = env.reset(seed=seed)
        if wind_limit is not None and meta['wind_speed'] > wind_limit:
            continue
        teacher.reset()
        feats = Features(nav, raw.dt_ctrl)
        rng = np.random.default_rng(seed)
        while True:
            x = feats(obs)
            target = teacher(obs)
            if net is None or rng.random() < beta:
                action = target
            else:
                with torch.no_grad():
                    action = net(torch.from_numpy(x)[None])[0].numpy()
            if collect:
                X.append(x)
                Y.append(target)
            obs, _, te, tr, info = env.step(action)
            if te or tr:
                break
        results.append((seed, nav, info['outcome']))
    for _, env, _ in envs.values():
        env.close()
    if collect and X:
        return np.asarray(X, np.float32), np.asarray(Y, np.float32), results
    return np.zeros((0, IN_DIM), np.float32), np.zeros((0, 4), np.float32), results


def run_parallel(pool, episodes, state, beta, collect, wind_limit):
    chunks = [episodes[i::WORKERS] for i in range(WORKERS)]
    parts = pool.map(rollout_chunk, [(c, state, beta, collect, wind_limit, HIDDEN_SIZES)
                                     for c in chunks if c])
    X = np.concatenate([p[0] for p in parts])
    Y = np.concatenate([p[1] for p in parts])
    results = [r for p in parts for r in p[2]]
    return X, Y, results


def precise_rate(results):
    by_nav = {}
    for _, nav, outcome in results:
        by_nav.setdefault(nav, []).append(outcome == 'PRECISE')
    rates = {nav: float(np.mean(v)) for nav, v in by_nav.items()}
    return rates, float(np.mean(list(rates.values())))


def select_episodes():
    return [(SELECT_SEED0 + i, 'rtk' if i % 2 else 'gps') for i in range(SELECT)]


def fit(net, X, Y, device, rng):
    net.train()
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    Xt, Yt = torch.from_numpy(X).to(device), torch.from_numpy(Y).to(device)
    # Throttle and the two gimbal axes matter most; roll is a damper.
    w = torch.tensor([2.0, 1.0, 1.0, 0.5], device=device)
    loss = torch.tensor(0.0)
    for _ in range(EPOCHS):
        order = torch.from_numpy(rng.permutation(len(X))).to(device)
        for i in range(0, len(X), BATCH):
            idx = order[i:i + BATCH]
            loss = (((net(Xt[idx]) - Yt[idx]) ** 2) * w).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    net.eval()
    return float(loss.detach())


def atomic_save(obj, path, saver):
    tmp = path.with_name(path.stem + '_tmp' + path.suffix)
    saver(obj, tmp)
    os.replace(tmp, path)


def log(entry):
    LOGS.mkdir(exist_ok=True)
    with EVAL_LOG.open('a', encoding='utf-8') as f:
        f.write(json.dumps(entry) + '\n')


def main():
    MODELS.mkdir(exist_ok=True)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    net = PolicyNet(HIDDEN_SIZES).to(device)
    print(f'[setup] device {device}, {weight_count(net):,} weights, {WORKERS} rollout workers, '
          f'{EPISODES} episodes/iteration, {ITERS} iterations')

    start, best, X, Y = 0, -1.0, np.zeros((0, IN_DIM), np.float32), np.zeros((0, 4), np.float32)
    if not FRESH and STATE.exists() and DATA.exists():
        st = torch.load(STATE, map_location=device, weights_only=False)
        net.load_state_dict(st['model'])
        start, best = st['iteration'] + 1, st['best']
        rng = np.random.default_rng(st['rng_seed'])
        with np.load(DATA) as d:      # closed again, or Windows blocks the next save
            X, Y = d['X'], d['Y']
        print(f'[resume] iteration {start}, best {best:.3f}, {len(X):,} samples')
    elif FRESH and EVAL_LOG.exists():
        EVAL_LOG.unlink()

    ctx = get_context('spawn')
    with ctx.Pool(WORKERS) as pool:
        if start == 0:
            t = time.time()
            _, _, res = run_parallel(pool, select_episodes(), None, 1.0, False, WIND_LIMIT)
            rates, score = precise_rate(res)
            print(f'[teacher] selection seeds, wind <= {WIND_LIMIT} m/s: {rates} ({time.time()-t:.0f}s)')
            log(dict(teacher=True, rates=rates, score=score, flights=len(res)))

        for it in range(start, ITERS):
            t = time.time()
            beta = 1.0 if it == 0 else 0.5 ** it
            seeds = [(TRAIN_SEED0 + it * EPISODES + j, 'rtk' if j % 2 else 'gps')
                     for j in range(EPISODES)]
            state = None if it == 0 else {k: v.cpu() for k, v in net.state_dict().items()}
            Xn, Yn, res = run_parallel(pool, seeds, state, beta, True, None)
            X, Y = np.concatenate([X, Xn]), np.concatenate([Y, Yn])
            if len(X) > CAP:
                keep = rng.choice(len(X), CAP, replace=False)
                X, Y = X[keep], Y[keep]
            loss = fit(net, X, Y, device, rng)
            cpu_state = {k: v.cpu() for k, v in net.state_dict().items()}
            _, _, sel = run_parallel(pool, select_episodes(), cpu_state, 0.0, False, WIND_LIMIT)
            rates, score = precise_rate(sel)
            train_rate = float(np.mean([o == 'PRECISE' for _, _, o in res]))
            improved = score > best
            if improved:
                best = score
                atomic_save({'model': cpu_state, 'hidden': HIDDEN_SIZES, 'iteration': it,
                             'score': score, 'rates': rates},
                            BEST, torch.save)
            # Data first: the state file is what marks an iteration as finished.
            atomic_save(None, DATA, lambda _, p: np.savez(p, X=X, Y=Y))
            atomic_save({'model': cpu_state, 'hidden': HIDDEN_SIZES, 'iteration': it, 'best': best,
                         'rng_seed': int(rng.integers(2**32))}, STATE, torch.save)
            log(dict(iteration=it, beta=beta, samples=len(X), loss=loss, train_precise=train_rate,
                     rates=rates, score=score, best=best))
            print(f'[iter {it:2d}] beta {beta:.3f} samples {len(X):,} loss {loss:.5f} '
                  f'train-flight precise {train_rate:.3f} | selection {rates} '
                  f'score {score:.3f}{"  <- new best" if improved else ""} ({time.time()-t:.0f}s)',
                  flush=True)
    print(f'[done] best selection score {best:.3f} -> {BEST}')


if __name__ == '__main__':
    main()
