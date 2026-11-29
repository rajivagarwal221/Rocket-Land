"""Neural-network landing policy for the V29 mission (trained by imitation).

The network sees only what a flight computer has: the 16-value observation,
a short history of it, slow moving averages of the navigation entries (they
stand in for the integrators inside the classical guidance), mission time and
which position sensor is fitted. No simulator truth.
"""
import math

import numpy as np
import torch
from torch import nn

OBS = 16
FRAMES = 4                       # current observation plus the 3 before it
EMA_TAUS = (0.5, 2.0, 8.0)       # s, moving averages of position and velocity
NAV_DIMS = slice(0, 6)
IN_DIM = OBS * FRAMES + 6 * len(EMA_TAUS) + 2
HIDDEN = (512, 512, 256)         # ~438k weights; checkpoints store their own sizes
MISSION_TIME = 20.0              # s, used to scale the clock input


class Features:
    """Builds the network input step by step from raw observations."""

    def __init__(self, nav='gps', dt=0.02):
        if nav not in ('gps', 'rtk'):
            raise ValueError("nav must be 'gps' or 'rtk'")
        self.rtk = 1.0 if nav == 'rtk' else 0.0
        self.alpha = np.array([1.0 - math.exp(-dt / t) for t in EMA_TAUS])[:, None]
        self.dt = dt
        self.reset()

    def reset(self):
        self.frames = None
        self.ema = None
        self.t = 0.0

    def __call__(self, obs):
        o = np.asarray(obs, dtype=np.float32)
        if o.shape != (OBS,) or not np.isfinite(o).all():
            raise ValueError('Expected 16 finite observation values')
        nav = o[NAV_DIMS].astype(np.float64)
        if self.frames is None:
            self.frames = [o.copy() for _ in range(FRAMES)]
            self.ema = np.repeat(nav[None], len(EMA_TAUS), axis=0)
        else:
            self.frames = self.frames[1:] + [o.copy()]
            self.ema += self.alpha * (nav[None] - self.ema)
            self.t += self.dt
        return np.concatenate([np.concatenate(self.frames[::-1]),
                               self.ema.ravel().astype(np.float32),
                               [self.t / MISSION_TIME, self.rtk]]).astype(np.float32)


class PolicyNet(nn.Module):
    def __init__(self, hidden=HIDDEN):
        super().__init__()
        self.hidden = tuple(int(h) for h in hidden)
        layers, width = [], IN_DIM
        for h in self.hidden:
            layers += [nn.Linear(width, h), nn.ReLU()]
            width = h
        layers += [nn.Linear(width, 4), nn.Tanh()]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def weight_count(net):
    return sum(p.numel() for p in net.parameters())


class NNController:
    """Drop-in for LandingController: reset(), __call__(obs) -> action."""

    phase = 'NN'

    def __init__(self, net, nav='gps', dt=0.02):
        self.net = net.eval()
        self.features = Features(nav, dt)

    @classmethod
    def load(cls, path, nav='gps', dt=0.02):
        state = torch.load(path, map_location='cpu', weights_only=True)
        net = PolicyNet(state.get('hidden', HIDDEN))
        net.load_state_dict(state['model'] if 'model' in state else state)
        return cls(net, nav, dt)

    def reset(self):
        self.features.reset()

    @torch.no_grad()
    def __call__(self, obs):
        x = torch.from_numpy(self.features(obs))[None]
        return self.net(x)[0].numpy().astype(np.float32)
