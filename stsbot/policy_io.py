"""Portable public-observation Policy.act adapters, including asymmetric PPO."""

from pathlib import Path

import numpy as np
from gymnasium import spaces


class PublicPPOPolicy:
    """Private data is unnecessary at inference: only the actor chooses actions."""

    def __init__(self, model):
        self.model = model
        self.asymmetric = isinstance(model.observation_space, spaces.Dict)
        self.observation_space = model.observation_space["obs"] if self.asymmetric else model.observation_space
        self.action_space = model.action_space

    def act(self, obs, mask):
        public = np.asarray(obs, dtype=np.float32)
        legal = np.asarray(mask)
        if public.shape != self.observation_space.shape or not np.isfinite(public).all():
            raise ValueError("Invalid public observation")
        if legal.dtype != np.bool_ or legal.shape != (self.action_space.n,) or not legal.any():
            raise ValueError("Expected a nonempty boolean action mask")
        inputs = dict(obs=public, priv=np.zeros(self.model.observation_space["priv"].shape, np.float32)) if self.asymmetric else public
        action, _ = self.model.predict(inputs, deterministic=True, action_masks=legal)
        action = int(action)
        if not legal[action]:
            raise RuntimeError("Loaded policy selected a masked action")
        return action


def load_policy(path):
    path = Path(path)
    if path.suffix == ".pt":
        from stsbot.dqn import DQNAgent
        return DQNAgent.load(path, device="cpu")
    if path.suffix == ".zip":
        from sb3_contrib import MaskablePPO
        return PublicPPOPolicy(MaskablePPO.load(path, device="cpu"))
    raise ValueError("Expected a .pt DQN or .zip PPO checkpoint")
