"""Run a policy trained by experiments/gpu/ppo.py in the CPU env, with numpy only.

The network is SB3's MlpPolicy layout (64-64 tanh, linear mean). Deterministic action = the
mean, clipped to [-1, 1] like SB3's predict(deterministic=True). The CPU env clips again.
Weights are stored as .npz: pi_w0, pi_b0, ..., log_std (save() / load()).
"""

import numpy as np


def save(path, params):
    arrays = {"log_std": np.asarray(params["log_std"])}
    for name in ("pi", "vf"):
        for i, layer in enumerate(params[name]):
            arrays[f"{name}_w{i}"] = np.asarray(layer["w"])
            arrays[f"{name}_b{i}"] = np.asarray(layer["b"])
    np.savez(path, **arrays)


class NumpyPolicy:
    """Has SB3's predict(obs, deterministic=True) signature, for experiments.train_reach.evaluate."""

    def __init__(self, path):
        arrays = np.load(path)
        self.layers = []
        i = 0
        while f"pi_w{i}" in arrays:
            self.layers.append((arrays[f"pi_w{i}"].astype(np.float64), arrays[f"pi_b{i}"].astype(np.float64)))
            i += 1

    def mean(self, obs):
        x = np.asarray(obs, dtype=np.float64)
        for w, b in self.layers[:-1]:
            x = np.tanh(x @ w + b)
        w, b = self.layers[-1]
        return x @ w + b

    def predict(self, obs, deterministic=True):
        if not deterministic:
            raise ValueError("only deterministic evaluation is supported")
        return np.clip(self.mean(obs), -1.0, 1.0), None
