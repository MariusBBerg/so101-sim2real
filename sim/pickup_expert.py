"""Step 5c: the teacher's pieces shared by the CPU teacher (experiments/pickup/teacher_cpu.py) and the DAgger expert.

PolicyMLP: the 5b RL grasp policy (policies/gpu_pickup/run8_final.pkl) in numpy, moved from teacher_cpu (unchanged).
"""

import pickle

import numpy as np


class PolicyMLP:
    def __init__(self, path):
        params = pickle.load(open(path, "rb"))["params"]
        self.layers = [(np.asarray(l["w"], float), np.asarray(l["b"], float)) for l in params["pi"]]

    def __call__(self, obs):
        x = obs
        for w, b in self.layers[:-1]:
            x = np.tanh(x @ w + b)
        w, b = self.layers[-1]
        return np.clip(x @ w + b, -1, 1)
