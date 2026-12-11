import numpy as np


class Solution:
    def __init__(self, artifact_dir, config, seed, *, device):
        with np.load(artifact_dir / "model.npz", allow_pickle=False) as model:
            self.signal = model["signal"]

    def reset(self):
        pass

    def predict_next(self, new_prices):
        return np.broadcast_to(self.signal, (len(new_prices), 6))
