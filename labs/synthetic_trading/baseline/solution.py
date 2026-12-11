import numpy as np
from lib.features import feature


class Solution:
    def __init__(self, artifact_dir, config, seed, *, device):
        with np.load(artifact_dir / "model.npz", allow_pickle=False) as model:
            self.weight, self.bias = model["weight"], model["bias"]
        self.window = config["window"]

    def reset(self):
        self.history = None
        self.index = 0

    def predict_next(self, new_prices):
        if self.history is None:
            self.history = np.log(new_prices[:, -self.window - 1 :])
            self.index = self.window
        else:
            self.index = (self.index + 1) % (self.window + 1)
            self.history[:, self.index] = np.log(new_prices[:, -1])
        self.features = feature(
            self.history[:, self.index],
            self.history[:, self.index - self.window],
            self.window,
        )
        return self.features @ self.weight + self.bias

    def debug(self, index=0):
        return {"mean_log_return": self.features[index] / 1000}
