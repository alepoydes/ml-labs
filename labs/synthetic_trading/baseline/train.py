import numpy as np
from lib.features import feature

from coursekit.labs.synthetic_trading import WARMUP, load_prices


def train(data_dir, output_dir, config, seed, *, device, inputs, stage, report):
    window = config["window"]
    if type(window) is not int or not 1 <= window <= WARMUP:
        raise ValueError(f"window must be an integer from 1 to {WARMUP}")
    prices = load_prices(data_dir, "train")
    gram, rhs = np.zeros((7, 7)), np.zeros((7, 6))
    for episode in prices:
        log_prices = np.log(episode)
        x = feature(
            log_prices[WARMUP:-1], log_prices[WARMUP - window : -1 - window], window
        )
        design = np.column_stack((x, np.ones(len(x))))
        y = log_prices[WARMUP + 1 :] - log_prices[WARMUP:-1]
        gram += design.T @ design
        rhs += design.T @ y
    coef = np.linalg.lstsq(gram, rhs, rcond=None)[0]
    np.savez_compressed(output_dir / "model.npz", weight=coef[:-1], bias=coef[-1])
