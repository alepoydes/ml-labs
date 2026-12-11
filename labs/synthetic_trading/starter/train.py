import numpy as np


def train(data_dir, output_dir, config, seed, *, device, inputs, stage, report):
    # Demonstrate a complete artifact even for a strategy with no fitted parameters.
    np.savez_compressed(output_dir / "model.npz", signal=np.zeros(6))
