# Easy Money or Death by Overfitting

Train a model to trade six synthetic currencies from historical prices. In column
order they are **Compute, Attention, Will, Credit, Time, and Sleep**. All prices
are quoted in cash, displayed as **Patience** in the episode viewer. At each step your model produces
six signals, one per currency. The sign gives the direction of a trade and
the magnitude gives its priority. You can, for example, train the model to
predict next-step log returns and use those predictions as signals.

## Trading rules

An episode starts with one unit of cash and all six prices equal to one. The
first decision uses the initial prices and 400 subsequent quotes. The broker
executes each decision at the latest observed prices, then reveals the next
quote. There are 1,200 decisions, at quote indices 400 through 1599. Quote
1600 settles the account and closes any remaining position.

- If all signal magnitudes are at most `0.00050`, the target is cash. Otherwise
  the broker chooses the currency with the largest magnitude. Ties go to the
  lowest index. A positive signal opens a long position. A negative signal
  opens a short position, whose value to the account falls as the price rises.
- The broker holds at most one position. On entry it puts the account's
  equity after fees into that position. Equity is cash plus the marked value
  of the signed holdings. Repeating the same currency and direction keeps the
  number of units unchanged.
- Each purchase and sale incurs a fee of **0.035%** of its nominal value.
  Switching currencies or reversing direction pays for both legs. Holding
  costs zero. Final and forced closures pay the usual fee.
- If the absolute marked value of the position exceeds 1.25 times positive
  equity, the broker closes it immediately. On the next decision it still
  supplies the observation and validates the signal, but keeps the account
  in cash. If equity becomes nonpositive, the episode ends at zero.

For example, opening a long position at price 1 from one unit of cash leaves
`1 / 1.00035` units of the currency. The difference pays the opening fee.
Selling those units at price 1 leaves `0.99965 / 1.00035` units of cash,
approximately 0.999300.

## Scoring

The same fixed broker and independent episodes apply to every submission in a
check. Each episode has a fresh account and starts from the submitted model
state. Let `R` be the arithmetic mean of the final cash balances. Include
bankrupt episodes as zero. The score is zero for `R <= 1` and
`100 * min(1, log(R) / log(8))` otherwise. A mean of 2 gives 33⅓ points,
a mean of 4 gives 66⅔, and a mean of 8 or more gives 100. Staying in cash
leaves `R = 1`. Forecast error and trading statistics can help diagnose a
strategy. Final cash determines the score.

A prediction with the wrong shape, an unsupported dtype or a nonfinite value
ends the check and awards zero points for the submission. The broker converts
each valid signal to float64 before comparing it with the trading threshold.
This preserves the value represented by the model's output dtype.

## Data

The prepared directory `data/synthetic_trading/` contains `train.npz` and
`validation.npz`. Each archive has one array named `prices`, of shape
`(episodes, 1601, 6)`. All axes are zero-based. The values are positive,
finite IEEE 64-bit floats, and `prices[:, 0, :]` is one. The two files hold
disjoint complete episodes. `dataset.json` records the revision and episode
counts. `prices.png` shows a public validation episode and
`pairwise-returns.png` shows examples of simultaneous log returns.

Use training episodes to fit a model and validation episodes to evaluate
that model and choose settings. A one-step target paired with the features at
index `t` is `log(prices[:, t+1] / prices[:, t])`. During evaluation your model
receives inputs in quote order.

```python
from pathlib import Path

import numpy as np
from coursekit.labs.synthetic_trading import load_prices

directory = Path("data/synthetic_trading")
prices = load_prices(directory, "train")
with np.load(directory / "train.npz", allow_pickle=False) as archive:
    assert np.array_equal(prices[0], archive["prices"][0])
first_history = prices[0, :401]
first_target = np.log(prices[0, 401] / prices[0, 400])
print(first_history.shape, first_target.shape)  # (401, 6) (6,)
```

## Implement a solution

Use [API 2](../../docs/api-v2.md) for training, saved parameters and device
selection. In `train.py`, implement
`train(data_dir, output_dir, config, seed, *, device, inputs, stage, report)`
and write the parameters required for inference to `output_dir`. The usual
`Solution(artifact_dir, config, seed, *, device)` constructor loads them.

| Method | Contract |
| --- | --- |
| `reset()` | Clear episode memory before the first prediction. |
| `predict_next(new_prices)` | Accept a NumPy float64 array. The first call gets `(B, 401, 6)`; every later call gets `(B, 1, 6)`. Return a finite real NumPy floating-point array `(B, 6)` with 16-, 32- or 64-bit elements. |

The instructor uses `B = 1` and starts a fresh instance per episode. If
you run synchronous local batches, keep state independently for each row.
A row that has ended holds its last visible price and its later signals are
ignored. Keep features or history you need in the instance. You may use a
recurrent network, a temporal convolution, linear regression, or another
model trained on the supplied data.

The default CPU assessment runs up to two independent episodes concurrently.
Each worker has 2 GiB of memory, up to 60 seconds to initialize, and 1 second
per `reset` or `predict_next` call. Initialization and calls share a 90-second
budget per episode. The whole submission has a 30-minute wall-clock limit.

The `starter` writes and reloads a constant-signal artifact and stays in cash.
The `baseline` learns a linear map from the most recent 20 log returns per
currency, averaged over time, to the next returns. Its NumPy fit uses the
standard API on a CPU. Use it as an example of training and streaming.

## Train, evaluate and submit

Run from the directory containing `pyproject.toml`, `uv.lock`, and the
numbered launchers. In the instructor checkout this is `public/`. In the
student repository it is the repository root.

```sh
./step_0_update_resources synthetic_trading
./step_1_new_solution synthetic_trading my-strategy --template baseline
./step_2_train work/synthetic_trading/my-strategy
./step_3_evaluate work/synthetic_trading/my-strategy
./step_4_pack work/synthetic_trading/my-strategy
./step_5_check_submission dist/synthetic_trading-my-strategy-<hash>.zip
```

On Windows use the corresponding `.\step_*.cmd` launchers. Replace
`<hash>` with the actual filename printed by packaging. If the instructor
provides the release archive directly, supply it as `--archive PATH` to
the resource-update command. The updater verifies it against the course
manifest. Evaluation produces aggregate JSON and per-episode JSON and CSV
under `runs/synthetic_trading/my-strategy/`. Submit the ZIP containing the
trained artifacts and learning code.

## Inspect a public episode

```sh
./view_lab synthetic_trading --solution work/synthetic_trading/my-strategy
```

Choose a validation episode and select **Load prices** to see its price
series. Select **Record episode** to run a trained strategy once. The arrows
beside **Play recording** step through every frame. **Previous trade** and
**Next trade** jump between trades executed by the broker. A switch or reversal
has one frame with both trades and their individual fees. Liquidation and final
settlement appear on the equity plot. At each frame you can inspect prices,
signals, position, equity and fees paid. Seeking uses the recorded run.
The caption above the plot identifies the displayed episode, strategy and
model version. It stays with the recording when you select another solution
or a new run fails.

Open **Model diagnostics** to inspect fields exported by the optional
`debug(index=0)` method on your solution. The viewer calls it after each
prediction and captures the fields for that decision. Return short text,
finite scalars, or small numeric vectors or matrices. Keep the payload within
16 KiB per decision and keep the method free of changes to model state. A text
field named `comment` also appears below the playback controls.

```python
def debug(self, index=0):
    return {
        "comment": "I'm running low on Sleep.",
        "mean_log_return": self.features[index] / 1000,
    }
```

In this example, `self.features` is the scaled input vector retained by the
linear baseline in `predict_next`. **Capture debug() on the next run** controls
collection in the viewer. Routine evaluation uses the signals returned by
`predict_next`.
