# Easy Money or Death by Overfitting

Train a strategy that trades six synthetic currencies. At each decision your
model sees the prices observed so far and returns one signed signal per currency.
A supplied broker uses the strongest signal to buy, sell short, or hold cash.
Your goal is to maximize the **mean final cash balance on unseen episodes**.
You can use the next-step log return as a training target or train signals more
directly for the trading objective.

Build and train your own strategy, then compare it with the supplied baseline
on the validation episodes. The course supplies the historical data, broker,
evaluation and episode viewer. Submit one checked ZIP containing your training
code, streaming strategy, configuration and trained parameters.

## Trading rules

An **episode** is one sequence of 1,601 quotes. A quote lists the prices of
**Compute, Attention, Will, Credit, Time, and Sleep**, in that order. The unit
of price is **Patience**, the name for cash in the viewer. Each episode starts
with one unit of cash, no holdings and all six prices equal to one.

| Quote index | What happens |
| --- | --- |
| 0–400 | The model receives all 401 quotes together and makes its first decision. The broker executes it at quote 400. |
| 401–1599 | At each index the model receives one new quote. It makes a decision at those prices before the next quote is revealed. |
| 1600 | The broker values the account and closes any remaining position. The model makes no decision here. |

There are 1,200 decisions in a full episode. Only prices reach the model.
The broker handles position sizing, commissions and settlement.

- **Choosing a position.** If every signal has magnitude at most `0.00050`,
  the broker holds cash, closing any open position. Otherwise it chooses the
  largest absolute signal, breaking ties by the column order above. A positive
  signal selects a long position, which gains when the price rises. A negative
  one selects a short position, which gains when the price falls.
- **Holding or switching.** The broker holds at most one currency. On entry the
  position's nominal value equals the account equity after trading fees. Equity
  is cash plus the signed quantity held times its current price. When you
  sell short, the proceeds are credited to cash and the quantity held is
  negative. Repeating the same currency and direction keeps the existing
  quantity, even if the signal magnitude changes.
- **Fees.** Every purchase or sale costs **0.035%** of its nominal value.
  Switching currencies or reversing direction pays a fee on each leg. Holding
  costs zero. For example, going long at price 1 buys `1 / 1.00035` units with
  the initial cash. Closing again at price 1 leaves `0.99965 / 1.00035`, about
  0.999300 units of cash. This is how frequent trades can lose money even on a
  flat market.
- **Forced closure.** At each new quote, if the absolute value of the holding
  exceeds 1.25 times positive equity, the broker closes it and charges the
  usual fee. It requests and validates a signal at the next decision but keeps
  the account in cash for that decision. An episode whose equity reaches zero
  or less ends in bankruptcy with a final balance of zero.

## Scoring

Every strategy faces the same benchmark episodes in a given assessment. Let
`R` be the arithmetic mean of their final cash balances, counting bankruptcies
as zero. The score is zero for `R <= 1`. For `R > 1` it is
`100 * min(1, log(R) / log(8))`. The broker averages the balances **before**
applying the logarithm. A strategy that always holds cash scores zero. Mean
balances of 2, 4 and 8 give 33⅓, 66⅔ and 100 points respectively.

Public validation uses the same broker and scoring rule as assessment. The
instructor evaluates the submitted weights on separate, unseen episodes. One
invalid signal array during assessment ends the check with zero points for the
submission. The accepted shapes and types are specified below.

## Prepare a working copy

Install uv and open a terminal in the directory containing `pyproject.toml`,
`uv.lock` and the numbered `step_*` launchers. All paths below start there.
On Windows use the matching `.cmd` launchers, for example
`.\step_0_update_resources.cmd synthetic_trading`. See the [project setup](../../README.md#start-here).

```sh
./step_0_update_resources synthetic_trading
./step_1_new_solution synthetic_trading my-strategy --template baseline
```

The first command downloads and verifies the price data (about 158 MiB). A
successful run prints `Resources ready` and the path to `data/synthetic_trading/`.
If the download is unavailable, obtain `synthetic-trading-data.zip` from your
instructor. Put it in the project directory and run the following command
in place of the first command above.

```sh
./step_0_update_resources synthetic_trading --archive synthetic-trading-data.zip
```

Step 1 creates `work/synthetic_trading/my-strategy/`. Run it once per variant.
Use `--template starter` for a minimal example that stays in cash. Use the
baseline shown above to start from a fitted forecasting method.

## Data

`data/synthetic_trading/` contains two compressed NumPy archives with disjoint
complete episodes. Each has one array, `prices[episode, quote, currency]`, with
zero-based indices and finite, positive `float64` values.

| File | Shape | Use |
| --- | --- | --- |
| `train.npz` | `(2048, 1601, 6)` | Fit the strategy. |
| `validation.npz` | `(256, 1601, 6)` | Compare fitted strategies on whole episodes. |

`dataset.json` records the revision and split sizes. Open `prices.png` to see
one validation price history or `pairwise-returns.png` to see how simultaneous
log returns are distributed. Both files are in the same data directory.

To inspect the first training decision, start `uv run --locked python` in the
project directory. Here the training target is the **next** six log returns.
The last price in the model input is quote 400. Quote 401 can supply a label
for training and becomes an input only at the following decision.

```python
from pathlib import Path
import numpy as np
from coursekit.labs.synthetic_trading import load_prices

data = Path("data/synthetic_trading")
prices = load_prices(data, "train")
history = prices[0, :401]
target = np.log(prices[0, 401] / prices[0, 400])
print(history.shape, target.shape)  # (401, 6) (6,)
```

Alternatively, read the same archive with NumPy alone:

```python
import numpy as np

with np.load("data/synthetic_trading/train.npz", allow_pickle=False) as archive:
    prices = archive["prices"]
print(prices.shape)  # (2048, 1601, 6)
```

The course loader also validates the schema and initial prices. Keep examples
from different episodes separate when building windows or splitting training data.
Compute each decision's input features from prices through that decision's quote.
Fit any preprocessing parameters on the training split, then save them with
the model. During evaluation the only episode inputs are the arrays supplied
to `predict_next`.

## Implement a solution

Edit your copy in `work/synthetic_trading/my-strategy/`. These files connect
offline training to the streaming evaluator:

| File | Your responsibility |
| --- | --- |
| `config.toml` | Set hyperparameters used by training and prediction. |
| `train.py` | Implement `train(data_dir, output_dir, config, seed, *, device, inputs, stage, report)`. Fit on training data and save everything needed for prediction to `output_dir`. After a successful complete run, the runner installs these files in the working copy's `artifacts/`. |
| `solution.py` | Implement `Solution(artifact_dir, config, seed, *, device)`. Load the fitted parameters from `artifact_dir` and implement the two methods below. |
| `lib/` | Put optional shared helpers here, for example a feature calculation used in both training and prediction. |
| `submission.toml` | Keep the lab and API version from the template and complete the [AI-use declaration](../../docs/ai-use.md). |

In `train.py`, use the supplied `data_dir` for prices and `output_dir` for
saved files. The ordinary training command passes `device="cpu"`, `stage="all"`
and `inputs=None`. A strategy with one training stage can keep the
baseline's function signature and leave `inputs`, `stage` and `report` unused.
In `solution.py`, resolve all model paths from `artifact_dir`. The instructor
environment supplies the submitted files and the documented price stream.

The constructor loads the trained model once per instance. The runner then
calls the following methods in order. `B` is the number of episodes advancing
together.

| Call | Input | Result |
| --- | --- | --- |
| `reset()` | No arguments. Clear any price history and other episode-specific state. | No return value is needed. |
| First `predict_next(new_prices)` | NumPy `float64`, shape `(B, 401, 6)`, including the quote used for this decision. | A NumPy array of signals with shape `(B, 6)`. |
| Each later `predict_next(new_prices)` | NumPy `float64`, shape `(B, 1, 6)`. Keep any earlier observations you need on the instance. | The same output shape, including when `B = 1`. |

Every output element must be finite and the array dtype must be `float16`,
`float32` or `float64`. The broker converts the represented values to
`float64` before applying the threshold. Official assessment starts a fresh
instance for each episode, with `B = 1`. Local evaluation calls `reset()` on
the same instance between episodes. If you experiment with larger batches,
keep each row's memory separate. An ended row retains its last visible quote
and its later signals are ignored.

The baseline fits a linear regression from **six features to six next-step
log returns**. Each input feature is the recent mean log return of one currency,
scaled by 1,000. The default window is 20 returns. Training and prediction use the same feature
calculation. Training writes the fitted coefficients to `model.npz`, and the
streaming strategy reloads them and retains only the recent prices it needs.
See the [feature calculation](baseline/lib/features.py), [fit](baseline/train.py)
and [prediction](baseline/solution.py). You can change the features, target
or model, including using a recurrent or temporal convolutional network.

Synthetic Trading uses [API 2](../../docs/api-v2.md). The default CPU assessment
can run two independent workers concurrently. Each has 2 GiB of memory, up to
60 seconds for initialization and 1 second per reset or prediction. Initialization
and calls together have a budget of 90 seconds per episode. The wall-clock limit
for the whole submission is 30 minutes.

## Train, evaluate and submit

Train and evaluate the unchanged baseline once to establish a reference.

```sh
./step_2_train work/synthetic_trading/my-strategy
./step_3_evaluate work/synthetic_trading/my-strategy
```

Read `runs/synthetic_trading/my-strategy/evaluate.json` for
`mean_final_equity` and `score`. As a reference, the supplied baseline with its
default settings on the 256 public `market-1` validation episodes produced
**1.8100 mean final cash and 28.53 points**. Open `evaluate.cases.csv` in the same
directory to see which validation episodes gained or lost money. Each row
reports the one-based episode number, status, decisions taken, final cash,
fees, turnover (total nominal value traded) and forced closures.
`evaluate.cases.json` also records whether the run completed. The next
evaluation replaces these files, so copy the results you want to compare.

Next, develop your strategy in the working copy. A first experiment is to
change `window` in `config.toml` and rerun steps 2 and 3. Compare mean final cash,
fees and forced closures before changing the features or model. Lower prediction
error alone does not establish a trading improvement because the broker charges
for trades and can close a position.

For a quick check on **one episode** after training, use the same broker from
Python. `prices[:1]` below retains the batch dimension.

```python
from pathlib import Path
from coursekit.labs.synthetic_trading import load_prices, play
from coursekit.training import load_solution

prices = load_prices(Path("data/synthetic_trading"), "validation")
strategy = load_solution(Path("work/synthetic_trading/my-strategy"))
episode = play(strategy, prices[:1])[0]
print(episode["status"], episode["final_equity"], episode["fees"])
```

When ready, package the exact code, configuration and artifacts from a
completed training run:

```sh
./step_4_pack work/synthetic_trading/my-strategy
```

Step 4 prints the ZIP path followed by its size in parentheses. Copy only
the path through `.zip` and substitute it for `dist/YOUR-ARCHIVE.zip` below.

```sh
./step_5_check_submission "dist/YOUR-ARCHIVE.zip"
```

The check evaluates a fresh extraction on public validation and writes
`check.json` and `check.cases.*` in the same results directory as step 3.
If you edit the code or configuration after training, rerun steps 2 through 5.
Submit **that checked ZIP** from `dist/` through the channel specified by your
instructor. See the [submission format](../../docs/submissions.md).

## Inspect a public episode

```sh
./view_lab synthetic_trading --solution work/synthetic_trading/my-strategy
```

On Windows use `.\view_lab.cmd` with the same arguments. Before training, you
can omit `--solution` and preview the prices.

Select **Load prices** to preview the first validation episode, even before
training. You can then change **Validation episode** to the number you want
and select **Load prices** again to plot it. With a trained working copy selected, choose
**Record episode** to run the strategy and inspect its decisions.

The arrows beside **Play recording** step one frame at a time. **‹ Trade** and
**Trade ›** jump to transactions. At the selected frame you can read the quote,
all six signals when a prediction was made, the position, account equity and
fees. A switch or reversal shows both legs and their fees in one frame. The
equity plot marks forced closures and settlement. The caption identifies the
episode, strategy and version that produced the displayed run. You can replay
it in this window without rerunning the strategy.

Open **Model diagnostics** to inspect fields your solution exports through
`debug(index=0)`. **Capture debug() on the next run** enables collection after
each prediction. Return short text, finite scalars or small numeric vectors or
matrices, up to 16 KiB per decision. Keep this method free of changes to model
state. A text field named `comment` also appears below the playback controls.
For example, the baseline keeps its scaled features in `self.features`:

```python
def debug(self, index=0):
    return {
        "comment": "I'm running low on Sleep.",
        "mean_log_return": self.features[index] / 1000,
    }
```

Ordinary evaluation only calls `reset` and `predict_next` on the loaded strategy.
