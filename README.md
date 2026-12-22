# Machine learning course

Open the statement for the assignment your instructor gave you. It includes
the command to prepare that assignment's data and the steps for submitting your solution.

| Lab | Task and API | Inspect before training |
| --- | --- | --- |
| [Blindjack](labs/blindjack/README.md) | Learn image values and select cards with `select(images)`. | Open `data/blindjack/index.html` after resource preparation, or run `./view_lab blindjack`. |
| [Line Following](labs/line_following/README.md) | Train an adaptive robot controller with `act(observation, reset)`. | Run `./view_lab line_following`; choose **Course** in the top row, then **Top view** and **Fit track**. No trained solution is needed to preview courses. |
| [Visual Queries](labs/visual_queries/README.md) | Learn one-token answers to image questions and adapt to unknown tokens with `predict(images, tokens, mask)`. | Open `data/visual_queries/index.html` after resource preparation, or run `./view_lab visual_queries`. |
| [Easy Money or Death by Overfitting](labs/synthetic_trading/README.md) | Learn causal trading signals for six currencies with `predict_next(new_prices)`. | Run `./view_lab synthetic_trading` and load a validation episode. |
| [The Oracle of Neura](labs/neura/README.md) | Generate new scrolls with `generate(periods, seeds)`. | Open `data/neura/archive.jsonl` in a UTF-8 editor. |

The [student guide](docs/README.md) links the common development, environment and
submission instructions. Task rules and score definitions live in each lab's statement.

## Start here

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), clone the
repository supplied by your instructor, and open a terminal in the directory
containing `pyproject.toml`, `uv.lock`, `view_lab` and the numbered `step_*`
launchers. This is the **project directory** for all the commands below. The
launchers set up the locked Python environment on first use. On Windows, run
the matching `.cmd` file, for example `.\step_0_update_resources.cmd synthetic_trading`.

Read the statement for your assigned lab in the table above. Prepare its data,
then copy one template. Here is a complete example for the trading lab:

```sh
./step_0_update_resources synthetic_trading
./step_1_new_solution synthetic_trading my-strategy --template baseline
./step_2_train work/synthetic_trading/my-strategy
./step_3_evaluate work/synthetic_trading/my-strategy
```

For another assignment, use the commands in its statement. Step 1 prints the
path to your working copy. Each lab offers a minimal `starter` and
a working reference called `baseline`. Blindjack's baseline learns image values
with an MLP, Visual Queries combines a CNN and an MLP to answer image questions,
and Synthetic Trading fits a linear market forecast. Line Following supplies a hand-tuned controller whose
preparation saves its settings. Its Numba simulator runs without a separate C++
compiler. See the [optional PyTorch example](docs/environment.md#optional-acceleration-of-the-pytorch-mechanics-example).

| Directory | What you will find there |
| --- | --- |
| `labs/` | Task statements and original templates supplied with the course. |
| `data/` | Verified datasets prepared by step 0. |
| `work/` | Your editable copies. In each variant, edit `train.py`, `solution.py` and `config.toml`. Complete training writes the selected model to `artifacts/` inside the variant. |
| `runs/` | Training records and public evaluation results for each variant. |
| `dist/` | ZIPs produced for submission. |

Repeat steps 2 and 3 as you develop your solution. Step 3 evaluates the working
copy on your lab's public benchmark. For Neura it checks format and reproducibility. Only the instructor assigns a score. In Visual Queries this includes an initial
base diagnostic and independent adaptations, each scored on its episode queries
and assigned old controls. When ready, fill in the [AI-use declaration](docs/ai-use.md)
in your copy and package it. For the example above, run:

```sh
./step_4_pack work/synthetic_trading/my-strategy
```

Run `./step_5_check_submission` with the ZIP path printed by step 4 as its
argument. Copy the path through `.zip`, omitting the size in parentheses. Quote
paths containing spaces. Step 5 evaluates a fresh extraction,
so it can catch a missing model file even when the working copy runs.
Submit that checked ZIP through the instructor's designated channel.
Training, evaluation and archive checking run in your own Python environment
with ordinary output and tracebacks. The numbered launchers handle local
execution without Docker or Podman. Instructor grading applies separate
[execution limits](docs/environment.md).

## Inspect data and behaviour

For Neura, read the archive and generated samples directly in a text editor.
For the other labs use the viewer command in the table. To open a particular
working copy, pass its directory with `--solution`. For the trading example:

```sh
./view_lab synthetic_trading --solution work/synthetic_trading/my-strategy
```

Blindjack provides manual play, solution inspection and human/model comparison.
Its offline `data/blindjack/index.html` also shows labeled examples and validation
hands using the canonical PNG sheets, without Python or a server. Line Following
previews every public course, then runs a prepared controller with live sensor plots,
pause and rewind. Blue marks the start/return finish; red marks the far turnaround.
Its [course atlas](labs/line_following/resources/index.html) shows 50 training courses
progressing from two straight episodes to compact mixed routes; 15 separate
validation courses cover the same stages. On a fresh checkout, **Built-in baseline**
is selected; **Start** prepares it in managed storage and begins driving.
The engine prepares in the background as the viewer opens. Course selection stays
visible during a run; **Restart** and course changes do not ask to save recordings.
Visual Queries displays image/question pairs, expected answers, batched model
predictions and optional answer distributions. Its offline
`data/visual_queries/index.html` also provides support/query browsing.
The market viewer shows public prices and plays recorded trades. The other viewers
can save and reopen recordings with diagnostics. The launcher installs the
optional Qt and ModernGL dependencies. See
[graphical inspection](docs/development.md#graphical-inspection-and-manual-play).

The Blindjack baseline also includes a [marimo notebook](docs/notebook.md):

```sh
uv run --locked marimo edit work/blindjack/my-model/notebook.py
```

It reads saved training results; training is opt-in. For Line Following, use the
graphical simulator or the [batched Python example](docs/development.md#call-the-same-functions-from-python).
For Visual Queries, use its [data and prediction inspector](labs/visual_queries/README.md#7-inspecting-examples-and-predictions).
For Synthetic Trading, see how to [step through decisions and trades](labs/synthetic_trading/README.md#inspect-a-public-episode).

## Copy a template

The copy keeps the selected template's name unless you supply a new name.
`--template` chooses the source; the optional name chooses the destination.
Choose the command for the copy you want; an existing directory is never overwritten.

```sh
# starter -> work/blindjack/starter
./step_1_new_solution blindjack

# baseline -> work/blindjack/baseline
./step_1_new_solution blindjack --template baseline

# baseline -> work/blindjack/my-model
./step_1_new_solution blindjack my-model --template baseline
```

## Course updates and ownership

```sh
git pull --ff-only
./step_0_update_resources synthetic_trading
```

The second command updates only the trading dataset. Use the identifier from
your lab statement when updating your own assignment. `git pull` updates the
course code and manifests. The resource
updater verifies SHA-256 hashes, replaces changed resources and removes
obsolete course-managed files. If interrupted, rerun it before training.

For Blindjack, Visual Queries, Synthetic Trading and Neura, the download URL and the
expected files are recorded in `labs/<lab>/resources.toml`. This version uses
the tag `ml-labs-pilot-9` in the [course releases](https://github.com/alepoydes/ml-labs/releases).
The updater verifies the archive and each extracted file, keeps the dataset and
discards the downloaded ZIP. It reuses verified data on subsequent runs.
Blindjack and Visual Queries PNG sheets can be opened directly under `data/`.
Line Following's course collection is bundled in `labs/line_following/resources/`
and copied to `data/line_following/` with the same size and hash checks.

If the download is unavailable, obtain the matching ZIP from your instructor.
Pass it directly to the updater. For example, with `synthetic-trading-data.zip`
in the project directory, run:

```sh
./step_0_update_resources synthetic_trading --archive synthetic-trading-data.zip
```

Keep your variants and models under `work/`, experiments and logs under `runs/`, and
packaged archives under `dist/`. These directories are ignored by Git and reserved
for your work. `data/` is managed course storage. Updating a template never changes
an existing variant. A new-solution command refuses to overwrite it.

See [submission format](docs/submissions.md), [environment](docs/environment.md), and
[AI use](docs/ai-use.md).
