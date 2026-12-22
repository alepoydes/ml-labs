# Python environment

Python 3.12.14 and dependencies are frozen by `.python-version` and `uv.lock`.
Run commands with `uv run --locked` from the
[project directory](../README.md#start-here), or use the numbered wrappers. The first
run prepares the environment automatically.
The environment includes NumPy, Numba, SciPy, scikit-learn, joblib, Pillow, Matplotlib,
CPU PyTorch, and marimo. An explicit [CUDA profile for APIs 2 and 3](api-v2.md#cuda-environment)
is available through the locked `cuda` extra. All labs use the same selected environment; the supplied
[development notebook](notebook.md) belongs to the Blindjack baseline.

Training, notebooks, evaluation, and ZIP checks run directly in your Python
environment. You do not need Docker or Podman. These local processes have no
operating-system isolation or enforced network, filesystem or memory limits. Prints and exceptions
behave as in any Python program, and you can use an ordinary editor debugger.
Choose this project's `.venv/bin/python` as its interpreter (`.venv\Scripts\python.exe`
on Windows). See [developing a solution](development.md) for direct Python examples.

`step_5_check_submission` validates a ZIP, extracts a fresh copy, and evaluates it
in the same Python environment. This catches missing packaged files when your code
uses paths relative to the supplied `artifact_dir`. It does not block access to
files elsewhere on your computer or reproduce instructor resource limits.
Run local commands only on code and models you trust.

## Requirements for submitted inference

Assessment runs use an isolated environment with an announced CPU or CUDA profile.
Load model files relative to `artifact_dir` and use the locked libraries. API 1
uses CPU; APIs 2 and 3 receive an explicit device. The supplied default assessment
profile is CPU. The submission directory is read-only; temporary files can be
written under `/tmp`. Execution has access to submitted files, installed libraries
and the lab's allowed input data. Network services and dependency installation are
unavailable during grading.

Default inference limits: 2 CPU quota, 2048 MiB memory, 128 processes, one BLAS/OpenMP/Numba
thread, 60 seconds initialization, 64 KiB logs, and 256 MiB temporary storage.
ZIPs are limited to 256 MiB compressed,
512 MiB expanded, and 4096 files. These grading limits do not constrain your local
training or analysis.

| Lab | Acting request | Time per request | Total time and instance lifetime |
| --- | --- | --- | --- |
| Blindjack | `select(images)` | 5 seconds | 300 seconds for one instance to handle the hand set. |
| Line Following | `act(observation, reset)` | 1 second | 300 seconds per episode. One process handles both legs. |
| Synthetic Trading | `reset()` or `predict_next(new_prices)` | 1 second | 90 seconds per episode including initialization. Each episode starts a fresh instance. The whole submission has 30 minutes. |
| The Oracle of Neura | `generate(periods, seeds)` | 30 seconds per batch | 900 seconds for the scored requests, including worker initialization and restarts. Reproducibility is checked separately. |

Visual Queries has a separate [learning and prediction profile](#visual-queries-learning-and-prediction).

The robot's total controller budget includes initialization and request wall time.
Host simulation and compilation do not use that budget. This is separate from the
case-specific **simulated time** limit of `30 * T_ref` for the complete
out-and-back journey. `T_ref` is the mechanical reference time for that course and robot.
Only the documented observation tensors and reset mask reach its controller.

Line Following uses the public Numba CPU engine for training and evaluation.
The locked Numba and llvmlite binary packages include the required LLVM components:
normal use does not require a separately installed C++ compiler, CUDA or JAX.
Use a platform with binary wheels for the locked packages; do not replace a missing
LLVM wheel with an improvised source build. The current simulator and desktop
workflow have been exercised on Linux x86-64; Windows and macOS still need native
platform validation.
The first run compiles native functions; later processes reuse a local disk cache.
An empty-cache Linux measurement took about 57 seconds for environment setup and
the first control interval; this is still a substantial first-run cost. A prepared
single-robot environment then simulated one second in about 0.10 seconds.
These are measurements on one development machine, not hardware-independent
guarantees. Keep the cache between runs and allow the viewer's preparation to finish.
Changing the number of robots does not require a new specialization when array
types and layouts remain unchanged. See the [mechanics guide](../labs/line_following/dynamics.md).

`Environment(..., compiled=False)` runs the slower PyTorch autodiff reference for
study and comparison. It needs no C++ compiler either. Autograd is available inside
`act`, including during instructor evaluation. Do not put the autodiff reference
in `torch.inference_mode()`: its kinematics needs forward differentiation.

`view_lab` adds the optional locked PySide6 Essentials and ModernGL packages.
The robot viewer requires a desktop display and OpenGL 3.3 or newer. The simulator,
training, evaluation and Blindjack's HTML viewer do not require an OpenGL context.

## Visual Queries learning and prediction

Visual Queries uses [API 3](api-v3.md). Evaluation first checks the saved base
model diagnostically, then learns and checks each independent adaptation episode
on episode queries and its assigned old controls (assessment schedule 2). Each prediction
request contains up to 16 question rows with up to 96 tokens per question. The
model returns one CPU int64 answer ID per row. Images and numeric questions are
supplied to prediction; labeled numeric tables are supplied to learning.

The public adaptation profile allows 300 seconds, 4096 MiB RAM and 64 MiB saved
artifacts per episode. The assessment profile specifies the device and available
GPU memory; `limits["gpu_memory_mb"]` is zero for CPU. Base-model training and
episode adaptation have separate roles and budgets. The local commands use the
same entry points, with no operating-system enforcement of learning time or
memory limits. For CUDA training, evaluation and inspection, select the
[CUDA dependency extra](api-v2.md#cuda-environment) as well as `--device cuda:0`.
Local adaptation checks elapsed time when publishing a checkpoint or returning;
it cannot interrupt a blocked update. Instructor execution enforces the hard
deadline and evaluates the last committed checkpoint after time expiry. Without
one, the adaptation fails. See [checkpoint handling](api-v3.md#adaptation-time-and-checkpoints).

See the [task statement](../labs/visual_queries/README.md) for the full protocol
and [result interpretation](../labs/visual_queries/README.md#reading-evaluation-results).

## Optional acceleration of the PyTorch mechanics example

The [autodiff example](../labs/line_following/dynamics.md#running-and-inspecting-the-core)
also exposes `compile_step()`, which uses `torch.compile` with CPU TorchInductor.
This is an optional experiment; the normal robot environment and viewer use Numba.
PyTorch itself is already installed. Its external C++ compiler and development
tools are **optional system dependencies**, not prerequisites for the lab.

PyTorch's [compilation tutorial](https://docs.pytorch.org/tutorials/intermediate/torch_compile_tutorial.html)
requires a C++ compiler such as `g++` and Python development headers. On Linux,
install the compiler through your distribution's package manager (on Debian/Ubuntu,
`sudo apt install build-essential`). Check `g++ --version`. Headers must belong to
the interpreter used by `uv`, rather than an unrelated system Python; inspect them with:

```sh
uv run --locked python -c "import sysconfig; from pathlib import Path; p = Path(sysconfig.get_path('include')) / 'Python.h'; print(p, p.is_file())"
```

On Windows, follow the [PyTorch CPU installation instructions](https://docs.pytorch.org/tutorials/unstable/inductor_windows.html):
install MSVC with **Desktop development with C++**, then run commands from an
environment initialized by its `vcvars64.bat` (or the corresponding x64 developer
command prompt). LLVM's `clang-cl` is an alternative, but that guide still requires
the MSVC runtime libraries. LLVM alone does not replace this setup. The optional
compiled mechanics example has not been validated on macOS; the normal Numba
environment does not depend on that optional toolchain.

Check actual CPU compilation before using the example:

```sh
uv run --locked python -c "import torch; f = torch.compile(lambda x: x.sin() + x.square(), fullgraph=True); print(f(torch.arange(4, dtype=torch.float64)))"
```

Its first execution includes compilation. Measure later calls separately and keep
the compiled function alive. CPU Inductor specializes on tensor shapes and may
compile again for another batch size. These requirements concern the optional
PyTorch example, not the Numba engine. Submitted controllers must remain runnable
in the supplied inference environment without installing external build tools.

The optional compiler regression is an explicit pilot:

```sh
COURSE_TEST_COMPILERS=1 uv run --locked pytest tests/test_line_following.py::test_compiler_reuses_kernels_and_matches_eager
```

Ordinary tests retain the production Numba checks and the autodiff mechanical
invariants. The separate pilot checks repeated graph capture with changed values
and batch lengths; it does not certify native C++ code generation.
