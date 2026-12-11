"""Small GUI-independent inspection helpers shared by local graphical tools."""

import copy
import sys
import time

import numpy as np

from coursekit.common import CourseError
from coursekit.labs.blindjack import benchmark, reward, validate_mask


def load_identified_solution(path, *, device="cpu"):
    """Capture the version shown beside a recorded run while loading its model."""
    from coursekit.training import controller_identity, load_solution

    identity = controller_identity(path)
    instance = load_solution(path, device=device)
    if controller_identity(path) != identity:
        raise CourseError("Controller files changed while loading; restart the run.")
    return instance, identity


def debug_snapshot(solution, index=0):
    """Copy optional diagnostics; never retain mutable policy arrays or graphs."""
    if not hasattr(solution, "debug"):
        return {}
    return copy_debug(solution.debug(index))


def copy_debug(values):
    """Validate and copy live or recorded diagnostics using the same value contract."""
    if not isinstance(values, dict) or len(values) > 64:
        raise CourseError("debug() must return a dictionary with at most 64 entries.")
    copied = {}
    tensor_type = getattr(sys.modules.get("torch"), "Tensor", ())
    for name, value in values.items():
        if not isinstance(name, str) or not name or len(name) > 128:
            raise CourseError("Debug field names must be nonempty short strings.")
        if isinstance(value, str):
            if len(value) > 4096:
                raise CourseError("Debug text exceeds 4096 characters.")
            copied[name] = value
            continue
        if isinstance(value, tensor_type):
            value = value.detach().cpu().numpy()
        value = np.asarray(value)
        limit = 4352 if name == "answer_probabilities" and value.ndim == 1 else 4096
        if (
            value.dtype.kind not in "biuf"
            or value.ndim > 2
            or value.size > limit
            or not np.isfinite(value).all()
        ):
            raise CourseError(
                "Debug values must be finite scalars or small numeric vectors/matrices."
            )
        copied[name] = value.item() if value.ndim == 0 else value.copy()
    return copied


def encode_debug(values):
    """JSON transport preserves array shape, including empty matrices."""
    return {
        name: {"array": value.tolist(), "shape": list(value.shape)}
        if isinstance(value, np.ndarray)
        else value
        for name, value in copy_debug(values).items()
    }


def decode_debug(values):
    if not isinstance(values, dict) or len(values) > 64:
        raise CourseError("Invalid diagnostic dictionary.")
    decoded = {}
    for name, value in values.items():
        if isinstance(value, dict):
            shape = value.get("shape")
            limit = (
                4352
                if name == "answer_probabilities"
                and isinstance(shape, list)
                and len(shape) == 1
                else 4096
            )
            if (
                set(value) != {"array", "shape"}
                or not isinstance(shape, list)
                or not 1 <= len(shape) <= 2
                or any(type(n) is not int or not 0 <= n <= limit for n in shape)
                or np.prod(shape) > limit
            ):
                raise CourseError("Invalid diagnostic array shape.")
            array = copy_debug({name: value["array"]})[name]
            if not isinstance(array, np.ndarray) or array.size != np.prod(shape):
                raise CourseError("Invalid diagnostic array contents.")
            if array.size and list(array.shape) != shape:
                raise CourseError("Diagnostic array dimensions do not match.")
            value = array.reshape(shape)
        decoded[name] = value
    return copy_debug(decoded)


class DebugHistory:
    """Lazily append requested fields; array views make repeated GUI draws cheap."""

    def __init__(self):
        self.controls, self.row, self.fields = None, None, {}

    def bind(self, controls, row):
        if controls is not self.controls or row != self.row:
            self.controls, self.row, self.fields = controls, row, {}

    def series(self, name, shape, end):
        key = name, shape
        count = min(end + 1, len(self.controls))
        used, times, values = self.fields.get(key, (0, np.empty(0), np.empty((0, *shape))))
        if count > len(times):
            capacity = max(count, 1024, 2 * len(times))
            new_times, new_values = np.empty(capacity), np.empty((capacity, *shape))
            new_times[:used], new_values[:used] = times[:used], values[:used]
            times, values = new_times, new_values
        for index in range(used, count):
            control = self.controls[index]
            times[index] = float(control["observation"]["time"][self.row])
            debug = control.get("debug", [{}] * len(control["action"]))[self.row]
            value = debug.get(name)
            if (
                isinstance(value, (bool, int, float, np.ndarray))
                and np.shape(value) == shape
            ):
                values[index] = value
            else:
                values[index] = np.nan
        self.fields[key] = max(used, count), times, values
        return times[:count], values[:count]


def inspect_hand(solution, images):
    started = time.perf_counter()
    mask = solution.select(images.copy())
    elapsed = time.perf_counter() - started
    validate_mask(mask)
    return {"mask": mask.copy(), "seconds": elapsed, "debug": debug_snapshot(solution)}


class BlindjackGame:
    """First committed human answers and paired model decisions on public hands."""

    def __init__(self, data):
        self.images, self.labels, self.hands = benchmark(data)
        self.records = {}

    def hand(self, index):
        if type(index) is not int or not 0 <= index < len(self.hands):
            raise CourseError("Hand index is out of range.")
        return self.images[self.hands[index]]

    def reveal(self, index):
        if index not in self.records:
            raise CourseError("Commit your answer before revealing card values.")
        return self.labels[self.hands[index]].copy()

    def commit(self, index, human, model=None, *, seconds=None):
        self.hand(index)
        if index in self.records:
            raise CourseError("This hand already has a committed answer.")
        validate_mask(human)
        if seconds is not None and (not np.isfinite(seconds) or seconds < 0):
            raise CourseError("Decision time must be finite and nonnegative.")
        if model is not None:
            validate_mask(model["mask"])
            if not np.isfinite(model["seconds"]) or model["seconds"] < 0:
                raise CourseError("Model decision time must be finite and nonnegative.")
        values = self.labels[self.hands[index]]
        record = {
            "hand": index,
            "human": human.tolist(),
            "human_reward": reward(values, human),
            "human_seconds": seconds,
            "model": model["mask"].tolist() if model is not None else None,
            "model_reward": reward(values, model["mask"]) if model is not None else None,
            "model_seconds": model["seconds"] if model is not None else None,
        }
        self.records[index] = record
        return copy.deepcopy(record)

    def summary(self):
        records = list(self.records.values())
        paired = [r for r in records if r["model"] is not None]

        def score(rows, player):
            return (
                float(np.mean([r[f"{player}_reward"] for r in rows]) * 100 / 21)
                if rows
                else None
            )

        return {
            "hands": len(records),
            "human_score": score(records, "human"),
            "paired_hands": len(paired),
            "paired_human_score": score(paired, "human"),
            "model_score": score(paired, "model"),
        }
