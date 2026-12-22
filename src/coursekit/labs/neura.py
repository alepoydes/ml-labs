"""Public archive reader and request contract for The Oracle of Neura."""

import json
import re
import subprocess
import sys
import tempfile
import unicodedata
from pathlib import Path
from random import Random

from coursekit.common import CourseError, file_hashes, fingerprint

PERIODS = (1, 2, 4, 8, 16, 32, 64)
MAX_CHARS = 16384
_LINE = re.compile(r"[А-Яа-яЁё]+(?:\.? [А-Яа-яЁё]+)*\.")


def data_fingerprint(data: Path):
    return fingerprint(file_hashes(data, skip_root_dotfiles=True))


def archive(data: Path):
    """Yield (period count, text) in file order."""
    with (data / "archive.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            yield record["periods"], record["text"]


def valid(text, periods, alphabet):
    return (
        type(periods) is int
        and periods in PERIODS
        and type(text) is str
        and 0 < len(text) <= MAX_CHARS
        and text.count(".") == periods
        and set(text) <= alphabet
        and unicodedata.is_normalized("NFC", text)
        and _LINE.fullmatch(text) is not None
    )


def check_batch(instance, requests, alphabet):
    answer = instance.generate([n for n, _ in requests], [s for _, s in requests])
    if type(answer) is not list or len(answer) != len(requests):
        raise CourseError("generate must return a list with one string per request.")
    for i, ((n, _), text) in enumerate(zip(requests, answer)):
        if not valid(text, n, alphabet):
            raise CourseError(f"Invalid text at index {i} for {n} periods.")
    return answer


def practice_requests(seed):
    """Try nearby seeds for each length, including both ends of the integer range."""
    rng = Random(seed)
    low, high, *other = rng.sample(PERIODS, len(PERIODS))
    last = 2**63 - 1
    middle = rng.randrange(64, last - 128)
    requests = [(low, 0), (high, last)]
    other.extend(rng.choices(PERIODS, k=64 - len(PERIODS)))
    for i, n in enumerate(other, start=1):
        if n == low:
            value = i
        elif n == high:
            value = last - i
        else:
            value = middle + i
        requests.append((n, value))
    return requests


def evaluate_solution(solution, data, *, seed, device, run_dir):
    from coursekit.training import load_solution

    run_dir.mkdir(parents=True, exist_ok=True)
    samples_path = run_dir / "samples.jsonl"
    samples_path.unlink(missing_ok=True)
    alphabet = set()
    used = set()
    for _, text in archive(data):
        alphabet.update(text)
        used.add(text.lower())
    requests = practice_requests(seed)
    instance = load_solution(solution, seed, device=device)
    samples = check_batch(instance, requests, alphabet)
    if samples[::-1] != check_batch(instance, requests[::-1], alphabet):
        raise CourseError("Reordering the batch changed an answer.")
    del instance
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "audit.json"
        path.write_text(
            json.dumps(
                [requests[: len(PERIODS)], samples[: len(PERIODS)], sorted(alphabet)]
            )
        )
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "coursekit.labs.neura",
                str(solution),
                str(seed),
                device,
                str(path),
            ]
        )
        if result.returncode:
            raise CourseError("A single-request check in a fresh process failed.")
    with samples_path.open("w", encoding="utf-8", newline="\n") as out:
        for (n, s), text in zip(requests, samples):
            print(
                json.dumps(dict(periods=n, seed=s, text=text), ensure_ascii=False), file=out
            )
    folded = {text.lower() for text in samples}
    if used.intersection(folded) or len(folded) != len(samples):
        print("Warning: some texts repeat or already appear in the archive.")
    return dict(requests=len(requests), format_ok=True, samples=str(samples_path))


if __name__ == "__main__":
    from coursekit.training import load_solution

    _, solution, seed, device, path = sys.argv
    fresh = load_solution(Path(solution), int(seed), device=device)
    requests, samples, alphabet = json.loads(Path(path).read_text())
    for request, sample in zip(requests, samples, strict=True):
        if sample != check_batch(fresh, [request], set(alphabet))[0]:
            raise CourseError("A repeated request changed after reloading or rebatching.")
