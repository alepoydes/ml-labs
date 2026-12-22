import pytest

from coursekit.common import CourseError
from coursekit.labs.neura import PERIODS, check_batch, valid


def test_scroll_format_and_seed_precision():
    allowed = set("Язык. ")
    correct = " ".join(["Язык."] * 8)
    assert valid(correct, 8, allowed)
    for bad in (
        correct + "\n",
        correct + " ",
        correct + "Я",
        correct.replace("Я", "A"),
        correct.replace(". ", ".. "),
        correct.replace(" ", "  "),
    ):
        assert not valid(bad, 8, allowed)

    class Generator:
        def generate(self, periods, seeds):
            assert periods == [8] and seeds == [2**63 - 1]
            return [correct]

    assert check_batch(Generator(), [(8, 2**63 - 1)], allowed) == [correct]
    with pytest.raises(CourseError):
        check_batch(Generator(), [(8, 2**63 - 1)], set())


def test_local_generation_and_method_note(tmp_path):
    import json
    from pathlib import Path

    from coursekit import submissions, training
    from coursekit.labs.neura import evaluate_solution

    data = tmp_path / "data"
    data.mkdir()
    with (data / "archive.jsonl").open("w", encoding="utf-8") as file:
        for i in ("Язык.", "Слово."):
            print(json.dumps({"periods": 8, "text": " ".join([i] * 8)}), file=file)
    project = Path(__file__).resolve().parents[1]
    import shutil

    variant = tmp_path / "working"
    shutil.copytree(project / "labs/neura/baseline", variant)
    training.train(variant, data, "tiny", 1)
    archive = submissions.pack(variant, tmp_path / "dist")
    fresh = tmp_path / "fresh"
    submissions.extract(archive, fresh)
    result = evaluate_solution(fresh, data, seed=0, device="cpu", run_dir=tmp_path / "run")
    rows = [
        json.loads(line)
        for line in Path(result["samples"]).read_text(encoding="utf-8").splitlines()
    ]
    seeds = {row["seed"] for row in rows}
    assert len(rows) == len(seeds) == 64
    assert min(seeds) == 0 and max(seeds) == 2**63 - 1
    assert {row["periods"] for row in rows[: len(PERIODS)]} == set(PERIODS)
    assert all(r["text"].count(".") == r["periods"] for r in rows)
    (variant / "lib/README.md").unlink()
    with pytest.raises(CourseError, match="method note"):
        submissions.pack(variant, tmp_path / "dist")
