import json
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

from coursekit import cli, resources
from coursekit.common import digest
from coursekit.labs.synthetic_trading import (
    CURRENCIES,
    FEE,
    SIGNAL_THRESHOLD,
    STEPS,
    WARMUP,
    Account,
    aggregate,
    play,
    validate_signal,
)
from coursekit.training import load_solution

PROJECT = Path(__file__).resolve().parents[1]


def signal(value):
    return np.array([value, 0, 0, 0, 0, 0], dtype=float)


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_trade_at_representable_values_around_threshold(dtype):
    threshold = dtype(SIGNAL_THRESHOLD)
    for magnitude in (
        np.nextafter(threshold, dtype(0)),
        threshold,
        np.nextafter(threshold, dtype(1)),
    ):
        prediction = signal(magnitude)[None].astype(dtype)
        local = Account()
        local.trade(np.ones(6), validate_signal(prediction, 1)[0])
        transported = Account()
        transported.trade(np.ones(6), np.array(prediction.tolist())[0])
        assert local == transported
        assert (local.currency == 0) == (float(magnitude) > SIGNAL_THRESHOLD)


def test_short_margin_reversal_and_settlement():
    quote = np.ones(6)
    account = Account()
    account.trade(quote, signal(-1))
    opening = 1 / (1 + FEE)
    assert account.cash == pytest.approx(2 * opening)
    assert account.units == pytest.approx(-opening)
    account.trade(quote, signal(-1))
    assert account.turnover == pytest.approx(opening)
    account.trade(quote, signal(1))
    reversed_equity = opening * (1 - FEE) / (1 + FEE)
    assert account.units == pytest.approx(reversed_equity)
    assert account.turnover == pytest.approx(2 * opening + reversed_equity)
    account.mark(quote, final=True)
    assert account.result()["final_equity"] == pytest.approx(reversed_equity * (1 - FEE))

    account = Account(cash=9, currency=0, units=-5)
    account.mark(quote)
    assert account.currency == 0  # Gross/equity exactly 1.25.
    quote[0] = 1.01
    account.mark(quote)
    assert account.forced_closes == 1
    assert account.cash == pytest.approx(9 - 5.05 * (1 + FEE))
    account.trade(quote, signal(1))
    assert account.currency == -1
    account.mark(quote)
    account.trade(quote, signal(1))
    assert account.currency == 0


class Short:
    def reset(self):
        self.seen = []

    def predict_next(self, new_prices):
        self.seen.append(new_prices.copy())
        new_prices[:] = 77  # Modifying the received array cannot change trusted prices.
        return np.tile(signal(-1), (len(new_prices), 1))


def test_causal_batch_with_bankruptcy_and_arithmetic_score():
    prices = np.ones((2, 6, 6))
    prices[0, 3:, 0] = 3.0
    prices[1, 4:, 0] = 0.9
    predictor = Short()
    actual = play(predictor, prices, warmup=2)
    assert [row["status"] for row in actual] == ["bankrupt", "finished"]
    assert [row["steps"] for row in actual] == [1, 3]
    assert [values.shape for values in predictor.seen] == [(2, 3, 6), (2, 1, 6), (2, 1, 6)]
    assert predictor.seen[-1][0, 0, 0] == 3.0
    assert actual == [play(Short(), row[None], warmup=2)[0] for row in prices]
    changed = prices.copy()
    changed[:, 4:] *= 2
    alternative = Short()
    play(alternative, changed, warmup=2)
    for a, b in zip(predictor.seen[:2], alternative.seen[:2], strict=True):
        np.testing.assert_array_equal(a, b)
    rows = [actual[0], actual[1] | {"final_equity": 8.0}]
    assert aggregate(rows)["score"] == pytest.approx(200 / 3)


def test_archive_workflow_on_two_price_paths(tmp_path, monkeypatch):
    lab = tmp_path / "labs/synthetic_trading"
    shutil.copytree(
        PROJECT / "labs/synthetic_trading",
        lab,
        ignore=shutil.ignore_patterns("resources.toml"),
    )
    supply = tmp_path / "supply"
    supply.mkdir()
    r = np.random.default_rng(16).normal(0, 0.003, size=(2, WARMUP + STEPS, CURRENCIES))
    prices = np.exp(np.pad(r.cumsum(axis=1), ((0, 0), (1, 0), (0, 0))))
    paths = [supply / f"{split}.npz" for split in ("train", "validation")]
    for path in paths:
        np.savez_compressed(path, prices=prices)
    archive = supply / "resources.zip"
    with zipfile.ZipFile(archive, "w") as zipped:
        for path in paths:
            zipped.write(path, path.name)
    manifest = [
        "schema_version = 1",
        'revision = "test"',
        "[archive]",
        'url = "https://example.invalid/synthetic-trading.zip"',
        f'sha256 = "{digest(archive)}"',
        f"size = {archive.stat().st_size}",
    ]
    for path in paths:
        manifest.extend(
            [
                "[[files]]",
                f'path = "{path.name}"',
                f'sha256 = "{digest(path)}"',
                f"size = {path.stat().st_size}",
            ]
        )
    spec = lab / "resources.toml"
    spec.write_text("\n".join(manifest))
    monkeypatch.chdir(tmp_path)

    def cli_step(*args):
        monkeypatch.setattr(sys, "argv", ["coursekit", *args])
        cli.main()

    # Preparing this assignment must work even when another dataset is unavailable.
    other_lab = tmp_path / "labs/blindjack"
    other_lab.mkdir()
    (other_lab / "resources.toml").write_text("schema_version = 1\n")
    with pytest.raises(SystemExit) as missing_lab:
        cli_step("update")
    assert missing_lab.value.code == 2
    assert not (tmp_path / "data").exists()
    cli_step("update", "synthetic_trading", "--archive", str(archive))
    assert not (tmp_path / "data/blindjack").exists()
    resources.ready(tmp_path / "data/synthetic_trading", resources.manifest(spec))
    for template in ("starter", "baseline"):
        cli_step("new", "synthetic_trading", "--template", template)
        solution = tmp_path / "work/synthetic_trading" / template
        cli_step("train", str(solution))
        cli_step("evaluate", str(solution))
        cli_step("pack", str(solution))
        cli_step("check", str(next((tmp_path / "dist").glob(f"*-{template}-*.zip"))))
        runs = tmp_path / "runs/synthetic_trading" / template
        assert (runs / "evaluate.cases.csv").read_bytes() == (
            runs / "check.cases.csv"
        ).read_bytes()
        result = json.loads((runs / "check.json").read_text())
        assert result["episodes"] == 2
        if template == "starter":
            assert result["score"] == 0 and result["equity_sum"] == 2
    instance = load_solution(solution)
    instance.reset()
    lp = np.log(prices)
    for t in range(WARMUP, WARMUP + 23):
        batch = prices[:, : t + 1] if t == WARMUP else prices[:, t : t + 1]
        expected = 50 * (lp[:, t] - lp[:, t - 20]) @ instance.weight + instance.bias
        np.testing.assert_allclose(instance.predict_next(batch), expected, atol=1e-14)
