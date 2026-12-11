"""Common broker and causal price replay for Synthetic Trading."""

from dataclasses import dataclass
from math import log, sqrt
from pathlib import Path

import numpy as np

from coursekit.common import CourseError, file_hashes, fingerprint

CURRENCIES = 6
WARMUP = 400
STEPS = 1200
FEE = 0.00035
SIGNAL_THRESHOLD = 0.00050
MAINTENANCE = 1.25
RULES = {
    "protocol": 1,
    "warmup": WARMUP,
    "steps": STEPS,
    "fee": FEE,
    "signal_threshold": SIGNAL_THRESHOLD,
    "maintenance": MAINTENANCE,
}
EPISODE_COLUMNS = (
    "case",
    "status",
    "steps",
    "final_equity",
    "fees",
    "turnover",
    "forced_closes",
)


class InvalidSignal(CourseError):
    """The submission returned a value outside the signal contract."""


def validate_signal(value, batch):
    if (
        not isinstance(value, np.ndarray)
        or value.shape != (batch, CURRENCIES)
        or value.dtype.kind != "f"
        or value.dtype.itemsize not in (2, 4, 8)
        or not np.isfinite(value).all()
    ):
        raise InvalidSignal(f"Return a finite floating-point array of shape ({batch}, 6).")
    # Compare the represented signal to the broker's float64 threshold on every path.
    return np.asarray(value, dtype=np.float64)


def load_prices(data: Path, split: str = "validation"):
    if split not in ("train", "validation", "development", "hidden"):
        raise CourseError(f"Unknown price split: {split}")
    path = data / f"{split}.npz"
    try:
        with np.load(path, allow_pickle=False) as archive:
            if archive.files != ["prices"]:
                raise ValueError("expected only the prices array")
            prices = archive["prices"]
    except (OSError, ValueError, KeyError) as exc:
        raise CourseError(f"Cannot load {path}: {exc}") from exc
    if (
        prices.ndim != 3
        or prices.shape[1:] != (WARMUP + STEPS + 1, CURRENCIES)
        or not len(prices)
        or prices.dtype.kind != "f"
        or prices.dtype.itemsize != 8
        or not np.isfinite(prices).all()
        or not (prices > 0).all()
        or not (prices[:, 0] == 1).all()
    ):
        raise CourseError(f"Invalid price array in {path}")
    return prices.astype(np.float64, copy=False)


def data_fingerprint(data: Path) -> str:
    return fingerprint(file_hashes(data, skip_root_dotfiles=True))


@dataclass
class Account:
    cash: float = 1.0
    currency: int = -1
    units: float = 0.0
    fees: float = 0.0
    turnover: float = 0.0
    forced_closes: int = 0
    steps: int = 0
    bankrupt: bool = False
    cash_step: bool = False

    def holding(self, quote):
        return self.units * float(quote[self.currency]) if self.currency >= 0 else 0.0

    def equity(self, quote):
        return 0.0 if self.bankrupt else self.cash + self.holding(quote)

    def pay(self, volume):
        self.turnover += volume
        fee = FEE * volume
        self.fees += fee
        return fee

    def close(self, holding):
        self.cash += holding - self.pay(abs(holding))
        self.currency, self.units = -1, 0.0

    def mark(self, quote, *, final=False):
        if self.bankrupt:
            return
        holding = self.holding(quote)
        equity = self.cash + holding
        self.cash_step = False
        if equity <= 0.0:
            self.bankrupt = True
            self.cash, self.currency, self.units = 0.0, -1, 0.0
        else:
            if abs(holding) > MAINTENANCE * equity:
                self.forced_closes += 1
                self.cash_step = True
            if (self.cash_step or final) and self.currency >= 0:
                self.close(holding)
                self.bankrupt = self.cash <= 0.0

    def trade(self, quote, signal):
        self.steps += 1
        if self.cash_step:
            return
        target = int(np.argmax(np.abs(signal)))
        peak = signal[target]
        holding = self.holding(quote)
        if abs(peak) <= SIGNAL_THRESHOLD:
            if self.currency >= 0:
                self.close(holding)
            return
        side = 1 if peak > 0 else -1
        if target == self.currency and side * self.units > 0:
            return
        equity = self.cash + holding
        # The two trade legs are disjoint, or have opposite signs in a reversal.
        # Pay f*(old gross + new gross), then invest the remaining equity.
        nominal = (equity - FEE * abs(holding)) / (1 + FEE)
        self.pay(abs(holding) + nominal)
        self.cash = nominal * (1 - side)
        self.currency, self.units = target, side * nominal / float(quote[target])

    def result(self):
        return {
            "status": "bankrupt" if self.bankrupt else "finished",
            "steps": self.steps,
            "final_equity": 0.0 if self.bankrupt else self.cash,
            "fees": self.fees,
            "turnover": self.turnover,
            "forced_closes": self.forced_closes,
        }


def score(mean_equity):
    return 0.0 if mean_equity <= 1 else min(100.0, 100.0 * log(mean_equity) / log(8))


def aggregate(rows):
    equity = np.array([row["final_equity"] for row in rows])
    count = len(equity)
    mean = float(equity.mean())
    radius = float(1.96 * equity.std(ddof=1) / sqrt(count)) if count > 1 else None
    return {
        "episodes": count,
        "equity_sum": float(equity.sum()),
        "mean_final_equity": mean,
        "score": score(mean),
        "median_final_equity": float(np.median(equity)),
        "mean_equity_95_interval": [mean - radius, mean + radius]
        if radius is not None
        else None,
        "bankruptcy_rate": sum(row["status"] == "bankrupt" for row in rows) / count,
        "mean_fees": sum(row["fees"] for row in rows) / count,
        "mean_turnover": sum(row["turnover"] for row in rows) / count,
        "forced_closes": sum(row["forced_closes"] for row in rows),
    }


def play(solution, prices, *, warmup=WARMUP, progress=None, frame=None):
    """Play one synchronous batch. Frames contain adopted quotes and settled state."""
    batch, length, _ = prices.shape
    accounts = [Account() for _ in range(batch)]
    active = np.ones(batch, dtype=bool)
    visible = prices[:, : warmup + 1].copy()
    solution.reset()
    for t in range(warmup, length - 1):
        if not active.any():
            break
        # Passing a copy also protects the retained quote used for terminal rows.
        signals = validate_signal(solution.predict_next(visible.copy()), batch)
        for i in np.flatnonzero(active):
            account = accounts[i]
            forced = account.cash_step
            account.trade(prices[i, t], signals[i])
            if frame:
                frame(
                    t,
                    i,
                    prices[i, t],
                    signals[i],
                    account,
                    "margin cash" if forced else "decision",
                )
        next_quote = np.where(active[:, None], prices[:, t + 1], visible[:, -1])
        visible = next_quote[:, None, :]
        for i in np.flatnonzero(active):
            account = accounts[i]
            closes = account.forced_closes
            final = t + 2 == length
            account.mark(next_quote[i], final=final)
            active[i] = not account.bankrupt
            if frame and (account.bankrupt or final or account.forced_closes != closes):
                if account.bankrupt:
                    event = "bankrupt"
                elif account.forced_closes != closes:
                    event = "margin close"
                else:
                    event = "final close"
                frame(t + 1, i, next_quote[i], None, account, event)
        if progress and ((t - warmup + 1) % 25 == 0 or t + 2 == length or not active.any()):
            progress(t - warmup + 1, length - warmup - 1)
    return [account.result() for account in accounts]


def evaluate(solution, data: Path, split="validation", *, progress=None, batch_size=1):
    prices = load_prices(data, split)
    rows = []
    for start in range(0, len(prices), batch_size):

        def step(done, total):
            progress(
                {"case": start + 1, "cases": len(prices), "step": done, "steps": total}
            )

        results = play(
            solution,
            prices[start : start + batch_size],
            progress=step if progress else None,
        )
        for row in results:
            rows.append(row)
            if progress:
                progress({"case": len(rows), "cases": len(prices), "metrics": row})
    return aggregate(rows)
