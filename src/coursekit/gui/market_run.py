"""Run a local market model outside the viewer so its execution can be stopped."""

import multiprocessing
import os
import signal
import traceback
from dataclasses import dataclass

import numpy as np

from coursekit.common import CourseError
from coursekit.inspection import debug_snapshot, load_identified_solution
from coursekit.labs.synthetic_trading import FEE, WARMUP, play

CURRENCY_NAMES = ("Compute", "Attention", "Will", "Credit", "Time", "Sleep")
CASH_NAME = "Patience"
DEBUG_BYTES = 16 * 1024


@dataclass(frozen=True)
class Fill:
    currency: int
    change: float
    fee: float


@dataclass(frozen=True)
class MarketFrame:
    quote: int
    event: str
    signals: tuple[float, ...] | None
    equity: float
    currency: int
    units: float
    fees: float
    fills: tuple[Fill, ...]
    debug: dict
    debug_error: str = ""


def record_episode(solution, prices, *, diagnostics=True, warmup=WARMUP):
    """Snapshot broker fills and optional model diagnostics for one local replay."""
    frames = []
    old_currency, old_units, forced_closes = -1, 0.0, 0

    def capture(step, row, quote, signals, account, event):
        nonlocal old_currency, old_units, forced_closes
        fills = ()
        before, after = (old_currency, old_units), (account.currency, account.units)
        # A wiped-out position is an accounting event. Liquidation still executes
        # a closing leg if the fee itself takes the account below zero.
        if before != after and (
            event != "bankrupt" or account.forced_closes > forced_closes
        ):
            fills = tuple(
                Fill(currency, change, FEE * abs(change * float(quote[currency])))
                for currency, change in ((old_currency, -old_units), after)
                if currency >= 0
            )
        old_currency, old_units = after
        forced_closes = account.forced_closes
        values = tuple(signals.tolist()) if signals is not None else None
        debug, error = {}, ""
        if diagnostics and values is not None:
            try:
                snapshot = debug_snapshot(solution, int(row))
                size = sum(
                    len(name.encode("utf-8", errors="replace"))
                    + (
                        value.nbytes
                        if isinstance(value, np.ndarray)
                        else len(value.encode("utf-8", errors="replace"))
                        if isinstance(value, str)
                        else 16
                    )
                    for name, value in snapshot.items()
                )
                if size > DEBUG_BYTES:
                    raise CourseError("Market debug data exceeds 16 KiB for one decision.")
                debug = snapshot
            except Exception as exc:
                error = str(exc)[:280] or type(exc).__name__
        frames.append(
            MarketFrame(
                step,
                event,
                values,
                account.equity(quote),
                *after,
                account.fees,
                fills,
                debug,
                error,
            )
        )

    if len(prices) != 1:
        raise CourseError("Record one market episode at a time.")
    play(solution, prices, frame=capture, warmup=warmup)
    return frames


def record(connection, path, device, prices, diagnostics):
    if os.name == "posix":
        os.setsid()
    try:
        model, identity = load_identified_solution(path, device=device)
        frames = record_episode(model, prices, diagnostics=diagnostics)
        connection.send(((frames, identity), None))
    except BaseException:
        connection.send((None, traceback.format_exc()))
    finally:
        connection.close()


def run(path, device, prices, cancel, *, diagnostics=True):
    context = multiprocessing.get_context("spawn")
    receive, send = context.Pipe(duplex=False)
    process = context.Process(target=record, args=(send, path, device, prices, diagnostics))
    try:
        process.start()
        send.close()
        while not cancel.is_set():
            if receive.poll(0.05):
                recording, error = receive.recv()
                if error:
                    raise RuntimeError(error)
                return recording
        return None
    finally:
        send.close()
        receive.close()
        if process.pid is not None:
            if os.name == "posix":
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            if process.is_alive():
                process.kill()
            process.join()
            process.close()
