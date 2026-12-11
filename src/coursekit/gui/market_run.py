"""Run a local market model outside the viewer so its execution can be stopped."""

import multiprocessing
import os
import signal
import traceback


def record(connection, path, device, prices):
    if os.name == "posix":
        os.setsid()
    try:
        from coursekit.labs.synthetic_trading import play
        from coursekit.training import load_solution

        frames = []

        def capture(step, _, quote, signals, account, event):
            frames.append(
                (
                    step,
                    event,
                    None if signals is None else signals.tolist(),
                    account.equity(quote),
                    account.currency,
                    account.units,
                    account.fees,
                )
            )

        play(load_solution(path, device=device), prices, frame=capture)
        connection.send((frames, None))
    except BaseException:
        connection.send((None, traceback.format_exc()))
    finally:
        connection.close()


def run(path, device, prices, cancel):
    context = multiprocessing.get_context("spawn")
    receive, send = context.Pipe(duplex=False)
    process = context.Process(target=record, args=(send, path, device, prices))
    try:
        process.start()
        send.close()
        while not cancel.is_set():
            if receive.poll(0.05):
                frames, error = receive.recv()
                if error:
                    raise RuntimeError(error)
                return frames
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
