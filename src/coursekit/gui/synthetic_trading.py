"""Public market episode inspection, using calculated or recorded account frames."""

from bisect import bisect_left, bisect_right
from pathlib import Path
from threading import Event

import numpy as np
from filelock import FileLock
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import Qt, Slot
from PySide6.QtWidgets import (
    QCheckBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from coursekit import resources
from coursekit.gui.common import Job, Notice, SolutionPath, heading
from coursekit.gui.market_run import CASH_NAME, CURRENCY_NAMES
from coursekit.gui.market_run import run as record_run
from coursekit.gui.playback import Playback
from coursekit.labs.synthetic_trading import WARMUP, load_prices

LAB = "synthetic_trading"


class MarketPage(QWidget):
    def __init__(self, project, device):
        super().__init__()
        self.project, self.device = project.resolve(), device
        self.job = None
        self.cancel = Event()
        self.frames = []
        self.trades = []
        self.chooser = SolutionPath(project, LAB)
        self.episode = QSpinBox()
        self.episode.setRange(1, 1)
        self.preview = QPushButton("Load prices")
        self.preview.clicked.connect(self.preview_prices)
        self.run_button = QPushButton("Record episode")
        self.run_button.clicked.connect(self.run_episode)
        self.stop_button = QPushButton("Stop")
        self.stop_button.setEnabled(False)
        self.stop_button.clicked.connect(self.stop)
        controls = QHBoxLayout()
        for widget in (
            QLabel("Validation episode"),
            self.episode,
            self.preview,
            self.run_button,
            self.stop_button,
        ):
            controls.addWidget(widget)
        controls.addWidget(self.chooser, 1)
        self.figure = Figure(layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.prices_plot, self.equity_plot = self.figure.subplots(
            2, 1, sharex=True, gridspec_kw={"height_ratios": [2, 1]}
        )
        self.playback = Playback()
        self.playback.control.hide()
        self.playback.changed.connect(self.render)
        self.previous_trade = QPushButton("‹ Trade", enabled=False)
        self.next_trade = QPushButton("Trade ›", enabled=False)
        for button, label in (
            (self.previous_trade, "Previous trade"),
            (self.next_trade, "Next trade"),
        ):
            button.setAccessibleName(label)
            button.setToolTip(label)
        self.previous_trade.clicked.connect(lambda: self.jump_trade(-1))
        self.next_trade.clicked.connect(lambda: self.jump_trade(1))
        self.show_debug = QPushButton("Model diagnostics", checkable=True)
        playback_row = QHBoxLayout()
        playback_row.addWidget(self.playback, 1)
        for widget in (self.previous_trade, self.next_trade, self.show_debug):
            playback_row.addWidget(widget)

        quotes = QGridLayout()
        quotes.addWidget(QLabel("Prices"), 1, 0)
        quotes.addWidget(QLabel("Signals"), 2, 0)
        self.price_values, self.signal_values = [], []
        for column, name in enumerate(CURRENCY_NAMES, start=1):
            quotes.addWidget(QLabel(name), 0, column)
            for row, values in ((1, self.price_values), (2, self.signal_values)):
                value = QLabel("—")
                quotes.addWidget(value, row, column)
                values.append(value)
            quotes.setColumnStretch(column, 1)

        self.account, self.fills, self.comment = (QLabel() for _ in range(3))
        for label in (self.account, self.fills, self.comment):
            label.setTextFormat(Qt.TextFormat.PlainText)
            label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            label.setMinimumHeight(label.fontMetrics().lineSpacing())
        self.fills.hide()
        self.comment.hide()
        self.debug_values = QPlainTextEdit(readOnly=True)
        self.debug_values.setPlaceholderText("No debug fields at this frame.")
        self.collect_debug = QCheckBox("Capture debug() on the next run", checked=True)
        debug_panel = QWidget()
        debug_layout = QVBoxLayout(debug_panel)
        debug_layout.setContentsMargins(0, 0, 0, 0)
        debug_layout.addWidget(self.collect_debug)
        debug_layout.addWidget(self.debug_values, 1)
        charts = QSplitter()
        charts.addWidget(self.canvas)
        charts.addWidget(debug_panel)
        charts.setStretchFactor(0, 1)
        charts.setStretchFactor(1, 0)
        debug_panel.hide()
        self.show_debug.toggled.connect(debug_panel.setVisible)

        self.recording_label = QLabel()
        self.recording_label.setTextFormat(Qt.TextFormat.PlainText)
        self.recording_label.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed
        )
        self.recording_label.hide()
        self.message = Notice()
        layout = QVBoxLayout(self)
        layout.addWidget(
            heading(
                "Easy Money or Death by Overfitting",
                "Inspect prices and replay a public trading episode.",
            )
        )
        layout.addLayout(controls)
        layout.addWidget(self.recording_label)
        layout.addWidget(charts, 1)
        layout.addLayout(playback_row)
        layout.addLayout(quotes)
        for label in (self.account, self.fills, self.comment):
            layout.addWidget(label)
        layout.addWidget(self.message)

    def preview_prices(self):
        self.start(None)

    def run_episode(self):
        self.start(Path(self.chooser.path.text()).resolve())

    def stop(self):
        if self.job is not None:
            self.job.stopping = True
            self.cancel.set()

    def start(self, solution):
        if self.job is not None:
            return
        data = self.project / "data" / LAB
        episode = self.episode.value() - 1
        self.playback.pause()
        self.preview.setEnabled(False)
        self.run_button.setEnabled(False)
        self.cancel.clear()
        self.stop_button.setEnabled(True)
        self.message.setText("Reading public validation data…")
        device, project = self.device, self.project
        diagnostics = self.collect_debug.isChecked()

        def run():
            spec = resources.manifest(project / "labs" / LAB / "resources.toml")
            with FileLock(str(data / ".update.lock"), timeout=0):
                resources.ready(data, spec)
                prices = load_prices(data)
            if self.cancel.is_set():
                return None
            selected = prices[episode : episode + 1]
            frames, identity = [], None
            if solution is not None:
                recording = record_run(
                    solution, device, selected, self.cancel, diagnostics=diagnostics
                )
                if recording is None:
                    return None
                frames, identity = recording
            return len(prices), selected[0], frames, episode, identity

        self.job = Job(run, self)
        self.job.finished.connect(self.finished)
        self.job.start()

    @Slot()
    def finished(self):
        job = self.sender()
        if job is not self.job:
            return
        self.job = None
        job.deleteLater()
        self.preview.setEnabled(True)
        self.run_button.setEnabled(True)
        self.stop_button.setEnabled(False)
        if self.cancel.is_set():
            self.message.setText("Stopped")
            return
        if job.error:
            self.message.setText(job.error)
            return
        try:
            count, prices, frames, episode, identity = job.value
            self.episode.setMaximum(count)
            self.prices, self.frames = prices, frames
            self.trades = [index for index, frame in enumerate(frames) if frame.fills]
            self.fills.setVisible(bool(self.trades))
            self.comment.setVisible(
                any(isinstance(frame.debug.get("comment"), str) for frame in frames)
            )
            self.prices_plot.clear()
            self.equity_plot.clear()
            self.prices_plot.plot(prices, linewidth=0.9)
            self.prices_plot.axvline(WARMUP, color="grey", linestyle="--")
            self.prices_plot.set_ylabel("Price")
            self.prices_plot.legend(CURRENCY_NAMES, ncols=3)
            self.equity_plot.set_ylabel("Equity")
            self.equity_plot.set_xlabel("Quote index")
            if frames:
                self.equity_plot.plot(
                    [frame.quote for frame in frames], [frame.equity for frame in frames]
                )
                for selected, color, size in (
                    (
                        [frames[i] for i in self.trades if frames[i].event == "decision"],
                        "tab:blue",
                        8,
                    ),
                    (
                        [
                            frame
                            for frame in frames
                            if frame.event in {"margin close", "final close", "bankrupt"}
                        ],
                        "tab:red",
                        25,
                    ),
                ):
                    if selected:
                        self.equity_plot.scatter(
                            [frame.quote for frame in selected],
                            [frame.equity for frame in selected],
                            color=color,
                            s=size,
                            zorder=3,
                        )
            self.cursor = self.prices_plot.axvline(0, color="black", linewidth=1)
            self.equity_cursor = self.equity_plot.axvline(0, color="black", linewidth=1)
            self.playback.slider.setValue(0)
            self.playback.set_frames(len(frames) or len(prices), 0.10)
            self.recording_label.setText(
                f"Recording · validation episode {episode + 1} · {identity['name']} · {identity['version'][:12]}"
                if identity
                else f"Price preview · validation episode {episode + 1}"
            )
            self.recording_label.setToolTip(identity["path"] if identity else "")
            self.recording_label.show()
            self.message.setText("")
            self.render()
        except Exception as exc:
            self.message.setText(str(exc))

    def jump_trade(self, direction):
        index = self.playback.slider.value()
        previous = bisect_left(self.trades, index) - 1
        following = bisect_right(self.trades, index)
        target = previous if direction < 0 else following
        if 0 <= target < len(self.trades):
            self.playback.step(self.trades[target] - index)

    @Slot()
    def render(self):
        if not hasattr(self, "prices"):
            return
        index = self.playback.slider.value()
        frame = self.frames[index] if self.frames and index < len(self.frames) else None
        step = frame.quote if frame else min(index, len(self.prices) - 1)
        self.previous_trade.setEnabled(bisect_left(self.trades, index) > 0)
        self.next_trade.setEnabled(bisect_right(self.trades, index) < len(self.trades))
        for cursor in (self.cursor, self.equity_cursor):
            cursor.set_xdata([step, step])
        self.playback.label.setText(f"Quote {step}")
        for label, value in zip(self.price_values, self.prices[step], strict=True):
            label.setText(f"{value:.5f}")
        signals = (
            frame.signals
            if frame and frame.signals is not None
            else (None,) * len(CURRENCY_NAMES)
        )
        for label, value in zip(self.signal_values, signals, strict=True):
            label.setText(f"{value:+.4g}" if value is not None else "—")
        self.render_account(frame)
        self.canvas.draw_idle()

    def render_account(self, frame):
        status, fills, comment, debug = "", "", "", ""
        if frame is not None:
            if frame.event == "bankrupt":
                phrase = "Bankrupt"
            elif frame.event == "margin close":
                phrase = f"Forced close · Back to {CASH_NAME}."
            elif frame.event == "final close":
                phrase = f"Final settlement · {CASH_NAME}"
            elif frame.event == "margin cash":
                phrase = f"Margin pause · Holding {CASH_NAME}."
            elif frame.currency < 0:
                phrase = f"I’m holding on to {CASH_NAME}."
            else:
                name = CURRENCY_NAMES[frame.currency]
                if frame.fills:
                    phrase = (
                        f"I’m buying {name}."
                        if frame.units > 0
                        else f"I’m short on {name}."
                    )
                else:
                    phrase = f"Holding {'long' if frame.units > 0 else 'short'} {name}."
            status = (
                f"{phrase}   ·   Equity {frame.equity:.5f}   ·   Fees paid {frame.fees:.5f}"
            )
            fills = "   /   ".join(
                f"{'Buy' if leg.change > 0 else 'Sell'} {abs(leg.change):.6g} "
                f"{CURRENCY_NAMES[leg.currency]} · fee {leg.fee:.6g}"
                for leg in frame.fills
            )
            note = frame.debug.get("comment")
            if isinstance(note, str) and note.strip():
                comment = note.strip()
            debug = "\n".join(
                f"{name} = {np.array2string(value) if isinstance(value, np.ndarray) else value}"
                for name, value in frame.debug.items()
            )
            if frame.debug_error:
                debug = f"Could not capture debug() · {frame.debug_error}"
        self.account.setText(status)
        self.fills.setText(fills)
        self.fills.setToolTip(fills)
        self.comment.setText(f"Model · {comment.splitlines()[0]}" if comment else "")
        self.comment.setToolTip(comment)
        if debug != self.debug_values.toPlainText():
            self.debug_values.setPlainText(debug)
