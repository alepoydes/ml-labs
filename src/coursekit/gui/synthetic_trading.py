"""Public market episode inspection, using calculated or recorded account frames."""

from pathlib import Path
from threading import Event

from filelock import FileLock
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import Slot
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from coursekit import resources
from coursekit.gui.common import Job, Notice, SolutionPath, heading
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
        self.quote, self.signals = QLabel(), QLabel()
        self.quote.setWordWrap(True)
        self.signals.setWordWrap(True)
        self.signals.setMinimumHeight(44)
        self.message = Notice()
        layout = QVBoxLayout(self)
        layout.addWidget(
            heading(
                "Easy Money or Death by Overfitting",
                "Inspect prices and replay a public trading episode.",
            )
        )
        layout.addLayout(controls)
        layout.addWidget(self.canvas, 1)
        layout.addWidget(self.playback)
        layout.addWidget(self.quote)
        layout.addWidget(self.signals)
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

        def run():
            spec = resources.manifest(project / "labs" / LAB / "resources.toml")
            with FileLock(str(data / ".update.lock"), timeout=0):
                resources.ready(data, spec)
                prices = load_prices(data)
            if self.cancel.is_set():
                return None
            selected = prices[episode : episode + 1]
            frames = (
                []
                if solution is None
                else record_run(solution, device, selected, self.cancel)
            )
            return (
                (len(prices), selected[0], frames, episode) if frames is not None else None
            )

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
            count, prices, frames, episode = job.value
            self.episode.setMaximum(count)
            self.prices, self.frames = prices, frames
            self.prices_plot.clear()
            self.equity_plot.clear()
            self.prices_plot.plot(prices, linewidth=0.9)
            self.prices_plot.axvline(WARMUP, color="grey", linestyle="--")
            self.prices_plot.set_ylabel("Price")
            self.prices_plot.legend([f"Currency {i}" for i in range(1, 7)], ncols=3)
            self.equity_plot.set_ylabel("Equity")
            self.equity_plot.set_xlabel("Quote index")
            if frames:
                self.equity_plot.plot(
                    [row[0] for row in frames], [row[3] for row in frames]
                )
                for step, event, _, equity, *_ in frames:
                    if event in {"margin close", "final close", "bankrupt"}:
                        self.equity_plot.scatter(step, equity, color="tab:red", zorder=3)
            self.cursor = self.prices_plot.axvline(0, color="black", linewidth=1)
            self.equity_cursor = self.equity_plot.axvline(0, color="black", linewidth=1)
            self.playback.slider.setValue(0)
            self.playback.set_frames(len(frames) or len(prices), 0.10)
            self.message.setText(f"Validation episode {episode + 1}")
            self.render()
        except Exception as exc:
            self.message.setText(str(exc))

    @Slot()
    def render(self):
        if not hasattr(self, "prices"):
            return
        index = self.playback.slider.value()
        frame = self.frames[index] if self.frames and index < len(self.frames) else None
        step = frame[0] if frame else min(index, len(self.prices) - 1)
        for cursor in (self.cursor, self.equity_cursor):
            cursor.set_xdata([step, step])
        self.playback.label.setText(f"Quote {step}")
        self.quote.setText(
            f"Prices    {'  /  '.join(f'{v:.5f}' for v in self.prices[step])}"
        )
        if frame:
            _, event, signals, equity, currency, units, fees = frame
            position = (
                "cash"
                if currency < 0
                else f"{'long' if units > 0 else 'short'} currency {currency + 1}"
            )
            output = (
                "  /  ".join(f"{v:+.6g}" for v in signals) if signals is not None else "—"
            )
            self.signals.setText(
                f"{event.title()} · {position} · equity {equity:.5f} · fees paid {fees:.5f}\nSignals    {output}"
            )
        else:
            self.signals.clear()
        self.canvas.draw_idle()
