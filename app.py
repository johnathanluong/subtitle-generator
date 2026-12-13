import os
import re
import time
from pathlib import Path
import sys

from PySide6.QtCore import QThread, Signal, Qt, QTimer
from PySide6.QtWidgets import (QDialog, QPlainTextEdit, QTabWidget, QApplication, QComboBox, QFileDialog, QHBoxLayout,
                               QLabel, QProgressBar, QListWidget, QMessageBox, QPushButton,
                               QVBoxLayout, QWidget)
import engine
import amd
import diagnostics
import benchmark
import plamo


class Batch(QThread):
    status = Signal(int, str)

    result = Signal(str, str)
    snapshot = Signal(str)

    def run(self):
        stop = self.isInterruptionRequested
        def note(msg):
            self.status.emit(-1, msg)
        debug = diagnostics.Report(self.device, self.snapshot.emit)
        self.comparison = None
        stage = "XXL setup"
        try:
            exe = engine.executable()
            if not exe:
                engine.install(note, stop)
                exe = engine.executable()
            if self.device == "amd":
                debug.add(amd.VERSION)
                stage = "AMD runtime preparation"
                def setup_note(msg):
                    if " MB" not in msg:
                        debug.add(msg)
                    note(msg)
                exe = amd.prepare(exe, setup_note, stop)
                debug.add("Isolated runtime ready")
                stage = "HIP device check"
                note(stage)
                diagnostics.probe(exe, debug)

            debug.add(f"Preset {self.preset} · output {self.mode}")
            languages = ("en",) if self.mode == "en" else ("ja", "en")
            if self.benchmark:
                stage = "Benchmark"
                self.comparison = benchmark.run(self.files[0], exe, self.device, languages, note, stop, debug)
                summary = f"Benchmark · {len(self.comparison[1])}/3 presets completed"
            elif self.testing:
                stage = "GPU test"
                amd.test_clip(self.files[0], exe, note, stop, debug, self.preset)
                summary = "AMD GPU confirmed · Both passes completed on the sample"
            else:
                stage = "Generation"
                if self.mode == "plamo":
                    languages = ("ja",)
                failed = engine.queue(self.files, exe, self.device, self.preset, languages,
                                      self.status.emit, note, stop, debug)
                if self.mode == "plamo":
                    stage = "PLaMo translation"
                    plamo.run(self.files, failed, self.status.emit, note, stop, debug)
                summary = f"Queue finished · {len(failed)} failed · See diagnostics"
        except InterruptedError:
            summary = "Stopped"
        except Exception as exc:
            summary = f"{stage} failed · {type(exc).__name__} · See diagnostics"
            debug.add(diagnostics.setup_failure(exc))
        debug.add(summary)
        self.result.emit(summary, debug.text())


class Window(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Subtitle Generator")
        self.resize(770, 540)
        self.setAcceptDrops(True)
        self.files = []
        self.worker = Batch(self)
        self.worker.status.connect(self.update_status)
        self.worker.finished.connect(self.finished)
        self.worker.result.connect(self.show_result)
        self.snapshot = ""
        self.worker.snapshot.connect(self.update_report)
        self.last_report = ""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 24, 24, 24)
        layout.setSpacing(14)
        layout.addWidget(QLabel("<h2>Japanese → English</h2>Faster Whisper XXL · Large-v3"))
        settings = QHBoxLayout()
        self.preset = QComboBox()
        self.preset.addItems(list(engine.PRESETS))
        self.preset.setCurrentText("Balanced")
        self.output = QComboBox()
        self.output.addItem("Japanese + English", "both")
        self.output.addItem("English only", "en")
        self.output.addItem("Japanese + English · PLaMo (Vulkan)", "plamo")
        settings.addWidget(QLabel("Preset"))
        settings.addWidget(self.preset)
        settings.addWidget(QLabel("Output"))
        settings.addWidget(self.output)
        settings.addStretch()
        self.bench = QPushButton("Benchmark")
        self.bench.clicked.connect(lambda: self.toggle(benchmarking=True))
        settings.addWidget(self.bench)
        layout.addLayout(settings)
        actions = QHBoxLayout()
        self.add = QPushButton("＋ Add videos")
        self.add.clicked.connect(self.choose)
        actions.addWidget(self.add)
        actions.addWidget(QLabel("or drop files here"))
        actions.addStretch()
        self.clear = QPushButton("Clear queue")
        self.clear.clicked.connect(self.reset)
        actions.addWidget(self.clear)
        layout.addLayout(actions)
        self.queue = QListWidget()
        self.queue.itemDoubleClicked.connect(
            lambda item: os.startfile(self.files[self.queue.row(item)].parent))
        layout.addWidget(self.queue)
        self.note = QLabel("SRT files save beside each video. Double-click a row to open its folder.")
        self.note.setWordWrap(True)
        self.note.setTextFormat(Qt.PlainText)
        layout.addWidget(self.note)
        self.bar = QProgressBar()
        self.bar.hide()
        layout.addWidget(self.bar)
        self.elapsed = QLabel()
        self.elapsed.hide()
        layout.addWidget(self.elapsed)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        controls = QHBoxLayout()
        self.mode = QComboBox()
        self.mode.addItem("Choose processing device", None)
        self.mode.addItem("CPU · compatible test mode", "cpu")
        self.mode.addItem("NVIDIA CUDA", "cuda")
        self.mode.addItem("AMD ROCm · experimental", "amd")
        self.test = QPushButton("Test AMD GPU")
        self.test.clicked.connect(lambda: self.toggle(True))
        self.details = QPushButton("Diagnostics")
        self.details.setEnabled(False)
        self.details.clicked.connect(self.diagnostics)
        actions.insertWidget(3, self.test)
        actions.insertWidget(4, self.details)
        controls.addWidget(self.mode)
        controls.addStretch()
        self.start = QPushButton("Generate subtitles")
        self.start.setStyleSheet("background:#5054d6;color:white;padding:12px 18px;border-radius:7px")
        self.start.clicked.connect(self.toggle)
        controls.addWidget(self.start)
        layout.addLayout(controls)
        self.setStyleSheet("QWidget{font: 11pt 'Segoe UI'} QListWidget::item{padding:10px}")

    def choose(self):
        names, _ = QFileDialog.getOpenFileNames(self, "Add videos", "",
                                                "Videos (*.mp4 *.mkv *.avi *.mov *.webm *.m4v *.ts *.wmv)")
        self.enqueue(names)

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls() and not self.worker.isRunning():
            event.acceptProposedAction()

    def dropEvent(self, event):
        self.enqueue(url.toLocalFile() for url in event.mimeData().urls())

    def enqueue(self, names):
        if self.worker.isRunning():
            return
        for name in names:
            path = Path(name)
            if path.is_file() and path not in self.files:
                self.files.append(path)
                self.queue.addItem(path.name + "    ·    Ready")
                self.queue.item(len(self.files)-1).setToolTip(str(path))

    def reset(self):
        self.files.clear()
        self.queue.clear()

    def update_report(self, text):
        self.snapshot = text
        if self.timer.isActive():
            self.tick()

    def tick(self):
        now = time.monotonic()
        elapsed = int(now - self.started)
        quiet = int(now - self.changed)
        label = f"Elapsed {elapsed//60:02}:{elapsed%60:02} · Last progress update {quiet}s ago"
        if quiet >= 90:
            label += " · No recent update. Check Task Manager."
        self.elapsed.setText(label)
        self.last_report = self.snapshot + "\n" + self.note.text() + "\n" + label

    def update_status(self, i, msg):
        if i < 0:
            if self.note.text() != msg:
                self.changed = time.monotonic()
            self.note.setText(msg)
            match = re.search(r"(\d+)%$", msg)
            self.bar.setRange(0, 100 if match else 0)
            if match:
                self.bar.setValue(int(match[1]))
        else:
            item = self.queue.item(i)
            item.setText(self.files[i].name + "    ·    " + msg.splitlines()[0][:80] if msg else "Failed")
            item.setToolTip(str(self.files[i]) + "\n" + msg)
            self.queue.scrollToItem(item)

    def show_result(self, summary, report):
        self.timer.stop()
        self.bar.hide()
        self.elapsed.setText(f"Total time {int(time.monotonic()-self.started)}s")
        self.last_report = report
        self.details.setEnabled(True)
        self.note.setText(summary)
        if self.worker.comparison:
            self.compare()
        elif self.worker.testing or self.worker.benchmark:
            self.diagnostics()

    def compare(self):
        summary, samples = self.worker.comparison
        dialog = QDialog(self)
        dialog.setWindowTitle("Benchmark · first video · local results")
        dialog.resize(740, 570)
        layout = QVBoxLayout(dialog)
        tabs = QTabWidget()
        layout.addWidget(tabs)
        def add(label, text):
            view = QPlainTextEdit()
            view.setReadOnly(True)
            view.setPlainText(text)
            tabs.addTab(view, label)
        add("Results", summary)
        for preset, data in samples.items():
            add(preset, "\n\n".join(lang.upper()+"\n"+text for lang, text in data.items()))
        copy = QPushButton("Copy report without subtitles")
        copy.clicked.connect(lambda: QApplication.clipboard().setText(self.last_report))
        layout.addWidget(copy)
        dialog.exec()

    def diagnostics(self):
        box = QMessageBox(self)
        box.setWindowTitle("Diagnostics · local only")
        box.setTextFormat(Qt.PlainText)
        box.setText(self.last_report[-1800:])
        box.setTextInteractionFlags(Qt.TextSelectableByMouse)
        copy = box.addButton("Copy report", QMessageBox.ActionRole)
        box.addButton(QMessageBox.Close)
        box.exec()
        if box.clickedButton() == copy:
            QApplication.clipboard().setText(self.last_report)

    def toggle(self, testing=False, benchmarking=False):
        if self.worker.isRunning():
            self.worker.requestInterruption()
            self.start.setText("Stopping…")
            self.start.setEnabled(False)
            return
        if testing:
            self.mode.setCurrentIndex(self.mode.findData("amd"))
        if not self.files or not self.mode.currentData():
            self.note.setText("Add a video with speech at the start, then test AMD or choose a device.")
            return
        if benchmarking:
            passes = "English only" if self.output.currentData() == "en" else "Japanese and English"
            if QMessageBox.question(self, "Compare all three Whisper presets",
                    f"Run {passes} on the first 30 seconds of the first video? "
                    "Choose a clip with clear speech. This may take several minutes. "
                    "The benchmark uses direct Whisper translation and leaves existing files untouched.") != QMessageBox.Yes:
                return
        elif not testing and self.output.currentData() == "plamo" and not plamo.ready():
            if QMessageBox.question(self, "Optional PLaMo 3 Translate 8B",
                    'Download 5.32 GB of model and Vulkan runtime files? Review the '
                    '<a href="https://huggingface.co/pfnet/plamo-3-translate-8b-GGUF">PLaMo Community License</a> '
                    'before proceeding. Existing Japanese SRTs will be reused.') != QMessageBox.Yes:
                return
        if not engine.executable() and QMessageBox.question(
                self, "First run", "Download and run Faster Whisper XXL from Purfview on GitHub "
                "and let it fetch Large-v3? Downloads total about 4.5 GB.") != QMessageBox.Yes:
            return
        if self.mode.currentData() == "amd" and not amd.DEST.exists():
            if QMessageBox.question(self, "Experimental AMD runtime",
                    "Download 1.32 GB from OpenNMT and AMD and create an isolated copy of XXL? "
                    "Allow 10 GB extra free space. No driver changes. The GPU test uses the first "
                    "30 seconds of the first video and discards test subtitles.") != QMessageBox.Yes:
                return
        self.worker.testing = testing
        self.worker.benchmark = benchmarking
        self.worker.preset = self.preset.currentText()
        self.worker.mode = self.output.currentData()
        self.details.setEnabled(True)
        self.snapshot = ""
        self.started = self.changed = time.monotonic()
        self.note.setText("Checking runtime and device")
        self.bar.setRange(0, 0)
        self.bar.show()
        self.elapsed.show()
        self.tick()
        self.timer.start(1000)
        for widget in (self.preset, self.output, self.bench, self.test, self.mode, self.clear, self.add):
            widget.setEnabled(False)
        self.start.setText("Stop queue")
        self.worker.files = self.files.copy()
        self.worker.device = self.mode.currentData()
        self.worker.start()

    def finished(self):
        for widget in (self.preset, self.output, self.bench, self.test, self.mode, self.clear, self.add, self.start):
            widget.setEnabled(True)
        self.start.setText("Generate subtitles")

    def closeEvent(self, event):
        if self.worker.isRunning():
            self.worker.requestInterruption()
            self.note.setText("Stopping. Close again once the queue stops.")
            event.ignore()
        else:
            event.accept()


if __name__ == "__main__":
    if "--check-amd-setup" in sys.argv:
        def log_setup(msg):
            if " MB" not in msg:
                with (engine.ROOT / "setup-check.log").open("a", encoding="utf-8") as log:
                    print(msg, file=log)
        try:
            amd.prepare(engine.executable(), log_setup, lambda: False)
        except Exception as exc:
            log_setup(diagnostics.setup_failure(exc))
            sys.exit(1)
        sys.exit(0)
    if len(sys.argv) == 4 and sys.argv[1] == "--hip-probe":
        sys.exit(diagnostics.hip_probe(Path(sys.argv[2]), Path(sys.argv[3])))
    app = QApplication(sys.argv)
    window = Window()
    window.show()
    if "--smoke" in sys.argv:
        app.processEvents()
        window.enqueue([engine.ROOT / "README.md"])
        window.started = window.changed = time.monotonic()
        window.update_status(-1, "Transcribing Japanese · 42%")
        window.tick()
        if window.preset.currentText() != "Balanced" or window.output.count() != 3:
            sys.exit(1)
        if window.queue.count() != 1 or window.bar.value() != 42:
            sys.exit(1)
        (engine.ROOT / "smoke.ok").touch()
    else:
        sys.exit(app.exec())
