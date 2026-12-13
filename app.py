import os
import re
import time
from pathlib import Path
import sys

from PySide6.QtCore import QThread, Signal, Qt, QTimer
from PySide6.QtWidgets import (QDialogButtonBox, QLineEdit, QSpinBox, QFormLayout, QCheckBox, QDialog, QPlainTextEdit, QTabWidget, QApplication, QComboBox, QFileDialog, QHBoxLayout,
                               QLabel, QProgressBar, QListWidget, QMessageBox, QPushButton,
                               QVBoxLayout, QWidget)
import engine
import amd
import diagnostics
import benchmark
import plamo
import subtitles
import segments
import pipeline
import model_benchmark
import speech_runtime


class Batch(QThread):
    status = Signal(int, str)

    result = Signal(str, str)
    snapshot = Signal(str)

    def run(self):
        stop = self.isInterruptionRequested
        def note(msg):
            self.status.emit(-1, msg)
        debug = diagnostics.Report("speech.cpp Vulkan" if self.model else self.device, self.snapshot.emit)
        self.comparison = None
        stage = "XXL setup"
        try:
            def prepare_whisper():
                nonlocal stage
                stage = "XXL setup"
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
                    stage = "HIP device check"
                    note(stage)
                    diagnostics.probe(exe, debug)
                return exe, self.device

            exe = prepare_whisper()[0] if self.need_xxl and not self.model else None
            label = self.model.label if self.model else f"XXL Large-v3 · {self.preset}"
            debug.add(f"{self.profile.code} · {label} · output {self.mode}")
            languages = ("en",) if self.mode == "en" else ("ja", "en")
            if self.model and self.benchmark:
                stage = "Model benchmark"
                self.comparison = model_benchmark.run(
                    self.files[0], self.profile, note, stop, debug, **self.options,
                    whisper=prepare_whisper if self.need_xxl else None)
                count = len(self.comparison[1])
                total = len(self.profile.models) + int(self.need_xxl)
                summary = f"Benchmark · {count}/{total} models completed"
            elif self.model:
                stage = "Speech generation"
                failed = pipeline.generate(self.files, self.profile, self.model,
                                           self.profile.translations.get(self.mode),
                                           self.status.emit, note, stop, debug)
                summary = f"Queue finished · {len(failed)} failed · See diagnostics"
            elif self.benchmark:
                stage = "Benchmark"
                self.comparison = benchmark.run(self.files[0], exe, self.device, languages, note, stop, debug, **self.options)
                summary = f"Benchmark · {len(set(self.comparison[1]) & set(engine.PRESETS))}/3 presets completed"
            elif self.testing:
                stage = "GPU test"
                amd.test_clip(self.files[0], exe, note, stop, debug, self.preset)
                summary = "AMD GPU confirmed · Both passes completed on the sample"
            else:
                stage = "Generation"
                if self.mode == "plamo":
                    languages = ("ja",)
                targets = self.files
                if self.segmented:
                    stage = "Short segments"
                    failed = segments.queue(self.files, exe, self.device, self.preset, self.mode,
                                            languages, self.status.emit, note, stop, debug)
                    targets = [segments.output_for(v) for v in self.files]
                else:
                    failed = engine.queue(self.files, exe, self.device, self.preset, languages,
                                          self.status.emit, note, stop, debug)
                if self.mode == "plamo":
                    stage = "PLaMo translation"
                    plamo.run(targets, failed, self.status.emit, note, stop, debug)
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
        models = QHBoxLayout()
        self.source = QComboBox()
        for code, profile in pipeline.PROFILES.items():
            self.source.addItem(profile.name, code)
        self.recognizer = QComboBox()
        models.addWidget(QLabel("Spoken language"))
        models.addWidget(self.source)
        models.addWidget(QLabel("Transcription"))
        models.addWidget(self.recognizer, 1)
        layout.addLayout(models)
        settings = QHBoxLayout()
        self.preset = QComboBox()
        self.preset.addItems(list(engine.PRESETS))
        self.preset.setCurrentText("Balanced")
        self.output = QComboBox()
        self.preset_label = QLabel("Preset")
        settings.addWidget(self.preset_label)
        settings.addWidget(self.preset)
        settings.addWidget(QLabel("Output"))
        settings.addWidget(self.output)
        settings.addStretch()
        self.bench = QPushButton("Benchmark")
        self.bench.clicked.connect(lambda: self.toggle(benchmarking=True))
        settings.addWidget(self.bench)
        layout.addLayout(settings)
        self.segmented = QCheckBox("Short segments · write separate .segmented subtitles")
        self.segmented.setToolTip("Split full videos near pauses and reset Whisper context for each clip. Keeps the original SRT files.")
        layout.addWidget(self.segmented)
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
        self.mode.setCurrentIndex(self.mode.findData("amd"))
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
        self.source.currentIndexChanged.connect(self.populate_models)
        self.recognizer.currentIndexChanged.connect(self.configure)
        self.populate_models()
        self.setStyleSheet("QWidget{font: 11pt 'Segoe UI'} QListWidget::item{padding:10px}")

    def populate_models(self):
        self.profile = pipeline.PROFILES[self.source.currentData()]
        self.recognizer.blockSignals(True)
        self.recognizer.clear()
        for model in self.profile.models:
            self.recognizer.addItem(model.label + " · Vulkan", model)
        if self.profile.whisper:
            self.recognizer.addItem("Whisper Large-v3 · fallback", None)
        self.recognizer.blockSignals(False)
        self.configure()

    def configure(self):
        whisper = self.recognizer.currentData() is None
        for widget in (self.mode, self.test, self.preset_label, self.preset, self.segmented):
            widget.setVisible(whisper)
        self.bench.setText("Benchmark presets" if whisper else "Benchmark models")
        previous = self.output.currentData()
        self.output.clear()
        for key, target in self.profile.translations.items():
            self.output.addItem(self.profile.name + " + " + target.name, key)
        if whisper:
            self.output.addItem("Japanese + English · Whisper", "both")
            self.output.addItem("English only · Whisper", "en")
        else:
            self.output.addItem(self.profile.name + " only", "source")
        self.output.setCurrentIndex(max(0, self.output.findData(previous)))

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
            item.setData(Qt.UserRole, msg)
            item.setToolTip(str(self.files[i]) + "\n" + msg)
            self.queue.scrollToItem(item)

    def show_result(self, summary, report):
        self.timer.stop()
        self.bar.hide()
        self.elapsed.setText(f"Total time {int(time.monotonic()-self.started)}s")
        self.last_report = report
        self.details.setEnabled(True)
        self.note.setText(summary)
        if (summary == "Stopped" or " failed · " in summary) and not self.worker.benchmark and not self.worker.testing:
            for i in range(self.queue.count()):
                state = self.queue.item(i).data(Qt.UserRole) or ""
                if not state.startswith(("Saved", "Skipped", "Reusing", "Using existing", "Failed", "Check ", "Output conflict", "Recognition failed", "Translation failed")):
                    self.update_status(i, summary)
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
        if self.worker.model and samples:
            for title in next(iter(samples.values())):
                panel = QWidget()
                columns = QHBoxLayout(panel)
                for name, results in samples.items():
                    view = QPlainTextEdit()
                    view.setReadOnly(True)
                    view.setPlainText(name + "\n\n" + results[title])
                    columns.addWidget(view)
                tabs.addTab(panel, title.split(" – ")[0])
            samples = {}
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
        if not self.files:
            self.note.setText("Add a video first.")
            return
        model = self.recognizer.currentData()
        target = self.profile.translations.get(self.output.currentData())
        need_xxl = not model and (testing or benchmarking)
        need_plamo = False
        downloads = []
        if model:
            jobs = pipeline.plan(self.files, self.profile, target)
            if benchmarking:
                downloads = self.profile.models
            elif jobs.pending:
                downloads = [model]
            need_plamo = not benchmarking and bool(jobs.translate)
        elif not need_xxl:
            planner = segments.prepare if self.segmented.isChecked() else subtitles.plan
            _, need_xxl, need_plamo = planner(self.files, self.output.currentData())
        if benchmarking:
            dialog = QDialog(self)
            dialog.setWindowTitle("Benchmark first video · temporary subtitles")
            form = QFormLayout(dialog)
            offset = QSpinBox()
            offset.setRange(0, 86400)
            offset.setSuffix(" s")
            length = QSpinBox()
            length.setRange(10, 90)
            length.setValue(30)
            length.setSuffix(" s")
            if model:
                length.setMinimum(1)
                form.addRow(QLabel("Compare up to three clips from the first video. No subtitles are saved."))
                form.addRow("First clip starts at", offset)
                form.addRow("Length per clip", length)
                reference = QLineEdit()
                reference.setMaxLength(1500)
                reference.setPlaceholderText("Optional · exact transcript of the entire first clip")
                form.addRow("Reference for CER", reference)
                baseline = QCheckBox("Include Whisper Balanced · " + self.mode.currentText())
                baseline.setEnabled(self.profile.whisper)
                form.addRow(baseline)
            else:
                warm = QCheckBox("Run one untimed warm-up")
                include = QCheckBox("Also test PLaMo on one Japanese transcript")
                include.setChecked(self.output.currentData() == "plamo")
                include.setEnabled(self.output.currentData() != "en")
                form.addRow(QLabel("All three Whisper presets use the same audio."))
                form.addRow("Start time", offset)
                form.addRow("Length", length)
                form.addRow(warm)
                form.addRow(include)
            buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
            buttons.accepted.connect(dialog.accept)
            buttons.rejected.connect(dialog.reject)
            form.addRow(buttons)
            if not dialog.exec():
                return
            self.worker.options = dict(offset=offset.value(), length=length.value())
            if model:
                self.worker.options.update(reference=reference.text())
                need_xxl = baseline.isChecked()
            else:
                need_plamo = include.isChecked()
                target = pipeline.PLAMO
                self.worker.options.update(warm=warm.isChecked(), include_plamo=need_plamo)
        if need_xxl and not self.mode.currentData():
            self.note.setText("Choose a Whisper processing device.")
            return
        self.worker.need_xxl = need_xxl
        self.worker.profile = self.profile
        self.worker.model = model
        if downloads and speech_runtime.missing(downloads):
            names = ", ".join(m.label for m in downloads)
            if QMessageBox.question(self, "Speech recognition",
                    f"Download missing speech.cpp Vulkan, Silero VAD, FFmpeg and {names} files? "
                    "Each recognition model is about 660 MB. Files stay in the portable folder. "
                    "Existing subtitles are reused during generation.") != QMessageBox.Yes:
                return
        if need_plamo and not target.ready():
            if QMessageBox.question(self, target.name, target.prompt) != QMessageBox.Yes:
                return
        if need_xxl and not engine.executable() and QMessageBox.question(
                self, "First run", "Download and run Faster Whisper XXL from Purfview on GitHub "
                "and let it fetch Large-v3? Downloads total about 4.5 GB.") != QMessageBox.Yes:
            return
        if need_xxl and self.mode.currentData() == "amd" and not amd.DEST.exists():
            if QMessageBox.question(self, "Experimental AMD runtime",
                    "Download 1.32 GB from OpenNMT and AMD and create an isolated copy of XXL? "
                    "Allow 10 GB extra free space. No driver changes. The GPU test uses the first "
                    "30 seconds of the first video and discards test subtitles.") != QMessageBox.Yes:
                return
        if not testing and not benchmarking:
            for i in range(len(self.files)):
                self.update_status(i, "Queued")
        self.worker.segmented = self.segmented.isChecked()
        self.worker.testing = testing
        self.worker.benchmark = benchmarking
        self.worker.preset = self.preset.currentText()
        self.worker.mode = self.output.currentData()
        self.details.setEnabled(True)
        self.snapshot = ""
        self.started = self.changed = time.monotonic()
        self.note.setText("Checking runtime and device")
        self.bar.setValue(0)
        self.bar.setRange(0, 0)
        self.bar.show()
        self.elapsed.show()
        self.tick()
        self.timer.start(1000)
        for widget in (self.source, self.recognizer, self.segmented, self.preset, self.output, self.bench, self.test, self.mode, self.clear, self.add):
            widget.setEnabled(False)
        self.start.setText("Stop queue")
        self.worker.files = self.files.copy()
        self.worker.device = self.mode.currentData()
        self.worker.start()

    def finished(self):
        for widget in (self.source, self.recognizer, self.segmented, self.preset, self.output, self.bench, self.test, self.mode, self.clear, self.add, self.start):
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
        if window.output.currentData() != "plamo" or window.mode.currentData() != "amd":
            sys.exit(1)
        if window.recognizer.currentData() != speech_runtime.HAAS or window.output.count() != 2:
            sys.exit(1)
        window.recognizer.setCurrentIndex(2)
        if window.preset.currentText() != "Balanced" or window.output.count() != 3:
            sys.exit(1)
        if window.queue.count() != 1 or window.bar.value() != 42:
            sys.exit(1)
        (engine.ROOT / "smoke.ok").touch()
    else:
        sys.exit(app.exec())
