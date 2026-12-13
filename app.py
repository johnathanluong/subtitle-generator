import os
from pathlib import Path
import sys

from PySide6.QtCore import QThread, Signal, Qt
from PySide6.QtWidgets import (QApplication, QComboBox, QFileDialog, QHBoxLayout,
                               QLabel, QListWidget, QMessageBox, QPushButton,
                               QVBoxLayout, QWidget)
import engine


class Batch(QThread):
    status = Signal(int, str)

    def run(self):
        stop = self.isInterruptionRequested
        exe = engine.executable()
        if not exe:
            try:
                engine.install(lambda msg: self.status.emit(-1, msg), stop)
                exe = engine.executable()
            except Exception as error:
                self.status.emit(-1, str(error))
                return
        self.status.emit(-1, "Large-v3 downloads on first use · Subsequent runs use local files")
        for i, video in enumerate(self.files):
            if stop():
                break
            try:
                result = engine.generate(video, exe, self.device,
                                         lambda msg: self.status.emit(i, msg), stop)
            except Exception as error:
                result = str(error)
            self.status.emit(i, result)


class Window(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Subtitle Generator")
        self.resize(700, 470)
        self.setAcceptDrops(True)
        self.files = []
        self.worker = Batch(self)
        self.worker.status.connect(self.update_status)
        self.worker.finished.connect(self.finished)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 24, 24, 24)
        layout.setSpacing(14)
        layout.addWidget(QLabel("<h2>Japanese → English</h2>Faster Whisper XXL · Large-v3 · Direct translation"))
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
        controls = QHBoxLayout()
        self.mode = QComboBox()
        self.mode.addItem("Choose processing device", None)
        self.mode.addItem("CPU · compatible test mode", "cpu")
        self.mode.addItem("NVIDIA CUDA", "cuda")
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

    def update_status(self, i, msg):
        if i < 0:
            self.note.setText(msg)
        else:
            item = self.queue.item(i)
            item.setText(self.files[i].name + "    ·    " + msg.splitlines()[0][:80] if msg else "Failed")
            item.setToolTip(str(self.files[i]) + "\n" + msg)
            self.queue.scrollToItem(item)

    def toggle(self):
        if self.worker.isRunning():
            self.worker.requestInterruption()
            self.start.setText("Stopping…")
            self.start.setEnabled(False)
            return
        if not self.files or not self.mode.currentData():
            self.note.setText("Add videos and choose a device. Use CPU for AMD testing.")
            return
        if not engine.executable() and QMessageBox.question(
                self, "First run", "Download and run Faster Whisper XXL from Purfview on GitHub "
                "and let it fetch Large-v3? Downloads total about 4.5 GB.") != QMessageBox.Yes:
            return
        for widget in (self.mode, self.clear, self.add):
            widget.setEnabled(False)
        self.start.setText("Stop queue")
        self.worker.files = self.files.copy()
        self.worker.device = self.mode.currentData()
        self.worker.start()

    def finished(self):
        for widget in (self.mode, self.clear, self.add, self.start):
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
    app = QApplication(sys.argv)
    window = Window()
    window.show()
    if "--smoke" in sys.argv:
        app.processEvents()
        window.enqueue([engine.ROOT / "README.md"])
        if window.queue.count() != 1:
            sys.exit(1)
        (engine.ROOT / "smoke.ok").touch()
    else:
        sys.exit(app.exec())
