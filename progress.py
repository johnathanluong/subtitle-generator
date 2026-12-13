"""Convert XXL progress output to fixed labels, without exposing transcript text."""
import re
import time


def model_bytes(folder):
    largest = 0
    for path in folder.rglob("*"):
        if path.name == "model.bin" or path.suffix == ".incomplete":
            try:
                largest = max(largest, path.stat().st_size)
            except OSError:
                pass
    return largest


class Monitor:
    def __init__(self, folder, task, report):
        self.folder = folder
        self.task = "Transcribing Japanese" if task == "transcribe" else "Translating to English"
        self.report = report
        self.tail = b""
        self.last = None
        self.at_end = False
        self.size = model_bytes(folder)
        self.next_check = 0
        self.emit("Starting XXL · " + ("Model file found" if self.size >= 3_000_000_000
                                       else "Checking Large-v3"))

    def emit(self, msg):
        if msg != self.last:
            self.at_end = msg == f"{self.task} · 100%"
            self.report(msg)
            self.last = msg

    def poll(self, reader):
        data = reader.read(65536)
        now = time.monotonic()
        if now >= self.next_check:
            self.next_check = now + 2
            size = model_bytes(self.folder)
            if size > self.size:
                self.emit(f"Large-v3 cache · {size // 1_000_000} MB")
            self.size = size
        if not data:
            return
        raw = self.tail + data
        self.tail = re.split(rb"[\r\n]", raw)[-1][-256:]
        records = re.split(rb"[\r\n]", raw)
        for line in reversed(records):
            match = re.search(rb"(?<![\d.])(\d{1,3})(?:\.\d+)?\s*%", line)
            if match and int(match[1]) <= 100:
                label = self.task
                if re.search(rb"model\.bin|download|fetching|\.json|[kmg]i?b/s", line, re.I):
                    label = "Downloading model files"
                self.emit(f"{label} · {int(match[1])}%")
                return
            if re.search(rb"loading (?:the )?model|loading large-v3", line, re.I):
                self.emit("Loading Large-v3")
                return
            if b"download" in line.lower():
                self.emit("Downloading model files")
                return


def download_status(label, written, total):
    text = f"{label} · {written // 1_000_000} MB"
    if total and total.isdigit() and int(total):
        text += f" of {int(total) // 1_000_000} MB · {min(100, written * 100 // int(total))}%"
    return text
