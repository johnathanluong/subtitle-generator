import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import urllib.request

import subtitles
import diagnostics
from progress import Monitor, download_status

ROOT = Path(sys.executable if getattr(sys, "frozen", False) else __file__).resolve().parent
RUNTIME = ROOT / "runtime"
URL = ("https://github.com/Purfview/whisper-standalone-win/releases/download/"
       "Faster-Whisper-XXL/Faster-Whisper-XXL_r245.4_windows.7z")


def executable():
    return next(RUNTIME.rglob("faster-whisper-xxl.exe"), None)


def check(stop):
    if stop():
        raise InterruptedError("Stopped")


def download(url, path, checksum, report, stop):
    check(stop)
    report("Downloading " + path.name)
    h = hashlib.sha256()
    with urllib.request.urlopen(url, timeout=90) as src, path.open("wb") as out:
        while data := src.read(4*1024*1024):
            check(stop)
            h.update(data)
            out.write(data)
            report(download_status("Downloading " + path.name, out.tell(),
                                   src.headers.get("Content-Length")))
    check(stop)
    if h.hexdigest() != checksum:
        raise ValueError(f"Checksum mismatch for {path.name}")


def install(report, stop):
    expected = (ROOT / "xxl.sha256").read_text().strip().lower()
    with tempfile.TemporaryDirectory(dir=ROOT) as directory:
        archive = Path(directory) / "xxl.7z"
        digest = hashlib.sha256()
        with urllib.request.urlopen(URL, timeout=60) as response, archive.open("wb") as out:
            while chunk := response.read(1024 * 1024):
                check(stop)
                digest.update(chunk)
                out.write(chunk)
                report(download_status("Downloading XXL", out.tell(), response.headers.get("Content-Length")))
        if digest.hexdigest() != expected:
            raise ValueError("XXL download failed verification")
        report("Extracting Faster Whisper XXL")
        unpacked = Path(directory) / "runtime"
        unpacked.mkdir()
        subprocess.run([Path(os.environ["SystemRoot"]) / "System32/tar.exe",
                        "-xf", archive, "-C", unpacked], check=True,
                       creationflags=subprocess.CREATE_NO_WINDOW)
        if not any(unpacked.rglob("faster-whisper-xxl.exe")):
            raise ValueError("Missing XXL executable")
        unpacked.rename(RUNTIME)


def publish(source, target):
    text = source.read_text(encoding="utf-8-sig")
    subtitles.parse(text)
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as tmp:
        staged = Path(tmp.name)
    try:
        staged.write_text(text, encoding="utf-8")
        if os.name == "nt":
            staged.rename(target)
        else:
            os.link(staged, target)
    finally:
        staged.unlink(missing_ok=True)


class Stalled(RuntimeError):
    pass


class Watchdog:
    def __init__(self, amd):
        self.start = self.changed = self.sampled = time.monotonic()
        self.last = None
        self.idle, self.limit = (180, 360) if amd else (420, 1200)

    def observe(self, now, counters, debug):
        if self.last != counters:
            self.changed = now
            self.last = counters
        if now - self.sampled >= 30:
            self.sampled = now
            debug.add(f"XXL log {counters[0]} B · GPU trace {counters[1]} B · "
                      f"unchanged {int(now-self.changed)}s")
        if now - self.start >= self.limit:
            return f"Pass exceeded {self.limit}s"
        if now - self.changed >= self.idle:
            return f"No output or trace growth for {self.idle}s"


def terminate(proc):
    if os.name == "nt":
        try:
            subprocess.run(["taskkill.exe", "/PID", str(proc.pid), "/T", "/F"],
                           timeout=8, creationflags=subprocess.CREATE_NO_WINDOW)
        except (OSError, subprocess.TimeoutExpired):
            pass
    if proc.poll() is None:
        proc.kill()
    proc.wait(timeout=10)


def size(path):
    try:
        return path.stat().st_size
    except OSError:
        return 0


class Finalizer:
    """Limit a stalled shutdown without timing out active or long inference."""
    def __init__(self, output, expected, debug, report):
        self.output, self.expected = output, expected
        self.debug, self.report = debug, report
        self.last = self.waiting = None
        self.changed = self.sampled = time.monotonic()
        self.next_check = 0

    def poll(self, monitor, log, trace, activity=0):
        now = time.monotonic()
        if now < self.next_check:
            return False
        self.next_check = now + 2
        files = tuple(sorted((size(p), p.name) for p in self.output.glob("*.srt")))
        count = sum(length > 0 for length, _ in files)
        counters = size(log), size(trace), files, monitor.size if monitor else 0, activity
        if self.last != counters:
            self.changed = now
            self.last = counters
        idle = int(now - self.changed)
        # A 100% reading can belong to an individual file in a multi-video run.
        waiting = count >= self.expected or (self.expected == 1 and monitor and monitor.at_end)
        state = (bool(waiting), count)
        if state != self.waiting or now - self.sampled >= 30:
            self.debug.add(f"XXL running · SRT {count}/{self.expected} · log {counters[0]} B · "
                           f"GPU trace {counters[1]} B · unchanged {idle}s")
            self.sampled = now
        if state != self.waiting and waiting and self.report:
            self.report("SRT written · waiting for XXL to exit" if count >= self.expected
                        else "XXL reported 100% · waiting for SRT")
        self.waiting = state
        if not waiting and idle >= 600:
            self.debug.add("XXL stalled · no process, log, model or output activity for 600s")
            return True
        if waiting and idle >= 180:
            self.debug.add("XXL finalization timeout · 180s with no output or GPU trace growth")
            return True
        return False


def recover(directory, videos, lang, debug):
    """Keep interrupted output separate from validated subtitles and resume inputs."""
    for video in videos:
        src = Path(directory) / (video.stem + ".srt")
        if not size(src):
            continue
        try:
            with tempfile.NamedTemporaryFile(dir=video.parent, prefix=f"{video.stem}.{lang}.",
                                             suffix=".recovered.srt", delete=False) as out:
                out.write(src.read_bytes())
            debug.add(f"Saved unverified {lang} recovery copy beside video · review before use")
        except OSError as exc:
            debug.add(f"Recovery copy failed · {type(exc).__name__}")


def invoke(exe, args, stop, diagnostic=None, report=None, detailed=False, watch=None):
    extra = {}
    if diagnostic:
        import amd
        trace = Path(args[args.index("--output_dir") + 1]) / "rocblas.log"
        extra = amd.environment(exe, trace if detailed else None)
        diagnostic.add("Request: HIP (cuda API), float16, " + args[args.index("--task") + 1])
    output = Path(args[args.index("--output_dir") + 1])
    monitor = Monitor(exe.parent / "_models", args[args.index("--task") + 1], report) if report else None
    log_path = output / "xxl.log"
    with log_path.open("w+b") as log, log_path.open("rb") as reader, subprocess.Popen(
            [exe, *args], cwd=exe.parent, stdin=subprocess.DEVNULL,
            stdout=log, stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            env={**os.environ, **extra, "PYINSTALLER_RESET_ENVIRONMENT": "1"}) as proc, \
            diagnostics.DeviceMemory(proc.pid, output, diagnostic and not detailed) as gpu:
        stalled = None
        if watch is not None:
            watchdog = Watchdog(bool(diagnostic))
            watch.add(f"XXL PID {proc.pid} · " + ("HIP detailed trace" if diagnostic else "standard"))
        finalizer = None
        if watch is None:
            finalizer = Finalizer(output, args.index("--language"), diagnostic or diagnostics.Silent(), report)
            if diagnostic:
                diagnostic.add(f"XXL PID {proc.pid} · {'HIP trace' if detailed else 'HIP device check'}")
        while proc.poll() is None:
            if monitor:
                monitor.poll(reader)
            if stop():
                terminate(proc)
                raise InterruptedError("Stopped")
            if finalizer and finalizer.poll(monitor, log_path, output / "rocblas.log", diagnostics.cpu_seconds(proc)):
                terminate(proc)
                raise Stalled("XXL stopped responding during finalization")
            if watch is not None:
                counters = (size(log_path), size(trace) if diagnostic else 0, monitor.size if monitor else 0)
                stalled = watchdog.observe(time.monotonic(), counters, watch)
                if stalled:
                    watch.add(stalled)
                    terminate(proc)
                    break
            try:
                proc.wait(timeout=0.3)
            except subprocess.TimeoutExpired:
                pass
        if diagnostic:
            diagnostic.add(f"XXL process exited · SRT files {len(list(output.glob('*.srt')))}")
            if report:
                report("Checking AMD activity and subtitle output")
            calls, fallback, tokens = diagnostics.evidence(log, trace)
            diagnostic.add(f"XXL exit={proc.returncode} / 0x{proc.returncode & 0xffffffff:08X}, "
                           f"rocBLAS GEMM calls={calls if detailed else 'trace disabled'}, CPU fallback marker={fallback}")
            if tokens:
                diagnostic.add("Runtime markers: " + ", ".join(tokens))
            if stalled:
                raise Stalled(stalled)
            if proc.returncode:
                raise RuntimeError("AMD failed · see diagnostics")
            loaded = diagnostics.gpu_loaded(log)
            banner = diagnostics.xxl_device(log)
            peak = gpu.peak_mib()
            diagnostic.add(f"XXL device={banner} · CT2 GPU placement={loaded} · "
                           f"GPU allocation sampled={peak} MiB (0 if unavailable)")
            placed = loaded or banner == "GPU" or peak >= 256
            if fallback or banner == "CPU" or not (calls or (placed and not detailed)):
                raise RuntimeError("AMD unverified · no output saved")
        if stalled:
            raise Stalled(stalled)
        if proc.returncode:
            raise RuntimeError(f"XXL exited with code {proc.returncode}")


PRESETS = {"Quality": (5, None), "Balanced": (3, 4), "Fast": (1, 8)}
TASKS = {"ja": "transcribe", "en": "translate"}


def options(preset):
    beam, batch = PRESETS[preset]
    flags = ["--beam_size", str(beam), "--model_preload", "True",
             "--vad_filter", "True", "--vad_method", "silero_v5_fw",
             "--vad_threshold", "0.45", "--vad_min_silence_duration_ms", "800",
             "--vad_speech_pad_ms", "300"]
    if batch:
        flags.extend(["--batched", "--batch_size", str(batch)])
    return flags


def arguments(videos, device, preset, lang, directory):
    return [*videos, "--language", "ja", "--model", "large-v3",
                "--device", "cuda" if device == "amd" else device,
                "--compute_type", "int8" if device == "cpu" else "float16",
                "--task", TASKS[lang], "--output_format", "srt", "--output_dir", directory,
                "--beep_off", "--print_progress", *options(preset)]


def run_group(videos, exe, device, report, stop, diagnostic, preset, lang, detailed=False, benchmark=False):
    check(stop)
    if device == "amd" and diagnostic is None:
        raise ValueError("Missing AMD diagnostics")
    report("Transcribing Japanese" if lang == "ja" else "Translating to English")
    with tempfile.TemporaryDirectory() as directory:
        args = arguments(videos, device, preset, lang, directory)
        published = set()
        try:
            if benchmark:
                invoke(exe, args, stop, diagnostic if device == "amd" else None, report,
                       detailed=detailed, watch=diagnostic)
            elif device == "amd":
                invoke(exe, args, stop, diagnostic, report, detailed=detailed)
            else:
                invoke(exe, args, stop, report=report)
            # After successful exit, commit complete outputs before honoring Stop.
            results = list(Path(directory).glob("*.srt"))
            if len(videos) == 1 and len(results) != 1:
                raise ValueError("Expected one subtitle file from XXL")
            for video in videos:
                source = results[0] if len(videos) == 1 else Path(directory) / (video.stem + ".srt")
                if not source.exists():
                    raise ValueError("Missing group output")
                publish(source, video.with_suffix(f".{lang}.srt"))
                published.add(video)
            if device == "amd":
                diagnostic.add(f"{lang}: AMD placement verified · {len(videos)} valid SRT")
        except Exception:
            if not benchmark and not detailed:
                recover(directory, [v for v in videos if v not in published], lang,
                        diagnostic or diagnostics.Silent())
            raise
        check(stop)


def generate(video, exe, device, report, stop, diagnostic=None, preset="Balanced",
             languages=("ja", "en"), detailed=False, benchmark=False):
    saved = []
    for lang in languages:
        check(stop)
        if subtitles.existing(video, lang):
            continue
        run_group([video], exe, device, report, stop, diagnostic, preset, lang, detailed, benchmark)
        saved.append(lang)
    if not saved:
        return "Skipped · files exist"
    return ("AMD GPU confirmed · " if device == "amd" else "Saved · ") + ", ".join(saved)


def groups(files, lang, blocked=()):
    """Keep command lines short and avoid ambiguous output names."""
    batch, stems, length = [], set(), 0
    for i, video in enumerate(files):
        if i in blocked:
            continue
        if video.with_suffix(f".{lang}.srt").exists():
            continue
        if video.stem.casefold() in stems or length + len(str(video)) > 12000 or len(batch) == 16:
            if batch:
                yield batch
            batch, stems, length = [], set(), 0
        batch.append((i, video))
        stems.add(video.stem.casefold())
        length += len(str(video))
    if batch:
        yield batch


def queue(files, exe, device, preset, languages, status, note, stop, debug):
    mode = {("ja",): "plamo", ("en",): "en"}.get(tuple(languages), "both")
    blocked, _, _ = subtitles.plan(files, mode)
    failed = set(blocked)
    for i, reason in blocked.items():
        status(i, reason)
        debug.add(f"Job {i+1} · {reason}")
    if mode == "plamo":
        failed_or_done = failed | {i for i, v in enumerate(files) if v.with_suffix(".en.srt").exists()}
    else:
        failed_or_done = failed
    saved = [[] for _ in files]
    for lang in languages:
        for group in groups(files, lang, failed_or_done):
            check(stop)
            group = [(i, v) for i, v in group if not v.with_suffix(f".{lang}.srt").exists()]
            if not group:
                continue
            def process(items, lang=lang):
                active = 0
                def progress(msg):
                    nonlocal active
                    if msg.startswith("Processing input "):
                        active = min(len(items)-1, int(msg.split()[-1])-1)
                    index = items[active][0]
                    note(f"Video {index+1}/{len(files)} · {msg}")
                    status(index, msg)
                debug.add(f"{lang} · {len(items)} file(s) · {preset}")
                try:
                    run_group([v for _, v in items], exe, device, progress, stop, debug, preset, lang)
                except InterruptedError:
                    raise
                except Exception as exc:
                    debug.add(f"{lang} · {diagnostics.setup_failure(exc)}")
                    if isinstance(exc, Stalled):
                        for i, _ in items:
                            failed.add(i)
                        return
                    if len(items) == 1:
                        i = items[0][0]
                        failed.add(i)
                        status(i, str(exc) or type(exc).__name__)
                        return
                    for i, v in items:
                        if not v.with_suffix(f".{lang}.srt").exists():
                            process([(i, v)])
                        else:
                            saved[i].append(lang)
                    return
                for i, _ in items:
                    saved[i].append(lang)
                    status(i, "Saved · " + ", ".join(saved[i]))
            process(group)
    for i, outputs in enumerate(saved):
        if i in blocked:
            continue
        if i in failed:
            status(i, "Failed or incomplete · See diagnostics")
        elif not outputs:
            status(i, "Skipped · files exist")
    return failed
