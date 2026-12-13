import hashlib
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import urllib.request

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
    if not re.search(r"(?m)^\d+:\d\d:\d\d,\d{3} --> \d+:\d\d:\d\d,\d{3}[ \t]*\n[ \t]*\S", text):
        raise ValueError("No usable subtitles detected")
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


def invoke(exe, args, stop, diagnostic=None, report=None):
    extra = {}
    if diagnostic:
        import amd
        import diagnostics
        trace = Path(args[args.index("--output_dir") + 1]) / "rocblas.log"
        extra = amd.environment(exe, trace)
        diagnostic.add("Request: HIP (cuda API), float16, " + args[args.index("--task") + 1])
    output = Path(args[args.index("--output_dir") + 1])
    monitor = Monitor(exe.parent / "_models", args[args.index("--task") + 1], report) if report else None
    log_path = output / "xxl.log"
    with log_path.open("w+b") as log, log_path.open("rb") as reader, subprocess.Popen(
            [exe, *args], cwd=exe.parent, stdin=subprocess.DEVNULL,
            stdout=log, stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            env={**os.environ, **extra, "PYINSTALLER_RESET_ENVIRONMENT": "1"}) as proc:
        while proc.poll() is None:
            if monitor:
                monitor.poll(reader)
            if stop():
                if os.name == "nt":
                    subprocess.run(["taskkill.exe", "/PID", str(proc.pid), "/T", "/F"],
                                   creationflags=subprocess.CREATE_NO_WINDOW)
                if proc.poll() is None:
                    proc.kill()
                raise InterruptedError("Stopped")
            try:
                proc.wait(timeout=0.3)
            except subprocess.TimeoutExpired:
                pass
        if diagnostic:
            calls, fallback, tokens = diagnostics.evidence(log, trace)
            diagnostic.add(f"XXL exit={proc.returncode} / 0x{proc.returncode & 0xffffffff:08X}, "
                           f"rocBLAS GEMM calls={calls}, CPU fallback marker={fallback}")
            if tokens:
                diagnostic.add("Runtime markers: " + ", ".join(tokens))
            if proc.returncode:
                raise RuntimeError("AMD failed · see diagnostics")
            if fallback or not calls:
                raise RuntimeError("AMD unverified · no output saved")
        if proc.returncode:
            log.seek(max(0, log.tell() - 500))
            raise RuntimeError(f"XXL exited with {proc.returncode}. " +
                               log.read().decode(errors="replace").strip())


def generate(video, exe, device, report, stop, diagnostic=None):
    saved = []
    for lang, task in [("ja", "transcribe"), ("en", "translate")]:
        check(stop)
        target = video.with_suffix(f".{lang}.srt")
        if target.exists():
            continue
        report("Transcribing Japanese" if lang == "ja" else "Translating to English")
        with tempfile.TemporaryDirectory() as directory:
            args = [video, "--language", "ja", "--model", "large-v3",
                    "--device", device, "--compute_type", "int8" if device == "cpu" else "float16",
                    "--task", task, "--output_format", "srt", "--output_dir", directory,
                    "--beep_off", "--print_progress"]
            if device == "amd":
                if diagnostic is None:
                    raise ValueError("Missing AMD diagnostics")
                args[args.index("--device")+1] = "cuda"
                invoke(exe, args, stop, diagnostic, report)
            else:
                invoke(exe, args, stop, report=report)
            check(stop)
            results = list(Path(directory).glob("*.srt"))
            if len(results) != 1:
                raise ValueError("Expected one subtitle file from XXL")
            publish(results[0], target)
            if device == "amd":
                diagnostic.add(f"{lang}: AMD GPU confirmed · valid SRT")
            saved.append(lang)
    if device == "amd" and saved:
        return "AMD GPU confirmed · " + ", ".join(saved)
    return "Saved · " + ", ".join(saved) if saved else "Skipped · files exist"
