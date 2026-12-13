"""Optional PLaMo translation of timestamped Japanese cues using local Vulkan."""
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import secrets
import socket
import subprocess
import tempfile
import time
import urllib.request
import zipfile

import engine
import diagnostics
import subtitles
import sqlite3

ROOT = engine.ROOT / "plamo"
MODEL = ROOT / "plamo-3-translate-8b-Q4_K_M.gguf"
SERVER = ROOT / "b13171"
MODEL_URL = "https://huggingface.co/pfnet/plamo-3-translate-8b-GGUF/resolve/main/" + MODEL.name
SERVER_URL = "https://github.com/ggml-org/llama.cpp/releases/download/b13171/llama-b13171-bin-win-vulkan-x64.zip"


def ready():
    return MODEL.is_file() and SERVER.exists() and any(SERVER.rglob("llama-server.exe"))


def download(url, path, checksum, report, stop):
    h = hashlib.sha256()
    with urllib.request.urlopen(url, timeout=90) as src, path.open("wb") as out:
        while data := src.read(4*1024*1024):
            engine.check(stop)
            h.update(data)
            out.write(data)
            report(engine.download_status("Downloading " + path.name, out.tell(),
                                          src.headers.get("Content-Length")))
    if h.hexdigest() != checksum:
        raise ValueError("PLaMo package checksum mismatch")


def setup(report, stop):
    ROOT.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        work = Path(tmp)
        if not SERVER.exists():
            archive = work / "llama.zip"
            download(SERVER_URL, archive, "71436f810fce3195ce5f90603184cc14da31f5401c60d1624ef8c723ff74a0cd", report, stop)
            with zipfile.ZipFile(archive) as z:
                z.extractall(work / "server")
            (work / "server").rename(SERVER)
        if not MODEL.exists():
            download(MODEL_URL, work / MODEL.name, "94e5d3f91b421f7c8900ddaac27b11a19f7441426c954bbb25a2fd60a1640187", report, stop)
            (work / MODEL.name).rename(MODEL)


def offload_evidence(raw):
    text = re.sub(rb"\x1b\[[0-9;]*m", b"", raw).decode(errors="replace")
    layers = re.findall(r"offloaded\s+(\d+)\s*/\s*(\d+)\s+layers?\s+to\s+GPU", text, re.I)
    buffers = re.findall(r"\b(Vulkan\d+)\s+model buffer size\s*=\s*([\d.]+)\s*MiB", text, re.I)
    if layers:
        count, total = map(int, layers[-1])
        if count == 0:
            raise RuntimeError(f"Vulkan rejected · offloaded 0/{total} layers")
        if 0 < count <= total:
            return f"{count}/{total} layers on GPU (Vulkan0 requested)"
    for device, amount in buffers:
        if float(amount) > 0:
            return f"{device} model buffer {amount} MiB"
    return None


def verify(log, native, proc, stop, debug, memory=None):
    # Health can become ready before the async native logger flushes.
    for _ in range(25):
        engine.check(stop)
        if proc.poll() is not None:
            raise RuntimeError(f"PLaMo exited during verification · exit {proc.returncode}")
        raw = log.read_bytes()
        try:
            raw += b"\n" + native.read_bytes()
        except OSError:
            pass
        evidence = offload_evidence(raw)
        if evidence:
            debug.add("PLaMo · " + evidence)
            return
        if memory and memory.peak_mib() >= 1024:
            debug.add(f"Vulkan0 requested · llama-server allocated {memory.peak_mib()} MiB GPU memory")
            return
        time.sleep(.2)
    debug.add(f"Server ready · startup log {len(raw)} bytes · "
              f"Vulkan mentions={raw.lower().count(b'vulkan')} · "
              f"GPU mentions={raw.lower().count(b'gpu')} · "
              f"offload mentions={raw.lower().count(b'offload')}")
    raise RuntimeError("Vulkan placement unknown · no layer count or Vulkan model buffer")


def checked_response(result):
    if result.get("stop_type") == "limit" or result.get("stopped_limit") or result.get("truncated"):
        raise ValueError("Translation truncated")
    if not isinstance(result.get("content"), str):
        raise ValueError("Missing translation text")
    return result["content"]


def interruptible(call, stop):
    # The caller terminates the owned server on Stop, releasing any pending read.
    from concurrent.futures import Future
    from threading import Thread
    future = Future()
    def work():
        try:
            future.set_result(call())
        except Exception as exc:
            future.set_exception(exc)
    Thread(target=work, daemon=True).start()
    while not future.done():
        engine.check(stop)
        time.sleep(.1)
    return future.result()


def translate(text, complete, progress, stop, cache=None):
    rows = subtitles.parse(text)
    result = []
    for i, (number, timing, source) in enumerate(rows):
        engine.check(stop)
        context = " ".join(r[2] for r in rows[max(0,i-3):i+4]).replace("<|", "＜|")
        prompt = ("<|plamo:tag|>dataset<|plamo:msg|>translation"
                  "<|plamo:tag|>context<|plamo:msg|>" + context +
                  "<|plamo:tag|>input<|plamo:msg|>" + source.replace("<|", "＜|") +
                  "<|plamo:tag|>output<|plamo:key|>lang<|plamo:val|>en<|plamo:msg|>")
        key = hashlib.sha256((MODEL.name + ":b13171:v1:" + prompt).encode()).hexdigest()
        cached = cache.execute("SELECT answer FROM cues WHERE id=?", (key,)).fetchone() if cache else None
        if cached:
            answer = cached[0]
        else:
            for attempt in range(2):
                engine.check(stop)
                try:
                    answer = " ".join(complete(prompt).split())
                    if not answer or "-->" in answer or "<|plamo:" in answer or "\x00" in answer:
                        raise ValueError("Invalid translated cue")
                    break
                except ValueError as exc:
                    if attempt:
                        raise ValueError(f"Cue {number} rejected · {exc}") from exc
            if cache:
                with cache:
                    cache.execute("INSERT OR REPLACE INTO cues VALUES (?,?)", (key, answer))
        result.append(f"{number}\n{timing}\n{answer}\n")
        progress(f"PLaMo · {i+1}/{len(rows)} · {(i+1)*100//len(rows)}%")
    return "\n".join(result)


def checkpointed(text, complete, progress, stop, debug):
    from contextlib import closing
    ROOT.mkdir(exist_ok=True)
    key = hashlib.sha256(text.encode()).hexdigest()
    path = ROOT / f"{key}.sqlite3"
    with closing(sqlite3.connect(path)) as db:
        db.execute("CREATE TABLE IF NOT EXISTS cues (id TEXT PRIMARY KEY, answer TEXT NOT NULL)")
        count = db.execute("SELECT COUNT(*) FROM cues").fetchone()[0]
        debug.add(f"PLaMo · {count} cached translations available")
        return translate(text, complete, progress, stop, db), path


def run(files, failed, status, note, stop, debug, sample=False):
    pending = [(i,v) for i,v in enumerate(files) if i not in failed and not v.with_suffix(".en.srt").exists()]
    if not pending:
        return
    debug.add("Japanese input ready · preparing PLaMo")
    def stage(message):
        note(message)
        for index, _ in pending:
            status(index, message)
    setup(stage, stop)
    exe = next(SERVER.rglob("llama-server.exe"))
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    key = secrets.token_hex(24)
    def request(path, body=None):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=90 if body else 2)
        try:
            conn.request("POST" if body else "GET", path, json.dumps(body) if body else None,
                         {"Authorization": "Bearer " + key, "Content-Type": "application/json"})
            response = conn.getresponse()
            if response.status != 200:
                raise ConnectionError(f"llama-server HTTP {response.status}")
            return json.loads(response.read())
        finally:
            conn.close()
    def complete(prompt):
        result = interruptible(lambda: request("/completion", {"prompt":prompt, "temperature":0, "n_predict":256,
                                        "stop":["<|plamo:tag|>", "<|plamo:bos|>"]}), stop)
        return checked_response(result)
    stage("Loading PLaMo on Vulkan")
    with tempfile.TemporaryDirectory() as tmp:
        log = Path(tmp) / "server.log"
        native = Path(tmp) / "native.log"
        with log.open("wb") as out, subprocess.Popen(
                [exe, "-m", MODEL, "-c", "4096", "-np", "1", "-ngl", "99", "--device", "Vulkan0",
                 "--log-colors", "off", "--log-verbosity", "3", "--log-file", native,
                 "--host", "127.0.0.1", "--port", str(port), "--api-key", key],
                cwd=exe.parent, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as proc, \
                diagnostics.DeviceMemory(proc.pid, Path(tmp)) as memory:
            try:
                deadline = time.monotonic() + 180
                while True:
                    engine.check(stop)
                    if proc.poll() is not None:
                        raise RuntimeError(f"PLaMo startup exit {proc.returncode}")
                    if time.monotonic() > deadline:
                        raise RuntimeError("PLaMo server failed to start")
                    try:
                        request("/health")
                        break
                    except OSError:
                        time.sleep(.4)
                verify(log, native, proc, stop, debug, memory)
                for i,video in pending:
                    try:
                        status(i, "PLaMo translation")
                        source = video.with_suffix(".ja.srt").read_text(encoding="utf-8-sig")
                        def progress(message):
                            status(i, message)
                            note(message)
                        if sample:
                            translated = translate(source, complete, progress, stop)
                            checkpoint = None
                        else:
                            translated, checkpoint = checkpointed(source, complete, progress, stop, debug)
                        engine.check(stop)
                        path = Path(tmp) / "translated.srt"
                        path.write_text(translated, encoding="utf-8")
                        engine.publish(path, video.with_suffix(".en.srt"))
                        status(i, "Saved · ja, en")
                        try:
                            if checkpoint:
                                checkpoint.unlink(missing_ok=True)
                        except OSError:
                            debug.add("Could not remove finished translation checkpoint")
                    except InterruptedError:
                        raise
                    except Exception as exc:
                        failed.add(i)
                        debug.add(f"PLaMo job {i+1} failed · {diagnostics.setup_failure(exc)}")
                        status(i, "Translation failed · Japanese SRT retained")
            finally:
                if proc.poll() is None:
                    proc.terminate()
