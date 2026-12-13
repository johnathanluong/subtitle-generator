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


def translate(text, complete, progress, stop):
    rows = []
    for block in re.split(r"\n\s*\n", text.strip()):
        parts = block.splitlines()
        if len(parts) < 3 or not parts[0].isdigit() or "-->" not in parts[1]:
            raise ValueError("Invalid source cue")
        rows.append((parts[0], parts[1], " ".join(parts[2:]).replace("<|", "＜|")))
    result = []
    for i, (number, timing, source) in enumerate(rows):
        engine.check(stop)
        context = " ".join(r[2] for r in rows[max(0,i-3):i+4])
        prompt = ("<|plamo:tag|>dataset<|plamo:msg|>translation"
                  "<|plamo:tag|>context<|plamo:msg|>" + context +
                  "<|plamo:tag|>input<|plamo:msg|>" + source +
                  "<|plamo:tag|>output<|plamo:key|>lang<|plamo:val|>en<|plamo:msg|>")
        answer = " ".join(complete(prompt).split())
        if not answer or "-->" in answer or "<|plamo:" in answer:
            raise ValueError("Invalid translated cue")
        result.append(f"{number}\n{timing}\n{answer}\n")
        progress(f"PLaMo · {i+1}/{len(rows)} · {(i+1)*100//len(rows)}%")
    return "\n".join(result)


def run(files, failed, status, note, stop, debug):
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
        result = request("/completion", {"prompt":prompt, "temperature":0, "n_predict":256,
                                        "stop":["<|plamo:tag|>", "<|plamo:bos|>"]})
        if result.get("stopped_limit") or result.get("truncated"):
            raise ValueError("Translation truncated")
        return result["content"]
    stage("Loading PLaMo on Vulkan")
    with tempfile.TemporaryDirectory() as tmp:
        log = Path(tmp) / "server.log"
        with log.open("wb") as out, subprocess.Popen(
                [exe, "-m", MODEL, "-c", "4096", "-np", "1", "-ngl", "99", "--device", "Vulkan0",
                 "--host", "127.0.0.1", "--port", str(port), "--api-key", key],
                cwd=exe.parent, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as proc:
            try:
                deadline = time.monotonic() + 180
                while True:
                    engine.check(stop)
                    if proc.poll() is not None or time.monotonic() > deadline:
                        raise RuntimeError("PLaMo server failed to start")
                    try:
                        request("/health")
                        break
                    except OSError:
                        time.sleep(.4)
                if not re.search(rb"offloaded [1-9]\d*/\d+ layers to GPU", log.read_bytes(), re.I):
                    raise RuntimeError("Vulkan offload unverified")
                debug.add("PLaMo · Vulkan offload detected")
                for i,video in pending:
                    try:
                        status(i, "PLaMo translation")
                        source = video.with_suffix(".ja.srt").read_text(encoding="utf-8-sig")
                        def progress(message):
                            status(i, message)
                            note(message)
                        translated = translate(source, complete, progress, stop)
                        path = Path(tmp) / "translated.srt"
                        path.write_text(translated, encoding="utf-8")
                        engine.publish(path, video.with_suffix(".en.srt"))
                        status(i, "Saved · ja, en")
                    except InterruptedError:
                        raise
                    except Exception as exc:
                        failed.add(i)
                        debug.add(f"PLaMo job {i+1} failed · {type(exc).__name__}")
                        status(i, "Translation failed · Japanese SRT retained")
            finally:
                if proc.poll() is None:
                    proc.terminate()
