"""speech.cpp protocol 4. Only ephemeral audio goes over the worker pipe."""

import base64
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import contextmanager
import json
import os
import re
import subprocess
import tempfile
import time
import wave

import engine
import segments
import speech_runtime as runtime
import subtitles


def launch(args, **kwargs):
    return subprocess.Popen(
        [runtime.BIN, *args],
        cwd=runtime.BIN.parent,
        env={**os.environ, "SPEECH_NO_UPDATE_CHECK": "1"},
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        stderr=subprocess.DEVNULL,
        **kwargs,
    )


def command(args, stop, timeout):
    engine.check(stop)
    with tempfile.TemporaryFile() as output, launch(args, stdin=subprocess.DEVNULL, stdout=output) as proc:
        deadline = time.monotonic() + timeout
        while proc.poll() is None:
            if stop() or time.monotonic() > deadline:
                engine.terminate(proc)
                engine.check(stop)
                raise TimeoutError(f"speech {args[0]} timed out")
            try:
                proc.wait(0.15)
            except subprocess.TimeoutExpired:
                pass
        if proc.returncode:
            raise RuntimeError(f"speech {args[0]} exited 0x{proc.returncode & 0xFFFFFFFF:08X}")
        output.seek(0)
        return json.load(output)


def device(stop, debug):
    devices = command(["devices", "--json"], stop, 45)["devices"]
    cards = [d for d in devices if re.fullmatch(r"Vulkan[0-9]+", d["name"])]
    if not cards:
        raise RuntimeError("No Vulkan GPU detected · select Whisper CPU or check the display driver")
    card = max(cards, key=lambda d: bool(re.search("AMD|Radeon", d["description"], re.I)))
    debug.add(f"speech.cpp {runtime.VERSION} · {card['name']} · {card['description']}")
    return card["name"]


def detect(wav, stop):
    result = command(
        [
            "vad",
            runtime.VAD.path,
            "--device",
            "cpu",
            "--format",
            "json",
            "--max-speech-duration-s",
            "12",
            "--min-silence-duration-ms",
            "400",
            "--speech-pad-ms",
            "200",
            wav,
        ],
        stop,
        600,
    )
    with wave.open(str(wav)) as audio:
        duration = audio.getnframes() // 16
    regions = []
    previous = 0
    for r in result["regions"]:
        start = max(previous, round(r["start"] * 1000))
        end = min(duration, round(r["end"] * 1000))
        if not 0 < end - start <= 14000:
            raise ValueError("Invalid Silero speech interval")
        regions.append((start, end))
        previous = end
    return regions


def exchange(proc, pcm):
    if pcm is not None:
        for seq, pos in enumerate(range(0, len(pcm), 32000)):
            chunk = base64.b64encode(pcm[pos : pos + 32000]).decode("ascii")
            proc.stdin.write((json.dumps(dict(type="chunk", id="r", seq=seq, pcm=chunk)) + "\n").encode())
        proc.stdin.write(b'{"id":"r","type":"transcribe","sample_rate":16000,"timestamps":true}\n')
        proc.stdin.flush()
    while True:
        line = proc.stdout.readline()
        if not line:
            raise RuntimeError(f"speech worker closed · exit {proc.poll()}")
        msg = json.loads(line)
        if msg["type"] == "progress":
            continue
        if msg["type"] in ("error", "fatal"):
            code = msg["error"]["code"]
            raise RuntimeError(f"speech worker rejected request · {code}")
        return msg


@contextmanager
def worker(model, language, gpu, stop, debug):
    start = time.monotonic()
    engine.check(stop)
    with (
        ThreadPoolExecutor(1) as pool,
        launch(
            ["worker", model.path, "--device", gpu], stdin=subprocess.PIPE, stdout=subprocess.PIPE
        ) as proc,
    ):

        def call(pcm=None):
            engine.check(stop)
            deadline = time.monotonic() + (180 if pcm is None else 90)
            future = pool.submit(exchange, proc, pcm)
            while not wait([future], timeout=0.15).done:
                engine.check(stop)
                if time.monotonic() > deadline:
                    raise TimeoutError("speech worker timed out")
            return future.result()

        try:
            ready = call()
            info = ready["model"]
            if ready["type"] != "ready" or ready["protocol"] != 4 or language not in info["languages"]:
                raise RuntimeError("Incompatible speech worker or language")
            if info["device"] != gpu:
                raise RuntimeError(f"Requested {gpu}, speech worker reported {info['device']}")
            elapsed = time.monotonic() - start
            debug.add(f"{model.label} · loaded on {gpu} in {elapsed:.2f}s · PID {proc.pid}")
            yield call, elapsed
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.wait(timeout=10)


def render(rows):
    text = "\n".join(
        f"{n}\n{segments.stamp(a)} --> {segments.stamp(b)}\n{body}\n"
        for n, (a, b, body) in enumerate(rows, 1)
    )
    if text:
        subtitles.parse(text)
    return text


def transcribe(wav, regions, call, report, stop):
    rows = []
    missed = []
    with wave.open(str(wav)) as audio:
        for i, (start, end) in enumerate(regions, 1):
            engine.check(stop)
            audio.setpos(start * 16)
            msg = call(audio.readframes((end - start) * 16))
            if msg["type"] != "end" or msg["id"] != "r" or msg["stop"] != "complete":
                raise RuntimeError("Incomplete recognition")
            before = len(rows)
            for s in msg.get("segments", []):
                body = " ".join(s["text"].split())
                if not body:
                    continue
                a = max(start, start + round(1000 * s["start"]))
                b = min(end, start + round(1000 * s["end"]))
                if b <= a:
                    raise ValueError("Invalid speech timestamp")
                rows.append((a, b, body))
            if len(rows) == before:
                if msg["text"].strip():
                    raise ValueError("Missing speech timestamps")
                missed.append(start)
            report(f"Speech region {i}/{len(regions)} · {i * 100 // len(regions)}%")
    return render(rows), missed
