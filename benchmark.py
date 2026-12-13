"""Compare settings on identical audio. Never export the sample subtitles."""
import difflib
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time
import wave

import engine
import diagnostics
import plamo
import subtitles


class GPUMemory:
    """Sample dedicated and shared GPU allocations of the worker’s child processes."""
    def __init__(self, folder):
        self.path = folder / "gpu.txt"
        self.proc = None

    def __enter__(self):
        script = r"""
        $ErrorActionPreference='Stop'
        while ($true) {
          $children=Get-CimInstance Win32_Process -Filter "ParentProcessId=APP_PID" |
            Where-Object { $_.Name -in 'faster-whisper-xxl.exe','llama-server.exe','speech.exe' }
          $a=Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUProcessMemory |
            Where-Object { $_.Name -match '^pid_(\d+)_' -and [int]$Matches[1] -in $children.ProcessId }
          $bytes=0
          foreach ($g in $a) { $bytes += [int64]$g.DedicatedUsage + [int64]$g.SharedUsage }
          [Console]::WriteLine($bytes)
          Start-Sleep -Milliseconds 750
        }
        """.replace("APP_PID", str(os.getpid()))
        try:
            with self.path.open("wb") as out:
                self.proc = subprocess.Popen(["powershell.exe", "-NoProfile", "-NonInteractive",
                                              "-Command", script], stdout=out, stderr=subprocess.DEVNULL,
                                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except OSError:
            pass
        return self

    def __exit__(self, *args):
        if self.proc:
            self.proc.kill()
            self.proc.wait()

    def peak(self):
        if not self.proc:
            return "N/A"
        try:
            values = [int(line) for line in self.path.read_bytes().splitlines() if line.isdigit()]
        except OSError:
            return "N/A"
        return f"{max(values)/2**20:.0f} MiB" if values and max(values) else "N/A"


def dialogue(srt):
    blocks = re.split(r"\n\s*\n", srt.strip())
    return [" ".join(block.splitlines()[2:]) for block in blocks if "-->" in block]


def compare(reference, current):
    a, b = "".join(reference), "".join(current)
    ratio = difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()
    return f"{len(current)} cues · {100*(1-ratio):.1f}% text difference"


def timing_changes(reference, current):
    a = {row[1] for row in subtitles.parse(reference)}
    b = {row[1] for row in subtitles.parse(current)}
    return f"{len(a-b)} removed / {len(b-a)} new timings"


def run(video, exe, device, languages, report, stop, debug, offset=0, length=30,
        warm=False, include_plamo=False):
    lines = [f"Large-v3 · {device} · {' + '.join(languages)}",
             "Sampled child GPU memory (dedicated + shared). Text and timings vs Quality."]
    samples = {}
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        wav = folder / "sample.wav"
        report(f"Extracting {length}s from {offset}s")
        subprocess.run([exe.parent / "ffmpeg.exe", "-nostdin", "-v", "error", "-ss", str(offset), "-i", video,
                        "-t", str(length), "-vn", "-ar", "16000", "-ac", "1", wav],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), timeout=120)
        with wave.open(str(wav)) as audio:
            duration = audio.getnframes() / audio.getframerate()
        if not duration:
            raise ValueError("Empty sample")
        lines.append(f"{duration:.1f}s sample · timings include model startup")
        if warm:
            report("Warm-up · excluded from timings")
            try:
                engine.generate(wav, exe, device, lambda msg: report("Warm-up · " + msg),
                                stop, debug, "Quality", (languages[0],), detailed=True, benchmark=True)
                lines.append("Untimed warm-up completed.")
            except InterruptedError:
                raise
            except Exception as exc:
                debug.add(diagnostics.setup_failure(exc))
                lines.append("Warm-up failed. First successful pass may include initialization.")
        else:
            lines.append("Cold start possible on Quality.")
        if device == "amd":
            lines.append("AMD test uses detailed tracing.")
        debug.add(f"Sample {duration:.1f}s ·  180s idle / 360s max per AMD pass")
        for n, preset in enumerate(engine.PRESETS, 1):
            engine.check(stop)
            prefix = f"{n}/3 · {preset} · "
            timings = []
            texts = {}
            try:
                with GPUMemory(folder) as memory:
                    for lang in languages:
                        target = wav.with_suffix(f".{lang}.srt")
                        target.unlink(missing_ok=True)
                        debug.add(f"Benchmark {n}/3 · {preset} · {lang}")
                        start = time.monotonic()
                        engine.generate(wav, exe, device, lambda msg, prefix=prefix: report(prefix + msg),
                                        stop, debug, preset, (lang,), detailed=True, benchmark=True)
                        timings.append(time.monotonic()-start)
                        texts[lang] = target.read_text(encoding="utf-8")
                samples[preset] = texts
                total = sum(timings)
                stages = ", ".join(f"{k} {s:.1f}s" for k, s in zip(languages, timings))
                lines.append(f"\n{preset} · {total:.1f}s ({stages}) · {total/duration:.2f}× duration · peak {memory.peak()}")
                for lang, srt in texts.items():
                    current = dialogue(srt)
                    reference = samples.get("Quality", {}).get(lang)
                    diff = compare(dialogue(reference), current) if reference else f"{len(current)} cues"
                    if reference and preset != "Quality":
                        diff += " · " + timing_changes(reference, srt)
                    lines.append(f"  {lang} · {diff}")
                    if len(current) < 4:
                        lines.append("  Sparse dialogue · try another start time.")
            except InterruptedError:
                raise
            except Exception as exc:
                reason = str(exc) if isinstance(exc, engine.Stalled) else type(exc).__name__
                lines.append(f"\n{preset} failed · {reason}")
                debug.add(f"{preset} failed · {diagnostics.setup_failure(exc)}")
        if include_plamo:
            source = next((p for p in ("Balanced", "Quality", "Fast")
                           if samples.get(p, {}).get("ja")), None)
            if not source:
                lines.append("No Japanese transcript for PLaMo.")
            else:
                wav.with_suffix(".en.srt").unlink(missing_ok=True)
                wav.with_suffix(".ja.srt").write_text(samples[source]["ja"], encoding="utf-8")
                try:
                    plamo.setup(report, stop)
                    start = time.monotonic()
                    with GPUMemory(folder) as memory:
                        failed = set()
                        plamo.run([wav], failed, lambda *_: None, report, stop, debug, sample=True)
                    if failed:
                        raise ValueError("PLaMo sample failed")
                    english = wav.with_suffix(".en.srt").read_text(encoding="utf-8")
                    samples["PLaMo"] = {"en": english}
                    lines.append(f"PLaMo from {source} · {time.monotonic()-start:.1f}s · peak {memory.peak()}")
                except InterruptedError:
                    raise
                except Exception as exc:
                    debug.add(diagnostics.setup_failure(exc))
                    lines.append("PLaMo failed · see diagnostics")
    debug.add("\n".join(lines))
    return "\n".join(lines), samples
