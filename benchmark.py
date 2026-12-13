"""Compare settings on identical audio. Never export the sample subtitles."""
import difflib
from pathlib import Path
import re
import subprocess
import tempfile
import time
import wave

import engine


class GPUMemory:
    """Sample total dedicated and shared GPU allocations across Windows adapters."""
    def __init__(self, folder):
        self.path = folder / "gpu.txt"
        self.proc = None

    def __enter__(self):
        script = """
        $ErrorActionPreference='Stop'
        while ($true) {
          $a=Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUAdapterMemory
          if (!$a) {exit 1}
          $bytes=0
          foreach ($g in $a) { $bytes += [int64]$g.DedicatedUsage + [int64]$g.SharedUsage }
          [Console]::WriteLine($bytes)
          Start-Sleep -Milliseconds 750
        }
        """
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
        values = [int(line) for line in self.path.read_bytes().splitlines() if line.isdigit()]
        return f"{max(values)/2**20:.0f} MiB" if values and max(values) else "N/A"


def dialogue(srt):
    blocks = re.split(r"\n\s*\n", srt.strip())
    return [" ".join(block.splitlines()[2:]) for block in blocks if "-->" in block]


def compare(reference, current):
    a, b = "".join(reference), "".join(current)
    ratio = difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()
    return f"{len(current)} cues · {100*(1-ratio):.1f}% text difference"


def run(video, exe, device, languages, report, stop, debug):
    lines = [f"Large-v3 · {device} · {' + '.join(languages)}",
             "GPU peak includes other apps and shared memory. Text compared with Quality."]
    samples = {}
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        wav = folder / "sample.wav"
        report("Extracting first 90 seconds")
        subprocess.run([exe.parent / "ffmpeg.exe", "-nostdin", "-v", "error", "-i", video,
                        "-t", "90", "-vn", "-ar", "16000", "-ac", "1", wav],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), timeout=120)
        with wave.open(str(wav)) as audio:
            duration = audio.getnframes() / audio.getframerate()
        if not duration:
            raise ValueError("Empty sample")
        lines.append(f"{duration:.1f}s sample · timings include model startup")
        # Keep model downloads and first-run kernel initialization out of timings.
        report("Warming up Large-v3")
        try:
            engine.generate(wav, exe, device, lambda msg: report("Warm-up · " + msg),
                            stop, debug, "Balanced", (languages[0],))
        except InterruptedError:
            raise
        except Exception as exc:
            debug.add(f"Warm-up failed · {type(exc).__name__}")
            lines.append("Warm-up failed. First successful run may include initialization.")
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
                        start = time.monotonic()
                        engine.generate(wav, exe, device, lambda msg: report(prefix + msg),
                                        stop, debug, preset, (lang,))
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
                    lines.append(f"  {lang} · {diff}")
            except InterruptedError:
                raise
            except Exception as exc:
                lines.append(f"\n{preset} failed · {type(exc).__name__}")
                debug.add(f"{preset} failed · {type(exc).__name__}")
    debug.add("\n".join(lines))
    return "\n".join(lines), samples
