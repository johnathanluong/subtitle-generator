"""Language profiles bind recognizers and compatible text translation adapters."""

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import tempfile
from typing import Callable

import diagnostics
import engine
import plamo
import segments
import speech_asr
import speech_runtime as runtime
import subtitles


@dataclass(frozen=True)
class Translation:
    name: str
    target: str
    run: Callable
    ready: Callable
    prompt: str


@dataclass(frozen=True)
class Profile:
    code: str
    name: str
    models: tuple
    translations: dict
    whisper: bool = False


PLAMO = Translation(
    "English · PLaMo (Vulkan)",
    "en",
    plamo.run,
    plamo.ready,
    "Download 5.32 GB of model and Vulkan runtime files? Review the "
    '<a href="https://huggingface.co/pfnet/plamo-3-translate-8b-GGUF">PLaMo Community License</a> '
    "before proceeding.",
)
PROFILES = {"ja": Profile("ja", "Japanese", (runtime.HAAS, runtime.PARAKEET), {"plamo": PLAMO}, whisper=True)}


@dataclass
class Plan:
    blocked: dict
    pending: set
    translate: set


def plan(files, profile, translation):
    codes = [profile.code] + ([translation.target] if translation else [])
    paths = [[v.with_suffix(f".{code}.srt").resolve() for code in codes] for v in files]
    counts = Counter(str(p).casefold() for group in paths for p in group)
    jobs = Plan({}, set(), set())
    for i, video in enumerate(files):
        try:
            if any(counts[str(p).casefold()] > 1 for p in paths[i]):
                raise ValueError("Output conflict · rename one of the videos")
            if not video.is_file():
                raise ValueError("Source file missing")
            if not subtitles.existing(video, profile.code):
                jobs.pending.add(i)
            if translation and not subtitles.existing(video, translation.target):
                jobs.translate.add(i)
        except (OSError, ValueError) as exc:
            jobs.pending.discard(i)
            jobs.blocked[i] = str(exc) if isinstance(exc, ValueError) else "Cannot inspect subtitles"
    return jobs


def generate(files, profile, model, translation, status, note, stop, debug):
    jobs = plan(files, profile, translation)
    failed = set(jobs.blocked)
    for i, reason in jobs.blocked.items():
        debug.add(f"Job {i + 1} · {reason}")
    for i in range(len(files)):
        if i not in jobs.pending:
            status(i, jobs.blocked.get(i, "Reusing existing subtitles"))
    if jobs.pending:
        runtime.setup([], note, stop)
        gpu = speech_asr.device(stop, debug)
        runtime.setup([model], note, stop)
        note(f"Loading {model.label} on {gpu}")
        with speech_asr.worker(model, profile.code, gpu, stop, debug) as (call, _):
            for i in sorted(jobs.pending):
                video = files[i]

                def report(msg, i=i):
                    status(i, msg)
                    note(f"Video {i + 1}/{len(files)} · {model.label} · {msg}")

                engine.check(stop)
                try:
                    with tempfile.TemporaryDirectory() as tmp:
                        wav = Path(tmp) / "audio.wav"
                        report("Extracting audio")
                        segments.extract(video, wav, runtime.ffmpeg(), stop)
                        report("Detecting speech · Silero")
                        regions = speech_asr.detect(wav, stop)
                        text, missed = speech_asr.transcribe(wav, regions, call, report, stop)
                        debug.add(f"Job {i + 1} · {len(regions)} regions · {len(missed)} empty")
                        if not text:
                            raise ValueError("No speech recognized")
                        path = Path(tmp) / "source.srt"
                        path.write_text(text, encoding="utf-8")
                        engine.check(stop)
                        engine.publish(path, video.with_suffix(f".{profile.code}.srt"))
                        status(i, "Saved · " + profile.code)
                except InterruptedError:
                    raise
                except Exception as exc:
                    failed.add(i)
                    status(i, "Recognition failed · See diagnostics")
                    debug.add(f"Job {i + 1} · {diagnostics.setup_failure(exc)}")
                    if isinstance(exc, (TimeoutError, BrokenPipeError)):
                        raise
    if translation and jobs.translate - failed:
        engine.check(stop)
        translation.run(files, failed, status, note, stop, debug)
    return failed
