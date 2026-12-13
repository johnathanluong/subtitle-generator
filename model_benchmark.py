"""Compare timed transcripts on identical, temporary PCM windows."""

from pathlib import Path
import tempfile
import time
import unicodedata
import wave

import benchmark
import diagnostics
import engine
import segments
import speech_asr as speech
import speech_runtime as runtime
import subtitles


def normalized(text):
    return "".join(
        c
        for c in unicodedata.normalize("NFKC", text)
        if not c.isspace() and not unicodedata.category(c).startswith("P")
    )


def cer(reference, hypothesis):
    a, b = normalized(reference), normalized(hypothesis)
    if not a:
        raise ValueError("Reference needs letters or numbers")
    row = list(range(len(b) + 1))
    for i, left in enumerate(a, 1):
        new = [i]
        for j, right in enumerate(b, 1):
            new.append(min(row[j] + 1, new[-1] + 1, row[j - 1] + (left != right)))
        row = new
    return row[-1] / len(a)


def windows(duration, offset, length):
    if not 0 <= offset < duration:
        raise ValueError("Sample start is outside the video")
    last = max(0, duration - length)
    starts = [offset]
    for pos in (last // 2, last, 0):
        if len(starts) < 3 and all(abs(pos - s) >= length for s in starts):
            starts.append(pos)
    return [(s, min(duration, s + length)) for s in starts]


def coverage(text, regions):
    rows = subtitles.parse(text) if text else []
    spans = []
    for _, timing, _ in rows:
        g = subtitles.TIMING.fullmatch(timing).groups()
        a, b = subtitles.milliseconds(g[:4]), subtitles.milliseconds(g[4:])
        if spans and a <= spans[-1][1]:
            spans[-1] = (spans[-1][0], max(b, spans[-1][1]))
        else:
            spans.append((a, b))
    overlap = [sum(max(0, min(b, d) - max(a, c)) for a, b in spans) for c, d in regions]
    total = sum(d - c for c, d in regions)
    fraction = f"{sum(overlap) / total:.0%}" if total else "N/A"
    missing = [a for (a, _), n in zip(regions, overlap) if not n]
    return rows, fraction, missing


def samples(video, folder, offset, length, note, stop):
    note("Preparing benchmark audio")
    source = folder / "audio.wav"
    segments.extract(video, source, runtime.ffmpeg(), stop)
    result = []
    with wave.open(str(source)) as audio:
        for i, (a, b) in enumerate(windows(audio.getnframes() // 16, offset * 1000, length * 1000)):
            wav = folder / f"sample{i}.wav"
            segments.slice_wav(audio, segments.Clip(a, a, b, b), wav)
            result.append((wav, a, b, speech.detect(wav, stop)))
    return result


def run(video, profile, note, stop, debug, offset, length, reference="", whisper=None):
    lines = [
        "Speech recognition · downloads, extraction and shared Silero VAD excluded",
        "Coverage = detected speech time overlapped by cues. Cue times are video-relative.",
    ]
    data = {}

    def log(line):
        lines.append(line)
        debug.add(line)

    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        runtime.setup([], note, stop)
        clips = samples(video, folder, offset, length, note, stop)
        seconds = sum(b - a for _, a, b, _ in clips) / 1000
        log(f"{len(clips)} samples · {seconds:.1f}s total")

        def compare(label, infer, load, memory):
            results = {}
            elapsed = 0
            recognized = 0
            for i, (wav, a, b, regions) in enumerate(clips):
                engine.check(stop)
                title = f"{segments.stamp(a)} – {segments.stamp(b)}"

                def progress(msg, i=i):
                    note(f"{label} · {i + 1}/{len(clips)} · {msg}")

                progress("Transcribing")
                start = time.monotonic()
                text = infer(wav, regions, progress)
                duration = time.monotonic() - start
                elapsed += duration
                rows, fraction, missed = coverage(text, regions)
                recognized += len(rows)
                stats = f"{title} · {duration:.2f}s · {len(rows)} cues · coverage {fraction} · {len(missed)} missed"
                if i == 0 and normalized(reference):
                    stats += f" · CER {cer(reference, ''.join(r[2] for r in rows)):.1%}"
                log(stats)
                timed = segments.cues(text, segments.Clip(a, a, b, b))
                results[title] = speech.render(timed) or "(No speech recognized)"
                if missed:
                    results[title] += "\nUncovered speech starts · " + ", ".join(
                        segments.stamp(a + x) for x in missed
                    )
            peak = memory.peak()
            if not recognized:
                raise ValueError("No speech recognized in any sample")
            log(
                f"{label} · load {load} · {elapsed:.2f}s · {seconds / max(0.001, elapsed):.2f}× real time · peak {peak}"
            )
            data[label] = results

        for model in profile.models:
            engine.check(stop)
            log(f"\n{model.label} · Q8")
            try:
                gpu = speech.device(stop, debug)
                runtime.setup([model], note, stop)
                note(f"Loading {model.label}")
                with (
                    benchmark.GPUMemory(folder) as memory,
                    speech.worker(model, profile.code, gpu, stop, debug) as (call, load),
                ):
                    compare(
                        model.label,
                        lambda wav, regions, progress: speech.transcribe(wav, regions, call, progress, stop)[
                            0
                        ],
                        f"{load:.2f}s on {gpu}",
                        memory,
                    )
            except InterruptedError:
                raise
            except Exception as exc:
                log(f"{model.label} failed · {diagnostics.setup_failure(exc)}")
        if whisper:
            log("\nWhisper Large-v3 · Balanced · startup included per clip")
            try:
                exe, device = whisper()

                def run_xxl(wav, regions, progress):
                    if not regions:
                        return ""
                    engine.generate(
                        wav,
                        exe,
                        device,
                        progress,
                        stop,
                        debug,
                        "Balanced",
                        (profile.code,),
                        benchmark=True,
                        detailed=device == "amd",
                    )
                    return wav.with_suffix(f".{profile.code}.srt").read_text(encoding="utf-8")

                with benchmark.GPUMemory(folder) as memory:
                    compare("Whisper", run_xxl, "included", memory)
            except InterruptedError:
                raise
            except Exception as exc:
                log(f"Whisper failed · {diagnostics.setup_failure(exc)}")
    return "\n".join(lines), data
