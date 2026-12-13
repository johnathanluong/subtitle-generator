"""Independent short WAV inputs with overlap, merged on the source timeline."""
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import wave

import diagnostics
import engine
import subtitles

CACHE = engine.ROOT / "segment-cache"


@dataclass(frozen=True)
class Clip:
    start: int  # ms including context
    left: int   # ms owned by this clip
    right: int
    end: int


def extract(video, wav, ffmpeg, stop):
    # Observe pauses in the same mono PCM that is written, without trimming it.
    args = [ffmpeg, "-nostdin", "-nostats", "-i", video, "-vn", "-ar", "16000",
            "-ac", "1", "-af", "aformat=sample_rates=16000:channel_layouts=mono:sample_fmts=s16,"
            "silencedetect=noise=-38dB:d=0.35", "-c:a", "pcm_s16le", wav]
    with tempfile.TemporaryFile() as log, subprocess.Popen(
            args, stdout=subprocess.DEVNULL, stderr=log,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as proc:
        while proc.poll() is None:
            if stop():
                engine.terminate(proc)
                raise InterruptedError("Stopped")
            try:
                proc.wait(timeout=.25)
            except subprocess.TimeoutExpired:
                pass
        if proc.returncode:
            raise RuntimeError(f"FFmpeg audio extraction failed · exit {proc.returncode}")
        log.seek(0)
        pauses = []
        start = None
        for line in log:
            if b"silencedetect" not in line:
                continue
            match = re.search(rb"silence_(start|end): ([0-9.eE+-]+)", line)
            if match:
                ms = round(float(match[2])*1000)
                if match[1] == b"start":
                    start = ms
                elif start is not None:
                    pauses.append((start, ms))
                    start = None
        return pauses


def plan(duration, pauses):
    """Prefer the center of a pause. Fall back to a wider overlap in speech."""
    cuts = [(0, 0)]
    while duration - cuts[-1][0] > 28000:
        pos = cuts[-1][0]
        ideal = pos + 25000
        candidates = []
        for a, b in pauses:
            if b < pos+18000:
                continue
            if a > pos+27000:
                break
            lo = max(pos+18000, a+150)
            hi = min(pos+27000, b-150, duration-5000)
            if lo <= hi:
                point = max(lo, min(hi, (a+b)//2))
                candidates.append(point)
        if candidates:
            cuts.append((min(candidates, key=lambda t: abs(t-ideal)), 600))
        else:
            cuts.append((min(ideal, duration-5000), 1500))
    cuts.append((duration, 0))
    return [Clip(a-before, a, b, b+after) for (a,before),(b,after) in zip(cuts,cuts[1:])]


def slice_wav(audio, clip, path):
    audio.setpos(clip.start*16)
    with wave.open(str(path), "wb") as out:
        out.setparams((1, 2, 16000, 0, "NONE", "NONE"))
        out.writeframes(audio.readframes((clip.end-clip.start)*16))


def stamp(ms):
    seconds, frac = divmod(ms, 1000)
    minutes, sec = divmod(seconds, 60)
    hours, minute = divmod(minutes, 60)
    return f"{hours:02}:{minute:02}:{sec:02},{frac:03}"


def cues(text, clip):
    if not text.strip():
        return []
    result = []
    for _, timing, body in subtitles.parse(text):
        fields = subtitles.TIMING.fullmatch(timing).groups()
        start = clip.start + subtitles.milliseconds(fields[:4])
        end = min(clip.end, clip.start + subtitles.milliseconds(fields[4:]))
        if start >= end:
            raise ValueError("Cue outside audio clip")
        result.append((start, end, body))
    return result


def stitch(parts):
    """Choose one handoff in the overlap, preferring gaps in both predictions."""
    rows = []
    for clip, incoming in parts:
        if clip.left:
            low, high = clip.start, clip.left + (clip.left-clip.start)
            prior = [row for row in rows if row[1] >= low]
            reach = [row for row in incoming if row[0] <= high]
            if not reach:
                rows.extend(incoming)
                continue
            if not prior:
                rows.extend(incoming)
                continue
            # Move the handoff away from a cue if either side has a nearby boundary.
            points = {clip.left, low, high}
            points.update(t for a,b,_ in prior+reach for t in (a,b) if low <= t <= high)
            def cost(t, prior=prior, reach=reach, clip=clip):
                splits = sum(a < t < b for a,b,_ in prior+reach)
                return (splits, abs(t-clip.left), t)
            seam = min(points, key=cost)
            # If both decodes span the seam, keep the least truncated reading.
            while rows and rows[-1][0] >= seam:
                rows.pop()
            incoming = [r for r in incoming if r[1] > seam]
            if rows and incoming and rows[-1][1] > seam and incoming[0][0] < seam:
                a,b,old = rows[-1]
                c,d,new = incoming[0]
                if old == new or min(b,d)-max(a,c) >= .65*min(b-a,d-c):
                    rows[-1] = (min(a,c), max(b,d), old if b-a >= d-c else new)
                    incoming = incoming[1:]
            if rows and incoming:
                a,b,old = rows[-1]
                c,d,new = incoming[0]
                if old == new and c < b:
                    rows[-1] = (a,max(b,d),old)
                    incoming = incoming[1:]
                elif a < seam < b and c < seam < d:
                    rows[-1] = (a,seam,old)
                    incoming[0] = (seam,d,new)
        rows.extend(incoming)
    if not rows:
        raise ValueError("No speech detected in any segment")
    text = "\n".join(f"{i}\n{stamp(a)} --> {stamp(b)}\n{body}\n" for i,(a,b,body) in enumerate(rows,1))
    subtitles.parse(text)
    return text


def output_for(video):
    return video.with_name(video.stem + ".segmented" + video.suffix)


def prepare(files, mode):
    outputs = [output_for(v) for v in files]
    blocked, _, _ = subtitles.plan(outputs, mode)
    need_xxl = need_plamo = False
    for i, (video, dest) in enumerate(zip(files, outputs)):
        if i in blocked:
            continue
        try:
            ja = mode != "en" and dest.with_suffix(".ja.srt").exists()
            en = dest.with_suffix(".en.srt").exists()
            for lang, exists in (("ja",ja), ("en",en)):
                if exists and dest.with_suffix(f".{lang}.srt").stat().st_mtime_ns < video.stat().st_mtime_ns:
                    raise ValueError("Check segmented SRT · older than video")
            if mode == "plamo" and en:
                continue
            need_xxl |= (not ja and mode != "en") or (not en and mode != "plamo")
            need_plamo |= mode == "plamo" and not en
        except (OSError, ValueError) as exc:
            blocked[i] = str(exc) if isinstance(exc, ValueError) else "Cannot inspect source"
    return blocked, need_xxl, need_plamo


def transcribe(video, dest, exe, device, preset, languages, report, stop, debug):
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        wav = folder/"audio.wav"
        report("Extracting 16 kHz mono audio and locating pauses")
        pauses = extract(video, wav, exe.parent/"ffmpeg.exe", stop)
        with wave.open(str(wav), "rb") as audio:
            duration = (audio.getnframes()+15)//16
            if not duration:
                raise ValueError("No audio")
            clips = plan(duration, pauses)
            debug.add(f"Short segments · {len(clips)} clips · {len(pauses)} pauses · {duration} ms")
            for lang in languages:
                CACHE.mkdir(exist_ok=True)
                records = []
                for index, clip in enumerate(clips):
                    engine.check(stop)
                    path = folder/f"part{index:06}.wav"
                    slice_wav(audio, clip, path)
                    key = hashlib.sha256((f"v1|XXL245.4|large-v3|{device}|{lang}|{preset}|"
                                          + str(engine.options(preset))).encode() + path.read_bytes()).hexdigest()
                    cache = CACHE/(key+".json")
                    with wave.open(str(path), "rb") as part:
                        if not any(part.readframes(part.getnframes())):
                            store(cache, "")
                    records.append((path,cache,clip))
                for start in range(0,len(records),16):
                    engine.check(stop)
                    group = records[start:start+16]
                    pending = [r for r in group if not r[1].exists()]
                    if not pending:
                        continue
                    def progress(msg, pending=pending, lang=lang):
                        nonlocal active
                        if msg.startswith("Processing input "):
                            active = min(len(pending)-1,int(msg.split()[-1])-1)
                        part = int(pending[active][0].stem[4:])+1
                        report(f"{lang} · Clip {part}/{len(clips)} · {msg}")
                    active = 0
                    progress("Starting XXL")
                    decode(pending, folder, exe, device, preset, lang, progress, stop, debug)
                engine.check(stop)
                parts = [(clip,cues(json.loads(cache.read_text(encoding="utf-8")),clip))
                         for _,cache,clip in records]
                merged = folder/"merged.srt"
                merged.write_text(stitch(parts), encoding="utf-8")
                engine.publish(merged, dest.with_suffix(f".{lang}.srt"))
                debug.add(f"Published segmented {lang} · {len(parts)} clips · "
                          f"{sum(not rows for _,rows in parts)} without speech")
                for _,cache,_ in records:
                    try:
                        cache.unlink(missing_ok=True)
                    except OSError:
                        debug.add("Could not remove finished segment checkpoint")


def store(cache, text):
    with tempfile.NamedTemporaryFile(dir=CACHE, delete=False, mode="w", encoding="utf-8") as out:
        json.dump(text, out)
    os.replace(out.name, cache)


def decode(pending, folder, exe, device, preset, lang, progress, stop, debug):
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        args = engine.arguments([r[0] for r in pending], device, preset, lang, tmp)
        engine.invoke(exe, args, stop, debug if device == "amd" else None, progress)
        for path,cache,clip in pending:
            result = Path(tmp)/(path.stem+".srt")
            if not result.exists():
                raise ValueError(f"XXL missing output for clip {int(path.stem[4:])+1}")
            text = result.read_text(encoding="utf-8-sig")
            cues(text, clip)
            store(cache, text)


def queue(files, exe, device, preset, mode, languages, status, note, stop, debug):
    blocked, _, _ = prepare(files, mode)
    failed = set(blocked)
    for i,video in enumerate(files):
        engine.check(stop)
        dest = output_for(video)
        if i in blocked:
            status(i, blocked[i])
            continue
        needed = [lang for lang in languages if not dest.with_suffix(f".{lang}.srt").exists()]
        if not needed or (mode == "plamo" and dest.with_suffix(".en.srt").exists()):
            status(i, "Using existing segmented subtitles")
            continue
        def report(msg, i=i):
            status(i,msg)
            note(f"Video {i+1}/{len(files)} · {msg}")
        try:
            transcribe(video,dest,exe,device,preset,needed,report,stop,debug)
            status(i,"Saved · segmented " + ", ".join(needed))
        except InterruptedError:
            raise
        except Exception as exc:
            failed.add(i)
            debug.add(f"Video {i+1} · {diagnostics.setup_failure(exc)}")
            status(i,"Segment processing failed · See diagnostics")
    return failed
