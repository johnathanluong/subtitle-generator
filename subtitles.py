"""Validate each SRT cue and plan non-destructive reuse of previous outputs."""
from collections import Counter
import re

TIME = r"(\d{2,}):([0-5]\d):([0-5]\d),(\d{3})"
TIMING = re.compile(TIME + r"[ \t]+-->[ \t]+" + TIME)


def milliseconds(parts):
    h, m, s, ms = map(int, parts)
    return ((h*60+m)*60+s)*1000+ms


def parse(text):
    rows = []
    last = -1
    text = text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    for n, block in enumerate(re.split(r"\n(?:[ \t]*\n)+", text.strip()), 1):
        parts = block.splitlines()
        if len(parts) < 3 or parts[0].strip() != str(n):
            raise ValueError(f"Missing text or invalid SRT numbering at cue {n}")
        timing = parts[1].strip()
        match = TIMING.fullmatch(timing)
        if not match:
            raise ValueError(f"Invalid SRT timestamp at cue {n}")
        start, end = milliseconds(match.groups()[:4]), milliseconds(match.groups()[4:])
        if start < last or end <= start:
            raise ValueError(f"Invalid SRT time order at cue {n}")
        body = " ".join(parts[2:]).strip()
        if not body or "-->" in body or "\x00" in body:
            raise ValueError(f"Malformed SRT text at cue {n}")
        rows.append((str(n), timing, body))
        last = start
    return rows


def existing(video, lang):
    target = video.with_suffix(f".{lang}.srt")
    if not target.exists():
        return False
    try:
        parse(target.read_text(encoding="utf-8-sig"))
    except (ValueError, OSError) as exc:
        raise ValueError(f"Check existing {lang} SRT · invalid or unreadable") from exc
    if video.exists() and target.stat().st_mtime_ns < video.stat().st_mtime_ns:
        raise ValueError(f"Check existing {lang} SRT · older than video")
    return True


def plan(files, mode):
    keys = [str(video.with_suffix(".en.srt").resolve()).casefold() for video in files]
    counts = Counter(keys)
    blocked = {}
    whisper = plamo = False
    for i, (key, video) in enumerate(zip(keys, files)):
        if counts[key] > 1:
            blocked[i] = "Output conflict · rename one of the videos"
            continue
        try:
            en = existing(video, "en")
            if mode == "plamo" and en:
                continue
            ja = mode != "en" and existing(video, "ja")
            whisper |= (mode != "en" and not ja) or (mode != "plamo" and not en)
            plamo |= mode == "plamo" and not en
        except (OSError, ValueError) as exc:
            blocked[i] = str(exc) if isinstance(exc, ValueError) else "Cannot inspect subtitles"
    return blocked, whisper, plamo
