"""CI smoke test with public sample audio, independent of the user's runtime."""
from pathlib import Path
import io
import os
from contextlib import contextmanager
from unittest.mock import patch
import shutil
import subprocess
import tempfile
import urllib.request

import diagnostics
import engine
import plamo
import segments
import subtitles
import wave


@contextmanager
def patch_model(root):
    # Exercise the actual pinned server download without fetching the 5.28 GB model.
    with patch.multiple(plamo, ROOT=root, SERVER=root/"server", MODEL=root/"first.wav"):
        yield


def check_segments(exe, root, source):
    # Exercise extraction, segmentation, real XXL multi-input inference and merging.
    video = root/"speech.wav"
    with wave.open(str(source)) as audio, wave.open(str(video), "wb") as output:
        output.setparams(audio.getparams())
        data = audio.readframes(audio.getnframes())
        pause = bytes(audio.getframerate()*audio.getnchannels()*audio.getsampwidth())
        output.writeframes((data + pause)*4)
    original = engine.arguments
    def tiny_args(*args):
        flags = original(*args)
        flags[flags.index("--language")+1] = "en"
        flags[flags.index("--model")+1] = "tiny"
        return flags
    dest = segments.output_for(video)
    with patch.object(engine,"arguments",tiny_args), patch.object(segments,"CACHE",root/"cache"):
        segments.transcribe(video,dest,exe,"cpu","Balanced",("ja",),print,lambda:False,diagnostics.Silent())
    rows = subtitles.parse(dest.with_suffix(".ja.srt").read_text(encoding="utf-8"))
    assert subtitles.milliseconds(subtitles.TIMING.fullmatch(rows[-1][1]).groups()[4:]) > 30000


def main():
    exe = engine.executable()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        first = root / "first.wav"
        second = root / "second.wav"
        urllib.request.urlretrieve(
            "https://raw.githubusercontent.com/ggml-org/whisper.cpp/v1.9.6/samples/jfk.wav", first)
        shutil.copyfile(first, second)
        with patch_model(root):
            plamo.setup(lambda _: None, lambda: False)
            server = next(plamo.SERVER.rglob("llama-server.exe"))
            subprocess.run([server, "--log-verbosity", "3", "--log-colors", "off", "--log-file",
                            root/"native.log", "--version"], cwd=server.parent, check=True, timeout=60)
        for preset in engine.PRESETS:
            target = root / preset
            target.mkdir()
            print("Testing", preset, flush=True)
            result = subprocess.run([exe, first, second, "--language", "en", "--model", "tiny",
                                     "--device", "cpu", "--compute_type", "int8", "--task", "transcribe",
                                     "--output_format", "srt", "--output_dir", target, "--beep_off",
                                     "--print_progress", *engine.options(preset)],
                                    cwd=exe.parent, stdin=subprocess.DEVNULL, timeout=240,
                                    env={**os.environ,"CT2_VERBOSE":"1"}, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT)
            print(result.stdout.decode(errors="replace"))
            assert diagnostics.xxl_device(io.BytesIO(result.stdout)) == "CPU"
            result.check_returncode()
            for source in (first, second):
                engine.publish(target / (source.stem + ".srt"), target / (source.stem + ".checked"))

        check_segments(exe, root, first)


if __name__ == "__main__":
    main()
