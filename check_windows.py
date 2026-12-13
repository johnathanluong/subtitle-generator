"""CI smoke test with public sample audio, independent of the user's runtime."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import urllib.request

import engine


def main():
    exe = engine.executable()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        first = root / "first.wav"
        second = root / "second.wav"
        urllib.request.urlretrieve(
            "https://raw.githubusercontent.com/ggml-org/whisper.cpp/v1.9.6/samples/jfk.wav", first)
        shutil.copyfile(first, second)
        for preset in engine.PRESETS:
            target = root / preset
            target.mkdir()
            print("Testing", preset, flush=True)
            result = subprocess.run([exe, first, second, "--language", "en", "--model", "tiny",
                                     "--device", "cpu", "--compute_type", "int8", "--task", "transcribe",
                                     "--output_format", "srt", "--output_dir", target, "--beep_off",
                                     "--print_progress", *engine.options(preset)],
                                    cwd=exe.parent, stdin=subprocess.DEVNULL, timeout=240)
            result.check_returncode()
            for source in (first, second):
                engine.publish(target / (source.stem + ".srt"), target / (source.stem + ".checked"))


if __name__ == "__main__":
    main()
