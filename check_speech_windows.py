"""Exercise the fresh speech-only installation outside the portable artifact."""

from pathlib import Path
import os
import subprocess

import speech_runtime as runtime
import speech_asr


if __name__ == "__main__":
    runtime.setup([], lambda s: print(s) if " MB" not in s else None, lambda: False)
    assert runtime.BIN.is_file() and runtime.VAD.path.is_file()
    assert runtime.ffmpeg() == runtime.FFMPEG
    subprocess.run([runtime.FFMPEG, "-version"], check=True, timeout=20)
    if (Path(os.environ["SystemRoot"]) / "System32/vulkan-1.dll").exists():
        wav = runtime.ROOT / "silence.wav"
        subprocess.run(
            [runtime.FFMPEG, "-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono", "-t", "2", wav],
            check=True,
            timeout=20,
        )
        assert speech_asr.detect(wav, lambda: False) == []
    else:
        print("No Vulkan loader on this runner. Skipping speech.exe inference.")
