"""Portable dependencies pinned to speech.cpp v0.18.0 and its model catalog."""

from dataclasses import dataclass
from pathlib import Path
import tempfile
import zipfile

import engine

ROOT = engine.ROOT / "speech"
VERSION = "0.18.0"
BIN = ROOT / VERSION / "speech.exe"
FFMPEG = ROOT / "ffmpeg.exe"
ARCHIVE = (
    "https://github.com/nyosegawa/speech.cpp/releases/download/v0.18.0/speech-0.18.0-windows-x64-vulkan.zip"
)
DIGEST = "b77068a7a03bad90e9d3f1727f064f3bdd1a379d28ad59f43ac4669f256f6d6c"
WHEEL = (
    "https://files.pythonhosted.org/packages/2c/c6/fa760e12a2483469e2bf5058c5faff664acf66cadb4df2ad6205b016a73d/"
    "imageio_ffmpeg-0.6.0-py3-none-win_amd64.whl"
)
WHEEL_HASH = "02fa47c83703c37df6bfe4896aab339013f62bf02c5ebf2dce6da56af04ffc0a"


@dataclass(frozen=True)
class Model:
    label: str
    repo: str
    revision: str
    filename: str
    digest: str

    @property
    def path(self):
        return ROOT / self.filename

    @property
    def url(self):
        return f"https://huggingface.co/{self.repo}/resolve/{self.revision}/{self.filename}"


VAD = Model(
    "Silero",
    "sakasegawa/silero-vad-GGUF",
    "7fcb7aa2a70c312f8579fc987b3e1cdecf9321ca",
    "silero-vad-309K-v6.2-F32.gguf",
    "2fc312514e5fc4fa4ffd02b25c76a4853fa4130e8fb9777d01502183b01238cb",
)
HAAS = Model(
    "Haas",
    "sakasegawa/Haas-ja-v1.0-GGUF",
    "8cd7a68b89e6e602a8dbad980d0e048cdd998169",
    "Haas-616M-ja-v1.0-Q8_0.gguf",
    "cd5f60b2f1c411404b83fca4a65e3ce30a26d9e951b6a346529e65f22758afeb",
)
PARAKEET = Model(
    "Parakeet Dialogue",
    "sakasegawa/parakeet-tdt_ctc-0.6b-ja-dialogue-GGUF",
    "e61a8410766c464040e5c03bdafa75e39f885548",
    "parakeet-tdt_ctc-0.6B-ja-dialogue-Q8_0.gguf",
    "d0239343a9148010e54e55e24b703395a356a06d50980494b3f2d15ac26d3ab3",
)


def ffmpeg():
    if FFMPEG.is_file():
        return FFMPEG
    exe = engine.executable()
    if exe and (exe.parent / "ffmpeg.exe").is_file():
        return exe.parent / "ffmpeg.exe"
    return FFMPEG


def missing(models):
    return [path for path in [BIN, ffmpeg(), VAD.path, *(m.path for m in models)] if not path.is_file()]


def setup(models, report, stop):
    ROOT.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        folder = Path(tmp)
        if not BIN.is_file():
            archive = folder / "speech.zip"
            engine.download(ARCHIVE, archive, DIGEST, report, stop)
            with zipfile.ZipFile(archive) as z:
                z.extractall(folder / "bin")
            (exe,) = (folder / "bin").rglob("speech.exe")
            exe.parent.rename(BIN.parent)
        if not ffmpeg().is_file():
            wheel = folder / "ffmpeg.zip"
            engine.download(WHEEL, wheel, WHEEL_HASH, report, stop)
            with zipfile.ZipFile(wheel) as z:
                (name,) = [n for n in z.namelist() if n.endswith(".exe") and "ffmpeg" in n]
                z.extract(name, folder)
            (folder / name).rename(FFMPEG)
        for model in (VAD, *models):
            engine.check(stop)
            if not model.path.is_file():
                path = folder / model.filename
                engine.download(model.url, path, model.digest, report, stop)
                path.rename(model.path)
