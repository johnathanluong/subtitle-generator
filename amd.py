"""Experimental, isolated Faster Whisper XXL ROCm runtime for Windows x64."""
import hashlib
import io
import os
from pathlib import Path
import shutil
import tempfile
import urllib.request
import zipfile

import engine

VERSION = "XXL r245.4 / CT2 4.9.3 cp310 / HIP 7.2"
BASE = "https://repo.radeon.com/rocm/windows/rocm-rel-7.2/"
PACKAGES = {
    "ct2": ("https://github.com/OpenNMT/CTranslate2/releases/download/v4.9.3/"
            "rocm-python-wheels-Windows.zip",
            "4d472527533ceccb23cc63c07e9f2c6d629a12f25b965c92ef4f8ceb8843e665"),
    "core": (BASE + "rocm_sdk_core-7.2.0.dev0-py3-none-win_amd64.whl",
             "f8dac46ea54d570dd73a694e9f6793e80889a8168dd484be57b0d2f65079dde3"),
    "libraries_custom": (BASE + "rocm_sdk_libraries_custom-7.2.0.dev0-py3-none-win_amd64.whl",
                         "29a155b8f0da7b4ea05481ba665dc08749462a66bfc7cee27a6976bdea41f0cc"),
}
DEST = engine.ROOT / "amd-245-493"
EXT = "_ext.cp310-win_amd64.pyd"


def download(name, path, report, stop):
    url, checksum = PACKAGES[name]
    sha = hashlib.sha256()
    with urllib.request.urlopen(url, timeout=90) as response, path.open("wb") as out:
        while data := response.read(1024 * 1024):
            engine.check(stop)
            sha.update(data)
            out.write(data)
            report(engine.download_status("AMD setup · " + name, out.tell(), response.headers.get("Content-Length")))
    if sha.hexdigest() != checksum:
        raise ValueError(f"Invalid checksum for {name}")


def unpack(name, path, target, stop):
    ct = target / "_xxl_data/ctranslate2"
    with zipfile.ZipFile(path) as archive:
        if name == "ct2":
            wheel = next(n for n in archive.namelist() if "-cp310-cp310-win_amd64.whl" in n)
            with zipfile.ZipFile(io.BytesIO(archive.read(wheel))) as package:
                for filename in [EXT, "ctranslate2.dll", "libiomp5md.dll"]:
                    (ct / filename).write_bytes(package.read("ctranslate2/" + filename))
        else:
            prefix = f"_rocm_sdk_{name}/bin/"
            for item in archive.namelist():
                engine.check(stop)
                if not item.startswith(prefix) or item.endswith("/"):
                    continue
                rel = item[len(prefix):]
                if not (rel.endswith(".dll") or rel.startswith(("rocblas/", "hipblaslt/"))):
                    continue
                dest = ct / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(item) as src, dest.open("wb") as out:
                    shutil.copyfileobj(src, out, 1024 * 1024)


def prepare(exe, report, stop, fetch=download):
    if (DEST / exe.name).is_file():
        return DEST / exe.name
    if not (exe.parent / "_xxl_data/ctranslate2" / EXT).is_file():
        raise RuntimeError("Expected XXL r245.4 with Python 3.10")
    with tempfile.TemporaryDirectory(dir=engine.ROOT) as tmp:
        target = Path(tmp) / "staging"
        report("Preparing isolated XXL runtime")
        def copy(src, dest):
            engine.check(stop)
            return shutil.copy2(src, dest)
        shutil.copytree(exe.parent, target, copy_function=copy,
                        ignore=shutil.ignore_patterns("*.log", "*.srt"))
        for name in PACKAGES:
            archive = Path(tmp) / name
            fetch(name, archive, report, stop)
            report(f"Unpacking {name}")
            unpack(name, archive, target, stop)
            archive.unlink()
        target.rename(DEST)
    return DEST / exe.name


def environment(exe, trace):
    libs = exe.parent / "_xxl_data/ctranslate2"
    return {"PATH": str(libs) + os.pathsep + os.environ.get("PATH", ""),
            "ROCBLAS_TENSILE_LIBPATH": str(libs / "rocblas/library"),
            "HIPBLASLT_TENSILE_LIBPATH": str(libs / "hipblaslt/library"),
            "ROCBLAS_LAYER": "1", "ROCBLAS_LOG_TRACE_PATH": str(trace),
            "CT2_VERBOSE": "1"}


def test_clip(video, exe, report, stop, diagnostic):
    """Exercise XXL without touching the source video's existing subtitles."""
    import subprocess
    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "sample.wav"
        report("Extracting first 30 seconds")
        subprocess.run([exe.parent / "ffmpeg.exe", "-nostdin", "-v", "error",
                        "-i", video, "-t", "30", "-vn", "-ar", "16000",
                        "-ac", "1", wav], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                       timeout=60, creationflags=subprocess.CREATE_NO_WINDOW, check=True)
        return engine.generate(wav, exe, "amd", report, stop, diagnostic)
