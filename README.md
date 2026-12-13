# Subtitle Generator

Portable Windows x64 preview for Japanese videos. Download **SubtitleGenerator-Windows-x64** from the latest successful [Actions run](https://github.com/johnathanluong/subtitle-generator/actions/workflows/windows.yml). Sign in to GitHub to download artifacts. Extract the whole ZIP to a new writable folder on Windows 11. Keep the executable and its supporting folders together.

1. Launch **SubtitleGenerator.exe**. Add or drop videos.
2. Choose **CPU**, **NVIDIA CUDA**, or **AMD ROCm · experimental**. Run the AMD test below before trying a full queue on Radeon.
3. Click **Generate subtitles**. On first use, allow about 4.5 GB of downloads and at least 10 GB of free space. The app checks the XXL archive against the digest recorded by the build. XXL manages the Large-v3 download. Keep the runtime folder for future runs.
4. Look for `movie.ja.srt` and `movie.en.srt` next to the video. Double-click a row to open its folder. Hover over failed rows for details.

Start with a short clip. This preview runs two independent Faster Whisper XXL Large-v3 passes over the audio. English uses direct Whisper translation. Timing may differ between languages. Contextual LLM translation and cue-level resume are pending. Stop and restart to skip completed files. Existing files always win, including matching names from other videos in the same folder. Keep distinct video stems. Test offline after initial downloads.

## Test AMD GPU

Add one video with clear speech in the first 30 seconds and select **Test AMD GPU**. The test runs both passes on a temporary sample, even if subtitles already exist. It never replaces your subtitles. It selects AMD mode for the next queue. Switch back to CPU manually if needed.

The optional setup copies the XXL folder, including cached models, to amd-245-493 and replaces only the copy's native CTranslate2 components with [OpenNMT's Windows ROCm wheel](https://github.com/OpenNMT/CTranslate2/releases/tag/v4.9.3) and [AMD runtime libraries](https://opennmt.net/CTranslate2/building_rocm_windows.html). This is an experimental combination. Allow another 1.32 GB of downloads and at least 10 GB of free space. Use a short writable path. No driver changes or system-wide installs. Removing the amd-245-493 folder with the app closed resets the optional setup.

**Diagnostics → Copy report** gives Windows and adapter details, HIP device and memory checks, task timings, exit codes and rocBLAS matrix-call counts. Review the report before sharing. The app never sends it automatically. The driver version from Windows may differ from the Adrenalin marketing version. The API name cuda also selects HIP in the ROCm build.

A positive test requires a usable SRT and rocBLAS trace evidence in each successful pass. A detected CPU fallback, failed process or missing evidence blocks that pass from publishing. An unverified result can also mean tracing was unavailable. The trace establishes GPU library use, not performance or translation quality.

## Build and licenses

Push to main or run **Portable Windows** manually. See the workflow for exact build steps. Run `python -m unittest` for engine tests. For a source run, put the extracted [XXL Windows release](https://github.com/Purfview/whisper-standalone-win/releases/tag/Faster-Whisper-XXL) under runtime/ and run app.py with PySide6 Essentials installed.

Application source is GPLv3 (LICENSE). The portable folder includes dynamically loaded [Qt and PySide6 6.8.3](https://download.qt.io/archive/qt/6.8/6.8.3/) under LGPLv3 with applicable notices. [PySide source](https://code.qt.io/cgit/pyside/pyside-setup.git/tree/?h=v6.8.3). The [Python runtime](https://www.python.org/downloads/source/) and [PyInstaller bootloader](https://pyinstaller.org/en/stable/license.html) retain their respective licenses. Faster Whisper XXL and the model are obtained separately and subject to upstream terms.
