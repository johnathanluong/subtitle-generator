# Subtitle Generator

Portable Windows x64 preview for Japanese videos. Download **SubtitleGenerator-Windows-x64** from the latest successful [Actions run](https://github.com/johnathanluong/subtitle-generator/actions/workflows/windows.yml). Sign in to GitHub to download artifacts. Extract the whole ZIP to a new writable folder on Windows 11. Keep the executable and its supporting folders together.

1. Launch **SubtitleGenerator.exe**. Add or drop videos.
2. Choose **CPU** for AMD systems. CUDA requires a compatible NVIDIA system. This preview has no verified AMD acceleration.
3. Click **Generate subtitles**. On first use, allow about 4.5 GB of downloads and at least 10 GB of free space. The app checks the XXL archive against the digest recorded by the build. XXL manages the Large-v3 download. Keep the runtime folder for future runs.
4. Look for `movie.ja.srt` and `movie.en.srt` next to the video. Double-click a row to open its folder. Hover over failed rows for details.

Start with a short clip. This preview runs two independent Faster Whisper XXL Large-v3 passes over the audio. English uses direct Whisper translation. Timing may differ between languages. Contextual LLM translation and cue-level resume are pending. Stop and restart to skip completed files. Existing files always win, including matching names from other videos in the same folder. Keep distinct video stems. Test offline after initial downloads.

## Build and licenses

Push to main or run **Portable Windows** manually. See the workflow for exact build steps. Run `python -m unittest` for engine tests. For a source run, put the extracted [XXL Windows release](https://github.com/Purfview/whisper-standalone-win/releases/tag/Faster-Whisper-XXL) under runtime/ and run app.py with PySide6 Essentials installed.

Application source is GPLv3 (LICENSE). The portable folder includes dynamically loaded [Qt and PySide6 6.8.3](https://download.qt.io/archive/qt/6.8/6.8.3/) under LGPLv3 with applicable notices. [PySide source](https://code.qt.io/cgit/pyside/pyside-setup.git/tree/?h=v6.8.3). The [Python runtime](https://www.python.org/downloads/source/) and [PyInstaller bootloader](https://pyinstaller.org/en/stable/license.html) retain their respective licenses. Faster Whisper XXL and the model are obtained separately and subject to upstream terms.
