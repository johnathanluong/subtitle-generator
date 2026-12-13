# Subtitle Generator

Portable Windows x64 preview for Japanese videos. Download **SubtitleGenerator-Windows-x64** from the latest successful [Actions run](https://github.com/johnathanluong/subtitle-generator/actions/workflows/windows.yml). Sign in to GitHub to download artifacts. Extract the whole ZIP to a new writable folder on Windows 11. Keep the executable and its supporting folders together.

1. Launch **SubtitleGenerator.exe**. Add or drop videos.
2. Choose **CPU**, **NVIDIA CUDA**, or **AMD ROCm · experimental**. Run the AMD test below before trying a full queue on Radeon.
3. Click **Generate subtitles**. On first use, allow about 4.5 GB of downloads and at least 10 GB of free space. The app checks the XXL archive against the digest recorded by the build. XXL manages the Large-v3 download. Keep the runtime folder for future runs.
4. Look for `movie.ja.srt` and `movie.en.srt` next to the video. Double-click a row to open its folder. Hover over failed rows for details.

Start with a short clip. The default runs two independent Faster Whisper XXL Large-v3 passes over the audio. English uses direct Whisper translation. Timing may differ between languages. Cue-level resume is pending. Stop and restart to skip completed files. Existing files always win, including matching names from other videos in the same folder. Keep distinct video stems. Test offline after initial downloads.

## Presets and benchmark

Balanced is the default. All presets use Large-v3 with Silero V5 VAD, a 0.45 threshold, 800 ms silence and 300 ms padding. Quality uses beam 5 and sequential decoding. Balanced uses beam 3 and batch size 4. Fast uses beam 1 and batch size 8. Try Quality if speech is missed or memory runs low. The queue groups up to 16 files per task to reuse one loaded model. Individual files retry separately on group failure.

Select a device and add a clip with clear speech near the start. **Benchmark** uses up to 30 seconds from the first file and runs Quality first without a warm-up. First-run downloads can skew timings. The AMD benchmark uses detailed tracing and stops a pass after 180 seconds without log, trace or model growth, or 360 seconds total. It continues with the next preset. These limits do not apply to regular generation. English only benchmarks one direct translation pass. Other modes benchmark both Whisper passes without running PLaMo. The reported GPU memory peak samples system-wide dedicated plus shared usage, including other applications. Unavailable counters show N/A. Timings include XXL startup. Text differences compare concatenated cue text with Quality and do not measure accuracy. Inspect actual subtitles in the result tabs. No benchmark subtitle files are retained.

**English only** skips Japanese transcription. **PLaMo** transcribes once or reuses an existing Japanese SRT and translates it with surrounding dialogue, retaining cue IDs and timestamps. The optional first use downloads [PLaMo 3 Translate 8B Q4_K_M](https://huggingface.co/pfnet/plamo-3-translate-8b-GGUF) and [llama.cpp b13171](https://github.com/ggml-org/llama.cpp/releases/tag/b13171) to the portable folder. Review the model's community license. Translation requires Vulkan and runs on localhost after XXL exits. Use unique file stems and confirm that any existing Japanese subtitles match the video.

## Test AMD GPU

Add one video with clear speech in the first 30 seconds and select **Test AMD GPU**. The test runs both passes on a temporary sample, even if subtitles already exist. It never replaces your subtitles. It selects AMD mode for the next queue. Switch back to CPU manually if needed.

The optional setup copies the XXL folder, including cached models, to amd-245-493 and replaces only the copy's native CTranslate2 components with [OpenNMT's Windows ROCm wheel](https://github.com/OpenNMT/CTranslate2/releases/tag/v4.9.3) and [AMD runtime libraries](https://opennmt.net/CTranslate2/building_rocm_windows.html). This is an experimental combination. Allow another 1.32 GB of downloads and at least 10 GB of free space. Use a short writable path. No driver changes or system-wide installs. Removing the amd-245-493 folder with the app closed resets the optional setup.

**Diagnostics → Copy report** gives Windows and adapter details, HIP device and memory checks, task timings, exit codes and rocBLAS matrix-call counts during tests and generation. Review the report before sharing. The app never sends it automatically. The driver version from Windows may differ from the Adrenalin marketing version. The API name cuda also selects HIP in the ROCm build.

A positive test requires a usable SRT and rocBLAS trace evidence in each successful pass. A detected CPU fallback, failed process or missing evidence blocks that pass from publishing. An unverified result can also mean tracing was unavailable. The trace establishes GPU library use, not performance or translation quality.

## Build and licenses

Push to main or run **Portable Windows** manually. See the workflow for exact build steps. Run `python -m unittest` for engine tests. For a source run, put the extracted [XXL Windows release](https://github.com/Purfview/whisper-standalone-win/releases/tag/Faster-Whisper-XXL) under runtime/ and run app.py with PySide6 Essentials installed.

Application source is GPLv3 (LICENSE). The portable folder includes dynamically loaded [Qt and PySide6 6.8.3](https://download.qt.io/archive/qt/6.8/6.8.3/) under LGPLv3 with applicable notices. [PySide source](https://code.qt.io/cgit/pyside/pyside-setup.git/tree/?h=v6.8.3). The [Python runtime](https://www.python.org/downloads/source/) and [PyInstaller bootloader](https://pyinstaller.org/en/stable/license.html) retain their respective licenses. Faster Whisper XXL and the model are obtained separately and subject to upstream terms.

Normal AMD runs use the same rocBLAS trace as the benchmark. Allow extra temporary disk space for long videos. Diagnostics shows trace growth and the number of temporary subtitles. If XXL reports completion for a single input or writes all expected SRTs, the app waits for exit. After 180 seconds without further log, trace, model or output growth during that wait, it stops XXL. Interrupted or failed AMD jobs may leave a uniquely named `*.recovered.srt` beside the video. Inspect these for missing or incomplete cues. They are never used automatically for translation.
