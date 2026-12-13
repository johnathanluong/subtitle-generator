# Subtitle Generator

Portable Windows x64 preview for Japanese videos. Download **SubtitleGenerator-Windows-x64** from the latest successful [Actions run](https://github.com/johnathanluong/subtitle-generator/actions/workflows/windows.yml). Sign in to GitHub to download artifacts. Extract the whole ZIP to a new writable folder on Windows 11. Keep the executable and its supporting folders together.

1. Launch **SubtitleGenerator.exe**. Add or drop videos.
2. The startup defaults are **AMD ROCm · experimental**, **Balanced**, and **Japanese + English · PLaMo (Vulkan)**. CPU, NVIDIA CUDA and direct Whisper translation remain available. Run the AMD test below before trying a full queue on Radeon.
3. Click **Generate subtitles**. On first use, allow about 4.5 GB of downloads and at least 10 GB of free space. The app checks the XXL archive against the digest recorded by the build. XXL manages the Large-v3 download. Keep the runtime folder for future runs.
4. Look for `movie.ja.srt` and `movie.en.srt` next to the video. Double-click a row to open its folder. Hover over failed rows for details.

Start with a short clip. PLaMo uses one Large-v3 Japanese pass and retains its cue times. Selecting Japanese + English without PLaMo runs two independent Whisper passes whose timings can differ. Completed PLaMo cues are checkpointed in the portable plamo folder until publication. Restart with the same Japanese SRT to resume. Checkpoints contain translated text. Existing SRTs are checked for syntax and age, never overwritten. Move malformed or older files aside after review. Videos sharing an output filename in a queue are flagged. A valid SRT may still be unrelated or incomplete, so check externally supplied subtitles. Test offline after initial downloads.

## Short segments

Check **Short segments** before generating to compare fresh transcription with an earlier result. The app leaves `movie.ja.srt` and `movie.en.srt` alone and writes `movie.segmented.ja.srt` and `movie.segmented.en.srt`. Select the segmented English file explicitly in your player. Existing segmented files are reused. Move them aside to regenerate another take.

FFmpeg decodes 16 kHz mono PCM. The app looks for pauses of at least 350 ms below −38 dB near each 25-second cut. When no pause is found, it extends context to 1.5 seconds on each side of the cut. Each WAV is a separate Whisper input, with up to 16 inputs per XXL process. Timestamps are offset back to the video timeline, overlapping predictions are reconciled and cues renumbered. Check dialogue near the joins. Automatic cuts may differ from manually chosen benchmark offsets and recognition can still vary.

Temporary audio is deleted after processing. Completed groups leave local text checkpoints under `segment-cache` until their merged SRT is saved. Relaunch the same job to reuse matching checkpoints. Benchmark and Test AMD GPU continue to use their own short samples.

## Presets and benchmark

Balanced is the default. All presets use Large-v3 with Silero V5 VAD, a 0.45 threshold, 800 ms silence and 300 ms padding. Quality uses beam 5 and sequential decoding. Balanced uses beam 3 and batch size 4. Fast uses beam 1 and batch size 8. Try Quality if speech is missed or memory runs low. The queue groups up to 16 files per task to reuse one loaded model. Individual files retry separately on group failure.

Select a device, then choose **Benchmark**. Set a start time and length (10–90 seconds) for the first video. Choose a section with clear speech and enable the optional untimed warm-up to reduce cold-start bias. GPU memory is sampled for child processes when Windows provides counters. N/A means the counter was unavailable. Text and timestamp changes compare against Quality, not a human reference. You can include a separate PLaMo pass using one transcript. Benchmark subtitles remain temporary. AMD test passes have a 180-second inactivity limit and 360-second total limit per pass.

**English only** skips Japanese transcription. **PLaMo** transcribes once or reuses an existing Japanese SRT and translates it with surrounding dialogue, retaining cue IDs and timestamps. The optional first use downloads [PLaMo 3 Translate 8B Q4_K_M](https://huggingface.co/pfnet/plamo-3-translate-8b-GGUF) and [llama.cpp b13171](https://github.com/ggml-org/llama.cpp/releases/tag/b13171) to the portable folder. Review the model's community license. Translation requires Vulkan and runs on localhost after XXL exits. When only translation remains, the app skips XXL and HIP. The model uses a local server and requires positive offload evidence. Keep the plamo folder to reuse the download and checkpoints.

## Test AMD GPU

Add one video with clear speech in the first 30 seconds and select **Test AMD GPU**. The test runs both passes on a temporary sample, even if subtitles already exist. It never replaces your subtitles. It selects AMD mode for the next queue. Switch back to CPU manually if needed.

The optional setup copies the XXL folder, including cached models, to amd-245-493 and replaces only the copy's native CTranslate2 components with [OpenNMT's Windows ROCm wheel](https://github.com/OpenNMT/CTranslate2/releases/tag/v4.9.3) and [AMD runtime libraries](https://opennmt.net/CTranslate2/building_rocm_windows.html). This is an experimental combination. Allow another 1.32 GB of downloads and at least 10 GB of free space. Use a short writable path. No driver changes or system-wide installs. Removing the amd-245-493 folder with the app closed resets the optional setup.

**Diagnostics → Copy report** gives Windows and adapter details, HIP device and memory checks, task timings, exit codes and rocBLAS matrix-call counts during tests or device placement during generation. Review the report before sharing. The app never sends it automatically. The driver version from Windows may differ from the Adrenalin marketing version. The API name cuda also selects HIP in the ROCm build.

A positive test requires a usable SRT and rocBLAS trace evidence in each successful pass. A detected CPU fallback, failed process or missing evidence blocks that pass from publishing. An unverified result can also mean tracing was unavailable. The trace establishes GPU library use, not performance or translation quality.

## Build and licenses

Push to main or run **Portable Windows** manually. See the workflow for exact build steps. Run `python -m unittest` for engine tests. For a source run, put the extracted [XXL Windows release](https://github.com/Purfview/whisper-standalone-win/releases/tag/Faster-Whisper-XXL) under runtime/ and run app.py with PySide6 Essentials installed.

Application source is GPLv3 (LICENSE). The portable folder includes dynamically loaded [Qt and PySide6 6.8.3](https://download.qt.io/archive/qt/6.8/6.8.3/) under LGPLv3 with applicable notices. [PySide source](https://code.qt.io/cgit/pyside/pyside-setup.git/tree/?h=v6.8.3). The [Python runtime](https://www.python.org/downloads/source/) and [PyInstaller bootloader](https://pyinstaller.org/en/stable/license.html) retain their respective licenses. Faster Whisper XXL and the model are obtained separately and subject to upstream terms.

Normal AMD runs check the XXL device banner, CTranslate2 placement or worker GPU memory after HIP initialization without continuous rocBLAS tracing. Placement signals do not measure kernel activity. PLaMo requests Vulkan0 and checks for offloaded layers, a Vulkan model buffer or at least 1 GiB of GPU memory attributed to the server. An explicit zero-layer report is rejected. The GPU test and benchmark retain detailed traces. Diagnostics show worker activity and temporary subtitle counts. A finalization wait times out after three minutes of inactivity. A job with no measurable progress or CPU activity for ten minutes is also stopped. Completed outputs are committed before cancellation. If an interrupted job leaves partial subtitles, review the separate *.recovered.srt copies before use. They are not automatically translated.
