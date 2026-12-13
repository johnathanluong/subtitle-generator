# Subtitle Generator

Portable Windows x64 preview for Japanese videos. Download **SubtitleGenerator-Windows-x64** from the latest successful [Actions run](https://github.com/johnathanluong/subtitle-generator/actions/workflows/windows.yml). Sign in to GitHub to download artifacts. Extract the whole ZIP to a new writable folder on Windows 11. Keep the executable and its supporting folders together.

1. Launch **SubtitleGenerator.exe**. Add or drop videos.
2. Start with **Haas · Vulkan** or choose **Parakeet Dialogue · Vulkan**. Select Japanese only or Japanese + English with **PLaMo**. Whisper Large-v3 is a manual fallback with AMD ROCm, CUDA and CPU options.
3. Choose **Benchmark models** to compare the recognizers, or **Generate subtitles** to process the queue.
4. Look for `movie.ja.srt` and `movie.en.srt` beside the video. Double-click a row to open its folder. Hover over failed rows for details.

Existing subtitles are checked for syntax and age and never overwritten. Switching models reuses existing files. For a fresh run move both outputs aside first. With a Japanese file and no English file, PLaMo can translate without installing a recognizer. Check externally supplied subtitles for completeness. Files sharing an output name in the same queue are flagged. Keep the `speech`, `plamo`, `runtime` and `amd-245-493` folders when updating to reuse downloaded components. Translation checkpoints in `plamo` contain text until publication.

## Speech recognition and model benchmark

The first use downloads [speech.cpp v0.18.0](https://github.com/nyosegawa/speech.cpp/releases/tag/v0.18.0), [Silero VAD](https://github.com/snakers4/silero-vad), and the selected Q8 weights from the upstream catalog ([Haas](https://huggingface.co/third-intelligence/Haas-ja-v1.0) or [Parakeet Dialogue](https://huggingface.co/dena-ai/parakeet-tdt_ctc-0.6b-ja-dialogue), approximately 660 MB each). FFmpeg comes from an existing XXL installation or [imageio-ffmpeg](https://pypi.org/project/imageio-ffmpeg/0.6.0/). These downloads are SHA-256 checked before installation under `speech`. Review upstream licenses. The model comparison downloads both recognizers. PLaMo adds about 5.32 GB on first translation. All audio processing is local.

A worker stays loaded across the queue. FFmpeg decodes mono 16 kHz PCM into temporary storage (about 115 MB per hour). Silero detects speech on CPU with 200 ms padding and a 12 second limit. Each region is recognized independently. Model timestamps are mapped to the video timeline. Diagnostics show the selected Vulkan adapter and worker device. The encoder uses Vulkan and decoding may use CPU. The worker must confirm the requested device. If initialization fails, select Whisper manually. Check the output for lost dialogue, especially around boundaries.

**Benchmark models** uses the first video and up to three non-overlapping windows, starting at your chosen time, then sampling the middle and end when possible. Choose a short length to isolate a line. An optional reference must cover the entire first window. CER is edit distance divided by reference length after NFKC normalization and removal of punctuation and spaces. Lower is better. Coverage measures subtitle overlap with Silero regions. A region with no overlap is flagged as missed. Neither statistic guarantees correct wording. Each sample tab shows video-relative cues side by side. The copied report excludes reference and transcript text.

Timing excludes downloads for speech.cpp, shared extraction and VAD. The worker load time is separate. Real-time speed is sampled audio duration divided by recognition time. Optional Whisper Balanced includes startup per clip and can include a first model download. Select the Whisper device before switching back to a Vulkan model to change the baseline. Windows GPU memory samples include shared memory and can miss short peaks. N/A means no usable sample. No benchmark SRT is published.

The language selector is populated from `pipeline.PROFILES`. Japanese is currently the only configured source. Each profile lists its own timestamp-capable speech.cpp models and text translators, with source and target suffixes. Add an adapter for each supported language pair. PLaMo and legacy XXL paths here are Japanese-to-English only.

## Whisper fallback

Allow about 4.5 GB for XXL and Large-v3 on first use, plus the optional AMD setup below. The app checks the archive against the build digest. XXL manages the model cache. Direct Japanese + English uses two independent passes. PLaMo translates Japanese cue text and preserves its timings.

### Short segments

Check **Short segments** before generating to compare fresh transcription with an earlier result. The app leaves `movie.ja.srt` and `movie.en.srt` alone and writes `movie.segmented.ja.srt` and `movie.segmented.en.srt`. Select the segmented English file explicitly in your player. Existing segmented files are reused. Move them aside to regenerate another take.

FFmpeg decodes 16 kHz mono PCM. The app looks for pauses of at least 350 ms below −38 dB near each 25-second cut. When no pause is found, it extends context to 1.5 seconds on each side of the cut. Each WAV is a separate Whisper input, with up to 16 inputs per XXL process. Timestamps are offset back to the video timeline, overlapping predictions are reconciled and cues renumbered. Check dialogue near the joins. Automatic cuts may differ from manually chosen benchmark offsets and recognition can still vary.

Temporary audio is deleted after processing. Completed groups leave local text checkpoints under `segment-cache` until their merged SRT is saved. Relaunch the same job to reuse matching checkpoints. Benchmark and Test AMD GPU continue to use their own short samples.

### Whisper presets and benchmark

Balanced is the default. All presets use Large-v3 with Silero V5 VAD, a 0.45 threshold, 800 ms silence and 300 ms padding. Quality uses beam 5 and sequential decoding. Balanced uses beam 3 and batch size 4. Fast uses beam 1 and batch size 8. Try Quality if speech is missed or memory runs low. The queue groups up to 16 files per task to reuse one loaded model. Individual files retry separately on group failure.

Select a device, then choose **Benchmark presets**. Set a start time and length (10–90 seconds) for the first video. Choose a section with clear speech and enable the optional untimed warm-up to reduce cold-start bias. GPU memory is sampled for child processes when Windows provides counters. N/A means the counter was unavailable. Text and timestamp changes compare against Quality, not a human reference. You can include a separate PLaMo pass using one transcript. Benchmark subtitles remain temporary. AMD test passes have a 180-second inactivity limit and 360-second total limit per pass.

**English only** skips Japanese transcription. **PLaMo** transcribes once or reuses an existing Japanese SRT and translates it with surrounding dialogue, retaining cue IDs and timestamps. The optional first use downloads [PLaMo 3 Translate 8B Q4_K_M](https://huggingface.co/pfnet/plamo-3-translate-8b-GGUF) and [llama.cpp b13171](https://github.com/ggml-org/llama.cpp/releases/tag/b13171) to the portable folder. Review the model's community license. Translation requires Vulkan and runs on localhost after recognition exits. When only translation remains, the app skips XXL and HIP. The model uses a local server and requires positive offload evidence. Keep the plamo folder to reuse the download and checkpoints.

## Test AMD GPU

Add one video with clear speech in the first 30 seconds and select **Test AMD GPU**. The test runs both passes on a temporary sample, even if subtitles already exist. It never replaces your subtitles. It selects AMD mode for the next queue. Switch back to CPU manually if needed.

The optional setup copies the XXL folder, including cached models, to amd-245-493 and replaces only the copy's native CTranslate2 components with [OpenNMT's Windows ROCm wheel](https://github.com/OpenNMT/CTranslate2/releases/tag/v4.9.3) and [AMD runtime libraries](https://opennmt.net/CTranslate2/building_rocm_windows.html). This is an experimental combination. Allow another 1.32 GB of downloads and at least 10 GB of free space. Use a short writable path. No driver changes or system-wide installs. Removing the amd-245-493 folder with the app closed resets the optional setup.

**Diagnostics → Copy report** gives Windows and adapter details, HIP device and memory checks, task timings, exit codes and rocBLAS matrix-call counts during tests or device placement during generation. Review the report before sharing. The app never sends it automatically. The driver version from Windows may differ from the Adrenalin marketing version. The API name cuda also selects HIP in the ROCm build.

A positive test requires a usable SRT and rocBLAS trace evidence in each successful pass. A detected CPU fallback, failed process or missing evidence blocks that pass from publishing. An unverified result can also mean tracing was unavailable. The trace establishes GPU library use, not performance or translation quality.

## Build and licenses

Push to main or run **Portable Windows** manually. See the workflow for exact build steps. Run `python -m unittest` for engine tests. For a source run, put the extracted [XXL Windows release](https://github.com/Purfview/whisper-standalone-win/releases/tag/Faster-Whisper-XXL) under runtime/ and run app.py with PySide6 Essentials installed.

Application source is GPLv3 (LICENSE). The portable folder includes dynamically loaded [Qt and PySide6 6.8.3](https://download.qt.io/archive/qt/6.8/6.8.3/) under LGPLv3 with applicable notices. [PySide source](https://code.qt.io/cgit/pyside/pyside-setup.git/tree/?h=v6.8.3). The [Python runtime](https://www.python.org/downloads/source/) and [PyInstaller bootloader](https://pyinstaller.org/en/stable/license.html) retain their respective licenses. Faster Whisper XXL and the model are obtained separately and subject to upstream terms.

Normal AMD runs check the XXL device banner, CTranslate2 placement or worker GPU memory after HIP initialization without continuous rocBLAS tracing. Placement signals do not measure kernel activity. PLaMo requests Vulkan0 and checks for offloaded layers, a Vulkan model buffer or at least 1 GiB of GPU memory attributed to the server. An explicit zero-layer report is rejected. The GPU test and benchmark retain detailed traces. Diagnostics show worker activity and temporary subtitle counts. A finalization wait times out after three minutes of inactivity. A job with no measurable progress or CPU activity for ten minutes is also stopped. Completed outputs are committed before cancellation. If an interrupted job leaves partial subtitles, review the separate *.recovered.srt copies before use. They are not automatically translated.
