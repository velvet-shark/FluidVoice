# Cohere v2 2B Core ML decoder on macOS 27.2.1

This is the evidence for [FluidVoice #1516](https://github.com/altic-dev/FluidVoice/issues/1516) and [the proposed workaround](https://github.com/velvet-shark/FluidVoice/compare/493c30b4cef853c76ce894436610623d813939f5...3ff1467475b812e935f87b1667e12825b6869564). The project files below stay separate from the app diff. The machine was an Apple M4 Max running macOS 27.2.1 (26B131) on 2026-12-15.

## What failed

FluidVoice 1.6.14 (35) was using standard Cohere v2 shortly before the forced logout. WindowServer's per-process tally associated 64,334 of 65,535 distinct system IOSurfaces with FluidVoice. Of these, 64,305 had the same dimensions, 876 × 1. Other apps began reporting allocation failures before WindowServer exited. Here is a redacted excerpt from the macOS unified log.

```text
IOSurface creation failed with size [5120 x 30].
If size looks sane, this is likely due to an IOSurface leak and system IOSurface limit reached.
Surface usage statistics per process:
              Process (PID)  Surface counts [total, in Skylight]
             Kernel (    0)  [65535,     5]
         FluidVoice (.....)  [64334,     0]
       WindowServer (.....)  [  227,     4]

Window Server exited, closing down the session immediately
```

The WindowServer crash report recorded SIGABRT in `WSIOSurfaceDebugTallyAndAbort` via `iosurface_create_common` and `CaptureSurfaceMetal::CreateMetalBacking`. The capture request was when the allocation failed. The test below needs no screen capture. No crash dump, user dictation or audio is included.

## Reproduce the decoder behavior

Use Xcode command line tools on Apple silicon and install standard Cohere v2 in FluidVoice. Quit the app before the test to reduce background activity. Clone this evidence branch and run the following in its root.

```sh
bash run.sh
```

The default model directory is `~/Library/Application Support/FluidAudio/Models/cohere-asr-v2-2b-coreml`. The script also accepts a path to the compiled `CohereDecoderStep.mlmodelc` folder. SHA-256 of the tested decoder's `model.mil` was `229f5487963a7ec28fe0a3b22cc8f72aa2e9949485def5f5276072234eed7c68`.

[CohereSurfaceProbe.swift](CohereSurfaceProbe.swift) uses synthetic inputs with a fixed mask, zeroed attention caches, changing token and position values, reusable arrays and output backings, and a per-step autorelease pool. Each process makes 120 or 240 predictions. The probe stops early if it starts with 15,000 or more surfaces, counts grow by 2,000 or a run exceeds the time budget. No screen, microphone, or app session is involved.

![Measured changes in IOSurface counts by compute setting and prediction count](diagnostics.png)

[Full counter readings](comparison.txt) show how the count changed between model release plus a one-second wait and process exit. The counter covers the whole Mac, so unrelated processes can move it. Each GPU-enabled run dropped by 121 surfaces at 120 predictions and by 241 at 240 predictions. Both CPU-only repeats at each length showed zero drop at exit. This isolates a repeatable pattern without establishing which internal Core ML allocation is at fault.

A [second run](recheck.txt) during Xcode testing showed more background movement. At 240 steps the drops were 241 and 240 with GPU execution and 0 and 0 with CPU only. At 120 steps the GPU drops were 117 and 162, while the CPU counts increased by 1 and 11. The exit samples are a noisy proxy for allocations, so read them together with the per-step samples.

## Compare actual transcription

The Swift package pins [the FluidAudio revision](https://github.com/altic-dev/FluidAudio/commit/36b301ce3cb0052079e0d7c4f809713d4e7eb956) used by FluidVoice main at 493c30b. The tools use the installed model in the default directory. They call the transcription manager directly, outside the UI. The baseline uses manifest defaults. The workaround allows GPU execution for the encoder and timing heads and uses the CPU for the decoder group, which also includes cross-attention key/value projection.

Set the two paths below for a local FluidVoice checkout and the public [whisper.cpp speech sample](https://github.com/ggml-org/whisper.cpp/blob/master/samples/jfk.wav). The expected Git blob ID of the sample is `3184d372cd2f8b804d3a540c70ec50d927b335d2`.

```sh
app="$HOME/Developer/FluidVoice"
sample="/path/to/jfk.wav"
swift build -c release
bin="$(swift build -c release --show-bin-path)"
for mode in baseline cpu; do
    "$bin/Transcribe" "$mode" "$app/Tests/FluidDictationIntegrationTests/Resources/dictation_fixture.wav" "$app/Sources/Fluid/Resources/onboarding_welcome.m4a"
    "$bin/Transcribe" "$mode" "$sample"
    "$bin/Repeat" "$mode" "$sample"
    /usr/sbin/ioclasscount IOSurface
done
```

[Transcription results](transcripts.txt) include five timed runs per clip after one warm-up, followed by a streaming run with one-second input chunks. Batch text, preview text and final text matched across configurations on both speech clips. The onboarding sound was a separate control and produced an empty final transcript in both modes. Compilation was active during some runs. These are spot checks on one machine, with no general speed or accuracy claim.

[Repeated transcription results](repeat.txt) track the full manager with 20 additional passes after warm-up in each mode. Counts are system-wide.

| Compute setting | After warm-up | After 5 | After 10 | After 15 | After 20 | Change | Median time |
|---|---:|---:|---:|---:|---:|---:|---:|
| Manifest defaults | 30,235 | 30,401 | 30,566 | 30,731 | 30,895 | +660 | 328 ms |
| CPU decoder | 30,073 | 30,080 | 30,080 | 30,079 | 30,084 | +11 | 305 ms |

All 40 timed transcriptions of the 11-second sample matched the same warm-up text. The CPU run still showed a small net increase in the global counter. These data do not establish that every source of IOSurface growth is gone.
