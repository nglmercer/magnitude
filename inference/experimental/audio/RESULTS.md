# Experimental audio results

This branch is an experiment, not a production audio implementation. The
measurements separate three things explicitly:

- **Native Magnitude work**: model-family recognition and host preprocessing
  implemented in this repository.
- **Reference execution**: the same GGUF artifacts run through upstream
  llama.cpp to establish whether the model artifacts and pipeline are viable.
- **Experimental host execution**: the qwen3a audio tower now runs numerically
  on the host CPU in Magnitude and its decoder-width output rows are injected
  as conditioning overlays. This is implementation evidence, not the final
  native Seismic executor architecture.
- **Implemented experimentally**: Soprano codec-frame hidden rows are now
  published by generation, decoded by an engine-owned host CPU Vocos decoder,
  returned as WAV through the OpenAI chat API and rendered by the web client.
- **Not implemented yet**: true incremental realtime ASR/TTS. Streaming
  responses currently carry the complete Soprano utterance before the final
  completion event; upstream Soprano also decodes the whole utterance at once,
  so frame-by-frame audio is a later architectural change rather than a small
  API patch.

The reference runtime is llama.cpp because Magnitude did not have any audio
execution path before this branch. These results prove the artifacts and end-to-end pipeline can work on CPU; they do not claim those llama.cpp measurements
are Magnitude inference results.

## Native implementation evidence

| Component | Status | Evidence |
| --- | --- | --- |
| Qwen3-ASR text backbone recognition | Implemented experimentally as a `qwen3vl` family variant | `evidence/magnitude-qwen3vl-inspect.txt`: real GGUF interpreted as 28 blocks, hidden 1024, vocab 151936, 3 coordinate axes |
| Qwen3-ASR log-mel host preprocessing | Implemented in dependency-free Rust and Python references | `evidence/qwen3a-mel-rust-benchmark.json`, `evidence/qwen3a-mel-python-benchmark.json` |
| GGUF audio tensor inventory | Implemented | `inspect_audio_gguf.py` and `evidence/*inventory.json` |
| Speech-in/speech-out reference harness | Implemented for CLI processes and persistent servers | `bench_audio.py`, `server_loop_bench.py`, `chunked_asr_bench.py` |
| Qwen3a WAV/log-mel artifact preprocessing | Integrated in `magnitude-artifacts` as bounded immutable `PreparedMedia` tensors (`audio_features`, `audio_window_lengths`, `audio_clip_windows`) | `cargo test -p magnitude-artifacts audio:: --lib`: 7 passed |
| Audio chat/API input surface | `AudioInput` parts render through chat input, OpenAI-style `input_audio` WAV parts decode in serving, and TypeScript clients carry `AudioPart` | `cargo check -p magnitude-artifacts -p magnitude-chat -p magnitude-engine -p magnitude-serving`; `packages/ai`: `bun run typecheck` passed |
| Qwen3a audio contract and GGUF binding | `ModelDefinition.audio` describes the conv2d/transformer/projector tower; strict real-header binding consumes all 302 `clip.audio` tensors | `evidence/magnitude-qwen3a-binding.txt`: 18 blocks, hidden 896, output 1024 |
| Qwen3a audio input adapter | `<|audio_start|><|audio_pad|><|audio_end|>` expands by the convolution output-row geometry into causal non-language spans with per-clip prepared features | `evidence/magnitude-qwen3a-audio-input.txt`, `evidence/magnitude-qwen3a-audio-input-multi.txt`: 332 frames -> 43 rows; repeated clips deduplicate and 1664 frames -> `[800, 800, 64]` windows |

The Rust preprocessor produced the same normalized feature statistics as the
Python reference on the 5 s test clip: minimum about -0.523785, maximum about
1.476215, mean about 0.153613. The integrated `magnitude-artifacts`
preprocessor also matched the standalone Rust reference exactly at nine
decimal places on `evidence/question-input.wav`: shape `[128, 332]`, minimum
-0.682675362, maximum 1.317324638, mean -0.024212586. The dependency-free
Rust version processed 5 s
of 16 kHz mono audio into 500 frames of 128 mel bins in 0.0751 s on this 8-core
CPU, RTF 0.0150. This is fast enough that host mel preparation is not the
pipeline bottleneck.


## Native input-surface increment

The first production-shaped slice of the ChatGPT plan is present:

- `magnitude-artifacts` owns qwen3a-compatible host preprocessing: RIFF/WAVE
  PCM16 decode (mono or stereo downmix), deterministic linear resampling to
  16 kHz, reflection-padded 400-point FFT with hop 160, 128 Slaney mel bins,
  log10, dynamic-range clamping at `max - 8`, `(value + 4) / 4` scaling, and
  consecutive 800-frame inference
  windows. Output is immutable bounded `PreparedMedia` with content-addressed
  processor identity.
- Chat input carries `AudioInput` beside `ImageInput`; unsupported audio is
  rejected when the model has no audio placeholder. Serving accepts
  OpenAI-style `{type:"input_audio", input_audio:{data,format:"wav"}}` parts
  with a 16 MiB decoded-input ceiling. Compressed formats are rejected
  explicitly.
- Host preparation has an audio processor slot and media ordering. A definition
  with an audio component instantiates that processor; a definition without one
  still rejects audio explicitly rather than silently reinterpreting it.

## Native structural audio increment

The second production-shaped slice is now present and validated against the
real `ggml-org/Qwen3-ASR-0.6B-GGUF` headers (header-only inspection; weight
payloads are not needed for strict inventory validation):

- `ModelDefinition.audio` is a serialized optional numerical component beside
  `vision`, and `PreparedModelInput` now closes per-clip audio inputs under
  the same span-identity ownership discipline as images. Every span must
  resolve to exactly one vision or audio entry.
- The qwen3a binding validates `clip.audio.projector_type=qwen3a`, metadata
  geometry and every tensor shape strictly. On the real artifact it binds an
  18-block encoder of width 896, 14 attention heads, three stride-2 convolutions
  with 480 channels, a `[1500, 896]` repeated-per-chunk position table and a
  two-layer projector to the decoder width 1024.
- The qwen3a adapter expands `<|audio_start|><|audio_pad|><|audio_end|>` using
  the exact convolution geometry. On `evidence/question-input.wav` (332 mel
  frames) it produces 43 audio rows, span `2..45`, one prepared audio entry and
  47 total input rows. A three-clip run validates global mel-major splitting,
  long-window geometry and content deduplication: two identical 332-frame clips
  are one entry behind two spans, while a 1664-frame clip becomes windows
  `[800, 800, 64]` and 216 rows (`evidence/magnitude-qwen3a-audio-input-multi.txt`).
## Experimental executable-ASR increment

The third slice makes qwen3a numerically executable inside Magnitude while
keeping the experiment's ownership boundaries explicit:

- `magnitude-engine` owns an experimental host CPU `Qwen3aCpuEncoder`. It
  decodes the real GGUF dtypes (`F32`, `F16`, `BF16` and `Q8_0` used by this
  artifact), executes the three stride-2 convolution/GELU stages, repeats the
  position table per 100-frame chunk, runs all 18 non-causal transformer blocks,
  output norm and two-layer projector, and emits `[rows, 1024]` F32 decoder
  features. This is deliberately host/CPU execution: it proves the model and
  integration numerically, but it is not a claim about production native
  executor architecture or performance.
- Input preparation remains immutable. `PreparedAudioInput` gains optional
  validated host-encoded decoder features with exact `[rows, hidden]` geometry;
  unsupported or malformed data fails preparation rather than silently
  changing semantics. `HostArtifacts` encodes audio media after input expansion,
  reusing the adapter's span geometry.
- The worker accepts audio spans through the same conditioning-overlay slice
  mechanics as vision. Only host-encoded F32 row bytes are admitted; a missing
  host encoding is an explicit execution error.
- TypeScript clients now carry `AudioPart` (`audio/wav` base64) through user
  and tool-result message schemas and encode it as OpenAI-style
  `input_audio`/`wav` content parts.

Encoder evidence on `evidence/question-input.wav` (3.32 s, 332 mel frames):

| Measurement | Result |
| --- | ---: |
| Host mmproj weight load | 0.950 s |
| Host encoder execution | 0.536 s |
| Encoder output rows | 43 rows x 1024 hidden |
| Independent NumPy comparison, max abs | 2.3841858e-07 |
| Independent NumPy comparison, mean abs | 2.7467021e-08 |
| Independent NumPy comparison, relative RMS | 1.9707420e-06 |

The comparison uses the exact same preprocessed feature input and writes raw
encoder rows from both implementations. Its fingerprints are in
`evidence/magnitude-qwen3a-cpu-encoder.txt` and
`evidence/magnitude-qwen3a-cpu-encoder-comparison.txt`; the independent
implementation is `qwen3a_numpy_reference.py`. Parallel weight decoding plus
AVX2/FMA row-block matrix multiplication brought the 3.32 s clip's encoder
execution to 0.536 s on the same 8-core CPU (about 6.2x realtime before
decoder work). It is experimental proof, not a production kernel.

## First Magnitude end-to-end ASR result

`magnitude-engine` served the real Qwen3-ASR decoder plus mmproj locally and
answered an OpenAI `input_audio` chat request for
`evidence/question-input.wav`. This is the first complete native Magnitude
speech-input result on this branch; the raw response is
`evidence/magnitude-qwen3asr-end-to-end.json`.

| Field | Result |
| --- | --- |
| Transcript content | `What happened on July twenty-first, nineteen sixty-nine?` |
| Detected-language reasoning | `language English` |
| Finish | stop |
| Prompt rows | 58 |
| Output tokens | 15 |
| Numerical prompt forward | 317.118 ms (182.9 rows/s) |
| Decoder generation | 782.767 ms for 15 tokens (17.89 tokens/s) |
| Request wall time in the unoptimized debug server | 23.362 s |

The transcript is correct. The debug-build wall time is dominated by the
unoptimized host encoder before the first token (`time_to_first_token_ms`
22.525 s); the decoder itself is fast. Parallel loading plus AVX2/FMA reduced
the debug request wall time from the first correct 53.565 s measurement to
23.362 s. In the optimized standalone encoder harness the same encoder work is
0.536 s, so end-to-end audio latency in a release-shaped build is expected to be
substantially lower, but this branch does not claim a measured release
end-to-end latency yet.

Making the first request work exposed and fixed two real system
issues: `qwen2` GGUF tokenizer profiles were unsupported, and cross-process input
revalidation reconstructed audio entries without their host-encoded decoder
features. Both fixes are part of this branch.

## Multi-window end-to-end validation

The same server transcribed a locally generated 16.64 s WAV made by repeating
`question-input.wav` five times. The input adapter split it into windows
`[800, 800, 64]` and 216 decoder rows, and the response repeated the correct
sentence five times in order. The raw response is
`evidence/magnitude-qwen3asr-end-to-end-long.json`; the optimized standalone
encoder evidence is `evidence/magnitude-qwen3a-cpu-encoder-long.txt`.

| Measurement | Result |
| --- | ---: |
| Audio duration / mel frames | 16.64 s / 1664 frames |
| Encoder output rows | 216 rows x 1024 hidden |
| Standalone optimized encoder execution | 2.820 s (about 5.9x realtime before decoder work) |
| Numerical prompt forward | 1315.152 ms (175.6 rows/s) |
| Decoder generation | 4536.423 ms for 59 tokens (12.79 tokens/s) |
| Debug-server request wall time | 116.912 s |

This validates multi-window concatenation, per-window causal attention and the
position-table reuse geometry against a real decoder. The long debug-server wall
time remains a debug-build host-encoder artifact, not a release performance
claim.

## Web chat audio-input surface

The web chat now carries user WAV attachments through the product boundary
rather than only through direct engine API calls. The composer has an
audio-capability-gated WAV picker (16 MiB decoded-input ceiling), a playable
attachment chip, and transcript rendering for stored user audio. The command
payload, replay-safe `message_sent` event, transcript projection and native
engine request builder all preserve the attachment; `buildRequest` emits an
OpenAI-style `input_audio`/`wav` content part before any accompanying text.

Model capability is also plumbed instead of assumed: engine assessment exposes
`ModelDefinition.audio` as an audio capability, service model discovery
projects it into OpenAI `architecture.input_modalities`, the web attach
control is disabled for text-only models, and ACN rejects audio submissions to
served models that do not advertise audio input. Regenerated ICN OpenAPI
schemas include `InputAudioRequest` and the `input_audio` chat content part.

Focused evidence is `evidence/magnitude-web-audio-input.txt`: schema tests
passed (17/17), request-construction tests passed (2/2) for audio+text and
audio-only messages, generated artifacts are synchronized, relevant TypeScript
typechecks passed, `magnitude-service-api` cargo check passed, and the OpenAI
model-discovery modality projection test passed. This is structural product
integration evidence, not yet a browser-driven full daemon end-to-end run.



## Experimental executable-TTS increment

`soprano_reference.py` is a self-contained host-CPU implementation of the
Soprano pipeline in this repository: GGUF Q8_0/F16 decoding, the Soprano
lowercase/whitespace tokenizer profile and BPE merges, qwen3 backbone forward
execution with KV cache, hidden-state capture at every generated codec frame,
the mmproj Vocos convolutional decoder and inverse STFT/WAV writing. It is not
the final executor architecture; it establishes the exact numerical ownership
and output evidence needed before integrating hidden-state publication and an
engine/client vocoder.

The real artifacts are `Soprano-1.1-80M-Q8_0.gguf` (81 MiB, qwen3, 17 blocks,
hidden 512) and `mmproj-Soprano-1.1-80M-F16.gguf` (58 MiB, Vocos). The first
host-CPU synthesis of `hello world` produced
`evidence/soprano-hello-world.wav`: 23 codec frames, 45056 samples at 32 kHz
(1.408 s), peak 0.194, RMS 0.0298. Independent audio transcription of the WAV
returned exactly `hello world`; this is real speech-output evidence, not a
token-level smoke test. The unoptimized first run took 17.418 s total while the
machine was simultaneously compiling the engine: 1.722 s weight decode/load,
3.805 s prompt execution, 8.685 s autoregressive frame generation and 3.206 s
Vocos/ISTFT. That measurement is a correctness baseline only; it must not be
read as optimized CPU performance.

This slice also adds the production-shaped prerequisites for native Soprano
execution: dense `qwen3` GGUF recognition beside `qwen3vl`, and a strict
Soprano tokenizer profile (`gpt2`/`soprano`) with raw UTF-8 unknown-fallback
pieces, digit isolation, lowercase/whitespace normalization and control-token
codec frames. `cargo check -p magnitude-chat` passes. Product/API output
surfaces and executor hidden-state ownership remain open.

## Native Magnitude end-to-end TTS result

`magnitude-engine` now executes the real Soprano artifacts end to end on CPU:
the dense qwen3 backbone generates codec-frame control tokens, generation
publishes the output-normed hidden row that selected every non-stop frame,
`SopranoVocoder` decodes those rows through the mmproj Vocos weights, and the
OpenAI chat response carries base64 PCM16 WAV at 32 kHz. The served model is
detected experimentally as qwen3 plus the 8192-piece Soprano vocabulary; plain
generation is wrapped only for that artifact shape, so ordinary qwen3 text
models do not allocate or publish audio-output state.

The raw implementation evidence is:

- `evidence/magnitude-native-soprano-hello.wav`: native API output for
  `Hello world.`; independent audio transcription returned exactly
  `Hello world!`
- `evidence/magnitude-native-soprano-benchmark.json`: three sequential
  non-streaming API measurements
- `evidence/magnitude-native-soprano-stream.json`: SSE event order and payload
  shape for `stream=true`

| Measurement | Native Magnitude debug-server result |
| --- | ---: |
| Output | 86,060-byte WAV, 43,008 samples, 1.344 s at 32 kHz |
| Output peak / RMS | 0.612152 / 0.097701 |
| Prompt rows / output tokens | 11 / 23 (22 codec frames plus stop) |
| Prompt forward | 69.482-88.198 ms |
| Codec-frame generation | 774.862-908.206 ms, 24.22-28.39 tokens/s |
| Complete request wall time | 4.762-5.221 s |
| Approximate host vocoder/API tail | 3.8-4.0 s of that wall time |
| End-to-end realtime factor | about 0.27x audio time per wall second |

The generated control pieces are suppressed from user-visible text: streaming
validation emitted exactly one audio delta, no content deltas, then
`finish_reason=stop` and `[DONE]`. In non-streaming responses `content` is
null and `message.audio` carries `{data,format:"wav",sample_rate:32000}`.
Streaming emits the same complete WAV before the final finish chunk. This is
real streaming transport of the audio object, but not frame-incremental
synthesis; Soprano's Vocos decoder currently consumes the whole utterance.

Performance interpretation is explicit: the qwen3 codec backbone is already
fast enough for interactive use in this debug build, while the experimental
host CPU Vocos decoder dominates end-to-end latency. The Python/NumPy host
reference completed the same text in 2.933 s total with 0.299 s Vocos/ISTFT,
so the current Rust debug vocoder is the main optimization target, not the
model contract or hidden-state publication path. These are real local
measurements, but they are debug-build host measurements and not production
`mrig` release performance claims.

Product output plumbing is present across the experimental path: regenerated
ICN OpenAPI schemas include `CompletionAudio`, ACN session events store and
project `response_audio`, stored chat content has an immutable `audio/wav`
part, and the web response renderer plays it with an `<audio controls>`
element. Focused validation after regeneration passed:
`cargo check -p magnitude-engine-cli`, `cargo check -p
magnitude-service-api -p magnitude-service-contracts`, and the TypeScript
typechecks for `packages/icn-protocol`, `packages/acn` and `web`.

## Native realtime WebSocket cascade evidence

`/v1/audio/realtime` is now an experimental WebSocket transport in the
engine server. The protocol is deliberately narrow: every `audio_chunk` is a
complete base64 WAV chunk, chunks are independent utterance segments rather
than continuous incremental encoder state, at most four work items run at
once, token deltas stream back per chunk, and `speak` submits text to a
codec-token TTS model. Soprano still emits the complete utterance in one
`speech_audio` event because its Vocos decoder is whole-utterance.

`realtime_websocket_bench.py` exercised the native cascade across three
sub-1B local models: Qwen3-ASR-0.6B for input, Qwen3-0.6B for the
text answer and Soprano-1.1-80M for output. The first chunked run split
`question-input.wav` (3.328 s) into two 1.7 s WAV chunks. Both chunks were
admitted within 62 ms and their token deltas interleaved after host encoding;
the boundary degraded the transcript into `What happened on July twenty?` and
`First, nineteen sixty-nine.`, matching the already documented chunked-ASR
fallback limitation. Qwen3-0.6B then produced the incorrect answer `On July
29, 1969, the United States entered World War II.`; Soprano synthesized 4.288
s of intelligible speech and independent audio transcription matched that
answer exactly (`evidence/realtime-cascade-transcription.txt`). This validates
the audio pipeline and exposes the semantic weakness of the small text model
rather than hiding it.

Release-profile timings are in `evidence/realtime-release-benchmark.json`;
the detailed event sequence is `evidence/realtime-cascade-report.json`. Three
warm persistent-server CPU runs of the two-chunk cascade produced these ranges:

| Stage | Median | Range | Interpretation |
| --- | ---: | ---: | --- |
| Concurrent chunked ASR | 2.491 s | 2.476-2.517 s | 0.75x input-time RTF for 3.328 s input, but batch-uploaded chunks |
| Text answer | 1.775 s | 1.717-1.996 s | 25 output tokens |
| Soprano complete-audio event | 1.735 s | 1.560-1.796 s | 4.288 s output, about 2.5x realtime |
| End-to-end batch cascade | 5.987 s | 5.768-6.309 s | ordered ASR -> LLM -> TTS stages |

Both ASR chunks were admitted within 62 ms and their token deltas interleaved.
The first transcript token arrived about 1.93-1.97 s after admission in these
runs; per-chunk server TTFT was 1.46-1.81 s because host encoding must finish
before decoder prefill. These are local release-profile measurements, not
production `mrig` results. This is real websocket concurrency and
release-shaped native latency, not true incremental streaming: input chunks
are still complete independent WAV segments and Soprano audio is still emitted as one complete
utterance.

A realtime-paced variant (`--pace-input`) sends every chunk only after its
own audio duration elapses. In that shape the first 1.7 s chunk arrived at
1.730 s and the second at 3.369 s. The first transcript token arrived at
3.439 s (1.708 s after the first chunk and 0.071 s after the input ended),
but the second chunk competed with the first for CPU and final ASR completed
at 6.042 s, 2.674 s after input end. The complete answer audio arrived at
10.178 s total, about 6.81 s after input end. The event evidence is
`evidence/realtime-paced-cascade-report.json` and the intelligible output is
`evidence/realtime-paced-cascade.wav`. This is the important negative realtime
result: release-profile throughput is useful, but complete-chunk ASR plus
whole-utterance TTS is not yet an interactive realtime architecture.

A semantically positive all-sub-1B cascade also completed:
`evidence/simple-question-input.wav` is itself native Soprano speech asking
`What is the capital of France?`; Qwen3-ASR transcribed it exactly, Qwen3-0.6B
answered `The capital of France is Paris.`, Soprano synthesized the answer,
and independent transcription of `evidence/simple-cascade.wav` matched exactly
(`evidence/realtime-cascade-transcription.txt`).
The detailed event sequence is `evidence/simple-cascade-report.json`; three
release-profile runs are aggregated in the same benchmark JSON:

| Stage | Median | Range |
| --- | ---: | ---: |
| Whole-input ASR, 1.792 s speech | 2.121 s | 2.011-2.455 s |
| Text answer | 1.038 s | 1.037-1.137 s |
| Soprano complete-audio event | 0.781 s | 0.768-0.808 s for 1.856 s output |
| End-to-end batch cascade | 3.926 s | 3.830-4.400 s |

This proves the complete native speech-in/text/speech-out path with correct
simple semantics using only sub-1B ASR, text and TTS models. It also shows the
remaining interaction gap: ASR of the whole 1.792 s input is slightly slower
than realtime in this cascade. The chunked 3.328 s input completes in less
than input duration only as a batch-upload comparison because both chunks are
already available and overlap host encoding; that is not a realtime-paced
streaming result. Neither mode yet performs causal incremental encoding,
endpointing or frame-incremental TTS.


## Engine competitiveness comparison

The simple correct cascade was rerun through llama.cpp release servers on the
same host, with the same input WAV and the same three GGUF artifact sets
(`evidence/engine-competitiveness-benchmark.json`). Both sides were warm
persistent CPU servers and both used batch input. This is the most direct
engineering comparison in the experiment, though it is still not a controlled
`mrig` benchmark.

| Stage, median of 3 | Native Magnitude | llama.cpp reference | Magnitude slowdown |
| --- | ---: | ---: | ---: |
| ASR, 1.792 s input | 2.121 s | 0.699 s | 3.03x |
| Qwen3-0.6B answer | 1.038 s | 0.249 s | 4.17x |
| Soprano TTS | 0.781 s | 0.328 s | 2.38x |
| End-to-end cascade | 3.926 s | 1.349 s | 2.91x |

Both cascades transcribed `What is the capital of France?`, answered `The
capital of France is Paris.`, and produced independently intelligible speech
(`evidence/reference-llamacpp-simple-cascade.wav`). The llama.cpp TTS output
also has the higher realtime factor (roughly 5-7x versus Magnitude's roughly
2.4x), so the TTS gap is not only an output-duration artifact.

Startup is a second large operational gap. Observed release-server load times
were about 9.70 s ASR, 8.92 s text LLM and 8.10 s Soprano in Magnitude versus
medians of 2.868 s, 2.151 s and 0.307 s in llama.cpp. Warm idle RSS was mixed
rather than uniformly worse: ASR was essentially tied (about 1.88-1.91 GiB),
Magnitude's text server used less memory in this observation (0.85 versus
1.14 GiB), and Magnitude's Soprano server used more (0.52 versus 0.19 GiB).
Memory was sampled once at idle and is not a peak-memory benchmark.

**Verdict:** native Magnitude audio is viable as experimental proof of the
model contracts and integration shape, but it is not yet performance-competitive
with llama.cpp. A roughly 3x end-to-end gap is significant but not necessarily
architecturally permanent: the same artifacts prove that the models themselves
can run faster on this CPU. For batch or offline pipelines Magnitude is usable
but behind. For interactive realtime speech it is not yet viable: complete-chunk
ASR and whole-utterance TTS produced answer audio about 6.81 s after input end
in the paced test, while the external LFM3 realtime architecture demonstrates
first output audio about 0.7 s after input end. Closing that gap requires
incremental/causal ASR state, endpointing, streaming/frame-level audio output
and production-native kernels, not merely API polish.


## Post-comparison implementation round

After the first competitiveness verdict, three incremental changes were
implemented in this branch:

1. The shared host linear kernel used by the qwen3a encoder and the Soprano
   Vocos decoder now has an AVX-512 path in addition to the AVX2/FMA and
   scalar paths, selected by runtime CPU feature detection.
2. `realtime_websocket_bench.py --stream-cascade` now streams LLM tokens over
   SSE, splits the answer at sentence boundaries, overlaps up to four
   realtime `speak` work items and reorders their WAV parts by item. This is
   a real pipeline latency improvement, but it is still sentence-level
   client orchestration, not frame-incremental vocoder output.
3. `/v1/audio/realtime` now accepts `{"type":"cancel","item":N}` and
   `{"type":"cancel"}`. Cancellation is best-effort: already queued events
   can still be delivered before a terminal event, but the work slot is
   immediately reusable.

The simple correct cascade was rerun three times on the same warm release
servers after the AVX-512 change (`evidence/avx-simple-run1.json` through
`run3`). These are not `mrig ab` measurements, so the small LLM difference
should be treated as noise/build-layout variance rather than proof of an LLM
optimization; ASR and TTS are the stages that use the changed kernel.

| Stage, median of 3 | Before | After | Improvement | Remaining gap vs llama.cpp |
| --- | ---: | ---: | ---: | ---: |
| ASR, 1.792 s input | 2.121 s | 1.818 s | 1.17x | 2.60x |
| Qwen3-0.6B answer | 1.038 s | 0.943 s | 1.10x | 3.79x |
| Soprano TTS | 0.781 s | 0.680 s | 1.15x | 2.07x |
| End-to-end cascade | 3.926 s | 3.533 s | 1.11x | 2.62x |

The output still transcribed `What is the capital of France?`, answered `The
capital of France is Paris.`, and produced intelligible speech
(`evidence/avx-simple-cascade.wav`). Thus the optimization is real but does
not change the competitiveness verdict by itself: Magnitude remains roughly
2.6x behind llama.cpp end-to-end on this batch cascade.

The two-sentence streaming-cascade validation used
`evidence/two-sentence-question.wav` and preserved the exact transcript and
answer in both modes: `The capital of France is Paris. The famous landmark
there is the Eiffel Tower.` Evidence: `evidence/two-sentence-sequential-report.json`,
`evidence/two-sentence-streaming-report.json` and the corresponding WAVs.

| Pipeline | First audio after ASR | Total wall |
| --- | ---: | ---: |
| Complete LLM answer, then TTS | 3.260 s | 8.848 s |
| Streaming LLM, sentence-overlapped TTS | 2.344 s | 8.147 s |

This validates the pipeline optimization end-to-end. Its limit is equally
clear: first audio is still measured after complete ASR because the cascade
waits for a final transcript, and each Soprano sentence is still emitted as a
whole utterance. It improves perceived latency but does not implement causal
ASR or frame-streaming TTS.

Cancellation evidence is `evidence/realtime-cancel-probe.json`: the first long
speech item was acknowledged as cancelled at 0.033 s, and a second speech item
immediately reused the slot and completed at 0.675 s with a valid WAV event.

A realtime-paced chunk-size probe was run with the streaming cascade on the
3.328 s question input. Evidence: `evidence/realtime-paced-1000-report.json`,
`1700`, `2000` and `2500` JSON reports, plus representative WAVs.

| Chunk size | Total wall | First audio after ASR | Transcript boundary result |
| ---: | ---: | ---: | --- |
| 1000 ms | 9.501 s | 4.390 s | fragmented: trailing `Time.` artifact |
| 1700 ms | 8.974 s | 3.644 s | fastest, but split `twenty? First` |
| 2000 ms | 10.455 s | 4.840 s | words mostly correct, split before `1969` |
| 2500 ms | 13.278 s | 7.411 s | preserves more context but highest latency |

There is therefore no winning chunk size: about 1700 ms was the latency
optimum in this probe, while larger chunks preserve more boundary context at
much higher latency. This confirms the architectural conclusion rather than
solving it: independent non-causal chunks cannot deliver true streaming ASR.
The incorrect date answers in these reports are Qwen3-0.6B semantic failures,
not ASR/TTS transport failures.

Startup profiling also isolated the dominant fixed cost
(`evidence/startup-cache-profile.json`). Without a kernel cache, the CLI's
page-release probe took 5.423 s of a 6.06 s host-resolution measurement;
actual engine resolution was about 0.625 s. With
`--cache-dir /tmp/magnitude-kernel-cache`, the first run paid the one-time
probe (6.71 s total), while the second run read the cached machine rate in
0.000215 s and reached host resolution in 0.88 s. This is existing Magnitude
cache behavior, not a new optimization: direct CLI startup measurements should
pass a persistent cache directory, as the serving application already does
through its configured data directory. It removes most of the startup gap for
warm service creation, but does not affect steady-state inference speed.
A later fresh-cache attempt in this environment did not reproduce that happy
path: standing measurements ran for more than 100 s without producing records.
Until that is understood, the reproduction commands below omit `--cache-dir`.

## AVX-512 panel microkernel round

Profiling the first AVX-512 kernel showed that the row-count branches inside
its width loop prevented the compiler from keeping the 24 accumulator vectors
in registers. The shared host linear kernel now blocks inputs into row panels
of at most 48 rows, keeps an eight-output panel in AVX-512 registers, removes
bounds-check branching from validated weight reads, and multiplies short tails
through zero-masked lanes instead of branching. Large row counts use the same
register kernel panel by panel rather than the previous memory-accumulating
fallback. The implementation is in `engine/src/audio_encoder.rs` and is shared
by the qwen3a encoder and Soprano Vocos decoder.

A standalone single-core proxy (`evidence/avx512-panel-microbench.json`) shows
why this matters, while remaining secondary to the end-to-end evidence:

| Shape, rows x width | Branchy inner loop | Straight-line register panel | Speedup |
| ---: | ---: | ---: | ---: |
| 43 x 896 | 47.7 GF/s | 112.8 GF/s | 2.36x |
| 43 x 3584 | 50.6 GF/s | 121.9 GF/s | 2.41x |
| 177 x 512 | 37.4 GF/s | 109.4 GF/s | 2.92x |
| 177 x 1024 | 52.7 GF/s | 108.1 GF/s | 2.05x |

The simple correct cascade was then rerun three times on warm release servers
(`evidence/avx512-panel-simple-run1.json` through `run3`). The transcript and
answer remained exact: `What is the capital of France?` -> `The capital of
France is Paris.` The generated speech was independently retranscribed by the
native ASR server as exactly `The capital of France is Paris.`
(`evidence/avx512-panel-tts-validation.json`,
`evidence/avx512-panel-simple-cascade.wav`).

| Stage, median of 3 | Previous round | This round | Improvement | Gap vs llama.cpp reference |
| --- | ---: | ---: | ---: | ---: |
| ASR, 1.792 s input | 1.818 s | 0.890 s | 2.04x | 1.27x |
| Qwen3-0.6B answer | 0.943 s | 0.488 s | 1.93x | 1.96x |
| Soprano TTS | 0.680 s | 0.335 s | 2.03x | 1.02x |
| End-to-end cascade | 3.533 s | 1.725 s | 2.05x | 1.28x |

**Updated batch-performance verdict:** the measured end-to-end cascade is now
within the requested competitiveness band: 1.28x the previous llama.cpp
reference total, better than the minimum 1.5x target and close to 1x. ASR and
TTS are close to the reference stages; the remaining stage gap is dominated by
the Qwen3 text LLM's prompt/decode path. This is still not a realtime-viability
verdict: true causal ASR, endpointing and frame-incremental codec/vocoder
output remain unimplemented.

Important caveats:

- These are warm-server engineering measurements, not `mrig ab` results.
- The LLM improvement cannot be attributed to the host audio kernel, which the
  text LLM does not use. In this round the GGUFs were placed in `/dev/shm`
  because `/tmp` on the root filesystem showed severe full-IO pressure during
  server startup; that removes storage/page-in noise but means the LLM delta
  from earlier rounds is partly environmental. The llama.cpp reference numbers
  are the earlier same-host measurements, so a refreshed reference run is still
  needed for a publication-grade comparison.
- On this run all three warm servers accepted `/v1/models` after about 4 s when
  using tmpfs-backed model files. The kernel-cache measurement path was not
  used: with a fresh cache it spent more than 100 s in standing measurements
  without producing records in this environment.

## Final LLM-focused optimization round

ASR and TTS were only rechecked after the AVX-512 round. The remaining simple
LLM changes were operational geometry plus prefix-cache admission:

1. All three benchmark servers now run with `--context-tokens 512` and
   `--prefill-tokens 32`, matching the short voice-cascade workload instead of
   reserving the previous 1024/2048-row context geometry. The text LLM also
   uses the default compressed KV codec rather than dense KV. This is a memory
   and small-prefill optimization, not a decode-kernel change.
2. The unmeasured prefix-cache admission floor is 32 rows instead of 64. This
   lets the 34-token repeated benchmark prompt reuse 33 prompt rows. Branch
   checkpoints remain conservative at `MIN_BRANCH_GAIN = 128`.
3. No speculative/decode-kernel change was made. Inspection showed the native
   CPU projection path already selects the integer Q8/VNNI form when the Q4
   weights support it, and decode already uses most of the 8-core host, so there
   was no simple unused switch left to enable.

The focused cache probe (`evidence/final-llm-cache-probe.jsonl`) shows the real
trade-off. The first cold exact prompt cost 0.473 s with no hit; repeated exact
prompts hit 33 rows and had a 0.365 s median (about 27-39 ms prompt plus about
291-306 ms decode). Novel prompts did not hit below the 32-row floor, but cache
retention still cost something: novel cache-enabled prompts had a 0.470 s
median versus 0.422 s for the uncached control. Thus this is beneficial for
repeated or continued short prompts, not free for a stream of entirely novel
one-shot prompts. The decode floor remains about 0.30 s and is now the dominant
LLM cost.

The final simple-question cascade was rerun three times with this exact build
and configuration (`evidence/final-llm-cascade-run1.json` through `run3`,
`evidence/final-llm-cascade.wav`, summary in
`evidence/final-llm-optimization-benchmark.json`). Output remained exact:
`What is the capital of France?` -> `The capital of France is Paris.`

| Stage, median of 3 | Final Magnitude | llama.cpp reference | Ratio |
| --- | ---: | ---: | ---: |
| ASR, 1.792 s input | 0.827 s | 0.699 s | 1.18x |
| Qwen3-0.6B answer | 0.366 s | 0.249 s | 1.47x |
| Soprano TTS | 0.328 s | 0.328 s | 1.00x |
| End-to-end cascade | 1.522 s | 1.349 s | **1.13x** |

Memory/resource observations after the final benchmark, sampled once at idle
and therefore not peak-memory numbers:

| Server | Magnitude RSS | Engine charge | Reference observation |
| --- | ---: | ---: | --- |
| Qwen3 text, context512/compressed | 0.847 GiB | 443.3 MB allocated; 355.0 MB weights; 15.2 MB state; 59.4 MB graphs | llama.cpp text was about 1.14 GiB in the earlier sample |
| Qwen3 ASR, context512 | 1.813 GiB | 758.1 MB allocated; 669.8 MB weights; 15.2 MB state; 59.4 MB graphs | roughly tied with llama.cpp ASR |
| Soprano TTS, context512 | 0.506 GiB | 114.8 MB allocated; 84.7 MB weights; 19.8 MB state; 8.8 MB graphs | still worse than llama.cpp's roughly 0.19 GiB |
| Total cascade | 3.166 GiB | not additive because host/malloc/page cache differ | roughly 3.23 GiB in the earlier llama.cpp sample |

So there is a real but modest memory advantage for the text LLM, while ASR is
approximately tied and Soprano remains worse. The total cascade is only
slightly lower than the earlier llama.cpp memory sample and should not be
overclaimed. There is no CPU-resource advantage: decode already parallelizes
across most of the 8-core host. The remaining LLM latency is decode/kernel
efficiency rather than an obvious memory-reservation or threading problem.

These caveats still apply: warm-server engineering measurements rather than
`mrig ab`; the llama.cpp reference was not refreshed; and the repeated benchmark
prompt intentionally benefits from prefix caching. A first-use/novel prompt is
closer to a 1.6 s cascade than the 1.52 s repeated-prompt median, still inside
the requested 1.5x band but not as close to 1x.

## Artifact inventory

All primary artifacts are below 1B parameters as packaged model families, with
these local GGUF file sizes:

| Model | Decoder GGUF | mmproj GGUF | Result |
| --- | ---: | ---: | --- |
| Qwen3-ASR-0.6B Q8 | 767.5 MiB | 204.5 MiB | Works; good transcription |
| Qwen3-0.6B text Q4_0 | 410.0 MiB | none | Works; correct simple answers, unreliable on the harder date question |
| tiny-voca 4.5M F32 | 11.6 MiB | 13.0 MiB | Works; fastest persistent-server TTS measured |
| Soprano 1.1 80M Q8/F16 | 81.0 MiB | 58.0 MiB | Works; faster than realtime |
| Pocket TTS English | 152.0 MiB | 57.1 MiB | Works with speaker reference; faster than realtime |
| Qwen3-TTS 0.6B converted Q8/F16 | 616.3 MiB | 725.4 MiB | Generates valid audio, but impractical on this CPU |

`evidence/qwen3-asr-mmproj-inventory.json` confirms the ASR projector is
`clip`/`qwen3a` and has 302 audio tensors. The TTS inventories expose the codec
and vocoder ownership problem clearly: audio generation is not just decoder
text output; generation involves model-specific generation state and mmproj-side
audio decoders.

## Persistent-server speech-in/speech-out result

Command path measured by `server_loop_bench.py`:

1. Qwen3-ASR-0.6B `/v1/audio/transcriptions` transcribes a 5 s WAV.
2. tiny-voca `/tts` synthesizes the transcript.
3. Both models stay loaded in persistent llama.cpp servers; prompt caching was
   disabled for the ASR measurements.

Three consecutive runs are in `evidence/server-loop-benchmark.json`:

| Metric | Run 1 | Run 2 | Run 3 |
| --- | ---: | ---: | ---: |
| ASR wall time | 1.736 s | 1.923 s | 1.808 s |
| ASR RTF vs 5 s input | 0.347 | 0.385 | 0.362 |
| TTS wall time | 0.228 s | 0.211 s | 0.233 s |
| TTS realtime factor | 29.6x | 32.0x | 29.0x |
| Speech-to-speech total | 1.965 s | 2.134 s | 2.041 s |
| Total RTF vs input | 0.393 | 0.427 | 0.408 |
| Output/input realtime factor | 3.44x | 3.16x | 3.31x |

The transcript was stable across runs:

> The New York Times, from July twenty-first, nineteen sixty-nine. This isn't just news print and ink. This is the moment.

The synthesized output was 6.752 s of valid WAV. This is the central positive
result: a sub-1B ASR plus very small TTS pipeline can complete faster than
realtime on CPU when the models are already loaded. Process startup dominates
cold CLI use; the cold-process harness measured 9.229 s end-to-end for the same
pipeline (`evidence/cli-loop-benchmark.json`).


## LFM3-Audio unified realtime model

The second round tested the modern LiquidAI LFM3-Audio-2B GGUF checkpoint as a
single model with ASR, TTS and realtime websocket streaming. This is not a
sub-1B model; it is included because it is the current compact unified-audio
reference requested for comparison. The decoder was Q4_K_M (about 1.1 GiB) and
the mmproj was Q4_K_M (about 165 MiB). Evidence:
`evidence/lfm3-realtime-benchmark.json`,
`evidence/lfm3-audio-model-inventory.json`,
`evidence/lfm3-audio-mmproj-inventory.json` and
`evidence/lfm3-conversation-output.wav`.

The input was a 3.328 s spoken question synthesized locally: "What happened on
July twenty-first, nineteen sixty-nine?" Chunks of 100 ms were streamed at real
input pace through llama.cpp `/v1/realtime`; this is true incremental audio
input, not the chunked whole-file Qwen3 fallback.

| Metric | Result |
| --- | ---: |
| First live transcription delta | 1.279 s after stream start |
| Final transcription | 0.467 s after input ended |
| Transcription result | correct: "What happened on July 21st, 1969?" |
| First conversation text | 0.285 s after input ended |
| First conversation audio | 0.707 s after input ended |
| Output duration | 7.12 s at 24 kHz PCM16 |
| Output generation factor | 0.659x realtime on this 8-core CPU |
| Total response completion | 10.804 s after response creation |

The text response was semantically correct:

> On July 21, 1969, Neil Armstrong and Buzz Aldrin made the first human steps on the Moon during the Apollo 11 mission, while Michael Collins orbited it.

A separate Qwen3-ASR transcription of the generated WAV confirmed intelligible
speech for the answer. This is a positive realtime-architecture result: causal
audio input, streaming output audio and unified ASR/TTS all work in the modern
artifact. On this CPU it is near-realtime rather than faster-than-realtime;
the smaller split Qwen3-ASR + tiny-voca loop remains much faster for
transcribe-and-resynthesize, but that loop is not a semantic voice assistant
and is utterance-based rather than truly streaming.


## Modern alternatives: performance and equivalence comparison

All models in this round used the same 3.328 s spoken question
(`evidence/question-input.wav`). "After end" means after the user finishes
speaking. For batch-input cascades, the upload happens after the utterance, so
wall time after upload is the closest equivalent. This distinction matters:
LFM3 realtime input is already being encoded while the user speaks; the cascade
measurement starts only once the complete WAV exists.

| System | Artifact size | Input path | First audio after end | Completion after end/upload | Output factor | Semantic result |
| --- | ---: | --- | ---: | ---: | ---: | --- |
| LFM3-Audio-2B Q4 | 1213 MiB | true streaming websocket | 0.707 s | 10.8 s | 0.659x realtime | Correct, detailed |
| LFM3-Omni-2B Q4 | 1327 MiB | true streaming websocket | 0.732 s | 10.2 s | 0.659x realtime | Correct but capped/truncated |
| LFM2.5-Audio-1.5B Q4 custom runner | 1025 MiB | batch WAV input, streaming output | 1.105 s | 12.2 s | 0.549x realtime | Partly incorrect and capped/truncated |
| Qwen3-ASR-0.6B + Qwen3-1.7B reasoning-on + tiny-voca | 2220 MiB | batch stages | 4.291 s | 4.291 s | output generation 32.2x realtime in TTS stage | Correct |
| Qwen3-ASR-0.6B + Qwen3-4B reasoning-off + Soprano | 3493 MiB | batch stages | 3.740 s | 3.740 s | output generation 12.0x realtime in TTS stage | Correct |
| Qwen3-ASR-0.6B + Qwen3-0.6B/1.7B reasoning-off + Soprano | 1520 MiB and up | batch stages | 3.5 s | 3.5 s | fast | Incorrect in both small-LLM runs |

Important interpretation:

1. **Best true realtime architecture: LFM3-Audio.** It is the smallest tested
   unified artifact with causal streaming input, live transcription, semantic
   voice chat and streaming speech output. It starts speaking about 0.7 s after
   the user stops; generation itself is 0.659x realtime on this CPU, so it is
   responsive but not faster than playback for long replies.
2. **LFM3-Omni is almost equivalent for audio speed, not superior.** Omni's
   first-audio latency and output factor matched LFM3-Audio within noise, but
   its mmproj is about 114 MiB larger and `/v1/realtime?intent=transcription`
   timed out after 30 s in this llama.cpp revision while conversation mode
   worked. Use Omni only when vision/omni input is actually needed.
3. **LFM2.5-Audio is a generation behind and not yet a clean reference.** It
   is smaller and its custom server starts output quickly (1.105 s), but input
   is batch WAV rather than true incremental streaming, output generation was
   slower (0.549x realtime), and the answer mixed correct moon-landing content
   with an incorrect Apollo launch statement. It also required building custom
   `llama-liquid-audio-*` runners from llama.cpp PR 18641; upstream llama.cpp
   does not ship the complete runner yet.
4. **A cascade can beat unified models in total completion time, but not in
   interaction shape.** The correct Qwen3-1.7B reasoning-on + tiny-voca cascade
   completed in 4.291 s after batch upload; the correct Qwen3-4B + Soprano
   cascade completed in 3.740 s. That is much faster completion than the unified
   models, but audio did not begin until the end of the batch pipeline in this
   harness. Those external cascade measurements were made before the native
   streaming sentence-level cascade existed; its measured result is in the
   post-comparison implementation round above.
5. **Reasoning quality is the semantic bottleneck, not ASR/TTS.** With
   reasoning off, both Qwen3-0.6B and Qwen3-1.7B hallucinated plausible-sounding
   but wrong answers. Qwen3-1.7B with reasoning enabled answered correctly in
   2.6-2.9 s. Thus the original strict sub-1B system is proven for ASR and TTS
   mechanics, but not for semantically reliable voice assistance on this test.
6. **tiny-voca is the throughput winner; Soprano is still lightweight.** In the
   correct 1.7B cascade, tiny-voca produced 10.016 s of speech in 0.311 s
   (32.2x realtime). Soprano produced 9.472 s in 1.501 s (6.31x realtime).
   Independent Qwen3-ASR retranscription confirmed both were intelligible
   (`evidence/asr-quality.json`); this experiment did not score naturalness.

Evidence: `evidence/lfm3-realtime-benchmark.json`,
`evidence/lfm3-omni-realtime-benchmark.json`,
`evidence/lfm25-server-benchmark.json`,
`evidence/cascade-qwen3-1p7-thinking-tinyvoca.json`,
`evidence/cascade-qwen3-1p7-thinking-soprano.json`,
`evidence/cascade-qwen3-4b-soprano.json`,
`evidence/cascade-qwen3-4b-tinyvoca.json`,
`evidence/cascade-qwen3-0p6-soprano.json`,
`evidence/cascade-qwen3-1p7-soprano.json`, and the corresponding WAV files.

## Chunked ASR fallback

Qwen3-ASR's `qwen3a` projector is not an incremental streaming encoder in
llama.cpp. `chunked_asr_bench.py` measures the practical fallback of splitting
the same 5 s input into 1 s chunks and transcribing each complete chunk.

Evidence: `evidence/chunked-asr-benchmark.json`.

- Total chunked transcription time: 3.273 s for 5 s input, RTF 0.655.
- Per-chunk RTF: 0.578 to 0.710.
- Combined transcript was intelligible but degraded at boundaries, including
  duplicated/fragmented date text.
- Whole-file transcription was both faster overall and cleaner.

Conclusion: chunked ASR can approach realtime but is not equivalent to true
streaming ASR. It repeats encoder/decoder work and loses cross-boundary context.
A realtime implementation needs incremental encoder state and cancellation-safe
partial conditioning, as the design document anticipated.

## Other TTS measurements

| Model | Text length/result | Runtime timing | Process wall/max RSS | Evidence |
| --- | --- | --- | --- | --- |
| tiny-voca | 6.752 s output | 0.211-0.233 s warm server | server memory not isolated | `server-loop-benchmark.json` |
| Soprano 1.1 80M | 6.08 s output | 0.86 s internal, 7.11x realtime | 1.04 s cold process, 202 MiB maxrss upper bound | `soprano-long.txt` |
| Pocket TTS English | 1.04 s output | 0.37 s internal, 2.82x realtime | 1.17 s cold process, 503 MiB maxrss upper bound | `pocket-short.txt` |
| Qwen3-TTS 0.6B | one frame, 0.08 s output | 4.20 s internal, 0.02x realtime | 12.08 s cold process, 6.36 GiB maxrss upper bound | `qwen3tts-one-frame-clean.txt` |

The Qwen3-TTS result is a negative result, not a failure of artifact conversion:
it emits a valid WAV, but its mmproj-side vocoder/tokenizer path is far too
heavy for this CPU at useful quality. tiny-voca, Soprano and Pocket are the
viable sub-1B CPU TTS candidates measured here.

## Architectural conclusions for Magnitude

1. **The premise is viable for audio mechanics.** Real sub-1B GGUF ASR and TTS
   artifacts can form a working speech-in/speech-out pipeline on ordinary CPU
   when kept loaded, and the native simple-question cascade was semantically
   correct. Semantic reliability is still a separate problem dominated by the
   language model: Qwen3-0.6B hallucinated the harder date question even though
   it answered the capital question correctly.
2. **The bottleneck is architecture integration, not host mel cost.** Rust
   log-mel preparation is only about 1.5% of realtime for the test input.
3. **ASR now has executable experimental evidence.** The qwen3a host CPU
   encoder, projector execution, media span routing and decoder conditioning
   are implemented enough to transcribe real WAV input correctly end-to-end.
   What remains missing is production-native Seismic executor integration and
   true incremental streaming state; release-profile websocket latency is now
   measured, but the host encoder remains experimental.
4. **TTS cannot be treated as ordinary text generation.** The native Soprano
   experiment now proves the required shape: codec-frame generation must publish
   hidden rows, an engine/client vocoder must own PCM synthesis, and API/web
   schemas must carry audio explicitly. The current host Vocos implementation is
   still experimental and whole-utterance, but the ownership contract is now
   executable rather than hypothetical.
5. **Realtime transport is now native, but true incremental realtime is not.**
   Magnitude has `/v1/audio/realtime` websocket chunk transcription, token
   deltas, concurrent work and complete-utterance speech events. LFM3-Audio
   still demonstrates the missing target architecture externally: causal
   streaming ASR and speech output through llama.cpp, with first output audio
   about 0.7 s after the spoken input ends. Magnitude now has best-effort work
   cancellation and sentence-overlapped cascade orchestration, but still lacks
   incremental encoder state, endpointing and frame-incremental codec/vocoder
   output.
6. **Model selection is a latency/quality trade-off.** Qwen3-TTS is nominally
   sub-1B but impractical here; tiny-voca/Soprano/Pocket are much smaller and
   faster. LFM3-Audio is larger than the original sub-1B target but is the only
   tested artifact that unifies incremental ASR, semantic voice chat and TTS.
   For a first native Magnitude TTS target, tiny-voca or Soprano remain better
   speed candidates; LFM3-Audio is the better architecture reference for true
   realtime any-to-any audio.
7. **Recommended split depends on the product target.** For true realtime
   interaction, copy the LFM3-Audio architecture contract. For maximum CPU
   throughput with correct simple answers, the cascaded Qwen3-ASR-0.6B +
   Qwen3-1.7B reasoning-on + tiny-voca/Soprano stack was faster end-to-end but
   batch-oriented and larger on disk. LFM2.5-Audio should wait for upstream
   runner support; LFM3-Omni should be used only when vision/omni input matters.


### Native realtime reproduction

With the three GGUF model sets present locally, the measured topology is three
warm CPU servers plus the cascade client:

```sh
cargo build --release -p magnitude-engine-cli
# Optional but recommended on hosts where the model directory is a slow root
# filesystem: copy the three model directories under /dev/shm/magnitude-models
# and substitute that prefix below. The measured run used tmpfs-backed files.
./target/release/magnitude-engine --model /tmp/qwen3asr-models/Qwen3-ASR-Q8_0.gguf \
  --projector /tmp/qwen3asr-models/mmproj-Q8_0.gguf --device cpu \
  --port 8098 --served-model qwen3asr --context-tokens 512 --prefill-tokens 32
./target/release/magnitude-engine --model /tmp/qwen3text-models/Qwen3-0.6B-Q4_0.gguf \
  --device cpu --port 8097 --served-model qwen3text --context-tokens 512 \
  --prefill-tokens 32 --method plain
./target/release/magnitude-engine --model /tmp/soprano-models/Soprano-1.1-80M-Q8_0.gguf \
  --projector /tmp/soprano-models/mmproj-Soprano-1.1-80M-F16.gguf --device cpu \
  --port 8099 --served-model soprano --method plain --context-tokens 512 --prefill-tokens 32
python3 realtime_websocket_bench.py \
  --input evidence/simple-question-input.wav \
  --runtime-label 'magnitude-engine release profile, CPU, warm persistent servers' \
  --chunk-ms 2000
python3 realtime_websocket_bench.py --chunk-ms 1700 --pace-input \
  --output evidence/realtime-paced-cascade.wav \
  --report evidence/realtime-paced-cascade-report.json
python3 realtime_websocket_bench.py --stream-cascade \
  --input evidence/two-sentence-question.wav \
  --output evidence/two-sentence-streaming.wav \
  --report evidence/two-sentence-streaming-report.json
python3 realtime_cancel_probe.py ws://127.0.0.1:8099/v1/audio/realtime?model=soprano \
  > evidence/realtime-cancel-probe.json
```

## Reproduction entry points

- `inspect_audio_gguf.py MODEL.gguf` inventories audio metadata/tensors.
- `qwen3a_mel.py INPUT.wav --json` runs the NumPy preprocessing reference.
- `qwen3a_mel.rs` is the dependency-free Rust preprocessing reference.
- `bench_audio.py` measures cold-process ASR plus TTS loops.
- `server_loop_bench.py` measures persistent-server speech-in/speech-out loops.
- `chunked_asr_bench.py` measures the non-incremental chunked ASR fallback.
- `realtime_lfm3_bench.py` measures true websocket streaming ASR and speech-in/speech-out conversation with LFM3-Audio/Omni.
- `lfm25_server_bench.py` measures the custom LFM2.5 liquid-audio server.
- `cascade_voice_bench.py` measures semantic ASR -> LLM -> TTS voice-chat cascades.
- `realtime_websocket_bench.py` measures the native experimental websocket
  chunked-ASR -> text-LLM -> Soprano cascade and records ordered event timings;
  `--stream-cascade` overlaps streaming LLM sentences with TTS work items.
- `realtime_cancel_probe.py` validates realtime work cancellation and slot reuse.
- `engine/families/llama/examples/qwen3vl_inspect.rs` validates experimental
  Magnitude recognition of the Qwen3-ASR decoder backbone and strict audio
  binding when given the mmproj header.
- `engine/families/llama/examples/qwen3a_audio_input.rs` validates real WAV
  preprocessing plus `<|audio_start|><|audio_pad|><|audio_end|>` input expansion.
