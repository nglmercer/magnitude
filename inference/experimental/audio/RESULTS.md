# Experimental audio results

This branch is an experiment, not a production audio implementation. The
measurements separate three things explicitly:

- **Native Magnitude work**: model-family recognition and host preprocessing
  implemented in this repository.
- **Reference execution**: the same GGUF artifacts run through upstream
  llama.cpp to establish whether the model artifacts and pipeline are viable.
- **Not implemented yet**: native audio encoder/projector execution, audio input
  spans in the engine, codec-token output ownership, server/client/web API
  surfaces and true incremental realtime ASR.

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

The Rust preprocessor produced the same normalized feature statistics as the
Python reference on the 5 s test clip: minimum about -0.523785, maximum about
1.476215, mean about 0.153613. The dependency-free Rust version processed 5 s
of 16 kHz mono audio into 500 frames of 128 mel bins in 0.0751 s on this 8-core
CPU, RTF 0.0150. This is fast enough that host mel preparation is not the
pipeline bottleneck.

## Artifact inventory

All primary artifacts are below 1B parameters as packaged model families, with
these local GGUF file sizes:

| Model | Decoder GGUF | mmproj GGUF | Result |
| --- | ---: | ---: | --- |
| Qwen3-ASR-0.6B Q8 | 767.5 MiB | 204.5 MiB | Works; good transcription |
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
the smaller split Qwen3-ASR + tiny-voca pipeline remains much faster, but it
is utterance-based rather than truly streaming.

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

1. **The premise is viable.** Real sub-1B GGUF ASR and TTS artifacts can form a
   faster-than-realtime speech-in/speech-out pipeline on ordinary CPU when kept
   loaded.
2. **The bottleneck is architecture integration, not host mel cost.** Rust
   log-mel preparation is only about 1.5% of realtime for the test input.
3. **ASR is closest to native implementation.** The decoder backbone is now
   recognized experimentally, and the host preprocessing contract is validated.
   The missing native pieces are the qwen3a convolutional/audio encoder,
   projector execution, media span routing and decoder conditioning.
4. **TTS cannot be treated as ordinary text generation.** tiny-voca and Soprano
   are small enough, but their generation processes and vocoders live outside
   the current text decoder output model. A real implementation needs explicit
   output modalities and codec/audio artifact ownership.
5. **True realtime is proven externally but not implemented natively.** LFM3-Audio
   demonstrates causal streaming ASR and speech output through llama.cpp, with
   first output audio about 0.7 s after the spoken input ends. Magnitude still
   lacks the native incremental encoder state, codec-token output path and
   websocket/client API needed to reproduce it.
6. **Model selection is a latency/quality trade-off.** Qwen3-TTS is nominally
   sub-1B but impractical here; tiny-voca/Soprano/Pocket are much smaller and
   faster. LFM3-Audio is larger than the original sub-1B target but is the only
   tested artifact that unifies incremental ASR, semantic voice chat and TTS.
   For a first native Magnitude TTS target, tiny-voca or Soprano remain better
   speed candidates; LFM3-Audio is the better architecture reference for true
   realtime any-to-any audio.

## Reproduction entry points

- `inspect_audio_gguf.py MODEL.gguf` inventories audio metadata/tensors.
- `qwen3a_mel.py INPUT.wav --json` runs the NumPy preprocessing reference.
- `qwen3a_mel.rs` is the dependency-free Rust preprocessing reference.
- `bench_audio.py` measures cold-process ASR plus TTS loops.
- `server_loop_bench.py` measures persistent-server speech-in/speech-out loops.
- `chunked_asr_bench.py` measures the non-incremental chunked ASR fallback.
- `realtime_lfm3_bench.py` measures true websocket streaming ASR and speech-in/speech-out conversation with LFM3-Audio.
- `engine/families/llama/examples/qwen3vl_inspect.rs` validates experimental
  Magnitude recognition of the Qwen3-ASR decoder backbone.
