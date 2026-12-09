# Engine-speed comparison: Magnitude vs llama.cpp, Ollama and ONNX Runtime

Experimental CPU evidence, collected on 2026-12-09. This measures the text
inference engine itself; it is not an audio benchmark. Magnitude does not yet
execute audio models natively, so text decoding is the common denominator that
all four engines can run.

## Host and model

- CPU: Intel Xeon Platinum 8259CL @ 2.50 GHz, 8 cores, AVX-512 VNNI.
- RAM: 31 GiB. The first table is the original CPU-only comparison; the GPU section below uses the NVIDIA T4 installed later in the session.
- GGUF model: `Llama-3.2-1B-Instruct-Q4_K_M.gguf`, 771 MiB.
- GGUF engines: llama.cpp, Ollama and Magnitude loaded the same GGUF bytes,
  with a 2048-token context and 8 CPU threads where configurable.
- ONNX Runtime cannot consume GGUF. It used the onnx-community Llama 3.2 CPU
  int4 ONNX artifact (`model.onnx` + 1.8 GiB `model.onnx.data`) through a
  direct KV-cache decode loop. ONNX is therefore an engine+format ecosystem
  comparison, not a byte-identical model comparison.
- Protocol: one warmup, then 3 measured runs per engine, 64 completion tokens,
  greedy decoding, unique prompt nonces to avoid prefix-cache reuse.

## Main result

Native/server decode throughput is the cleanest speed number where available;
otherwise the table uses the direct decode-loop measurement.

| Engine | Decode tok/s | Prompt tok/s | First token | 64-token total | Peak RSS |
|---|---:|---:|---:|---:|---:|
| **ONNX Runtime 1.23.2** | **29.29** | ~189 | 0.391 s | **2.567 s** | 1764 MiB |
| **Ollama 0.40.21** | **24.15** | **229.1** | **0.326 s** | **2.979 s** | **978 MiB** |
| **Magnitude experimental** | **23.65** | 99.1 | 0.722 s | 3.434 s | 1317 MiB |
| **llama.cpp 1.1-dev** | 22.27 | 178.0 | 0.411 s | 3.265 s | 1388 MiB |

External after-first-token throughput, including the serving/client path, was
consistent with those native numbers: ONNX 29.29, Ollama 23.80, Magnitude
23.24 and llama.cpp 22.28 tok/s.

## Interpretation

1. **Magnitude's decode engine is competitive.** At 23.65 tok/s it is about
   6% faster than the local llama.cpp server build and about 2% slower than
   Ollama's embedded llama.cpp runner.
2. **Magnitude loses end-to-end latency on prompt processing, not decoding.**
   Its prompt ingestion was about 99 tok/s versus 178 tok/s for llama.cpp and
   229 tok/s for Ollama. That is why its first token took 0.722 s despite good
   decode speed.
3. **ONNX Runtime was fastest in this test**, but it ran a different ONNX
   artifact and a larger 1.8 GiB weight payload. Treat it as a strong reference
   point, not proof that ONNX would be faster on identical bytes.
4. **Ollama is not an independent runtime here.** Its runner is llama.cpp; the
   comparison mostly measures Ollama's bundled/build/runtime configuration.
5. **Magnitude memory use is competitive.** Its 1317 MiB peak tree RSS was
   below llama.cpp's 1388 MiB and well below ONNX Runtime's 1764 MiB, though
   Ollama's runner tree was lower at 978 MiB.

## Vulkan/CUDA GPU comparison on the NVIDIA T4

New evidence: `evidence/vulkan-engine-comparison.json`. The GGUF servers used
the same Llama 3.2 1B Q4_K_M bytes and a 2048-token context. Direct llama.cpp
servers were run without prompt-cache reuse; a same-shape warmup was performed
so steady-state numbers do not include first-shape GPU compilation. Ollama keeps
its normal serving behavior, so it is a serving-stack comparison, not an
independent engine.

| Engine/backend | Decode tok/s | Short prompt 71 tok | Long prompt throughput | TTFT | Startup/load |
|---|---:|---:|---:|---:|---:|
| **llama.cpp CUDA direct** | **180.78** | **~4.2k tok/s** | **~7.4-7.6k tok/s** | **0.021 s** | 1.62 s warm, 48.59 s first JIT |
| **llama.cpp Vulkan direct** | **173.55** | **~2.0-2.6k tok/s** | **~4.7-6.2k tok/s** | **0.036 s** | 3.87 s |
| **Ollama Vulkan** | **175.29** | serving cache affects measurement | not separately measured | **0.028 s** | 4.51 s model load |
| **Magnitude Vulkan** | 171.53 | 636-662 tok/s | 1.34-1.41k tok/s | 0.112 s | 25.96 s warm, 520.71 s cold |
| ONNX Runtime 1.23.2 CPU | 29.29 | ~189 tok/s CPU | CPU reference only | 0.391 s | 5.61 s model load |

Observed GPU memory was similar across engines: about 0.9-1.0 GiB VRAM for the
1B Q4_K_M model. Host RSS in the short benchmark was about 716-756 MiB for
direct llama.cpp CUDA/Vulkan, 830 MiB for Magnitude Vulkan and up to 1246 MiB
for the Ollama serving tree.

Interpretation:

1. **Magnitude Vulkan decode is competitive.** At 171.5 tok/s it is within
   about 1-5% of llama.cpp Vulkan and within about 5% of llama.cpp CUDA.
2. **llama.cpp is clearly better overall today.** CUDA is fastest, Vulkan is
   close in decode, and both are far ahead of Magnitude in prompt ingestion and
   startup.
3. **Magnitude's remaining weakness is not decode.** Its prefill is roughly
   3-5x behind llama.cpp Vulkan and 6-11x behind llama.cpp CUDA in these
   measurements, while startup is also much slower.
4. **Vulkan is the practical Magnitude GPU path on this T4.** CUDA works at the
   driver/llama.cpp level, but Magnitude's CUDA backend rejects sm_75 because
   its emitter floor is sm_80.
5. **ONNX Runtime has no Vulkan provider here.** Its CPU result remains only a
   reference point, not a Vulkan/GPU comparison.

## Magnitude startup caveat

The first cold Magnitude load spent about 309 s in one-time kernel/machine
measurement and preparation. With that cache present, the benchmarked server
startup was 11.40 s. llama.cpp API startup was 2.45 s; Ollama's API became
ready in 0.34 s but model loading is deferred into request handling. These
startup numbers are separate from steady-state inference speed.

## Experimental Magnitude artifact support

To run the common Llama 3.2 GGUF, the strict `llama` family was experimentally
extended to admit:

- tied output embeddings when `output.weight` is absent;
- the checkpoint's `rope_freqs.weight` tensor as an admitted but unused tensor.

The rope caveat matters for long-position semantic equivalence: this artifact
omits the rope-scaling metadata needed to reproduce the stored scaled divisors
from headers alone, so the experimental import uses the unscaled table while
binding the tensor as unused. Rope scaling does not change operator cost, and
all benchmark outputs correctly counted the requested sequence at these short
positions, but this is not yet production-complete rope-scaling support.

## Raw evidence

- `evidence/engine-speed-benchmark.json`: complete measurements, individual
  runs, native timings, memory samples and output text.
- `evidence/llama-cpp-server.log`
- `evidence/ollama-server.log`
- `evidence/magnitude-engine-server.log`
- `engine_speed_bench.py`: the ad-hoc harness used to collect the evidence.

This is experimental evidence collection, not the production `mrig` benchmark
flow and not a CI-validated performance regression suite.
