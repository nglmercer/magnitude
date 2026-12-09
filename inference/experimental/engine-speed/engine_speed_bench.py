#!/usr/bin/env python3
"""Ad-hoc CPU engine-speed probe for one Llama 3.2 1B model.

This is experimental evidence collection, not the production benchmark harness.
It compares decode latency externally over the OpenAI/native HTTP APIs where a
server exists, and token-step timing directly for ONNX Runtime.
"""

import argparse
import json
import os
import time
import signal
import subprocess
import threading
from pathlib import Path

import psutil
import requests

PROMPT_BODY = "Count from one to forty, separated by commas. Do not explain."
SYSTEM_BODY = "You are a benchmark generator. Output only the requested sequence. Never repeat the instructions."


def benchmark_messages(prompt: str, nonce: int | None = None) -> list[dict]:
    system = SYSTEM_BODY if nonce is None else f"Benchmark nonce {nonce}. {SYSTEM_BODY}"
    return [{"role": "system", "content": system}, {"role": "user", "content": prompt}]


def now() -> float:
    return time.perf_counter()


_tokenizer = None

def count_text_tokens(text: str) -> int:
    """Count generated text with the benchmark tokenizer when a server does not report usage."""
    global _tokenizer
    if not text:
        return 0
    if _tokenizer is None:
        from transformers import AutoTokenizer
        _tokenizer = AutoTokenizer.from_pretrained("/home/ubuntu/tmpaudio/models/llama32-onnx")
    return len(_tokenizer.encode(text, add_special_tokens=False))


class MemoryProbe:
    def __init__(self, pid: int | None = None):
        self.pid = pid
        self.peak = 0
        self.samples = []
        self.stop_event = threading.Event()
        self.thread = None

    def tree_rss(self) -> int:
        if self.pid is None:
            process = psutil.Process()
            return process.memory_info().rss
        try:
            root = psutil.Process(self.pid)
            processes = [root, *root.children(recursive=True)]
            return sum(process.memory_info().rss for process in processes if process.is_running())
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            return 0

    def sample_once(self):
        rss = self.tree_rss()
        self.samples.append(rss)
        self.peak = max(self.peak, rss)

    def start(self):
        self.sample_once()
        def loop():
            while not self.stop_event.wait(0.05):
                self.sample_once()
        self.thread = threading.Thread(target=loop, daemon=True)
        self.thread.start()

    def stop(self):
        if self.thread:
            self.stop_event.set()
            self.thread.join(timeout=1)
        self.sample_once()


def terminate(process: subprocess.Popen):
    if process.poll() is not None:
        return
    try:
        root = psutil.Process(process.pid)
        children = root.children(recursive=True)
        for child in children:
            child.terminate()
        root.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            for child in children:
                try:
                    child.kill()
                except psutil.NoSuchProcess:
                    pass
            root.kill()
            process.wait(timeout=5)
    except (psutil.NoSuchProcess, ProcessLookupError):
        pass


def wait_health(port: int, process: subprocess.Popen, timeout: float = 120.0) -> float:
    start = now()
    while now() - start < timeout:
        if process.poll() is not None:
            raise RuntimeError(f"server exited with {process.returncode}")
        try:
            response = requests.get(f"http://127.0.0.1:{port}/health", timeout=1)
            if response.status_code == 200:
                return now() - start
        except requests.RequestException:
            pass
        time.sleep(0.2)
    raise TimeoutError(f"server on {port} did not become healthy")


def wait_ollama(port: int, process: subprocess.Popen, timeout: float = 30.0) -> float:
    start = now()
    while now() - start < timeout:
        if process.poll() is not None:
            raise RuntimeError(f"ollama exited with {process.returncode}")
        try:
            response = requests.get(f"http://127.0.0.1:{port}/api/version", timeout=1)
            if response.status_code == 200:
                return now() - start
        except requests.RequestException:
            pass
        time.sleep(0.2)
    raise TimeoutError("ollama did not become ready")


def openai_stream(port: int, model: str, prompt: str, max_tokens: int, nonce: int | None = None) -> dict:
    body = {
        "model": model,
        "messages": benchmark_messages(prompt, nonce=nonce),
        "max_tokens": max_tokens,
        "temperature": 0,
        "top_p": 1,
        "stream": True,
    }
    start = now()
    first = None
    end = None
    text_parts = []
    chunks = 0
    finish = None
    usage = None
    timings = None
    error = None
    try:
        response = requests.post(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            json=body,
            stream=True,
            timeout=120,
        )
        response.raise_for_status()
        for line in response.iter_lines():
            if not line or not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if payload == b"[DONE]":
                break
            try:
                obj = json.loads(payload)
            except json.JSONDecodeError:
                continue
            chunks += 1
            if obj.get("usage"):
                usage = obj["usage"]
            if obj.get("timings"):
                timings = obj["timings"]
            choices = obj.get("choices") or []
            if choices:
                choice = choices[0]
                if choice.get("finish_reason"):
                    finish = choice["finish_reason"]
                delta = choice.get("delta") or choice.get("message") or {}
                content = delta.get("content") or ""
                if content:
                    if first is None:
                        first = now()
                    text_parts.append(content)
        end = now()
    except Exception as exc:
        end = now()
        error = f"{type(exc).__name__}: {exc}"
    text = "".join(text_parts)
    completion = (usage or {}).get("completion_tokens") or (timings or {}).get("predicted_n") or count_text_tokens(text)
    decode_seconds = (end - first) if first and end else None
    total_seconds = end - start
    return {
        "protocol": "openai-stream",
        "start_to_first_seconds": (first - start) if first else None,
        "total_seconds": total_seconds,
        "decode_seconds_after_first": decode_seconds,
        "completion_tokens": completion,
        "completion_tokens_per_second_total": (completion / total_seconds) if completion else None,
        "completion_tokens_per_second_after_first": ((completion - 1) / decode_seconds) if completion and decode_seconds and completion > 1 else None,
        "chunks": chunks,
        "finish_reason": finish,
        "usage": usage,
        "server_timings": timings,
        "text": text,
        "error": error,
    }


def ollama_stream(port: int, model: str, prompt: str, max_tokens: int, nonce: int | None = None) -> dict:
    body = {
        "model": model,
        "messages": benchmark_messages(prompt, nonce=nonce),
        "stream": True,
        "think": False,
        "keep_alive": -1,
        "options": {
            "num_ctx": 2048,
            "temperature": 0,
            "top_p": 1,
            "seed": 42,
            "num_predict": max_tokens,
            "num_thread": 8,
        },
    }
    start = now()
    first = None
    end = None
    text_parts = []
    chunks = 0
    final = {}
    error = None
    try:
        response = requests.post(f"http://127.0.0.1:{port}/api/chat", json=body, stream=True, timeout=120)
        response.raise_for_status()
        for line in response.iter_lines():
            if not line:
                continue
            obj = json.loads(line)
            chunks += 1
            content = (obj.get("message") or {}).get("content") or ""
            if content:
                if first is None:
                    first = now()
                text_parts.append(content)
            if obj.get("done"):
                final = obj
                break
        end = now()
    except Exception as exc:
        end = now()
        error = f"{type(exc).__name__}: {exc}"
    completion = final.get("eval_count") or 0
    total_seconds = end - start
    decode_seconds = (end - first) if first and end else None
    return {
        "protocol": "ollama-native-stream",
        "start_to_first_seconds": (first - start) if first else None,
        "total_seconds": total_seconds,
        "decode_seconds_after_first": decode_seconds,
        "completion_tokens": completion,
        "completion_tokens_per_second_total": (completion / total_seconds) if completion else None,
        "completion_tokens_per_second_after_first": ((completion - 1) / decode_seconds) if completion and decode_seconds and completion > 1 else None,
        "chunks": chunks,
        "finish_reason": final.get("done_reason"),
        "native_counters": final,
        "native_eval_tokens_per_second": (completion / (final.get("eval_duration", 0) / 1e9)) if completion and final.get("eval_duration") else None,
        "native_prompt_tokens_per_second": (final.get("prompt_eval_count", 0) / (final.get("prompt_eval_duration", 1) / 1e9)) if final.get("prompt_eval_duration") else None,
        "text": "".join(text_parts),
        "error": error,
    }


def benchmark_server(engine: str, port: int, model: str, repeats: int, max_tokens: int, native: str, pid: int) -> dict:
    probe = MemoryProbe(pid)
    probe.start()
    try:
        warmup = ollama_stream(port, model, "Warmup. Count to five.", 12) if native == "ollama" else openai_stream(port, model, "Warmup. Count to five.", 12)
        runs = []
        for index in range(repeats):
            prompt = PROMPT_BODY
            result = ollama_stream(port, model, prompt, max_tokens, nonce=index + 1) if native == "ollama" else openai_stream(port, model, prompt, max_tokens, nonce=index + 1)
            result["prompt"] = prompt
            runs.append(result)
        return {"engine": engine, "warmup": warmup, "runs": runs, "memory": memory_result(probe)}
    finally:
        probe.stop()


def memory_result(probe: MemoryProbe) -> dict:
    return {
        "peak_tree_rss_bytes": probe.peak,
        "peak_tree_rss_mib": probe.peak / 1024 / 1024,
        "last_tree_rss_bytes": probe.samples[-1] if probe.samples else 0,
    }


def benchmark_onnx(path: Path, repeats: int, max_tokens: int) -> dict:
    """Benchmark the Transformers.js-style ONNX decoder artifact directly.

    The artifact is a decoder with explicit KV-cache inputs/outputs, not an
    onnxruntime-genai package. This loop therefore measures ONNX Runtime's
    CPU execution engine itself, including Python/token-loop overhead.
    """
    import numpy as np
    import onnxruntime as ort
    from transformers import AutoTokenizer

    process = psutil.Process()
    before_load = process.memory_info().rss
    load_start = now()
    options = ort.SessionOptions()
    options.intra_op_num_threads = 8
    options.inter_op_num_threads = 1
    model_file = path / "model_q4.onnx"
    if not model_file.exists():
        model_file = path / "model.onnx"
    session = ort.InferenceSession(str(model_file), sess_options=options, providers=["CPUExecutionProvider"])
    tokenizer = AutoTokenizer.from_pretrained(str(path))
    load_seconds = now() - load_start
    after_load = process.memory_info().rss

    input_names = [item.name for item in session.get_inputs()]
    output_names = [item.name for item in session.get_outputs()]
    past_names = [name for name in input_names if name.startswith("past_key_values.")]
    kv_shape = session.get_inputs()[input_names.index(past_names[0])].shape
    kv_heads = int(kv_shape[1])
    head_width = int(kv_shape[3])

    def empty_past():
        return {
            name: np.zeros((1, kv_heads, 0, head_width), dtype=np.float32)
            for name in past_names
        }

    def generate(prompt: str, count: int, nonce: int | None = None) -> dict:
        messages = benchmark_messages(prompt, nonce=nonce)
        rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        ids = tokenizer.encode(rendered, add_special_tokens=True)
        prompt_length = len(ids)
        past = empty_past()
        total_start = now()
        durations = []
        tokens = []
        pieces = []
        error = None
        try:
            # Prefill: the whole prompt is evaluated in one ONNX invocation.
            step_start = now()
            inputs = {
                "input_ids": np.array([ids], dtype=np.int64),
                "attention_mask": np.ones((1, prompt_length), dtype=np.int64),
                **({"position_ids": np.arange(prompt_length, dtype=np.int64)[None, :]} if "position_ids" in input_names else {}),
                **past,
            }
            outputs = session.run(output_names, inputs)
            durations.append(now() - step_start)
            logits = outputs[0]
            past = {
                name: outputs[output_names.index(name.replace("past_key_values.", "present."))]
                for name in past_names
            }
            token = int(np.argmax(logits[0, -1]))
            tokens.append(token)
            pieces.append(tokenizer.decode([token]))

            # Decode: one input token per invocation, reusing the KV cache.
            while len(tokens) < count and token != tokenizer.eos_token_id:
                step_start = now()
                position = prompt_length + len(tokens) - 1
                mask_length = prompt_length + len(tokens)
                inputs = {
                    "input_ids": np.array([[token]], dtype=np.int64),
                    "attention_mask": np.ones((1, mask_length), dtype=np.int64),
                    **({"position_ids": np.array([[position]], dtype=np.int64)} if "position_ids" in input_names else {}),
                    **past,
                }
                outputs = session.run(output_names, inputs)
                durations.append(now() - step_start)
                logits = outputs[0]
                past = {
                    name: outputs[output_names.index(name.replace("past_key_values.", "present."))]
                    for name in past_names
                }
                token = int(np.argmax(logits[0, -1]))
                tokens.append(token)
                pieces.append(tokenizer.decode([token]))
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        end = now()
        first = durations[0] if durations else None
        decode_tail = sum(durations[1:]) if len(durations) > 1 else None
        completion = len(tokens)
        total = end - total_start
        return {
            "protocol": "onnxruntime-direct-kv-loop",
            "prompt_tokens": prompt_length,
            "start_to_first_seconds": first,
            "first_generate_step_seconds": first,
            "total_seconds": total,
            "decode_seconds_after_first": decode_tail,
            "completion_tokens": completion,
            "completion_tokens_per_second_total": completion / total if completion else None,
            "completion_tokens_per_second_after_first": (completion - 1) / decode_tail if completion > 1 and decode_tail else None,
            "mean_decode_step_seconds_after_first": decode_tail / (completion - 1) if completion > 1 and decode_tail else None,
            "text": "".join(pieces),
            "error": error,
        }

    warmup = generate("Warmup. Count to five.", 12)
    runs = []
    for index in range(repeats):
        prompt = PROMPT_BODY
        result = generate(prompt, max_tokens, nonce=index + 1)
        result["prompt"] = prompt
        runs.append(result)
    peak = process.memory_info().rss
    return {
        "engine": "onnxruntime",
        "load_seconds": load_seconds,
        "warmup": warmup,
        "runs": runs,
        "memory": {
            "process_rss_before_load_mib": before_load / 1024 / 1024,
            "process_rss_after_load_mib": after_load / 1024 / 1024,
            "process_rss_after_runs_mib": peak / 1024 / 1024,
            "load_rss_increase_mib": (after_load - before_load) / 1024 / 1024,
        },
    }


def summarize(engine_result: dict) -> dict:
    valid = [run for run in engine_result["runs"] if not run.get("error") and run.get("completion_tokens")]
    def mean(field):
        values = [run[field] for run in valid if run.get(field) is not None]
        return sum(values) / len(values) if values else None
    return {
        "engine": engine_result["engine"],
        "runs": len(valid),
        "mean_completion_tokens": mean("completion_tokens"),
        "mean_start_to_first_seconds": mean("start_to_first_seconds"),
        "mean_total_seconds": mean("total_seconds"),
        "mean_completion_tokens_per_second_total": mean("completion_tokens_per_second_total"),
        "mean_completion_tokens_per_second_after_first": mean("completion_tokens_per_second_after_first"),
        "mean_server_native_decode_tokens_per_second": (lambda values: sum(values) / len(values) if values else None)([
            run["server_timings"]["predicted_per_second"]
            for run in valid
            if run.get("server_timings") and run["server_timings"].get("predicted_per_second") is not None
        ]),
        "mean_ollama_native_eval_tokens_per_second": (lambda values: sum(values) / len(values) if values else None)([
            run["native_eval_tokens_per_second"]
            for run in valid
            if run.get("native_eval_tokens_per_second") is not None
        ]),
        "memory": engine_result.get("memory"),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--llama-server", type=Path, default=Path("/home/ubuntu/tmpaudio/llama.cpp/build/bin/llama-server"))
    parser.add_argument("--llama-libdir", type=Path, default=Path("/home/ubuntu/tmpaudio/llama.cpp/build/bin"))
    parser.add_argument("--magnitude-engine", type=Path, default=Path("/home/ubuntu/repos/magnitude/inference/target/release/magnitude-engine"))
    parser.add_argument("--ollama", type=Path, default=Path("/home/ubuntu/tmpaudio/ollama-install/bin/ollama"))
    parser.add_argument("--ollama-models", type=Path, default=Path("/home/ubuntu/tmpaudio/ollama-models"))
    parser.add_argument("--ollama-home", type=Path, default=Path("/home/ubuntu/tmpaudio/ollama-home"))
    parser.add_argument("--gguf", type=Path, default=Path("/home/ubuntu/tmpaudio/models/llama32-1b/Llama-3.2-1B-Instruct-Q4_K_M.gguf"))
    parser.add_argument("--onnx-model", type=Path, default=Path("/home/ubuntu/tmpaudio/models/llama32-onnx"))
    parser.add_argument("--output", type=Path, default=Path("/home/ubuntu/repos/magnitude/inference/experimental/engine-speed/evidence/engine-speed-benchmark.json"))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--engines", default="llama.cpp,ollama,onnxruntime,magnitude")
    args = parser.parse_args()

    selected = set(args.engines.split(","))
    results = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "host": {
            "cpu_count": os.cpu_count(),
            "memory_bytes": psutil.virtual_memory().total,
        },
        "protocol": {
            "prompt_body": PROMPT_BODY,
            "repeats": args.repeats,
            "max_tokens": args.max_tokens,
            "notes": [
                "GGUF runs use a 2048-token context and the same 771 MiB Llama-3.2-1B-Instruct-Q4_K_M.gguf bytes for llama.cpp, Ollama and Magnitude.",
                "ONNX Runtime cannot consume GGUF here; it uses onnx-community's Llama 3.2 CPU int4 ONNX artifact, so format/quantization are not byte-equivalent.",
                "External throughput after first token is (completion_tokens - 1) / (end - first_chunk).",
                "Servers are warmed once; every measured prompt has a unique nonce to reduce prefix-cache reuse.",
            ],
        },
        "engines": [],
    }

    if "llama.cpp" in selected:
        log = open(args.output.parent / "llama-cpp-server.log", "w")
        env = os.environ.copy()
        env["LD_LIBRARY_PATH"] = str(args.llama_libdir) + os.pathsep + env.get("LD_LIBRARY_PATH", "")
        process = subprocess.Popen([
            str(args.llama_server), "-m", str(args.gguf), "--port", "18131", "-t", "8", "-c", "2048", "-np", "1",
            "--temp", "0", "--no-cache-prompt", "--cache-reuse", "0",
        ], stdout=log, stderr=subprocess.STDOUT, env=env, cwd=str(args.llama_libdir))
        try:
            startup = wait_health(18131, process)
            result = benchmark_server("llama.cpp", 18131, "llama-bench", args.repeats, args.max_tokens, "openai", process.pid)
            result["startup_seconds"] = startup
            results["engines"].append(result)
        finally:
            terminate(process)
            log.close()

    if "ollama" in selected:
        log = open(args.output.parent / "ollama-server.log", "w")
        env = os.environ.copy()
        env.update({
            "HOME": str(args.ollama_home),
            "OLLAMA_MODELS": str(args.ollama_models),
            "OLLAMA_HOST": "127.0.0.1:18133",
            "OLLAMA_NUM_PARALLEL": "1",
            "OLLAMA_MAX_LOADED_MODELS": "1",
            "OLLAMA_KEEP_ALIVE": "-1",
        })
        process = subprocess.Popen([str(args.ollama), "serve"], stdout=log, stderr=subprocess.STDOUT, env=env)
        try:
            startup = wait_ollama(18133, process)
            result = benchmark_server("ollama", 18133, "llama-bench", args.repeats, args.max_tokens, "ollama", process.pid)
            result["startup_seconds"] = startup
            results["engines"].append(result)
        finally:
            terminate(process)
            log.close()

    if "onnxruntime" in selected:
        results["engines"].append(benchmark_onnx(args.onnx_model, args.repeats, args.max_tokens))

    if "magnitude" in selected:
        log = open(args.output.parent / "magnitude-engine-server.log", "w")
        cache = Path("/home/ubuntu/tmpaudio/magnitude-kernel-cache")
        cache.mkdir(parents=True, exist_ok=True)
        process = subprocess.Popen([
            str(args.magnitude_engine), "--model", str(args.gguf), "--no-projector", "--host", "127.0.0.1",
            "--port", "18132", "--served-model", "llama-bench", "--context-tokens", "2048",
            "--output-capacity", "128", "--device", "cpu", "--method", "plain", "--cache-dir", str(cache),
        ], stdout=log, stderr=subprocess.STDOUT)
        try:
            startup = wait_health(18132, process, timeout=600)
            result = benchmark_server("magnitude", 18132, "llama-bench", args.repeats, args.max_tokens, "openai", process.pid)
            result["startup_seconds"] = startup
            results["engines"].append(result)
        finally:
            terminate(process)
            log.close()

    results["summary"] = [summarize(result) for result in results["engines"]]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results["summary"], indent=2))


if __name__ == "__main__":
    main()
