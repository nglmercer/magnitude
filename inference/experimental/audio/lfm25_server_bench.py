#!/usr/bin/env python3
"""Warm-server LFM2.5-Audio speech-chat reference benchmark.

Uses the custom llama.cpp PR 18641 liquid-audio server because upstream
llama.cpp does not yet ship that runner. This is reference evidence, not native
Magnitude execution.
"""

from __future__ import annotations

import argparse
import base64
import http.client
import json
import subprocess
import sys
import time
import wave
from pathlib import Path

from realtime_lfm3_bench import write_wav


def start_lfm25_server(args: argparse.Namespace) -> subprocess.Popen:
    handle = (args.output_dir / "lfm25-server.log").open("wb")
    command = [
        str(args.server), "-m", str(args.model), "-mm", str(args.mmproj), "-mv", str(args.vocoder),
        "--tts-speaker-file", str(args.tokenizer), "--port", str(args.port), "-t", str(args.threads), "-c", str(args.context),
    ]
    process = subprocess.Popen(command, stdout=handle, stderr=subprocess.STDOUT)
    deadline = time.perf_counter() + 60
    while time.perf_counter() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"LFM2.5 server exited with {process.returncode}")
        try:
            connection = http.client.HTTPConnection("127.0.0.1", args.port, timeout=1)
            connection.request("OPTIONS", "/v1/chat/completions")
            response = connection.getresponse()
            response.read()
            connection.close()
            if response.status < 500:
                return process
        except Exception:
            time.sleep(0.1)
    process.terminate()
    raise TimeoutError("LFM2.5 server did not become ready")


def stop(process: subprocess.Popen) -> None:
    process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=5)


def stream_chat(port: int, input_audio: Path, output_audio: Path, max_tokens: int, timeout: float = 120.0) -> dict:
    wav_b64 = base64.b64encode(input_audio.read_bytes()).decode()
    body = json.dumps({
        "messages": [
            {"role": "system", "content": "Respond with interleaved text and audio."},
            {"role": "user", "content": [{"type": "input_audio", "input_audio": {"data": wav_b64, "format": "wav"}}]},
        ],
        "modalities": ["text", "audio"],
        "max_tokens": max_tokens,
        "stream": True,
        "reset_context": True,
    }).encode()
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    started = time.perf_counter()
    connection.request("POST", "/v1/chat/completions", body=body, headers={"Content-Type": "application/json"})
    response = connection.getresponse()
    if response.status != 200:
        payload = response.read()
        raise RuntimeError(f"chat failed {response.status}: {payload[-1000:]!r}")

    first_text = first_audio = done = None
    text_parts = []
    audio = bytearray()
    output_rate = None
    error = None
    events = 0
    buffer = b""
    while True:
        chunk = response.read(4096)
        if not chunk:
            break
        buffer += chunk
        while b"\n" in buffer:
            line, buffer = buffer.split(b"\n", 1)
            line = line.strip()
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                done = time.perf_counter() - started
                continue
            try:
                item = json.loads(data)
            except json.JSONDecodeError:
                continue
            events += 1
            if "error" in item:
                error = item["error"].get("message", "unknown error")
                done = time.perf_counter() - started
                break
            delta = item.get("choices", [{}])[0].get("delta", {})
            if delta.get("content"):
                if first_text is None:
                    first_text = time.perf_counter() - started
                text_parts.append(delta["content"])
            audio_delta = delta.get("audio")
            if audio_delta and audio_delta.get("data"):
                if first_audio is None:
                    first_audio = time.perf_counter() - started
                output_rate = audio_delta.get("sample_rate") or output_rate
                audio.extend(base64.b64decode(audio_delta["data"]))
            if item.get("choices", [{}])[0].get("finish_reason"):
                done = time.perf_counter() - started
        if error:
            break
    total = time.perf_counter() - started
    connection.close()
    if output_rate and audio:
        write_wav(output_audio, bytes(audio), output_rate)
    output_seconds = len(audio) / 2 / output_rate if output_rate else None
    return {
        "mode": "batch-input streaming-output voice chat",
        "input_seconds": round(wav_duration_seconds(input_audio), 3),
        "first_text_seconds": round(first_text, 3) if first_text is not None else None,
        "first_audio_seconds": round(first_audio, 3) if first_audio is not None else None,
        "done_seconds": round(done or total, 3),
        "output_rate": output_rate,
        "output_audio_bytes": len(audio),
        "output_audio": str(output_audio) if output_rate and audio else None,
        "output_audio_seconds": round(output_seconds, 3) if output_seconds else None,
        "output_realtime_factor": round(output_seconds / (done or total), 3) if output_seconds else None,
        "text": "".join(text_parts),
        "error": error,
        "event_count": events,
    }


def wav_duration_seconds(path: Path) -> float:
    with wave.open(str(path), "rb") as wav:
        return wav.getnframes() / wav.getframerate()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--server", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--mmproj", type=Path, required=True)
    parser.add_argument("--vocoder", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--input-audio", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--context", type=int, default=4096)
    parser.add_argument("--port", type=int, default=18150)
    parser.add_argument("--max-tokens", type=int, default=512)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    process = None
    try:
        started = time.perf_counter()
        process = start_lfm25_server(args)
        startup = time.perf_counter() - started
        result = stream_chat(args.port, args.input_audio, args.output_dir / "lfm25-response.wav", args.max_tokens)
        report = {
            "experiment": "LFM2.5-Audio warm-server voice-chat reference benchmark",
            "runtime": "custom llama.cpp PR 18641 liquid-audio server; not native Magnitude execution",
            "startup_seconds": round(startup, 3),
            "result": result,
        }
    except Exception as error:
        report = {"ok": False, "error": str(error)}
    finally:
        if process is not None:
            stop(process)
    path = args.output_dir / "lfm25-server-benchmark.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"report": str(path), **report}, indent=2))
    return 0 if "error" not in report else 1


if __name__ == "__main__":
    sys.exit(main())
