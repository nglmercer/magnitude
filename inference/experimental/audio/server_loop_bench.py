#!/usr/bin/env python3
"""Persistent-server speech-in/speech-out benchmark.

This measures warm-model latency through llama.cpp's HTTP server using the same
sub-1B GGUF artifacts as the CLI harness. It is reference-runtime evidence for
Magnitude's experimental audio branch, not a claim that this path is native
Magnitude execution yet.
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import subprocess
import sys
import time
import uuid
import wave
from pathlib import Path
from urllib.request import urlopen


def wait_health(port: int, process: subprocess.Popen, timeout: float = 60.0) -> float:
    started = time.perf_counter()
    while time.perf_counter() - started < timeout:
        if process.poll() is not None:
            raise RuntimeError(f"server on port {port} exited with {process.returncode}")
        try:
            with urlopen(f"http://127.0.0.1:{port}/health", timeout=1.0) as response:
                if response.status == 200:
                    return time.perf_counter() - started
        except Exception:
            time.sleep(0.1)
    raise TimeoutError(f"server on port {port} did not become healthy")


def start_server(binary: Path, model: Path, mmproj: Path, port: int, threads: int, context: int, log: Path, extra: list[str]) -> tuple[subprocess.Popen, float]:
    handle = log.open("wb")
    command = [
        str(binary),
        "-m",
        str(model),
        "-mm",
        str(mmproj),
        "--port",
        str(port),
        "-t",
        str(threads),
        "-c",
        str(context),
        "-np",
        "1",
        *extra,
    ]
    process = subprocess.Popen(command, stdout=handle, stderr=subprocess.STDOUT)
    try:
        startup = wait_health(port, process)
    except Exception:
        process.terminate()
        raise
    return process, startup


def stop(process: subprocess.Popen) -> None:
    process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=5)


def multipart_audio_post(port: int, path: Path, timeout: float = 60.0) -> tuple[dict, float]:
    boundary = uuid.uuid4().hex
    filename = os.path.basename(path)
    audio = path.read_bytes()
    parts = []
    parts.append(f"--{boundary}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nx\r\n".encode())
    parts.append(
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{filename}\"\r\nContent-Type: audio/wav\r\n\r\n".encode()
        + audio
        + b"\r\n"
    )
    parts.append(f"--{boundary}--\r\n".encode())
    body = b"".join(parts)
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    started = time.perf_counter()
    connection.request(
        "POST",
        "/v1/audio/transcriptions",
        body=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    response = connection.getresponse()
    payload = response.read()
    elapsed = time.perf_counter() - started
    connection.close()
    if response.status != 200:
        raise RuntimeError(f"transcription failed {response.status}: {payload[-1000:]!r}")
    events = []
    for line in payload.decode("utf-8", "replace").splitlines():
        line = line.strip()
        if line.startswith("data:"):
            line = line[5:].strip()
        if not line or line == "[DONE]":
            continue
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    if not events:
        events = [json.loads(payload)]
    done = next((event for event in reversed(events) if event.get("type") == "transcript.text.done"), events[-1])
    return done, elapsed


def synthesize(port: int, text: str, output: Path, stream: bool, timeout: float = 60.0) -> dict:
    body = json.dumps({"input": text, "response_format": "wav", "stream": stream}).encode()
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    started = time.perf_counter()
    connection.request("POST", "/tts", body=body, headers={"Content-Type": "application/json"})
    response = connection.getresponse()
    first_byte = None
    chunks = []
    while True:
        chunk = response.read(16384)
        if not chunk:
            break
        if first_byte is None:
            first_byte = time.perf_counter() - started
        chunks.append(chunk)
    total = time.perf_counter() - started
    status = response.status
    connection.close()
    data = b"".join(chunks)
    if status != 200:
        raise RuntimeError(f"tts failed {status}: {data[-1000:]!r}")
    output.write_bytes(data)
    duration = wav_duration(output)
    return {
        "wall_seconds": total,
        "first_byte_seconds": first_byte,
        "bytes": len(data),
        "output": str(output),
        "output_seconds": duration,
    }


def wav_duration(path: Path) -> float | None:
    try:
        with wave.open(str(path), "rb") as wav:
            return wav.getnframes() / wav.getframerate()
    except Exception:
        completed = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
            text=True,
            capture_output=True,
        )
        try:
            return float(completed.stdout.strip())
        except ValueError:
            return None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--llama-server", type=Path, required=True)
    parser.add_argument("--asr-model", type=Path, required=True)
    parser.add_argument("--asr-mmproj", type=Path, required=True)
    parser.add_argument("--tts-model", type=Path, required=True)
    parser.add_argument("--tts-mmproj", type=Path, required=True)
    parser.add_argument("--input-audio", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--asr-port", type=int, default=18081)
    parser.add_argument("--tts-port", type=int, default=18082)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--stream-tts", action="store_true")
    parser.add_argument("--allow-prompt-cache", action="store_true")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    asr_extra = [] if args.allow_prompt_cache else ["--no-cache-prompt"]
    asr = None
    tts = None
    try:
        asr, asr_startup = start_server(
            args.llama_server,
            args.asr_model,
            args.asr_mmproj,
            args.asr_port,
            args.threads,
            8192,
            args.output_dir / "asr-server.log",
            asr_extra,
        )
        tts, tts_startup = start_server(
            args.llama_server,
            args.tts_model,
            args.tts_mmproj,
            args.tts_port,
            args.threads,
            512,
            args.output_dir / "tts-server.log",
            [],
        )
        report = {
            "experiment": "persistent-server sub-1b speech-in/speech-out reference pipeline",
            "runtime": "llama.cpp server reference; Magnitude native audio execution is experimental",
            "startup_seconds": {"asr": round(asr_startup, 3), "tts": round(tts_startup, 3)},
            "prompt_cache": args.allow_prompt_cache,
            "stream_tts": args.stream_tts,
            "runs": [],
        }
        for index in range(args.runs):
            done, asr_seconds = multipart_audio_post(args.asr_port, args.input_audio)
            transcript = done.get("text", "").strip()
            if not transcript:
                raise RuntimeError(f"empty transcript: {done}")
            output = args.output_dir / f"server-loop-{index + 1}.wav"
            synthesis = synthesize(args.tts_port, transcript, output, args.stream_tts)
            input_seconds = wav_duration(args.input_audio)
            total = asr_seconds + synthesis["wall_seconds"]
            report["runs"].append(
                {
                    "index": index + 1,
                    "transcript": transcript,
                    "asr": {
                        "wall_seconds": round(asr_seconds, 3),
                        "input_seconds": round(input_seconds or 0.0, 3),
                        "rtf": round(asr_seconds / input_seconds, 3) if input_seconds else None,
                        "usage": done.get("usage"),
                    },
                    "tts": {
                        "wall_seconds": round(synthesis["wall_seconds"], 3),
                        "first_byte_seconds": round(synthesis["first_byte_seconds"], 3) if synthesis["first_byte_seconds"] else None,
                        "output_seconds": round(synthesis["output_seconds"] or 0.0, 3),
                        "rtf": round(synthesis["wall_seconds"] / synthesis["output_seconds"], 3) if synthesis["output_seconds"] else None,
                        "realtime_factor": round(synthesis["output_seconds"] / synthesis["wall_seconds"], 3) if synthesis["output_seconds"] else None,
                        "output": synthesis["output"],
                    },
                    "speech_to_speech": {
                        "wall_seconds": round(total, 3),
                        "input_seconds": round(input_seconds or 0.0, 3),
                        "output_seconds": round(synthesis["output_seconds"] or 0.0, 3),
                        "input_rtf": round(total / input_seconds, 3) if input_seconds else None,
                        "output_realtime_factor": round(synthesis["output_seconds"] / total, 3) if synthesis["output_seconds"] else None,
                    },
                }
            )
        path = args.output_dir / "server-loop-benchmark.json"
        path.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps({"report": str(path), "runs": report["runs"], "startup_seconds": report["startup_seconds"]}, indent=2))
        return 0
    finally:
        if tts is not None:
            stop(tts)
        if asr is not None:
            stop(asr)


if __name__ == "__main__":
    sys.exit(main())
