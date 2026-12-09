#!/usr/bin/env python3
"""Chunked ASR latency probe for non-streaming audio encoders.

Qwen3-ASR's qwen3a projector is not an incremental/streaming audio encoder in
llama.cpp. This probe therefore measures the practical chunked fallback: split
an utterance into fixed-duration WAV files and transcribe each complete chunk
through the persistent reference server. It is evidence about what is possible
before native incremental conditioning exists, not a streaming-ASR claim.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from server_loop_bench import multipart_audio_post, start_server, stop, wav_duration


def split_audio(input_audio: Path, output_dir: Path, seconds: float) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    for old in output_dir.glob("chunk-*.wav"):
        old.unlink()
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-i",
            str(input_audio),
            "-ac",
            "1",
            "-ar",
            "16000",
            "-f",
            "segment",
            "-segment_time",
            str(seconds),
            str(output_dir / "chunk-%03d.wav"),
        ],
        check=True,
    )
    return sorted(output_dir.glob("chunk-*.wav"))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--llama-server", type=Path, required=True)
    parser.add_argument("--asr-model", type=Path, required=True)
    parser.add_argument("--asr-mmproj", type=Path, required=True)
    parser.add_argument("--input-audio", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--chunk-seconds", type=float, default=1.0)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--port", type=int, default=18083)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    chunks = split_audio(args.input_audio, args.output_dir / "chunks", args.chunk_seconds)
    process = None
    try:
        process, startup = start_server(
            args.llama_server,
            args.asr_model,
            args.asr_mmproj,
            args.port,
            args.threads,
            8192,
            args.output_dir / "asr-server.log",
            ["--no-cache-prompt"],
        )
        started = time.perf_counter()
        rows = []
        for index, chunk in enumerate(chunks, 1):
            done, elapsed = multipart_audio_post(args.port, chunk)
            duration = wav_duration(chunk) or 0.0
            rows.append(
                {
                    "index": index,
                    "chunk": str(chunk),
                    "input_seconds": round(duration, 3),
                    "wall_seconds": round(elapsed, 3),
                    "rtf": round(elapsed / duration, 3) if duration else None,
                    "transcript": done.get("text", "").strip(),
                    "usage": done.get("usage"),
                }
            )
        total = time.perf_counter() - started
        input_seconds = wav_duration(args.input_audio) or 0.0
        report = {
            "experiment": "chunked fallback for non-streaming qwen3a ASR",
            "runtime": "llama.cpp server reference; chunking is not incremental streaming ASR",
            "startup_seconds": round(startup, 3),
            "chunk_seconds": args.chunk_seconds,
            "chunks": rows,
            "combined_transcript": " ".join(row["transcript"] for row in rows if row["transcript"]),
            "total_seconds": round(total, 3),
            "input_seconds": round(input_seconds, 3),
            "input_rtf": round(total / input_seconds, 3) if input_seconds else None,
        }
        path = args.output_dir / "chunked-asr-benchmark.json"
        path.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps({"report": str(path), **{key: report[key] for key in ("chunks", "combined_transcript", "total_seconds", "input_rtf")}}, indent=2))
        return 0
    finally:
        if process is not None:
            stop(process)


if __name__ == "__main__":
    sys.exit(main())
