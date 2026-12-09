#!/usr/bin/env python3
"""Semantic voice-chat cascade reference benchmark: ASR -> text LLM -> TTS.

This measures a warm persistent-server cascade through llama.cpp. It is a
reference comparison for LFM3-Audio/Omni, not native Magnitude execution.
"""

from __future__ import annotations

import argparse
import http.client
import json
import subprocess
import sys
import time
from pathlib import Path

from server_loop_bench import multipart_audio_post, start_server, stop, synthesize, wait_health, wav_duration


def start_text_server(binary: Path, model: Path, port: int, threads: int, context: int, log: Path, reasoning: str) -> tuple[subprocess.Popen, float]:
    handle = log.open("wb")
    command = [
        str(binary), "-m", str(model), "--port", str(port), "-t", str(threads),
        "-c", str(context), "-np", "1", "--reasoning", reasoning, "--temp", "0",
    ]
    process = subprocess.Popen(command, stdout=handle, stderr=subprocess.STDOUT)
    try:
        startup = wait_health(port, process)
    except Exception:
        process.terminate()
        raise
    return process, startup


def chat_answer(port: int, question: str, timeout: float = 60.0) -> dict:
    body = json.dumps({
        "messages": [
            {"role": "system", "content": "Answer briefly and factually in one or two spoken sentences."},
            {"role": "user", "content": question},
        ],
        "max_tokens": 96,
        "temperature": 0,
        "stream": False,
    }).encode()
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    started = time.perf_counter()
    connection.request("POST", "/v1/chat/completions", body=body, headers={"Content-Type": "application/json"})
    response = connection.getresponse()
    payload = response.read()
    elapsed = time.perf_counter() - started
    connection.close()
    if response.status != 200:
        raise RuntimeError(f"chat failed {response.status}: {payload[-1000:]!r}")
    data = json.loads(payload)
    message = data["choices"][0]["message"]
    return {
        "wall_seconds": elapsed,
        "text": (message.get("content") or "").strip(),
        "usage": data.get("usage"),
        "finish_reason": data["choices"][0].get("finish_reason"),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--llama-server", type=Path, required=True)
    parser.add_argument("--asr-model", type=Path, required=True)
    parser.add_argument("--asr-mmproj", type=Path, required=True)
    parser.add_argument("--llm-model", type=Path, required=True)
    parser.add_argument("--tts-model", type=Path, required=True)
    parser.add_argument("--tts-mmproj", type=Path, required=True)
    parser.add_argument("--input-audio", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--asr-port", type=int, default=18091)
    parser.add_argument("--llm-port", type=int, default=18092)
    parser.add_argument("--tts-port", type=int, default=18093)
    parser.add_argument("--llm-reasoning", choices=["on", "off"], default="off")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    asr = llm = tts = None
    try:
        asr, asr_startup = start_server(args.llama_server, args.asr_model, args.asr_mmproj, args.asr_port, args.threads, 8192, args.output_dir / "asr-server.log", ["--no-cache-prompt"])
        llm, llm_startup = start_text_server(args.llama_server, args.llm_model, args.llm_port, args.threads, 4096, args.output_dir / "llm-server.log", args.llm_reasoning)
        tts, tts_startup = start_server(args.llama_server, args.tts_model, args.tts_mmproj, args.tts_port, args.threads, 2048, args.output_dir / "tts-server.log", [])

        started = time.perf_counter()
        done, asr_seconds = multipart_audio_post(args.asr_port, args.input_audio)
        transcript = done.get("text", "").strip()
        asr_done_at = time.perf_counter() - started
        answer = chat_answer(args.llm_port, transcript)
        llm_done_at = time.perf_counter() - started
        output = args.output_dir / "cascade-response.wav"
        synthesis = synthesize(args.tts_port, answer["text"], output, True)
        total = time.perf_counter() - started
        input_seconds = wav_duration(args.input_audio)
        report = {
            "experiment": "semantic voice-chat cascade reference benchmark",
            "runtime": "llama.cpp persistent-server reference; not native Magnitude execution",
            "llm_reasoning": args.llm_reasoning,
            "startup_seconds": {"asr": round(asr_startup, 3), "llm": round(llm_startup, 3), "tts": round(tts_startup, 3)},
            "input_seconds": round(input_seconds or 0.0, 3),
            "transcript": transcript,
            "answer_text": answer["text"],
            "asr": {"wall_seconds": round(asr_seconds, 3), "done_after_start_seconds": round(asr_done_at, 3), "rtf": round(asr_seconds / input_seconds, 3) if input_seconds else None},
            "llm": {"wall_seconds": round(answer["wall_seconds"], 3), "done_after_start_seconds": round(llm_done_at, 3), "usage": answer["usage"], "finish_reason": answer["finish_reason"]},
            "tts": {
                "wall_seconds": round(synthesis["wall_seconds"], 3),
                "first_byte_seconds": round(synthesis["first_byte_seconds"], 3) if synthesis["first_byte_seconds"] else None,
                "output_seconds": round(synthesis["output_seconds"] or 0.0, 3),
                "realtime_factor": round(synthesis["output_seconds"] / synthesis["wall_seconds"], 3) if synthesis["output_seconds"] else None,
                "output": synthesis["output"],
            },
            "speech_to_speech": {
                "wall_seconds": round(total, 3),
                "after_upload_latency_seconds": round(total, 3),
                "input_transfer": "batch upload, not realtime-paced",
                "input_rtf": round(total / input_seconds, 3) if input_seconds else None,
                "output_realtime_factor": round((synthesis["output_seconds"] or 0.0) / total, 3) if synthesis["output_seconds"] else None,
            },
        }
        path = args.output_dir / "cascade-voice-benchmark.json"
        path.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps({"report": str(path), **report}, indent=2))
        return 0
    finally:
        for process in (tts, llm, asr):
            if process is not None:
                stop(process)


if __name__ == "__main__":
    sys.exit(main())
