#!/usr/bin/env python3
"""Realtime LFM3-Audio transcription and voice-conversation benchmark.

Measures llama.cpp's `/v1/realtime` WebSocket API with streamed PCM16 input.
This is reference-runtime evidence for modern streaming audio models; it is not
native Magnitude execution.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import sys
import time
import wave
from pathlib import Path

import websockets

from server_loop_bench import start_server, stop


def read_pcm16_mono(path: Path) -> tuple[bytes, int]:
    with wave.open(str(path), "rb") as wav:
        if wav.getnchannels() != 1 or wav.getsampwidth() != 2:
            raise ValueError("realtime benchmark takes mono PCM16 WAV input")
        return wav.readframes(wav.getnframes()), wav.getframerate()


def event(type_: str, **fields) -> str:
    return json.dumps({"type": type_, **fields})


async def stream_transcription(port: int, input_audio: Path, chunk_ms: int, paced: bool) -> dict:
    pcm, rate = read_pcm16_mono(input_audio)
    chunk_bytes = max(2, rate * 2 * chunk_ms // 1000)
    started = time.perf_counter()
    events = []
    transcript = ""
    first_delta = None
    completed = None
    error = None
    uri = f"ws://127.0.0.1:{port}/v1/realtime?intent=transcription"
    async with websockets.connect(uri, max_size=None, open_timeout=20) as ws:
        created = json.loads(await ws.recv())
        events.append(created)
        await ws.send(event("session.update", session={"audio": {"input": {"format": {"type": "audio/pcm", "rate": rate}}}}))
        updated = json.loads(await ws.recv())
        events.append(updated)

        async def sender():
            for offset in range(0, len(pcm), chunk_bytes):
                chunk = pcm[offset : offset + chunk_bytes]
                await ws.send(event("input_audio_buffer.append", audio=base64.b64encode(chunk).decode()))
                if paced:
                    await asyncio.sleep(len(chunk) / 2 / rate)
            await ws.send(event("input_audio_buffer.commit", final=True))

        async def receiver():
            nonlocal transcript, first_delta, completed, error
            while True:
                try:
                    raw = await ws.recv()
                except websockets.exceptions.ConnectionClosed:
                    return
                at = time.perf_counter() - started
                item = json.loads(raw)
                item["received_at"] = round(at, 6)
                events.append(item)
                if item["type"] == "error":
                    error = item.get("error", {}).get("message", "unknown realtime error")
                    return
                if item["type"] == "conversation.item.input_audio_transcription.delta" and first_delta is None:
                    first_delta = at
                if item["type"] == "conversation.item.input_audio_transcription.completed":
                    transcript = item.get("transcript", transcript)
                    completed = at

        input_seconds = len(pcm) / 2 / rate
        try:
            await asyncio.wait_for(asyncio.gather(sender(), receiver()), timeout=max(30.0, input_seconds + 20.0))
        except asyncio.TimeoutError:
            error = error or f"timeout after {max(30.0, input_seconds + 20.0):.1f} s"
    input_seconds = len(pcm) / 2 / rate
    return {
        "mode": "transcription",
        "paced_input": paced,
        "chunk_ms": chunk_ms,
        "input_seconds": round(input_seconds, 3),
        "first_delta_seconds": round(first_delta, 3) if first_delta is not None else None,
        "completed_seconds": round(completed, 3) if completed is not None else None,
        "completion_rtf": round(completed / input_seconds, 3) if completed else None,
        "post_input_latency_seconds": round(completed - input_seconds, 3) if completed else None,
        "transcript": transcript,
        "error": error,
        "event_count": len(events),
        "events_tail": events[-12:],
    }


async def stream_conversation(port: int, input_audio: Path, chunk_ms: int, paced: bool, max_output_tokens: int, output_audio: Path) -> dict:
    pcm, rate = read_pcm16_mono(input_audio)
    chunk_bytes = max(2, rate * 2 * chunk_ms // 1000)
    started = time.perf_counter()
    events = []
    first_text = None
    first_audio = None
    done = None
    response_created_at = None
    audio = bytearray()
    text_parts = []
    output_rate = None
    error = None
    uri = f"ws://127.0.0.1:{port}/v1/realtime"
    async with websockets.connect(uri, max_size=None, open_timeout=20) as ws:
        created = json.loads(await ws.recv())
        events.append(created)
        output_rate = created.get("session", {}).get("audio", {}).get("output", {}).get("format", {}).get("rate")
        await ws.send(event(
            "session.update",
            session={
                "instructions": "Respond with interleaved text and audio.",
                "output_modalities": ["text", "audio"],
                "max_output_tokens": max_output_tokens,
                "audio": {"input": {"format": {"type": "audio/pcm", "rate": rate}}},
            },
        ))
        events.append(json.loads(await ws.recv()))

        async def sender():
            nonlocal response_created_at
            for offset in range(0, len(pcm), chunk_bytes):
                chunk = pcm[offset : offset + chunk_bytes]
                await ws.send(event("input_audio_buffer.append", audio=base64.b64encode(chunk).decode()))
                if paced:
                    await asyncio.sleep(len(chunk) / 2 / rate)
            response_created_at = time.perf_counter() - started
            await ws.send(event("response.create"))

        async def receiver():
            nonlocal first_text, first_audio, done, error
            while True:
                try:
                    raw = await ws.recv()
                except websockets.exceptions.ConnectionClosed:
                    return
                at = time.perf_counter() - started
                item = json.loads(raw)
                item["received_at"] = round(at, 6)
                events.append(item)
                if item["type"] == "error":
                    error = item.get("error", {}).get("message", "unknown realtime error")
                    return
                if item["type"] == "response.output_text.delta":
                    if first_text is None:
                        first_text = at
                    text_parts.append(item.get("delta", ""))
                elif item["type"] == "response.output_audio.delta":
                    if first_audio is None:
                        first_audio = at
                    audio.extend(base64.b64decode(item.get("delta", "")))
                elif item["type"] == "response.done":
                    done = at
                    return

        input_seconds = len(pcm) / 2 / rate
        try:
            await asyncio.wait_for(asyncio.gather(sender(), receiver()), timeout=max(45.0, input_seconds + 35.0))
        except asyncio.TimeoutError:
            error = error or f"timeout after {max(45.0, input_seconds + 35.0):.1f} s"
    output_seconds = len(audio) / 2 / output_rate if output_rate else None
    generation_seconds = done - response_created_at if done is not None and response_created_at is not None else None
    if output_rate and audio:
        write_wav(output_audio, bytes(audio), output_rate)
    return {
        "mode": "conversation",
        "paced_input": paced,
        "chunk_ms": chunk_ms,
        "input_seconds": round(input_seconds, 3),
        "response_create_seconds": round(response_created_at, 3) if response_created_at is not None else None,
        "first_text_seconds": round(first_text, 3) if first_text is not None else None,
        "first_audio_seconds": round(first_audio, 3) if first_audio is not None else None,
        "first_audio_after_response_seconds": round(first_audio - response_created_at, 3) if first_audio is not None and response_created_at is not None else None,
        "done_seconds": round(done, 3) if done is not None else None,
        "generation_seconds": round(generation_seconds, 3) if generation_seconds is not None else None,
        "output_rate": output_rate,
        "output_audio_bytes": len(audio),
        "output_audio": str(output_audio) if output_rate and audio else None,
        "output_audio_seconds": round(output_seconds, 3) if output_seconds else None,
        "output_realtime_factor": round(output_seconds / generation_seconds, 3) if output_seconds and generation_seconds else None,
        "text": "".join(text_parts),
        "error": error,
        "event_count": len(events),
        "events_tail": events[-12:],
    }


def write_wav(path: Path, pcm: bytes, rate: int) -> None:
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(pcm)


async def run(args: argparse.Namespace) -> dict:
    process = None
    try:
        process, startup = start_server(
            args.llama_server,
            args.model,
            args.mmproj,
            args.port,
            args.threads,
            args.context,
            args.output_dir / "lfm3-realtime-server.log",
            ["--reasoning", "off", "--temp", "0"],
        )
        result = {
            "experiment": "LFM3-Audio realtime streaming reference benchmark",
            "runtime": "llama.cpp server reference; not native Magnitude execution",
            "startup_seconds": round(startup, 3),
            "model": str(args.model),
            "mmproj": str(args.mmproj),
        }
        if not args.skip_transcription:
            result["transcription_paced"] = await stream_transcription(args.port, args.input_audio, args.chunk_ms, True)
        result["conversation_paced"] = await stream_conversation(args.port, args.input_audio, args.chunk_ms, True, args.max_output_tokens, args.output_dir / "lfm3-conversation-output.wav")
        return result
    finally:
        if process is not None:
            stop(process)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--llama-server", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--mmproj", type=Path, required=True)
    parser.add_argument("--input-audio", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--context", type=int, default=8192)
    parser.add_argument("--port", type=int, default=18084)
    parser.add_argument("--chunk-ms", type=int, default=100)
    parser.add_argument("--max-output-tokens", type=int, default=128)
    parser.add_argument("--skip-transcription", action="store_true")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    try:
        result = asyncio.run(run(args))
    except Exception as error:
        result = {"ok": False, "error": str(error)}
    path = args.output_dir / "lfm3-realtime-benchmark.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"report": str(path), **result}, indent=2))
    return 0 if not result.get("error") else 1


if __name__ == "__main__":
    sys.exit(main())
