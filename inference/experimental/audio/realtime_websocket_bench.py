#!/usr/bin/env python3
"""Chunked realtime ASR -> TTS cascade evidence for the experimental WebSocket endpoint."""

import argparse
import asyncio
import base64
import io
import json
import time
import wave
import urllib.request
from pathlib import Path

import websockets


def wav_chunks(path: Path, chunk_ms: int) -> tuple[list[bytes], dict]:
    with wave.open(str(path), "rb") as source:
        params = source.getparams()
        rate = source.getframerate()
        width = source.getsampwidth()
        channels = source.getnchannels()
        frames = source.readframes(source.getnframes())
    frame_bytes = width * channels
    frames_per_chunk = max(1, rate * chunk_ms // 1000)
    chunks = []
    for start in range(0, len(frames) // frame_bytes, frames_per_chunk):
        end = min(len(frames) // frame_bytes, start + frames_per_chunk)
        payload = frames[start * frame_bytes:end * frame_bytes]
        out = io.BytesIO()
        with wave.open(out, "wb") as target:
            target.setnchannels(channels)
            target.setsampwidth(width)
            target.setframerate(rate)
            target.writeframes(payload)
        chunks.append(out.getvalue())
    return chunks, {
        "sample_rate": rate,
        "channels": channels,
        "sample_width": width,
        "seconds": (len(frames) // frame_bytes) / rate,
        "chunk_count": len(chunks),
    }


def wav_bytes_seconds(data: bytes) -> float:
    if not data:
        return 0.0
    with wave.open(io.BytesIO(data), "rb") as wav:
        return wav.getnframes() / wav.getframerate()


def clean_event(event: dict, started: float) -> dict:
    now = time.perf_counter() - started
    result = {"at_seconds": round(now, 6)}
    for key, value in event.items():
        result[key] = len(value) if key == "data" else value
    return result


def chat_answer(url: str, question: str) -> dict:
    body = json.dumps({
        "model": "qwen3text",
        "messages": [
            {"role": "system", "content": "Answer briefly and factually in one spoken sentence."},
            {"role": "user", "content": question + " /no_think"},
        ],
        "max_tokens": 96,
        "temperature": 0,
        "stream": False,
    }).encode()
    started = time.perf_counter()
    request = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=60) as response:
        payload = json.loads(response.read())
    message = payload["choices"][0]["message"]
    return {
        "text": (message.get("content") or "").strip(),
        "wall_seconds": time.perf_counter() - started,
        "usage": payload.get("usage"),
        "finish_reason": payload["choices"][0].get("finish_reason"),
    }


async def transcribe(
    url: str,
    chunks: list[bytes],
    events: list[dict],
    started: float,
    pace_input: bool,
) -> tuple[list[str], list[float]]:
    transcripts: dict[int, str] = {}
    sent_at: list[float] = []
    errors = []
    async with websockets.connect(url, max_size=40 * 1024 * 1024) as socket:
        async def send_all() -> None:
            for chunk in chunks:
                if pace_input:
                    await asyncio.sleep(wav_bytes_seconds(chunk))
                await socket.send(json.dumps({
                    "type": "audio_chunk",
                    "format": "wav",
                    "data": base64.b64encode(chunk).decode(),
                }))
                sent_at.append(time.perf_counter() - started)

        sender = asyncio.create_task(send_all())
        terminal = 0
        while terminal < len(chunks):
            event = json.loads(await socket.recv())
            events.append(clean_event(event, started))
            kind = event.get("type")
            if kind == "transcription_completed":
                transcripts[int(event["chunk"])] = event.get("text", "")
                terminal += 1
            elif kind == "transcription_error":
                errors.append(event)
                terminal += 1
        await sender
    if errors:
        raise RuntimeError(f"ASR chunk errors: {errors}")
    return [transcripts[index] for index in sorted(transcripts)], sent_at


async def speak(url: str, text: str, events: list[dict], started: float) -> bytes:
    audio = bytearray()
    async with websockets.connect(url, max_size=40 * 1024 * 1024) as socket:
        await socket.send(json.dumps({"type": "speak", "text": text}))
        while True:
            event = json.loads(await socket.recv())
            events.append(clean_event(event, started))
            kind = event.get("type")
            if kind == "speech_audio":
                audio.extend(base64.b64decode(event["data"]))
            elif kind == "speech_completed":
                return bytes(audio)
            elif kind == "speech_error":
                raise RuntimeError(f"TTS error: {event}")


async def run(args: argparse.Namespace) -> dict:
    started = time.perf_counter()
    chunks, input_info = wav_chunks(args.input, args.chunk_ms)
    events = []
    asr_started = time.perf_counter()
    pieces, chunks_sent_at = await transcribe(args.asr_url, chunks, events, started, args.pace_input)
    asr_done = time.perf_counter()
    transcript = " ".join(piece.strip() for piece in pieces if piece.strip())
    answer = None
    spoken_text = transcript
    if args.llm_url and transcript:
        answer = chat_answer(args.llm_url, transcript)
        spoken_text = answer["text"]
    speech_started = time.perf_counter()
    wav = b""
    if args.tts_url and spoken_text:
        wav = await speak(args.tts_url, spoken_text, events, started)
        args.output.write_bytes(wav)
    done = time.perf_counter()
    return {
        "runtime": args.runtime_label,
        "input": str(args.input),
        "input_audio": input_info,
        "chunk_ms": args.chunk_ms,
        "pace_input": args.pace_input,
        "chunks_sent_at_seconds": chunks_sent_at,
        "transcript_chunks": pieces,
        "transcript": transcript,
        "answer": answer,
        "spoken_text": spoken_text,
        "speech_output": str(args.output) if wav else None,
        "speech_wav_bytes": len(wav),
        "speech_seconds": wav_bytes_seconds(wav),
        "asr_seconds": asr_done - asr_started,
        "tts_seconds": done - speech_started if wav else 0,
        "total_seconds": done - started,
        "events": events,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--asr-url", default="ws://127.0.0.1:8098/v1/audio/realtime?model=qwen3asr")
    parser.add_argument("--tts-url", default="ws://127.0.0.1:8099/v1/audio/realtime?model=soprano")
    parser.add_argument("--llm-url", default="http://127.0.0.1:8097/v1/chat/completions")
    parser.add_argument("--input", type=Path, default=Path(__file__).parent / "evidence/question-input.wav")
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "evidence/realtime-cascade.wav")
    parser.add_argument("--report", type=Path, default=Path(__file__).parent / "evidence/realtime-cascade-report.json")
    parser.add_argument("--chunk-ms", type=int, default=1600)
    parser.add_argument("--runtime-label", default="magnitude-engine local server, build unspecified")
    parser.add_argument("--pace-input", action="store_true", help="send each chunk only after its own audio duration has elapsed")
    args = parser.parse_args()
    result = asyncio.run(run(args))
    args.report.write_text(json.dumps(result, indent=2))
    print(json.dumps({key: value for key, value in result.items() if key != "events"}, indent=2))


if __name__ == "__main__":
    main()
