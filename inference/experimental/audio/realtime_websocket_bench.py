#!/usr/bin/env python3
"""Chunked realtime ASR -> TTS cascade evidence for the experimental WebSocket endpoint."""

import argparse
import asyncio
import base64
import io
import json
import re
import time
import wave
import urllib.request
from pathlib import Path

import websockets
import aiohttp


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


def chat_answer(url: str, question: str, system_prompt: str) -> dict:
    body = json.dumps({
        "model": "qwen3text",
        "messages": [
            {"role": "system", "content": system_prompt},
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


def combine_wav_parts(parts: list[bytes]) -> bytes:
    if not parts:
        return b""
    params = None
    pcm_parts = []
    for data in parts:
        with wave.open(io.BytesIO(data), "rb") as source:
            current = (source.getnchannels(), source.getsampwidth(), source.getframerate())
            if params is None:
                params = current
            elif current != params:
                raise ValueError("cannot combine WAV parts with different audio parameters")
            pcm_parts.append(source.readframes(source.getnframes()))
    out = io.BytesIO()
    channels, width, rate = params
    with wave.open(out, "wb") as target:
        target.setnchannels(channels)
        target.setsampwidth(width)
        target.setframerate(rate)
        for pcm in pcm_parts:
            target.writeframes(pcm)
    return out.getvalue()


def pop_sentence(buffer: str, final: bool = False) -> tuple[str | None, str]:
    match = re.search(r"[.!?](?:\s+|$)", buffer)
    if match:
        end = match.end()
        sentence = buffer[:end].strip()
        return (sentence or None), buffer[end:]
    if final and buffer.strip():
        return buffer.strip(), ""
    return None, buffer


async def stream_answer_and_speak(
    llm_url: str,
    tts_url: str,
    question: str,
    system_prompt: str,
    events: list[dict],
    started: float,
) -> dict:
    """Stream LLM tokens and overlap sentence-level TTS jobs on one realtime socket."""
    audio_parts: dict[int, bytearray] = {}
    terminal: dict[int, dict] = {}
    first_audio_at = None
    active = 0
    submitted = 0
    sentence_events = []
    condition = asyncio.Condition()

    async with websockets.connect(tts_url, max_size=40 * 1024 * 1024) as socket:
        async def reader() -> None:
            nonlocal first_audio_at, active
            while True:
                event = json.loads(await socket.recv())
                timed_event = clean_event(event, started)
                events.append(timed_event)
                kind = event.get("type")
                if kind == "speech_audio":
                    if first_audio_at is None:
                        first_audio_at = time.perf_counter() - started
                    audio_parts.setdefault(int(event["item"]), bytearray()).extend(base64.b64decode(event["data"]))
                elif kind in ("speech_completed", "speech_error"):
                    terminal[int(event["item"])] = timed_event
                    async with condition:
                        active = max(0, active - 1)
                        condition.notify_all()

        reader_task = asyncio.create_task(reader())

        async def send_sentence(text: str) -> None:
            nonlocal active, submitted
            async with condition:
                await condition.wait_for(lambda: active < 4)
                active += 1
            submitted += 1
            await socket.send(json.dumps({"type": "speak", "text": text}))
            record = {
                "at_seconds": round(time.perf_counter() - started, 6),
                "type": "tts_sentence_submitted",
                "sentence": submitted,
                "text": text,
            }
            sentence_events.append(record)
            events.append(record)

        body = {
            "model": "qwen3text",
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": question + " /no_think"},
            ],
            "max_tokens": 128,
            "temperature": 0,
            "stream": True,
        }
        answer = ""
        buffer = ""
        llm_started = time.perf_counter()
        first_llm_token_at = None
        async with aiohttp.ClientSession() as http:
            async with http.post(llm_url, json=body) as response:
                if response.status != 200:
                    raise RuntimeError(f"streaming LLM failed {response.status}: {await response.text()}")
                async for raw_line in response.content:
                    line = raw_line.decode("utf-8", "replace").strip()
                    if not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == "[DONE]":
                        break
                    chunk = json.loads(payload)
                    delta = chunk.get("choices", [{}])[0].get("delta", {})
                    token = delta.get("content")
                    if not token:
                        continue
                    if first_llm_token_at is None:
                        first_llm_token_at = time.perf_counter() - started
                        events.append({
                            "at_seconds": round(first_llm_token_at, 6),
                            "type": "llm_first_token",
                        })
                    answer += token
                    buffer += token
                    while True:
                        sentence, buffer = pop_sentence(buffer)
                        if sentence is None:
                            break
                        await send_sentence(sentence)
        while True:
            sentence, buffer = pop_sentence(buffer, final=True)
            if sentence is None:
                break
            await send_sentence(sentence)
        llm_done = time.perf_counter()
        if submitted:
            async with condition:
                await condition.wait_for(lambda: len(terminal) >= submitted)
        done = time.perf_counter()
        reader_task.cancel()
        try:
            await reader_task
        except (asyncio.CancelledError, websockets.exceptions.ConnectionClosed):
            pass

    errors = [event for event in terminal.values() if event.get("type") == "speech_error"]
    if errors:
        raise RuntimeError(f"TTS sentence errors: {errors}")
    ordered_parts = [bytes(audio_parts[item]) for item in sorted(audio_parts)]
    submitted_at = [event["at_seconds"] for event in sentence_events]
    completed_at = [event["at_seconds"] for event in terminal.values() if "at_seconds" in event]
    tts_seconds = max(completed_at) - min(submitted_at) if submitted_at and completed_at else 0.0
    first_submitted_at = min(submitted_at) if submitted_at else None
    return {
        "tts_seconds": tts_seconds,
        "first_audio_after_submission_seconds": (
            first_audio_at - first_submitted_at
            if first_audio_at is not None and first_submitted_at is not None
            else None
        ),
        "answer": answer.strip(),
        "audio": combine_wav_parts(ordered_parts),
        "sentences": sentence_events,
        "sentence_count": submitted,
        "terminal_events": [terminal[item] for item in sorted(terminal)],
        "llm_seconds": llm_done - llm_started,
        "llm_first_token_at_seconds": first_llm_token_at,
        "pipeline_seconds": done - llm_started,
        "first_audio_at_seconds": first_audio_at,
        "audio_parts": len(ordered_parts),
    }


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
    streaming = None
    tts_elapsed = 0.0
    wav = b""
    if args.stream_cascade:
        if args.llm_url and args.tts_url and transcript:
            streaming = await stream_answer_and_speak(
                args.llm_url,
                args.tts_url,
                transcript,
                args.system_prompt,
                events,
                started,
            )
            spoken_text = streaming["answer"]
            answer = {
                "text": spoken_text,
                "wall_seconds": streaming["llm_seconds"],
                "usage": None,
                "finish_reason": "streamed",
            }
            wav = streaming["audio"]
            args.output.write_bytes(wav)
    else:
        if args.llm_url and transcript:
            answer = chat_answer(args.llm_url, transcript, args.system_prompt)
            spoken_text = answer["text"]
        if args.tts_url and spoken_text:
            speech_started = time.perf_counter()
            wav = await speak(args.tts_url, spoken_text, events, started)
            tts_elapsed = time.perf_counter() - speech_started
            args.output.write_bytes(wav)
    done = time.perf_counter()
    streaming_summary = None
    if streaming is not None:
        streaming_summary = {key: value for key, value in streaming.items() if key != "audio"}
    if streaming is not None:
        tts_elapsed = streaming["tts_seconds"]
    asr_at = asr_done - started
    first_audio_at = None
    if streaming is not None:
        first_audio_at = streaming["first_audio_at_seconds"]
    else:
        first_audio_at = next((event["at_seconds"] for event in events if event.get("type") == "speech_audio"), None)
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
        "tts_seconds": tts_elapsed,
        "post_asr_seconds": done - asr_done,
        "first_audio_at_seconds": first_audio_at,
        "first_audio_after_asr_seconds": first_audio_at - asr_at if first_audio_at is not None else None,
        "streaming_cascade": streaming_summary,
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
    parser.add_argument("--stream-cascade", action="store_true", help="stream LLM tokens and overlap sentence-level TTS jobs")
    parser.add_argument("--system-prompt", default="Answer briefly and factually in one spoken sentence.")
    args = parser.parse_args()
    result = asyncio.run(run(args))
    args.report.write_text(json.dumps(result, indent=2))
    print(json.dumps({key: value for key, value in result.items() if key != "events"}, indent=2))


if __name__ == "__main__":
    main()
