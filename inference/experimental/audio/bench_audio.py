#!/usr/bin/env python3
"""Experimental sub-1B audio-in/audio-out benchmark harness.

This harness is intentionally explicit about what it measures: llama.cpp is
used as the reference runtime for the same GGUF artifacts while Magnitude's
native audio execution is brought up. It produces machine-readable evidence
for the experimental branch instead of claiming native support prematurely.
"""

from __future__ import annotations

import argparse
import json
import re
import resource
import subprocess
import sys
import time
import wave
from pathlib import Path


def run(command: list[str]) -> dict:
    started = time.perf_counter()
    before = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    completed = subprocess.run(command, text=True, capture_output=True)
    elapsed = time.perf_counter() - started
    after = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    output = completed.stdout + completed.stderr
    return {
        "command": command,
        "returncode": completed.returncode,
        "wall_seconds": elapsed,
        "maxrss_kib_upper_bound": max(before, after),
        "output": output,
    }


def ffprobe_duration(path: Path) -> float | None:
    completed = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(path),
        ],
        text=True,
        capture_output=True,
    )
    if completed.returncode != 0:
        return None
    try:
        return float(completed.stdout.strip())
    except ValueError:
        return None


def wav_duration(path: Path) -> float | None:
    try:
        with wave.open(str(path), "rb") as wav:
            return wav.getnframes() / wav.getframerate()
    except (wave.Error, FileNotFoundError, ZeroDivisionError):
        return ffprobe_duration(path)


def audio_duration(path: Path) -> float | None:
    return wav_duration(path) if path.suffix.lower() == ".wav" else ffprobe_duration(path)


def transcribe(args: argparse.Namespace, audio: Path) -> dict:
    result = run(
        [
            str(args.llama_mtmd_cli),
            "-m",
            str(args.asr_model),
            "--mmproj",
            str(args.asr_mmproj),
            "--audio",
            str(audio),
            "-p",
            args.asr_prompt,
            "-ngl",
            "0",
            "-t",
            str(args.threads),
            "--no-warmup",
        ]
    )
    encoder_ms = [float(item) for item in re.findall(r"mtmd batch encoding done in ([0-9.]+) ms", result["output"])]
    match = re.search(r"<asr_text>(.*?)(?:</asr_text>|\n\n|\Z)", result["output"], re.DOTALL)
    transcript = match.group(1).strip() if match else ""
    result.update(
        input_seconds=audio_duration(audio),
        encoder_seconds=sum(encoder_ms) / 1000.0 if encoder_ms else None,
        transcript=transcript,
    )
    return result


def synthesize(args: argparse.Namespace, text: str, output: Path, speaker: Path | None) -> dict:
    command = [
        str(args.llama_tts),
        "-m",
        str(args.tts_model),
        "-mm",
        str(args.tts_mmproj),
        "-p",
        text,
        "--tts-lang",
        args.tts_lang,
        "-o",
        str(output),
        "-ngl",
        "0",
        "-t",
        str(args.threads),
    ]
    if args.tts_frames > 0:
        command.extend(["-n", str(args.tts_frames)])
    if speaker is not None:
        command.extend(["--tts-speaker-file", str(speaker)])
        if args.speaker_text:
            command.extend(["--tts-speaker-text", args.speaker_text])
    result = run(command)
    result.update(output=str(output), output_seconds=audio_duration(output), text=text)
    return result


def summarize_run(kind: str, result: dict) -> dict:
    summary = {
        "ok": result["returncode"] == 0,
        "wall_seconds": round(result["wall_seconds"], 3),
        "maxrss_kib_upper_bound": result["maxrss_kib_upper_bound"],
    }
    if result.get("input_seconds"):
        summary["input_seconds"] = round(result["input_seconds"], 3)
        summary["end_to_end_rtf"] = round(result["wall_seconds"] / result["input_seconds"], 3)
    if result.get("encoder_seconds") is not None:
        summary["encoder_seconds"] = round(result["encoder_seconds"], 3)
        if result.get("input_seconds"):
            summary["encoder_rtf"] = round(result["encoder_seconds"] / result["input_seconds"], 3)
    if result.get("output_seconds"):
        summary["output_seconds"] = round(result["output_seconds"], 3)
        summary["generation_rtf"] = round(result["wall_seconds"] / result["output_seconds"], 3)
        summary["realtime_factor"] = round(result["output_seconds"] / result["wall_seconds"], 3)
    if result.get("transcript"):
        summary["transcript"] = result["transcript"]
    if result.get("output"):
        summary["output"] = result["output"]
    if result["returncode"] != 0:
        summary["stderr_tail"] = result["output"][-2000:]
    return {"kind": kind, **summary}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--llama-mtmd-cli", type=Path, required=True)
    parser.add_argument("--llama-tts", type=Path, required=True)
    parser.add_argument("--asr-model", type=Path, required=True)
    parser.add_argument("--asr-mmproj", type=Path, required=True)
    parser.add_argument("--tts-model", type=Path, required=True)
    parser.add_argument("--tts-mmproj", type=Path, required=True)
    parser.add_argument("--input-audio", type=Path, required=True)
    parser.add_argument("--speaker-audio", type=Path)
    parser.add_argument("--speaker-text", default="")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--asr-prompt", default="Transcribe the audio.")
    parser.add_argument("--tts-lang", default="en")
    parser.add_argument("--tts-frames", type=int, default=256)
    parser.add_argument("--tts-text", default="")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "experiment": "sub-1b gguf asr/tts reference pipeline",
        "runtime": "llama.cpp reference; Magnitude native audio execution is experimental",
        "threads": args.threads,
        "asr_model": str(args.asr_model),
        "tts_model": str(args.tts_model),
        "runs": [],
    }

    for index in range(args.runs):
        asr = transcribe(args, args.input_audio)
        text = args.tts_text or asr.get("transcript") or "The transcription produced no text."
        wav = args.output_dir / f"loop-{index + 1}.wav"
        tts = synthesize(args, text, wav, args.speaker_audio)
        loop_wall = asr["wall_seconds"] + tts["wall_seconds"]
        report["runs"].append(
            {
                "index": index + 1,
                "asr": summarize_run("asr", asr),
                "tts": summarize_run("tts", tts),
                "speech_to_speech": {
                    "ok": asr["returncode"] == 0 and tts["returncode"] == 0,
                    "wall_seconds": round(loop_wall, 3),
                    "input_seconds": round(asr.get("input_seconds") or 0.0, 3),
                    "output_seconds": round(tts.get("output_seconds") or 0.0, 3),
                    "output": str(wav),
                },
            }
        )

    report_path = args.output_dir / "audio-benchmark.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"report": str(report_path), "runs": report["runs"]}, indent=2))
    return 0 if all(run["speech_to_speech"]["ok"] for run in report["runs"]) else 1


if __name__ == "__main__":
    sys.exit(main())
