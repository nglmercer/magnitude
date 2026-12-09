#!/usr/bin/env python3
"""Qwen3-ASR host-side log-mel preparation reference.

Implements the same Whisper-style feature extraction documented in llama.cpp's
`mtmd_audio_preprocessor_qwen3a`: 16 kHz mono input, 400-sample FFT, 160-sample
hop, reflection padding, 128 Slaney mel bins, log10 compression, `(max-8)/4`
normalization, and 800-frame inference windows.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import wave
from pathlib import Path

import numpy as np


def read_pcm16_mono_wav(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wav:
        if wav.getnchannels() != 1:
            raise ValueError("experimental preprocessor takes mono WAV input")
        if wav.getsampwidth() != 2:
            raise ValueError("experimental preprocessor takes PCM16 WAV input")
        rate = wav.getframerate()
        frames = wav.readframes(wav.getnframes())
    return np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0, rate


def mel_filterbank(n_mel: int, n_fft: int, sample_rate: int) -> np.ndarray:
    min_log_hz = 1000.0
    lin_slope = 3.0 / 200.0
    min_log_mel = min_log_hz * lin_slope
    log_step = np.log(6.4) / 27.0

    def hz_to_mel(freq):
        return np.where(freq < min_log_hz, freq * lin_slope, min_log_mel + np.log(freq / min_log_hz) / log_step)

    def mel_to_hz(mel):
        return np.where(mel < min_log_mel, mel / lin_slope, min_log_hz * np.exp((mel - min_log_mel) * log_step))

    low = hz_to_mel(0.0)
    high = hz_to_mel(sample_rate / 2.0)
    points = mel_to_hz(low + (high - low) * np.arange(n_mel + 2, dtype=np.float64) / (n_mel + 1))
    frequencies = np.arange(n_fft // 2 + 1, dtype=np.float64) * sample_rate / n_fft
    filters = np.zeros((n_mel, n_fft // 2 + 1), dtype=np.float32)
    for mel in range(n_mel):
        left, center, right = points[mel : mel + 3]
        rising = (frequencies - left) / max(center - left, 1e-30)
        falling = (right - frequencies) / max(right - center, 1e-30)
        weight = np.maximum(0.0, np.minimum(rising, falling))
        filters[mel] = weight * (2.0 / max(right - left, 1e-30))
    return filters


def qwen3a_log_mel(samples: np.ndarray, sample_rate: int = 16_000) -> tuple[np.ndarray, int]:
    if sample_rate != 16_000:
        raise ValueError("resample input to 16000 Hz before this experimental preprocessor")
    n_fft = 400
    hop = 160
    n_mel = 128
    pad = n_fft // 2

    padded = np.pad(samples, pad, mode="reflect")
    window = np.hanning(n_fft + 1)[:-1].astype(np.float32)
    frame_count = 1 + (len(padded) - n_fft) // hop
    frames = np.lib.stride_tricks.as_strided(
        padded,
        shape=(frame_count, n_fft),
        strides=(padded.strides[0] * hop, padded.strides[0]),
    )
    power = np.abs(np.fft.rfft(frames * window, axis=1)) ** 2
    mel = power @ mel_filterbank(n_mel, n_fft, sample_rate).T
    log_mel = np.log10(np.maximum(mel, 1e-10))

    effective = max(1, min(frame_count - 1, len(samples) // hop))
    kept = log_mel[:effective]
    maximum = kept.max() - 8.0
    normalized = (np.maximum(kept, maximum) + 4.0) / 4.0
    return normalized.T.astype(np.float32), effective


def windows(mel: np.ndarray, size: int = 800) -> list[np.ndarray]:
    return [mel[:, start : start + size] for start in range(0, mel.shape[1], size)]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("wav", type=Path)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    samples, rate = read_pcm16_mono_wav(args.wav)
    started = time.perf_counter()
    mel, effective = qwen3a_log_mel(samples, rate)
    elapsed = time.perf_counter() - started
    result = {
        "input": str(args.wav),
        "sample_rate": rate,
        "samples": len(samples),
        "seconds": len(samples) / rate,
        "frames": effective,
        "mel_shape": list(mel.shape),
        "windows": [list(window.shape) for window in windows(mel)],
        "preprocess_seconds": elapsed,
        "preprocess_rtf": elapsed / (len(samples) / rate),
        "min": float(mel.min()),
        "max": float(mel.max()),
        "mean": float(mel.mean()),
    }
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(json.dumps(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
