#!/usr/bin/env python3
"""Experimental host-CPU Soprano TTS implementation from GGUF artifacts.

This is deliberately self-contained: it implements the qwen3 backbone forward
pass, the Soprano tokenizer profile, the Vocos decoder and inverse STFT with
NumPy so the sub-1B TTS path can be validated before engine integration.
"""

from __future__ import annotations

import argparse
import math
import re
import struct
import time
import wave
from pathlib import Path

import numpy as np
from gguf import GGUFReader

try:
    from scipy.special import erf as vectorized_erf
except ImportError:
    vectorized_erf = None

Q8_BLOCK = 32
Q8_ROW_BLOCK_BYTES = 34


def q8_rows(raw: np.ndarray, width: int) -> np.ndarray:
    rows, row_bytes = raw.shape
    blocks = width // Q8_BLOCK
    expected = blocks * Q8_ROW_BLOCK_BYTES
    if row_bytes != expected:
        raise ValueError(f"q8 row width {row_bytes}, expected {expected}")
    packed = raw.reshape(rows, blocks, Q8_ROW_BLOCK_BYTES)
    scales = packed[:, :, :2].copy().view(np.float16).astype(np.float32).reshape(raw.shape[0], width // Q8_BLOCK, 1)
    values = packed[:, :, 2:].copy().view(np.int8).astype(np.float32)
    return (values * scales).reshape(rows, width)


def tensor_array(tensor) -> np.ndarray:
    width = int(tensor.shape[0])
    if str(tensor.tensor_type).endswith("Q8_0"):
        return q8_rows(tensor.data, width)
    return np.asarray(tensor.data, dtype=np.float32)


def tensors(path: str) -> dict[str, np.ndarray]:
    reader = GGUFReader(path)
    return {tensor.name: tensor_array(tensor) for tensor in reader.tensors}


def string_array(reader: GGUFReader, key: str) -> list[str]:
    field = reader.fields[key]
    return [bytes(field.parts[i].tolist()).decode("utf-8", errors="replace") for i in field.data]


def scalar(reader: GGUFReader, key: str):
    field = reader.fields[key]
    value = field.parts[field.data[0]].tolist()
    return value[0] if isinstance(value, list) and len(value) == 1 else value


def rmsnorm(x: np.ndarray, weight: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    return x * (1.0 / math.sqrt(float(np.mean(x.astype(np.float64) * x.astype(np.float64))) + eps)) * weight


def layernorm(x: np.ndarray, weight: np.ndarray, bias: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    variance = x.var(axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(variance + eps) * weight + bias


def rotate_half(x: np.ndarray, position: int, base: float = 10000.0) -> np.ndarray:
    half = x.shape[-1] // 2
    exponent = np.arange(half, dtype=np.float32) / half
    frequencies = base ** (-exponent)
    angles = position * frequencies
    cos = np.cos(angles)
    sin = np.sin(angles)
    first = x[..., :half]
    second = x[..., half:]
    return np.concatenate([first * cos - second * sin, second * cos + first * sin], axis=-1)


def pre_tokenize_soprano(text: str) -> list[str]:
    normalized = re.sub(r"\s+", " ", text).lower()
    pieces: list[str] = []
    index = 0
    while index < len(normalized):
        char = normalized[index]
        if char.isdigit():
            pieces.append(char)
            index += 1
        elif char.isspace():
            end = index + 1
            while end < len(normalized) and normalized[end].isspace():
                end += 1
            pieces.append(normalized[index:end])
            index = end
        elif char.isalpha() or char == "_":
            end = index + 1
            while end < len(normalized) and (normalized[end].isalpha() or normalized[end] == "_"):
                end += 1
            pieces.append(normalized[index:end])
            index = end
        else:
            end = index + 1
            while end < len(normalized) and not (
                normalized[end].isspace()
                or normalized[end].isalpha()
                or normalized[end].isdigit()
                or normalized[end] == "_"
            ):
                end += 1
            pieces.append(normalized[index:end])
            index = end
    return pieces


class SopranoTokenizer:
    def __init__(self, reader: GGUFReader):
        self.tokens = string_array(reader, "tokenizer.ggml.tokens")
        self.ids = {piece: index for index, piece in enumerate(self.tokens)}
        self.merges = []
        for merge in string_array(reader, "tokenizer.ggml.merges"):
            split = merge.find(" ", 1)
            self.merges.append((merge[:split], merge[split + 1 :]))
        self.ranks = {pair: index for index, pair in enumerate(self.merges)}
        self.unk = self.ids["[UNK]"]
        self.stop = self.ids["[STOP]"]
        self.text = self.ids["[TEXT]"]
        self.start = self.ids["[START]"]

    def encode_piece(self, piece: str) -> list[int]:
        if piece in self.ids:
            return [self.ids[piece]]
        parts = list(piece)
        while len(parts) > 1:
            best = None
            best_rank = None
            for index in range(len(parts) - 1):
                pair = (parts[index], parts[index + 1])
                rank = self.ranks.get(pair)
                if rank is not None and (best_rank is None or rank < best_rank):
                    best = index
                    best_rank = rank
            if best is None:
                break
            parts[best : best + 2] = [parts[best] + parts[best + 1]]
        return [self.ids.get(part, self.unk) for part in parts]

    def encode_text(self, text: str) -> list[int]:
        ids: list[int] = []
        for piece in pre_tokenize_soprano(text):
            ids.extend(self.encode_piece(piece))
        return ids

    def prompt(self, text: str) -> list[int]:
        return [self.stop, self.text, *self.encode_text(text), self.start]


class Qwen3Backbone:
    def __init__(self, model_path: str):
        reader = GGUFReader(model_path)
        self.w = tensors(model_path)
        self.layers = int(scalar(reader, "qwen3.block_count"))
        self.width = int(scalar(reader, "qwen3.embedding_length"))
        self.heads = int(scalar(reader, "qwen3.attention.head_count"))
        self.kv_heads = int(scalar(reader, "qwen3.attention.head_count_kv"))
        self.head_width = int(scalar(reader, "qwen3.attention.key_length"))
        self.epsilon = float(scalar(reader, "qwen3.attention.layer_norm_rms_epsilon"))
        self.rope_base = float(scalar(reader, "qwen3.rope.freq_base"))
        self.embedding = self.w["token_embd.weight"]
        self.output = self.w["output.weight"]
        self.output_norm = self.w["output_norm.weight"]
        self.cache = [
            {
                "k": np.zeros((0, self.kv_heads, self.head_width), dtype=np.float32),
                "v": np.zeros((0, self.kv_heads, self.head_width), dtype=np.float32),
            }
            for _ in range(self.layers)
        ]
        self.position = 0

    def reset(self) -> None:
        for layer in self.cache:
            layer["k"] = layer["k"][:0]
            layer["v"] = layer["v"][:0]
        self.position = 0

    def step(self, token: int) -> tuple[np.ndarray, np.ndarray]:
        pos = self.position
        x = self.embedding[token].astype(np.float32).copy()
        group = self.heads // self.kv_heads
        scale = 1.0 / math.sqrt(self.head_width)
        for index in range(self.layers):
            prefix = f"blk.{index}."
            h = rmsnorm(x, self.w[prefix + "attn_norm.weight"], self.epsilon)
            q = self.w[prefix + "attn_q.weight"] @ h
            k = self.w[prefix + "attn_k.weight"] @ h
            v = self.w[prefix + "attn_v.weight"] @ h
            q = q.reshape(self.heads, self.head_width)
            k = k.reshape(self.kv_heads, self.head_width)
            v = v.reshape(self.kv_heads, self.head_width)
            qn = self.w[prefix + "attn_q_norm.weight"]
            kn = self.w[prefix + "attn_k_norm.weight"]
            q = np.stack([rmsnorm(row, qn, self.epsilon) for row in q])
            k = np.stack([rmsnorm(row, kn, self.epsilon) for row in k])
            q = np.stack([rotate_half(row, pos, self.rope_base) for row in q])
            k = np.stack([rotate_half(row, pos, self.rope_base) for row in k])
            cache = self.cache[index]
            cache["k"] = np.concatenate([cache["k"], k[None]], axis=0)
            cache["v"] = np.concatenate([cache["v"], v[None]], axis=0)
            keys = cache["k"]
            values = cache["v"]
            attended = []
            for head in range(self.heads):
                kv_head = head // group
                scores = keys[:, kv_head, :] @ q[head] * scale
                scores -= scores.max()
                weights = np.exp(scores)
                weights /= weights.sum()
                attended.append(weights @ values[:, kv_head, :])
            x = x + self.w[prefix + "attn_output.weight"] @ np.concatenate(attended)
            h = rmsnorm(x, self.w[prefix + "ffn_norm.weight"], self.epsilon)
            gate = self.w[prefix + "ffn_gate.weight"] @ h
            up = self.w[prefix + "ffn_up.weight"] @ h
            silu = gate / (1.0 + np.exp(-gate))
            x = x + self.w[prefix + "ffn_down.weight"] @ (silu * up)
        self.position += 1
        hidden = rmsnorm(x, self.output_norm, self.epsilon)
        logits = self.output @ hidden
        return logits.astype(np.float32), hidden.astype(np.float32)

    def prefill(self, tokens: list[int]) -> tuple[np.ndarray, np.ndarray]:
        logits = hidden = None
        for token in tokens:
            logits, hidden = self.step(token)
        assert logits is not None and hidden is not None
        return logits, hidden


class VocosDecoder:
    def __init__(self, projector_path: str):
        self.w = tensors(projector_path)
        self.blocks = int(sum(1 for name in self.w if name.startswith("a.gen.wav.up.blk.") and name.endswith(".gamma")))

    @staticmethod
    def upsample(features: np.ndarray, factor: int = 4) -> np.ndarray:
        frames, width = features.shape
        out = np.zeros((factor * (frames - 1) + 1, width), dtype=np.float32)
        for frame in range(frames - 1):
            for part in range(factor):
                alpha = part / factor
                out[factor * frame + part] = (1.0 - alpha) * features[frame] + alpha * features[frame + 1]
        out[-1] = features[-1]
        return out

    @staticmethod
    def depthwise_conv3(x: np.ndarray, weight: np.ndarray, bias: np.ndarray) -> np.ndarray:
        # x: [time, channels], GGUF numpy weight: [channels, 1, 3]
        padded = np.pad(x, ((1, 1), (0, 0)), mode="constant")
        out = np.empty_like(x)
        for offset in range(3):
            out += padded[offset : offset + x.shape[0]] * weight[:, 0, offset]
        return out + bias

    @staticmethod
    def gelu_erf(x: np.ndarray) -> np.ndarray:
        if vectorized_erf is not None:
            return (0.5 * x * (1.0 + vectorized_erf(x / math.sqrt(2.0)))).astype(np.float32)
        flat = x.reshape(-1)
        return np.asarray(
            [0.5 * value * (1.0 + math.erf(float(value) / math.sqrt(2.0))) for value in flat],
            dtype=np.float32,
        ).reshape(x.shape)

    def spectrum(self, features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        cur = self.upsample(features.astype(np.float32), 4)
        cur = cur @ self.w["a.gen.wav.input.weight"].T + self.w["a.gen.wav.input.bias"]
        cur = layernorm(cur, self.w["a.gen.wav.norm.weight"], self.w["a.gen.wav.norm.bias"])
        for index in range(self.blocks):
            prefix = f"a.gen.wav.up.blk.{index}."
            residual = cur
            cur = self.depthwise_conv3(cur, self.w[prefix + "dwconv.weight"], self.w[prefix + "dwconv.bias"])
            cur = layernorm(cur, self.w[prefix + "norm.weight"], self.w[prefix + "norm.bias"])
            cur = cur @ self.w[prefix + "pw1.weight"].T + self.w[prefix + "pw1.bias"]
            cur = self.gelu_erf(cur)
            cur = cur @ self.w[prefix + "pw2.weight"].T + self.w[prefix + "pw2.bias"]
            cur = residual + cur * self.w[prefix + "gamma"]
        cur = layernorm(cur, self.w["a.gen.wav.output_norm.weight"], self.w["a.gen.wav.output_norm.bias"])
        cur = cur @ self.w["a.gen.wav.output.weight"].T + self.w["a.gen.wav.output.bias"]
        bins = cur.shape[1] // 2
        magnitude = np.clip(np.exp(cur[:, :bins]), 0.0, 100.0)
        phase = cur[:, bins:]
        return magnitude * np.cos(phase), magnitude * np.sin(phase)


def istft_overlap_add(real: np.ndarray, imag: np.ndarray, n_fft: int = 2048, hop: int = 512) -> np.ndarray:
    z = real.T + 1j * imag.T
    frames = z.shape[1]
    window = np.hanning(n_fft + 1)[:-1].astype(np.float32)
    total = (frames - 1) * hop + n_fft
    pcm = np.zeros(total, dtype=np.float32)
    envelope = np.zeros(total, dtype=np.float32)
    for frame in range(frames):
        inverse = np.fft.irfft(z[:, frame], n=n_fft).astype(np.float32) * window
        start = frame * hop
        pcm[start : start + n_fft] += inverse
        envelope[start : start + n_fft] += window * window
    nonzero = envelope > 1e-8
    pcm[nonzero] /= envelope[nonzero]
    pcm = pcm[n_fft // 2 : total - n_fft // 2]
    return pcm[: (frames - 1) * hop]


def write_wav(path: Path, pcm: np.ndarray, rate: int = 32000) -> None:
    clipped = np.clip(pcm, -1.0, 1.0)
    data = (clipped * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(rate)
        output.writeframes(data.tobytes())


def synthesize(model_path: str, projector_path: str, text: str, output: Path, max_frames: int, features_output: Path | None = None) -> dict:
    started = time.perf_counter()
    reader = GGUFReader(model_path)
    tokenizer = SopranoTokenizer(reader)
    prompt = tokenizer.prompt(text)
    backbone = Qwen3Backbone(model_path)
    loaded = time.perf_counter()
    logits, hidden = backbone.prefill(prompt)
    prompt_done = time.perf_counter()
    features: list[np.ndarray] = []
    generated: list[int] = []
    for _ in range(max_frames):
        token = int(np.argmax(logits))
        if token == tokenizer.stop:
            break
        features.append(hidden.copy())
        generated.append(token)
        logits, hidden = backbone.step(token)
    generation_done = time.perf_counter()
    if len(features) < 2:
        raise RuntimeError(f"Soprano generated only {len(features)} frames")
    feats = np.stack(features)
    if features_output is not None:
        feats.astype(np.float32).tofile(features_output)
    vocoder_started = time.perf_counter()
    decoder = VocosDecoder(projector_path)
    real, imag = decoder.spectrum(feats)
    pcm = istft_overlap_add(real, imag)
    write_wav(output, pcm)
    done = time.perf_counter()
    peak = float(np.max(np.abs(pcm))) if pcm.size else 0.0
    rms = float(np.sqrt(np.mean(pcm * pcm))) if pcm.size else 0.0
    return {
        "text": text,
        "prompt_tokens": len(prompt),
        "frames": len(features),
        "generated_prefix": generated[:24],
        "output": str(output),
        "sample_rate": 32000,
        "samples": int(pcm.size),
        "seconds": float(pcm.size / 32000),
        "peak": peak,
        "rms": rms,
        "load_seconds": loaded - started,
        "prompt_seconds": prompt_done - loaded,
        "generation_seconds": generation_done - prompt_done,
        "vocoder_seconds": done - vocoder_started,
        "total_seconds": done - started,
        "audio_time_ratio": float((pcm.size / 32000) / (done - started)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="/tmp/soprano-models/Soprano-1.1-80M-Q8_0.gguf")
    parser.add_argument("--projector", default="/tmp/soprano-models/mmproj-Soprano-1.1-80M-F16.gguf")
    parser.add_argument("--text", default="Hello world.")
    parser.add_argument("--output", type=Path, default=Path("/tmp/soprano-magnitude.wav"))
    parser.add_argument("--max-frames", type=int, default=300)
    parser.add_argument("--features-output", type=Path)
    args = parser.parse_args()
    result = synthesize(args.model, args.projector, args.text, args.output, args.max_frames, args.features_output)
    for key, value in result.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
