#!/usr/bin/env python3
"""Inventory the audio-relevant metadata and tensors of a GGUF artifact."""

from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path
from typing import BinaryIO

TYPE_NAMES = {
    0: "F32",
    1: "F16",
    2: "Q4_0",
    3: "Q4_1",
    6: "Q5_0",
    7: "Q5_1",
    8: "Q8_0",
    10: "Q2_K",
    11: "Q3_K_S",
    12: "Q4_K_S",
    13: "Q5_K_S",
    14: "Q5_K_M",
    15: "Q6_K",
    16: "Q8_K",
    24: "BF16",
}


class Reader:
    def __init__(self, file: BinaryIO):
        self.file = file

    def read(self, fmt: str) -> int | float:
        return struct.unpack(fmt, self.file.read(struct.calcsize(fmt)))[0]

    def u32(self) -> int:
        return int(self.read("<I"))

    def u64(self) -> int:
        return int(self.read("<Q"))

    def string(self) -> str:
        return self.file.read(self.u64()).decode("utf-8", "replace")

    def skip_value(self, value_type: int):
        sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
        if value_type == 8:
            self.string()
        elif value_type == 9:
            element_type = self.u32()
            count = self.u64()
            for _ in range(count):
                self.skip_value(element_type)
        elif value_type in sizes:
            self.file.read(sizes[value_type])
        else:
            raise ValueError(f"unknown GGUF metadata type {value_type}")

    def scalar_value(self, value_type: int):
        if value_type == 8:
            return self.string()
        sizes = {0: ("<B", 1), 1: ("<b", 1), 2: ("<H", 2), 3: ("<h", 2), 4: ("<I", 4), 5: ("<i", 4), 6: ("<f", 4), 10: ("<Q", 8), 11: ("<q", 8), 12: ("<d", 8)}
        if value_type == 7:
            return bool(self.read("<B"))
        if value_type in sizes:
            return self.read(sizes[value_type][0])
        if value_type == 9:
            element_type = self.u32()
            count = self.u64()
            values = [self.scalar_value(element_type) for _ in range(count)]
            return values if len(values) <= 12 else {"count": len(values), "first": values[:4]}
        raise ValueError(f"unknown GGUF metadata type {value_type}")


def inspect(path: Path) -> dict:
    with path.open("rb") as file:
        reader = Reader(file)
        magic = file.read(4)
        if magic != b"GGUF":
            raise ValueError(f"{path} is not a GGUF file")
        version = reader.u32()
        tensor_count = reader.u64()
        metadata_count = reader.u64()
        metadata = {}
        for _ in range(metadata_count):
            key = reader.string()
            value_type = reader.u32()
            metadata[key] = reader.scalar_value(value_type)
        tensors = []
        for _ in range(tensor_count):
            name = reader.string()
            dimensions = [reader.u64() for _ in range(reader.u32())]
            type_id = reader.u32()
            offset = reader.u64()
            tensors.append(
                {
                    "name": name,
                    "dimensions": dimensions,
                    "encoding": TYPE_NAMES.get(type_id, f"type-{type_id}"),
                    "offset": offset,
                }
            )
    audio_tensors = [
        tensor
        for tensor in tensors
        if tensor["name"].startswith(("a.", "mm.a.")) or "audio" in tensor["name"] or "codec" in tensor["name"]
    ]
    interesting = {
        key: value
        for key, value in metadata.items()
        if key.startswith(("general.", "clip.audio.", "audio.", "qwen3tts.", "pocket_tts."))
    }
    return {
        "file": str(path),
        "version": version,
        "tensor_count": tensor_count,
        "metadata_count": metadata_count,
        "metadata": interesting,
        "audio_tensor_count": len(audio_tensors),
        "audio_tensors": audio_tensors,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("gguf", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = inspect(args.gguf)
    text = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.write_text(text)
    print(text, end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
