#!/usr/bin/env python3
"""Realtime cancellation probe: cancel one active speech item, then prove its slot is reusable."""

import asyncio
import json
import sys
import time

import websockets


def clean(event: dict, started: float) -> dict:
    result = {"at_seconds": round(time.perf_counter() - started, 6), **event}
    if "data" in result:
        result["data"] = len(result["data"])
    return result


async def main() -> int:
    url = sys.argv[1] if len(sys.argv) > 1 else "ws://127.0.0.1:8099/v1/audio/realtime?model=soprano"
    events = []
    started = time.perf_counter()
    async with websockets.connect(url, max_size=40 * 1024 * 1024) as socket:
        await socket.send(json.dumps({"type": "speak", "text": "This is a deliberately long cancellation probe. " * 30}))
        cancelled = False
        cancel_sent = False
        deadline = time.perf_counter() + 12
        while time.perf_counter() < deadline and not cancelled:
            event = json.loads(await asyncio.wait_for(socket.recv(), timeout=deadline - time.perf_counter()))
            events.append(clean(event, started))
            if event.get("type") == "speech_started" and not cancel_sent:
                cancel_sent = True
                await socket.send(json.dumps({"type": "cancel", "item": event["item"]}))
            if event.get("type") == "work_cancelled":
                cancelled = True
        if not cancelled:
            print(json.dumps({"ok": False, "reason": "cancel was not acknowledged", "events": events}, indent=2))
            return 1
        await socket.send(json.dumps({"type": "speak", "text": "Cancellation probe complete."}))
        completed = False
        deadline = time.perf_counter() + 12
        while time.perf_counter() < deadline and not completed:
            event = json.loads(await asyncio.wait_for(socket.recv(), timeout=deadline - time.perf_counter()))
            events.append(clean(event, started))
            completed = event.get("type") == "speech_completed"
    print(json.dumps({"ok": completed, "events": events}, indent=2))
    return 0 if completed else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
