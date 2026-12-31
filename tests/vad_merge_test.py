#!/usr/bin/env python3
"""VAD merge / quiet-speech test (run in WSL venv, server running).

Sends TTS speech attenuated to ~8% with a 0.9s pause in the middle;
expects one merged transcription, not two fragments.
"""
import asyncio
import base64
import json
import sys
import threading
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
import realtime_server as rs
import websockets

AGENT = f"http://127.0.0.1:{rs.AGENT_PORT}"
KEY = (rs.HERE / ".agent_api_key").read_text().strip()
TEXT = "マイクテスト。ラグとキャンプの話をしよう。"


def agent_req(method, path, body=None):
    req = urllib.request.Request(
        AGENT + path, method=method,
        data=json.dumps(body).encode() if body is not None else None,
        headers={"Authorization": f"Bearer {KEY}",
                 "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())


def agent_loop(stop, got):
    agent_req("POST", "/session/start", {})
    while not stop.is_set():
        res = agent_req("GET", "/queue/next?wait=10")
        item = res.get("item")
        if item:
            got.append(item["user_text"])
            print("agent got:", item["user_text"])
            agent_req("POST", "/queue/reply",
                      {"id": item["id"], "content": "聞こえたよ。"})


async def main():
    pcm = rs.tts_pcm16_24k(TEXT)
    audio = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) * 0.08
    pcm = audio.astype(np.int16).tobytes()
    half = len(pcm) // 2 // 2 * 2
    silence = b"\x00\x00" * rs.SAMPLE_RATE  # 1s
    stream = silence[:rs.SAMPLE_RATE] + pcm[:half] + \
        b"\x00\x00" * int(rs.SAMPLE_RATE * 0.9) + pcm[half:] + \
        silence * 2
    got, stop = [], threading.Event()
    threading.Thread(target=agent_loop, args=(stop, got),
                     daemon=True).start()
    async with websockets.connect("ws://127.0.0.1:1234/v1/realtime") as ws:
        await ws.recv()
        step = rs.SAMPLE_RATE // 10 * 2
        t0 = time.time()
        for i in range(0, len(stream), step):
            await ws.send(json.dumps({
                "type": "input_audio_buffer.append",
                "audio": base64.b64encode(stream[i:i + step]).decode()}))
            await asyncio.sleep(0.05)
        while True:
            ev = json.loads(await asyncio.wait_for(ws.recv(), timeout=60))
            print(f"+{time.time() - t0:.1f}s", ev["type"],
                  ev.get("transcript", ""))
            if ev["type"] == "response.done":
                break
    stop.set()
    agent_req("POST", "/session/end", {})
    print("utterances:", got)
    assert len(got) == 1, f"expected 1 merged utterance, got {got}"
    print("VAD MERGE TEST OK")


if __name__ == "__main__":
    asyncio.run(main())
