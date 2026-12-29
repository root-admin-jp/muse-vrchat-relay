#!/usr/bin/env python3
"""Round-trip self test for realtime_server.py (run in WSL venv).

Simulates the connect app: sends TTS-generated Japanese speech as
input_audio_buffer.append, answers via the agent queue like Muse would,
and measures time to transcription / first audio delta / response.done.
Also checks the not-connected immediate reply after /session/end.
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
import realtime_server as rs
import websockets

AGENT = f"http://127.0.0.1:{rs.AGENT_PORT}"
KEY = (rs.HERE / ".agent_api_key").read_text().strip()
REPLY = "おかえり。東京おつかれさま。今日はゆっくり休んでね。"
USER_TEXT = "ただいま。今日は新幹線で東京に行ってきたよ。"


def agent_req(method, path, body=None):
    req = urllib.request.Request(
        AGENT + path, method=method,
        data=json.dumps(body).encode() if body is not None else None,
        headers={"Authorization": f"Bearer {KEY}",
                 "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())


def agent_loop(stop):
    agent_req("POST", "/session/start", {})
    while not stop.is_set():
        try:
            res = agent_req("GET", "/queue/next?wait=10")
        except Exception as e:
            print("agent poll error", e)
            return
        item = res.get("item")
        if item:
            print(f"[{time.strftime('%H:%M:%S')}] agent got: "
                  f"{item['user_text']}")
            agent_req("POST", "/queue/reply",
                      {"id": item["id"], "content": REPLY})
            print(f"[{time.strftime('%H:%M:%S')}] agent replied")


async def send_speech(ws, pcm):
    """Returns timestamp when actual speech ended (trailing silence start)."""
    silence = b"\x00\x00" * (rs.SAMPLE_RATE // 10)  # 100ms
    step = rs.SAMPLE_RATE // 10 * 2
    speech = [pcm[i:i + step] for i in range(0, len(pcm), step)]
    for c in [silence] * 3 + speech:
        await ws.send(json.dumps({
            "type": "input_audio_buffer.append",
            "audio": base64.b64encode(c).decode()}))
        await asyncio.sleep(0.05)
    t_end = time.time()
    for c in [silence] * 15:  # 1.5s trailing silence -> VAD commit
        await ws.send(json.dumps({
            "type": "input_audio_buffer.append",
            "audio": base64.b64encode(c).decode()}))
        await asyncio.sleep(0.05)
    return t_end


async def collect(ws, holder, label):
    marks = {}
    audio_bytes = 0
    transcript = None
    while True:
        raw = await asyncio.wait_for(ws.recv(), timeout=60)
        ev = json.loads(raw)
        t = ev["type"]
        now = time.time() - holder.get("t_end", time.time())
        if t not in marks:
            marks[t] = now
            print(f"  {label} +{now:5.2f}s {t}")
        if t == "conversation.item.input_audio_transcription.completed":
            transcript = ev["transcript"]
            print(f"  {label} transcript: {transcript}")
        if t == "response.output_audio.delta":
            audio_bytes += len(base64.b64decode(ev["delta"]))
        if t == "response.output_audio_transcript.done":
            print(f"  {label} reply transcript: {ev['transcript']}")
        if t == "response.done":
            print(f"  {label} audio received: "
                  f"{audio_bytes / 2 / rs.SAMPLE_RATE:.1f}s, "
                  f"status={ev['response']['status']}")
            return marks, transcript, audio_bytes


async def main():
    print("health:", agent_req("GET", "/health"))
    stop = threading.Event()
    th = threading.Thread(target=agent_loop, args=(stop,), daemon=True)
    th.start()
    pcm = rs.tts_pcm16_24k(USER_TEXT)
    print(f"user speech TTS: {len(pcm) / 2 / rs.SAMPLE_RATE:.1f}s "
          f"for: {USER_TEXT}")
    async with websockets.connect("ws://127.0.0.1:1234/v1/realtime") as ws:
        ev = json.loads(await ws.recv())
        print("first event:", ev["type"])
        await ws.send(json.dumps({"type": "session.update", "session": {
            "type": "realtime", "model": "muse-relay",
            "instructions": "test", "output_modalities": ["audio"],
            "audio": {"input": {"format": {"type": "audio/pcm",
                                           "rate": 24000},
                                "turn_detection": {
                                    "type": "server_vad", "threshold": 0.5,
                                    "prefix_padding_ms": 300,
                                    "silence_duration_ms": 350,
                                    "create_response": True,
                                    "interrupt_response": True}},
                      "output": {"format": {"type": "audio/pcm",
                                            "rate": 24000},
                                 "voice": "alloy"}}}}))
        ev = json.loads(await ws.recv())
        print("second event:", ev["type"])

        print("== phase 1: agent connected ==")
        holder = {"t_end": time.time() + 2.0}
        task = asyncio.create_task(collect(ws, holder, "p1"))
        holder["t_end"] = await send_speech(ws, pcm)
        await task

        print("== phase 2: session ended (not-connected reply) ==")
        agent_req("POST", "/session/end", {})
        stop.set()
        holder = {"t_end": time.time() + 2.0}
        task = asyncio.create_task(collect(ws, holder, "p2"))
        holder["t_end"] = await send_speech(ws, pcm)
        await task

    agent_req("POST", "/session/start", {})  # leave ready for Muse
    print("health:", agent_req("GET", "/health"))
    print("ROUNDTRIP OK")


if __name__ == "__main__":
    asyncio.run(main())
