#!/usr/bin/env python3
"""Bench: VOICEVOX TTS -> WAV, faster-whisper STT back to text.

Run inside the WSL workspace venv with VOICEVOX ENGINE on :50021.
"""
import io
import json
import sys
import time
import urllib.parse
import urllib.request
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import realtime_server as rs

SENTENCES = [
    "こんにちは、ミューズだよ。今日はいい天気だね。",
    "ただいま。今日は新幹線で東京に行ってきたよ。",
    "明日の予定を教えて。あと、昨日のキャンプの写真も見たいな。",
]


def main():
    print("voicevox version:", rs.voicevox_version(),
          "speaker:", rs.VOICEVOX_SPEAKER)
    with urllib.request.urlopen(f"{rs.VOICEVOX_URL}/speakers",
                                timeout=5) as r:
        speakers = json.loads(r.read())
    for sp in speakers[:6]:
        print(" speaker:", sp["name"],
              [(s["name"], s["id"]) for s in sp["styles"][:3]])
    print(f"total speakers: {len(speakers)}")

    for text in SENTENCES:
        t0 = time.time()
        pcm = rs.tts_pcm16_24k(text)
        t_tts = time.time() - t0
        dur = len(pcm) / 2 / rs.SAMPLE_RATE
        t0 = time.time()
        heard = rs.transcribe(pcm)
        t_stt = time.time() - t0
        print(f"\nTTS {t_tts:.2f}s -> {dur:.1f}s audio | STT {t_stt:.2f}s")
        print("  in :", text)
        print("  out:", heard)


if __name__ == "__main__":
    main()
