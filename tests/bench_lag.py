#!/usr/bin/env python3
"""Lag bench: VAD silence split test + STT model/option comparison.

Run inside the WSL workspace venv with VOICEVOX ENGINE on :50021.
Synthetic speech only (VOICEVOX TTS), no recorded audio.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import realtime_server as rs

SENTENCES = [
    "マイクテスト、マイクテスト。聞こえてる？",
    "こんにちは、ミューズだよ。今日はいい天気だね。",
    "ただいま。今日は新幹線で東京に行ってきたよ。",
    "このラグをなるべく短くしたいんだけど、どうしたらいいかな。",
    "明日の予定を教えて。あと、昨日のキャンプの写真も見たいな。",
]


def vad_segments(pcm, silence_ms):
    """Replicate server energy VAD; return number of committed segments."""
    frame = rs.FRAME_BYTES
    in_speech = False
    silence = 0
    speech_ms = 0
    segments = 0
    for i in range(0, len(pcm) - frame + 1, frame):
        loud = rs.rms_pcm16(pcm[i:i + frame]) > rs.VAD_RMS_THRESHOLD
        if not in_speech:
            if loud:
                in_speech, silence, speech_ms = True, 0, rs.FRAME_MS
        else:
            speech_ms += rs.FRAME_MS
            silence = 0 if loud else silence + rs.FRAME_MS
            if silence >= silence_ms:
                if speech_ms - silence >= rs.MIN_SPEECH_MS:
                    segments += 1
                in_speech = False
    if in_speech and speech_ms - silence >= rs.MIN_SPEECH_MS:
        segments += 1
    return segments


def silence_pcm(ms):
    return b"\x00\x00" * (rs.SAMPLE_RATE * ms // 1000)


def vad_test():
    print("== VAD split test (clause + inserted pause + clause) ==")
    a = rs.tts_pcm16_24k("今日は天気がいいから")
    b = rs.tts_pcm16_24k("キャンプに行きたいな")
    for pause in (200, 300, 400, 500, 600, 700):
        pcm = a + silence_pcm(pause) + b + silence_pcm(1500)
        row = {ms: vad_segments(pcm, ms) for ms in (350, 450, 500, 600, 800)}
        print(f" pause {pause}ms -> segments {row}")
    print("== VAD on natural TTS sentences (trailing 1.5s silence) ==")
    for text in SENTENCES:
        pcm = rs.tts_pcm16_24k(text) + silence_pcm(1500)
        row = {ms: vad_segments(pcm, ms) for ms in (350, 450, 500, 600, 800)}
        print(f" {text} -> {row}")


def stt_with(model_name, threads, extra, pcms):
    from faster_whisper import WhisperModel
    import numpy as np
    t0 = time.time()
    model = WhisperModel(model_name, device="cpu", compute_type="int8",
                         cpu_threads=threads,
                         download_root=str(rs.HERE / "models"))
    load = time.time() - t0
    total = 0.0
    outs = []
    for pcm in pcms:
        audio = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
        n = (len(audio) // 3) * 3
        audio = audio[:n].reshape(-1, 3)
        audio = np.concatenate([audio[:, 0:1],
                                (audio[:, 1:2] + audio[:, 2:3]) / 2], axis=1)
        audio = audio.reshape(-1).copy()
        t0 = time.time()
        segments, _ = model.transcribe(
            audio, language="ja", beam_size=1, vad_filter=False,
            condition_on_previous_text=False, **extra)
        outs.append("".join(s.text for s in segments).strip())
        total += time.time() - t0
    print(f"\n{model_name} threads={threads} {extra} load={load:.1f}s "
          f"STT total={total:.2f}s avg={total / len(pcms):.2f}s")
    for text, out in zip(SENTENCES, outs):
        print(f"  in : {text}\n  out: {out}")
    del model


def main():
    vad_test()
    pcms = [rs.tts_pcm16_24k(t) for t in SENTENCES]
    for pcm, text in zip(pcms, SENTENCES):
        print(f"audio {len(pcm) / 2 / rs.SAMPLE_RATE:.1f}s: {text}")
    print("== STT comparison ==")
    stt_with("small", 4, {}, pcms)
    stt_with("small", 4, {"without_timestamps": True}, pcms)
    stt_with("base", 4, {}, pcms)
    stt_with("base", 4, {"without_timestamps": True}, pcms)


if __name__ == "__main__":
    main()
