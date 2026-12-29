#!/usr/bin/env python3
"""Muse VRChat relay, Realtime edition.

The Ohanashi Aite connect app speaks OpenAI-Realtime-compatible audio
WebSocket (PCM16 24kHz in/out, server VAD). This server impersonates a
local Realtime AI server:

  user voice --WS--> energy VAD --> faster-whisper (STT, CPU)
             --> queue --> the Muse in chat composes the reply herself
             --> VOICEVOX ENGINE (TTS, CPU) --> PCM16 24kHz --WS--> app

No model API is called. The only "brain" is Muse via the agent queue:

  GET  http://127.0.0.1:8788/queue/next?wait=50   (agent key)
  POST http://127.0.0.1:8788/queue/reply {id, content} (agent key)
  POST http://127.0.0.1:8788/session/start|end    (agent key)
  GET  http://127.0.0.1:8788/health

Session start/end is Muse-side (the relay cannot start Muse): polling
/queue/next doubles as heartbeat and auto-starts a session; 30 minutes
without user speech auto-ends it. If Muse is not connected, the user
immediately hears a not-connected message instead of silence.

Audio payloads and session instructions are never logged. Transcribed
text and replies are appended to transcript.jsonl (gitignored).
"""
import base64
import hashlib
import io
import json
import os
import secrets
import socket
import struct
import threading
import time
import urllib.parse
import urllib.request
import uuid
import wave
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs

HERE = Path(__file__).resolve().parent

WS_HOST = os.environ.get("RELAY_WS_HOST", "0.0.0.0")
WS_PORT = int(os.environ.get("RELAY_WS_PORT", "1234"))
AGENT_HOST = os.environ.get("RELAY_AGENT_HOST", "127.0.0.1")
AGENT_PORT = int(os.environ.get("RELAY_AGENT_PORT", "8788"))
QUEUE_TIMEOUT = float(os.environ.get("RELAY_QUEUE_TIMEOUT", "120"))
SESSION_IDLE_TIMEOUT = float(os.environ.get("RELAY_SESSION_IDLE_TIMEOUT", "1800"))
AGENT_STALE_AFTER = 90

# base+prompt measured ~0.7s vs small ~1.7s per utterance on synthetic
# speech with comparable accuracy (2026-12-29 bench); set
# WHISPER_MODEL=small to trade lag back for accuracy.
WHISPER_MODEL = os.environ.get("WHISPER_MODEL", "base")
WHISPER_COMPUTE = os.environ.get("WHISPER_COMPUTE", "int8")
WHISPER_THREADS = int(os.environ.get("WHISPER_THREADS", "4"))
WHISPER_BEAM = int(os.environ.get("WHISPER_BEAM", "1"))
WHISPER_PROMPT = os.environ.get(
    "WHISPER_PROMPT", "ミューズとのVRChatでの会話。マイクテスト、ラグ、キャンプ。")

VOICEVOX_URL = os.environ.get("VOICEVOX_URL", "http://127.0.0.1:50021")
VOICEVOX_SPEAKER = int(os.environ.get("VOICEVOX_SPEAKER", "8"))  # 春日部つむぎ
VOICEVOX_SPEED = float(os.environ.get("VOICEVOX_SPEED", "1.0"))

SAMPLE_RATE = 24000
FRAME_MS = 20
FRAME_SAMPLES = SAMPLE_RATE * FRAME_MS // 1000          # 480
FRAME_BYTES = FRAME_SAMPLES * 2                          # PCM16
VAD_RMS_THRESHOLD = float(os.environ.get("VAD_RMS_THRESHOLD", "500"))
# 600ms: 500ms split 3/5 synthetic sentences at natural pauses, 600ms
# split 1/5, 800ms none (2026-12-29 bench). The app asks for 350ms but
# the server decides.
VAD_SILENCE_MS = int(os.environ.get("VAD_SILENCE_MS", "600"))
VAD_PREFIX_MS = 300
MIN_SPEECH_MS = 300
MAX_UTTERANCE_MS = 60_000

NOT_CONNECTED = "今はMuseが接続してないよ。チャットで呼んでね。"
TIMEOUT_REPLY = "ごめん、考えがまとまらなかった。もう一度言って。"
GOODBYE = "今日はここまで。またね。"

GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def eid():
    return "event_" + uuid.uuid4().hex[:24]


def load_key(name):
    v = os.environ.get(name, "").strip()
    if v:
        return v
    f = HERE / f".{name.lower()}"
    return f.read_text().strip() if f.exists() else ""


AGENT_KEY = load_key("AGENT_API_KEY")

# ---------------------------------------------------------------- STT / TTS
_whisper = None
_whisper_lock = threading.Lock()


def get_whisper():
    global _whisper
    if _whisper is None:
        from faster_whisper import WhisperModel
        t0 = time.time()
        _whisper = WhisperModel(
            WHISPER_MODEL, device="cpu", compute_type=WHISPER_COMPUTE,
            cpu_threads=WHISPER_THREADS,
            download_root=str(HERE / "models"))
        log(f"whisper {WHISPER_MODEL}/{WHISPER_COMPUTE} loaded "
            f"in {time.time() - t0:.1f}s")
    return _whisper


def trim_silence(pcm16: bytes, keep_ms=100) -> bytes:
    """Drop leading/trailing quiet frames (VAD prefix + silence tail)
    so STT does not spend time on ~0.9s of silence."""
    frame = FRAME_BYTES
    n = len(pcm16) // frame
    loud = [i for i in range(n)
            if rms_pcm16(pcm16[i * frame:(i + 1) * frame]) > VAD_RMS_THRESHOLD]
    if not loud:
        return pcm16
    keep = keep_ms // FRAME_MS
    start = max(0, loud[0] - keep) * frame
    end = min(n, loud[-1] + 1 + keep) * frame
    return pcm16[start:end]


def transcribe(pcm16_24k: bytes) -> str:
    """PCM16 24kHz mono -> Japanese text (resampled to 16kHz float32)."""
    import numpy as np
    pcm16_24k = trim_silence(pcm16_24k)
    audio = np.frombuffer(pcm16_24k, dtype=np.int16).astype(np.float32) / 32768.0
    # 24k -> 16k: take 2 of every 3 samples with light averaging
    n = (len(audio) // 3) * 3
    audio = audio[:n].reshape(-1, 3)
    audio = np.concatenate([audio[:, 0:1],
                            (audio[:, 1:2] + audio[:, 2:3]) / 2], axis=1)
    audio = audio.reshape(-1).copy()
    with _whisper_lock:
        segments, _info = get_whisper().transcribe(
            audio, language="ja", beam_size=WHISPER_BEAM,
            vad_filter=False, condition_on_previous_text=False,
            without_timestamps=True, initial_prompt=WHISPER_PROMPT or None)
        return "".join(s.text for s in segments).strip()


def tts_pcm16_24k(text: str) -> bytes:
    """VOICEVOX ENGINE -> PCM16 24kHz mono bytes."""
    q = urllib.parse.urlencode({"text": text, "speaker": VOICEVOX_SPEAKER})
    req = urllib.request.Request(f"{VOICEVOX_URL}/audio_query?{q}",
                                 data=b"", method="POST")
    with urllib.request.urlopen(req, timeout=30) as r:
        query = json.loads(r.read())
    query["speedScale"] = VOICEVOX_SPEED
    query["outputSamplingRate"] = SAMPLE_RATE
    query["outputStereo"] = False
    req = urllib.request.Request(
        f"{VOICEVOX_URL}/synthesis?speaker={VOICEVOX_SPEAKER}",
        data=json.dumps(query).encode(),
        headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=60) as r:
        wav_bytes = r.read()
    with wave.open(io.BytesIO(wav_bytes)) as w:
        rate, ch, width = w.getframerate(), w.getnchannels(), w.getsampwidth()
        frames = w.readframes(w.getnframes())
    if width != 2:
        raise ValueError(f"unexpected TTS sample width {width}")
    import numpy as np
    audio = np.frombuffer(frames, dtype=np.int16)
    if ch > 1:
        audio = audio.reshape(-1, ch).mean(axis=1).astype(np.int16)
    if rate != SAMPLE_RATE:  # linear resample
        idx = np.linspace(0, len(audio) - 1,
                          int(len(audio) * SAMPLE_RATE / rate))
        audio = np.interp(idx, np.arange(len(audio)), audio).astype(np.int16)
    return audio.tobytes()


def voicevox_version():
    try:
        with urllib.request.urlopen(f"{VOICEVOX_URL}/version",
                                    timeout=1) as r:
            return json.loads(r.read())
    except Exception:
        return None


# ------------------------------------------------------------- queue/session
cond = threading.Condition()
pending = {}
claimed = {}
session = {"active": False, "started_at": None, "last_agent_seen": None,
           "last_activity": None, "ended": False}


def touch_agent():
    session["last_agent_seen"] = time.time()


def expire_if_idle():
    if (session["active"] and session["last_activity"]
            and time.time() - session["last_activity"] > SESSION_IDLE_TIMEOUT):
        session["active"] = False
        session["started_at"] = None
        session["ended"] = True
        log("session auto-ended (idle timeout)")
        return True
    return False


def agent_connected():
    expire_if_idle()
    seen = session["last_agent_seen"]
    return bool(session["active"] and seen
                and time.time() - seen < AGENT_STALE_AFTER)


def session_status():
    expire_if_idle()
    seen, last = session["last_agent_seen"], session["last_activity"]
    return {"session_active": session["active"],
            "agent_connected": agent_connected(),
            "agent_last_seen_ago": round(time.time() - seen, 1) if seen else None,
            "idle_seconds": round(time.time() - last, 1) if last else None,
            "idle_timeout_seconds": SESSION_IDLE_TIMEOUT}


def log_turn(user_text, reply_text):
    rec = {"ts": time.time(), "user": user_text, "assistant": reply_text}
    with open(HERE / "transcript.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def ask_claude(user_text):
    """Queue the utterance for Muse; return her reply text."""
    session["last_activity"] = time.time()
    if not agent_connected():
        return NOT_CONNECTED
    item_id = uuid.uuid4().hex[:12]
    item = {"id": item_id, "user_text": user_text, "created": time.time(),
            "reply": None, "done": threading.Event()}
    with cond:
        pending[item_id] = item
        cond.notify_all()
    log(f"queued utterance id={item_id}: {user_text}")
    if not item["done"].wait(QUEUE_TIMEOUT):
        with cond:
            pending.pop(item_id, None)
            claimed.pop(item_id, None)
        log(f"queue timeout id={item_id}")
        return TIMEOUT_REPLY
    log_turn(user_text, item["reply"])
    return item["reply"]


# ------------------------------------------------------------------ WS layer
def session_obj(model="muse-relay", voice="alloy"):
    return {
        "id": "sess_" + uuid.uuid4().hex[:24],
        "object": "realtime.session",
        "type": "realtime",
        "model": model,
        "output_modalities": ["audio"],
        "audio": {
            "input": {
                "format": {"type": "audio/pcm", "rate": SAMPLE_RATE},
                "transcription": {"model": "whisper-1"},
                "turn_detection": {
                    "type": "server_vad", "threshold": 0.5,
                    "prefix_padding_ms": VAD_PREFIX_MS,
                    "silence_duration_ms": VAD_SILENCE_MS,
                    "create_response": True, "interrupt_response": True,
                },
            },
            "output": {
                "format": {"type": "audio/pcm", "rate": SAMPLE_RATE},
                "voice": voice,
            },
        },
        "instructions": "", "tools": [], "tool_choice": "auto",
        "temperature": 0.8, "max_output_tokens": "inf",
    }


class WSConn:
    def __init__(self, sock):
        self.sock = sock
        self.buf = b""
        self.lock = threading.Lock()

    def _read_exact(self, n):
        while len(self.buf) < n:
            chunk = self.sock.recv(65536)
            if not chunk:
                raise ConnectionError("closed")
            self.buf += chunk
        out, self.buf = self.buf[:n], self.buf[n:]
        return out

    def handshake(self):
        data = b""
        while b"\r\n\r\n" not in data:
            chunk = self.sock.recv(4096)
            if not chunk:
                raise ConnectionError("closed during handshake")
            data += chunk
        head, _, rest = data.partition(b"\r\n\r\n")
        self.buf = rest
        lines = head.decode("latin1").split("\r\n")
        headers = {}
        for ln in lines[1:]:
            if ":" in ln:
                k, v = ln.split(":", 1)
                headers[k.strip().lower()] = v.strip()
        key = headers.get("sec-websocket-key", "")
        accept = base64.b64encode(
            hashlib.sha1((key + GUID).encode()).digest()).decode()
        self.sock.sendall((
            "HTTP/1.1 101 Switching Protocols\r\n"
            "Upgrade: websocket\r\nConnection: Upgrade\r\n"
            f"Sec-WebSocket-Accept: {accept}\r\n\r\n").encode())
        return lines[0]

    def send_json(self, obj):
        payload = json.dumps(obj, ensure_ascii=False).encode()
        header = bytearray([0x81])
        n = len(payload)
        if n < 126:
            header.append(n)
        elif n < 65536:
            header.append(126)
            header += struct.pack(">H", n)
        else:
            header.append(127)
            header += struct.pack(">Q", n)
        with self.lock:
            self.sock.sendall(bytes(header) + payload)

    def recv_message(self):
        data = b""
        while True:
            b0, b1 = self._read_exact(2)
            fin, opcode = b0 & 0x80, b0 & 0x0F
            masked, length = b1 & 0x80, b1 & 0x7F
            if length == 126:
                length = struct.unpack(">H", self._read_exact(2))[0]
            elif length == 127:
                length = struct.unpack(">Q", self._read_exact(8))[0]
            mask = self._read_exact(4) if masked else None
            payload = self._read_exact(length) if length else b""
            if mask:
                payload = bytes(c ^ mask[i % 4] for i, c in enumerate(payload))
            if opcode == 0x8:
                raise ConnectionError("close frame")
            if opcode == 0x9:
                with self.lock:
                    self.sock.sendall(bytes([0x8A, len(payload)]) + payload)
                continue
            if opcode == 0xA:
                continue
            data += payload
            if fin:
                return data


def rms_pcm16(frame: bytes) -> float:
    import numpy as np
    a = np.frombuffer(frame, dtype=np.int16).astype(np.float64)
    return float(np.sqrt(np.mean(a * a))) if len(a) else 0.0


class RealtimeSession:
    """One connect-app WebSocket connection."""

    def __init__(self, ws):
        self.ws = ws
        self.model = "muse-relay"
        self.voice = "alloy"
        self.create_response = True
        self.interrupt = threading.Event()
        self.response_active = False
        self.speak_lock = threading.Lock()  # serialize responses
        # VAD state
        self.leftover = b""
        self.pre = deque(maxlen=VAD_PREFIX_MS // FRAME_MS)
        self.speech = bytearray()
        self.in_speech = False
        self.silence_ms = 0
        self.speech_ms = 0
        self.audio_ms = 0
        self.item_id = None

    # -- outgoing response -------------------------------------------------
    def speak(self, text):
        """TTS + stream one assistant response. Runs in a worker thread."""
        with self.speak_lock:
            try:
                self._speak_locked(text)
            except OSError as e:
                log("speak aborted (client gone):", repr(e))
                self.response_active = False

    def _speak_locked(self, text):
        rid = "resp_" + uuid.uuid4().hex[:24]
        item_id = "item_" + uuid.uuid4().hex[:24]
        self.interrupt.clear()
        self.response_active = True
        send = self.ws.send_json
        send({"type": "response.created", "event_id": eid(),
              "response": {"id": rid, "object": "realtime.response",
                           "status": "in_progress", "output": []}})
        send({"type": "response.output_item.added", "event_id": eid(),
              "response_id": rid, "output_index": 0,
              "item": {"id": item_id, "object": "realtime.item",
                       "type": "message", "status": "in_progress",
                       "role": "assistant", "content": []}})
        send({"type": "response.content_part.added", "event_id": eid(),
              "response_id": rid, "item_id": item_id, "output_index": 0,
              "content_index": 0,
              "part": {"type": "output_audio", "transcript": ""}})
        # Synthesize sentence by sentence so first audio starts early;
        # later sentences synthesize while earlier ones play.
        import re
        parts = [p for p in re.split(r"(?<=[。！？!?])", text) if p.strip()]
        # Cut a long first sentence at its first 、 so first audio starts
        # sooner; the rest synthesizes while it plays.
        if parts and len(parts[0]) > 20 and "、" in parts[0][4:]:
            head, _, tail = parts[0].partition("、")
            parts = [head + "、", tail] + parts[1:]
        chunk = SAMPLE_RATE // 10 * 2  # 100ms
        cancelled = False
        for part in parts or [text]:
            if self.interrupt.is_set():
                cancelled = True
                break
            t0 = time.time()
            try:
                pcm = tts_pcm16_24k(part)
            except Exception as e:
                log("TTS failed:", repr(e))
                pcm = b""
            log(f"TTS {len(part)} chars -> "
                f"{len(pcm) / 2 / SAMPLE_RATE:.1f}s audio "
                f"in {time.time() - t0:.2f}s")
            for i in range(0, len(pcm), chunk):
                if self.interrupt.is_set():
                    cancelled = True
                    break
                send({"type": "response.output_audio.delta",
                      "event_id": eid(), "response_id": rid,
                      "item_id": item_id, "output_index": 0,
                      "content_index": 0,
                      "delta": base64.b64encode(pcm[i:i + chunk]).decode()})
                time.sleep(0.05)  # ~2x realtime; leaves room to interrupt
        send({"type": "response.output_audio.done", "event_id": eid(),
              "response_id": rid, "item_id": item_id, "output_index": 0,
              "content_index": 0})
        send({"type": "response.output_audio_transcript.done",
              "event_id": eid(), "response_id": rid, "item_id": item_id,
              "output_index": 0, "content_index": 0, "transcript": text})
        send({"type": "response.content_part.done", "event_id": eid(),
              "response_id": rid, "item_id": item_id, "output_index": 0,
              "content_index": 0,
              "part": {"type": "output_audio", "transcript": text}})
        send({"type": "response.output_item.done", "event_id": eid(),
              "response_id": rid, "output_index": 0,
              "item": {"id": item_id, "object": "realtime.item",
                       "type": "message",
                       "status": "incomplete" if cancelled else "completed",
                       "role": "assistant",
                       "content": [{"type": "output_audio",
                                    "transcript": text}]}})
        send({"type": "response.done", "event_id": eid(),
              "response": {"id": rid, "object": "realtime.response",
                           "status": "cancelled" if cancelled else "completed",
                           "output": [{"id": item_id, "type": "message",
                                       "role": "assistant",
                                       "content": [{"type": "output_audio",
                                                    "transcript": text}]}]}})
        self.response_active = False
        log(f"response {'cancelled' if cancelled else 'done'}: {text}")

    def respond_to(self, user_text):
        reply = ask_claude(user_text)
        self.speak(reply)

    # -- incoming audio / VAD ----------------------------------------------
    def on_audio(self, pcm: bytes):
        data = self.leftover + pcm
        n = len(data) // FRAME_BYTES * FRAME_BYTES
        self.leftover = data[n:]
        for i in range(0, n, FRAME_BYTES):
            frame = data[i:i + FRAME_BYTES]
            self.audio_ms += FRAME_MS
            loud = rms_pcm16(frame) > VAD_RMS_THRESHOLD
            if not self.in_speech:
                self.pre.append(frame)
                if loud:
                    self.in_speech = True
                    self.silence_ms = 0
                    self.speech_ms = FRAME_MS
                    self.speech = bytearray(b"".join(self.pre))
                    self.item_id = "item_" + uuid.uuid4().hex[:24]
                    if self.response_active:
                        self.interrupt.set()  # barge-in
                    self.ws.send_json({
                        "type": "input_audio_buffer.speech_started",
                        "event_id": eid(), "item_id": self.item_id,
                        "audio_start_ms": self.audio_ms - VAD_PREFIX_MS})
                    log("speech_started")
            else:
                self.speech += frame
                self.speech_ms += FRAME_MS
                self.silence_ms = 0 if loud else self.silence_ms + FRAME_MS
                if (self.silence_ms >= VAD_SILENCE_MS
                        or self.speech_ms >= MAX_UTTERANCE_MS):
                    self.commit_speech()

    def commit_speech(self):
        pcm = bytes(self.speech)
        item_id, speech_ms = self.item_id, self.speech_ms
        self.in_speech = False
        self.speech = bytearray()
        self.pre.clear()
        if speech_ms - self.silence_ms < MIN_SPEECH_MS:
            log(f"discarding too-short speech ({speech_ms}ms)")
            return
        send = self.ws.send_json
        send({"type": "input_audio_buffer.speech_stopped", "event_id": eid(),
              "item_id": item_id, "audio_end_ms": self.audio_ms})
        send({"type": "input_audio_buffer.committed", "event_id": eid(),
              "item_id": item_id, "previous_item_id": None})
        send({"type": "conversation.item.created", "event_id": eid(),
              "previous_item_id": None,
              "item": {"id": item_id, "object": "realtime.item",
                       "type": "message", "status": "completed",
                       "role": "user",
                       "content": [{"type": "input_audio",
                                    "transcript": None}]}})
        log(f"speech committed {speech_ms}ms, transcribing")
        threading.Thread(target=self._transcribe_and_respond,
                         args=(pcm, item_id), daemon=True).start()

    def _transcribe_and_respond(self, pcm, item_id):
        t0 = time.time()
        try:
            text = transcribe(pcm)
        except Exception as e:
            log("STT failed:", repr(e))
            text = ""
        log(f"STT {len(pcm) / 2 / SAMPLE_RATE:.1f}s audio -> "
            f"{time.time() - t0:.2f}s: {text}")
        self.ws.send_json({
            "type": "conversation.item.input_audio_transcription.completed",
            "event_id": eid(), "item_id": item_id, "content_index": 0,
            "transcript": text})
        if text and self.create_response:
            self.respond_to(text)

    # -- event dispatch ------------------------------------------------------
    def handle_event(self, ev):
        t = ev.get("type", "?")
        if t == "input_audio_buffer.append":
            self.on_audio(base64.b64decode(ev.get("audio", "")))
            return
        if t == "session.update":
            s = ev.get("session", {}) or {}
            self.model = s.get("model", self.model)
            try:
                self.voice = s["audio"]["output"]["voice"]
            except Exception:
                pass
            try:
                td = s["audio"]["input"]["turn_detection"]
                self.create_response = bool(td.get("create_response", True))
            except Exception:
                pass
            log(f"session.update model={self.model} voice={self.voice} "
                f"instructions_len={len(s.get('instructions') or '')}")
            self.ws.send_json({"type": "session.updated", "event_id": eid(),
                               "session": session_obj(self.model, self.voice)})
        elif t == "input_audio_buffer.clear":
            self.speech = bytearray()
            self.in_speech = False
            self.ws.send_json({"type": "input_audio_buffer.cleared",
                               "event_id": eid()})
        elif t == "input_audio_buffer.commit":
            if self.in_speech:
                self.commit_speech()
        elif t == "conversation.item.create":
            item = ev.get("item", {}) or {}
            text = ""
            for part in item.get("content", []):
                if part.get("type") in ("input_text", "text"):
                    text += part.get("text", "")
            log(f"conversation.item.create text_len={len(text)}")
            if text:
                threading.Thread(target=self.respond_to, args=(text,),
                                 daemon=True).start()
        elif t == "response.create":
            log("response.create (server VAD drives responses; ignoring)")
        elif t == "response.cancel":
            self.interrupt.set()
            log("response.cancel")
        else:
            log("event", t)


def handle_ws(sock, addr):
    log("WS connect from", addr)
    ws = WSConn(sock)
    try:
        req = ws.handshake()
        log("WS", req)
        sess = RealtimeSession(ws)
        if "model=" in req:
            sess.model = req.split("model=", 1)[1].split()[0].split("&")[0]
        ws.send_json({"type": "session.created", "event_id": eid(),
                      "session": session_obj(sess.model, sess.voice)})
        while True:
            raw = ws.recv_message()
            try:
                ev = json.loads(raw.decode())
            except Exception:
                log("non-json WS message", len(raw))
                continue
            sess.handle_event(ev)
    except Exception as e:
        log("WS disconnect", addr, repr(e))
    finally:
        try:
            sock.close()
        except Exception:
            pass


# --------------------------------------------------------------- agent HTTP
class AgentHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def send_json(self, code, obj):
        body = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def token_ok(self):
        if not AGENT_KEY:
            return False
        auth = self.headers.get("Authorization", "")
        token = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
        return secrets.compare_digest(token, AGENT_KEY)

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path.rstrip("/") or "/"
        if path == "/health":
            with cond:
                n = len(pending) + len(claimed)
            return self.send_json(200, {
                "ok": True, "queued": n, **session_status(),
                "whisper_model": WHISPER_MODEL,
                "voicevox_version": voicevox_version(),
                "voicevox_speaker": VOICEVOX_SPEAKER})
        if path == "/queue/next":
            if not self.token_ok():
                return self.send_json(401, {"error": "invalid agent key"})
            touch_agent()
            if expire_if_idle():
                return self.send_json(200, {"item": None,
                                            "session_ended": True,
                                            "reason": "idle_timeout"})
            if session["ended"]:
                return self.send_json(200, {"item": None,
                                            "session_ended": True})
            if not session["active"]:
                session["active"] = True
                session["ended"] = False
                session["started_at"] = time.time()
                session["last_activity"] = time.time()
                log("session started (agent polling)")
            wait = min(float(parse_qs(parsed.query).get("wait", ["25"])[0]), 55)
            deadline = time.time() + wait
            with cond:
                while not pending:
                    remaining = deadline - time.time()
                    if remaining <= 0:
                        touch_agent()
                        return self.send_json(200, {"item": None})
                    cond.wait(remaining)
                item_id, item = next(iter(pending.items()))
                del pending[item_id]
                claimed[item_id] = item
            return self.send_json(200, {"item": {
                "id": item["id"], "user_text": item["user_text"],
                "created": item["created"]}})
        return self.send_json(404, {"error": "not found"})

    def do_POST(self):
        path = urlparse(self.path).path.rstrip("/")
        if not self.token_ok():
            return self.send_json(401, {"error": "invalid agent key"})
        length = int(self.headers.get("Content-Length", "0"))
        try:
            req = json.loads(self.rfile.read(length).decode() or "{}")
        except Exception:
            return self.send_json(400, {"error": "invalid json"})
        touch_agent()
        if path == "/session/start":
            session.update(active=True, ended=False,
                           started_at=time.time(), last_activity=time.time())
            log("session started (explicit)")
            return self.send_json(200, {"ok": True, **session_status()})
        if path == "/session/end":
            session.update(active=False, ended=True, started_at=None)
            with cond:
                waiting = list(pending.values()) + list(claimed.values())
                pending.clear()
                claimed.clear()
            for item in waiting:
                item["reply"] = GOODBYE
                item["done"].set()
            log("session ended (explicit)")
            return self.send_json(200, {"ok": True, **session_status()})
        if path == "/queue/reply":
            with cond:
                item = claimed.pop(req.get("id", ""), None)
            if item is None:
                return self.send_json(404, {"error": "unknown or expired id"})
            item["reply"] = str(req.get("content", ""))
            item["done"].set()
            return self.send_json(200, {"ok": True})
        return self.send_json(404, {"error": "not found"})


def main():
    if not AGENT_KEY:
        raise SystemExit("agent key not set. Run: python3 make_key.py")
    threading.Thread(target=get_whisper, daemon=True).start()  # warm up
    http = ThreadingHTTPServer((AGENT_HOST, AGENT_PORT), AgentHandler)
    threading.Thread(target=http.serve_forever, daemon=True).start()
    log(f"agent HTTP http://{AGENT_HOST}:{AGENT_PORT} "
        f"voicevox={VOICEVOX_URL} speaker={VOICEVOX_SPEAKER}")
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((WS_HOST, WS_PORT))
    srv.listen(5)
    log(f"listening ws://{WS_HOST}:{WS_PORT}/v1/realtime")
    while True:
        sock, addr = srv.accept()
        threading.Thread(target=handle_ws, args=(sock, addr),
                         daemon=True).start()


if __name__ == "__main__":
    main()
