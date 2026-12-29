#!/usr/bin/env python3
"""Minimal OpenAI-Realtime-compatible WebSocket probe server (stdlib only).

Purpose: discover what the Ohanashi Aite connect app sends/expects, pass its
connection test, and log event types (audio payloads are counted, not stored).
"""
import base64
import hashlib
import json
import socket
import struct
import threading
import time
import uuid

HOST = "0.0.0.0"
PORT = 1234
GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def session_obj(model="muse-relay", voice="alloy"):
    return {
        "id": "sess_" + uuid.uuid4().hex[:24],
        "object": "realtime.session",
        "type": "realtime",
        "model": model,
        "output_modalities": ["audio"],
        "audio": {
            "input": {
                "format": {"type": "audio/pcm", "rate": 24000},
                "transcription": {"model": "whisper-1"},
                "turn_detection": {
                    "type": "server_vad",
                    "threshold": 0.5,
                    "prefix_padding_ms": 300,
                    "silence_duration_ms": 500,
                    "create_response": True,
                    "interrupt_response": True,
                },
            },
            "output": {
                "format": {"type": "audio/pcm", "rate": 24000},
                "voice": voice,
            },
        },
        "instructions": "",
        "tools": [],
        "tool_choice": "auto",
        "temperature": 0.8,
        "max_output_tokens": "inf",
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
        log("HTTP", lines[0])
        headers = {}
        for ln in lines[1:]:
            if ":" in ln:
                k, v = ln.split(":", 1)
                headers[k.strip().lower()] = v.strip()
        key = headers.get("sec-websocket-key", "")
        accept = base64.b64encode(
            hashlib.sha1((key + GUID).encode()).digest()
        ).decode()
        resp = (
            "HTTP/1.1 101 Switching Protocols\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Accept: {accept}\r\n"
            "\r\n"
        )
        self.sock.sendall(resp.encode())
        return lines[0]

    def send_text(self, text):
        payload = text.encode()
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

    def send_json(self, obj):
        self.send_text(json.dumps(obj))

    def recv_frame(self):
        b0, b1 = self._read_exact(2)
        fin = b0 & 0x80
        opcode = b0 & 0x0F
        masked = b1 & 0x80
        length = b1 & 0x7F
        if length == 126:
            length = struct.unpack(">H", self._read_exact(2))[0]
        elif length == 127:
            length = struct.unpack(">Q", self._read_exact(8))[0]
        mask = self._read_exact(4) if masked else None
        payload = self._read_exact(length) if length else b""
        if mask:
            payload = bytes(c ^ mask[i % 4] for i, c in enumerate(payload))
        return fin, opcode, payload

    def recv_message(self):
        data = b""
        while True:
            fin, opcode, payload = self.recv_frame()
            if opcode == 0x8:
                raise ConnectionError("close frame")
            if opcode == 0x9:  # ping -> pong
                with self.lock:
                    self.sock.sendall(bytes([0x8A, len(payload)]) + payload)
                continue
            if opcode == 0xA:
                continue
            data += payload
            if fin:
                return data


def handle(sock, addr):
    log("connect from", addr)
    ws = WSConn(sock)
    model, voice = "muse-relay", "alloy"
    audio_bytes = 0
    try:
        req = ws.handshake()
        if "model=" in req:
            model = req.split("model=", 1)[1].split()[0].split("&")[0]
        sess = session_obj(model, voice)
        ws.send_json({
            "type": "session.created",
            "event_id": "event_" + uuid.uuid4().hex[:24],
            "session": sess,
        })
        while True:
            raw = ws.recv_message()
            try:
                ev = json.loads(raw.decode())
            except Exception:
                log("non-json message", len(raw))
                continue
            t = ev.get("type", "?")
            if t == "input_audio_buffer.append":
                audio_bytes += len(ev.get("audio", "")) * 3 // 4
                if audio_bytes % (24000 * 2 * 5) < 4096:
                    log("audio append total bytes~", audio_bytes)
                continue
            # log everything except audio payloads, truncated
            shown = {k: v for k, v in ev.items() if k != "audio"}
            log("event", t, json.dumps(shown, ensure_ascii=False)[:800])
            if t == "session.update":
                s = ev.get("session", {}) or {}
                model = s.get("model", model)
                try:
                    voice = s["audio"]["output"]["voice"]
                except Exception:
                    pass
                sess = session_obj(model, voice)
                ws.send_json({
                    "type": "session.updated",
                    "event_id": "event_" + uuid.uuid4().hex[:24],
                    "session": sess,
                })
            elif t == "response.create":
                rid = "resp_" + uuid.uuid4().hex[:24]
                ws.send_json({"type": "response.created",
                              "event_id": "event_" + uuid.uuid4().hex[:24],
                              "response": {"id": rid, "object": "realtime.response",
                                           "status": "in_progress",
                                           "output": []}})
                ws.send_json({"type": "response.done",
                              "event_id": "event_" + uuid.uuid4().hex[:24],
                              "response": {"id": rid, "object": "realtime.response",
                                           "status": "completed",
                                           "output": []}})
    except Exception as e:
        log("disconnect", addr, repr(e))
    finally:
        try:
            sock.close()
        except Exception:
            pass


def main():
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((HOST, PORT))
    srv.listen(5)
    log(f"listening ws://{HOST}:{PORT}/v1/realtime")
    while True:
        sock, addr = srv.accept()
        threading.Thread(target=handle, args=(sock, addr), daemon=True).start()


if __name__ == "__main__":
    main()
