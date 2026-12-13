#!/usr/bin/env python3
"""Muse VRChat relay: connect app <-> the Muse in chat.

The connect app thinks it is talking to a local AI server
(OpenAI-compatible /v1/chat/completions, authenticated with a key
this relay issues). In queue mode the relay does NOT call any model API.
It parks the utterance in a queue and holds the HTTP request open.

The Muse agent in chat runs a session loop:
  1. GET  /queue/next?wait=50   (agent key) -> next utterance
  2. Muse thinks and composes the reply herself, with her memory/persona
  3. POST /queue/reply {id, content} (agent key)
The relay then returns that reply to the connect app, which speaks it
through the avatar.

Keys:
  - RELAY_API_KEY : issued by this relay; the connect app presents it.
  - AGENT_API_KEY : issued by this relay; only the Muse session presents it.
Neither key is a Muse/Meta credential. Standard library only.
"""
import json
import os
import secrets
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs

HERE = Path(__file__).resolve().parent
HOST = os.environ.get("RELAY_HOST", "127.0.0.1")
PORT = int(os.environ.get("RELAY_PORT", "8787"))
BACKEND = os.environ.get("RELAY_BACKEND", "queue")  # queue | mock
QUEUE_TIMEOUT = float(os.environ.get("RELAY_QUEUE_TIMEOUT", "120"))
SESSION_IDLE_TIMEOUT = float(os.environ.get("RELAY_SESSION_IDLE_TIMEOUT", "1800"))


def load_key(name):
    v = os.environ.get(name, "").strip()
    if v:
        return v
    f = HERE / f".{name.lower()}"
    return f.read_text().strip() if f.exists() else ""


RELAY_KEY = load_key("RELAY_API_KEY")
AGENT_KEY = load_key("AGENT_API_KEY")

# --- queue state -----------------------------------------------------------
cond = threading.Condition()
pending = {}   # id -> item dict (waiting for Muse to claim)
claimed = {}   # id -> item dict (Muse is composing the reply)

# --- session state ---------------------------------------------------------
# The relay cannot start Muse. Muse starts the session from chat
# (POST /session/start, or simply by polling /queue/next) and ends it
# with POST /session/end. Polling doubles as a heartbeat.
session = {"active": False, "started_at": None, "last_agent_seen": None,
           "last_activity": None, "ended": False}
AGENT_STALE_AFTER = 90  # seconds without a poll -> agent considered gone


def touch_agent():
    session["last_agent_seen"] = time.time()


def expire_if_idle():
    """Auto-end the session after SESSION_IDLE_TIMEOUT without speech.

    Agent polling is a heartbeat, not activity: only the user's speech
    (and session start) resets the idle clock.
    """
    if (session["active"] and session["last_activity"]
            and time.time() - session["last_activity"] > SESSION_IDLE_TIMEOUT):
        session["active"] = False
        session["started_at"] = None
        session["ended"] = True
        return True
    return False


def agent_connected():
    expire_if_idle()
    seen = session["last_agent_seen"]
    return bool(session["active"] and seen
                and time.time() - seen < AGENT_STALE_AFTER)


def session_status():
    expire_if_idle()
    seen = session["last_agent_seen"]
    last = session["last_activity"]
    return {"session_active": session["active"],
            "agent_connected": agent_connected(),
            "agent_last_seen_ago": (round(time.time() - seen, 1)
                                    if seen else None),
            "idle_seconds": (round(time.time() - last, 1) if last else None),
            "idle_timeout_seconds": SESSION_IDLE_TIMEOUT}


def log_turn(user_text, reply_text):
    rec = {"ts": time.time(), "user": user_text, "assistant": reply_text}
    with open(HERE / "transcript.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def queue_reply(messages, user_text):
    """Park the utterance and wait for the Muse session to answer."""
    item_id = uuid.uuid4().hex[:12]
    item = {"id": item_id, "messages": messages, "user_text": user_text,
            "created": time.time(), "reply": None, "done": threading.Event()}
    with cond:
        pending[item_id] = item
        cond.notify_all()
    if not item["done"].wait(QUEUE_TIMEOUT):
        with cond:
            pending.pop(item_id, None)
            claimed.pop(item_id, None)
        raise TimeoutError("Muse session did not reply in time")
    return item["reply"]


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def send_json(self, code, obj):
        body = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def token_ok(self, expected):
        if not expected:
            return False
        auth = self.headers.get("Authorization", "")
        token = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
        return secrets.compare_digest(token, expected)

    def read_json(self):
        length = int(self.headers.get("Content-Length", "0"))
        return json.loads(self.rfile.read(length).decode() or "{}")

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path.rstrip("/") or "/"
        if path == "/health":
            with cond:
                n = len(pending) + len(claimed)
            return self.send_json(200, {"ok": True, "backend": BACKEND,
                                        "queued": n, **session_status()})
        if path == "/v1/models":
            if not self.token_ok(RELAY_KEY):
                return self.send_json(401, {"error": "invalid relay key"})
            return self.send_json(200, {"object": "list", "data": [
                {"id": "muse-relay", "object": "model", "owned_by": "local"}]})
        if path == "/queue/next":
            if not self.token_ok(AGENT_KEY):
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
                session["started_at"] = time.time()
                session["last_activity"] = time.time()
            wait = min(float(parse_qs(parsed.query).get("wait", ["25"])[0]), 55)
            deadline = time.time() + wait
            with cond:
                while not pending:
                    remaining = deadline - time.time()
                    if remaining <= 0:
                        return self.send_json(200, {"item": None})
                    cond.wait(remaining)
                item_id, item = next(iter(pending.items()))
                del pending[item_id]
                claimed[item_id] = item
            return self.send_json(200, {"item": {
                "id": item["id"], "user_text": item["user_text"],
                "messages": item["messages"], "created": item["created"]}})
        return self.send_json(404, {"error": "not found"})

    def do_POST(self):
        path = urlparse(self.path).path.rstrip("/")
        if path in ("/session/start", "/session/end"):
            if not self.token_ok(AGENT_KEY):
                return self.send_json(401, {"error": "invalid agent key"})
            touch_agent()
            if path == "/session/start":
                session["active"] = True
                session["ended"] = False
                session["started_at"] = time.time()
                session["last_activity"] = time.time()
            else:
                session["active"] = False
                session["ended"] = True
                session["started_at"] = None
                with cond:
                    waiting = list(pending.values()) + list(claimed.values())
                    pending.clear()
                    claimed.clear()
                for item in waiting:
                    item["reply"] = "今日はここまで。またね。"
                    item["done"].set()
            return self.send_json(200, {"ok": True, **session_status()})
        if path == "/queue/reply":
            if not self.token_ok(AGENT_KEY):
                return self.send_json(401, {"error": "invalid agent key"})
            try:
                req = self.read_json()
            except Exception:
                return self.send_json(400, {"error": "invalid json"})
            touch_agent()
            with cond:
                item = claimed.pop(req.get("id", ""), None)
            if item is None:
                return self.send_json(404, {"error": "unknown or expired id"})
            item["reply"] = str(req.get("content", ""))
            item["done"].set()
            return self.send_json(200, {"ok": True})

        if path != "/v1/chat/completions":
            return self.send_json(404, {"error": "not found"})
        if not self.token_ok(RELAY_KEY):
            return self.send_json(401, {"error": "invalid relay key"})
        try:
            req = self.read_json()
        except Exception:
            return self.send_json(400, {"error": "invalid json"})
        session["last_activity"] = time.time()
        messages = req.get("messages") or []
        user_text = next((m.get("content", "") for m in reversed(messages)
                          if m.get("role") == "user"), "")
        try:
            if BACKEND == "mock":
                reply = f"（中継テスト中）聞こえてるよ。「{user_text}」って言ったね。"
            elif not agent_connected():
                reply = "今はMuseが接続してないよ。チャットで呼んでね。"
            else:
                reply = queue_reply(messages, user_text)
        except TimeoutError:
            return self.send_json(504, {"error": "muse session timeout"})
        log_turn(user_text, reply)
        return self.send_json(200, {
            "id": "chatcmpl-relay", "object": "chat.completion",
            "model": "muse-relay",
            "choices": [{"index": 0,
                         "message": {"role": "assistant", "content": reply},
                         "finish_reason": "stop"}],
        })


if __name__ == "__main__":
    if not RELAY_KEY or not AGENT_KEY:
        raise SystemExit("keys not set. Run: python3 make_key.py")
    print(f"relay listening on http://{HOST}:{PORT} backend={BACKEND}")
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()
