#!/usr/bin/env python3
"""Queue-mode smoke test: utterance -> agent claim -> reply -> client."""
import json
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PORT = "18787"
BASE = f"http://127.0.0.1:{PORT}"


def call(method, path, key, payload=None):
    req = urllib.request.Request(
        BASE + path,
        data=json.dumps(payload).encode() if payload is not None else None,
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {key}"},
        method=method,
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def main():
    env = dict(os.environ, RELAY_BACKEND="queue", RELAY_PORT=PORT,
               RELAY_API_KEY="test-relay-key", AGENT_API_KEY="test-agent-key",
               RELAY_QUEUE_TIMEOUT="15",
               RELAY_SESSION_IDLE_TIMEOUT="3")
    proc = subprocess.Popen([sys.executable, str(ROOT / "relay.py")],
                            cwd=ROOT, env=env,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(50):
            try:
                with urllib.request.urlopen(BASE + "/health", timeout=2) as r:
                    if r.status == 200:
                        break
            except Exception:
                time.sleep(0.1)
        else:
            raise AssertionError("relay did not start")

        # Wrong key is rejected.
        status, _ = call("POST", "/v1/chat/completions", "wrong",
                         {"messages": [{"role": "user", "content": "hi"}]})
        assert status == 401, status

        # Before the session starts, the client gets a clear message
        # instead of waiting for a timeout.
        status, data = call("POST", "/v1/chat/completions", "test-relay-key",
                            {"messages": [{"role": "user", "content": "いる？"}]})
        assert status == 200, data
        assert "接続してない" in data["choices"][0]["message"]["content"], data

        status, data = call("POST", "/session/start", "test-agent-key", {})
        assert status == 200 and data["agent_connected"], data

        result = {}

        def client():
            result["value"] = call(
                "POST", "/v1/chat/completions", "test-relay-key",
                {"messages": [{"role": "user", "content": "ただいま"}]})

        thread = threading.Thread(target=client)
        thread.start()

        status, data = call("GET", "/queue/next?wait=10", "test-agent-key")
        assert status == 200 and data["item"]["user_text"] == "ただいま", data
        status, _ = call("POST", "/queue/reply", "test-agent-key",
                         {"id": data["item"]["id"], "content": "おかえり"})
        assert status == 200, status

        thread.join(timeout=15)
        status, data = result["value"]
        assert status == 200, data
        assert data["choices"][0]["message"]["content"] == "おかえり", data
        status, data = call("POST", "/session/end", "test-agent-key", {})
        assert status == 200 and not data["session_active"], data
        status, data = call("POST", "/v1/chat/completions", "test-relay-key",
                            {"messages": [{"role": "user", "content": "まだいる？"}]})
        assert "接続してない" in data["choices"][0]["message"]["content"], data

        # Idle timeout: no speech for longer than the limit auto-ends
        # the session and tells the Muse loop to stop.
        status, data = call("POST", "/session/start", "test-agent-key", {})
        assert status == 200 and data["session_active"], data
        time.sleep(3.3)
        status, data = call("GET", "/queue/next?wait=0", "test-agent-key")
        assert status == 200 and data.get("session_ended"), data
        assert data.get("reason") == "idle_timeout", data

        print("smoke test ok")
    finally:
        proc.terminate()
        proc.wait(timeout=5)
        (ROOT / "transcript.jsonl").unlink(missing_ok=True)


if __name__ == "__main__":
    main()
