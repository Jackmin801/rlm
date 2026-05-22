import json
import socket
import tempfile
import threading
import uuid
from pathlib import Path

from rlm.agent.acp import extract_prompt_text
from rlm.agent.daemon import JSONRPC_VERSION, RLMAgentDaemon, make_server


def test_daemon_dry_run_session_round_trip():
    daemon = RLMAgentDaemon()
    session = daemon.handle(
        "session/new",
        {
            "cwd": ".",
            "config": {
                "dry_run": True,
                "model_name": "test-model",
            },
        },
    )

    result = daemon.handle(
        "session/prompt",
        {
            "sessionId": session["sessionId"],
            "prompt": "hello",
        },
    )

    assert result["response"] == f"[dry-run:{session['sessionId']}] hello"
    listed = daemon.handle("session/list", {})
    assert listed["sessions"][0]["sessionId"] == session["sessionId"]


def test_daemon_unix_socket_rpc(tmp_path):
    socket_path = str(Path(tempfile.gettempdir()) / f"rlm-agent-{uuid.uuid4().hex[:8]}.sock")
    server = make_server(socket_path, RLMAgentDaemon())
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        payload = {
            "jsonrpc": JSONRPC_VERSION,
            "id": 1,
            "method": "session/new",
            "params": {
                "cwd": str(tmp_path),
                "config": {
                    "dry_run": True,
                },
            },
        }
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.connect(socket_path)
            sock.sendall(json.dumps(payload).encode("utf-8") + b"\n")
            response = sock.recv(4096)
        decoded = json.loads(response.decode("utf-8"))
        assert decoded["id"] == 1
        assert decoded["result"]["sessionId"].startswith("sess_")

        stop_payload = {
            "jsonrpc": JSONRPC_VERSION,
            "id": 2,
            "method": "daemon/stop",
            "params": {},
        }
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.connect(socket_path)
            sock.sendall(json.dumps(stop_payload).encode("utf-8") + b"\n")
            response = sock.recv(4096)
        decoded = json.loads(response.decode("utf-8"))
        assert decoded["result"]["ok"] is True
        thread.join(timeout=2)
        assert not thread.is_alive()
    finally:
        if thread.is_alive():
            server.shutdown()
        server.server_close()
        thread.join(timeout=2)
        Path(socket_path).unlink(missing_ok=True)


def test_extract_prompt_text_from_acp_blocks():
    prompt = extract_prompt_text(
        [
            {"type": "text", "text": "Read this"},
            {
                "type": "resource",
                "resource": {
                    "uri": "file:///tmp/example.py",
                    "mimeType": "text/x-python",
                    "text": "print('hi')",
                },
            },
        ]
    )

    assert "Read this" in prompt
    assert "file:///tmp/example.py" in prompt
    assert "print('hi')" in prompt
