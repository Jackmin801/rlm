import json
import socket
import tempfile
import threading
import uuid
from pathlib import Path

from rlm.agent.acp import extract_prompt_text
from rlm.agent.daemon import JSONRPC_VERSION, RLMAgentDaemon, make_server
from rlm.agent.session import build_intermediate_updates
from rlm.agent.store import SessionStore
from rlm.core.types import RLMChatCompletion, UsageSummary


def test_daemon_dry_run_session_round_trip(tmp_path):
    daemon = RLMAgentDaemon(SessionStore(tmp_path / "sessions"))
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


def test_daemon_logs_actions_and_conversation_to_jsonl(tmp_path, caplog):
    caplog.set_level("INFO", logger="rlm.agent.daemon")
    sessions_dir = tmp_path / "sessions"
    daemon = RLMAgentDaemon(SessionStore(sessions_dir))

    session = daemon.handle(
        "session/new",
        {
            "cwd": str(tmp_path),
            "title": "first",
            "config": {
                "dry_run": True,
            },
        },
    )
    session_id = session["sessionId"]
    daemon.handle("session/attach", {"sessionId": session_id, "attachmentId": "test"})
    daemon.handle("session/prompt", {"sessionId": session_id, "prompt": "hello"})
    renamed = daemon.handle("session/rename", {"sessionId": session_id, "title": "renamed"})
    forked = daemon.handle("session/fork", {"sessionId": session_id})
    daemon.handle("session/detach", {"sessionId": session_id, "attachmentId": "test"})

    records = [
        json.loads(line) for line in (sessions_dir / f"{session_id}.jsonl").read_text().splitlines()
    ]
    actions = [record["action"] for record in records if record["type"] == "action"]
    messages = [record for record in records if record["type"] == "acp_message"]

    assert actions == ["new", "attach", "rename", "fork", "detach"]
    assert [message["role"] for message in messages] == ["user", "agent"]
    assert renamed["title"] == "renamed"
    assert forked["sessionId"] != session_id
    assert "action=new" in caplog.text
    assert (sessions_dir / f"{forked['sessionId']}.jsonl").exists()


def test_build_intermediate_updates_from_trajectory():
    completion = RLMChatCompletion(
        root_model="mock",
        prompt="prompt",
        response="done",
        usage_summary=UsageSummary({}),
        execution_time=0.1,
        metadata={
            "iterations": [
                {
                    "iteration": 1,
                    "response": "I will inspect the context and run code.",
                    "code_blocks": [
                        {
                            "code": "print('hello')",
                            "result": {
                                "stdout": "hello\n",
                                "stderr": "",
                                "rlm_calls": [
                                    {
                                        "root_model": "child",
                                        "prompt": "summarize",
                                        "response": "child result",
                                    }
                                ],
                                "final_answer": "done",
                            },
                        }
                    ],
                }
            ]
        },
    )

    updates = build_intermediate_updates(completion)

    assert [update["type"] for update in updates] == [
        "model_output",
        "code",
        "stdout",
        "subcall",
        "final_signal",
    ]
    assert updates[0]["content"] == "I will inspect the context and run code."
    assert updates[1]["content"] == "print('hello')"
    assert updates[2]["content"] == "hello\n"
    assert updates[3]["content"] == "child result"
    assert updates[4]["content"] == "done"


def test_daemon_unix_socket_rpc(tmp_path):
    socket_path = str(Path(tempfile.gettempdir()) / f"rlm-agent-{uuid.uuid4().hex[:8]}.sock")
    server = make_server(socket_path, RLMAgentDaemon(SessionStore(tmp_path / "sessions")))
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
