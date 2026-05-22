from __future__ import annotations

import json
import os
import socket
import socketserver
import tempfile
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

from rlm.agent.session import AgentSession, session_config_from_rpc

JSONRPC_VERSION = "2.0"
DEFAULT_SOCKET_NAME = "rlm-agent.sock"


class DaemonError(Exception):
    def __init__(self, code: int, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


class RLMAgentDaemon:
    def __init__(self):
        self.sessions: dict[str, AgentSession] = {}
        self.lock = threading.Lock()

    def handle(self, method: str, params: dict[str, Any]) -> Any:
        handlers: dict[str, Callable[[dict[str, Any]], Any]] = {
            "ping": self.ping,
            "session/new": self.new_session,
            "session/list": self.list_sessions,
            "session/get": self.get_session,
            "session/prompt": self.prompt_session,
            "session/close": self.close_session,
            "session/events": self.session_events,
        }
        if method not in handlers:
            raise DaemonError(-32601, f"Unknown method: {method}")
        return handlers[method](params)

    def ping(self, params: dict[str, Any]) -> dict[str, Any]:
        return {"ok": True, "sessionCount": len(self.sessions)}

    def new_session(self, params: dict[str, Any]) -> dict[str, Any]:
        cwd = params.get("cwd")
        if not isinstance(cwd, str) or not cwd:
            cwd = os.getcwd()
        title = params.get("title")
        if title is not None and not isinstance(title, str):
            raise ValueError("title must be a string")
        config = session_config_from_rpc(params)
        session = AgentSession(cwd=cwd, config=config, title=title)
        with self.lock:
            self.sessions[session.session_id] = session
        return session.snapshot()

    def list_sessions(self, params: dict[str, Any]) -> dict[str, Any]:
        with self.lock:
            sessions = [session.snapshot() for session in self.sessions.values()]
        sessions.sort(key=lambda item: item["updatedAt"], reverse=True)
        return {"sessions": sessions, "nextCursor": None}

    def get_session(self, params: dict[str, Any]) -> dict[str, Any]:
        session = self.require_session(params)
        return {
            "session": session.snapshot(),
            "history": session.history(),
            "events": session.event_log(),
        }

    def prompt_session(self, params: dict[str, Any]) -> dict[str, Any]:
        session = self.require_session(params)
        prompt = params.get("prompt")
        if not isinstance(prompt, str):
            raise ValueError("prompt must be a string")
        return session.run_prompt(prompt)

    def close_session(self, params: dict[str, Any]) -> dict[str, Any]:
        session_id = self.require_session_id(params)
        with self.lock:
            session = self.sessions.pop(session_id, None)
        if session is None:
            raise KeyError(f"Unknown session: {session_id}")
        session.close()
        return {"sessionId": session_id}

    def session_events(self, params: dict[str, Any]) -> dict[str, Any]:
        session = self.require_session(params)
        after = params.get("after", 0)
        if not isinstance(after, int):
            raise ValueError("after must be an integer")
        events = session.event_log()
        return {"events": events[after:], "next": len(events)}

    def require_session(self, params: dict[str, Any]) -> AgentSession:
        session_id = self.require_session_id(params)
        with self.lock:
            session = self.sessions.get(session_id)
        if session is None:
            raise KeyError(f"Unknown session: {session_id}")
        return session

    def require_session_id(self, params: dict[str, Any]) -> str:
        session_id = params.get("sessionId")
        if not isinstance(session_id, str) or not session_id:
            raise ValueError("sessionId must be a non-empty string")
        return session_id


class AgentRPCHandler(socketserver.StreamRequestHandler):
    def handle(self) -> None:
        daemon = self.server.daemon
        while True:
            raw_line = self.rfile.readline()
            if not raw_line:
                return
            response = handle_rpc_line(daemon, raw_line, self.server.shutdown)
            self.wfile.write(json.dumps(response, separators=(",", ":")).encode("utf-8") + b"\n")


class ThreadedUnixServer(socketserver.ThreadingUnixStreamServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, server_address: str, daemon: RLMAgentDaemon):
        self.daemon = daemon
        super().__init__(server_address, AgentRPCHandler)


def handle_rpc_line(
    daemon: RLMAgentDaemon,
    raw_line: bytes,
    stop_callback: Callable[[], None] | None = None,
) -> dict[str, Any]:
    try:
        request = json.loads(raw_line.decode("utf-8"))
        if not isinstance(request, dict):
            raise DaemonError(-32600, "Request must be a JSON object")
        request_id = request.get("id")
        method = request.get("method")
        params = request.get("params", {})
        if not isinstance(method, str):
            raise DaemonError(-32600, "method must be a string")
        if not isinstance(params, dict):
            raise DaemonError(-32602, "params must be an object")
        if method == "daemon/stop":
            if stop_callback is not None:
                threading.Thread(target=stop_callback, daemon=True).start()
            result = {"ok": True}
        else:
            result = daemon.handle(method, params)
        return {"jsonrpc": JSONRPC_VERSION, "id": request_id, "result": result}
    except json.JSONDecodeError as exc:
        return rpc_error(None, -32700, f"Invalid JSON: {exc}")
    except DaemonError as exc:
        return rpc_error(request_id_from_line(raw_line), exc.code, exc.message)
    except Exception as exc:
        return rpc_error(request_id_from_line(raw_line), -32000, str(exc))


def request_id_from_line(raw_line: bytes) -> Any:
    try:
        request = json.loads(raw_line.decode("utf-8"))
    except json.JSONDecodeError:
        return None
    if isinstance(request, dict):
        return request.get("id")
    return None


def rpc_error(request_id: Any, code: int, message: str) -> dict[str, Any]:
    return {
        "jsonrpc": JSONRPC_VERSION,
        "id": request_id,
        "error": {
            "code": code,
            "message": message,
        },
    }


def socket_path_from_env(socket_path: str | None = None) -> str:
    if socket_path:
        return socket_path
    return os.environ.get(
        "RLM_AGENT_SOCKET",
        str(Path(tempfile.gettempdir()) / DEFAULT_SOCKET_NAME),
    )


def make_server(socket_path: str, daemon: RLMAgentDaemon | None = None) -> ThreadedUnixServer:
    path = Path(socket_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    remove_stale_socket(socket_path)
    return ThreadedUnixServer(socket_path, daemon or RLMAgentDaemon())


def remove_stale_socket(socket_path: str) -> None:
    path = Path(socket_path)
    if not path.exists():
        return
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.settimeout(0.2)
            sock.connect(socket_path)
    except OSError:
        path.unlink()
        return
    raise RuntimeError(f"Daemon is already listening on {socket_path}")


def serve(socket_path: str | None = None) -> None:
    resolved_socket_path = socket_path_from_env(socket_path)
    server = make_server(resolved_socket_path)
    try:
        server.serve_forever()
    finally:
        server.server_close()
        path = Path(resolved_socket_path)
        if path.exists():
            path.unlink()
