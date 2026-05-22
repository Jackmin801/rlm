from __future__ import annotations

import json
import socket
from typing import Any

from rlm.agent.daemon import JSONRPC_VERSION, socket_path_from_env


class AgentClientError(Exception):
    pass


class AgentDaemonClient:
    def __init__(self, socket_path: str | None = None):
        self.socket_path = socket_path_from_env(socket_path)
        self.next_id = 1

    def request(self, method: str, params: dict[str, Any] | None = None) -> Any:
        request_id = self.next_id
        self.next_id += 1
        payload = {
            "jsonrpc": JSONRPC_VERSION,
            "id": request_id,
            "method": method,
            "params": params or {},
        }
        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
                sock.connect(self.socket_path)
                line = json.dumps(payload, separators=(",", ":")).encode("utf-8") + b"\n"
                sock.sendall(line)
                response_line = read_line(sock)
        except OSError as exc:
            raise AgentClientError(
                f"Could not connect to RLM agent daemon at {self.socket_path}: {exc}"
            ) from exc

        response = json.loads(response_line.decode("utf-8"))
        if "error" in response:
            error = response["error"]
            if isinstance(error, dict):
                message = error.get("message", "unknown daemon error")
            else:
                message = str(error)
            raise AgentClientError(str(message))
        return response.get("result")


def read_line(sock: socket.socket) -> bytes:
    chunks: list[bytes] = []
    while True:
        chunk = sock.recv(4096)
        if not chunk:
            break
        chunks.append(chunk)
        if b"\n" in chunk:
            break
    if not chunks:
        raise AgentClientError("Daemon closed the connection without a response")
    return b"".join(chunks).split(b"\n", 1)[0]
