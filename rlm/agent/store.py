from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any

DEFAULT_AGENT_HOME = "~/.rlm-agent"
DEFAULT_SESSIONS_DIR_NAME = "sessions"
DAEMON_LOG_NAME = "_daemon.jsonl"


class SessionStore:
    def __init__(self, sessions_dir: str | Path | None = None):
        self.sessions_dir = resolve_sessions_dir(sessions_dir)
        self.sessions_dir.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()

    def session_path(self, session_id: str) -> Path:
        return self.sessions_dir / f"{session_id}.jsonl"

    def append_session_record(self, session_id: str, record: dict[str, Any]) -> None:
        self.append_jsonl(self.session_path(session_id), record)

    def append_daemon_record(self, record: dict[str, Any]) -> None:
        self.append_jsonl(self.sessions_dir / DAEMON_LOG_NAME, record)

    def append_jsonl(self, path: Path, record: dict[str, Any]) -> None:
        payload = {
            "timestamp": time.time(),
            **record,
        }
        with self.lock, path.open("a", encoding="utf-8") as file:
            json.dump(payload, file, default=json_default, separators=(",", ":"))
            file.write("\n")


def resolve_sessions_dir(sessions_dir: str | Path | None = None) -> Path:
    if sessions_dir is not None:
        return Path(sessions_dir).expanduser()
    env_sessions_dir = os.environ.get("RLM_AGENT_SESSIONS_DIR")
    if env_sessions_dir:
        return Path(env_sessions_dir).expanduser()
    agent_home = Path(os.environ.get("RLM_AGENT_HOME", DEFAULT_AGENT_HOME)).expanduser()
    return agent_home / DEFAULT_SESSIONS_DIR_NAME


def json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    try:
        return repr(value)
    except Exception:
        return f"<{type(value).__name__}>"
