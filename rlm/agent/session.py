from __future__ import annotations

import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, cast

from rlm.core.rlm import RLM
from rlm.core.types import ClientBackend, EnvironmentType, RLMChatCompletion
from rlm.logger import RLMLogger

DEFAULT_BACKEND: ClientBackend = "openai"
DEFAULT_ENVIRONMENT: EnvironmentType = "local"
DEFAULT_MODEL = "gpt-5-nano"


@dataclass
class AgentSessionConfig:
    backend: ClientBackend = DEFAULT_BACKEND
    model_name: str = DEFAULT_MODEL
    backend_kwargs: dict[str, Any] = field(default_factory=dict)
    environment: EnvironmentType = DEFAULT_ENVIRONMENT
    environment_kwargs: dict[str, Any] = field(default_factory=dict)
    max_depth: int = 1
    max_iterations: int = 30
    max_budget: float | None = None
    max_timeout: float | None = None
    max_tokens: int | None = None
    max_errors: int | None = None
    verbose: bool = False
    dry_run: bool = False

    def normalized_backend_kwargs(self) -> dict[str, Any]:
        kwargs = self.backend_kwargs.copy()
        kwargs.setdefault("model_name", self.model_name)
        return kwargs

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> AgentSessionConfig:
        if data is None:
            return cls()
        config = cls()
        for key, value in data.items():
            if hasattr(config, key):
                setattr(config, key, value)
        return config


@dataclass
class AgentTurn:
    role: str
    content: str
    created_at: float
    metadata: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "role": self.role,
            "content": self.content,
            "createdAt": self.created_at,
        }
        if self.metadata is not None:
            data["metadata"] = self.metadata
        return data


class AgentSession:
    def __init__(
        self,
        cwd: str,
        config: AgentSessionConfig,
        title: str | None = None,
        session_id: str | None = None,
    ):
        self.session_id = session_id or f"sess_{uuid.uuid4().hex[:12]}"
        self.cwd = str(Path(cwd).resolve())
        self.config = config
        self.title = title or Path(self.cwd).name or self.session_id
        self.created_at = time.time()
        self.updated_at = self.created_at
        self.status = "idle"
        self.turns: list[AgentTurn] = []
        self.events: list[dict[str, Any]] = []
        self.lock = threading.Lock()
        self.logger = RLMLogger()
        self.rlm = self.create_rlm()

    def create_rlm(self) -> RLM | None:
        if self.config.dry_run:
            return None
        return RLM(
            backend=self.config.backend,
            backend_kwargs=self.config.normalized_backend_kwargs(),
            environment=self.config.environment,
            environment_kwargs=self.config.environment_kwargs.copy(),
            max_depth=self.config.max_depth,
            max_iterations=self.config.max_iterations,
            max_budget=self.config.max_budget,
            max_timeout=self.config.max_timeout,
            max_tokens=self.config.max_tokens,
            max_errors=self.config.max_errors,
            logger=self.logger,
            verbose=self.config.verbose,
            persistent=True,
            on_iteration_start=self.record_iteration_start,
            on_iteration_complete=self.record_iteration_complete,
            on_subcall_start=self.record_subcall_start,
            on_subcall_complete=self.record_subcall_complete,
        )

    def snapshot(self) -> dict[str, Any]:
        return {
            "sessionId": self.session_id,
            "cwd": self.cwd,
            "title": self.title,
            "status": self.status,
            "createdAt": self.created_at,
            "updatedAt": self.updated_at,
            "config": self.config.to_dict(),
            "turnCount": len(self.turns),
        }

    def history(self) -> list[dict[str, Any]]:
        return [turn.to_dict() for turn in self.turns]

    def event_log(self) -> list[dict[str, Any]]:
        return list(self.events)

    def run_prompt(self, prompt: str) -> dict[str, Any]:
        if not prompt.strip():
            raise ValueError("Prompt must not be empty")
        acquired = self.lock.acquire(blocking=False)
        if not acquired:
            raise RuntimeError(f"Session {self.session_id} is already running a prompt")

        try:
            self.status = "running"
            self.updated_at = time.time()
            self.append_turn("user", prompt)
            self.append_event("turn_started", {"prompt": prompt})

            if self.config.dry_run:
                response = f"[dry-run:{self.session_id}] {prompt}"
                completion = None
            else:
                if self.rlm is None:
                    raise RuntimeError("RLM session is not initialized")
                completion = self.rlm.completion(prompt)
                response = completion.response

            metadata = self.completion_metadata(completion)
            self.append_turn("agent", response, metadata=metadata)
            self.append_event("turn_completed", {"response": response, "metadata": metadata})
            self.status = "idle"
            self.updated_at = time.time()
            return {
                "session": self.snapshot(),
                "response": response,
                "metadata": metadata,
            }
        except Exception as exc:
            self.status = "error"
            self.updated_at = time.time()
            self.append_event("turn_failed", {"error": str(exc), "errorType": type(exc).__name__})
            raise
        finally:
            self.lock.release()

    def completion_metadata(self, completion: RLMChatCompletion | None) -> dict[str, Any]:
        if completion is None:
            return {
                "rootModel": self.config.model_name,
                "usageSummary": {},
                "executionTime": 0.0,
            }
        return {
            "rootModel": completion.root_model,
            "usageSummary": completion.usage_summary.to_dict(),
            "executionTime": completion.execution_time,
            "trajectory": completion.metadata,
        }

    def close(self) -> None:
        if self.rlm is not None:
            self.rlm.close()
        self.status = "closed"
        self.updated_at = time.time()
        self.append_event("session_closed", {})

    def append_turn(
        self,
        role: str,
        content: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.turns.append(
            AgentTurn(
                role=role,
                content=content,
                created_at=time.time(),
                metadata=metadata,
            )
        )

    def append_event(self, event_type: str, payload: dict[str, Any]) -> None:
        self.events.append(
            {
                "type": event_type,
                "createdAt": time.time(),
                "payload": payload,
            }
        )

    def record_iteration_start(self, depth: int, iteration_num: int) -> None:
        self.append_event(
            "iteration_started",
            {
                "depth": depth,
                "iteration": iteration_num,
            },
        )

    def record_iteration_complete(self, depth: int, iteration_num: int, duration: float) -> None:
        self.append_event(
            "iteration_completed",
            {
                "depth": depth,
                "iteration": iteration_num,
                "duration": duration,
            },
        )

    def record_subcall_start(self, depth: int, model: str, prompt_preview: str) -> None:
        self.append_event(
            "subcall_started",
            {
                "depth": depth,
                "model": model,
                "promptPreview": prompt_preview,
            },
        )

    def record_subcall_complete(
        self,
        depth: int,
        model: str,
        duration: float,
        error_or_none: str | None,
    ) -> None:
        payload: dict[str, Any] = {
            "depth": depth,
            "model": model,
            "duration": duration,
        }
        if error_or_none is not None:
            payload["error"] = error_or_none
        self.append_event("subcall_completed", payload)


def session_config_from_rpc(params: dict[str, Any]) -> AgentSessionConfig:
    raw_config = cast(dict[str, Any] | None, params.get("config"))
    return AgentSessionConfig.from_dict(raw_config)
