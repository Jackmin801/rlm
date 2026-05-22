from __future__ import annotations

import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, cast

from rlm.agent.store import SessionStore
from rlm.core.rlm import RLM
from rlm.core.types import ClientBackend, EnvironmentType, RLMChatCompletion, RLMIteration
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
        store: SessionStore | None = None,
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
        self.current_updates: list[dict[str, Any]] = []
        self.lock = threading.Lock()
        self.store = store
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
            on_iteration=self.record_iteration,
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
            self.current_updates = []
            self.append_turn("user", prompt)
            self.append_event("turn_started", {"prompt": prompt})
            self.persist_state("turn_started")

            if self.config.dry_run:
                response = f"[dry-run:{self.session_id}] {prompt}"
                completion = None
            else:
                if self.rlm is None:
                    raise RuntimeError("RLM session is not initialized")
                completion = self.rlm.completion(prompt)
                response = completion.response

            metadata = self.completion_metadata(completion)
            updates = self.current_updates or build_intermediate_updates(completion)
            if not self.current_updates:
                self.record_intermediate_updates(updates)
            self.append_turn("agent", response, metadata=metadata)
            self.append_event("turn_completed", {"response": response, "metadata": metadata})
            self.status = "idle"
            self.updated_at = time.time()
            self.persist_state("turn_completed")
            return {
                "session": self.snapshot(),
                "response": response,
                "metadata": metadata,
                "updates": updates,
            }
        except Exception as exc:
            self.status = "error"
            self.updated_at = time.time()
            self.append_event("turn_failed", {"error": str(exc), "errorType": type(exc).__name__})
            self.persist_state("turn_failed")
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
        self.persist_state("session_closed")

    def rename(self, title: str) -> None:
        if not title.strip():
            raise ValueError("title must not be empty")
        old_title = self.title
        self.title = title
        self.updated_at = time.time()
        self.append_event("session_renamed", {"oldTitle": old_title, "newTitle": title})
        self.persist_state("renamed")

    def copy_turns_from(self, source: AgentSession) -> None:
        self.turns = [
            AgentTurn(
                role=turn.role,
                content=turn.content,
                created_at=turn.created_at,
                metadata=turn.metadata.copy() if turn.metadata is not None else None,
            )
            for turn in source.turns
        ]
        self.updated_at = time.time()
        for turn in self.turns:
            self.persist_record(
                {
                    "type": "acp_message",
                    "role": turn.role,
                    "content": turn.content,
                    "metadata": turn.metadata,
                    "createdAt": turn.created_at,
                    "copiedFrom": source.session_id,
                }
            )
        self.persist_state("forked_history_loaded")

    def append_turn(
        self,
        role: str,
        content: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        turn = AgentTurn(
            role=role,
            content=content,
            created_at=time.time(),
            metadata=metadata,
        )
        self.turns.append(turn)
        self.persist_record(
            {
                "type": "acp_message",
                "role": turn.role,
                "content": turn.content,
                "metadata": turn.metadata,
                "createdAt": turn.created_at,
            }
        )

    def append_event(self, event_type: str, payload: dict[str, Any]) -> None:
        event = {
            "type": event_type,
            "createdAt": time.time(),
            "payload": payload,
        }
        self.events.append(event)
        self.persist_record(
            {
                "type": "event",
                "event": event,
            }
        )

    def persist_action(self, action: str, payload: dict[str, Any]) -> None:
        self.persist_record(
            {
                "type": "action",
                "action": action,
                "payload": payload,
                "state": self.snapshot(),
            }
        )

    def persist_state(self, reason: str) -> None:
        self.persist_record(
            {
                "type": "state",
                "reason": reason,
                "state": self.snapshot(),
            }
        )

    def persist_record(self, record: dict[str, Any]) -> None:
        if self.store is None:
            return
        self.store.append_session_record(self.session_id, record)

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

    def record_iteration(self, depth: int, iteration_num: int, iteration: RLMIteration) -> None:
        updates = build_iteration_updates(iteration.to_dict(), iteration_num)
        for update in updates:
            update["depth"] = depth
        self.record_intermediate_updates(updates)

    def record_intermediate_updates(self, updates: list[dict[str, Any]]) -> None:
        for update in updates:
            self.current_updates.append(update)
            self.append_event("intermediate_output", update)
            self.persist_record(
                {
                    "type": "intermediate",
                    "update": update,
                }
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


def build_intermediate_updates(completion: RLMChatCompletion | None) -> list[dict[str, Any]]:
    if completion is None or completion.metadata is None:
        return []
    trajectory = completion.metadata
    if not isinstance(trajectory, dict):
        return []
    iterations = trajectory.get("iterations", [])
    if not isinstance(iterations, list):
        return []

    updates: list[dict[str, Any]] = []
    for fallback_index, iteration in enumerate(iterations, start=1):
        if not isinstance(iteration, dict):
            continue
        iteration_num = iteration.get("iteration", fallback_index)
        updates.extend(build_iteration_updates(iteration, iteration_num))
    return updates


def build_iteration_updates(
    iteration: dict[str, Any],
    iteration_num: Any,
) -> list[dict[str, Any]]:
    updates: list[dict[str, Any]] = []
    response = iteration.get("response")
    if isinstance(response, str) and response.strip():
        updates.append(
            {
                "type": "model_output",
                "title": f"RLM iteration {iteration_num}",
                "iteration": iteration_num,
                "content": response,
            }
        )

    code_blocks = iteration.get("code_blocks", [])
    if not isinstance(code_blocks, list):
        return updates
    for block_index, code_block in enumerate(code_blocks, start=1):
        if not isinstance(code_block, dict):
            continue
        add_code_block_updates(updates, iteration_num, block_index, code_block)
    return updates


def add_code_block_updates(
    updates: list[dict[str, Any]],
    iteration_num: Any,
    block_index: int,
    code_block: dict[str, Any],
) -> None:
    code = code_block.get("code")
    if isinstance(code, str) and code.strip():
        updates.append(
            {
                "type": "code",
                "title": f"RLM code {iteration_num}.{block_index}",
                "iteration": iteration_num,
                "block": block_index,
                "content": code,
            }
        )

    result = code_block.get("result")
    if not isinstance(result, dict):
        return
    stdout = result.get("stdout")
    if isinstance(stdout, str) and stdout:
        updates.append(
            {
                "type": "stdout",
                "title": f"stdout {iteration_num}.{block_index}",
                "iteration": iteration_num,
                "block": block_index,
                "content": stdout,
            }
        )
    stderr = result.get("stderr")
    if isinstance(stderr, str) and stderr:
        updates.append(
            {
                "type": "stderr",
                "title": f"stderr {iteration_num}.{block_index}",
                "iteration": iteration_num,
                "block": block_index,
                "content": stderr,
            }
        )
    rlm_calls = result.get("rlm_calls", [])
    if isinstance(rlm_calls, list):
        for call_index, call in enumerate(rlm_calls, start=1):
            if not isinstance(call, dict):
                continue
            response = call.get("response")
            if not isinstance(response, str) or not response.strip():
                continue
            updates.append(
                {
                    "type": "subcall",
                    "title": f"recursive call {iteration_num}.{block_index}.{call_index}",
                    "iteration": iteration_num,
                    "block": block_index,
                    "call": call_index,
                    "model": call.get("root_model"),
                    "prompt": call.get("prompt"),
                    "content": response,
                }
            )
    final_answer = result.get("final_answer")
    if isinstance(final_answer, str) and final_answer:
        updates.append(
            {
                "type": "final_signal",
                "title": f"answer signal {iteration_num}.{block_index}",
                "iteration": iteration_num,
                "block": block_index,
                "content": final_answer,
            }
        )
