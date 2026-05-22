from __future__ import annotations

import importlib.metadata
import json
import sys
import threading
import time
import uuid
from typing import Any, TextIO

from rlm.agent.client import AgentClientError, AgentDaemonClient
from rlm.agent.updates import format_update_for_text

ACP_PROTOCOL_VERSION = 1


class ACPStdioServer:
    def __init__(
        self,
        client: AgentDaemonClient,
        stdin: TextIO | None = None,
        stdout: TextIO | None = None,
        stderr: TextIO | None = None,
    ):
        self.client = client
        self.stdin = stdin or sys.stdin
        self.stdout = stdout or sys.stdout
        self.stderr = stderr or sys.stderr
        self.attachments: dict[str, str] = {}

    def run(self) -> None:
        for line in self.stdin:
            if not line.strip():
                continue
            self.handle_line(line)

    def handle_line(self, line: str) -> None:
        try:
            request = json.loads(line)
            if not isinstance(request, dict):
                raise ValueError("ACP message must be a JSON object")
            method = request.get("method")
            if not isinstance(method, str):
                raise ValueError("ACP message method must be a string")
            if "id" not in request:
                self.handle_notification(method, request.get("params", {}))
                return
            result = self.handle_request(method, request.get("params", {}))
            self.send_response(request.get("id"), result)
        except Exception as exc:
            request_id = request.get("id") if isinstance(locals().get("request"), dict) else None
            self.send_error(request_id, -32000, str(exc))

    def handle_request(self, method: str, params: Any) -> Any:
        if not isinstance(params, dict):
            raise ValueError("ACP params must be an object")
        if method == "initialize":
            return self.initialize(params)
        if method == "session/new":
            return self.new_session(params)
        if method == "session/list":
            return self.list_sessions(params)
        if method == "session/load":
            return self.load_session(params, replay=True)
        if method == "session/resume":
            return self.load_session(params, replay=False)
        if method == "session/close":
            return self.close_session(params)
        if method == "session/prompt":
            return self.prompt_session(params)
        raise ValueError(f"Unsupported ACP method: {method}")

    def handle_notification(self, method: str, params: Any) -> None:
        if method == "session/cancel":
            return
        print(f"unsupported ACP notification: {method}", file=self.stderr)

    def initialize(self, params: dict[str, Any]) -> dict[str, Any]:
        requested_version = params.get("protocolVersion", ACP_PROTOCOL_VERSION)
        protocol_version = ACP_PROTOCOL_VERSION
        if isinstance(requested_version, int):
            protocol_version = min(requested_version, ACP_PROTOCOL_VERSION)
        return {
            "protocolVersion": protocol_version,
            "agentCapabilities": {
                "loadSession": True,
                "promptCapabilities": {
                    "image": False,
                    "audio": False,
                    "embeddedContext": True,
                },
                "mcpCapabilities": {
                    "http": False,
                    "sse": False,
                },
                "sessionCapabilities": {
                    "list": {},
                    "resume": {},
                    "close": {},
                },
                "_meta": {
                    "rlmAgent": {
                        "daemonSocket": self.client.socket_path,
                    }
                },
            },
            "agentInfo": {
                "name": "rlm-agent",
                "title": "RLM Agent",
                "version": package_version(),
            },
            "authMethods": [],
        }

    def new_session(self, params: dict[str, Any]) -> dict[str, Any]:
        daemon_params = {
            "cwd": params.get("cwd"),
            "title": params.get("title"),
            "config": params.get("_meta", {}).get("rlmConfig", {})
            if isinstance(params.get("_meta"), dict)
            else {},
        }
        session = self.client.request("session/new", daemon_params)
        return {"sessionId": session["sessionId"]}

    def list_sessions(self, params: dict[str, Any]) -> dict[str, Any]:
        return self.client.request("session/list", {})

    def load_session(self, params: dict[str, Any], replay: bool) -> dict[str, Any]:
        session_id = require_string(params, "sessionId")
        attachment_id = self.attachments.setdefault(
            session_id,
            f"acp_{uuid.uuid4().hex[:12]}",
        )
        result = self.client.request(
            "session/attach",
            {
                "sessionId": session_id,
                "attachmentId": attachment_id,
            },
        )
        if replay:
            for turn in result.get("history", []):
                role = turn.get("role")
                if role == "user":
                    update_type = "user_message_chunk"
                else:
                    update_type = "agent_message_chunk"
                self.send_session_update(
                    session_id,
                    {
                        "sessionUpdate": update_type,
                        "content": {
                            "type": "text",
                            "text": turn.get("content", ""),
                        },
                    },
                )
        return {}

    def close_session(self, params: dict[str, Any]) -> dict[str, Any]:
        session_id = require_string(params, "sessionId")
        self.client.request("session/kill", {"sessionId": session_id})
        self.attachments.pop(session_id, None)
        return {}

    def prompt_session(self, params: dict[str, Any]) -> dict[str, Any]:
        session_id = require_string(params, "sessionId")
        prompt = extract_prompt_text(params.get("prompt"))
        self.send_session_update(
            session_id,
            {
                "sessionUpdate": "user_message_chunk",
                "content": {
                    "type": "text",
                    "text": prompt,
                },
            },
        )
        tool_call_id = f"call_{uuid.uuid4().hex[:12]}"
        self.send_session_update(
            session_id,
            {
                "sessionUpdate": "tool_call",
                "toolCallId": tool_call_id,
                "title": "RLM completion",
                "kind": "other",
                "status": "pending",
            },
        )
        self.send_session_update(
            session_id,
            {
                "sessionUpdate": "tool_call_update",
                "toolCallId": tool_call_id,
                "status": "in_progress",
            },
        )

        try:
            result = self.run_prompt_with_streaming_updates(
                session_id,
                prompt,
                tool_call_id,
            )
        except AgentClientError as exc:
            self.send_session_update(
                session_id,
                {
                    "sessionUpdate": "tool_call_update",
                    "toolCallId": tool_call_id,
                    "status": "failed",
                    "content": [
                        {
                            "type": "content",
                            "content": {
                                "type": "text",
                                "text": str(exc),
                            },
                        }
                    ],
                },
            )
            raise

        response = result["response"]
        self.send_session_update(
            session_id,
            {
                "sessionUpdate": "tool_call_update",
                "toolCallId": tool_call_id,
                "status": "completed",
                "content": [
                    {
                        "type": "content",
                        "content": {
                            "type": "text",
                            "text": "RLM turn completed.",
                        },
                    }
                ],
                "rawOutput": result.get("metadata", {}),
            },
        )
        self.send_session_update(
            session_id,
            {
                "sessionUpdate": "agent_message_chunk",
                "content": {
                    "type": "text",
                    "text": response,
                },
            },
        )
        return {"stopReason": "end_turn"}

    def run_prompt_with_streaming_updates(
        self,
        session_id: str,
        prompt: str,
        tool_call_id: str,
    ) -> dict[str, Any]:
        cursor = self.client.request("session/events", {"sessionId": session_id, "after": 0})[
            "next"
        ]
        result_box: dict[str, Any] = {}
        error_box: dict[str, Exception] = {}

        def run_prompt() -> None:
            try:
                result_box["result"] = self.client.request(
                    "session/prompt",
                    {
                        "sessionId": session_id,
                        "prompt": prompt,
                    },
                )
            except Exception as exc:
                error_box["error"] = exc

        worker = threading.Thread(target=run_prompt, daemon=True)
        worker.start()
        while worker.is_alive():
            cursor = self.emit_new_intermediate_events(session_id, tool_call_id, cursor)
            time.sleep(0.1)
        worker.join()
        self.emit_new_intermediate_events(session_id, tool_call_id, cursor)
        if "error" in error_box:
            raise error_box["error"]
        return result_box["result"]

    def emit_new_intermediate_events(
        self,
        session_id: str,
        tool_call_id: str,
        cursor: int,
    ) -> int:
        result = self.client.request("session/events", {"sessionId": session_id, "after": cursor})
        for event in result["events"]:
            if event.get("type") != "intermediate_output":
                continue
            update = event["payload"]
            self.send_session_update(
                session_id,
                {
                    "sessionUpdate": "tool_call_update",
                    "toolCallId": tool_call_id,
                    "status": "in_progress",
                    "content": [
                        {
                            "type": "content",
                            "content": {
                                "type": "text",
                                "text": format_update_for_text(update).strip(),
                            },
                        }
                    ],
                    "rawOutput": update,
                },
            )
        return result["next"]

    def send_session_update(self, session_id: str, update: dict[str, Any]) -> None:
        self.send_notification(
            "session/update",
            {
                "sessionId": session_id,
                "update": update,
            },
        )

    def send_notification(self, method: str, params: dict[str, Any]) -> None:
        self.write_json(
            {
                "jsonrpc": "2.0",
                "method": method,
                "params": params,
            }
        )

    def send_response(self, request_id: Any, result: Any) -> None:
        self.write_json(
            {
                "jsonrpc": "2.0",
                "id": request_id,
                "result": result,
            }
        )

    def send_error(self, request_id: Any, code: int, message: str) -> None:
        self.write_json(
            {
                "jsonrpc": "2.0",
                "id": request_id,
                "error": {
                    "code": code,
                    "message": message,
                },
            }
        )

    def write_json(self, payload: dict[str, Any]) -> None:
        self.stdout.write(json.dumps(payload, separators=(",", ":")) + "\n")
        self.stdout.flush()


def extract_prompt_text(prompt: Any) -> str:
    if isinstance(prompt, str):
        return prompt
    if not isinstance(prompt, list):
        raise ValueError("prompt must be a string or a list of ACP content blocks")
    text_parts: list[str] = []
    for block in prompt:
        if not isinstance(block, dict):
            raise ValueError("prompt content block must be an object")
        block_type = block.get("type")
        if block_type == "text":
            text = block.get("text")
            if not isinstance(text, str):
                raise ValueError("text content block must contain text")
            text_parts.append(text)
        elif block_type == "resource":
            resource = block.get("resource")
            if isinstance(resource, dict) and isinstance(resource.get("text"), str):
                uri = resource.get("uri", "resource")
                text_parts.append(f"\n\n[{uri}]\n{resource['text']}")
            else:
                text_parts.append(f"\n\n[resource omitted: {resource}]")
        elif block_type == "resource_link":
            text_parts.append(f"\n\n[resource link: {block.get('uri', block)}]")
        else:
            raise ValueError(f"Unsupported ACP prompt content block type: {block_type}")
    return "\n".join(text_parts).strip()


def require_string(params: dict[str, Any], key: str) -> str:
    value = params.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"{key} must be a non-empty string")
    return value


def package_version() -> str:
    try:
        return importlib.metadata.version("rlms")
    except importlib.metadata.PackageNotFoundError:
        return "0.0.0"
