from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import threading
import time
import uuid
from typing import Any

from rlm.agent.acp import ACPStdioServer
from rlm.agent.client import AgentClientError, AgentDaemonClient
from rlm.agent.daemon import serve, socket_path_from_env
from rlm.agent.session import (
    DEFAULT_BACKEND,
    DEFAULT_ENVIRONMENT,
    DEFAULT_MODEL,
    AgentSessionConfig,
)
from rlm.agent.updates import format_update_for_text


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command is None:
            return create_and_attach(args)
        return args.func(args)
    except AgentClientError as exc:
        print(str(exc), file=sys.stderr)
        return 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rlm-agent",
        description="Prototype daemon and ACP frontend for persistent RLM sessions.",
    )
    parser.add_argument("--socket", help="Unix socket path for the RLM agent daemon")
    add_session_config_args(parser)
    parser.add_argument("--cwd", default=os.getcwd(), help=argparse.SUPPRESS)
    parser.add_argument("--title", help=argparse.SUPPRESS)
    subparsers = parser.add_subparsers(dest="command")

    daemon_parser = subparsers.add_parser("daemon", help="Manage the local daemon")
    daemon_subparsers = daemon_parser.add_subparsers(dest="daemon_command", required=True)
    daemon_start = daemon_subparsers.add_parser("start", help="Run the daemon in the foreground")
    daemon_start.set_defaults(func=daemon_start_command)
    daemon_status = daemon_subparsers.add_parser(
        "status", help="Check whether the daemon is reachable"
    )
    daemon_status.set_defaults(func=daemon_status_command)
    daemon_stop = daemon_subparsers.add_parser("stop", help="Stop the daemon")
    daemon_stop.set_defaults(func=daemon_stop_command)

    new_parser = subparsers.add_parser("new", help="Create a new daemon-owned RLM session")
    add_session_config_args(new_parser)
    new_parser.add_argument("--cwd", default=os.getcwd(), help="Working directory for the session")
    new_parser.add_argument("--title", help="Human-readable title")
    new_parser.set_defaults(func=new_command)

    list_parser = subparsers.add_parser("list", help="List active daemon sessions")
    list_parser.set_defaults(func=list_command)

    attach_parser = subparsers.add_parser("attach", help="Attach an interactive prompt loop")
    attach_parser.add_argument("session_id")
    attach_parser.set_defaults(func=attach_command)

    detach_parser = subparsers.add_parser("detach", help="Detach frontend state from a session")
    detach_parser.add_argument("session_id")
    detach_parser.add_argument("--attachment-id")
    detach_parser.set_defaults(func=detach_command)

    rename_parser = subparsers.add_parser("rename", help="Rename a session")
    rename_parser.add_argument("session_id")
    rename_parser.add_argument("title")
    rename_parser.set_defaults(func=rename_command)

    fork_parser = subparsers.add_parser("fork", help="Fork a session conversation")
    fork_parser.add_argument("session_id")
    fork_parser.add_argument("--title")
    fork_parser.set_defaults(func=fork_command)

    kill_parser = subparsers.add_parser("kill", help="Kill a daemon session")
    kill_parser.add_argument("session_id")
    kill_parser.set_defaults(func=kill_command)

    acp_parser = subparsers.add_parser("acp", help="Run an ACP stdio bridge backed by the daemon")
    acp_parser.set_defaults(func=acp_command)

    return parser


def add_session_config_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--backend", default=DEFAULT_BACKEND)
    parser.add_argument("--model", default=os.environ.get("RLM_AGENT_MODEL", DEFAULT_MODEL))
    parser.add_argument(
        "--backend-kwargs", default="{}", help="JSON object passed to the LM client"
    )
    parser.add_argument("--environment", default=DEFAULT_ENVIRONMENT)
    parser.add_argument(
        "--environment-kwargs",
        default="{}",
        help="JSON object passed to the RLM environment",
    )
    parser.add_argument("--max-depth", type=int, default=1)
    parser.add_argument("--max-iterations", type=int, default=30)
    parser.add_argument("--max-budget", type=float)
    parser.add_argument("--max-timeout", type=float)
    parser.add_argument("--max-tokens", type=int)
    parser.add_argument("--max-errors", type=int)
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Exercise daemon/ACP plumbing without calling an LM",
    )


def daemon_start_command(args: argparse.Namespace) -> int:
    configure_logging()
    socket_path = socket_path_from_env(args.socket)
    print(f"RLM agent daemon listening on {socket_path}")
    try:
        serve(socket_path)
    except KeyboardInterrupt:
        print("\nRLM agent daemon stopped", file=sys.stderr)
    return 0


def daemon_status_command(args: argparse.Namespace) -> int:
    result = client_from_args(args).request("ping")
    print(f"ok sessionCount={result['sessionCount']}")
    return 0


def daemon_stop_command(args: argparse.Namespace) -> int:
    client_from_args(args).request("daemon/stop")
    print("stopped")
    return 0


def new_command(args: argparse.Namespace) -> int:
    session = create_session(args)
    print(session["sessionId"])
    return 0


def list_command(args: argparse.Namespace) -> int:
    result = client_from_args(args).request("session/list")
    sessions = result["sessions"]
    if not sessions:
        print("No active sessions")
        return 0
    for session in sessions:
        print(
            f"{session['sessionId']}\t{session['status']}\t"
            f"{session['turnCount']} turns\t{session['title']}\t{session['cwd']}"
        )
    return 0


def attach_command(args: argparse.Namespace) -> int:
    attach(args, args.session_id)
    return 0


def detach_command(args: argparse.Namespace) -> int:
    params: dict[str, Any] = {"sessionId": args.session_id}
    if args.attachment_id:
        params["attachmentId"] = args.attachment_id
    client_from_args(args).request("session/detach", params)
    print(args.session_id)
    return 0


def rename_command(args: argparse.Namespace) -> int:
    session = client_from_args(args).request(
        "session/rename",
        {
            "sessionId": args.session_id,
            "title": args.title,
        },
    )
    print(f"{session['sessionId']}\t{session['title']}")
    return 0


def fork_command(args: argparse.Namespace) -> int:
    params: dict[str, Any] = {"sessionId": args.session_id}
    if args.title:
        params["title"] = args.title
    session = client_from_args(args).request("session/fork", params)
    print(session["sessionId"])
    return 0


def kill_command(args: argparse.Namespace) -> int:
    client_from_args(args).request("session/kill", {"sessionId": args.session_id})
    print(args.session_id)
    return 0


def acp_command(args: argparse.Namespace) -> int:
    ACPStdioServer(client_from_args(args)).run()
    return 0


def create_and_attach(args: argparse.Namespace) -> int:
    session = create_session(args)
    print(f"Created {session['sessionId']}")
    attach(args, session["sessionId"])
    return 0


def create_session(args: argparse.Namespace) -> dict[str, Any]:
    config = AgentSessionConfig(
        backend=getattr(args, "backend", DEFAULT_BACKEND),
        model_name=getattr(args, "model", os.environ.get("RLM_AGENT_MODEL", DEFAULT_MODEL)),
        backend_kwargs=parse_json_object(
            getattr(args, "backend_kwargs", "{}"),
            "backend-kwargs",
        ),
        environment=getattr(args, "environment", DEFAULT_ENVIRONMENT),
        environment_kwargs=parse_json_object(
            getattr(args, "environment_kwargs", "{}"),
            "environment-kwargs",
        ),
        max_depth=getattr(args, "max_depth", 1),
        max_iterations=getattr(args, "max_iterations", 30),
        max_budget=getattr(args, "max_budget", None),
        max_timeout=getattr(args, "max_timeout", None),
        max_tokens=getattr(args, "max_tokens", None),
        max_errors=getattr(args, "max_errors", None),
        verbose=getattr(args, "verbose", False),
        dry_run=getattr(args, "dry_run", False),
    )
    return client_from_args(args).request(
        "session/new",
        {
            "cwd": getattr(args, "cwd", os.getcwd()),
            "title": getattr(args, "title", None),
            "config": config.to_dict(),
        },
    )


def attach(args: argparse.Namespace, session_id: str) -> None:
    client = client_from_args(args)
    attachment_id = f"cli_{os.getpid()}_{uuid.uuid4().hex[:8]}"
    result = client.request(
        "session/attach",
        {
            "sessionId": session_id,
            "attachmentId": attachment_id,
        },
    )
    session = result["session"]
    print(f"Attached {session_id} ({session['status']})")
    for turn in result["history"]:
        role = turn["role"]
        print(f"\n{role}> {turn['content']}")

    try:
        while True:
            try:
                prompt = input("\nrlm> ").strip()
            except EOFError:
                print()
                return
            if prompt in {":q", ":quit", ":detach", "exit", "quit"}:
                return
            if prompt == ":history":
                history = client.request("session/get", {"sessionId": session_id})["history"]
                for turn in history:
                    print(f"\n{turn['role']}> {turn['content']}")
                continue
            if not prompt:
                continue
            result = run_prompt_with_streaming_updates(
                client,
                session_id,
                prompt,
                lambda update: print(format_update_for_text(update)),
            )
            print(f"\nagent> {result['response']}")
    finally:
        client.request(
            "session/detach",
            {
                "sessionId": session_id,
                "attachmentId": attachment_id,
            },
        )


def client_from_args(args: argparse.Namespace) -> AgentDaemonClient:
    return AgentDaemonClient(args.socket)


def run_prompt_with_streaming_updates(
    client: AgentDaemonClient,
    session_id: str,
    prompt: str,
    emit_update,
) -> dict[str, Any]:
    cursor = client.request("session/events", {"sessionId": session_id, "after": 0})["next"]
    result_box: dict[str, Any] = {}
    error_box: dict[str, Exception] = {}

    def run_prompt() -> None:
        try:
            result_box["result"] = client.request(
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
        cursor = emit_new_intermediate_events(client, session_id, cursor, emit_update)
        time.sleep(0.1)
    worker.join()
    emit_new_intermediate_events(client, session_id, cursor, emit_update)
    if "error" in error_box:
        raise error_box["error"]
    return result_box["result"]


def emit_new_intermediate_events(
    client: AgentDaemonClient,
    session_id: str,
    cursor: int,
    emit_update,
) -> int:
    result = client.request("session/events", {"sessionId": session_id, "after": cursor})
    for event in result["events"]:
        if event.get("type") == "intermediate_output":
            emit_update(event["payload"])
    return result["next"]


def parse_json_object(raw: str, name: str) -> dict[str, Any]:
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise AgentClientError(f"{name} must be valid JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise AgentClientError(f"{name} must be a JSON object")
    return value


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )


if __name__ == "__main__":
    raise SystemExit(main())
