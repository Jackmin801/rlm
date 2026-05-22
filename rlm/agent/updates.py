from __future__ import annotations

from typing import Any


def format_update_for_text(update: dict[str, Any]) -> str:
    update_type = update.get("type", "update")
    title = update.get("title", update_type)
    content = update.get("content", "")
    if update_type == "code":
        return f"\n{title}>\n```python\n{content}\n```"
    if update_type == "subcall":
        model = update.get("model", "unknown")
        return f"\n{title} ({model})>\n{content}"
    return f"\n{title}>\n{content}"
