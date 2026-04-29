from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _strip_line_comments(text: str) -> str:
    """Strip // comments while preserving content inside JSON strings."""
    out = []
    in_string = False
    escaped = False
    i = 0
    n = len(text)

    while i < n:
        ch = text[i]

        if escaped:
            out.append(ch)
            escaped = False
            i += 1
            continue

        if ch == "\\" and in_string:
            out.append(ch)
            escaped = True
            i += 1
            continue

        if ch == '"':
            in_string = not in_string
            out.append(ch)
            i += 1
            continue

        if not in_string and ch == "/" and i + 1 < n and text[i + 1] == "/":
            while i < n and text[i] not in ("\n", "\r"):
                i += 1
            continue

        out.append(ch)
        i += 1

    return "".join(out)


def load_json_or_jsonc(path: str | Path) -> Any:
    # `utf-8-sig` transparently handles files with BOM from mixed tooling.
    raw = Path(path).read_text(encoding="utf-8-sig")
    return json.loads(_strip_line_comments(raw))


def dump_json(path: str | Path, data: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
