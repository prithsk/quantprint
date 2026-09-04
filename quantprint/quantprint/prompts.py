"""Probe prompts. One per line, `id<TAB>text`. Blank lines and # comments ignored."""
from __future__ import annotations


def load_prompts(path: str) -> list[tuple[str, str]]:
    out = []
    with open(path) as f:
        for line in f:
            line = line.rstrip("\n")
            if not line or line.startswith("#"):
                continue
            pid, text = line.split("\t", 1)
            out.append((pid, text))
    return out
