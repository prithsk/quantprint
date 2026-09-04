"""Data schema shared by collection, features, training and detection.

The only thing we ever see from a serving endpoint is, per generated token,
the top-k log probabilities and which token was chosen. Everything in this
repo is built on exactly that and nothing more, so a profile learned from
local ground truth transfers to a black-box API.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Iterator
import json


@dataclass
class TokenObs:
    """Top-k logprobs for one generation step."""
    topk_logprobs: list[float]      # descending, length k
    chosen_rank: int                # rank of the chosen token within top-k, -1 if outside


@dataclass
class Response:
    """One prompt -> one completion, plus the label we know (or don't)."""
    prompt_id: str
    condition: str                  # e.g. "llama-3.1-8b/nf4". "unknown" for API probes.
    tokens: list[TokenObs]
    meta: dict = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @staticmethod
    def from_json(s: str) -> "Response":
        d = json.loads(s)
        d["tokens"] = [TokenObs(**t) for t in d["tokens"]]
        return Response(**d)


def write_jsonl(path: str, responses: list[Response]) -> None:
    with open(path, "w") as f:
        for r in responses:
            f.write(r.to_json() + "\n")


def read_jsonl(path: str) -> Iterator[Response]:
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                yield Response.from_json(line)
