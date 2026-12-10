"""Temis: the model's name, and its versions.

Temis (Themis), the Titaness of judgment and good order, beside Clio. Versions are MAJOR.MINOR.PATCH:
  MAJOR  0 until a release is called stable; it only changes by hand, in runs/registry.json
  MINOR  a training from the base model (a fresh run, e.g. the nightly one)
  PATCH  a short fine-tune of a previous Temis version
Each training run keeps its id (`v1108-1022`); runs/registry.json maps run id -> version.

The numbering started again at 0.2.0 on 2026-12-09, with the first model published on Hugging Face
(run v1120-entidades-olvido). The runs before it are known by their run id; the numbers they had
(0.1.0 to 2.16.0, where the major was the base model) are history, kept in the README's table.
"""

from __future__ import annotations

import json
from pathlib import Path

NAME = "Temis"
REGISTRY = Path("runs/registry.json")


def _load() -> dict[str, str]:
    return json.loads(REGISTRY.read_text()) if REGISTRY.exists() else {}


def _key(v: str) -> tuple[int, int, int]:
    a, b, c = (int(x) for x in v.split("."))
    return a, b, c


def version_of(run: str) -> str | None:
    return _load().get(run)


def assign(run: str, fine_tune: bool) -> str:
    """Give `run` the next version and store it. Idempotent: a run keeps the version it got."""
    reg = _load()
    if run in reg:
        return reg[run]
    # shortcut: a run from before the restart that is exported again gets a new number; if that
    # ever happens, delete its line from the registry
    major, minor, patch = max((_key(v) for v in reg.values()), default=(0, 0, 0))
    v = (major, minor, patch + 1) if fine_tune and reg else (major, minor + 1, 0)
    reg[run] = ".".join(map(str, v))
    REGISTRY.parent.mkdir(parents=True, exist_ok=True)
    REGISTRY.write_text(json.dumps(dict(sorted(reg.items(), key=lambda kv: _key(kv[1]))), indent=2))
    return reg[run]


def display(run: str) -> str:
    v = version_of(run)
    return f"{NAME} {v}" if v else run


def model_id(run: str) -> str:
    v = version_of(run)
    return f"{NAME.lower()}-{v}" if v else run
