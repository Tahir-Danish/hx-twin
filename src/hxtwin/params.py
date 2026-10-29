"""Load params.yaml and enforce the project's citation rule.

Every parameter must have: value, unit, source, status, verified.
Use:  P = get_params();  P["condenser.n_tubes"]  ->  164
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

ALLOWED_STATUS = {"cited", "derived", "assumption"}
REQUIRED_KEYS = {"value", "unit", "source", "status", "verified"}
DEFAULT_PATH = Path(__file__).resolve().parents[2] / "params.yaml"


class ParamError(ValueError):
    """Raised when params.yaml breaks the citation rules."""


def _check_entry(dotted: str, spec: Any) -> None:
    if not isinstance(spec, dict):
        raise ParamError(f"{dotted}: expected a mapping with {sorted(REQUIRED_KEYS)}")
    missing = REQUIRED_KEYS - set(spec)
    if missing:
        raise ParamError(f"{dotted}: missing keys {sorted(missing)}")
    if spec["status"] not in ALLOWED_STATUS:
        raise ParamError(f"{dotted}: status must be one of {sorted(ALLOWED_STATUS)}")
    if not isinstance(spec["verified"], bool):
        raise ParamError(f"{dotted}: verified must be true or false")
    if not isinstance(spec["source"], str) or len(spec["source"].strip()) < 10:
        raise ParamError(f"{dotted}: source must be a real description, not empty")
    if "TODO" in spec["source"]:
        raise ParamError(f"{dotted}: source contains TODO")
    name = dotted.rsplit(".", 1)[-1]
    if name.endswith("_range"):
        value = spec["value"]
        if not (isinstance(value, list) and len(value) == 2 and value[0] < value[1]):
            raise ParamError(f"{dotted}: a *_range must be [low, high] with low < high")


_cached: "Params | None" = None


def get_params() -> "Params":
    """The project's params.yaml, loaded and validated once per process."""
    global _cached
    if _cached is None:
        _cached = Params()
    return _cached


class Params:
    """Validated, read-only view of params.yaml."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path else DEFAULT_PATH
        with open(self.path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f)
        if not isinstance(raw, dict):
            raise ParamError("params.yaml must be a mapping of groups")
        self._flat: dict[str, dict] = {}
        for group, entries in raw.items():
            if not isinstance(entries, dict):
                raise ParamError(f"{group}: expected a mapping of parameters")
            for name, spec in entries.items():
                dotted = f"{group}.{name}"
                _check_entry(dotted, spec)
                self._flat[dotted] = spec

    def __getitem__(self, dotted: str) -> Any:
        return self._flat[dotted]["value"]

    def spec(self, dotted: str) -> dict:
        return self._flat[dotted]

    def register(self) -> list[dict]:
        """One row per parameter: used for the dashboard Sources tab and the report."""
        rows = []
        for dotted, s in self._flat.items():
            rows.append({"parameter": dotted, "value": s["value"], "unit": s["unit"],
                         "status": s["status"], "verified": s["verified"],
                         "source": s["source"], "note": s.get("note", "")})
        return rows
