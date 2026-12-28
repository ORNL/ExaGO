"""What a router journal records so a session can be repeated from the journal alone.

* ``settings_dict``: a tool's settings (a dataclass) as plain JSON values;
* ``file_record``: an input file with its size and SHA-256, so a later run can tell
  whether it was given the same case;
* ``commit``: the short git commit of the checkout a binary or clone sits in.

None of these raise: a record that cannot be made says why instead.
"""

from __future__ import annotations

import dataclasses
import hashlib
from pathlib import Path
from typing import Any, Iterable, Optional

from agentigrid.router_engine.registry import _commit

MAX_DIR_FILES = 200          # files hashed for one input folder (e.g. a CIM folder)


def plain(value: Any) -> Any:
    """JSON-safe copy: paths as text, dataclasses and frozensets unpacked."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: plain(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        items = [plain(v) for v in value]
        return sorted(items, key=str) if isinstance(value, (set, frozenset)) else items
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict):
        try:
            return plain(to_dict())
        except Exception:                      # noqa: BLE001 - a record must never fail a run
            pass
    return str(value)


def settings_dict(settings: Any) -> dict:
    out = plain(settings)
    return out if isinstance(out, dict) else {"value": out}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def file_record(path: Optional[Path], role: str) -> dict:
    """{role, path, bytes, sha256} of a file; a folder gives one entry per file in it."""
    rec: dict[str, Any] = {"role": role, "path": None if path is None else str(path)}
    if path is None:
        rec["missing"] = "not given"
        return rec
    path = Path(path)
    try:
        if path.is_file():
            rec.update(bytes=path.stat().st_size, sha256=_sha256(path))
        elif path.is_dir():
            files = sorted(p for p in path.rglob("*") if p.is_file())
            rec["files"] = [{"path": str(p.relative_to(path)), "bytes": p.stat().st_size, "sha256": _sha256(p)}
                            for p in files[:MAX_DIR_FILES]]
            if len(files) > MAX_DIR_FILES:
                rec["files_not_hashed"] = len(files) - MAX_DIR_FILES
        else:
            rec["missing"] = "not found"
    except OSError as exc:
        rec["missing"] = f"{type(exc).__name__}: {exc}"
    return rec


def file_records(items: Iterable[tuple[Optional[Path], str]]) -> list[dict]:
    return [file_record(p, role) for p, role in items]


def commit(path: Optional[Path]) -> Optional[str]:
    try:
        return _commit(Path(path)) if path is not None else None
    except Exception:                          # noqa: BLE001
        return None
