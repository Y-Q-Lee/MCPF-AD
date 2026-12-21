"""Immutable stage receipts, atomic tables and provenance."""
import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=True).encode()).hexdigest()


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def table(path, rows):
    if not rows:
        raise ValueError(f"Required table is empty: {path}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with tmp.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def source_hashes():
    paths = [ROOT / "pyproject.toml"]
    for folder in ("src", "scripts", "vendor"):
        paths.extend((ROOT / folder).rglob("*.py"))
    paths.extend((ROOT/"scripts").glob("*.ps1"))
    paths.extend((ROOT / "vendor").glob("*.json"))
    paths.extend((ROOT / "vendor").glob("LICENSE*"))
    paths.extend((ROOT / "splits").rglob("*.json"))
    paths.extend((ROOT / "splits").rglob("*.csv"))
    return {str(p.relative_to(ROOT)).replace("\\", "/"): digest(p) for p in sorted(paths)}


def complete(folder, signature, extra=None):
    folder = Path(folder)
    files = {str(p.relative_to(folder)).replace("\\", "/"): digest(p)
             for p in folder.rglob("*") if p.is_file() and p.name != "complete.json"}
    dump(folder / "complete.json", {"signature": signature, "files": files, **(extra or {})})


def verified(folder, signature):
    folder = Path(folder)
    marker = folder / "complete.json"
    if not marker.exists():
        if folder.exists():
            raise RuntimeError(f"Incomplete stage preserved; choose a fresh output or inspect it: {folder}")
        return False
    rec = read(marker)
    if rec["signature"] != signature:
        raise ValueError(f"Stage signature changed: {folder}")
    actual = {str(p.relative_to(folder)).replace("\\", "/") for p in folder.rglob("*")
              if p.is_file() and p.name != "complete.json"}
    if actual != set(rec["files"]):
        raise ValueError(f"Stage file set changed: {folder}")
    for name, sha in rec["files"].items():
        if digest(folder / name) != sha:
            raise ValueError(f"Stage file changed: {folder / name}")
    return True


def environment():
    import importlib.metadata
    import numpy as np
    import sklearn
    import torch
    return {"python": sys.version, "platform": platform.platform(), "torch": torch.__version__,
            "numpy": np.__version__, "sklearn": sklearn.__version__, "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "packages": sorted(d.metadata["Name"]+"=="+d.version for d in importlib.metadata.distributions() if d.metadata.get("Name"))}
