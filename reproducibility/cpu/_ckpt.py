"""Tiny checkpoint helpers shared by the audit drivers (atomic per-unit files)."""
import json, os
from pathlib import Path
def done(d, key): return (Path(d) / f"{key}.json").exists()
def load(d, key): return json.loads((Path(d) / f"{key}.json").read_text())
def save(d, key, obj):
    d = Path(d); d.mkdir(parents=True, exist_ok=True)
    tmp = d / f".{key}.json.tmp"; tmp.write_text(json.dumps(obj)); os.replace(tmp, d / f"{key}.json")
