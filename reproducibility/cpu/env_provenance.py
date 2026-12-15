#!/usr/bin/env python3
"""Write hardware/software/source/dataset provenance for a reproduction run."""
import json, platform, subprocess, sys, hashlib, os
from pathlib import Path
def sh(c):
    try: return subprocess.check_output(c, shell=True, stderr=subprocess.DEVNULL, text=True).strip()
    except Exception: return None
repo = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve(); out = Path(sys.argv[2] if len(sys.argv) > 2 else "provenance.json")
def tree_hash(p, pattern):
    p = Path(p)
    if not p.exists(): return None
    h = hashlib.sha256(); n = 0
    for f in sorted(p.rglob(pattern)):
        h.update(str(f.relative_to(p)).encode()); h.update(str(f.stat().st_size).encode()); n += 1
    return {"files": n, "sha256_names_sizes": h.hexdigest()}
mods = {}
for m in ["numpy", "cv2", "scipy", "pandas", "matplotlib", "torch", "ultralytics"]:
    try: mods[m] = __import__(m).__version__
    except Exception: mods[m] = None
info = {
    "python": sys.version, "platform": platform.platform(), "machine": platform.machine(),
    "cpu_model": sh("lscpu | grep 'Model name' | sed 's/.*: *//'") or platform.processor(),
    "cpu_count": os.cpu_count(), "mem": sh("free -h | awk '/Mem:/{print $2}'"),
    "gpu": sh("nvidia-smi --query-gpu=name,driver_version --format=csv,noheader"),
    "modules": mods, "PYTHONHASHSEED": os.environ.get("PYTHONHASHSEED"),
    "git_commit": sh(f"git -C {repo} rev-parse HEAD"), "git_dirty": sh(f"git -C {repo} status --porcelain"),
    "retigate_core_version": None,
    "datasets": {"kitti_images": tree_hash(repo / "data/kitti/data_tracking_image/image_02", "*.png"),
                 "kitti_labels": tree_hash(repo / "data/kitti/data_tracking_image/label_02", "*.txt"),
                 "davis": tree_hash(repo / "data/davis/DAVIS/JPEGImages/480p", "*.jpg"),
                 "middlebury": tree_hash(repo / "data/middlebury", "*")},
}
sys.path.insert(0, str(repo))
try:
    from retigate import CORE_VERSION; info["retigate_core_version"] = CORE_VERSION
except Exception as e: info["retigate_core_version"] = f"import failed: {e}"
out.write_text(json.dumps(info, indent=2)); print(json.dumps(info, indent=2))
