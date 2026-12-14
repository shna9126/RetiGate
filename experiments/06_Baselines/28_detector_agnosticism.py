"""RetiGate detector-agnosticism study: mAP and latency across YOLO11m + RT-DETR-L.

Rewrite for the WACV re-run campaign (v2.0 core, tau=0.10):
  * timing uses CUDA events for the detector when running on CUDA
    (perf_counter as a wall-clock cross-check); previously the script
    used perf_counter alone, which under-reports GPU work;
  * ``imgsz`` is explicit and identical for dense and sparse;
  * every CSV row carries the ``RetinaCore.stamp()`` provenance +
    git hash + torch/ultralytics versions + weights sha;
  * ROI-formation diagnostics (``fallback_hit_rate``, ``area_frac_p95``,
    ``median_n_contours``) flow into the CSV so the ROI compaction claim
    is auditable per sequence;
  * mAP@50/@75 computed via ``torchmetrics.MeanAveragePrecision``;
  * per-sequence rows enable both micro (object-weighted) and macro
    (sequence-averaged) recall/retention aggregations in the reporter.

The "active sequences" default (0006/0012/0015/0020) is preserved for
comparability with v1 but its cherry-picked nature is documented so the
reviewer sees it.
"""
from __future__ import annotations

import argparse
import hashlib
import logging
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torchmetrics.detection import MeanAveragePrecision
from tqdm import tqdm
from ultralytics import YOLO, RTDETR
import ultralytics

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from retigate import RetinaCore  # noqa: E402
from retigate.utils.provenance import git_hash, write_stamped_csv  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# v1 cherry-picked subset (motion-sparse sequences where the RetiGate ROI
# actually crops). Kept as an OPT-IN mode so the re-run can reproduce the
# original Table 9 for direct comparison; not the default. The re-run
# campaign default is the full KITTI test split (0007-0020, matching the
# probe and 19_scale_to_4k.py).
ACTIVE_SEQUENCES = ["0006", "0012", "0015", "0020"]
TEST_SEQUENCES = [f"{i:04d}" for i in range(7, 21)]

DETECTORS = {
    "YOLO11m":   ("yolo11m.pt", YOLO),
    "RT-DETR-L": ("rtdetr-l.pt", RTDETR),
}

DEFAULT_CONF = 0.40
DEFAULT_IMGSZ = 640
GT_CLASSES = ["Car", "Pedestrian", "Cyclist"]


def sha256_head(path: Path, n: int = 12) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()[:n]


def get_device(args_device: str | None, is_rtdetr: bool) -> str:
    if args_device:
        return args_device
    if torch.cuda.is_available():
        return "cuda:0"
    if torch.backends.mps.is_available() and not is_rtdetr:
        # RT-DETR has incomplete MPS op support; fall back to CPU.
        return "mps"
    return "cpu"


def parse_labels(path: Path) -> pd.DataFrame:
    try:
        df = pd.read_csv(path, sep=" ", header=None)[[0, 2, 6, 7, 8, 9]]
        df.columns = ["frame", "type", "x1", "y1", "x2", "y2"]
        df = df[df["type"].isin(GT_CLASSES)].copy()
        df[["x1", "y1", "x2", "y2"]] = df[["x1", "y1", "x2", "y2"]].astype(float)
        return df
    except Exception as e:
        logger.error(f"Label parse failed: {e}")
        return pd.DataFrame()


def run_detector(model, crop, imgsz, device, half, use_cuda):
    """Return (boxes, scores, t_wall_ms, t_cuda_ms)."""
    predict_kwargs = {"imgsz": imgsz, "device": device,
                      "verbose": False, "conf": DEFAULT_CONF}
    if half:
        predict_kwargs["half"] = True

    t0 = time.perf_counter()
    results = model.predict(crop, **predict_kwargs)
    if use_cuda:
        torch.cuda.synchronize()
    t_wall = (time.perf_counter() - t0) * 1000.0

    t_cuda = float("nan")
    if use_cuda:
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        _ = model.predict(crop, **predict_kwargs)
        e.record()
        torch.cuda.synchronize()
        t_cuda = s.elapsed_time(e)

    boxes_obj = results[0].boxes
    if boxes_obj is None or len(boxes_obj) == 0:
        return np.zeros((0, 4)), np.zeros(0), t_wall, t_cuda
    return (boxes_obj.xyxy.cpu().numpy().astype(np.float32),
            boxes_obj.conf.cpu().numpy().astype(np.float32),
            t_wall, t_cuda)


def evaluate(seq, det_name, det_path, use_retigate, data_root,
             imgsz, half, args_device):
    img_dir = data_root / "image_02" / seq
    label_path = data_root / "label_02" / f"{seq}.txt"
    if not img_dir.exists() or not label_path.exists():
        raise FileNotFoundError(f"missing data for seq {seq}")

    is_rtdetr = "rtdetr" in det_path.lower()
    device = get_device(args_device, is_rtdetr)
    use_cuda = device.startswith("cuda")

    logger.info(f"  [{det_name}] {'sparse' if use_retigate else 'dense '} "
                f"seq={seq}  device={device}  imgsz={imgsz}")

    ModelClass = DETECTORS[det_name][1]
    weights_path = REPO_ROOT / det_path
    model = ModelClass(str(weights_path))

    retina = RetinaCore.golden_baseline()  # v2.0: tau=0.10, use_vos=False

    gt_df = parse_labels(label_path)
    img_paths = sorted(list(img_dir.glob("*.png")))

    metric = MeanAveragePrecision(iou_type="bbox", iou_thresholds=[0.5, 0.75])
    roi_pct: list[float] = []
    fallback_hits = 0
    n_bbox_frames = 0
    n_contours: list[int] = []
    wall_ms: list[float] = []
    cuda_ms: list[float] = []

    for i, img_path in enumerate(
            tqdm(img_paths, desc=f"    {det_name} "
                                 f"{'sparse' if use_retigate else 'dense '}",
                 leave=False)):
        frame_gt = gt_df[gt_df["frame"] == i]
        if frame_gt.empty:
            continue
        img = cv2.imread(str(img_path))
        if img is None:
            continue

        offset = (0, 0)
        crop = img
        area_pct = 100.0

        if use_retigate:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            rout = retina.process_frame(gray)
            roi, diag = retina.get_roi_bbox_with_diag(
                rout, frame_shape=img.shape,
            )
            n_contours.append(int(diag.get("n_contours", 0)))
            if diag.get("fallback_hit"):
                fallback_hits += 1
            if roi is not None:
                n_bbox_frames += 1
                x1, y1, x2, y2 = roi
                crop = img[y1:y2, x1:x2]
                offset = (x1, y1)
                H, W = img.shape[:2]
                area_pct = (x2 - x1) * (y2 - y1) / (W * H) * 100.0
        roi_pct.append(area_pct)

        bx, cf, t_wall, t_cuda = run_detector(
            model, crop, imgsz, device, half, use_cuda,
        )
        wall_ms.append(t_wall)
        if use_cuda:
            cuda_ms.append(t_cuda)

        if offset != (0, 0) and len(bx) > 0:
            bx[:, [0, 2]] += offset[0]
            bx[:, [1, 3]] += offset[1]

        preds = [dict(
            boxes=torch.tensor(bx, dtype=torch.float32),
            scores=torch.tensor(cf, dtype=torch.float32),
            labels=torch.zeros(len(bx), dtype=torch.int64),
        )]
        gt_boxes = frame_gt[["x1", "y1", "x2", "y2"]].values.astype(np.float32)
        targets = [dict(
            boxes=torch.tensor(gt_boxes, dtype=torch.float32),
            labels=torch.zeros(len(gt_boxes), dtype=torch.int64),
        )]
        metric.update(preds, targets)

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    computed = metric.compute()
    return {
        "seq": seq,
        "detector": det_name,
        "mode": "sparse" if use_retigate else "dense",
        "device": device,
        "map50": float(computed["map_50"]) * 100,
        "map75": float(computed["map_75"]) * 100,
        "median_roi_area_pct": float(np.median(roi_pct)) if roi_pct else 100.0,
        "p95_roi_area_pct": float(np.percentile(roi_pct, 95)) if roi_pct else 100.0,
        "fallback_hit_rate": (fallback_hits / n_bbox_frames) if n_bbox_frames else 0.0,
        "n_bbox_frames": n_bbox_frames,
        "median_n_contours": float(np.median(n_contours)) if n_contours else 0.0,
        "wall_ms_median": float(np.median(wall_ms)) if wall_ms else 0.0,
        "wall_ms_mean": float(np.mean(wall_ms)) if wall_ms else 0.0,
        "cuda_ms_median": float(np.median(cuda_ms)) if cuda_ms else float("nan"),
        "cuda_ms_mean": float(np.mean(cuda_ms)) if cuda_ms else float("nan"),
        "n_frames": len(wall_ms),
    }


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["test"], default=None,
                    help="Alias for --sequence test; kept for Colab command consistency.")
    ap.add_argument("--sequence", default="test",
                    help="'test' (default, full KITTI test split 0007-0020), "
                         "'active' (v1 cherry-picked subset, off by default), "
                         "'all', or a specific seq id")
    ap.add_argument("--data-root",
                    default=str(REPO_ROOT / "data" / "kitti" / "data_tracking_image"))
    ap.add_argument("--imgsz", type=int, default=DEFAULT_IMGSZ,
                    help=f"Detector input size (default {DEFAULT_IMGSZ}); same for dense and sparse.")
    ap.add_argument("--half", action="store_true", help="fp16 (CUDA only).")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out-csv", default=None)
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    if args.split == "test":
        args.sequence = "test"
    data_root = Path(args.data_root)

    if args.sequence == "test":
        sequences = TEST_SEQUENCES
        logger.info(f"Mode: KITTI test split {sequences[0]}..{sequences[-1]} "
                    f"({len(sequences)} seqs)")
    elif args.sequence == "active":
        sequences = ACTIVE_SEQUENCES
        logger.warning(
            "Mode: active (v1 cherry-picked subset). NOT the default; "
            "results are NOT representative of the test split.")
    elif args.sequence == "all":
        sequences = sorted(d.name for d in (data_root / "label_02").glob("*.txt"))
        sequences = [s.replace(".txt", "") for s in sequences]
    else:
        sequences = [args.sequence.zfill(4)]

    rows = []
    for seq in sequences:
        logger.info(f"\n---- Sequence {seq} ----")
        for det_name, (det_path, _) in DETECTORS.items():
            try:
                d = evaluate(seq, det_name, det_path, False,
                             data_root, args.imgsz, args.half, args.device)
                s = evaluate(seq, det_name, det_path, True,
                             data_root, args.imgsz, args.half, args.device)
            except FileNotFoundError as e:
                logger.warning(f"skip: {e}")
                continue
            retention_50 = (s["map50"] / d["map50"] * 100) if d["map50"] > 0 else 0.0
            retention_75 = (s["map75"] / d["map75"] * 100) if d["map75"] > 0 else 0.0

            speedup_wall = (d["wall_ms_median"] / s["wall_ms_median"]
                            if s["wall_ms_median"] > 0 else 0.0)
            speedup_cuda = (d["cuda_ms_median"] / s["cuda_ms_median"]
                            if (not np.isnan(s["cuda_ms_median"])
                                and s["cuda_ms_median"] > 0) else float("nan"))

            for row, mode_row in ((d, d), (s, s)):
                rows.append({
                    **row, "n_gt": np.nan,
                    "retention_map50": retention_50 if mode_row["mode"] == "sparse" else np.nan,
                    "retention_map75": retention_75 if mode_row["mode"] == "sparse" else np.nan,
                    "speedup_wall": speedup_wall if mode_row["mode"] == "sparse" else np.nan,
                    "speedup_cuda": speedup_cuda if mode_row["mode"] == "sparse" else np.nan,
                })
            logger.info(f"  {det_name}: dense_map50={d['map50']:.2f}  "
                        f"sparse_map50={s['map50']:.2f}  "
                        f"retention50={retention_50:.1f}%  "
                        f"ROI_med={s['median_roi_area_pct']:.1f}%  "
                        f"fallback={s['fallback_hit_rate']*100:.1f}%  "
                        f"wall_speedup={speedup_wall:.2f}x")

    if not rows:
        logger.error("No results.")
        return 1

    retina = RetinaCore.golden_baseline()
    stamp = retina.stamp()

    provenance = {
        **stamp,
        "git": git_hash(REPO_ROOT),
        "imgsz": args.imgsz,
        "precision": "fp16" if args.half else "fp32",
        "conf_thresh": DEFAULT_CONF,
        "torch": torch.__version__,
        "ultralytics": ultralytics.__version__,
        "yolo11m_sha_head": sha256_head(REPO_ROOT / "yolo11m.pt"),
        "rtdetr_l_sha_head": sha256_head(REPO_ROOT / "rtdetr-l.pt"),
        "cherry_picked_active_default": args.sequence == "active",
        "sequences_run": ",".join(sequences),
    }

    out_csv = Path(args.out_csv) if args.out_csv else (
        REPO_ROOT / "results" / "05_Baselines"
        / f"28_detector_agnosticism_imgsz{args.imgsz}_{provenance['precision']}.csv"
    )
    write_stamped_csv(out_csv, provenance, None, rows)
    logger.info(f"\nWrote {out_csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
