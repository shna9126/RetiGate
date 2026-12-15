# RetiGate

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25233896.svg)](https://doi.org/10.5281/zenodo.25233896)

### Motion Gives Boundaries, Not Extent
A training-free motion gate and its operating envelope · Shivam Naik

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shna9126/RetiGate/blob/main/notebooks/RetiGate_IVC_Reproducibility.ipynb) · [Reproduce results](#reproduce-the-experiments) · [Evidence](docs/IVC_REPRODUCIBILITY.md) · [Citation](CITATION.cff)

RetiGate investigates a fundamental limitation of motion-based spatial gating: motion can identify object boundaries without recovering object extent. A lightweight, retina-inspired front end restricts a downstream detector to a union bounding box, without retraining the detector or learning a routing policy.

![Four-stage retinal pipeline](assets/pipeline.svg)

## Key findings

| Detection accuracy | Hardware efficiency | Failure regime |
| :--- | :--- | :--- |
| **95.13%** mAP retention at input size 1248 | **1.02×** ideal pipelined speedup on T4 | **65.6–67.7%** retention in three low-parallax sequences |
| 44.92 → 42.73 mAP@0.5 | 0.67× serial speedup | 95.3–101.5% elsewhere on the held-out split |

The principal contribution is accuracy-preserving gating and an operating-envelope diagnostic, not a large throughput gain. Fixed-size detector inputs and dispersed motion limit the benefit of cropping.

## Operating envelope

![Per-sequence retention plotted against parallax](assets/operating-envelope.svg)

The 0.30 px threshold is a descriptive diagnostic; independent validation selection could not be established. The plot is regenerated from the archived per-sequence morphology audit; it is not a synthetic experiment. The threshold is a diagnostic, not a universal causal law or an adaptive controller.

<details>
<summary>Detection and morphology results</summary>

| Policy (YOLO11m, 1248) | Dense mAP@0.5 | Gated mAP@0.5 | Retention |
| --- | ---: | ---: | ---: |
| Always dilate | 44.92 | 42.73 | 95.13% |
| Always close | 44.92 | 37.62 | 83.76% |
| Parallax switching | 44.92 | 39.44 | 87.82% |

14 held-out KITTI sequences, 5,835 scored frames, 36,253 objects; confidence floor 0.40. See [original morphology summaries and per-sequence results](results/ivc/).

| Detector (input size 640) | Dense mAP@0.5 | Gated mAP@0.5 | Retention |
| --- | ---: | ---: | ---: |
| YOLO11n | 50.38 | 50.24 | 99.72% |
| YOLO11m | 59.54 | 58.50 | 98.24% |
| RT-DETR-L | 65.19 | 63.46 | 97.35% |

Experiment 37 uses class-agnostic mAP and a different ROI/fallback harness; these results are not directly comparable to the class-aware Experiment 47 at 1248. See [multi-detector evidence](results/ivc/hardware/table_multi_model_map.csv).

</details>

<details>
<summary>GPU timing and protocol</summary>

| Metric | Historical T4 run |
| --- | ---: |
| Dense inference | 16.21 ms |
| Gated inference | 15.90 ms |
| Sensing | 8.40 ms |
| Ideal pipelined speedup | 1.02× |
| Serial speedup | 0.67× |
| Active frames | 30.3% |

The timing sweep includes 6,009 frames. The implementation uses ROI area <95% to define active frames; the December CPU replay confirms the cutoff exactly on all 14 test sequences. Historical logs do not explicitly record the cutoff or exact Git commit. Ideal overlap is estimated via per-frame max(sensing, inference), not measured asynchronous throughput. See [hardware evidence and caveats](results/ivc/hardware/README.md).

</details>

## Quick start

The [CPU reproduction notebook](notebooks/RetiGate_IVC_CPU_Reproduction.ipynb) reproduces the December gate-only audit; the [historical GPU-oriented notebook](notebooks/RetiGate_IVC_Reproducibility.ipynb) provides archived benchmark context and optional detector runs. The CPU notebook pins the actual audited source revision and writes its embedded drivers. New hardware timings should be reported separately from the historical T4 measurements.

```bash
git clone https://github.com/shna9126/RetiGate.git
cd RetiGate
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Use Python 3.10+ and a compatible PyTorch/torchvision build; on Colab retain the installed CUDA-compatible build.

```python
import cv2
from retigate import RetinaCore

gate = RetinaCore.golden_baseline()
frame = cv2.imread("frame.png", cv2.IMREAD_GRAYSCALE)
assert frame is not None
out = gate.process_frame(frame)
roi = gate.get_roi_bbox(out, frame_shape=frame.shape)
```

For video, reuse the same gate across consecutive frames.

## Reproduce the experiments

Download [KITTI Tracking](https://www.cvlibs.net/datasets/kitti/eval_tracking.php) images and labels separately. Place them under `data/kitti/data_tracking_image/{image_02,label_02}`. Validation: 0000–0006; held-out test: 0007–0020. Obtain detector weights from their original provider and place them in `models/`. Cross-domain evaluation uses [DAVIS](https://davischallenge.org/). Middlebury remains exploratory.

```bash
python experiments/02_Fidelity_Evaluations/47_switched_map_audit.py --split test --mode dilate --imgsz 1248 --conf 0.40 --tau 0.10
python experiments/06_Baselines/37_multi_model_map.py --models yolo11n yolo11m rtdetr-l --split test --imgsz 640 --conf 0.40
python experiments/03_Efficiency_Evaluations/36_dataset_efficiency.py --models yolo11m --split test --imgsz 640 --warmup 10 --per-seq
```

See the [experiment index](experiments/README.md) for additional analyses. Original results are kept separate from regenerated outputs. The older Experiment 14 uses an additional 10% proportional ROI margin; the final Experiment 47 uses fixed 40-pixel padding only. See the [protocol comparison](docs/IVC_REPRODUCIBILITY.md).

## Repository guide

| Directory | Purpose |
| --- | --- |
| [retigate/](retigate/) | Installable retinal gate, baselines, data loaders and utilities |
| [experiments/](experiments/) | Manuscript evaluations and exploratory analyses |
| [notebooks/](notebooks/) | Portable reproduction runner |
| [results/ivc/](results/ivc/) | Historical evidence and hardware summaries |
| [results/fresh/](results/fresh/) | December CPU reproduction and baseline evidence |
| [reproducibility/cpu/](reproducibility/cpu/) | Exact embedded audit drivers |
| [assets/](assets/) | Research diagrams and data-derived figures |
| [docs/](docs/) | Reproducibility protocol and evidence limitations |

## Research scope and citation

The December 2026 CPU reproduction (source revision `fad624f`) measured **96.17% micro-averaged KITTI containment** (34,917 / 36,308 objects; sequence macro-average 94.68%) and reproduced DAVIS IoG-recall (94.58%) and sparsity (99.76%). The historical 95.68% KITTI result belongs to the earlier core. The original Middlebury quantitative claim is withdrawn because its evaluation protocol cannot be recovered. The matched tile sweep places the shipped padded union box on the measured coverage–area frontier (96.23% coverage recall at 89.58% mean frame area), rather than establishing universal superiority. See [fresh reproduction tables](results/fresh/20261214_101556/). Motion gating can miss stationary objects; high pixel sparsity does not guarantee lower compute. Biological mechanisms motivate the design rather than establishing a faithful physiological model.

This repository contains the v2.0 research implementation and available historical and fresh evidence. The December CPU audit reproduced active-frame counts at the 95% cutoff (1,820 / 6,009, exact on all 14 test sequences), ablation sampling (483 frames, 3,427 objects), DAVIS and area fallback. Historical detector timings and mAP were not rerun. The historical Experiment 38 precision and full invocation are unrecorded. Experiment 32 was rerun on 15 December: raw MOG2 and FrameDiff containment were 47.97% and 58.01%, respectively; the full gate achieved 96.21% containment and 99.52% sparsity (see [baseline CSV](results/fresh/20261215_exp32/table_stabilized_baselines.csv)). Cite the software using [CITATION.cff](CITATION.cff). The version-specific software DOI for [v2.0.0](https://github.com/shna9126/RetiGate/releases/tag/v2.0.0) is [10.5281/zenodo.25233896](https://doi.org/10.5281/zenodo.25233896). This is a software DOI, not an article DOI.

Code: [MIT License](LICENSE). Datasets, dataset-derived images and pretrained weights are not distributed under the MIT software license. Obtain datasets and weights from their original providers. For the deterministic noise experiment, launch Python with `PYTHONHASHSEED=0` as in the CPU notebook.
