# RetiGate

**Motion Gives Boundaries, Not Extent**

RetiGate is a training-free, retina-inspired motion-saliency pre-filter for object detection. This work investigates when motion-based input gating preserves detection accuracy, and why sparse motion masks do not necessarily translate into small detector regions or large end-to-end speedups.

## Method

The v2.0 retinal core combines difference-of-Gaussians spatial filtering, leaky temporal integration, global inhibition, and connected-component ROI extraction. The canonical configuration uses a threshold of 0.10, temporal coefficient of 0.1, and global inhibition weight of 1.5. Ego-motion compensation with state warping is an optional ablation, not part of the default runtime path.

## Reported results

| Evaluation | Manuscript result |
| --- | ---: |
| KITTI ground-truth containment | 95.68% |
| KITTI dense mAP@0.5 (YOLO11m, 1248) | 44.92% |
| KITTI gated mAP@0.5 (same detector and resolution) | 42.73% |
| KITTI mAP retention | 95.13% |
| DAVIS 2017 IoG recall | 94.6% |
| Middlebury IoG recall | 36.8% |

The KITTI detection audit covers 14 held-out sequences, 5,835 frames and 36,253 annotated objects at a confidence floor of 0.40. At input size 640, the manuscript reports retention of 99.72%, 98.24% and 97.35% for YOLO11n, YOLO11m and RT-DETR-L respectively. The archived morphology audit shows that always-dilate (95.13%) outperforms closing (83.76%) and the tested parallax-switching policy (87.82%).

Motion highlights boundaries rather than complete object extent. Low-parallax scenes remain a failure mode; high pixel sparsity does not imply equivalent computational savings. These results are reported from the original experiments and have not been independently rerun for this repository migration.

## Installation

Use Python 3.10 or later and a compatible PyTorch/CUDA environment for GPU experiments.

```bash
git clone https://github.com/shna9126/RetiGate.git
cd RetiGate
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Run experiments from the repository root.

## Datasets and models

Obtain the datasets and detector weights from their original providers under their applicable terms. Raw data and model checkpoints are not distributed in this snapshot.

- [KITTI Tracking](https://www.cvlibs.net/datasets/kitti/eval_tracking.php)
- [DAVIS](https://davischallenge.org/)
- [Middlebury optical flow](https://vision.middlebury.edu/flow/data/)

The KITTI morphology audit expects images at `data/kitti/data_tracking_image/image_02/`, labels at `data/kitti/data_tracking_image/label_02/` and YOLO11m weights at `models/yolo11m.pt` or `yolo11m.pt`.

## Reproducing the detection audit

```bash
python experiments/02_Fidelity_Evaluations/47_switched_map_audit.py --split test --mode dilate --imgsz 1248 --conf 0.40 --tau 0.10
python experiments/02_Fidelity_Evaluations/47_switched_map_audit.py --split test --mode close --imgsz 1248 --conf 0.40 --tau 0.10
python experiments/02_Fidelity_Evaluations/47_switched_map_audit.py --split test --mode switched --tau-switch 0.30 --imgsz 1248 --conf 0.40 --tau 0.10
python experiments/06_Baselines/37_multi_model_map.py --models yolo11n yolo11m rtdetr-l --split test --imgsz 640 --conf 0.40
```

The morphology audit writes results to `results/02_Accuracy_Logs/`. Original aggregate and per-sequence morphology tables are archived in [results/ivc](results/ivc/). The switching experiment uses the included offline parallax table; it is not an adaptive runtime controller.

## Repository layout

- `retigate/`: retinal core, baselines, dataset loaders, metrics and utilities
- `experiments/`: tuning, fidelity, efficiency, visualization, baseline and neuroscience-inspired analyses
- `results/ivc/`: original morphology audit tables
- `results/07_Neuro/`: offline parallax measurements

## Citation and status

This snapshot contains the August v2.0 research code and the manuscript-matching morphology audit evidence. Full GPU reproduction and a complete manuscript-to-artifact audit remain pending. A version-specific archival citation will be provided when the software release is prepared.
