# RetiGate

**Motion Gives Boundaries, Not Extent**

RetiGate is a training-free, retina-inspired motion-saliency front end for object detection. It investigates when temporal visual signals can restrict detector computation to regions of interest without substantially degrading detection accuracy, and where motion-based gating fails to recover object extent.

## Method

The v2 research implementation uses four stages: difference-of-Gaussians spatial filtering, leaky temporal integration, global inhibition, and connected-component ROI extraction. The canonical configuration uses a threshold of 0.10, temporal integration coefficient of 0.1 and global inhibition weight of 1.5. Ego-motion compensation is retained for ablation rather than enabled in the default runtime path.

## Reported experimental findings

The following are manuscript-reported results, not a claim that this branch has been independently reproduced.

| Evaluation | Result |
| --- | ---: |
| KITTI ground-truth containment | 95.68% |
| KITTI dense mAP@0.5 (YOLO11m, 1248) | 44.92% |
| KITTI gated mAP@0.5 (same detector and resolution) | 42.73% |
| KITTI mAP retention | 95.13% |
| DAVIS 2017 IoG recall | 94.6% |
| Middlebury IoG recall | 36.8% |

The KITTI detection audit covers 14 held-out sequences, 5,835 frames and 36,253 annotated objects at confidence 0.40. At input size 640, manuscript-reported retention across YOLO11n, YOLO11m and RT-DETR-L is 99.72%, 98.24% and 97.35%, respectively.

The primary observation is that motion highlights boundaries rather than complete object extent. On the evaluated KITTI split, always-dilate ROI extraction outperforms closing and the tested parallax-based switching policy. Low-parallax scenes remain a failure mode. High pixel sparsity should not be interpreted as equivalent detector compute savings: ROI coverage, resizing and front-end overhead matter. The reported full-split throughput gains are modest.

## Reproducibility status

**This branch is under preparation.** The manuscript-matching morphology audit summaries are available in [results/ivc](results/ivc/), with provenance notes in [docs/IVC_REPRODUCIBILITY.md](docs/IVC_REPRODUCIBILITY.md). The current repository code is not yet fully synchronized with the v2 manuscript implementation. Do not use this branch as an archival release until that migration and validation are complete.

## Datasets

Datasets and pretrained weights are not distributed here. Obtain them from their original providers under the applicable terms:

- [KITTI Tracking](https://www.cvlibs.net/datasets/kitti/eval_tracking.php)
- [DAVIS](https://davischallenge.org/)
- [Middlebury optical flow](https://vision.middlebury.edu/flow/data/)

For the v2 KITTI audit, the expected relative paths are `data/kitti/data_tracking_image/image_02/` and `data/kitti/data_tracking_image/label_02/`. Raw data, credentials, local environments and model checkpoints should remain outside version control.

## Citation

A version-specific archival citation will be added when the reproducibility release is complete. No DOI is claimed for this preparation branch.

