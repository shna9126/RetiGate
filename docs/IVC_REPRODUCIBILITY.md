# IVC reproducibility protocol

## Evaluation harnesses

The reported 95.13% result is Experiment 47, always-dilate, on 5,835 scored KITTI frames, 36,253 objects, 14 sequences, imgsz 1248, confidence 0.40 and tau 0.10. The older Experiment 14 result (96.84%) is a distinct historical protocol, not a replicate.

Source comparison: both use 35x35 rectangular dilation, post-dilation contour area >200 pixels squared and <=10% of frame area, smallest oversized contour fallback, and fixed 40-pixel padding. Experiment 14 calls RetinaCore.get_roi_bbox, which additionally expands the union rectangle by int(0.10*width) and int(0.10*height) on each respective side before clipping. Experiment 47's roi_union_from_mask applies only fixed padding. Both instantiate golden_baseline(use_vos=True), but state_warp defaults to false, so actual VOS warping is disabled. This geometry difference is confirmed in current source; the isolated causal contribution to the historical accuracy gap has not been rerun.

Experiment 37 at 640 uses class-agnostic mAP: all prediction and GT labels are zeros; predict_boxes retains all predicted classes. Experiment 47 maps KITTI and YOLO classes and excludes unmapped predictions. Experiment 37 also uses dense fallback on absent or empty crops, whereas Experiment 47 records empty sparse predictions. These are different evaluation protocols, not a controlled resolution comparison. The reported multi-model speedups are inference-path ratios, not end-to-end system speedups.

## Efficiency and hardware

Experiment 36 uses ROI area strictly below 95% to classify active crops; its timing policy falls back to the full frame otherwise. The historical export does not stamp this cutoff; the development audit supports 95% and the corrected manuscript uses 95%. The archived 30.3% active statistic is not a median ROI measurement. Sensing is executed on the host CPU of the Colab T4 session; exact CPU model is unrecorded. Current Experiment 36 source uses CUDA events on CUDA and perf_counter on CPU, but historical timer implementation is not independently established. Experiments 36 and 37 do not pass half to model.predict; actual historical inference precision is not recorded. FP16 is established for the dense-reference and resolution-scaling runs, not for every run. Pipelined speedup uses sum(dense)/sum(max(sensing,inference)), assuming ideal overlap, not measured concurrent throughput.

## Ablation protocol

Experiment 38 defaults to test split, max-frames=120 per sequence, warmup=8, eval-stride=3, imgsz=1248, conf=0.40. It scores only frames with mapped GT. The archived 483 frames and 3,427 objects are compatible with a capped run; exact historical invocation remains unknown. Do not treat the later full-split 640 notebook command as provenance for this CSV.

## Source provenance

The recovered August 23 source archive retigate_colab_v2_source(1)(1).zip has SHA-256 9595cc9949d2c7a94c89ddb594a8cafe75de504d830efc64cb2e7b257ac46ac0. This identifies the migrated archive, not the exact historical GPU run: the logs say git=nogit and do not record an archive hash. A gate-only replay against historical per-sequence active counts is the next reproducibility check, not proof of bit-identical historical source.

## Evidence boundaries

Original exports support the morphology comparison, detector comparison, efficiency and detection ablation. The heartbeat fallback export is exploratory and is not Appendix B.1. Original exports for headline containment, cross-dataset recall, area fallback, robustness, tile frontier, OMS and fine-grained switching have not been located. A synthetic-parallax plot exists but its original numerical CSV is missing. Do not substitute data digitized from figures for original measurements. Qualitative images with untraceable rendering are excluded; regenerate from real gate output on locally obtained datasets.

No independent full dataset/GPU rerun or DOI is claimed. Data and checkpoints are obtained from their providers and are not distributed under the software license.
