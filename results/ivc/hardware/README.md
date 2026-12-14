# Archived experiment summaries

Source: original Colab results export, August 16, 2026. The dataset-efficiency CSV currently contains the aggregate row; other tables contain complete transcriptions. Historical provenance reports `git=nogit`. GPU metadata from the dense reference: Tesla T4, PyTorch 2.11.0+cu128, Ultralytics 8.4.120, FP16, YOLO11m SHA-256 prefix d5ffc1a67495. Precision of Experiments 36/37 is not established by these logs.

## Active-frame definition

Experiment 36 uses ROI area strictly below 95% of the frame. The December development audit found this cutoff consistent with all 14 sequences, whereas 99% and 100% were consistent with only 12. Correct the earlier manuscript's 99% label to 95%; the original timing values are unchanged. Because the CSV does not record the historical cutoff explicitly, an exact replay remains desirable. The complement of 30.3% active frames is 69.7% inactive frames, not an independently measured median ROI area.

## Distinct protocols

The older 96.84% accuracy audit is not the final 95.13% dilation audit; ROI geometry differs. `table_fallback_map_eval.csv` is the exploratory heartbeat sweep, NOT the manuscript Appendix B.1 area-based fallback. The latter's original evidence is still missing. In the multi-model CSV, `active_%` means ROI returned, not the efficiency active-frame definition. The detection-level ablation CSV covers 483 frames; its precise historical invocation remains unresolved.
