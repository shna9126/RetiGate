# Experiment index

The numbered script paths are retained to keep historical commands and notebooks reproducible. Categories below provide a manuscript-oriented navigation layer rather than renaming code without regression testing.

| Topic | Entry point | Evidence |
| --- | --- | --- |
| Headline accuracy and morphology | [47_switched_map_audit.py](02_Fidelity_Evaluations/47_switched_map_audit.py) | [Morphology audit](../results/ivc/) |
| Multi-detector accuracy | [37_multi_model_map.py](06_Baselines/37_multi_model_map.py) | [Table](../results/ivc/hardware/table_multi_model_map.csv) |
| Dataset-wide timing | [36_dataset_efficiency.py](03_Efficiency_Evaluations/36_dataset_efficiency.py) | [Table](../results/ivc/hardware/table_dataset_efficiency.csv) |
| Matched-input dense reference | [30b_dense_reference.py](03_Efficiency_Evaluations/30b_dense_reference.py) | Historical frame-level export not yet archived |
| Resolution scaling | [19_scale_to_4k.py](03_Efficiency_Evaluations/19_scale_to_4k.py) | Historical export not yet archived |
| Detection ablation | [38_detection_level_ablation.py](01_Tuning_and_Ablation/38_detection_level_ablation.py) | [Table](../results/ivc/hardware/table_detection_level_ablation.csv); original invocation unresolved |
| Parallax diagnostic | [44_parallax_index.py](08_Neuro/44_parallax_index.py) | [Per-sequence data](../results/ivc/table_switched_map_dilate_per_seq.csv) |
| Biological falsification | [41_oms_validation.py](08_Neuro/41_oms_validation.py), [41c_divisive_oms.py](08_Neuro/41c_divisive_oms.py) | Original operator outputs pending |
| Exploratory heartbeat fallback | [33_fallback_map_eval.py](02_Fidelity_Evaluations/33_fallback_map_eval.py) | Superseded exploratory results; not Appendix B.1 |

Run from the repository root. New runs write to their original output directories; do not overwrite the archived evidence in results/ivc.

## December 2026 audit

Use `notebooks/RetiGate_IVC_CPU_Reproduction.ipynb` and `reproducibility/cpu/` for the current matched tile-frontier and gate-only reproduction. The legacy `55_tile_granularity_pareto.py` and `05_Figure/fig5.py` contain historical constants; do not use them for the final manuscript. `43_self_assessment_partial.py` is exploratory (missing historical input and superseded retention harness). Run the original noise robustness experiment with `PYTHONHASHSEED=0` to match the recorded CPU run. Experiment 32 is archived under `results/fresh/20261215_exp32/`.
