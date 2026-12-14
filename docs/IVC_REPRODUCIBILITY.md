# IVC reproducibility preparation

Status: work in progress; not a release or a claim of independent reproduction.

The IVC manuscript, *Motion Gives Boundaries, Not Extent*, reports KITTI test-split mAP@0.5 at input size 1248 and confidence 0.40: dense 44.92%, sparse 42.73%, retention 95.13%. The corresponding uploaded experiment artifact is `table_switched_map_dilate(1).csv` (14 sequences, 5,835 frames, 36,253 objects). The older `table_accuracy_retention_kitti.csv` is not the source of the manuscript headline.

The May 2026 repository implementation is superseded by the August v2 source bundle. Before release, import the original source and evaluation scripts, verify the exact configurations and all manuscript tables, reconcile legacy scripts, check dependencies and run tests. Preserve original experiment artifacts separately from superseded results. Do not create a DOI until the release snapshot is verified.
