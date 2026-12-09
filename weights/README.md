# Model Weights Directory

Large binary checkpoints (`.pt`, `.pth`, `.task`) exceed GitHub's 100 MB file size limit
and are excluded via `.gitignore`. Place the following 7 files in this folder before running SignBridge:

- `best_finetuned_shubert_encoder.pt` (336 MB)
- `best_classifier.pt` (1.7 MB)
- `face_dinov2_checkpoint.pth` (108 MB)
- `hands_dinov2_checkpoint.pth` (108 MB)
- `yolov8n.pt` (6.2 MB)
- `face_landmarker.task` (3.6 MB)
- `hand_landmarker.task` (7.5 MB)

`class_mapping.json` (100 WLASL classes) is already included.
