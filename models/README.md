# Trained weights

Committed by the `train` GitHub Actions workflow (YOLOv8n, synthetic custom dataset).

| File | Use |
|---|---|
| `factory_safety.onnx` | default model for the app / CLI (ONNX Runtime, no PyTorch needed) |
| `factory_safety.pt` | Ultralytics checkpoint: fine-tune it, or run with `WEIGHTS=models/factory_safety.pt` |
| `metrics.json` | validation mAP / precision / recall |
| `results.png`, `confusion_matrix_normalized.png`, `val_batch0_pred.jpg` | training plots |
