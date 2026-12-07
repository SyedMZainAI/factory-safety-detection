"""
Train YOLOv8 on the custom (synthetic) dataset and export ONNX for the app.

    pip install -r requirements-train.txt
    python dataset/generate.py --out data/synthetic --train 900 --val 150
    python train.py --data data/synthetic/data.yaml --epochs 40

Outputs: models/factory_safety.pt, models/factory_safety.onnx, models/metrics.json

Swap in a real dataset (same 6 class names, YOLO format) with --data path/to/data.yaml.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/synthetic/data.yaml")
    ap.add_argument("--model", default="yolov8n.pt", help="starting weights (COCO-pretrained YOLOv8n)")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--hours", type=float, default=None, help="optional wall-clock training budget")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="models")
    a = ap.parse_args()

    from ultralytics import YOLO

    model = YOLO(a.model)
    kw = dict(data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device=a.device,
              project=str(Path("runs").resolve()), name="factory_safety", exist_ok=True, patience=15, plots=True,
              # synthetic scenes are side-view CCTV: no vertical flips, mild HSV so hi-vis colours stay hi-vis
              flipud=0.0, fliplr=0.5, hsv_h=0.01, hsv_s=0.5, hsv_v=0.35, mosaic=1.0, close_mosaic=5)
    if a.hours:
        kw["time"] = a.hours
    model.train(**kw)

    # newer Ultralytics versions may nest the run directory; ask the trainer where it saved
    save_dir = Path(model.trainer.save_dir)
    best = Path(model.trainer.best)
    if not best.exists():
        best = next(Path("runs").rglob("best.pt"))
        save_dir = best.parent.parent
    out = Path(a.out)
    out.mkdir(exist_ok=True)
    shutil.copy(best, out / "factory_safety.pt")

    trained = YOLO(str(best))
    metrics = trained.val(data=a.data, imgsz=a.imgsz, device=a.device, plots=False)
    names = trained.names
    per_class = {names[int(c)]: round(float(m), 3) for c, m in zip(metrics.box.ap_class_index, metrics.box.maps[metrics.box.ap_class_index])}
    summary = {
        "mAP50": round(float(metrics.box.map50), 3),
        "mAP50-95": round(float(metrics.box.map), 3),
        "precision": round(float(metrics.box.mp), 3),
        "recall": round(float(metrics.box.mr), 3),
        "per_class_mAP50-95": per_class,
        "epochs": int(model.trainer.epoch) + 1,  # actual (a time budget can stop early)
        "imgsz": a.imgsz,
    }
    (out / "metrics.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))

    onnx_path = trained.export(format="onnx", imgsz=a.imgsz, opset=12, simplify=True, dynamic=False)
    shutil.copy(onnx_path, out / "factory_safety.onnx")
    for name in ("results.png", "confusion_matrix_normalized.png", "val_batch0_pred.jpg"):
        p = save_dir / name
        if p.exists():
            shutil.copy(p, out / name)
    print("saved to", out.resolve())


if __name__ == "__main__":
    main()
