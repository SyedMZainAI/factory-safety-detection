"""
Command-line inference: image, video file or live camera.

    python detect.py samples/floor_01.jpg
    python detect.py samples/floor_cctv.mp4 --save output/floor_annotated.mp4 --log output/events.csv
    python detect.py 0 --show                    # webcam / USB camera index
    python detect.py rtsp://user:pass@cam/stream --show --target-size M
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2

from safety.analysis import analyse
from safety.config import Rules
from safety.detector import Detector, find_default_weights
from safety.draw import annotate
from safety.tracking import EventLog

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", help="image / video path, camera index, or stream URL")
    ap.add_argument("--weights", default=None, help="model .onnx or .pt (default: models/factory_safety.onnx)")
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--target-size", choices=["S", "M", "L", "XL"], default=None)
    ap.add_argument("--no-helmet-rule", action="store_true")
    ap.add_argument("--no-vest-rule", action="store_true")
    ap.add_argument("--no-zones", action="store_true")
    ap.add_argument("--save", type=Path, help="write annotated image / video here")
    ap.add_argument("--log", type=Path, help="write violation events CSV here (video)")
    ap.add_argument("--show", action="store_true", help="display a window")
    a = ap.parse_args()

    weights = a.weights or find_default_weights(Path(__file__).parent)
    if not weights:
        raise SystemExit("No model found. Train one with train.py or pass --weights.")
    det = Detector(weights, conf=0.2)
    rules = Rules(conf=a.conf, target_size=a.target_size, require_helmet=not a.no_helmet_rule,
                  require_vest=not a.no_vest_rule, zone_check=not a.no_zones)

    src = a.source
    if Path(src).suffix.lower() in IMG_EXT:
        img = cv2.imread(src)
        res = analyse(img, det(img), rules)
        out = annotate(img, res)
        print(f"{len(res.persons)} workers, {len(res.garments)} garments, {res.violation_count} violations "
              f"({det.last_ms:.0f} ms inference)")
        for i, p in enumerate(res.persons, 1):
            print(f"  worker {i}: helmet={p.helmet} vest={p.vest} in_zone={p.in_zone} -> {p.violations or 'OK'}")
        for i, g in enumerate(res.garments, 1):
            print(f"  garment {i}: size {g.size}, chest {g.chest_cm} cm {g.violations or ''}")
        save = a.save or Path("output") / f"{Path(src).stem}_annotated.jpg"
        save.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(save), out)
        print("saved", save)
        if a.show:
            cv2.imshow("factory safety", out)
            cv2.waitKey(0)
        return

    cap = cv2.VideoCapture(int(src) if src.isdigit() else src)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open {src}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 15
    log = EventLog(fps=fps)
    writer = None
    times = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t0 = time.perf_counter()
        res = analyse(frame, det(frame), rules, zones=log.zones_for_next_frame())
        for e in log.update(res):
            print(f"[{e.time_s:7.2f}s] {e.kind:<16} {e.track:<10} {e.detail}")
        times = (times + [time.perf_counter() - t0])[-30:]
        out = annotate(frame, res, fps=len(times) / sum(times))
        if a.save:
            if writer is None:
                a.save.parent.mkdir(parents=True, exist_ok=True)
                writer = cv2.VideoWriter(str(a.save), cv2.VideoWriter_fourcc(*"mp4v"), fps, out.shape[1::-1])
            writer.write(out)
        if a.show:
            cv2.imshow("factory safety", out)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    cap.release()
    if writer:
        writer.release()
        print("saved", a.save)
    print("summary:", log.summary())
    if a.log:
        a.log.parent.mkdir(parents=True, exist_ok=True)
        a.log.write_text(log.to_csv())
        print("events ->", a.log)


if __name__ == "__main__":
    main()
