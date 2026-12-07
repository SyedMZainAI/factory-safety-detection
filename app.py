"""
Factory Safety Detection — demo web app.

    python app.py      -> http://127.0.0.1:5000
    WEIGHTS=path/to/model.pt python app.py      # use your own YOLOv8 model
"""
from __future__ import annotations

import base64
import json
import os
import tempfile
import threading
import time
import uuid
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, Response, abort, jsonify, render_template, request, send_from_directory

from safety.analysis import analyse
from safety.config import Rules
from safety.detector import Detector, find_default_weights
from safety.draw import annotate
from safety.tracking import EventLog

ROOT = Path(__file__).parent
SAMPLES = ROOT / "samples"
UPLOADS = Path(tempfile.gettempdir()) / "factory_safety_uploads"
UPLOADS.mkdir(exist_ok=True)
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VID_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm"}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 200 * 1024 * 1024
app.json.sort_keys = False

_detector: Detector | None = None
_det_lock = threading.Lock()
STREAMS: dict[str, dict] = {}


def detector() -> Detector:
    global _detector
    if _detector is None:
        w = os.environ.get("WEIGHTS") or find_default_weights(ROOT)
        if not w:
            raise RuntimeError("No model found in models/. Train one (see README) or set WEIGHTS=...")
        _detector = Detector(w, conf=0.2)
    return _detector


def rules_from(data) -> Rules:
    g = lambda k, d: data.get(k, d)  # noqa: E731
    as_bool = lambda v: str(v).lower() in ("1", "true", "on", "yes")  # noqa: E731
    target = g("target_size", "") or None
    return Rules(conf=float(g("conf", 0.35)), require_helmet=as_bool(g("helmet", True)),
                 require_vest=as_bool(g("vest", True)), zone_check=as_bool(g("zone", True)),
                 target_size=target if target in ("S", "M", "L", "XL") else None)


def b64jpg(img, max_w=None, q=82) -> str:
    if max_w and img.shape[1] > max_w:
        img = cv2.resize(img, (max_w, int(img.shape[0] * max_w / img.shape[1])), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


def _source_path(kind_ext: set) -> Path:
    if "file" in request.files and request.files["file"].filename:
        f = request.files["file"]
        ext = Path(f.filename).suffix.lower()
        if ext not in kind_ext:
            abort(Response(json.dumps({"error": f"Unsupported file type {ext}"}), 400, mimetype="application/json"))
        p = UPLOADS / f"{uuid.uuid4().hex}{ext}"
        f.save(p)
        return p
    name = Path(request.form.get("sample", "")).name
    p = SAMPLES / name
    if not name or not p.exists() or p.suffix.lower() not in kind_ext:
        abort(Response(json.dumps({"error": "No file uploaded"}), 400, mimetype="application/json"))
    return p


# ------------------------------------------------------------------------- pages
@app.get("/")
def index():
    samples = sorted(p.name for p in SAMPLES.iterdir() if p.suffix.lower() in IMG_EXT | VID_EXT)
    return render_template("index.html", samples=samples)


@app.get("/samples/<path:name>")
def sample_file(name):
    return send_from_directory(SAMPLES, name)


@app.get("/thumb/<path:name>")
def thumb(name):
    p = SAMPLES / Path(name).name
    if not p.exists():
        abort(404)
    if p.suffix.lower() in VID_EXT:
        cap = cv2.VideoCapture(str(p))
        cap.set(cv2.CAP_PROP_POS_FRAMES, 40)
        ok, img = cap.read()
        cap.release()
    else:
        img = cv2.imread(str(p))
    img = cv2.resize(img, (240, 135), interpolation=cv2.INTER_AREA)
    return Response(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes(), mimetype="image/jpeg")


@app.get("/api/health")
def health():
    info = {"status": "ok"}
    try:
        info["model"] = detector().info()
    except Exception as exc:
        info["model"] = {"error": str(exc)}
    m = ROOT / "models" / "metrics.json"
    if m.exists():
        info["metrics"] = json.loads(m.read_text())
    return jsonify(info)


# ------------------------------------------------------------------------- images
@app.post("/api/image")
def api_image():
    path = _source_path(IMG_EXT)
    img = cv2.imread(str(path))
    if img is None:
        return jsonify(error="Could not read image"), 400
    rules = rules_from(request.form)
    t0 = time.perf_counter()
    with _det_lock:
        dets = detector()(img)
        infer_ms = detector().last_ms
    res = analyse(img, dets, rules)
    total_ms = (time.perf_counter() - t0) * 1000
    out = annotate(img, res)
    return jsonify(file=path.name if path.parent == SAMPLES else "upload", image=b64jpg(out, 1280),
                   inference_ms=round(infer_ms, 1), total_ms=round(total_ms, 1), result=res.to_dict())


# ------------------------------------------------------------------------- video
@app.post("/api/stream")
def api_stream_start():
    path = _source_path(VID_EXT)
    sid = uuid.uuid4().hex[:10]
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return jsonify(error="Could not open video"), 400
    fps = cap.get(cv2.CAP_PROP_FPS) or 15
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()
    STREAMS[sid] = {"path": path, "rules": rules_from(request.form), "log": EventLog(fps=fps), "done": False,
                    "stop": False, "fps": 0.0, "src_fps": fps, "frames": frames, "pos": 0, "created": time.time()}
    for k in [k for k, v in STREAMS.items() if time.time() - v["created"] > 3600]:
        STREAMS.pop(k, None)
    return jsonify(id=sid, fps=fps, frames=frames)


def _snapshot(frame, box, pad=0.15):
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = box
    px, py = (x1 - x0) * pad, (y1 - y0) * pad
    crop = frame[max(0, int(y0 - py)):min(h, int(y1 + py)), max(0, int(x0 - px)):min(w, int(x1 + px))]
    if crop.size == 0:
        return None
    s = 110 / max(crop.shape[:2])
    return b64jpg(cv2.resize(crop, None, fx=s, fy=s), q=75)


def _frames(sid):
    st = STREAMS[sid]
    cap = cv2.VideoCapture(str(st["path"]))
    log, rules = st["log"], st["rules"]
    frame_time = 1.0 / st["src_fps"]
    times = []
    try:
        while not st["stop"]:
            t0 = time.perf_counter()
            ok, frame = cap.read()
            if not ok:
                break
            with _det_lock:
                dets = detector()(frame)
            res = analyse(frame, dets, rules, zones=log.zones_for_next_frame())
            new = log.update(res)
            times.append(time.perf_counter() - t0)
            times = times[-20:]
            st["fps"] = len(times) / sum(times)
            st["pos"] += 1
            out = annotate(frame, res, fps=st["fps"])
            for e in new:
                kind, tid = e.track.split(" ")
                items = res.persons if kind == "worker" else res.garments
                obj = next((o for o in items if str(o.track_id) == tid), None)
                if obj is not None:
                    e.snapshot = _snapshot(out, obj.box)
            jpg = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
            # play no faster than the source video (real-time)
            spare = frame_time - (time.perf_counter() - t0)
            if spare > 0:
                time.sleep(spare)
    finally:
        cap.release()
        st["done"] = True


@app.get("/stream/<sid>.mjpg")
def stream(sid):
    if sid not in STREAMS:
        abort(404)
    return Response(_frames(sid), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.get("/api/stream/<sid>/events")
def stream_events(sid):
    st = STREAMS.get(sid) or abort(404)
    since = int(request.args.get("since", 0))
    from dataclasses import asdict
    evs = [asdict(e) for e in st["log"].events if e.id > since]
    return jsonify(events=evs, summary=st["log"].summary(), done=st["done"], fps=round(st["fps"], 1),
                   pos=st["pos"], frames=st["frames"])


@app.post("/api/stream/<sid>/stop")
def stream_stop(sid):
    st = STREAMS.get(sid) or abort(404)
    st["stop"] = True
    return jsonify(ok=True)


@app.get("/api/stream/<sid>/events.csv")
def stream_csv(sid):
    st = STREAMS.get(sid) or abort(404)
    return Response(st["log"].to_csv(), mimetype="text/csv",
                    headers={"Content-Disposition": "attachment; filename=violations.csv"})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), threaded=True,
            debug=os.environ.get("FLASK_DEBUG") == "1")
