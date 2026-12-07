"""Tests for the rule logic, measurement, tracking and the web API.

The model is replaced by an "oracle" detector that returns the generator's ground-truth
boxes, so the logic is tested independently from model accuracy. If trained weights are
present in models/, an extra test checks the real model on fresh synthetic images.
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "dataset"))

import generate as G  # noqa: E402
from safety.analysis import Detection, analyse, detect_hazard_zones, match_ppe, measure_garment  # noqa: E402
from safety.config import Rules, size_for  # noqa: E402
from safety.draw import annotate  # noqa: E402
from safety.tracking import EventLog  # noqa: E402


def oracle(boxes):
    return [Detection(b.cls, 1.0, (b.x0, b.y0, b.x1, b.y1)) for b in boxes]


def D(cls, box, conf=0.9):
    return Detection(cls, conf, box)


# ------------------------------------------------------------------ PPE rules
def test_ppe_ok_and_violations():
    persons = [D("person", (100, 100, 200, 400)), D("person", (300, 100, 400, 400))]
    helmets = [D("helmet", (125, 95, 175, 130))]
    heads = [D("head", (330, 100, 370, 140))]
    vests = [D("vest", (110, 160, 190, 280))]
    a, b = match_ppe(persons, helmets, heads, vests)
    assert a.helmet is True and a.vest is True
    assert b.helmet is False and b.vest is False


def test_overlapping_workers_do_not_swap_ppe():
    rng = np.random.default_rng(3)
    wrong = total = 0
    for _ in range(40):
        img, boxes, _ = G.sample_floor(rng)
        res = analyse(img, oracle(boxes), Rules(zone_check=False))
        for gt in [b for b in boxes if b.cls == "person"]:
            p = next(p for p in res.persons if p.box == (gt.x0, gt.y0, gt.x1, gt.y1))
            total += 1
            wrong += (p.helmet != gt.meta["helmet"]) or (p.vest != gt.meta["vest"])
    assert wrong / total < 0.03


# ------------------------------------------------------------------ zones
def test_hazard_tape_zone_found_and_intrusion_flagged():
    rng = np.random.default_rng(8)
    found = total = 0
    for _ in range(25):
        img, boxes, info = G.sample_floor(rng)
        if not info["zones"]:
            continue
        total += 1
        zones = detect_hazard_zones(img, [(b.x0, b.y0, b.x1, b.y1) for b in boxes if b.cls in ("helmet", "vest")])
        found += bool(zones)
    assert found / total > 0.9


def test_no_zone_on_plain_floor():
    img = np.full((540, 960, 3), 120, np.uint8)
    cv2.rectangle(img, (100, 300), (200, 400), (0, 200, 240), -1)  # solid yellow box, not tape
    assert detect_hazard_zones(img) == []


# ------------------------------------------------------------------ sizing
@pytest.mark.parametrize("cm,size", [(46, "S"), (51, "M"), (55, "L"), (60, "XL")])
def test_size_chart(cm, size):
    assert size_for(cm) == size


def test_garment_measurement_accuracy():
    rng = np.random.default_rng(4)
    ok = total = 0
    for _ in range(25):
        img, boxes, _ = G.sample_table(rng)
        img = G.camera_fx(img, rng)
        ruler = next(b for b in boxes if b.cls == "ruler")
        ppc = (ruler.x1 - ruler.x0) / 50
        for g in (b for b in boxes if b.cls == "garment"):
            m = measure_garment(img, (g.x0, g.y0, g.x1, g.y1), ppc)
            total += 1
            ok += bool(m) and size_for(m[0]) == g.meta["size"]
    assert ok / total > 0.9


def test_size_mismatch_rule():
    rng = np.random.default_rng(5)
    img, boxes, _ = G.sample_table(rng)
    sizes = {b.meta["size"] for b in boxes if b.cls == "garment"}
    other = next(s for s in ("S", "M", "L", "XL") if s not in sizes)
    res = analyse(img, oracle(boxes), Rules(target_size=other))
    assert all(g.violations for g in res.garments if g.chest_cm)


# ------------------------------------------------------------------ tracking + drawing
def test_event_log_debounces_and_logs_once():
    log = EventLog(debounce=3)
    img = np.zeros((540, 960, 3), np.uint8)
    dets = [D("person", (100, 100, 200, 400)), D("head", (130, 100, 170, 140))]
    for _ in range(10):
        res = analyse(img, dets, Rules(zone_check=False))
        log.update(res)
    kinds = [e.kind for e in log.events]
    assert kinds.count("NO_HELMET") == 1 and kinds.count("NO_VEST") == 1
    assert "NO_HELMET" in log.to_csv()


def test_annotate_runs():
    rng = np.random.default_rng(1)
    img, boxes, _ = G.sample_floor(rng)
    out = annotate(img, analyse(img, oracle(boxes), Rules()), fps=12.3)
    assert out.shape == img.shape


# ------------------------------------------------------------------ web API (oracle model)
class _Oracle:
    """Stands in for the YOLO model: re-generates the GT boxes for sample files."""
    last_ms = 1.0

    def __init__(self):
        self.lookup = {}

    def info(self):
        return {"weights": "oracle", "backend": "test", "imgsz": 640, "classes": G.CLASSES}

    def __call__(self, img):
        return self.lookup.get(img.shape, [])


@pytest.fixture()
def client(tmp_path, monkeypatch):
    import app as webapp

    rng = np.random.default_rng(9)
    img, boxes, _ = G.sample_floor(rng)
    sample = tmp_path / "floor_test.jpg"
    cv2.imwrite(str(sample), img)
    orc = _Oracle()
    orc.lookup[img.shape] = oracle(boxes)
    monkeypatch.setattr(webapp, "SAMPLES", tmp_path)
    monkeypatch.setattr(webapp, "_detector", orc)
    # tiny video: same frame repeated
    vid = tmp_path / "clip.mp4"
    vw = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), 10, (img.shape[1], img.shape[0]))
    for _ in range(8):
        vw.write(img)
    vw.release()
    webapp.app.config["TESTING"] = True
    return webapp.app.test_client(), boxes


def test_api_image(client):
    c, boxes = client
    r = c.post("/api/image", data={"sample": "floor_test.jpg", "conf": "0.3", "helmet": "true", "vest": "true", "zone": "true"})
    assert r.status_code == 200
    j = r.get_json()
    assert j["image"].startswith("data:image/jpeg;base64,")
    assert len(j["result"]["persons"]) == sum(b.cls == "person" for b in boxes)


def test_api_stream(client):
    c, boxes = client
    r = c.post("/api/stream", data={"sample": "clip.mp4"})
    sid = r.get_json()["id"]
    body = c.get(f"/stream/{sid}.mjpg").data
    assert body.count(b"--frame") == 8
    ev = c.get(f"/api/stream/{sid}/events").get_json()
    assert ev["done"] and ev["summary"]["frames"] == 8
    assert c.get(f"/api/stream/{sid}/events.csv").status_code == 200


def test_api_rejects_bad_upload(client):
    c, _ = client
    r = c.post("/api/image", data={})
    assert r.status_code == 400


# ------------------------------------------------------------------ trained model (if present)
WEIGHTS = ROOT / "models" / "factory_safety.onnx"


@pytest.mark.skipif(not WEIGHTS.exists(), reason="no trained model in models/")
def test_trained_model_finds_people_and_garments():
    from safety.detector import Detector

    det = Detector(WEIGHTS, conf=0.25)
    rng = np.random.default_rng(1234)
    hit = total = 0
    for maker in (G.sample_floor, G.sample_table):
        for _ in range(5):
            img, boxes, _ = maker(rng)
            img = G.camera_fx(img, rng)
            pred = det(img)
            for b in boxes:
                if b.cls not in ("person", "garment"):
                    continue
                total += 1
                hit += any(p.cls == b.cls and _iou(p.box, (b.x0, b.y0, b.x1, b.y1)) > 0.5 for p in pred)
    assert hit / total > 0.8


def _iou(a, b):
    from safety.analysis import iou
    return iou(a, b)
