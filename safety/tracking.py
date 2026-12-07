"""Lightweight IoU tracker + violation event log for video streams."""
from __future__ import annotations

import csv
import io
import time
from dataclasses import asdict, dataclass

import cv2
import numpy as np

from .analysis import FrameResult, in_zones, foot_point, iou


@dataclass
class Event:
    id: int
    kind: str            # NO_HELMET / NO_VEST / RESTRICTED_ZONE / SIZE_MISMATCH / GARMENT
    track: str           # e.g. "worker 3" / "garment 2"
    first_frame: int
    time_s: float
    detail: str
    snapshot: str | None = None   # base64 jpeg thumbnail (filled in by the app)


class _Tracks:
    """IoU tracker with constant-velocity prediction, so IDs survive short occlusions
    (e.g. two workers crossing)."""

    def __init__(self, prefix: str, max_age: int = 30, min_iou: float = 0.2):
        self.prefix, self.max_age, self.min_iou = prefix, max_age, min_iou
        self.tracks: dict[int, dict] = {}
        self.next_id = 1

    @staticmethod
    def _predict(t):
        vx, vy = t["v"]
        k = t["age"] + 1
        x0, y0, x1, y1 = t["box"]
        return (x0 + vx * k, y0 + vy * k, x1 + vx * k, y1 + vy * k)

    @staticmethod
    def _score(pred, box):
        s = iou(pred, box)
        if s > 0:
            return s
        # no overlap: allow a weak match on centre distance for lost tracks
        pw = pred[2] - pred[0]
        d = abs((pred[0] + pred[2]) / 2 - (box[0] + box[2]) / 2) + abs((pred[1] + pred[3]) / 2 - (box[1] + box[3]) / 2)
        size = min(pw, box[2] - box[0]) / max(pw, box[2] - box[0], 1e-6)
        return max(0.0, 0.15 * (1 - d / max(pw, 1))) * size

    def update(self, boxes: list[tuple]) -> list[int]:
        ids = [-1] * len(boxes)
        pairs = []
        for tid, t in self.tracks.items():
            pred = self._predict(t)
            for i, b in enumerate(boxes):
                sc = self._score(pred, b)
                thr = self.min_iou if t["age"] == 0 else 0.05
                if sc >= thr:
                    pairs.append((sc, tid, i))
        used_t, used_b = set(), set()
        for score, tid, i in sorted(pairs, reverse=True):
            if tid in used_t or i in used_b:
                continue
            ids[i] = tid
            used_t.add(tid)
            used_b.add(i)
        for i, b in enumerate(boxes):
            if ids[i] == -1:
                ids[i] = self.next_id
                self.tracks[self.next_id] = {"box": b, "age": 0, "v": (0.0, 0.0), "streak": {}, "logged": set(), "hits": 0}
                self.next_id += 1
                continue
            t = self.tracks[ids[i]]
            k = t["age"] + 1
            cx_old, cy_old = (t["box"][0] + t["box"][2]) / 2, (t["box"][1] + t["box"][3]) / 2
            cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            vx, vy = (cx - cx_old) / k, (cy - cy_old) / k
            t["v"] = (0.7 * t["v"][0] + 0.3 * vx, 0.7 * t["v"][1] + 0.3 * vy)
            t["box"], t["age"] = b, 0
            t["hits"] += 1
        for tid in list(self.tracks):
            if tid not in ids:
                self.tracks[tid]["age"] += 1
                if self.tracks[tid]["age"] > self.max_age:
                    del self.tracks[tid]
        return ids


class EventLog:
    """Assigns track ids to persons/garments and logs each violation once per track."""

    def __init__(self, debounce: int = 3, fps: float = 15.0):
        self.debounce, self.fps = debounce, fps
        self.people = _Tracks("worker")
        self.items = _Tracks("garment")
        self.events: list[Event] = []
        self.frame = 0
        self.started = time.time()
        self.zones = None  # cached hazard zones (static camera)
        self._zones_frame = 0

    def zones_for_next_frame(self, every: int = 15):
        """Return cached zones, or None when they should be re-detected this frame."""
        return None if self.frame % every == 0 else self.zones

    def update(self, res: FrameResult) -> list[Event]:
        self.frame += 1
        # static camera: keep the most complete zone outline seen recently, so a worker
        # standing on the tape doesn't shrink the restricted area
        area = lambda zs: sum(cv2.contourArea(np.asarray(z, np.float32)) for z in zs)  # noqa: E731
        if self.zones is None or area(res.zones) >= 0.85 * area(self.zones) or self.frame - self._zones_frame > 300:
            self.zones, self._zones_frame = res.zones, self.frame
        else:
            res.zones = self.zones
            for p in res.persons:  # re-evaluate intrusion against the kept outline
                inside = bool(res.zones) and in_zones(foot_point(p.box), res.zones)
                if inside != p.in_zone:
                    p.in_zone = inside
                    p.violations = [v for v in p.violations if v != "RESTRICTED_ZONE"]
                    if inside:
                        p.violations.append("RESTRICTED_ZONE")
        new = []
        for p, tid in zip(res.persons, self.people.update([p.box for p in res.persons])):
            p.track_id = tid
            new += self._check(self.people.tracks[tid], tid, "worker", p.violations, "")
        for g, tid in zip(res.garments, self.items.update([g.box for g in res.garments])):
            g.track_id = tid
            t = self.items.tracks[tid]
            # log each garment measurement once it has been seen for a few frames
            if g.chest_cm and "GARMENT" not in t["logged"] and t["hits"] >= self.debounce:
                t["logged"].add("GARMENT")
                new.append(self._event("GARMENT", f"garment {tid}", f"size {g.size} · chest {g.chest_cm} cm"))
            new += self._check(t, tid, "garment", g.violations, f"chest {g.chest_cm} cm")
        self.events += new
        return new

    def _check(self, t, tid, kind, violations, detail):
        out = []
        current = {v.split(" ")[0]: v for v in violations}
        for key in list(t["streak"]):
            if key not in current:
                t["streak"][key] = 0
        for key, full in current.items():
            t["streak"][key] = t["streak"].get(key, 0) + 1
            if t["streak"][key] >= self.debounce and key not in t["logged"]:
                t["logged"].add(key)
                extra = full[len(key):].strip(" ()")  # e.g. "L≠M" for SIZE_MISMATCH
                text = f"measured {extra.replace('≠', ', batch target ')} · {detail}" if extra else detail
                out.append(self._event(key, f"{kind} {tid}", text.strip(" ·")))
        return out

    def _event(self, kind, track, detail):
        return Event(len(self.events) + 1, kind, track, self.frame, round(self.frame / self.fps, 2), detail)

    def summary(self) -> dict:
        counts = {}
        for e in self.events:
            counts[e.kind] = counts.get(e.kind, 0) + 1
        return {"frames": self.frame, "events": len(self.events), "by_kind": counts,
                "workers_seen": self.people.next_id - 1, "garments_seen": self.items.next_id - 1}

    def to_csv(self) -> str:
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=["id", "kind", "track", "first_frame", "time_s", "detail"])
        w.writeheader()
        for e in self.events:
            d = asdict(e)
            d.pop("snapshot")
            w.writerow(d)
        return buf.getvalue()
