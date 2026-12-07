"""Lightweight IoU tracker + violation event log for video streams."""
from __future__ import annotations

import csv
import io
import time
from dataclasses import asdict, dataclass

from .analysis import FrameResult, iou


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
    def __init__(self, prefix: str, max_age: int = 12, min_iou: float = 0.25):
        self.prefix, self.max_age, self.min_iou = prefix, max_age, min_iou
        self.tracks: dict[int, dict] = {}
        self.next_id = 1

    def update(self, boxes: list[tuple]) -> list[int]:
        ids = [-1] * len(boxes)
        pairs = sorted(((iou(t["box"], b), tid, i) for tid, t in self.tracks.items() for i, b in enumerate(boxes)),
                       reverse=True)
        used_t, used_b = set(), set()
        for score, tid, i in pairs:
            if score < self.min_iou or tid in used_t or i in used_b:
                continue
            ids[i] = tid
            used_t.add(tid)
            used_b.add(i)
        for i, b in enumerate(boxes):
            if ids[i] == -1:
                ids[i] = self.next_id
                self.tracks[self.next_id] = {"box": b, "age": 0, "streak": {}, "logged": set(), "hits": 0}
                self.next_id += 1
            t = self.tracks[ids[i]]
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

    def update(self, res: FrameResult) -> list[Event]:
        self.frame += 1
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
                out.append(self._event(key, f"{kind} {tid}", (full + " " + detail).strip()))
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
