"""
Turns raw YOLO detections into safety / QC decisions.

* PPE      : each person is matched with a helmet / bare head and a vest
* Zones    : restricted areas are found automatically from yellow-black hazard tape
             (OpenCV colour segmentation) and a person whose feet are inside is flagged
* Sizing   : garments are segmented inside their box, de-rotated, the half-chest width
             is measured and converted to cm using the detected 50 cm reference ruler
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import cv2
import numpy as np

from .config import RULER_LENGTH_CM, Rules, size_for


@dataclass
class Detection:
    cls: str
    conf: float
    box: tuple[float, float, float, float]  # x0, y0, x1, y1

    @property
    def center(self):
        return ((self.box[0] + self.box[2]) / 2, (self.box[1] + self.box[3]) / 2)

    @property
    def wh(self):
        return self.box[2] - self.box[0], self.box[3] - self.box[1]


@dataclass
class PersonResult:
    box: tuple
    conf: float
    helmet: bool | None      # None = head not visible / undecided
    vest: bool
    in_zone: bool
    violations: list[str] = field(default_factory=list)
    track_id: int | None = None


@dataclass
class GarmentResult:
    box: tuple
    conf: float
    chest_cm: float | None
    length_cm: float | None
    size: str
    calibrated: bool
    violations: list[str] = field(default_factory=list)
    track_id: int | None = None


@dataclass
class FrameResult:
    persons: list[PersonResult]
    garments: list[GarmentResult]
    zones: list[list[list[int]]]
    ruler: Detection | None
    ppc: float | None
    detections: list[Detection]

    @property
    def violation_count(self) -> int:
        return sum(len(p.violations) for p in self.persons) + sum(len(g.violations) for g in self.garments)

    def to_dict(self) -> dict:
        return {
            "persons": [asdict(p) for p in self.persons],
            "garments": [asdict(g) for g in self.garments],
            "zones": self.zones,
            "ppc": round(self.ppc, 3) if self.ppc else None,
            "violation_count": self.violation_count,
            "detections": [asdict(d) for d in self.detections],
        }


# ---------------------------------------------------------------- geometry helpers
def _inter(a, b) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    return max(0.0, w) * max(0.0, h)


def _area(a) -> float:
    return max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])


def iou(a, b) -> float:
    i = _inter(a, b)
    return i / (_area(a) + _area(b) - i + 1e-9)


def ioa(inner, outer) -> float:
    """intersection over the area of `inner`"""
    return _inter(inner, outer) / (_area(inner) + 1e-9)


# ---------------------------------------------------------------- PPE
def _assign(persons, items, region_fn, anchor_fn, min_ioa):
    """Globally greedy person<->item assignment by a fit score (best pairs first)."""
    pairs = []
    for pi, p in enumerate(persons):
        region = region_fn(p.box)
        ax, ay = anchor_fn(p.box)
        pw, ph = p.wh
        for ii, it in enumerate(items):
            ov = ioa(it.box, region)
            if ov < min_ioa:
                continue
            cx, cy = it.center
            # penalise items that are off the person's centre line / expected height
            dx = abs(cx - ax) / max(pw, 1)
            dy = abs(cy - ay) / max(ph, 1)
            pairs.append((ov - 1.5 * dx - 1.0 * dy + 0.2 * it.conf, pi, ii))
    out, used_p, used_i = {}, set(), set()
    for score, pi, ii in sorted(pairs, reverse=True):
        if pi in used_p or ii in used_i:
            continue
        out[pi] = (ii, score)
        used_p.add(pi)
        used_i.add(ii)
    return out


def match_ppe(persons, helmets, heads, vests):
    """Match helmets / bare heads / vests to persons (handles overlapping workers)."""
    head_region = lambda b: (b[0], b[1] - 0.05 * (b[3] - b[1]), b[2], b[1] + 0.32 * (b[3] - b[1]))  # noqa: E731
    head_anchor = lambda b: ((b[0] + b[2]) / 2, b[1] + 0.08 * (b[3] - b[1]))  # noqa: E731
    torso_region = lambda b: (b[0], b[1] + 0.1 * (b[3] - b[1]), b[2], b[1] + 0.65 * (b[3] - b[1]))  # noqa: E731
    torso_anchor = lambda b: ((b[0] + b[2]) / 2, b[1] + 0.33 * (b[3] - b[1]))  # noqa: E731

    tops = [("helmet", h) for h in helmets] + [("head", h) for h in heads]
    top_items = [t[1] for t in tops]
    top_match = _assign(persons, top_items, head_region, head_anchor, 0.5)
    vest_match = _assign(persons, vests, torso_region, torso_anchor, 0.55)

    results = []
    for pi, p in enumerate(persons):
        helmet = None
        if pi in top_match:
            helmet = tops[top_match[pi][0]][0] == "helmet"
        results.append(PersonResult(p.box, p.conf, helmet, pi in vest_match, False))
    return results


# ---------------------------------------------------------------- hazard zones
def detect_hazard_zones(img: np.ndarray, exclude_boxes=(), min_area_frac: float = 0.01) -> list[np.ndarray]:
    """Find areas outlined with yellow/black hazard tape. Returns convex polygons."""
    h, w = img.shape[:2]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    v_med = float(np.median(hsv[..., 2]))
    yellow = cv2.inRange(hsv, (18, 150, max(60, 0.55 * v_med)), (38, 255, 255))
    dark = cv2.inRange(hsv, (0, 0, 0), (180, 255, max(55, 0.45 * v_med)))
    for b in exclude_boxes:  # helmets, vests, people etc. are not tape
        x0, y0, x1, y1 = (int(v) for v in b)
        yellow[max(0, y0):max(0, y1), max(0, x0):max(0, x1)] = 0
    # Hazard tape = yellow/black stripes: count yellow<->dark alternations in a local
    # window. Solid yellow objects (bins, boxes) produce at most one or two edges.
    ys = (yellow > 0).astype(np.float32)
    ds = (dark > 0).astype(np.float32)
    trans_x = np.abs(np.diff(ys, axis=1, prepend=0)) * np.maximum(np.roll(ds, 2, 1), np.roll(ds, -2, 1))
    trans_y = np.abs(np.diff(ys, axis=0, prepend=0)) * np.maximum(np.roll(ds, 2, 0), np.roll(ds, -2, 0))
    win = max(15, w // 45) | 1
    dens_x = cv2.boxFilter(trans_x, -1, (win, win), normalize=False)
    dens_y = cv2.boxFilter(trans_y, -1, (win, win), normalize=False)
    # diagonal stripes alternate both horizontally and vertically; panel edges do not
    tape = ((dens_x >= 2) & (dens_y >= 2) & (dens_x + dens_y >= 5)).astype(np.uint8) * 255
    k = max(5, w // 120) | 1
    tape = cv2.bitwise_and(tape, cv2.dilate(yellow, np.ones((k, k), np.uint8)))
    tape = cv2.morphologyEx(tape, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    # keep only band-like fragments: corners of machines / boxes leave small specks
    n, labels, stats, _ = cv2.connectedComponentsWithStats(tape)
    keep = np.zeros(n, bool)
    for i in range(1, n):
        ext = max(stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT])
        keep[i] = stats[i, cv2.CC_STAT_AREA] >= 0.0006 * w * h and ext >= w / 20
    tape = np.where(keep[labels], 255, 0).astype(np.uint8)
    # People standing on the tape split it into fragments: group fragments that are
    # close to each other, then take the convex hull of each group.
    g = max(15, w // 7) | 1  # bridge gaps left by people standing on the tape
    groups = cv2.dilate(tape, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (g, g)))
    n, labels = cv2.connectedComponents(groups)
    zones = []
    for i in range(1, n):
        pts = cv2.findNonZero(cv2.bitwise_and(tape, tape, mask=(labels == i).astype(np.uint8)))
        if pts is None or len(pts) < 0.0015 * w * h:
            continue
        hull = cv2.convexHull(pts)
        hull_area = cv2.contourArea(hull)
        if hull_area < min_area_frac * w * h:
            continue
        if len(pts) / hull_area > 0.6:  # tape outlines an area -> thin band relative to hull
            continue
        zones.append(cv2.approxPolyDP(hull, 0.01 * cv2.arcLength(hull, True), True).reshape(-1, 2))
    return zones


def foot_point(box):
    return ((box[0] + box[2]) / 2, box[3] - 0.02 * (box[3] - box[1]))


def in_zones(pt, zones) -> bool:
    return any(cv2.pointPolygonTest(np.asarray(z, np.float32).reshape(-1, 1, 2), (float(pt[0]), float(pt[1])), False) >= 0
               for z in zones)


# ---------------------------------------------------------------- garment sizing
def ruler_ppc(ruler: Detection) -> float:
    w, h = ruler.wh
    return max(w, h) / RULER_LENGTH_CM


def garment_mask(img: np.ndarray, box) -> tuple[np.ndarray, tuple[int, int]]:
    """Segment the garment from the table inside a padded box. Returns mask + crop offset.

    The table is modelled by k-means colour clusters sampled from the crop border, so
    textured surfaces (wood grain, cutting-mat grids) and uneven lighting are handled.
    """
    h, w = img.shape[:2]
    bw, bh = box[2] - box[0], box[3] - box[1]
    pad = int(0.06 * max(bw, bh)) + 4
    x0, y0 = max(0, int(box[0]) - pad), max(0, int(box[1]) - pad)
    x1, y1 = min(w, int(box[2]) + pad), min(h, int(box[3]) + pad)
    crop = img[y0:y1, x0:x1]
    lab = cv2.cvtColor(cv2.GaussianBlur(crop, (7, 7), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    b = 6
    border = np.concatenate([lab[:b].reshape(-1, 3), lab[-b:].reshape(-1, 3),
                             lab[:, :b].reshape(-1, 3), lab[:, -b:].reshape(-1, 3)])
    k = 4 if len(border) > 40 else 1
    _, _, centers = cv2.kmeans(border, k, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5),
                               2, cv2.KMEANS_PP_CENTERS)
    dist = np.min(np.linalg.norm(lab[:, :, None, :] - centers[None, None], axis=3), axis=2)
    border_dist = np.min(np.linalg.norm(border[:, None, :] - centers[None], axis=2), axis=1)
    thr = max(12.0, float(np.percentile(border_dist, 99)) * 1.5)
    mask = (dist > thr).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n > 1:
        biggest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        mask = np.where(labels == biggest, 255, 0).astype(np.uint8)
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        mask = np.zeros_like(mask)
        cv2.drawContours(mask, cnts, -1, 255, -1)  # fill holes (prints, stripes)
    return mask, (x0, y0)


def measure_garment(img: np.ndarray, box, ppc: float) -> tuple[float, float] | None:
    """Return (half-chest width cm, body length cm) of a flat T-shirt."""
    mask, _ = garment_mask(img, box)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(c) < 400:
        return None
    # orientation from the minimum-area rectangle (the shirt is roughly upright)
    (cx, cy), (rw, rh), angle = cv2.minAreaRect(c)
    if angle > 45:
        angle -= 90
    elif angle < -45:
        angle += 90
    M = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
    up = cv2.warpAffine(mask, M, (mask.shape[1], mask.shape[0]), flags=cv2.INTER_NEAREST)
    ys, xs = np.nonzero(up)
    if len(ys) == 0:
        return None
    top, bottom = ys.min(), ys.max()
    length = bottom - top
    # chest = body width just below the sleeves (55%-80% down from the shoulders)
    widths = []
    for y in range(int(top + 0.55 * length), int(top + 0.8 * length)):
        row = np.nonzero(up[y])[0]
        if len(row):
            widths.append(row.max() - row.min() + 1)
    if not widths:
        return None
    chest_px = float(np.median(widths))
    return chest_px / ppc, length / ppc


# ---------------------------------------------------------------- main entry
def analyse(img: np.ndarray, dets: list[Detection], rules: Rules, zones: list | None = None) -> FrameResult:
    """zones: pass previously detected zones to skip zone detection (static cameras)."""
    dets = [d for d in dets if d.conf >= rules.conf]
    by = {k: [d for d in dets if d.cls == k] for k in ("person", "helmet", "head", "vest", "garment", "ruler")}

    persons = match_ppe(by["person"], by["helmet"], by["head"], by["vest"])

    if not rules.zone_check:
        zones = []
    elif zones is None:
        # only blank out yellow-ish gear; tape behind a worker's legs must stay visible
        exclude = [d.box for d in dets if d.cls in ("helmet", "vest", "garment", "ruler")]
        zones = [z.tolist() for z in detect_hazard_zones(img, exclude)] + list(rules.extra_zones)
    for p in persons:
        p.in_zone = bool(zones) and in_zones(foot_point(p.box), zones)
        if rules.require_helmet and p.helmet is False:
            p.violations.append("NO_HELMET")
        if rules.require_vest and not p.vest:
            p.violations.append("NO_VEST")
        if p.in_zone:
            p.violations.append("RESTRICTED_ZONE")

    ruler = max(by["ruler"], key=lambda d: d.conf) if by["ruler"] else None
    ppc = ruler_ppc(ruler) if ruler else rules.fallback_ppc
    garments = []
    for g in by["garment"]:
        x0, y0, x1, y1 = g.box
        touches_edge = x0 < 3 or y0 < 3 or x1 > img.shape[1] - 3 or y1 > img.shape[0] - 3
        m = measure_garment(img, g.box, ppc) if ppc and not touches_edge else None
        chest, length = m if m else (None, None)
        size = size_for(chest) if chest else "?"
        gr = GarmentResult(g.box, g.conf, round(chest, 1) if chest else None,
                           round(length, 1) if length else None, size, ruler is not None)
        if rules.target_size and size not in ("?", rules.target_size):
            gr.violations.append(f"SIZE_MISMATCH ({size}≠{rules.target_size})")
        garments.append(gr)

    return FrameResult(persons, garments, zones, ruler, ppc, dets)


def dets_from_labels(lines: list[str], w: int, h: int, names: list[str]) -> list[Detection]:
    """Utility for tests: YOLO label lines -> Detections with conf 1.0."""
    out = []
    for ln in lines:
        if not ln.strip():
            continue
        c, cx, cy, bw, bh = map(float, ln.split())
        out.append(Detection(names[int(c)], 1.0, ((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h)))
    return out


__all__ = ["Detection", "FrameResult", "analyse", "detect_hazard_zones", "measure_garment", "iou", "math"]
