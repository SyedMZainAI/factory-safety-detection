"""
Synthetic "custom dataset" generator for the factory-safety demo.

Two kinds of scenes are rendered with OpenCV and auto-labelled in YOLO format:

  floor  - side-view CCTV of a factory floor: workers (with / without helmet and
           hi-vis vest), machines, clutter and a restricted area marked with
           yellow/black hazard tape.
  table  - overhead camera above a cutting / QC table: T-shirts of known size
           (S / M / L / XL) lying next to a 50 cm reference ruler.

Classes (see safety/config.py):
  0 person   1 helmet   2 head (bare head = no helmet)   3 vest   4 garment   5 ruler

Usage
  python dataset/generate.py --out data/synthetic --train 900 --val 150
  python dataset/generate.py --samples samples/          # demo images + videos for the app
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

W, H = 960, 540
CLASSES = ["person", "helmet", "head", "vest", "garment", "ruler"]
CID = {n: i for i, n in enumerate(CLASSES)}

# Half-chest width ranges (cm) used to draw garments of each size; must agree with
# safety/config.py SIZE_CHART (S < 49 <= M < 53 <= L < 57 <= XL)
SIZE_DRAW_RANGES = {"S": (44.5, 47.5), "M": (50.0, 52.0), "L": (54.0, 56.0), "XL": (58.5, 61.5)}

SHIRT_COLORS = [(140, 90, 40), (120, 120, 120), (220, 220, 215), (60, 60, 150), (70, 110, 60),
                (40, 40, 40), (160, 130, 100), (110, 70, 110), (90, 140, 170), (190, 160, 120)]
TROUSERS = [(50, 40, 30), (60, 60, 60), (90, 70, 40), (35, 35, 45), (110, 100, 80)]
SKIN = [(160, 190, 230), (120, 160, 210), (90, 130, 180), (60, 95, 140), (140, 175, 220)]
HELMET_COLORS = [(0, 220, 255), (240, 240, 240), (0, 140, 255), (200, 120, 30), (40, 40, 220)]
VEST_COLORS = [(0, 120, 255), (0, 255, 200), (30, 200, 255)]  # BGR hi-vis orange, lime, yellow
GARMENT_COLORS = [(40, 40, 200), (200, 80, 30), (30, 30, 30), (245, 245, 245), (60, 160, 60),
                  (150, 60, 150), (0, 140, 230), (120, 120, 120), (200, 170, 90), (90, 60, 30)]


@dataclass
class Box:
    cls: str
    x0: float
    y0: float
    x1: float
    y1: float
    meta: dict = field(default_factory=dict)

    def clip(self) -> "Box | None":
        x0, y0 = max(0, self.x0), max(0, self.y0)
        x1, y1 = min(W - 1, self.x1), min(H - 1, self.y1)
        full = (self.x1 - self.x0) * (self.y1 - self.y0)
        if x1 - x0 < 4 or y1 - y0 < 4 or full <= 0 or (x1 - x0) * (y1 - y0) / full < 0.35:
            return None
        return Box(self.cls, x0, y0, x1, y1, self.meta)

    def yolo(self) -> str:
        cx, cy = (self.x0 + self.x1) / 2 / W, (self.y0 + self.y1) / 2 / H
        return f"{CID[self.cls]} {cx:.6f} {cy:.6f} {(self.x1 - self.x0) / W:.6f} {(self.y1 - self.y0) / H:.6f}"


def _c(rng, palette, jitter=18):
    base = np.array(palette[rng.integers(len(palette))], float)
    return tuple(int(v) for v in np.clip(base + rng.normal(0, jitter, 3), 0, 255))


def _shade(color, k):
    return tuple(int(np.clip(v * k, 0, 255)) for v in color)


# =========================================================================== floor scene
@dataclass
class Floor:
    img: np.ndarray
    horizon: int
    zones: list  # list of np.ndarray polygons (outer border of hazard tape)


def _stripes(h, w, period, angle_sign=1):
    yy, xx = np.mgrid[0:h, 0:w]
    s = ((xx + angle_sign * yy) // max(2, period // 2)) % 2
    out = np.zeros((h, w, 3), np.uint8)
    out[s == 0] = (0, 210, 250)   # yellow (BGR)
    out[s == 1] = (25, 25, 25)    # black
    return out


def _hazard_zone(img, rng, poly, tape):
    mask_outer = np.zeros(img.shape[:2], np.uint8)
    cv2.fillPoly(mask_outer, [poly], 255)
    inner = cv2.erode(mask_outer, np.ones((tape * 2 + 1, tape * 2 + 1), np.uint8))
    band = cv2.subtract(mask_outer, inner)
    pattern = _stripes(H, W, period=int(rng.integers(14, 26)), angle_sign=rng.choice([-1, 1]))
    if rng.random() < 0.6:  # faint tinted fill inside the zone
        tint = img.copy()
        tint[inner > 0] = (tint[inner > 0] * 0.8 + np.array([0, 60, 80])).clip(0, 255)
        img[:] = tint
    img[band > 0] = pattern[band > 0]


def render_floor(rng) -> Floor:
    img = np.zeros((H, W, 3), np.uint8)
    horizon = int(rng.integers(150, 230))
    wall = np.array(_c(rng, [(170, 165, 150), (190, 185, 175), (140, 150, 150), (120, 130, 140)], 12), float)
    floor = np.array(_c(rng, [(120, 120, 115), (110, 130, 110), (130, 120, 100), (95, 100, 105)], 10), float)

    # wall with vertical gradient + panels / windows
    for y in range(horizon):
        img[y] = (wall * (0.85 + 0.15 * y / horizon)).clip(0, 255)
    for x in range(int(rng.integers(0, 80)), W, int(rng.integers(120, 220))):
        cv2.line(img, (x, 0), (x, horizon), _shade(wall, 0.8), 2)
    for _ in range(rng.integers(0, 4)):
        wx, ww = int(rng.integers(0, W - 120)), int(rng.integers(60, 140))
        cv2.rectangle(img, (wx, 20), (wx + ww, min(horizon - 30, 20 + ww // 2)), (210, 200, 180), -1)
        cv2.rectangle(img, (wx, 20), (wx + ww, min(horizon - 30, 20 + ww // 2)), (90, 90, 90), 3)
    if rng.random() < 0.7:  # overhead pipe
        py = int(rng.integers(15, max(20, horizon - 60)))
        cv2.line(img, (0, py), (W, py), (90, 90, 95), int(rng.integers(6, 14)))

    # floor with perspective tint + epoxy lines
    for y in range(horizon, H):
        t = (y - horizon) / (H - horizon)
        img[y] = (floor * (0.8 + 0.25 * t)).clip(0, 255)
    vx = int(rng.integers(W // 4, 3 * W // 4))
    for k in range(-6, 8):
        cv2.line(img, (vx, horizon), (vx + k * 220, H), _shade(floor, 0.88), 1)
    if rng.random() < 0.6:  # green walkway lines
        y0 = int(rng.integers(horizon + 40, H - 40))
        cv2.line(img, (0, y0), (W, y0 + int(rng.integers(-40, 40))), (60, 170, 60), 5)

    zones = []
    # machines along the back wall; first one may get a hazard zone in front
    n_mach = int(rng.integers(1, 4))
    for i in range(n_mach):
        mw, mh = int(rng.integers(140, 260)), int(rng.integers(110, 200))
        mx = int(rng.integers(-40, W - mw + 40))
        base = horizon + int(rng.integers(10, 60))
        col = _c(rng, [(110, 130, 90), (140, 110, 70), (120, 120, 125), (70, 90, 130)], 10)
        cv2.rectangle(img, (mx, base - mh), (mx + mw, base), col, -1)
        cv2.rectangle(img, (mx, base - mh), (mx + mw, base), _shade(col, 0.55), 3)
        cv2.rectangle(img, (mx + 12, base - mh + 14), (mx + mw // 2, base - mh // 2), _shade(col, 1.25), -1)
        cv2.circle(img, (mx + mw - 30, base - mh + 30), 10, (0, 0, 200), -1)
        cv2.line(img, (mx, base), (mx + mw, base), (30, 30, 30), 4)

        if i == 0 and rng.random() < 0.85:
            zw = mw + int(rng.integers(40, 160))
            zd = int(rng.integers(90, 190))  # depth on the floor
            zx = mx - (zw - mw) // 2
            y_top, y_bot = base + 4, min(H - 8, base + zd)
            skew = int((y_bot - y_top) * 0.35)
            poly = np.array([[zx, y_top], [zx + zw, y_top], [zx + zw + skew, y_bot], [zx - skew, y_bot]], np.int32)
            _hazard_zone(img, rng, poly, tape=int(rng.integers(7, 13)))
            zones.append(poly)

    # clutter: boxes / pallets / bins (some yellow-ish to make zone detection non-trivial)
    for _ in range(rng.integers(0, 5)):
        bw, bh = int(rng.integers(30, 90)), int(rng.integers(25, 70))
        bx, by = int(rng.integers(0, W - bw)), int(rng.integers(horizon + 20, H - 5))
        col = _c(rng, [(60, 120, 170), (80, 150, 200), (40, 90, 140), (0, 180, 230)], 15)
        cv2.rectangle(img, (bx, by - bh), (bx + bw, by), col, -1)
        cv2.rectangle(img, (bx, by - bh), (bx + bw, by), _shade(col, 0.6), 2)
    return Floor(img, horizon, zones)


def worker_height(foot_y: float, horizon: int) -> float:
    t = (foot_y - horizon) / max(1, H - horizon)
    return 150 + t * 200


@dataclass
class Worker:
    x: float
    foot_y: float
    helmet: bool
    vest: bool
    shirt: tuple
    trousers: tuple
    skin: tuple
    helmet_color: tuple
    vest_color: tuple
    hair: tuple
    facing: int = 1
    phase: float = 0.0
    arm_up: bool = False


def random_worker(rng, x, foot_y) -> Worker:
    return Worker(
        x=x, foot_y=foot_y,
        helmet=rng.random() < 0.6, vest=rng.random() < 0.6,
        shirt=_c(rng, SHIRT_COLORS), trousers=_c(rng, TROUSERS, 10), skin=_c(rng, SKIN, 10),
        helmet_color=_c(rng, HELMET_COLORS, 8), vest_color=_c(rng, VEST_COLORS, 10),
        hair=_c(rng, [(20, 20, 25), (30, 40, 60), (15, 15, 15), (60, 70, 90)], 8),
        facing=int(rng.choice([-1, 1])), phase=float(rng.uniform(0, 2 * np.pi)), arm_up=rng.random() < 0.2,
    )


def draw_worker(img, w: Worker, horizon: int) -> list[Box]:
    h = worker_height(w.foot_y, horizon)
    cx, fy = w.x, w.foot_y
    r = 0.065 * h
    head_c = (cx + w.facing * 0.01 * h, fy - h + r)
    torso_top = head_c[1] + r + 0.02 * h
    hip = torso_top + 0.33 * h
    tw = 0.24 * h
    lw = max(3, int(0.085 * h))
    aw = max(3, int(0.06 * h))
    swing = math.sin(w.phase)
    P = lambda x, y: (int(round(x)), int(round(y)))  # noqa: E731

    # legs + shoes
    for side, s in ((-1, swing), (1, -swing)):
        hx = cx + side * tw * 0.22
        foot_x = hx + s * 0.12 * h
        cv2.line(img, P(hx, hip), P(foot_x, fy - 0.03 * h), w.trousers, lw)
        cv2.ellipse(img, P(foot_x + w.facing * 0.03 * h, fy - 0.015 * h), (int(0.05 * h), int(0.02 * h) + 1),
                    0, 0, 360, (25, 25, 25), -1)
    # back arm
    sh_y = torso_top + 0.04 * h
    cv2.line(img, P(cx - w.facing * tw * 0.42, sh_y), P(cx - w.facing * tw * 0.5 - swing * 0.1 * h, hip + 0.04 * h),
             _shade(w.shirt, 0.8), aw)
    # torso (rounded)
    tl, br = P(cx - tw / 2, torso_top), P(cx + tw / 2, hip + 0.02 * h)
    cv2.rectangle(img, tl, br, w.shirt, -1)
    cv2.ellipse(img, P(cx, torso_top + 0.02 * h), (int(tw / 2), int(0.04 * h)), 0, 180, 360, w.shirt, -1)
    boxes = []
    if w.vest:
        vt = torso_top - 0.005 * h
        vb = hip + 0.03 * h
        vx0, vx1 = cx - tw * 0.55, cx + tw * 0.55
        poly = np.array([P(vx0, vt + 0.03 * h), P(cx - tw * 0.18, vt), P(cx, vt + 0.1 * h), P(cx + tw * 0.18, vt),
                         P(vx1, vt + 0.03 * h), P(vx1, vb), P(vx0, vb)], np.int32)
        cv2.fillPoly(img, [poly], w.vest_color)
        for k in (0.45, 0.72):
            yk = vt + (vb - vt) * k
            cv2.rectangle(img, P(vx0, yk), P(vx1, yk + 0.025 * h), (215, 215, 210), -1)
        boxes.append(Box("vest", vx0, vt, vx1, vb))
    # front arm
    if w.arm_up:
        hand = P(cx + w.facing * tw * 0.9, torso_top - 0.08 * h)
    else:
        hand = P(cx + w.facing * tw * 0.5 + swing * 0.1 * h, hip + 0.04 * h)
    cv2.line(img, P(cx + w.facing * tw * 0.42, sh_y), hand, w.shirt if not w.vest else _shade(w.shirt, 1.05), aw)
    cv2.circle(img, hand, max(2, aw // 2 + 1), w.skin, -1)
    # neck + head
    cv2.line(img, P(cx, torso_top), P(head_c[0], head_c[1] + r * 0.8), w.skin, max(3, int(r * 0.7)))
    cv2.circle(img, P(*head_c), int(r), w.skin, -1)
    cv2.circle(img, P(head_c[0] + w.facing * r * 0.55, head_c[1] - r * 0.1), max(1, int(r * 0.12)), (30, 30, 30), -1)

    top = head_c[1] - r
    if w.helmet:
        hc = P(head_c[0], head_c[1] - 0.2 * r)
        cv2.ellipse(img, hc, (int(1.12 * r), int(1.0 * r)), 0, 180, 360, w.helmet_color, -1)
        cv2.ellipse(img, hc, (int(1.12 * r), int(1.0 * r)), 0, 180, 360, _shade(w.helmet_color, 0.7), 1)
        brim = P(head_c[0] - 1.35 * r, hc[1] - 0.05 * r), P(head_c[0] + 1.35 * r + w.facing * 0.2 * r, hc[1] + 0.18 * r)
        cv2.rectangle(img, *brim, _shade(w.helmet_color, 0.85), -1)
        top = hc[1] - 1.0 * r
        boxes.append(Box("helmet", head_c[0] - 1.4 * r, top - 1, head_c[0] + 1.55 * r, hc[1] + 0.2 * r))
    else:
        cv2.ellipse(img, P(head_c[0] - w.facing * 0.1 * r, head_c[1] - 0.15 * r), (int(1.02 * r), int(0.95 * r)),
                    0, 180, 360, w.hair, -1)
        boxes.append(Box("head", head_c[0] - 1.05 * r, head_c[1] - 1.1 * r, head_c[0] + 1.05 * r, head_c[1] + r))

    x_min = min(cx - tw * 0.6, hand[0] - aw, cx - 0.2 * h)
    x_max = max(cx + tw * 0.6, hand[0] + aw, cx + 0.2 * h)
    boxes.insert(0, Box("person", x_min, min(top, hand[1] - aw) - 1, x_max, fy + 1,
                        meta={"helmet": w.helmet, "vest": w.vest}))
    return boxes


def point_in_any(zones, x, y) -> bool:
    return any(cv2.pointPolygonTest(z.astype(np.float32), (float(x), float(y)), False) >= 0 for z in zones)


def sample_floor(rng):
    fl = render_floor(rng)
    img = fl.img
    n = int(rng.integers(1, 6))
    workers = []
    for _ in range(n):
        if fl.zones and rng.random() < 0.3:  # put this worker inside the hazard zone
            z = fl.zones[0]
            x = float(rng.uniform(z[:, 0].min() + 30, z[:, 0].max() - 30))
            y = float(rng.uniform(z[:, 1].min() + 25, z[:, 1].max() - 5))
        else:
            x = float(rng.uniform(40, W - 40))
            y = float(rng.uniform(fl.horizon + 80, H - 6))
        workers.append(random_worker(rng, x, y))
    workers.sort(key=lambda w: w.foot_y)
    boxes = []
    for w in workers:
        boxes += draw_worker(img, w, fl.horizon)
    return img, boxes, {"zones": [z.tolist() for z in fl.zones]}


# =========================================================================== table scene
def tshirt_polygon(chest_px: float) -> np.ndarray:
    """T-shirt outline centred at (0,0), upright. Width of body = chest_px."""
    w = chest_px
    L = 1.38 * w           # body length
    sl = 0.36 * w          # sleeve length
    hw = w / 2
    top = -L / 2
    neck_w, neck_d = 0.36 * w, 0.12 * w
    pts = [
        (-neck_w / 2, top), (-hw * 0.92, top + 0.04 * w),               # left shoulder
        (-hw - sl, top + 0.22 * w), (-hw - sl * 0.72, top + 0.42 * w),   # left sleeve
        (-hw, top + 0.33 * w),                                            # left armpit
        (-hw, L / 2), (hw, L / 2),                                        # hem
        (hw, top + 0.33 * w), (hw + sl * 0.72, top + 0.42 * w),
        (hw + sl, top + 0.22 * w), (hw * 0.92, top + 0.04 * w), (neck_w / 2, top),
    ]
    neck = [(neck_w / 2 * math.cos(a), top + neck_d * math.sin(a)) for a in np.linspace(0, math.pi, 10)]
    return np.array(pts + neck, np.float32)


def render_table(rng):
    img = np.zeros((H, W, 3), np.uint8)
    kind = rng.integers(3)
    if kind == 0:   # green cutting mat with grid
        base = _c(rng, [(70, 120, 60)], 8)
        img[:] = base
        step = int(rng.integers(18, 30))
        for x in range(0, W, step):
            cv2.line(img, (x, 0), (x, H), _shade(base, 1.25), 1)
        for y in range(0, H, step):
            cv2.line(img, (0, y), (W, y), _shade(base, 1.25), 1)
    elif kind == 1:  # light wood
        base = np.array(_c(rng, [(120, 170, 210)], 10), float)
        for y in range(H):
            img[y] = (base * (0.92 + 0.08 * math.sin(y / rng.uniform(6, 14)))).clip(0, 255)
    else:           # light grey table
        img[:] = _c(rng, [(200, 200, 195), (175, 180, 185)], 6)
    noise = rng.normal(0, 4, img.shape)
    img = (img + noise).clip(0, 255).astype(np.uint8)
    return img


def draw_ruler(img, rng, ppc):
    length = 50 * ppc
    rh = max(18, int(4.2 * ppc))
    on_top = rng.random() < 0.5
    x0 = float(rng.uniform(15, W - length - 15))
    y0 = float(rng.uniform(8, 30)) if on_top else float(rng.uniform(H - rh - 30, H - rh - 8))
    col = _c(rng, [(200, 200, 205), (40, 200, 240), (235, 235, 235)], 8)
    cv2.rectangle(img, (int(x0), int(y0)), (int(x0 + length), int(y0 + rh)), col, -1)
    cv2.rectangle(img, (int(x0), int(y0)), (int(x0 + length), int(y0 + rh)), (60, 60, 60), 1)
    for cm in range(51):
        x = int(round(x0 + cm * ppc))
        t = rh * (0.6 if cm % 10 == 0 else 0.42 if cm % 5 == 0 else 0.25)
        cv2.line(img, (x, int(y0)), (x, int(y0 + t)), (20, 20, 20), 1)
        if cm % 10 == 0 and 0 < cm < 50:
            cv2.putText(img, str(cm), (x - 6, int(y0 + rh - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (20, 20, 20), 1)
    return Box("ruler", x0 - 1, y0 - 1, x0 + length + 1, y0 + rh + 1, meta={"length_cm": 50, "ppc": ppc})


def draw_garment(img, rng, center, chest_cm, ppc, angle, color=None, pattern=None):
    poly = tshirt_polygon(chest_cm * ppc)
    a = math.radians(angle)
    R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]], np.float32)
    pts = (poly @ R.T + np.array(center, np.float32))
    ipts = np.round(pts).astype(np.int32)
    color = color or _c(rng, GARMENT_COLORS, 12)
    pattern = pattern if pattern is not None else rng.integers(4)
    mask = np.zeros(img.shape[:2], np.uint8)
    cv2.fillPoly(mask, [ipts], 255)
    layer = np.zeros_like(img)
    layer[:] = color
    if pattern == 1:  # stripes
        alt = _shade(color, 0.6) if sum(color) > 300 else _shade(color, 1.8)
        period = int(rng.integers(8, 18))
        stripes = (np.mgrid[0:H, 0:W][0] // period) % 2 == 0
        layer[stripes] = alt
    elif pattern == 2:  # chest print
        c = tuple(int(v) for v in pts.mean(0))
        cv2.circle(layer, c, int(chest_cm * ppc * 0.15), (255 - color[0], 255 - color[1], 255 - color[2]), -1)
    img[mask > 0] = layer[mask > 0]
    for _ in range(rng.integers(1, 4)):  # fold shading
        p1 = ipts[rng.integers(len(ipts))]
        p2 = tuple(int(v) for v in pts.mean(0) + rng.normal(0, 10, 2))
        fold = np.zeros_like(mask)
        cv2.line(fold, tuple(int(v) for v in p1), p2, 255, 2)
        img[(fold > 0) & (mask > 0)] = _shade(color, 0.8)
    cv2.polylines(img, [ipts], True, _shade(color, 0.7), 1, cv2.LINE_AA)
    x0, y0 = pts.min(0)
    x1, y1 = pts.max(0)
    return Box("garment", x0 - 1, y0 - 1, x1 + 1, y1 + 1, meta={"chest_cm": round(chest_cm, 1)})


def size_from_cm(chest_cm):
    for s, (lo, hi) in SIZE_DRAW_RANGES.items():
        if lo - 1.5 <= chest_cm <= hi + 1.5:
            return s
    return "?"


def sample_table(rng):
    img = render_table(rng)
    ppc = float(rng.uniform(3.4, 4.9))
    boxes = [draw_ruler(img, rng, ppc)]
    ruler = boxes[0]
    placed = []
    for _ in range(int(rng.integers(1, 4))):
        size = rng.choice(list(SIZE_DRAW_RANGES))
        chest = float(rng.uniform(*SIZE_DRAW_RANGES[size]))
        cw, chh = chest * ppc * 1.75, chest * ppc * 1.45
        for _try in range(30):
            cx, cy = rng.uniform(cw / 2 + 5, W - cw / 2 - 5), rng.uniform(chh / 2 + 5, H - chh / 2 - 5)
            box = (cx - cw / 2, cy - chh / 2, cx + cw / 2, cy + chh / 2)
            overl = any(not (box[2] < b[0] or box[0] > b[2] or box[3] < b[1] or box[1] > b[3])
                        for b in placed + [(ruler.x0, ruler.y0, ruler.x1, ruler.y1)])
            if not overl:
                placed.append(box)
                b = draw_garment(img, rng, (cx, cy), chest, ppc, float(rng.uniform(-10, 10)))
                b.meta["size"] = size
                boxes.append(b)
                break
    return img, boxes, {"ppc": ppc}


# =========================================================================== camera effects
def camera_fx(img, rng, strength=1.0):
    out = img.astype(np.float32)
    # global lighting + colour cast
    out *= rng.uniform(0.75, 1.15)
    out += rng.normal(0, 8, 3)
    # vignette
    yy, xx = np.mgrid[0:H, 0:W]
    v = 1 - 0.35 * rng.random() * (((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2)
    out *= v[..., None]
    out += rng.normal(0, rng.uniform(2, 8) * strength, out.shape)
    out = out.clip(0, 255).astype(np.uint8)
    if rng.random() < 0.5:
        out = cv2.GaussianBlur(out, (3, 3), rng.uniform(0.3, 1.1))
    q = int(rng.integers(45, 92))
    out = cv2.imdecode(cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, q])[1], cv2.IMREAD_COLOR)
    return out


# =========================================================================== dataset writer
def write_split(out: Path, split: str, n: int, rng, table_ratio: float):
    (out / "images" / split).mkdir(parents=True, exist_ok=True)
    (out / "labels" / split).mkdir(parents=True, exist_ok=True)
    counts = {c: 0 for c in CLASSES}
    for i in range(n):
        img, boxes, _ = sample_table(rng) if rng.random() < table_ratio else sample_floor(rng)
        img = camera_fx(img, rng)
        lines = []
        for b in boxes:
            b = b.clip()
            if b:
                lines.append(b.yolo())
                counts[b.cls] += 1
        name = f"{split}_{i:05d}"
        cv2.imwrite(str(out / "images" / split / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
        (out / "labels" / split / f"{name}.txt").write_text("\n".join(lines))
    return counts


def build_dataset(out: Path, n_train: int, n_val: int, seed: int, table_ratio: float = 0.3):
    rng = np.random.default_rng(seed)
    stats = {"train": write_split(out, "train", n_train, rng, table_ratio),
             "val": write_split(out, "val", n_val, rng, table_ratio)}
    yaml = (f"path: {out.resolve()}\ntrain: images/train\nval: images/val\n"
            f"names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(CLASSES)))
    (out / "data.yaml").write_text(yaml)
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


# =========================================================================== demo samples
def floor_video(path: Path, rng, seconds=10, fps=15):
    fl = render_floor(rng)
    while not fl.zones:
        fl = render_floor(rng)
    z = fl.zones[0]
    zc = z.mean(0)
    workers = []
    # worker 1 walks through the hazard zone, others walk across the floor
    w1 = random_worker(rng, -60, float(zc[1] + 10))
    w1.helmet, w1.vest = True, False
    workers.append((w1, (-60, zc[1] + 10), (W + 60, zc[1] + 10)))
    w2 = random_worker(rng, W + 60, float(H - 30))
    w2.helmet, w2.vest = False, True
    workers.append((w2, (W + 80, H - 30), (-80, H - 45)))
    w3 = random_worker(rng, 0, float(fl.horizon + 110))
    w3.helmet, w3.vest = True, True
    start = rng.uniform(100, W - 300)
    workers.append((w3, (start, fl.horizon + 110), (start + 260, fl.horizon + 130)))
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    n = seconds * fps
    fx_rng_seed = int(rng.integers(1e9))
    for f in range(n):
        frame = fl.img.copy()
        t = f / (n - 1)
        for w, a, b in sorted(workers, key=lambda wa: wa[1][1] + (wa[2][1] - wa[1][1]) * t):
            w.x = a[0] + (b[0] - a[0]) * t
            w.foot_y = a[1] + (b[1] - a[1]) * t
            w.facing = 1 if b[0] > a[0] else -1
            w.phase = f * 0.45
            draw_worker(frame, w, fl.horizon)
        frame_rng = np.random.default_rng(fx_rng_seed + f // 1000)  # stable lighting
        writer.write(camera_fx(frame, frame_rng, strength=0.6))
    writer.release()


def table_video(path: Path, rng, seconds=12, fps=15):
    base = render_table(rng)
    ppc = 3.9
    ruler_img = base.copy()
    draw_ruler(ruler_img, np.random.default_rng(1), ppc)  # deterministic ruler placement
    sizes = ["M", "L", "S", "XL", "M"]
    shirts = []
    for i, s in enumerate(sizes):
        shirts.append(dict(size=s, chest=float(np.mean(SIZE_DRAW_RANGES[s])), color=_c(rng, GARMENT_COLORS, 8),
                           pattern=int(rng.integers(3)), angle=float(rng.uniform(-6, 6)), delay=i * 2.2))
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    speed = 170  # px / s
    fx_seed = int(rng.integers(1e9))
    for f in range(seconds * fps):
        t = f / fps
        frame = ruler_img.copy()
        for sh in shirts:
            x = -200 + (t - sh["delay"]) * speed
            if -250 < x < W + 250:
                draw_garment(frame, np.random.default_rng(7), (x, H / 2 + 20), sh["chest"], ppc, sh["angle"],
                             color=sh["color"], pattern=sh["pattern"])
        writer.write(camera_fx(frame, np.random.default_rng(fx_seed), strength=0.6))
    writer.release()


def build_samples(out: Path, seed: int = 3):
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    meta = {}
    k = 0
    while k < 4:  # floor images that contain at least one violation and a zone
        img, boxes, info = sample_floor(rng)
        people = [b for b in boxes if b.cls == "person"]
        if not info["zones"] or len(people) < 2 or all(b.meta["helmet"] and b.meta["vest"] for b in people):
            continue
        k += 1
        cv2.imwrite(str(out / f"floor_{k:02d}.jpg"), camera_fx(img, rng, 0.7), [cv2.IMWRITE_JPEG_QUALITY, 90])
        meta[f"floor_{k:02d}.jpg"] = [b.meta | {"cls": b.cls} for b in boxes if b.cls == "person"]
    for k in range(1, 4):
        img, boxes, info = sample_table(rng)
        cv2.imwrite(str(out / f"table_{k:02d}.jpg"), camera_fx(img, rng, 0.7), [cv2.IMWRITE_JPEG_QUALITY, 90])
        meta[f"table_{k:02d}.jpg"] = [b.meta for b in boxes if b.cls == "garment"]
    floor_video(out / "floor_cctv.mp4", rng)
    table_video(out / "qc_table.mp4", rng)
    (out / "ground_truth.json").write_text(json.dumps(meta, indent=2))
    print("samples written to", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("data/synthetic"))
    ap.add_argument("--train", type=int, default=900)
    ap.add_argument("--val", type=int, default=150)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--table-ratio", type=float, default=0.3)
    ap.add_argument("--samples", type=Path, help="write demo images/videos to this folder instead")
    a = ap.parse_args()
    if a.samples:
        build_samples(a.samples)
    else:
        build_dataset(a.out, a.train, a.val, a.seed, a.table_ratio)
