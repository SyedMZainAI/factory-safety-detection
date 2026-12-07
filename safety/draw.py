"""Annotation overlay for frames."""
from __future__ import annotations

import cv2
import numpy as np

from .analysis import FrameResult
from .config import COLORS

LABELS = {"NO_HELMET": "NO HELMET", "NO_VEST": "NO VEST", "RESTRICTED_ZONE": "IN RESTRICTED ZONE"}


def _label(img, text, x, y, color, scale=0.5):
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    y = max(th + 4, y)
    cv2.rectangle(img, (x, y - th - 6), (x + tw + 8, y + base - 2), color, -1)
    cv2.putText(img, text, (x + 4, y - 4), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)


def annotate(img: np.ndarray, res: FrameResult, fps: float | None = None, show_ppe_boxes: bool = True) -> np.ndarray:
    out = img.copy()
    s = max(0.45, img.shape[1] / 1900)

    if res.zones:
        overlay = out.copy()
        for z in res.zones:
            cv2.fillPoly(overlay, [np.asarray(z, np.int32)], COLORS["zone"])
        out = cv2.addWeighted(overlay, 0.18, out, 0.82, 0)
        for z in res.zones:
            pts = np.asarray(z, np.int32)
            cv2.polylines(out, [pts], True, COLORS["zone"], 2, cv2.LINE_AA)
            _label(out, "RESTRICTED", int(pts[:, 0].min()), int(pts[:, 1].min()) - 2, COLORS["zone"], s * 0.9)

    if show_ppe_boxes:
        for d in res.detections:
            if d.cls in ("helmet", "head", "vest"):
                x0, y0, x1, y1 = (int(v) for v in d.box)
                cv2.rectangle(out, (x0, y0), (x1, y1), COLORS[d.cls], 1, cv2.LINE_AA)

    for p in res.persons:
        x0, y0, x1, y1 = (int(v) for v in p.box)
        bad = bool(p.violations)
        col = COLORS["violation"] if bad else COLORS["ok"]
        cv2.rectangle(out, (x0, y0), (x1, y1), col, 2, cv2.LINE_AA)
        tag = f"#{p.track_id} " if p.track_id else ""
        if bad:
            _label(out, tag + " | ".join(LABELS.get(v, v) for v in p.violations), x0, y0 - 2, col, s)
        else:
            _label(out, tag + "PPE OK", x0, y0 - 2, col, s)
        if p.in_zone:
            fx, fy = int((p.box[0] + p.box[2]) / 2), int(p.box[3])
            cv2.circle(out, (fx, fy), 6, COLORS["zone"], -1)

    if res.ruler is not None:
        x0, y0, x1, y1 = (int(v) for v in res.ruler.box)
        cv2.rectangle(out, (x0, y0), (x1, y1), COLORS["ruler"], 2)
        _label(out, f"ruler 50 cm · {res.ppc:.2f} px/cm", x0, y0 - 2, (120, 120, 20), s)

    for g in res.garments:
        x0, y0, x1, y1 = (int(v) for v in g.box)
        col = COLORS["violation"] if g.violations else COLORS["garment"]
        cv2.rectangle(out, (x0, y0), (x1, y1), col, 2, cv2.LINE_AA)
        if g.chest_cm:
            text = f"{g.size}  chest {g.chest_cm:.1f} cm"
        else:
            text = "garment (no scale)" if not g.calibrated else "garment"
        if g.violations:
            text += "  " + g.violations[0].replace("SIZE_MISMATCH", "WRONG SIZE")
        _label(out, (f"#{g.track_id} " if g.track_id else "") + text, x0, y0 - 2, col, s * 1.1)

    # HUD
    n_bad = sum(1 for p in res.persons if p.violations) + sum(1 for g in res.garments if g.violations)
    hud = f"workers {len(res.persons)}   garments {len(res.garments)}   violations {n_bad}"
    if fps:
        hud += f"   {fps:.1f} FPS"
    (tw, th), _ = cv2.getTextSize(hud, cv2.FONT_HERSHEY_SIMPLEX, s, 1)
    cv2.rectangle(out, (0, out.shape[0] - th - 14), (tw + 16, out.shape[0]), (20, 20, 20), -1)
    cv2.putText(out, hud, (8, out.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX, s, (255, 255, 255), 1, cv2.LINE_AA)
    return out
