"""Central configuration: classes, colours, size chart and rule thresholds."""
from __future__ import annotations

from dataclasses import dataclass, field

CLASSES = ["person", "helmet", "head", "vest", "garment", "ruler"]

# BGR colours for drawing
COLORS = {
    "ok": (90, 200, 70),
    "violation": (40, 40, 230),
    "helmet": (230, 160, 30),
    "head": (40, 40, 230),
    "vest": (0, 170, 255),
    "garment": (200, 90, 200),
    "ruler": (200, 200, 40),
    "zone": (40, 40, 230),
}

# Half-chest width (cm, garment laid flat) -> size. Upper bounds are exclusive.
SIZE_CHART = [("S", 0, 49.0), ("M", 49.0, 53.0), ("L", 53.0, 57.0), ("XL", 57.0, 999.0)]

RULER_LENGTH_CM = 50.0


def size_for(chest_cm: float) -> str:
    for name, lo, hi in SIZE_CHART:
        if lo <= chest_cm < hi:
            return name
    return "?"


@dataclass
class Rules:
    conf: float = 0.35                 # detection confidence threshold
    require_helmet: bool = True
    require_vest: bool = True
    zone_check: bool = True
    target_size: str | None = None     # e.g. "M" -> garments of another size are flagged
    fallback_ppc: float | None = None  # pixels per cm when no ruler is visible
    debounce_frames: int = 3           # a video violation must persist this many frames to be logged
    extra_zones: list = field(default_factory=list)  # manual polygons [[x,y],...]
