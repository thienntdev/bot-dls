#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generate minimal HUD indicator templates for DLS bot.
Creates two files under assets/templates/:
  - hud_filled.png   (current controlled player indicator)
  - hud_hollow.png   (next-to-switch indicator when off-ball)

These are simple approximations good enough for template matching.
"""

from pathlib import Path
import numpy as np
import cv2


def ensure_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)


def draw_pointer_shape(width: int = 36, height: int = 72) -> np.ndarray:
    """Return a mask (uint8 0..255) of a teardrop pointer composed of a circle + triangle."""
    mask = np.zeros((height, width), dtype=np.uint8)
    cx, cy = width // 2, int(height * 0.22)
    radius = int(min(width, height) * 0.22)
    cv2.circle(mask, (cx, cy), radius, 255, thickness=-1)
    # Triangle body
    top_y = cy + radius - 1
    base_y = int(height * 0.85)
    half_w = int(width * 0.22)
    pts = np.array([[cx - half_w, top_y], [cx + half_w, top_y], [cx, base_y]], dtype=np.int32)
    cv2.fillConvexPoly(mask, pts, 255)
    return mask


def outline_from_mask(mask: np.ndarray, thickness: int = 3) -> np.ndarray:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    outline = np.zeros_like(mask)
    for cnt in contours:
        cv2.drawContours(outline, [cnt], -1, 255, thickness=thickness)
    return outline


def make_hud_filled(size=(36, 72)) -> np.ndarray:
    h, w = size[1], size[0]
    base = np.zeros((h, w, 3), dtype=np.uint8)
    mask = draw_pointer_shape(w, h)
    # Green fill
    base[mask > 0] = (60, 200, 60)  # BGR
    # White outline
    outline = outline_from_mask(mask, thickness=3)
    base[outline > 0] = (255, 255, 255)
    # Light blur to mimic in-game rendering
    base = cv2.GaussianBlur(base, (3, 3), 0.5)
    return base


def make_hud_hollow(size=(36, 72)) -> np.ndarray:
    h, w = size[1], size[0]
    base = np.zeros((h, w, 3), dtype=np.uint8)
    mask = draw_pointer_shape(w, h)
    outline = outline_from_mask(mask, thickness=3)
    # White outline only
    base[outline > 0] = (255, 255, 255)
    # Very light inner glow to help matcher
    inner = cv2.erode(mask, np.ones((5, 5), np.uint8), iterations=1)
    base[(inner > 0) & (outline == 0)] = (30, 30, 30)
    base = cv2.GaussianBlur(base, (3, 3), 0.5)
    return base


def main():
    out_dir = Path(__file__).parent.parent / 'assets' / 'templates'
    ensure_dir(out_dir)
    filled = make_hud_filled()
    hollow = make_hud_hollow()
    cv2.imwrite(str(out_dir / 'hud_filled.png'), filled)
    cv2.imwrite(str(out_dir / 'hud_hollow.png'), hollow)
    print(f"Saved: {out_dir / 'hud_filled.png'}")
    print(f"Saved: {out_dir / 'hud_hollow.png'}")


if __name__ == '__main__':
    main()


