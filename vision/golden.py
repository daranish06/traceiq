#!/usr/bin/env python3
"""
Golden-board check: compare a board under test with a known-good ("golden") photo of the same design.

  1. Align: ORB keypoints + RANSAC homography warp the golden photo onto the test photo.
  2. Compare: per-pixel colour difference that tolerates 1-3 px of misalignment (the test pixel must
     fall outside the local min..max range of the golden image) and global brightness changes.
  3. Filter: a YOLO detection is kept only if enough pixels inside its box really differ from the
     golden board. Detections on unchanged areas are dropped as false alarms.

Used as a library by app/inspect_board.py and vision/eval_golden.py, or on its own:
  python vision/golden.py --golden good.jpg --test board.jpg --out diff.jpg
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Alignment:
    H: np.ndarray | None      # 3x3 homography: golden pixel -> test pixel (None = failed)
    inliers: int
    inlier_ratio: float

    @property
    def ok(self) -> bool:
        return self.H is not None and self.inliers >= 25 and self.inlier_ratio >= 0.25


def _small(img: np.ndarray, max_side: int) -> tuple[np.ndarray, float]:
    s = min(1.0, max_side / max(img.shape[:2]))
    if s < 1.0:
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return img, s


def align(golden: np.ndarray, test: np.ndarray, max_side: int = 1600, n_features: int = 6000) -> Alignment:
    """Find the homography that maps golden-image pixels onto test-image pixels."""
    g, sg = _small(cv2.cvtColor(golden, cv2.COLOR_BGR2GRAY), max_side)
    t, st = _small(cv2.cvtColor(test, cv2.COLOR_BGR2GRAY), max_side)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))  # helps when lighting differs
    g, t = clahe.apply(g), clahe.apply(t)
    orb = cv2.ORB_create(nfeatures=n_features, fastThreshold=10)
    kg, dg = orb.detectAndCompute(g, None)
    kt, dt = orb.detectAndCompute(t, None)
    if dg is None or dt is None or len(kg) < 10 or len(kt) < 10:
        return Alignment(None, 0, 0.0)
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(dg, dt, k=2)
    good = [m for m, *rest in pairs if rest and m.distance < 0.75 * rest[0].distance]
    if len(good) < 10:
        return Alignment(None, len(good), 0.0)
    src = np.float32([kg[m.queryIdx].pt for m in good]) / sg   # back to full-resolution coordinates
    dst = np.float32([kt[m.trainIdx].pt for m in good]) / st
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 3.0 / st, maxIters=5000, confidence=0.999)
    if H is None:
        return Alignment(None, 0, 0.0)
    n_in = int(mask.sum())
    return Alignment(H, n_in, n_in / len(good))


def difference_mask(golden: np.ndarray, test: np.ndarray, H: np.ndarray, tol_px: int = 2,
                    thresh: int = 35, min_blob: int = 12, blur: int = 3) -> np.ndarray:
    """uint8 mask (255 = differs from golden) in test-image coordinates."""
    h, w = test.shape[:2]
    warped = cv2.warpPerspective(golden, H, (w, h), flags=cv2.INTER_LINEAR)
    valid = cv2.warpPerspective(np.full(golden.shape[:2], 255, np.uint8), H, (w, h), flags=cv2.INTER_NEAREST)
    valid = cv2.erode(valid, np.ones((2 * tol_px + 3,) * 2, np.uint8))  # ignore the warped border

    # Lab colour; match test brightness/contrast to the golden board inside the valid area
    g = cv2.cvtColor(warped, cv2.COLOR_BGR2LAB)
    t = cv2.cvtColor(test, cv2.COLOR_BGR2LAB)
    if blur > 1:
        g, t = cv2.GaussianBlur(g, (blur, blur), 0), cv2.GaussianBlur(t, (blur, blur), 0)
    m = valid > 0
    gl, tl = g[..., 0][m].astype(np.float32), t[..., 0][m].astype(np.float32)
    if gl.size:
        a = (gl.std() + 1e-3) / (tl.std() + 1e-3)
        b = gl.mean() - a * tl.mean()
        lut = np.clip(np.arange(256) * a + b, 0, 255).astype(np.uint8)
        t[..., 0] = cv2.LUT(t[..., 0], lut)

    # misalignment-tolerant difference: distance of the test pixel from the golden's local [min, max]
    k = np.ones((2 * tol_px + 1,) * 2, np.uint8)
    gmax, gmin = cv2.dilate(g, k), cv2.erode(g, k)
    over = cv2.subtract(t, gmax)
    under = cv2.subtract(gmin, t)
    d = cv2.max(over, under)                      # per channel, uint8
    d = cv2.max(cv2.max(d[..., 0], d[..., 1]), d[..., 2])
    mask = np.where((d >= thresh) & (valid > 0), 255, 0).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    small = np.where(stats[:, cv2.CC_STAT_AREA] < min_blob)[0]
    if len(small) > 1 or (len(small) == 1 and small[0] != 0):
        drop = np.isin(lab, small[small != 0])
        mask[drop] = 0
    return mask


def filter_detections(dets, mask: np.ndarray, margin: float = 0.15, min_px: int = 15,
                      min_frac: float = 0.02):
    """Split detections into (kept, dropped). dets: [(name, conf, [x1,y1,x2,y2]), ...] in test coords.
    A detection is kept if the box (grown by `margin` of its size) holds at least `min_px` changed
    pixels and at least `min_frac` of the box area is changed."""
    h, w = mask.shape[:2]
    integral = cv2.integral((mask > 0).astype(np.uint8))
    kept, dropped = [], []
    for d in dets:
        x1, y1, x2, y2 = d[2]
        mx, my = (x2 - x1) * margin, (y2 - y1) * margin
        a, b = int(max(0, x1 - mx)), int(max(0, y1 - my))
        c, e = int(min(w, x2 + mx + 1)), int(min(h, y2 + my + 1))
        if c <= a or e <= b:
            dropped.append(d); continue
        changed = int(integral[e, c] - integral[b, c] - integral[e, a] + integral[b, a])
        area = (c - a) * (e - b)
        (kept if changed >= min_px and changed >= min_frac * area else dropped).append(d)
    return kept, dropped


def changed_regions(mask: np.ndarray, min_area: int = 40) -> list[list[int]]:
    """Boxes around changed areas: things that differ from golden even if YOLO saw nothing there."""
    n, _, stats, _ = cv2.connectedComponentsWithStats(cv2.dilate(mask, np.ones((7, 7), np.uint8)), 8)
    out = []
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if area >= min_area:
            out.append([int(x), int(y), int(x + bw), int(y + bh)])
    return out


def build_golden(images: list[np.ndarray]) -> tuple[np.ndarray, int]:
    """Rebuild a clean board from several photos of the same design whose defects are in different
    places: align them all to the first one, then take the per-pixel median, which removes anything
    present in fewer than half of the photos. Returns (golden image, number of photos used)."""
    ref = images[0]
    h, w = ref.shape[:2]
    stack = [ref]
    for im in images[1:]:
        al = align(im, ref)
        if al.ok:
            stack.append(cv2.warpPerspective(im, al.H, (w, h), borderMode=cv2.BORDER_REPLICATE))
    out = np.empty_like(ref)
    for y in range(0, h, 128):  # in strips, to keep memory low
        out[y:y + 128] = np.median(np.stack([s[y:y + 128] for s in stack]), axis=0).astype(np.uint8)
    return out, len(stack)


class GoldenCheck:
    """Holds one golden image; call with a test image and detections."""

    def __init__(self, golden: np.ndarray, **diff_kw):
        self.golden, self.diff_kw = golden, diff_kw

    def __call__(self, test: np.ndarray, dets):
        al = align(self.golden, test)
        if not al.ok:  # never hide defects when we cannot line the boards up
            return dets, [], None, al
        mask = difference_mask(self.golden, test, al.H, **self.diff_kw)
        kept, dropped = filter_detections(dets, mask)
        return kept, dropped, mask, al


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--golden", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--out", default="golden_diff.jpg")
    a = ap.parse_args()
    g, t = cv2.imread(a.golden), cv2.imread(a.test)
    al = align(g, t)
    print(f"alignment: inliers {al.inliers}, ratio {al.inlier_ratio:.2f}, ok {al.ok}")
    if not al.ok:
        return
    mask = difference_mask(g, t, al.H)
    vis = t.copy()
    vis[mask > 0] = (0, 0, 255)
    for x1, y1, x2, y2 in changed_regions(mask):
        cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 0, 255), 2)
    cv2.imwrite(a.out, vis)
    print(f"{len(changed_regions(mask))} changed regions -> {a.out}")


if __name__ == "__main__":
    main()
