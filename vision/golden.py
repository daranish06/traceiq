#!/usr/bin/env python3
"""
Golden-board check: compare a board under test with a known-good ("golden") photo of the same design.

  1. Align: ORB keypoints + RANSAC homography warp the golden photo onto the test photo.
  2. Compare: each YOLO box is re-aligned locally (a few pixels), then compared in Lab colour.
  3. Filter: a detection is kept only if its box really differs from the golden board. The limit is
     set by vision/tune_golden.py so that nearly all known defects are kept.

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
    """uint8 mask (255 = differs from golden) in test-image coordinates. For viewing only: its edge
    tolerance hides thin defects, so it is not used to accept or drop detections."""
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


DEFAULTS = {"tol": 0, "top": 5, "thresh": 21.6, "region_thresh": 30}  # tuned on PKU train/valid boards; vision/tune_golden.py and eval_teach.py --tune write models/golden_params.json


def prepare(golden: np.ndarray, test: np.ndarray, H: np.ndarray):
    """Golden warped onto the test photo, both in lightly blurred Lab with brightness matched, + valid mask."""
    h, w = test.shape[:2]
    warped = cv2.warpPerspective(golden, H, (w, h), flags=cv2.INTER_LINEAR)
    valid = cv2.warpPerspective(np.full(golden.shape[:2], 255, np.uint8), H, (w, h), flags=cv2.INTER_NEAREST)
    g = cv2.GaussianBlur(cv2.cvtColor(warped, cv2.COLOR_BGR2LAB), (3, 3), 0)
    t = cv2.GaussianBlur(cv2.cvtColor(test, cv2.COLOR_BGR2LAB), (3, 3), 0)
    (gm,), (gs,) = [v.ravel() for v in cv2.meanStdDev(g[..., 0], mask=valid)]
    (tm,), (ts,) = [v.ravel() for v in cv2.meanStdDev(t[..., 0], mask=valid)]
    k = (gs + 1e-3) / (ts + 1e-3)
    t[..., 0] = cv2.LUT(t[..., 0], np.clip(np.arange(256) * k + gm - k * tm, 0, 255).astype(np.uint8))
    return g, t, valid


def box_score(g, t, valid, box, tol: int = 1, top: int = 20, search: int = 4, context: int = 20) -> float:
    """How strongly this box differs from the golden board (0-255).

    The patch around the box is first re-aligned to the golden by itself (best shift within +-search px),
    so only a small edge tolerance `tol` is needed. A large tolerance would hide thin defects such as a
    short between two close traces. Score = value of the `top`-th most different pixel in the box.
    Returns 255 (= keep) where there is nothing to compare with."""
    h, w = valid.shape
    x1, y1, x2, y2 = int(box[0]) - 2, int(box[1]) - 2, int(np.ceil(box[2])) + 2, int(np.ceil(box[3])) + 2
    X1, Y1, X2, Y2 = max(search, x1 - context), max(search, y1 - context), \
        min(w - search, x2 + context), min(h - search, y2 + context)
    x1, y1, x2, y2 = max(x1, X1), max(y1, Y1), min(x2, X2), min(y2, Y2)
    if x2 - x1 < 3 or y2 - y1 < 3:
        return 255.0
    if cv2.countNonZero(valid[Y1 - search:Y2 + search, X1 - search:X2 + search]) < \
            (Y2 - Y1 + 2 * search) * (X2 - X1 + 2 * search):
        return 255.0
    tp = t[Y1:Y2, X1:X2]
    gp = g[Y1 - search:Y2 + search, X1 - search:X2 + search]
    _, _, (dx, dy), _ = cv2.minMaxLoc(cv2.matchTemplate(gp, tp, cv2.TM_SQDIFF))
    gp = gp[dy:dy + tp.shape[0], dx:dx + tp.shape[1]]
    if tol:
        k = np.ones((2 * tol + 1,) * 2, np.uint8)
        d = cv2.max(cv2.subtract(tp, cv2.dilate(gp, k)), cv2.subtract(cv2.erode(gp, k), tp))
    else:
        d = cv2.absdiff(tp, gp)
    d = d[y1 - Y1:y2 - Y1, x1 - X1:x2 - X1].max(axis=2).ravel()
    n = min(top, d.size)
    return float(np.partition(d, -n)[-n])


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


def _subpixel(res: np.ndarray, x: int, y: int) -> tuple[float, float]:
    """Refine the best-match position to a fraction of a pixel (parabola through its neighbours)."""
    def fit(a, b, c):
        den = a - 2 * b + c
        return 0.0 if den <= 0 else float(np.clip(0.5 * (a - c) / den, -0.5, 0.5))
    fx = fit(*map(float, res[y, x - 1:x + 2])) if 0 < x < res.shape[1] - 1 else 0.0
    fy = fit(*map(float, res[y - 1:y + 2, x])) if 0 < y < res.shape[0] - 1 else 0.0
    return x + fx, y + fy


def difference_map(g, t, valid, cell: int = 64, search: int = 4, context: int = 16,
                   edge_slack: float = 0.25) -> np.ndarray:
    """Whole-board version of box_score: every cell is re-aligned to the golden by itself, then compared.
    uint8 map in test coordinates, 0 where there is nothing to compare with."""
    h, w = valid.shape
    out = np.zeros((h, w), np.uint8)
    ok = cv2.integral((valid > 0).astype(np.uint8))
    for y in range(search, h - search, cell):
        for x in range(search, w - search, cell):
            ye, xe = min(y + cell, h - search), min(x + cell, w - search)
            Y1, X1 = max(search, y - context), max(search, x - context)
            Y2, X2 = min(h - search, ye + context), min(w - search, xe + context)
            a, b, c, d = Y1 - search, Y2 + search, X1 - search, X2 + search
            if ok[b, d] - ok[a, d] - ok[b, c] + ok[a, c] < (b - a) * (d - c):
                continue
            tp, gp = t[Y1:Y2, X1:X2], g[a:b, c:d]
            res = cv2.matchTemplate(gp, tp, cv2.TM_SQDIFF)
            fx, fy = _subpixel(res, *cv2.minMaxLoc(res)[2])
            gp = cv2.warpAffine(gp, np.float32([[1, 0, -fx], [0, 1, -fy]]), (tp.shape[1], tp.shape[0]),
                                flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            e = cv2.absdiff(tp[y - Y1:ye - Y1, x - X1:xe - X1], gp[y - Y1:ye - Y1, x - X1:xe - X1])
            out[y:ye, x:xe] = e.max(axis=2)
    # edges never match perfectly (blur, resampling): forgive a share of the golden's own edge strength
    edge = cv2.morphologyEx(g, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).max(axis=2)
    return cv2.subtract(out, cv2.convertScaleAbs(edge, alpha=edge_slack))


def changed_boxes(diff: np.ndarray, limit: float, min_px: int = 5, join: int = 9):
    """[(score, [x1, y1, x2, y2])] for every area with at least min_px pixels over the limit.
    Pixels closer than about `join` px are treated as one area. Highest score first."""
    hot = (diff >= limit).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(cv2.dilate(hot, np.ones((join, join), np.uint8)), 8)
    out, r = [], join // 2
    for i in range(1, n):
        x, y, bw, bh = stats[i][:4]
        v = diff[y:y + bh, x:x + bw][(lab[y:y + bh, x:x + bw] == i) & (hot[y:y + bh, x:x + bw] > 0)]
        if v.size >= min_px:
            out.append((float(np.partition(v, -min_px)[-min_px]), [int(x + r), int(y + r), int(x + bw - r), int(y + bh - r)]))
    merged = []  # one place = one box: join boxes that overlap or sit inside each other
    for sc, b in out:
        hit = True
        while hit:
            hit = next((m for m in merged if b[0] <= m[1][2] and m[1][0] <= b[2] and b[1] <= m[1][3] and m[1][1] <= b[3]), None)
            if hit:
                merged.remove(hit)
                sc = max(sc, hit[0])
                b = [min(b[0], hit[1][0]), min(b[1], hit[1][1]), max(b[2], hit[1][2]), max(b[3], hit[1][3])]
        merged.append((sc, b))
    return sorted(merged, reverse=True)


class GoldenCheck:
    """Holds one golden image; call with a test image and detections [(name, conf, box), ...]."""

    def __init__(self, golden: np.ndarray, params: dict | None = None):
        self.golden, self.p = golden, {**DEFAULTS, **(params or {})}

    def __call__(self, test: np.ndarray, dets):
        """-> (kept, dropped, alignment). Every detection is kept if the boards cannot be lined up."""
        al = align(self.golden, test)
        if not al.ok:
            return dets, [], al
        g, t, valid = prepare(self.golden, test, al.H)
        kept, dropped = [], []
        for d in dets:
            changed = box_score(g, t, valid, d[2], self.p["tol"], self.p["top"]) >= self.p["thresh"]
            (kept if changed else dropped).append(d)
        return kept, dropped, al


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
