#!/usr/bin/env python3
"""
Choose the golden-check limit on boards that are NOT in the test set, then write models/golden_params.json.

Positives: labelled defects. Negatives: the same places on other photos of that board, where nothing
changed (a hard and fair comparison). The limit is 80% of the highest one that still keeps --keep of the defects;
among the settings tried, the one that then removes most unchanged places wins. The detector is not used.

  python vision/tune_golden.py --images datasets/pku_board/valid/images datasets/pku_board/train/images
"""
import argparse, json, sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
sys.path.insert(0, str(ROOT / "vision"))
from inspect_board import list_images  # noqa: E402
from eval_boards import iou  # noqa: E402
from eval_golden import board_id, build_templates, read_gt  # noqa: E402
import golden as G  # noqa: E402

GRID = [(tol, top) for tol in (0, 1, 2) for top in (5, 10, 20, 40)]


def move(box, H):
    x1, y1, x2, y2 = box
    q = cv2.perspectiveTransform(np.float32([[[x1, y1], [x2, y1], [x2, y2], [x1, y2]]]), H)[0]
    return [*map(float, q.min(0)), *map(float, q.max(0))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", nargs="+", required=True, help="never pass the test images here")
    ap.add_argument("--per-board", type=int, default=18, help="photos scored per board design")
    ap.add_argument("--keep", type=float, default=0.995, help="share of real defects that must be kept")
    a = ap.parse_args()
    groups = {}
    for d in a.images:
        for p in list_images(d):
            groups.setdefault(board_id(p), []).append(p)
    pos, neg, cls, failed = {k: [] for k in GRID}, {k: [] for k in GRID}, [], 0
    for board, ps in sorted(groups.items()):
        gold = build_templates(ps, 15)[board]
        items = []
        for p in ps[:: max(1, len(ps) // a.per_board)][: a.per_board]:
            img = cv2.imread(str(p))
            al = G.align(gold, img)
            if not al.ok:
                failed += 1; continue
            items.append((p, al.H, read_gt(p, *img.shape[:2])))
        in_gold = [[move(b, np.linalg.inv(H)) for _, b in gt] for _, H, gt in items]
        for i, (p, H, gt) in enumerate(items):
            g, t, valid = G.prepare(gold, cv2.imread(str(p)), H)
            own = [b for _, b in gt]
            other = [move(b, H) for j, bs in enumerate(in_gold) if j != i for b in bs]
            other = [b for b in other if all(iou(b, o) == 0 for o in own)][:: max(1, len(other) // 12)]
            cls += [c for c, _ in gt]
            for k in GRID:
                pos[k] += [G.box_score(g, t, valid, b, *k) for b in own]
                neg[k] += [G.box_score(g, t, valid, b, *k) for b in other]
    n_pos, n_neg = len(cls), len(neg[GRID[0]])
    print(f"\n{n_pos} real defects, {n_neg} unchanged places, {len(groups)} boards, {failed} photos not aligned")
    print(f"{'tol':>4s}{'top':>5s}{'limit':>7s}{'defects kept':>14s}{'unchanged kept':>16s}")
    best = None
    for k in GRID:
        P, N = np.array(pos[k]), np.array(neg[k])
        lim = max(1.0, 0.8 * float(np.sort(P)[int(np.floor((1 - a.keep) * len(P)))]))  # 20% safety margin
        kp, kn = float((P >= lim).mean()), float((N >= lim).mean())
        print(f"{k[0]:4d}{k[1]:5d}{lim:7.0f}{kp:14.3f}{kn:16.3f}")
        if best is None or (kp >= a.keep, -kn) > (best[1] >= a.keep, -best[2]):
            best = ({"tol": k[0], "top": k[1], "thresh": lim}, kp, kn)
    P, c = np.array(pos[(best[0]["tol"], best[0]["top"])]), np.array(cls)
    print("lowest scores per class id:", {int(i): np.sort(P[c == i])[:3].astype(int).tolist() for i in np.unique(c)})
    out = ROOT / "models" / "golden_params.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(best[0], indent=2))
    print(f"chosen {best[0]}: keeps {best[1]:.1%} of defects, {best[2]:.1%} of unchanged places -> {out}")


if __name__ == "__main__":
    main()
