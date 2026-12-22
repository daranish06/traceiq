#!/usr/bin/env python3
"""
How well does the golden comparison find defects BY ITSELF, with no trained detector? This is what
"teach it a new board" relies on for damage YOLO never learned. Defect type is not judged, only location.

  python vision/eval_teach.py --tune --images datasets/pku_board/valid/images datasets/pku_board/train/images
  python vision/eval_teach.py --images datasets/pku_board/test/images

--tune chooses the limit (fewest false areas among limits finding >= 98% of defects) on non-test boards
and stores it in models/golden_params.json; without --tune the stored limit is only measured.
"""
import argparse, json, sys, time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
sys.path.insert(0, str(ROOT / "vision"))
from inspect_board import list_images  # noqa: E402
from eval_golden import board_id, build_templates, read_gt  # noqa: E402
import golden as G  # noqa: E402

LIMITS = [15, 20, 25, 30, 35, 40, 50, 60]


def touches(a, b, pad=4):
    return a[0] - pad < b[2] and b[0] < a[2] + pad and a[1] - pad < b[3] and b[1] < a[3] + pad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", nargs="+", required=True)
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--per-board", type=int, default=0, help="photos per design (default: 12 for --tune, else all)")
    a = ap.parse_args()
    pf = ROOT / "models" / "golden_params.json"
    params = json.loads(pf.read_text()) if pf.exists() else {}
    if not a.tune and "region_thresh" not in params:
        sys.exit("Run with --tune on the train/valid boards first.")
    limits = LIMITS if a.tune else [params["region_thresh"]]
    per = a.per_board or (12 if a.tune else 10 ** 6)
    groups = {}
    for d in a.images:
        for p in list_images(d):
            groups.setdefault(board_id(p), []).append(p)
    found, false, clean = ({k: 0 for k in limits} for _ in range(3))
    n = n_gt = failed = 0
    ms = []
    for board, ps in sorted(groups.items()):
        gold = build_templates(ps, 15)[board]
        for p in ps[:: max(1, len(ps) // per)][:per]:
            img = cv2.imread(str(p))
            t0 = time.perf_counter()
            al = G.align(gold, img)
            if not al.ok:
                failed += 1; continue
            diff = G.difference_map(*G.prepare(gold, img, al.H))
            ms.append((time.perf_counter() - t0) * 1e3)
            gt = [b for _, b in read_gt(p, *img.shape[:2])]
            n += 1; n_gt += len(gt)
            for k in limits:
                boxes = [b for _, b in G.changed_boxes(diff, k)]
                found[k] += sum(any(touches(g, b) for b in boxes) for g in gt)
                f = sum(not any(touches(g, b) for g in gt) for b in boxes)
                false[k] += f; clean[k] += f == 0
    print(f"\n{n} photos, {n_gt} defects, {failed} not aligned, {sum(ms) / max(1, len(ms)):.0f} ms/board")
    print(f"{'limit':>6s}{'found':>8s}{'recall':>9s}{'false areas':>13s}{'per board':>11s}{'boards with none':>18s}")
    for k in limits:
        print(f"{k:6.0f}{found[k]:8d}{found[k] / max(1, n_gt):9.3f}{false[k]:13d}{false[k] / max(1, n):11.2f}{clean[k]:12d}/{n}")
    if a.tune:
        good = [k for k in limits if found[k] >= 0.98 * n_gt]
        best = min(good, key=lambda k: (false[k], k)) if good else max(limits, key=lambda k: found[k])
        params["region_thresh"] = best
        pf.parent.mkdir(exist_ok=True); pf.write_text(json.dumps(params, indent=2))
        print(f"chosen limit {best} -> {pf}")
    else:
        k = limits[0]
        (ROOT / "bench" / "teach_eval.json").write_text(json.dumps(
            {"photos": n, "defects": n_gt, "found": found[k], "recall": round(found[k] / max(1, n_gt), 3),
             "false_areas": false[k], "false_per_board": round(false[k] / max(1, n), 2), "limit": k}, indent=2))
        print("wrote bench/teach_eval.json")


if __name__ == "__main__":
    main()
