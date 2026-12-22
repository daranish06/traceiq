#!/usr/bin/env python3
"""
Measure the golden-board check on PKU-Market-PCB: the same boards are scored twice,
detector alone vs detector + golden filter, against ground truth.

The clean ("golden") photo of each design is either rebuilt from the test photos themselves (per-pixel
median of up to --build-n photos of that design; no labels or detections are used), or read from the
original dataset's PCB_USED folder with --templates.

PKU's defects were added digitally to photos of the same boards, so alignment is far easier than on a
real bench. Treat this as a check that the method works, not as real-board accuracy.

  python vision/eval_golden.py --images datasets/pku_board/test/images
  python vision/eval_golden.py --images datasets/pku_board/test/images --templates datasets/PCB_USED
"""
import argparse, json, sys, time
from collections import Counter
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
sys.path.insert(0, str(ROOT / "vision"))
from inspect_board import STAGES, Detector, label_path, list_images, one_type_per_place, stage_paths  # noqa: E402
from eval_boards import iou  # noqa: E402
import golden as G  # noqa: E402


def score(dets, gts, thr):
    used, tp, fp = set(), Counter(), Counter()
    for name, conf, box in sorted(dets, key=lambda d: -d[1]):
        best, bi = 0, -1
        for k, (gn, gb) in enumerate(gts):
            if gn == name and k not in used and iou(box, gb) > best:
                best, bi = iou(box, gb), k
        if best >= thr:
            used.add(bi); tp[name] += 1
        else:
            fp[name] += 1
    fn = Counter(gn for k, (gn, _) in enumerate(gts) if k not in used)
    return tp, fp, fn


def summary(tp, fp, fn, n):
    T, F, M = sum(tp.values()), sum(fp.values()), sum(fn.values())
    return {"found": T, "missed": M, "false_alarms": F,
            "precision": round(T / (T + F), 3) if T + F else 0, "recall": round(T / (T + M), 3) if T + M else 0,
            "false_alarms_per_board": round(F / n, 2) if n else 0}


def board_id(p):
    return p.name.split("_")[0].zfill(2)


def read_gt(ip, h, w):
    """Ground truth as [(class id, [x1, y1, x2, y2])] in pixels."""
    lp, out = label_path(ip), []
    for line in (lp.read_text().split("\n") if lp.exists() else []):
        p = line.split()
        if len(p) == 5:
            c, x, y, bw, bh = int(p[0]), *map(float, p[1:])
            out.append((c, [(x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h]))
    return out


def build_templates(imgs, build_n, out_dir=None):
    groups, templates = {}, {}
    for p in imgs:
        groups.setdefault(board_id(p), []).append(p)
    for board, ps in sorted(groups.items()):
        pick = ps[:: max(1, len(ps) // build_n)][:build_n]  # spread over the defect types
        templates[board], used = G.build_golden([cv2.imread(str(p)) for p in pick])
        if out_dir:
            cv2.imwrite(str(out_dir / f"golden_{board}.png"), templates[board])
        print(f"golden {board}: rebuilt from {used} of {len(pick)} photos", flush=True)
        if used < 5:
            print(f"  WARNING: too few photos aligned, golden {board} may still contain defects")
    return templates


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--templates", default=None, help="folder with 01.JPG ... 12.JPG (default: rebuild them)")
    ap.add_argument("--build-n", type=int, default=15, help="photos per design used to rebuild a golden image")
    ap.add_argument("--stage", type=int, choices=[1, 2], default=1)
    ap.add_argument("--iou", type=float, default=0.3)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--save", type=int, default=6, help="save this many example images to bench/golden_examples")
    a = ap.parse_args()

    model, thr_file = stage_paths(a.stage)
    thr = json.loads(Path(thr_file).read_text()) if Path(thr_file).exists() else {}
    det = Detector(model, class_thresholds=thr, tile=STAGES[a.stage]["imgsz"], tiling=STAGES[a.stage]["tiling"])
    names = det.names
    out_dir = ROOT / "bench" / "golden_examples"; out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.*"):  # drawings from earlier runs must not be mistaken for board photos
        old.unlink()
    pf = ROOT / "models" / "golden_params.json"
    params = json.loads(pf.read_text()) if pf.exists() else {}
    print("golden parameters:", params or f"defaults {G.DEFAULTS} (run vision/tune_golden.py first)")
    all_imgs = list_images(a.images)
    templates = {}
    if a.templates:
        templates = {p.stem.split("_")[0].zfill(2): cv2.imread(str(p)) for p in list_images(a.templates)}
    else:
        templates = build_templates(all_imgs, a.build_n, out_dir)
    checks = {}

    base, gold, one = ([Counter(), Counter(), Counter()] for _ in range(3))
    why = Counter()
    n = skipped = align_fail = saved = 0
    times = []
    for ip in all_imgs[: a.limit or None]:
        board = board_id(ip)
        if board not in templates:
            skipped += 1; continue
        if board not in checks:
            checks[board] = G.GoldenCheck(templates[board], params)
        img = cv2.imread(str(ip)); h, w = img.shape[:2]
        gts = [(names[c], b) for c, b in read_gt(ip, h, w)]
        dets, _ = det(img)
        t0 = time.perf_counter()
        kept, dropped, al = checks[board](img, dets)
        times.append((time.perf_counter() - t0) * 1e3)
        align_fail += not al.ok
        for acc, d in ((base, dets), (gold, kept), (one, one_type_per_place(kept))):
            for k, c in zip(range(3), score(d, gts, a.iou)):
                acc[k].update(c)
        for name, _, box in kept:  # why does each kept false alarm survive?
            same = [b for g, b in gts if g == name and iou(box, b) >= a.iou]
            near = [g for g, b in gts if iou(box, b) > 0.05]
            if not same:
                why["on a real defect, but wrong type" if near and name not in near else
                    "on a real defect, box fits badly" if near else "no labelled defect there"] += 1
        n += 1
        if saved < a.save and dropped:
            vis = img.copy()
            for _, b in gts:
                cv2.rectangle(vis, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (255, 0, 0), 3)
            for col, ds in (((0, 200, 0), kept), ((150, 150, 150), dropped)):
                for _, _, b in ds:
                    cv2.rectangle(vis, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), col, 2)
            cv2.imwrite(str(out_dir / f"MARKED_{ip.name}"), vis); saved += 1

    sb, sg, so = summary(*base, n), summary(*gold, n), summary(*one, n)
    print(f"\n{n} boards ({skipped} without template, {align_fail} alignment failures -> filter skipped)")
    print(f"{'':24s}{'detector':>12s}{'+ golden':>12s}{'+ one type':>12s}")
    for k in sb:
        print(f"{k:24s}{sb[k]:>12}{sg[k]:>12}{so[k]:>12}")
    print(f"golden check time       {sum(times) / max(1, len(times)):.0f} ms/board (laptop)")
    print("per class false alarms  ", dict(base[1]), "->", dict(gold[1]))
    print("per class missed        ", dict(base[2]), "->", dict(gold[2]), "->", dict(one[2]))
    print("kept alarms that match no label:", dict(why), "(any others are second boxes on a found defect)")
    res = {"boards": n, "alignment_failures": align_fail, "detector": sb, "detector_plus_golden": sg, "plus_one_type_per_place": so,
           "golden_ms": round(sum(times) / max(1, len(times)), 1)}
    (ROOT / "bench" / "golden_eval.json").write_text(json.dumps(res, indent=2))
    print("wrote bench/golden_eval.json; examples in bench/golden_examples (blue = truth, green = kept, grey = dropped)")


if __name__ == "__main__":
    main()
