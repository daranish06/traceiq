#!/usr/bin/env python3
"""
Measure the golden-board check on PKU-Market-PCB: the same boards are scored twice,
detector alone vs detector + golden filter, against ground truth.

PKU ships a defect-free photo of each board design (PCB_USED/01.JPG ... 12.JPG). The test image
"08_short_03....jpg" is compared with template 08.

  python vision/eval_golden.py --images datasets/pku_board/test/images --templates datasets/PCB_USED
"""
import argparse, json, sys, time
from collections import Counter
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
sys.path.insert(0, str(ROOT / "vision"))
from inspect_board import STAGES, Detector, label_path, list_images, stage_paths  # noqa: E402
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--templates", required=True, help="folder with 01.JPG ... 12.JPG (PKU PCB_USED)")
    ap.add_argument("--stage", type=int, choices=[1, 2], default=1)
    ap.add_argument("--iou", type=float, default=0.3)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--save", type=int, default=6, help="save this many example images to bench/golden_examples")
    a = ap.parse_args()

    model, thr_file = stage_paths(a.stage)
    thr = json.loads(Path(thr_file).read_text()) if Path(thr_file).exists() else {}
    det = Detector(model, class_thresholds=thr, tile=STAGES[a.stage]["imgsz"], tiling=STAGES[a.stage]["tiling"])
    names = det.names
    templates = {p.stem.split("_")[0].zfill(2): p for p in Path(a.templates).iterdir()
                 if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}}
    checks = {}
    out_dir = ROOT / "bench" / "golden_examples"; out_dir.mkdir(parents=True, exist_ok=True)

    base, gold = [Counter(), Counter(), Counter()], [Counter(), Counter(), Counter()]
    n = skipped = align_fail = saved = 0
    times = []
    for ip in list_images(a.images)[: a.limit or None]:
        board = ip.name.split("_")[0].zfill(2)
        if board not in templates:
            skipped += 1; continue
        if board not in checks:
            checks[board] = G.GoldenCheck(cv2.imread(str(templates[board])))
        img = cv2.imread(str(ip)); h, w = img.shape[:2]
        gts = []
        lp = label_path(ip)
        for line in (lp.read_text().split("\n") if lp.exists() else []):
            p = line.split()
            if len(p) == 5:
                c, x, y, bw, bh = int(p[0]), *map(float, p[1:])
                gts.append((names[c], [(x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h]))
        dets, _ = det(img)
        t0 = time.perf_counter()
        kept, dropped, mask, al = checks[board](img, dets)
        times.append((time.perf_counter() - t0) * 1e3)
        align_fail += not al.ok
        for acc, d in ((base, dets), (gold, kept)):
            for k, c in zip(range(3), score(d, gts, a.iou)):
                acc[k].update(c)
        n += 1
        if saved < a.save and mask is not None and dropped:
            vis = img.copy(); vis[mask > 0] = (0, 0, 255)
            for _, _, b in gts:
                cv2.rectangle(vis, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (255, 0, 0), 3)
            for col, ds in (((0, 200, 0), kept), ((150, 150, 150), dropped)):
                for _, _, b in ds:
                    cv2.rectangle(vis, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), col, 2)
            cv2.imwrite(str(out_dir / ip.name), vis); saved += 1

    sb, sg = summary(*base, n), summary(*gold, n)
    print(f"\n{n} boards ({skipped} without template, {align_fail} alignment failures -> filter skipped)")
    print(f"{'':24s}{'detector':>12s}{'+ golden':>12s}")
    for k in sb:
        print(f"{k:24s}{sb[k]:>12}{sg[k]:>12}")
    print(f"golden check time       {sum(times) / max(1, len(times)):.0f} ms/board (laptop)")
    print("per class false alarms  ", dict(base[1]), "->", dict(gold[1]))
    print("per class missed        ", dict(base[2]), "->", dict(gold[2]))
    res = {"boards": n, "alignment_failures": align_fail, "detector": sb, "detector_plus_golden": sg,
           "golden_ms": round(sum(times) / max(1, len(times)), 1)}
    (ROOT / "bench" / "golden_eval.json").write_text(json.dumps(res, indent=2))
    print("wrote bench/golden_eval.json; examples in bench/golden_examples (blue = truth, green = kept, grey = dropped)")


if __name__ == "__main__":
    main()
