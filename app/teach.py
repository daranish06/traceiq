#!/usr/bin/env python3
"""
Teach TraceIQ a new board design from photos of GOOD boards (no training), then check others against it.

  python app/teach.py learn kit1 --photos good1.jpg good2.jpg good3.jpg
  python app/teach.py check kit1 --photo board.jpg --out checked.jpg
  python app/teach.py list

One good photo is enough; 3 or more also teach it which places normally vary (solder shine, tilted
parts), so those are not reported. Data is stored in boards/<name>/ and never leaves the device.
"""
from __future__ import annotations

import argparse, json, re, sys, time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vision"))
import golden as G  # noqa: E402

BOARDS = ROOT / "boards"


def load_params() -> dict:
    f = ROOT / "models" / "golden_params.json"
    return {**G.DEFAULTS, **(json.loads(f.read_text()) if f.exists() else {})}


def learn(name: str, photos: list[np.ndarray]) -> dict:
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,40}", name):
        raise ValueError("board name: letters, digits, - and _ only")
    golden, used = G.build_golden(photos)
    noise = np.zeros(golden.shape[:2], np.uint8)
    if used >= 2:  # what already differs between good boards is normal variation
        for im in photos:
            al = G.align(im, golden)
            if al.ok:
                g, t, valid = G.prepare(im, golden, al.H)
                noise = cv2.max(noise, G.difference_map(g, t, valid))
        noise = cv2.dilate(noise, np.ones((7, 7), np.uint8))
    d = BOARDS / name
    d.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(d / "golden.png"), golden)
    cv2.imwrite(str(d / "noise.png"), noise)
    meta = {"name": name, "photos_given": len(photos), "photos_used": used,
            "learned": time.strftime("%Y-%m-%d %H:%M")}
    (d / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta


class TaughtBoard:
    def __init__(self, name: str):
        d = BOARDS / name
        self.golden = cv2.imread(str(d / "golden.png"))
        self.noise = cv2.imread(str(d / "noise.png"), cv2.IMREAD_GRAYSCALE)
        if self.golden is None or self.noise is None:
            raise FileNotFoundError(f"board '{name}' has not been taught yet")
        self.params = load_params()

    def changes(self, img: np.ndarray):
        """-> ([(score, box)], alignment), or (None, alignment) when the photo does not match this design."""
        al = G.align(self.golden, img)
        if not al.ok:
            return None, al
        diff = G.difference_map(*G.prepare(self.golden, img, al.H))
        noise = cv2.warpPerspective(self.noise, al.H, (img.shape[1], img.shape[0]))
        return G.changed_boxes(cv2.subtract(diff, noise), self.params["region_thresh"]), al


def read(p):
    im = cv2.imread(str(p))
    if im is None:
        sys.exit(f"cannot read {p}")
    return im


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("learn"); q.add_argument("name"); q.add_argument("--photos", nargs="+", required=True)
    q = sub.add_parser("check"); q.add_argument("name"); q.add_argument("--photo", required=True)
    q.add_argument("--out", default="checked.jpg")
    sub.add_parser("list")
    a = ap.parse_args()
    if a.cmd == "list":
        for f in sorted(BOARDS.glob("*/meta.json")):
            print(f.read_text())
        return
    t0 = time.perf_counter()
    if a.cmd == "learn":
        m = learn(a.name, [read(p) for p in a.photos])
        print(f"learned '{a.name}' from {m['photos_used']} of {m['photos_given']} photos "
              f"in {time.perf_counter() - t0:.1f} s")
        return
    img = read(a.photo)
    boxes, al = TaughtBoard(a.name).changes(img)
    if boxes is None:
        sys.exit(f"This photo does not match board '{a.name}' (only {al.inliers} matching points). Not checked.")
    for s, (x1, y1, x2, y2) in boxes:
        cv2.rectangle(img, (x1 - 8, y1 - 8), (x2 + 8, y2 + 8), (0, 0, 255), 3)
    cv2.imwrite(a.out, img)
    print(f"{len(boxes)} place(s) differ from the good board, {time.perf_counter() - t0:.1f} s -> {a.out}")


if __name__ == "__main__":
    main()
