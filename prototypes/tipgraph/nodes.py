"""Every growing tip the detector sees, whole field, every bin: the nodes of the tip graph.

    python -m prototypes.tipgraph.nodes MOVIE [DET_DIR]

Per bin: the local maxima (9 x 9) of the tip detector's map at or above ``DET_MIN``, with the map's value, the tube
map's value there and the tube band's axis (the structure tensor of the tube map over ~6 px: an unsigned direction and
how line-like the band is). Saved to runs/research/tipgraph/<movie>/nodes.npz: ``b, x, y, v, p, ax, ay, lin``
(x, y in registered frame coordinates, pixel centres at +0.5 as everywhere else)."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from sparsetrack import stack, tiptraj  # noqa: E402

OUT = REPO / "runs/research/tipgraph"
MOVIES = {"ld": ("runs/sparsetrack/ld", "runs/research/tip_detector/det3/tip3_m2m1/ld", "benchmark/labels/ld_v1.json"),
          "m2": ("runs/sparsetrack/m2", "runs/research/tip_detector/det3/tip3_ldm1/m2", "benchmark/labels/m2_v1.json"),
          "m1": ("runs/sparsetrack/m1", "runs/research/tip_detector/det3/tip3_ldm2/m1", "benchmark/labels/m1_v1.json"),
          "wt": ("runs/sparsetrack/heldout_WT-HZ-10-7-26", "runs/sparsetrack/heldout_WT-HZ-10-7-26/det_tips_v3_all",
                 "benchmark/labels/heldout_WT-HZ-10-7-26_v1.json")}
DET_MIN = 0.05
PROB = "prob_tubes_bn_real_ld_m2"
TD = "runs/research/tip_detector"
# what a reading named <movie>_<stack> was made with: (tube maps inside the movie's cache, tip-detector maps);
# "" = the shipped maps and the version 3 folds; "v10" = every network trained without the movie it reads
STACKS = {"": {m: (PROB, v[1]) for m, v in MOVIES.items()},
          "v10": {"wt": ("prob_tubes_bn_real_ld_m2_m1", MOVIES["wt"][1]),
                  "m1": ("prob_tn4_ldm2wt", f"{TD}/det4/tip4_ldm2wt/m1"),
                  "m2": ("prob_tn4_ldm1wt", f"{TD}/det4/tip4_ldm1wt/m2"),
                  "ld": ("prob_tn4_m2m1wt", f"{TD}/det4/tip4_m2m1wt/ld")}}


def stack_of(movie: str, stack: str = "") -> tuple[str, str, str]:
    """(tube map cache, tip-detector maps, the nodes file's tag) of ``movie`` in ``stack``; nodes built if missing."""
    prob, det = STACKS[stack][movie]
    tag = f"_{stack}" if stack else ""
    if not (OUT / movie / f"nodes{tag}.npz").exists():
        build(movie, det, f"{MOVIES[movie][0]}/{prob}", tag)
    return f"{MOVIES[movie][0]}/{prob}", det, tag


def build(movie: str, det_dir: str | None = None, prob: str | None = None, tag: str = "") -> Path:
    cache, det_default, _ = MOVIES[movie]
    det = tiptraj.DetMaps(REPO / (det_dir or det_default))
    pbins, meta = stack.load(REPO / (prob or f"{cache}/{PROB}"))
    nb = int(meta["n_bins"])
    cols = {k: [] for k in ("b", "x", "y", "v", "p", "ax", "ay", "lin")}
    t0 = time.time()
    for b in range(nb):
        D = det.tip(b)
        if D is None:
            continue
        m = D.astype(np.float32) / 250.0
        pk = (m == cv2.dilate(m, np.ones((9, 9), np.uint8))) & (m >= DET_MIN)
        ys, xs = np.nonzero(pk)
        if not len(ys):
            continue
        P = np.asarray(pbins[b], np.float32) / 250.0
        gx, gy = cv2.Sobel(P, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(P, cv2.CV_32F, 0, 1, ksize=3)
        jxx, jxy, jyy = (cv2.GaussianBlur(a, (0, 0), 3.0) for a in (gx * gx, gx * gy, gy * gy))
        a, bb, c = jxx[ys, xs], jxy[ys, xs], jyy[ys, xs]
        # the band's axis is the eigenvector of the SMALLER eigenvalue (across the band the map changes most)
        tr, det_ = a + c, a * c - bb * bb
        disc = np.sqrt(np.maximum(tr * tr / 4 - det_, 0.0))
        l1, l2 = tr / 2 + disc, tr / 2 - disc
        vx, vy = l2 - c, bb  # eigenvector for l2: (l2 - c, b) (or (b, l2 - a))
        alt = np.abs(vx) + np.abs(vy) < 1e-9
        vx, vy = np.where(alt, bb, vx), np.where(alt, l2 - a, vy)
        n = np.hypot(vx, vy)
        ok = n > 1e-9
        vx, vy = np.where(ok, vx / np.maximum(n, 1e-9), 0.0), np.where(ok, vy / np.maximum(n, 1e-9), 0.0)
        cols["b"].append(np.full(len(ys), b, np.int32))
        cols["x"].append(xs + 0.5), cols["y"].append(ys + 0.5)
        cols["v"].append(m[ys, xs]), cols["p"].append(P[ys, xs])
        cols["ax"].append(vx), cols["ay"].append(vy)
        cols["lin"].append((l1 - l2) / np.maximum(l1 + l2, 1e-9))
    out = OUT / movie
    out.mkdir(parents=True, exist_ok=True)
    arr = {k: np.concatenate(v).astype(np.int32 if k == "b" else np.float32) for k, v in cols.items()}
    np.savez_compressed(out / f"nodes{tag}.npz", **arr, scale=np.float32(det.scale()), n_bins=nb)
    per = np.bincount(arr["b"], minlength=nb)
    print(f"{movie}: {len(arr['b'])} nodes over {nb} bins in {time.time() - t0:.0f} s; per bin median {int(np.median(per[per > 0]))}, "
          f"max {per.max()}; detector scale {det.scale():.3f}")
    return out / f"nodes{tag}.npz"


if __name__ == "__main__":
    build(sys.argv[1], *(sys.argv[2:3]))
