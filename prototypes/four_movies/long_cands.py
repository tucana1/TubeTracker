"""Long traces and the tip reader's candidates: is the annotator's apex among them, and if not, why not.

    python -m prototypes.four_movies.long_cands [MOVIE ...] [--min 150]

Per full trace of at least ``--min`` px on a grain the tip reader reads (kept candidates: retune.py build): the
reading's length there; the nearest candidate's tip to the annotator's apex (bins within 2) and the best candidate
length among those within the tip tolerance; the tip detector at the apex (its strongest value within 5 px, as a share
of the movie's scale) and that peak's rank among the window's peaks at that bin (the reader takes the strongest
``K_DET``); the tube map along the annotator's trace (share of its points with P >= 0.5, longest run below 0.3)."""
from __future__ import annotations

import sys

import cv2
import numpy as np
import json

from sparsetrack import tiptraj
from sparsetrack.analyze import Params

from .bench import MOVIES, REPO
from .look_stall import setup
from .retune import load, reading, targets, tip_read


def main(movies: list[str], lmin: float = 150.0) -> None:
    w = tiptraj.weights(Params())
    half = int(Params().tiptraj_half)
    for m in movies:
        cache, meta, R, prob, det, pred, census = setup(m)
        lab = json.loads((REPO / MOVIES[m][1]).read_text())
        ids = tip_read(m)
        Cs, T = load(m, ids), targets(m, ids)
        scale = float(det.scale())
        for gid in ids:
            C = Cs[gid]
            rd = None
            g = census[gid]
            traces = {int(k): t for k, t in (lab["labels"].get(gid, {}).get("traces") or {}).items()}
            for i, state, h, apex in T[gid]["traces"]:
                if state != "full" or h < lmin or apex is None:
                    continue
                rd = rd or reading(C, w)
                b = C["rs"] + i
                tol, ttol = max(2.0, 0.1 * h), max(5.0, 0.1 * h)
                dmin, best = 1e9, None
                for bb in range(b - 2, b + 3):
                    B = C["bins"].get(bb)
                    if not B or not B["n"]:
                        continue
                    d = np.hypot(*(B["tips"] - apex).T)
                    dmin = min(dmin, float(d.min()))
                    Lc = tiptraj.lengths(B["F"], w) + B["mid"]
                    for k in np.flatnonzero(d <= ttol):
                        if best is None or abs(Lc[k] - h) < abs(best - h):
                            best = float(Lc[k])
                # the detector at the apex, and its rank in the reader's window
                drift = C["drift"][b]
                cx, cy = g["x"] + drift[0], g["y"] + drift[1]
                ix, iy = int(round(cx)), int(round(cy))
                D = det.tip(b)
                dv, rank, npk = 0.0, None, 0
                if D is not None:
                    Dt = tiptraj._crop(D, ix, iy, half).astype(np.float32) / 250.0
                    S = 2 * half
                    jj, ii = np.meshgrid(np.arange(S, dtype=np.float32), np.arange(S, dtype=np.float32))
                    gx, gy = cx - (ix - half) - 0.5, cy - (iy - half) - 0.5
                    rg = np.hypot(jj - gx, ii - gy)
                    mm = np.where((rg >= g["r"] - 2) & (rg <= half - 4), Dt, -1.0).astype(np.float32)
                    pk = (mm == cv2.dilate(mm, np.ones((9, 9), np.uint8))) & (mm >= tiptraj.DET_MIN)
                    ys, xs = np.nonzero(pk)
                    vals = mm[ys, xs]
                    a = apex + drift - np.array([ix - half + 0.5, iy - half + 0.5])   # the apex in the crop
                    near = np.hypot(xs - a[0], ys - a[1]) <= 5.0
                    npk = len(vals)
                    if near.any():
                        dv = float(vals[near].max())
                        rank = int((vals > dv).sum()) + 1
                    in_win = 0 <= a[0] < S and 0 <= a[1] < S
                else:
                    in_win = True
                # the tube map along the annotator's trace
                key = min(traces, key=lambda k: abs(k - b))
                path = np.asarray(traces[key]["path_xy_ref"], float)
                q, _ = tiptraj._resample(path, 1.0)
                P = np.asarray(prob.bins[b])
                qi = np.clip(np.round(q - 0.5).astype(int), 0, [P.shape[1] - 1, P.shape[0] - 1])
                pv = P[qi[:, 1], qi[:, 0]].astype(np.float32) / 250.0
                far = np.hypot(*(q - np.array([cx, cy])).T) > g["r"] + 3
                pv = pv[far] if far.any() else pv
                low = np.concatenate([[0], (pv < 0.3).astype(int), [0]])
                dl = np.diff(low)
                runs = np.flatnonzero(dl == -1) - np.flatnonzero(dl == 1)
                k = rd["choice"][i]
                print(f"{m} {gid} b{b}: annotator {h:.0f} px | read {rd['L'][i]:.0f} ({'held' if k == -2 else 'none' if k == -1 else 'cand'})"
                      f" | nearest candidate tip {dmin:.0f} px, best length there {'-' if best is None else f'{best:.0f}'}"
                      f" | detector at apex {dv / max(scale, 1e-6):.2f} of scale, rank {rank if rank else '-'} of {npk}"
                      f"{'' if in_win else ' (apex outside the window)'} | map on the trace {float((pv >= 0.5).mean()):.2f}, "
                      f"longest gap {int(runs.max()) if len(runs) else 0} px", flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    lmin = float(a.pop(a.index("--min") + 1)) if "--min" in a else 150.0
    a = [x for x in a if x != "--min"]
    main(a or ["wt", "m1", "m2"], lmin)
