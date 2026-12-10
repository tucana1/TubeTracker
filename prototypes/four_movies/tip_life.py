"""Is a long tube's growing tip seen by the tip detector all through its life?

    python -m prototypes.four_movies.tip_life [MOVIE ...] [--min 60]

A tube grows at its tip only: between two traces of one grain (bins b1 < b2, lengths L1 < L2) the tip was, at every
bin, somewhere on the later trace between L1 and L2 along it (the tube not moving otherwise). Per such pair, bin by
bin: the detector's strongest peak within 5 px of that stretch of the later trace (in the grain's frame, held-out
maps), its place along the trace, and from these: the share of bins with a peak (>= 0.15 of the movie's scale), the
longest run of bins without one, and how well the places rise from L1 to L2 (Spearman with the bin number, and the
median distance from the straight line between the two traces: a tip that is tracked grows steadily)."""
from __future__ import annotations

import json
import sys

import cv2
import numpy as np

from sparsetrack import tiptraj

from .bench import MOVIES, REPO, scored
from .look_stall import setup

NEAR, WEAK = 5.0, 0.15


def pairs(movies: list[str], lmin: float):
    for m in movies:
        cache, meta, R, prob, det, pred, census = setup(m)
        lab = json.loads((REPO / MOVIES[m][1]).read_text())
        rs, nb = int(meta.get("ref_start", 0)), int(meta["n_bins"])
        scale = float(det.scale())
        for gid in scored(lab):
            tr = sorted((int(k), t) for k, t in (lab["labels"].get(gid, {}).get("traces") or {}).items()
                        if t["state"] == "full" and len(t.get("path_xy_ref") or []) >= 2)
            drift = tiptraj.drift_per_bin(pred[gid], rs, nb)
            for (b1, t1), (b2, t2) in zip(tr[:-1], tr[1:]):
                if t2["length_px"] < lmin or t2["length_px"] - t1["length_px"] < 20 or b2 - b1 < 10:
                    continue
                yield m, gid, b1, b2, float(t1["length_px"]), float(t2["length_px"]), np.asarray(t2["path_xy_ref"], float), drift, det, scale


def main(movies: list[str], lmin: float) -> None:
    from scipy.stats import spearmanr
    rows = []
    for m, gid, b1, b2, L1, L2, path, drift, det, scale in pairs(movies, lmin):
        q, s = tiptraj._resample(path, 1.0)
        s = s * (L2 / max(s[-1], 1e-6))                      # the trace's own length as the annotator measured it
        keep = (s >= L1 - 10)
        q, s = q[keep], s[keep]
        got, where = [], []
        for b in range(b1 + 1, b2):
            D = det.tip(b)
            if D is None:
                got.append(False)
                continue
            p = q - drift[b2] + drift[b]
            x0, y0 = int(p[:, 0].min()) - 8, int(p[:, 1].min()) - 8
            x1, y1 = int(p[:, 0].max()) + 9, int(p[:, 1].max()) + 9
            x0, y0 = max(x0, 0), max(y0, 0)
            sub = np.asarray(D[y0:y1, x0:x1], np.float32) / 250.0
            if sub.size == 0:
                got.append(False)
                continue
            pk = (sub == cv2.dilate(sub, np.ones((9, 9), np.uint8))) & (sub >= WEAK * scale)
            ys, xs = np.nonzero(pk)
            best = None
            for y, x in zip(ys, xs):
                d = np.hypot(p[:, 0] - (x + x0 + 0.5), p[:, 1] - (y + y0 + 0.5))
                k = int(np.argmin(d))
                if d[k] <= NEAR and (best is None or sub[y, x] > best[0]):
                    best = (float(sub[y, x]), float(s[k]))
            got.append(best is not None)
            if best is not None:
                where.append((b, best[1]))
        got = np.asarray(got)
        run = longest = 0
        for g in got:
            run = 0 if g else run + 1
            longest = max(longest, run)
        rho = dev = float("nan")
        if len(where) >= 5:
            bb, ss = np.array(where).T
            rho = float(spearmanr(bb, ss)[0])
            dev = float(np.median(np.abs(ss - (L1 + (L2 - L1) * (bb - b1) / (b2 - b1)))))
        rows.append((m, got.mean(), longest, rho))
        print(f"{m} {gid} b{b1}-{b2}: {L1:.0f} -> {L2:.0f} px | a peak on the stretch at {got.mean():.2f} of the bins, longest "
              f"run without {longest} bins | places rise with time: rank correlation {rho:.2f}, median {dev:.0f} px from "
              f"steady growth", flush=True)
    for m in movies:
        r = [x for x in rows if x[0] == m]
        if r:
            print(f"{m}: {len(r)} stretches, median share of bins with a peak {np.median([x[1] for x in r]):.2f}, median "
                  f"longest run without {np.median([x[2] for x in r]):.0f} bins, rank correlation >= 0.8 in "
                  f"{sum(x[3] >= 0.8 for x in r)}", flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    lmin = float(a.pop(a.index("--min") + 1)) if "--min" in a else 60.0
    a = [x for x in a if x != "--min"]
    main(a or ["wt", "m1", "m2"], lmin)
