"""The beam tracer's ceiling from an oracle start: is the annotator's apex among the ends of the routes traced from
the annotator's exit (first direction of the trace), and how good is the straightest route alone?

    python -m prototypes.tipgraph.ceiling MOVIE [MIN_LEN]"""
from __future__ import annotations

import json
import math
import sys
import time

import cv2
import numpy as np

from sparsetrack import stack
from sparsetrack.render import Renderer

from . import tracer
from .nodes import MOVIES, PROB, REPO


def crop_for(H: np.ndarray, shape, margin: int = 90):
    lo = np.floor(H.min(axis=0) - margin).astype(int)
    hi = np.ceil(H.max(axis=0) + margin).astype(int)
    return max(lo[0], 0), max(lo[1], 0), min(hi[0], shape[1]), min(hi[1], shape[0])


def registered(rend: Renderer, b: int) -> np.ndarray:
    img = np.asarray(rend.bins[b], np.float32)
    sh = rend.shifts[b]
    return cv2.warpAffine(img, np.float32([[1, 0, -sh[0]], [0, 1, -sh[1]]]), (img.shape[1], img.shape[0]),
                          borderMode=cv2.BORDER_REPLICATE)


def routes_for(pbins, rend, b: int, H: np.ndarray, prob=None):
    full = np.asarray(pbins[b])
    x0, y0, x1, y1 = crop_for(H, full.shape)
    P = full[y0:y1, x0:x1].astype(np.float32) / 250.0
    G = tracer.grain_mask(registered(rend, b)[y0:y1, x0:x1])
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(H, axis=0).T))])
    at = lambda v: np.array([np.interp(v, s, H[:, 0]), np.interp(v, s, H[:, 1])])
    st, a = at(min(3.0, s[-1] / 3)), at(min(9.0, s[-1]))
    routes = tracer.trace(P, st - [x0, y0], math.atan2(a[1] - st[1], a[0] - st[0]), grains=G)
    for r in routes:
        r["pts"] = r["pts"] + [x0, y0]
        r["L"] = float(min(3.0, s[-1] / 3)) + r["arc"]
    return routes


def main(movie: str, min_len: float = 40.0):
    cache, _, labels = MOVIES[movie]
    lab = json.loads((REPO / labels).read_text())
    pbins, _ = stack.load(REPO / cache / PROB)
    rend = Renderer(*stack.load(REPO / cache))
    rows, t0 = [], time.time()
    for gid, gl in lab["grains"].items():
        if gl.get("excluded"):
            continue
        for b, t in (lab["labels"][gid].get("traces") or {}).items():
            if t["state"] != "full" or t["length_px"] < min_len:
                continue
            H = np.asarray(t["path_xy_ref"], float)
            h = float(t["length_px"])
            routes = routes_for(pbins, rend, int(b), H)
            tol_t, tol_l = max(5.0, 0.1 * h), max(2.0, 0.1 * h)
            d = [float(np.hypot(*(r["pts"][-1] - H[-1]))) for r in routes]
            ok = [i for i, r in enumerate(routes) if d[i] <= tol_t and abs(r["L"] - h) <= tol_l]
            rows.append(dict(gid=gid, bin=int(b), h=h, n=len(routes), first_tip=d[0] if d else 1e9,
                             first_L=routes[0]["L"] if routes else 0.0, rank=(ok[0] + 1) if ok else None,
                             any_tip=min(d) if d else 1e9, contact=bool(t.get("contact"))))
    for name, sel in (("%d-200 px" % min_len, lambda r: r["h"] < 200), (">= 200 px", lambda r: r["h"] >= 200), ("all", lambda r: True)):
        s = [r for r in rows if sel(r)]
        if s:
            tip1 = sum(r["first_tip"] <= max(5, 0.1 * r["h"]) and abs(r["first_L"] - r["h"]) <= max(2, 0.1 * r["h"]) for r in s)
            print(f"{movie} {name:>10}: n {len(s):2d} | straightest route right (apex and length): {tip1:2d} | a route right: "
                  f"{sum(r['rank'] is not None for r in s):2d} (within the first 3: {sum(r['rank'] is not None and r['rank'] <= 3 for r in s):2d}) "
                  f"| routes per trace median {int(np.median([r['n'] for r in s]))}")
    print(f"   ({time.time() - t0:.0f} s)")
    return rows


if __name__ == "__main__":
    rows = main(sys.argv[1], *(float(a) for a in sys.argv[2:3]))
    for r in sorted(rows, key=lambda r: (r["gid"], r["bin"])):
        if r["rank"] != 1:
            print(f"   {r['gid']} b{r['bin']:>3} you {r['h']:6.1f} | straightest {r['first_L']:6.1f}, end {r['first_tip']:6.1f} px off | "
                  f"{'route %d right' % r['rank'] if r['rank'] else 'none right (nearest end %.0f px off)' % r['any_tip']} of {r['n']}"
                  f"{' (touching)' if r['contact'] else ''}")
