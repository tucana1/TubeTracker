"""The crossing tracer (prototypes/tipgraph/streamline.py) started by the program instead of the annotator, at the traced
bins: from the base of the followed body, or from any place on the grain's rim where the tube map leads outwards.

    python -m prototypes.follow_tube.carry MOVIE NET      # which starts keep the tracer right, against the follower"""
from __future__ import annotations

import json
import math
import pickle
import sys

import cv2
import numpy as np

from sparsetrack import stack, tiptraj

from prototypes.four_movies.bench import HELD_OUT, MOVIES, OUT as BENCH, REPO
from prototypes.tip_detector.common3 import Movie3
from prototypes.tipgraph.streamline import K, end_extension, ray_evidence, trace

from .follow import OUT

HALF = 330


class Tracer:
    """Streamlines in one movie's held-out tube map, in reference coordinates."""

    def __init__(self, movie: str):
        cache = REPO / MOVIES[movie][0]
        self.P, _ = stack.load(cache / f"prob_{HELD_OUT[movie]['model'].split('/')[-1][:-3]}")
        self._at = None

    def window(self, b: int, c, half: int = HALF):
        key = (b, int(c[0]) // 8, int(c[1]) // 8, half)
        if self._at != key:
            H, W = self.P.shape[1:]
            x0, y0 = max(int(c[0]) - half, 0), max(int(c[1]) - half, 0)
            P = np.asarray(self.P[b][y0:min(int(c[1]) + half, H), x0:min(int(c[0]) + half, W)], np.float32) / 250.0
            self.org, self.crop, self.ev, self._at = np.array([x0, y0], float), P, ray_evidence(P), key
        return self.crop

    def run(self, b: int, c, start, heading: float, over=None) -> np.ndarray:
        P = self.window(b, c)
        pts = end_extension(P, trace(P, np.asarray(start, float) - self.org, heading, ev=self.ev, over=over, over_gap=30.0))
        return pts + self.org

    def rim(self, b: int, c, r: float, least: float = 0.45) -> list[tuple[np.ndarray, float, float]]:
        """(start, heading, strength) where the map leads outwards from just outside the rim: local maxima over angle."""
        self.window(b, c)
        R, th = self.ev
        n = 72
        a = np.arange(n) * 2 * math.pi / n
        v = np.zeros(n)
        for i, t in enumerate(a):
            best = 0.0
            for rr in (r + 1, r + 4):
                p = np.asarray(c) + rr * np.array([math.cos(t), math.sin(t)]) - self.org
                j, q = int(round(p[0] - 0.5)), int(round(p[1] - 0.5))
                if 0 <= q < R.shape[1] and 0 <= j < R.shape[2]:
                    k0 = int(round(t / (2 * math.pi / K))) % K
                    best = max(best, max(float(R[(k0 + d) % K, q, j]) for d in range(-5, 6)))
            v[i] = best
        out = []
        for i in range(n):
            w = v[[(i + d) % n for d in range(-4, 5)]]
            if v[i] >= least and v[i] >= w.max() - 1e-9 and not any(abs(math.remainder(a[i] - x[1], 2 * math.pi)) < 0.3 for x in out):
                p = np.asarray(c) + (r + 2) * np.array([math.cos(a[i]), math.sin(a[i])])
                out.append((p, a[i], v[i]))
        return out


def length(p: np.ndarray) -> float:
    return float(np.hypot(*np.diff(p, axis=0).T).sum()) if len(p) > 1 else 0.0


def main(movie: str, net: str) -> None:
    mv, Tr = Movie3(movie), Tracer(movie)
    tag = f"auto_{movie}_{net}_s2_relay_across_tta4"
    S, B = json.loads((OUT / f"{tag}.json").read_text()), pickle.loads((OUT / f"{tag}.bodies.pkl").read_bytes())
    pred = {g["id"]: g for g in json.loads((BENCH / f"{movie}_v11" / "predictions.json").read_text())["grains"]}
    cen = {c["id"]: c for c in json.loads((REPO / MOVIES[movie][0] / "grains.json").read_text())["grains"]}
    tot = np.zeros(6, int)
    for gid in S:
        D = tiptraj.drift_per_bin(pred[gid], mv.rs, mv.nb + 1)
        for bs, t in sorted((mv.labels[gid].get("traces") or {}).items(), key=lambda x: int(x[0])):
            b, h = int(bs), float(t.get("length_px") or 0)
            if t["state"] != "full" or h < 40 or t.get("contact"):
                continue
            F = S[gid]["follower"]
            f = F[min(b - mv.rs, len(F) - 1)]
            tol = max(2.0, 0.1 * h)
            g = pred[gid]
            c = np.array([g["x"], g["y"]]) + D[b]
            r = float(cen.get(gid, {}).get("r") or 12.0)
            ks = [k for k in sorted(B.get(gid) or {}) if k <= b]
            body_L, rims = np.nan, []
            if ks:
                q = tiptraj._resample(np.asarray(B[gid][ks[-1]], float) + D[b], 1.0)[0]
                if len(q) > 9:
                    p = Tr.run(b, c, q[3], math.atan2(*(q[8] - q[3])[::-1]))
                    body_L = 3.0 + length(p)
            for st, a, v in Tr.rim(b, c, r):
                rims.append(2.0 + length(Tr.run(b, c, st, a)))
            ok = lambda L: abs(L - h) <= tol  # noqa: E731
            e = np.hypot(*(np.asarray(t["path_xy_ref"], float)[0] - c)) - r
            tot += [1, ok(f), ok(body_L), any(ok(x) for x in rims), ok(f) or ok(body_L), ok(f) or any(ok(x) for x in rims)]
            print(f"{gid} b{b} annotator {h:.0f} | follower {f:.0f}{'*' if ok(f) else ''} | tracer from its base {body_L:.0f}"
                  f"{'*' if ok(body_L) else ''} | from the rim {' '.join(f'{x:.0f}' + ('*' if ok(x) else '') for x in rims)} | exit {e:+.0f} px from the rim")
    print(f"{movie}: {tot[0]} traces of 40 px or more: follower {tot[1]}, tracer from its base {tot[2]}, some rim start {tot[3]}, "
          f"follower or base {tot[4]}, follower or some rim start {tot[5]}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
