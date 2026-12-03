"""The tip graph: detected tips (nodes.py) linked between bins where one tip can have grown into the other.

An edge j -> k (bins b' < b, gap g = b - b') exists where k lies within ``R0 + VSTEP * g`` px of j (at most ``RMAX``)
and the tube map of bin b marks the straight segment between them (a tube leaves material where its tip went). Its
cost: the gap, the unmarked share of the segment, a move across the band's axis at k, a speed above ``VSOFT``. A node
is worth its detector value. One grain's tip trajectory is then a cheapest path through the graph (``follow``): first
order, exact, grain-independent edges (tips are followed in the field's coordinates, wherever the grain goes)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from sparsetrack import stack

from .nodes import MOVIES, OUT, PROB, REPO

DEFAULT = dict(G=12, R0=3.0, VSTEP=3.5, RMAX=30.0, P_ON=0.35, MIN_SUP=0.7, MAX_RUN=4.0, MIN_COS=0.5, LIN_MIN=0.3,
               VSOFT=4.0, w_det=1.0, w_gap=0.3, w_sup=2.0, w_axis=1.0, w_v=0.1, hold=0.02)


class Graph:
    def __init__(self, movie: str, tag: str = "", prob: str | None = None, **kw):
        self.movie, self.kw = movie, {**DEFAULT, **kw}
        z = np.load(OUT / movie / f"nodes{tag}.npz")
        self.b, self.x, self.y, self.v = z["b"], z["x"].astype(np.float64), z["y"].astype(np.float64), z["v"]
        self.ax, self.ay, self.lin, self.p = z["ax"], z["ay"], z["lin"], z["p"]
        self.scale, self.nb = float(z["scale"]), int(z["n_bins"])
        self.start = np.searchsorted(self.b, np.arange(self.nb + 1))  # nodes of bin b: start[b] .. start[b + 1]
        self.xy = np.stack([self.x, self.y], 1)
        self.pbins, _ = stack.load(REPO / (prob or f"{MOVIES[movie][0]}/{PROB}"))
        self.edges: dict[int, tuple] = {}
        self._trees: dict[int, cKDTree] = {}

    def nodes_at(self, b: int) -> slice:
        return slice(int(self.start[b]), int(self.start[b + 1]))

    def tree(self, b: int):
        if b not in self._trees:
            s = self.nodes_at(b)
            self._trees[b] = cKDTree(self.xy[s]) if s.stop > s.start else None
        return self._trees[b]

    def into(self, b: int) -> tuple:
        """Edges into bin b: (src node, dst node, cost), gated."""
        if b in self.edges:
            return self.edges[b]
        k = self.kw
        sb = self.nodes_at(b)
        src, dst, gap = [], [], []
        if sb.stop > sb.start:
            for g in range(1, k["G"] + 1):
                t = self.tree(b - g) if b - g >= 0 else None
                if t is None:
                    continue
                r = min(k["R0"] + k["VSTEP"] * g, k["RMAX"])
                for i, js in enumerate(t.query_ball_point(self.xy[sb], r)):
                    if js:
                        src.extend(self.start[b - g] + np.asarray(js)), dst.extend([sb.start + i] * len(js))
                        gap.extend([g] * len(js))
        if not src:
            self.edges[b] = (np.zeros(0, int), np.zeros(0, int), np.zeros(0))
            return self.edges[b]
        src, dst, gap = np.asarray(src), np.asarray(dst), np.asarray(gap, float)
        d = self.xy[dst] - self.xy[src]
        dist = np.hypot(d[:, 0], d[:, 1])
        # the tube map along the segment (bin b's map, any marked pixel within 1 px)
        P = np.asarray(self.pbins[b])
        import cv2
        on = cv2.dilate((P >= k["P_ON"] * 250).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        S = 16
        t = np.linspace(0.0, 1.0, S)[None, :]
        sx = np.clip((self.x[src][:, None] + t * d[:, :1] - 0.5).round().astype(int), 0, P.shape[1] - 1)
        sy = np.clip((self.y[src][:, None] + t * d[:, 1:] - 0.5).round().astype(int), 0, P.shape[0] - 1)
        m = on[sy, sx]
        sup = m.mean(axis=1)
        run = np.zeros(len(src))
        cur = np.zeros(len(src))
        for c in range(S):  # the longest unmarked run, in samples
            cur = np.where(m[:, c], 0.0, cur + 1.0)
            run = np.maximum(run, cur)
        run_px = run * dist / (S - 1)
        cosax = np.abs(d[:, 0] * self.ax[dst] + d[:, 1] * self.ay[dst]) / np.maximum(dist, 1e-9)
        judged = (dist >= 3.0) & (self.lin[dst] >= k["LIN_MIN"])
        keep = (sup >= k["MIN_SUP"]) & (run_px <= k["MAX_RUN"]) & (~judged | (cosax >= k["MIN_COS"]))
        cost = (k["w_gap"] * (gap - 1) + k["w_sup"] * (1 - sup) + np.where(judged, k["w_axis"] * (1 - cosax ** 2), 0.0)
                + k["w_v"] * np.maximum(0.0, dist / gap - k["VSOFT"]) ** 2 + k["hold"] * (gap - 1))
        self.edges[b] = (src[keep], dst[keep], cost[keep])
        return self.edges[b]

    def reward(self, idx) -> np.ndarray:
        return -self.kw["w_det"] * np.minimum(self.v[idx] / self.scale, 1.5)

    def nearest(self, b: int, xy, within: float) -> int | None:
        t = self.tree(b)
        if t is None:
            return None
        d, i = t.query(np.asarray(xy, float))
        return int(self.start[b] + i) if d <= within else None

    def follow(self, start: int, last_bin: int | None = None) -> list[int]:
        """The cheapest chain of nodes from node ``start`` on (ending wherever is cheapest: a tube may stop)."""
        last_bin = self.nb - 1 if last_bin is None else last_bin
        cost = np.full(len(self.b), np.inf)
        back = np.full(len(self.b), -1, np.int64)
        cost[start] = self.reward([start])[0]
        for b in range(int(self.b[start]) + 1, last_bin + 1):
            src, dst, ec = self.into(b)
            if not len(src):
                continue
            c = cost[src] + ec
            ok = np.isfinite(c)
            if not ok.any():
                continue
            src, dst, c = src[ok], dst[ok], c[ok]
            order = np.lexsort((c, dst))
            first = np.concatenate([[True], dst[order][1:] != dst[order][:-1]])
            d1, s1, c1 = dst[order][first], src[order][first], c[order][first]
            cost[d1] = c1 + self.reward(d1)
            back[d1] = s1
        fin = np.flatnonzero(np.isfinite(cost))
        end = fin[np.argmin(cost[fin] + self.kw["hold"] * (last_bin - self.b[fin]))]
        chain = [int(end)]
        while back[chain[-1]] >= 0:
            chain.append(int(back[chain[-1]]))
        return chain[::-1]
