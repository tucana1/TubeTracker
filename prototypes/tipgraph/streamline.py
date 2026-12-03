"""Tracing a tube forward from its exit in ONE bin's tube map, straight through crossings (a streamline tracer, as
fibre tracking follows the orientation peak nearest the incoming direction).

Evidence: for each of ``K`` directions, the tube map's mean along the ray of ``RAY`` px ahead of a pixel. A step
(1 px) goes to the direction within ``FAN`` degrees of the current heading with the most evidence ahead, a turn costing
``TURN`` per radian (straight on wins at a crossing; the band's own curve is followed); the heading changes by at most
``MAX_TURN`` degrees a px; the position is pulled to the band's middle. It stops where no direction has ``STOP`` ahead,
after trying to cross a gap of up to ``GAP`` px straight on. ``trace`` returns the polyline; its end is the tube's
apex if the tracer never left the tube.

    python -m prototypes.tipgraph.streamline MOVIE   (oracle start: the annotator's exit and first direction)"""
from __future__ import annotations

import json
import math
import sys

import cv2
import numpy as np

from .nodes import MOVIES, PROB, REPO

K, RAY, FAN, TURN, MAX_TURN, STOP, GAP = 48, 14.0, 40.0, 0.35, 12.0, 0.45, 10.0


def ray_evidence(P: np.ndarray, k: int = K, ray: float = RAY) -> tuple[np.ndarray, np.ndarray]:
    """(k, h, w): the map's mean along the ray of ``ray`` px from each pixel in each direction; the directions."""
    th = np.arange(k) * 2 * math.pi / k
    r = int(math.ceil(ray)) + 1
    out = np.empty((k,) + P.shape, np.float32)
    for i, t in enumerate(th):
        ker = np.zeros((2 * r + 1, 2 * r + 1), np.float32)
        for s in np.arange(1.0, ray + 0.01, 0.5):
            x, y = r + s * math.cos(t), r + s * math.sin(t)
            x0, y0 = int(math.floor(x)), int(math.floor(y))
            fx, fy = x - x0, y - y0
            for dx, dy, w in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
                ker[y0 + dy, x0 + dx] += w
        ker /= ker.sum()
        # filter2D correlates: out(p) = sum ker(q) P(p + q - anchor), the ray ahead of p
        out[i] = cv2.filter2D(P, -1, ker, borderType=cv2.BORDER_CONSTANT)
    return out, th


class PointRays:
    """``ray_evidence`` evaluated only where a walk asks for it (the same values: the map's mean along the ray, zeros
    beyond the crop), for short walks in a window that changes every bin. ``trace(..., ev=PointRays(P).ev)``."""

    def __init__(self, P: np.ndarray, k: int = K, ray: float = RAY):
        self.pad = int(math.ceil(ray)) + 2
        self.P = np.pad(np.asarray(P, np.float32), self.pad)
        self.th = np.arange(k) * 2 * math.pi / k
        s = np.arange(1.0, ray + 0.01, 0.5)
        self.dx, self.dy = s[None, :] * np.cos(self.th)[:, None], s[None, :] * np.sin(self.th)[:, None]

    @property
    def ev(self):
        return self, self.th

    def __getitem__(self, key):
        c, i, j = key
        x, y = j + self.pad + self.dx[c], i + self.pad + self.dy[c]
        x0, y0 = np.floor(x).astype(np.intp), np.floor(y).astype(np.intp)
        fx, fy = x - x0, y - y0
        P = self.P
        v = (P[y0, x0] * (1 - fx) * (1 - fy) + P[y0, x0 + 1] * fx * (1 - fy) + P[y0 + 1, x0] * (1 - fx) * fy
             + P[y0 + 1, x0 + 1] * fx * fy)
        return v.mean(axis=-1)


def trace(P: np.ndarray, start, heading: float, max_len: float = 900.0, ev=None, blocked=None, over=None,
          over_gap: float = 0.0, gap_max: float = GAP) -> np.ndarray:
    """The streamline from ``start`` (x, y in the crop's pixel-centre coordinates) with ``heading`` (radians).
    ``over``: a mask (grains) the walk may cross straight on for up to ``over_gap`` px where the map has nothing
    (the tube map does not mark tubes over grains)."""
    R, th = ev if ev is not None else ray_evidence(P)
    k = len(th)
    h, w = P.shape
    Pb = cv2.GaussianBlur(P, (0, 0), 2.5)
    gy, gx = np.gradient(Pb)
    pos = np.array(start, float)
    fan = int(round(FAN / (360.0 / k)))
    pts = [pos.copy()]
    seen = np.zeros(P.shape, np.uint8)
    arc, gap, crossing = 0.0, 0.0, False
    while arc < max_len:
        j, i = int(round(pos[0] - 0.5)), int(round(pos[1] - 0.5))
        if not (2 <= i < h - 2 and 2 <= j < w - 2) or (blocked is not None and blocked[i, j]):
            break
        kc = int(round(heading / (2 * math.pi / k))) % k
        cand = [(kc + d) % k for d in range(-fan, fan + 1)]
        dth = np.array([math.remainder(th[c] - heading, 2 * math.pi) for c in cand])
        val = R[cand, i, j] - TURN * np.abs(dth)
        b = int(np.argmax(val))
        if R[cand[b], i, j] < STOP:
            # nothing ahead: across a gap straight on (the map loses tubes under others and at focus changes)?
            ahead = pos + (gap + 4.0) * np.array([math.cos(heading), math.sin(heading)])
            aj, ai = int(round(ahead[0] - 0.5)), int(round(ahead[1] - 0.5))
            if gap < gap_max and 0 <= ai < h and 0 <= aj < w and R[kc, ai, aj] >= STOP:
                gap += 1.0
            elif over is not None and gap < over_gap and (over[i, j] or gap > 0 and crossing):
                gap += 1.0   # over a grain: straight on until the map starts again, or over_gap
                crossing = True
            else:
                break
        else:
            gap, crossing = 0.0, False
            heading += float(np.clip(dth[b], -math.radians(MAX_TURN), math.radians(MAX_TURN)))
        pos = pos + np.array([math.cos(heading), math.sin(heading)])
        j, i = int(np.clip(round(pos[0] - 0.5), 1, w - 2)), int(np.clip(round(pos[1] - 0.5), 1, h - 2))
        n = np.array([-math.sin(heading), math.cos(heading)])  # pulled across the heading to the band's middle
        pos = pos + n * float(np.clip(4.0 * (gx[i, j] * n[0] + gy[i, j] * n[1]), -0.5, 0.5))
        arc += 1.0
        pts.append(pos.copy())
        seen[i, j] += 1
        if seen[i, j] > 6:
            break  # going round in circles
    pts = np.asarray(pts)
    if gap > 0:  # ended inside a gap it could not cross: back to where the map ended
        pts = pts[: max(len(pts) - int(gap), 1)]
    # the ray sees RAY px ahead, so the walk stops about (1 - STOP) x RAY short of the band's end: walk it out
    return pts


def end_extension(P: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """The streamline carried straight on to the end of the band (the tracer stops where the ray ahead thins)."""
    if len(pts) < 3:
        return pts
    d = pts[-1] - pts[max(0, len(pts) - 6)]
    n = np.hypot(*d)
    if n < 1e-6:
        return pts
    d /= n
    out = [pts[-1]]
    h, w = P.shape
    for _ in range(int(RAY) + 2):
        q = out[-1] + d
        j, i = int(round(q[0] - 0.5)), int(round(q[1] - 0.5))
        if not (0 <= i < h and 0 <= j < w) or P[i, j] < 0.5:
            break
        out.append(q)
    return np.vstack([pts, np.asarray(out[1:]).reshape(-1, 2)])


def main(movie: str, min_len: float = 40.0):
    from sparsetrack import stack
    cache, _, labels = MOVIES[movie]
    lab = json.loads((REPO / labels).read_text())
    pbins, _ = stack.load(REPO / cache / PROB)
    rows = []
    for gid, gl in lab["grains"].items():
        if gl.get("excluded"):
            continue
        for b, t in (lab["labels"][gid].get("traces") or {}).items():
            if t["state"] != "full" or t["length_px"] < min_len:
                continue
            b = int(b)
            H = np.asarray(t["path_xy_ref"], float)
            h = float(t["length_px"])
            lo = np.floor(H.min(axis=0) - 80).astype(int)
            hi = np.ceil(H.max(axis=0) + 80).astype(int)
            full = np.asarray(pbins[b])
            x0, y0 = max(lo[0], 0), max(lo[1], 0)
            x1, y1 = min(hi[0], full.shape[1]), min(hi[1], full.shape[0])
            P = full[y0:y1, x0:x1].astype(np.float32) / 250.0
            s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(H, axis=0).T))])
            a = np.array([np.interp(8.0, s, H[:, 0]), np.interp(8.0, s, H[:, 1])])  # 8 px along the trace
            st = np.array([np.interp(3.0, s, H[:, 0]), np.interp(3.0, s, H[:, 1])])
            heading = math.atan2(a[1] - st[1], a[0] - st[0])
            pts = end_extension(P, trace(P, st - [x0, y0], heading))
            L = 3.0 + float(np.sum(np.hypot(*np.diff(pts, axis=0).T)))
            end = pts[-1] + [x0, y0]
            rows.append(dict(gid=gid, bin=b, h=h, L=L, tip=float(np.hypot(*(end - H[-1]))), contact=bool(t.get("contact"))))
    for name, sel in (("40-200 px", lambda r: r["h"] < 200), (">= 200 px", lambda r: r["h"] >= 200), ("all", lambda r: True)):
        s = [r for r in rows if sel(r)]
        if s:
            print(f"{movie} {name:>10}: n {len(s):2d} | streamline end within max(5 px, 10%) of the apex: "
                  f"{sum(r['tip'] <= max(5, 0.1 * r['h']) for r in s):2d} | length within max(2 px, 10%): "
                  f"{sum(abs(r['L'] - r['h']) <= max(2, 0.1 * r['h']) for r in s):2d} | stopped short (< 80% of the tube): "
                  f"{sum(r['L'] < 0.8 * r['h'] for r in s):2d}, ran on (> 120%): {sum(r['L'] > 1.2 * r['h'] for r in s):2d}")
    return rows


if __name__ == "__main__":
    rows = main(sys.argv[1], *(float(a) for a in sys.argv[2:3]))
    for r in sorted(rows, key=lambda r: (r["gid"], r["bin"])):
        ok = r["tip"] <= max(5, 0.1 * r["h"])
        print(f"   {r['gid']} b{r['bin']:>3} you {r['h']:6.1f} | streamline {r['L']:6.1f} end {r['tip']:6.1f} px from your apex "
              f"{'ok' if ok else ''}{' (touching)' if r['contact'] else ''}")
