"""A tube traced forward from its exit in ONE bin's tube map, keeping several routes (a beam of streamlines).

``ray_evidence``: for each of ``K`` directions, the tube map's mean along the ray ``RAY`` px ahead of each pixel (the
band continuing that way). A route walks 1 px at a time to the direction near its heading with the most ahead
(``TURN`` per radian against turning: straight on wins at a crossing, the band's own curve is followed), pulled to the
band's middle. Where a second direction also has a band ahead (a fork or a crossing leaving at an angle) the route is
copied onto it. Where nothing lies ahead a route (1) goes straight on across a gap of up to ``GAP`` px, or up to
``GRAIN_GAP`` px while it is over a grain (the map does not mark tubes over grains; grains = dark blobs too wide for a
tube, ``grain_mask``), and (2) looks for a band leaving sideways within ``KINK_R`` px (a kink the map breaks at);
otherwise it ends: an end of a route is a candidate for the tube's apex. ``trace`` returns the routes, each with its
polyline, its gaps and how often it left the straight way; routes that end within ``MERGE`` px of each other are one.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

K, RAY = 48, 14.0
FAN, TURN, MAX_TURN, STOP = 40.0, 0.35, 12.0, 0.45
BRANCH_MIN, BRANCH_SEP, BRANCH_FAN = 0.62, 28.0, 75.0   # a second band ahead: this much, this far from the first
GAP, GRAIN_GAP, START_GAP = 12.0, 40.0, 28.0
KINK_R, KINK_MIN = 7.0, 0.6
BEAM, MERGE, MAX_LEN = 10, 6.0, 1200.0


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
        out[i] = cv2.filter2D(P, -1, ker / ker.sum(), borderType=cv2.BORDER_CONSTANT)
    return out, th


def grain_mask(img: np.ndarray, r_open: int = 5) -> np.ndarray:
    """Dark blobs too wide for a tube (grains, clumps): darker than the local background by a margin, opened with a
    disc of ``r_open`` px (a tube's walls are 1-2 px lines either side of a clear middle and do not survive)."""
    img = img.astype(np.float32)
    bg = cv2.medianBlur(np.clip(cv2.resize(img, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA), 0, 255).astype(np.uint8), 31)
    bg = cv2.resize(bg, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    dark = (img < bg - 0.18 * np.maximum(bg, 1.0)).astype(np.uint8)
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_open + 1, 2 * r_open + 1))
    opened = cv2.morphologyEx(dark, cv2.MORPH_OPEN, ker)
    return cv2.dilate(opened, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0


class _Route:
    __slots__ = ("pts", "heading", "arc", "gap", "gaps", "gap_px", "forks", "kinks", "over", "done", "last_fork")

    def __init__(self, pos, heading):
        self.pts, self.heading = [np.array(pos, float)], float(heading)
        self.arc = self.gap = self.gap_px = 0.0
        self.gaps = self.forks = self.kinks = 0
        self.over = 0.0          # px walked over grains
        self.done = False
        self.last_fork = -1e9

    def copy(self):
        r = _Route(self.pts[-1], self.heading)
        r.pts = list(self.pts)
        for k in ("arc", "gap", "gaps", "gap_px", "forks", "kinks", "over", "last_fork"):
            setattr(r, k, getattr(self, k))
        return r


def trace(P: np.ndarray, start, heading: float, grains: np.ndarray | None = None, ev=None, beam: int = BEAM,
          max_len: float = MAX_LEN) -> list[dict]:
    """Routes from ``start`` (x, y; pixel centres at +0.5) heading ``heading`` (radians) on the map ``P`` (0..1).
    ``grains``: a mask of grains (``grain_mask``) for crossing them. Each route: {"pts": (n, 2), "arc", "gaps",
    "gap_px", "forks" (times it left the straightest way), "kinks", "over" (px over grains)}; straightest first."""
    R, th = ev if ev is not None else ray_evidence(P)
    k = len(th)
    step_a = 2 * math.pi / k
    h, w = P.shape
    Pb = cv2.GaussianBlur(P, (0, 0), 2.5)
    gy, gx = np.gradient(Pb)
    fan, bfan = int(round(FAN / math.degrees(step_a))), int(round(BRANCH_FAN / math.degrees(step_a)))
    visits = np.zeros(P.shape, np.uint8)
    live, out = [_Route(start, heading)], []

    def inside(p):
        j, i = int(round(p[0] - 0.5)), int(round(p[1] - 0.5))
        return (i, j) if (2 <= i < h - 2 and 2 <= j < w - 2) else None

    while live:
        r = live.pop(0)
        while not r.done and r.arc < max_len:
            ij = inside(r.pts[-1])
            if ij is None:
                break
            i, j = ij
            kc = int(round(r.heading / step_a)) % k
            idx = [(kc + d) % k for d in range(-bfan, bfan + 1)]
            dth = np.array([d * step_a for d in range(-bfan, bfan + 1)]) + math.remainder(kc * step_a - r.heading, 2 * math.pi)
            ev_ = R[idx, i, j]
            near = np.abs(dth) <= math.radians(FAN) + 1e-6
            val = np.where(near, ev_ - TURN * np.abs(dth), -1e9)
            b = int(np.argmax(val))
            if ev_[b] >= STOP:
                # a second band ahead, well apart from the chosen one: another route takes it
                if r.arc - r.last_fork > 12.0 and len(live) + len(out) < 3 * beam:
                    apart = np.abs(dth - dth[b]) >= math.radians(BRANCH_SEP)
                    loc = (ev_ >= np.roll(ev_, 1)) & (ev_ >= np.roll(ev_, -1)) & (ev_ >= BRANCH_MIN) & apart
                    loc[0] = loc[-1] = False
                    if loc.any():
                        c = int(np.flatnonzero(loc)[np.argmax(ev_[loc])])
                        alt = r.copy()
                        alt.heading = r.heading + float(dth[c])
                        alt.forks += 1
                        alt.last_fork = r.last_fork = r.arc
                        live.append(alt)
                r.heading += float(np.clip(dth[b], -math.radians(MAX_TURN), math.radians(MAX_TURN)))
                if r.gap > 0:
                    r.gaps += 1
                    r.gap_px += r.gap
                    r.gap = 0.0
            else:
                on_grain = grains is not None and bool(grains[i, j])
                limit = GRAIN_GAP if (on_grain or r.over > 0 and r.gap > 0) else (START_GAP if r.arc - r.gap < 4.0 else GAP)
                if r.gap == 0.0 and r.arc > 6.0 and r.kinks < 2:
                    # a band leaving sideways close by (a kink the map breaks at): another route takes it
                    yy, xx = np.mgrid[max(i - int(KINK_R), 2):min(i + int(KINK_R) + 1, h - 2), max(j - int(KINK_R), 2):min(j + int(KINK_R) + 1, w - 2)]
                    sub = R[:, yy, xx]
                    ang_ok = np.abs(np.array([math.remainder(t - r.heading, 2 * math.pi) for t in th])) <= math.radians(150)
                    sub = np.where(ang_ok[:, None, None], sub, 0.0)
                    kk, a_, b_ = np.unravel_index(int(np.argmax(sub)), sub.shape)
                    if sub[kk, a_, b_] >= KINK_MIN and P[yy[a_, b_], xx[a_, b_]] >= 0.5:
                        alt = r.copy()
                        alt.pts.append(np.array([xx[a_, b_] + 0.5, yy[a_, b_] + 0.5]))
                        alt.arc += float(np.hypot(*(alt.pts[-1] - alt.pts[-2])))
                        alt.heading = float(th[kk])
                        alt.kinks += 1
                        live.append(alt)
                if r.gap >= limit:
                    r.done = True
                    break
                r.gap += 1.0
                if on_grain:
                    r.over += 1.0
            pos = r.pts[-1] + np.array([math.cos(r.heading), math.sin(r.heading)])
            ij2 = inside(pos)
            if ij2 is None:
                r.pts.append(pos)
                r.arc += 1.0
                break
            if r.gap == 0.0:
                n = np.array([-math.sin(r.heading), math.cos(r.heading)])
                pos = pos + n * float(np.clip(4.0 * (gx[ij2] * n[0] + gy[ij2] * n[1]), -0.5, 0.5))
            r.pts.append(pos)
            r.arc += 1.0
            if r.gap == 0.0:
                visits[ij2] += 1
                if visits[ij2] > 3 * beam:
                    r.done = True
        pts = np.asarray(r.pts)
        if r.gap > 0:  # ended in a gap it did not cross: back to where the map ended
            cut = int(round(r.gap))
            pts = pts[: max(len(pts) - cut, 1)]
            r.arc -= min(r.gap, r.arc)
        pts = _to_band_end(P, pts)
        arc = float(np.sum(np.hypot(*np.diff(pts, axis=0).T))) if len(pts) > 1 else 0.0
        out.append({"pts": pts, "arc": arc, "gaps": r.gaps, "gap_px": r.gap_px, "forks": r.forks, "kinks": r.kinks,
                    "over": r.over})
        if len(out) >= 3 * beam:
            break
    # routes ending at the same place are one (the straighter, less broken one kept)
    out.sort(key=lambda q: (q["forks"] + q["kinks"], q["gap_px"], -q["arc"]))
    kept: list[dict] = []
    for q in out:
        if q["arc"] >= 3.0 and all(np.hypot(*(q["pts"][-1] - o["pts"][-1])) > MERGE for o in kept):
            kept.append(q)
    return kept[:beam]


def _to_band_end(P: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """A route carried straight on to the end of the band (the walk stops where the ray ahead thins out)."""
    if len(pts) < 3:
        return pts
    d = pts[-1] - pts[max(0, len(pts) - 6)]
    n = float(np.hypot(*d))
    if n < 1e-6:
        return pts
    d = d / n
    ext = [pts[-1]]
    h, w = P.shape
    for _ in range(int(RAY) + 2):
        q = ext[-1] + d
        j, i = int(round(q[0] - 0.5)), int(round(q[1] - 0.5))
        if not (0 <= i < h and 0 <= j < w) or P[i, j] < 0.5:
            break
        ext.append(q)
    return np.vstack([pts, np.asarray(ext[1:]).reshape(-1, 2)]) if len(ext) > 1 else pts
