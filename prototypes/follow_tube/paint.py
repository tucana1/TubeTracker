"""Long tubes painted into real frames: training items for the follower where the labelled movies have almost none.

    python -m prototypes.follow_tube.paint MOVIE [...] [--n 1200] [--look]      # runs/research/tip_detector/samplesP_<movie>

Why. With the wild type left out the follower is trained on 60 items of tubes of 200 px or more (a few tubes of two
movies), and long tubes in crowded fields are what it loses (7 of 19 right). Synthetic movies have the tubes but not
the field; here the field is real - a random crop of a labelled movie at a random bin, with its grains, tubes, light
and compression noise - and only some more tubes are drawn into it, at every time the network's inputs look at (now,
6, 12 and 24 bins ago, the first bins), so they grow, sway and stop in the differences as real ones do. Their lines
are known exactly; whatever was in the frame before is, as for the labelled items, not the tube asked for.

A painted tube: a smooth random path ending at a random place in the crop, 60-640 px long; growth 0.2-6 px a bin, one
in six standing still; the cross-section of real tubes (``synth.tube_profile``: a dark line, or a paler core between
dark walls), 0.8-2.2 times as wide, 0.5-2 times as strong; two in five out of focus; swaying by up to a few px
between the times; its end blurred as real ends are. One to six in a crop, so they cross each other as well."""
from __future__ import annotations

import sys
import time

import cv2
import numpy as np
from scipy.spatial import cKDTree
from scipy.special import erfc

from sparsetrack import tiptraj
from sparsetrack.synth import tube_profile

from prototypes.tip_detector.build import EXT
from prototypes.tip_detector.common import MARGIN, OUT as TD, medbg
from prototypes.tip_detector.common3 import CHANNELS3, LAGS, Q, Movie3, scale3

from .follow import NPT, OUT, S

HALF = EXT + MARGIN


def path(rng, end: np.ndarray, length: float) -> np.ndarray:
    """(n, 2) points 2 px apart from the tube's start to ``end``, its heading a slow random walk."""
    n = int(length / 2) + 1
    bend = cv2.GaussianBlur(rng.normal(0, 1, n + 60).reshape(1, -1), (0, 0), rng.uniform(8, 30)).ravel()[30:30 + n]
    bend *= np.exp(rng.uniform(np.log(0.001), np.log(0.02))) / (np.abs(bend).mean() + 1e-9)   # rad a px
    th = rng.uniform(0, 2 * np.pi) + np.cumsum(bend * 2)
    back = np.cumsum(np.stack([np.cos(th), np.sin(th)], 1) * 2, axis=0)
    return (end + np.vstack([[0, 0], back[:-1]]))[::-1]


class Tube:
    def __init__(self, rng, end: np.ndarray):
        self.L = float(np.exp(rng.uniform(np.log(60), np.log(640))))
        self.line = path(rng, end, self.L)
        self.L = 2.0 * (len(self.line) - 1)
        self.v = 0.0 if rng.random() < 1 / 6 else float(np.exp(rng.uniform(np.log(0.2), np.log(6.0))))
        self.bright, self.width = bool(rng.random() < 0.5), float(rng.uniform(0.8, 2.2))
        self.amp = float(np.exp(rng.uniform(np.log(0.5), np.log(2.0))))
        self.blur = float(rng.uniform(1.5, 4.5)) if rng.random() < 0.4 else 0.0
        self.sway = float(rng.uniform(0, 0.5))                                # px a square root of a bin
        self.hold = rng.uniform(30, 200)                                      # px from the start it sways fully
        self.dir = rng.uniform(0, 2 * np.pi, 8)

    def draw(self, img: np.ndarray, ago: float, k: int) -> None:
        """Add the tube as it was ``ago`` bins earlier (``k``: which of the times, for its sway then)."""
        L = self.L - self.v * ago
        if L <= 2:
            return
        s = 2.0 * np.arange(len(self.line))
        off = min(self.sway * np.sqrt(ago), 4.0) * np.array([np.cos(self.dir[k]), np.sin(self.dir[k])])
        line = self.line + off[None] * np.minimum(s / self.hold, 1.0)[:, None]
        reach = 6.0 * self.width + 2
        near = np.zeros(img.shape, np.uint8)
        upto = line[s <= L + 10]
        cv2.polylines(near, [np.round(upto).astype(np.int32)], False, 1, int(2 * reach) + 1)
        ys, xs = np.nonzero(near)
        if not len(ys):
            return
        fine = np.stack([np.interp(np.arange(0, s[-1], 0.5), s, line[:, a]) for a in (0, 1)], 1)
        d, i = cKDTree(fine).query(np.stack([xs, ys], 1).astype(float))
        at = i * 0.5
        add = np.zeros(img.shape, np.float32)
        add[ys, xs] = self.amp * tube_profile(d / self.width, self.bright) * 0.5 * erfc((at - L) / (np.sqrt(2) * 2.5))
        if self.blur:
            add = cv2.GaussianBlur(add, (0, 0), self.blur)
        img += add


def extraction(mv: Movie3, rng, look: bool = False):
    """(inputs int8 (5, S, S), [(line in crop coordinates, length)])."""
    b = int(rng.integers(mv.rs + 8, mv.nb - 2))
    cx = float(rng.integers(EXT + 4, mv.R.width - EXT - 4))
    cy = float(rng.integers(EXT + 4, mv.R.height - EXT - 4))
    tubes = [Tube(rng, rng.uniform(MARGIN + 10, MARGIN + S - 10, 2)) for _ in range(int(rng.integers(1, 7)))]
    fill = lambda v: np.nan_to_num(v, nan=float(np.nanmedian(v)) if np.isfinite(v).any() else 0.0)  # noqa: E731
    M = {}
    for k, ago in enumerate([0, *LAGS.values(), b - (mv.rs + 1)]):
        ago = min(ago, b - (mv.rs + 1))
        img = fill(mv.M(b - ago, cx, cy, HALF)).astype(np.float32).copy()
        for t in tubes:
            t.draw(img, ago, k)
        M[k] = img
    out = []
    for c in CHANNELS3:
        v = M[0] if c == "A" else M[0] - M[4 if c == "C" else 1 + list(LAGS).index(c)]
        out.append((v - medbg(v))[MARGIN:-MARGIN, MARGIN:-MARGIN])
    x = np.round(scale3(np.stack(out).astype(np.float32)) * Q).astype(np.int8)
    return x, [(t.line - MARGIN, t.L) for t in tubes], (M[0][MARGIN:-MARGIN, MARGIN:-MARGIN] if look else None)


def build(name: str, n: int) -> None:
    mv = Movie3(name)
    rng = np.random.default_rng([7, sum(map(ord, name))])
    X = np.lib.format.open_memmap(TD / f"samplesP_{name}.npy", mode="w+", dtype=np.int8, shape=(n, len(CHANNELS3), S, S))
    idx, pts, Ls, t0 = [], [], [], time.time()
    for i in range(n):
        X[i], tubes, _ = extraction(mv, rng)
        for line, L in tubes:
            r = tiptraj._resample(line, 2.0)[0][-NPT:]
            p = np.full((NPT, 2), np.nan, np.float32)
            p[:len(r)] = r
            idx.append(i), pts.append(p), Ls.append(L)
        if (i + 1) % 200 == 0:
            print(f"{name}: {i + 1}/{n} crops ({time.time() - t0:.0f} s)", flush=True)
    X.flush()
    k = len(idx)
    np.savez_compressed(OUT / f"itemsP_{name}.npz", src=np.zeros(k, np.int8), idx=np.array(idx, np.int32), pts=np.stack(pts),
                        L=np.array(Ls, np.float32), sigma=np.full(k, 2.0, np.float32))
    print(f"{name}: {k} painted tubes in {n} crops, {int((np.array(Ls) >= 200).sum())} of 200 px or more", flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    n = int(a.pop(a.index("--n") + 1)) if "--n" in a else 1200
    movies = [x for x in a if not x.startswith("--")]
    if "--look" in a:                                  # a sheet: the frame painted, the inputs A, D6, D24
        rng, rows = np.random.default_rng(3), []
        for m in movies:
            mv = Movie3(m)
            for _ in range(3):
                x, tubes, img = extraction(mv, rng, look=True)
                lo, hi = np.percentile(img, [0.5, 99.5])
                g = [np.clip((img - lo) / (hi - lo) * 255, 0, 255)] + [np.clip(x[c] * 1.0 + 128, 0, 255) for c in (0, 1, 3)]
                row = np.hstack([cv2.cvtColor(v.astype(np.uint8), cv2.COLOR_GRAY2BGR) for v in g])
                for line, _ in tubes:
                    cv2.circle(row, tuple(int(round(v)) for v in line[-1]), 5, (0, 200, 255), 1)
                rows.append(row)
        cv2.imwrite(str(OUT / "paint_look.png"), np.vstack(rows))
    else:
        for m in movies:
            build(m, n)
