"""Shared pieces of the exit-point study: movies, the labelled exit points, grain positions, heat-map decoding.

The exit point of a trace is its first clicked point (``path_xy_ref[0]``): where the annotator saw the tube leave its
grain. Everything is in reference (registered) coordinates. A crop of half H centred on (cx, cy) has pixel j's centre at
cx - H + j + 0.5 (``Renderer.crop``); its ``origin`` is the reference coordinate of pixel 0's centre, so a reference
point p sits at crop coordinate p - origin.

Where a grain is at a bin: its census place plus the labelling tool's own per-bin following (``Bench.follow``, saved by
offsets.py; label-free but for the annotator's "the grain is here" answers). NOT the trace's ``view_offset``: the two
agree on the wild type and most of movie 1, but movie 2 and parts of ld and movie 1 were traced in a view that did not
follow the grain (view offset 0 while the grain moved up to 35 px). Where they differ by more than 0.5 px (ld 9 traces,
m2 24, m1 14) the exit's distance from the following's centre is far nearer the grain's radius (median |rad - r| 1.8 /
1.4 / 1.1 px against 6.7 / 3.5 / 3.4 px from census + view offset), so the following is where the grain is.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from prototypes.tip_detector.common import F_BG, K_BG, MARGIN, MOVIES, REPO, load_net, medbg  # noqa: F401
from prototypes.tip_detector.common import OUT as TIP_OUT  # noqa: F401
from prototypes.tip_detector.common3 import CHANNELS3, LAGS, Movie3  # noqa: F401
from sparsetrack import stack
from sparsetrack.render import Renderer

OUT = REPO / "runs/research/exit_point"
NAMES = ("ld", "m2", "m1", "wt")
INSIDE = 0.6      # a trace that starts within this share of r from the grain's centre: a pore facing the camera
YOUNG = 15.0      # px: young tubes, where the 2 px tolerance decides
SEARCH = 10.0     # the exit is looked for within r + SEARCH px of the grain's centre
NET_HALF = 48     # the network sees 96 px round the grain...
HEAT_HALF = 40    # ...and its middle 80 px are kept
P_SCALE = 250.0   # stored heat maps are uint8 P x this


def fold_name(test: str) -> str:
    """The model that never saw movie ``test``: exit_<its three training movies>."""
    return "exit_" + "".join(m for m in NAMES if m != test)


class _Fast:
    """The version 3 inputs, the same numbers as ``Movie3.raw3`` but several times quicker for many bins of one grain:
    single-bin crops and three-bin means are remembered (``forget()`` drops them), and the local median is taken with a
    sliding window, which equals ``medbg`` wherever its 15-cell window lies inside the crop + margin (everywhere the
    margin is not: the margin is 8 cells, the window reaches 7). tests/test_exit_point.py holds the two equal."""

    def forget(self) -> None:
        self._crops, self._means = {}, {}

    def _crop1(self, k: int, cx: float, cy: float, half: int) -> np.ndarray:
        key = (k, cx, cy, half)
        if key not in self._crops:
            if len(self._crops) > 400:
                self._crops = {}
            self._crops[key] = self.R.crop(k, cx, cy, half)
        return self._crops[key]

    def _mean(self, b0: int, b1: int, cx: float, cy: float, half: int) -> np.ndarray:
        b0, b1 = max(b0, self.rs), min(b1, self.nb - 1)
        return np.mean([self._crop1(k, cx, cy, half) for k in range(b0, b1 + 1)], axis=0).astype(np.float32)

    def _filled(self, k: int, cx: float, cy: float, H: int) -> np.ndarray:
        """M(k) of Movie3 with its missing pixels filled, remembered."""
        k = int(min(max(k, self.rs + 1), self.nb - 2))
        key = (k, cx, cy, H)
        if key not in self._means:
            if len(self._means) > 200:
                self._means = {}
            v = self._mean(k - 1, k + 1, cx, cy, H)
            if not np.isfinite(v).all():
                v = np.nan_to_num(v, nan=float(np.nanmedian(v)) if np.isfinite(v).any() else 0.0)
            self._means[key] = v
        return self._means[key]

    def raw3(self, b: int, cx: float, cy: float, half: int, channels=CHANNELS3) -> np.ndarray:
        H = half + MARGIN
        Mb = self._filled(b, cx, cy, H)
        out = []
        for c in channels:
            v = Mb if c == "A" else Mb - self._filled(self.rs + 1 if c == "C" else b - LAGS[c], cx, cy, H)
            out.append((v - _medbg(v))[MARGIN:-MARGIN, MARGIN:-MARGIN])
        return np.stack(out).astype(np.float32)


def _medbg(img: np.ndarray) -> np.ndarray:
    """``tip_detector.common.medbg`` by a sliding window: equal to it away from the image's border (7 cells of 4 px)."""
    h, w = img.shape
    small = cv2.resize(img, (max(w // F_BG, 1), max(h // F_BG, 1)), interpolation=cv2.INTER_AREA)
    p = K_BG // 2
    if min(small.shape) <= K_BG:
        return medbg(img)
    win = np.lib.stride_tricks.sliding_window_view(small, (K_BG, K_BG))
    med = small.copy()
    med[p:-p, p:-p] = np.median(win.reshape(win.shape[0], win.shape[1], K_BG * K_BG), axis=2)
    return cv2.resize(med, (w, h), interpolation=cv2.INTER_LINEAR)


class CacheInputs(_Fast, Movie3):
    """The version 3 inputs of any cache (no labels): ``inputs3(b, cx, cy, half)`` as the tip detector's Movie3."""

    def __init__(self, cache_dir):
        self.bins, self.meta = stack.load(cache_dir)
        self.R = Renderer(self.bins, self.meta)
        self.rs, self.nb = int(self.meta.get("ref_start", 0)), int(self.meta["n_bins"])
        self.forget()


class Mov(_Fast, Movie3):
    """A labelled movie with the labelling tool's per-bin grain offsets (``follow``: grain -> (n_bins, 2))."""

    def __init__(self, name: str):
        super().__init__(name)
        f = OUT / f"offsets_{name}.npz"
        self.follow = dict(np.load(f)) if f.exists() else self.offsets
        self.forget()

    def census(self, gid: str) -> np.ndarray:
        g = self.grains[gid]
        return np.array([g["x"], g["y"]], float)

    def centre(self, gid: str, b: int) -> np.ndarray:
        """Where the grain is at bin b: census + the labelling tool's following."""
        f = self.follow.get(gid)
        off = np.zeros(2) if f is None else np.asarray(f[min(max(int(b), 0), len(f) - 1)], float)
        return self.census(gid) + off


def keypoints(mv: Mov) -> list[dict]:
    """One record per FULL or PARTIAL trace with a path: ``exit`` (first point), ``apex`` (last; the tube's apex only
    for a FULL trace), ``centre`` (the grain at that bin: census + the tool's following), radius and angle of the
    exit round it, and the flags the tables use: ``scored`` (as ``sparsetrack.evaluate.score`` counts lengths: a FULL
    trace, not touching, on an isolated grain), ``young``, ``inside`` (a pore facing the camera)."""
    out, fpb = [], int(mv.L["frames_per_bin"])
    for gid in sorted(mv.labels):
        g = mv.grains[gid]
        for b, t in mv.traces(gid, ("full", "partial")):
            p = np.asarray(t.get("path_xy_ref") or [], float).reshape(-1, 2)
            if len(p) < 2:
                continue
            c = mv.centre(gid, b)
            e = p[0] - c
            rad, L = float(np.hypot(*e)), float(t["length_px"])
            full = t["state"] == "full"
            out.append({"movie": mv.name, "gid": gid, "bin": b, "state": t["state"], "exit": p[0], "apex": p[-1],
                        "path": p, "centre": c, "r": float(g["r"]), "rad": rad,
                        "theta": math.atan2(e[1], e[0]), "L": L, "contact": bool(t.get("contact")),
                        "isolated": bool(g.get("isolated", True)), "inside": rad < INSIDE * g["r"],
                        "young": full and L < YOUNG, "full": full,
                        "scored": full and not t.get("contact") and bool(g.get("isolated", True)),
                        "frame": int(t.get("source_frame") or b * fpb + fpb // 2)})
    return out


# -------------------------------------------------------------------- heat maps
def origin(cx: float, cy: float, half: int) -> np.ndarray:
    """Reference coordinate of pixel 0's centre of a crop of half ``half`` centred on (cx, cy)."""
    return np.array([cx - half + 0.5, cy - half + 0.5])


def grain_frame(heat: np.ndarray, org, centre, S: int = 32) -> np.ndarray:
    """A heat crop (``org``: its origin) resampled into the grain's frame: (2S + 1)^2, the middle pixel on the grain's
    centre (reference ``centre``), bilinear; zero beyond the crop."""
    c = (float(centre[0] - org[0]), float(centre[1] - org[1]))
    h = np.pad(np.asarray(heat, np.float32), S + 2)  # getRectSubPix repeats the border: pad with zeros instead
    return cv2.getRectSubPix(h, (2 * S + 1, 2 * S + 1), (c[0] + S + 2, c[1] + S + 2))


def peak(heat: np.ndarray, cx: float, cy: float, radius: float, win: int = 3) -> tuple[float, float, float]:
    """The strongest pixel of ``heat`` within ``radius`` of (cx, cy) (array coordinates), refined to the centre of mass
    of the (2 win + 1)^2 pixels round it (the window re-centred on its centre of mass up to three times: a flat top
    is answered at its middle): (x, y, value at the strongest pixel). (cx, cy, 0) where the map is empty there."""
    h, w = heat.shape
    jj, ii = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    m = np.where(np.hypot(jj - cx, ii - cy) <= radius, heat, -1.0)
    i, j = divmod(int(np.argmax(m)), w)
    v = float(m[i, j])
    if v <= 0:
        return float(cx), float(cy), 0.0
    x, y = float(j), float(i)
    for _ in range(3):
        y0, y1, x0, x1 = max(i - win, 0), min(i + win + 1, h), max(j - win, 0), min(j + win + 1, w)
        sub = np.maximum(heat[y0:y1, x0:x1].astype(np.float64), 0.0)
        s = sub.sum()
        if s <= 0:
            break
        x, y = float((sub * jj[y0:y1, x0:x1]).sum() / s), float((sub * ii[y0:y1, x0:x1]).sum() / s)
        if (int(round(y)), int(round(x))) == (i, j):
            break
        i, j = int(round(y)), int(round(x))
    return x, y, v


def pooled_exit(heats, orgs, centres, r: float, S: int = 32, search: float = SEARCH):
    """Evidence pooled over bins in the grain's frame: the mean of the bins' heat maps, each moved onto its grain
    centre, and its peak within r + ``search`` of the centre. Returns (dx, dy, value, pooled map): the exit relative to
    the grain's centre, the pooled map's value there (the confidence)."""
    acc = np.zeros((2 * S + 1, 2 * S + 1), np.float64)
    for h, o, c in zip(heats, orgs, centres):
        acc += grain_frame(h, o, c, S)
    acc = (acc / max(len(heats), 1)).astype(np.float32)
    x, y, v = peak(acc, S, S, r + search)
    return x - S, y - S, v, acc


# -------------------------------------------------------------------- statistics
def boot_sum(d: np.ndarray, n: int = 4000, seed: int = 0) -> tuple[float, float]:
    """95% bootstrap interval of the sum of per-grain differences (grains resampled with replacement; the
    repository's pattern, prototypes/tube_net/table.py)."""
    d = np.asarray(d, float)
    if not len(d):
        return 0.0, 0.0
    idx = np.random.default_rng(seed).integers(0, len(d), (n, len(d)))
    lo, hi = np.percentile(d[idx].sum(axis=1), [2.5, 97.5])
    return float(lo), float(hi)
