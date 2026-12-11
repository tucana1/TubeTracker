"""Young tubes measured from a learned exit point (study: prototypes/exit_point/README.md).

A young tube's length is decided by where it starts. The tip-trajectory reader's tips are good (a median 1.5 px from
the annotator's apex) and its start, the census circle corrected by the grain's visible edge, is not. A keypoint
network (``models/exit_v1_all.pt``: the tip detector's inputs and network, trained on the first click of every human
trace of the four labelled movies) marks where a tube leaves its grain. A young reading is then the straight distance
from that exit to the reader's tip, plus a constant.

Each movie read with networks that never saw it (tube maps, tip detector, exit; prototypes/four_movies): lengths
movie 1 26 -> 34 of 50, movie 2 24 -> 33 of 54, wild type 40 -> 41 of 83, the sparse movie unchanged (its grains are
read by the change reader). Older tubes keep the reader's own length: no exit helps them, not even the annotator's.

The exit at one bin is read from the network's maps of the bins within ``WINDOW`` of it, averaged in the grain's own
frame (a grain turns and takes its exit with it: one exit per grain for the whole movie loses the gain).
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

MODEL = Path(__file__).parent / "models" / "exit_v1_all.pt"
YOUNG, FADE = 15.0, 20.0   # px: the learned exit decides up to YOUNG, the reader's own length from FADE on
C_TIP = 0.35               # px: the reader's tip sits this far short of the annotator's apex (0.25-0.44 in the folds)
CONF_MIN = 0.15            # below this pooled response the reader's own length is kept
WINDOW = 12                # bins either side whose maps are pooled
SEARCH = 10.0              # the exit is looked for within r + SEARCH px of the grain's centre
NET_HALF, HEAT_HALF = 48, 40   # the network sees 96 px round the grain; its middle 80 px are kept
MARGIN = 32                # extra px round a crop for the inputs' local median
CHUNK = 24                 # bins read on one crop centre (the grain where it is in their middle)
S = 32                     # half-size of the grain's frame the maps are pooled in

_NETS: dict[str, object] = {}


def young_lengths(L, tips, centre, exits, conf, c: float = C_TIP, conf_min: float = CONF_MIN, young: float = YOUNG,
                  fade: float = FADE) -> np.ndarray:
    """``L`` (n,) with its young readings measured from the exit: ``tips`` (n, 2) the reading's tips and ``centre``
    the grain's centre in one frame, ``exits`` (n, 2) the exit relative to the centre, ``conf`` (n,). NaN rows are
    left alone. Between ``young`` and ``fade`` px the two lengths are mixed, so the series has no step; a reading the
    reader itself has beyond ``fade`` is never shortened (a long tube whose tip has come back near its exit)."""
    L = np.asarray(L, float).copy()
    tips, exits, conf = np.asarray(tips, float), np.asarray(exits, float), np.asarray(conf, float)
    d = np.hypot(*(tips - (np.asarray(centre, float) + exits)).T) + c
    w = np.clip((fade - np.maximum(d, L)) / max(fade - young, 1e-9), 0.0, 1.0)
    ok = np.isfinite(d) & (L > 0) & (conf >= conf_min)
    L[ok] = w[ok] * d[ok] + (1.0 - w[ok]) * L[ok]
    return L


def load(path: str | Path = MODEL, device: str | None = None):
    """The exit network (a tip-detector checkpoint: the same inputs and network), kept once loaded."""
    from .tiptraj import load_detector
    key = f"{Path(path).resolve()}|{device}"
    if key not in _NETS:
        _NETS[key] = load_detector(path, device)
    return _NETS[key]


_POOL = None


def _pool():
    global _POOL
    if _POOL is None:
        from concurrent.futures import ThreadPoolExecutor
        _POOL = ThreadPoolExecutor(5, thread_name_prefix="medbg")
    return _POOL


class Inputs:
    """The tip detector's version 3 inputs on a crop of a cache (``tiptraj._inputs3`` on the whole frame; here as
    prototypes/tip_detector/common3.Movie3.raw3 computes them on crops, which the exit network was trained on):
    single-bin crops and three-bin means are remembered between calls for one crop centre."""

    def __init__(self, renderer, rs: int, nb: int):
        self.R, self.rs, self.nb = renderer, int(rs), int(nb)
        self._crops, self._means = {}, {}

    def forget(self) -> None:
        self._crops, self._means = {}, {}

    def _crop(self, k: int, cx: float, cy: float, half: int) -> np.ndarray:
        key = (k, cx, cy, half)
        if key not in self._crops:
            if len(self._crops) > 400:
                self._crops = {}
            self._crops[key] = self.R.crop(k, cx, cy, half)
        return self._crops[key]

    def _mean(self, k: int, cx: float, cy: float, half: int) -> np.ndarray:
        """The mean of bins k-1..k+1 (k clamped to [rs + 1, nb - 2]), missing pixels at its median."""
        k = int(min(max(k, self.rs + 1), self.nb - 2))
        key = (k, cx, cy, half)
        if key not in self._means:
            if len(self._means) > 200:
                self._means = {}
            v = np.mean([self._crop(j, cx, cy, half) for j in range(max(k - 1, self.rs), min(k + 1, self.nb - 1) + 1)],
                        axis=0).astype(np.float32)
            if not np.isfinite(v).all():
                v = np.nan_to_num(v, nan=float(np.nanmedian(v)) if np.isfinite(v).any() else 0.0)
            self._means[key] = v
        return self._means[key]

    def at(self, b: int, cx: float, cy: float, half: int, channels) -> np.ndarray:
        from .tiptraj import DET_CLIP3, DET_LAGS3, DET_SCALE3, _medbg
        H = half + MARGIN
        Mb = self._mean(b, cx, cy, H)
        vs = [Mb if c == "A" else Mb - self._mean(self.rs + 1 if c == "C" else b - DET_LAGS3[c], cx, cy, H) for c in channels]
        # the local medians are most of the cost (10-20 ms each) and run outside the interpreter's lock: in threads
        bgs = list(_pool().map(_medbg, vs)) if len(vs) > 1 else [_medbg(v) for v in vs]
        out = [(v - bg)[MARGIN:-MARGIN, MARGIN:-MARGIN] / DET_SCALE3[c] for c, v, bg in zip(channels, vs, bgs)]
        return np.clip(np.stack(out), -DET_CLIP3, DET_CLIP3).astype(np.float32)


def _forward(net, x: np.ndarray, batch: int = 32) -> np.ndarray:
    import torch
    dev = next(net.parameters()).device
    out = []
    with torch.no_grad():
        for i in range(0, len(x), batch):
            xb = torch.from_numpy(np.ascontiguousarray(x[i:i + batch])).to(dev)
            out.append(torch.sigmoid(net(xb)[:, 0]).cpu().numpy())
    return np.concatenate(out)


def _grain_frame(heat: np.ndarray, org, centre) -> np.ndarray:
    """A heat crop (``org``: the reference coordinate of its pixel 0's centre) resampled so that its middle pixel is
    on the grain's centre: (2S + 1)^2, bilinear, zero beyond the crop."""
    h = np.pad(np.asarray(heat, np.float32), S + 2)
    return cv2.getRectSubPix(h, (2 * S + 1, 2 * S + 1), (float(centre[0] - org[0]) + S + 2, float(centre[1] - org[1]) + S + 2))


def peak(heat: np.ndarray, cx: float, cy: float, radius: float, win: int = 3) -> tuple[float, float, float]:
    """The strongest pixel of ``heat`` within ``radius`` of (cx, cy), refined to the centre of mass of the
    (2 win + 1)^2 pixels round it (re-centred up to three times): (x, y, the strongest pixel's value);
    (cx, cy, 0) where the map is empty there."""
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


def track(renderer, meta: dict, grain, drift: np.ndarray, bins, window: int = WINDOW, model=MODEL) -> dict:
    """The exit at every bin of ``bins``, pooled over the bins of ``bins`` within ``window`` of it: {"bins": [...],
    "exit": (n, 2) relative to the grain's centre at that bin, "confidence": (n,)}. ``grain``: (x, y, r) of the
    census; ``drift``: (n_bins, 2) the grain's offset from there; ``model``: a checkpoint or a loaded network."""
    net = load(model) if isinstance(model, (str, Path)) else model
    rs, nb = int(meta.get("ref_start", 0)), int(meta["n_bins"])
    x, y, r = (float(v) for v in grain)
    drift = np.asarray(drift, float)
    bins = [int(b) for b in bins if rs + 1 <= int(b) <= nb - 2]
    if not bins:
        return {"bins": [], "exit": np.zeros((0, 2)), "confidence": np.zeros(0)}
    src = Inputs(renderer, rs, nb)
    cut = NET_HALF - HEAT_HALF
    G = np.zeros((len(bins), 2 * S + 1, 2 * S + 1), np.float32)
    for i in range(0, len(bins), CHUNK):
        part = bins[i:i + CHUNK]
        mid = part[len(part) // 2]
        cx, cy = float(round(x + drift[mid][0])), float(round(y + drift[mid][1]))
        heat = _forward(net, np.stack([src.at(b, cx, cy, NET_HALF, net.channels) for b in part]))
        heat = heat[:, cut:cut + 2 * HEAT_HALF, cut:cut + 2 * HEAT_HALF]
        org = (cx - HEAT_HALF + 0.5, cy - HEAT_HALF + 0.5)
        for n, b in enumerate(part):
            # (the maps are kept as the study stored them: P x 250 in 8 bits)
            G[i + n] = _grain_frame(np.round(np.clip(heat[n], 0, 1) * 250.0) / 250.0, org, (x + drift[b][0], y + drift[b][1]))
        src.forget()
    ba = np.asarray(bins)
    out = np.zeros((len(bins), 3))
    for n, b in enumerate(bins):
        px, py, v = peak(G[np.abs(ba - b) <= window].mean(0), S, S, r + SEARCH)
        out[n] = (px - S, py - S, v)
    return {"bins": bins, "exit": out[:, :2], "confidence": out[:, 2]}


def remeasure(L: np.ndarray, tips: list, bins: list[int], renderer, meta: dict, grain, drift: np.ndarray,
              model=MODEL, window: int = WINDOW, **kw) -> tuple[np.ndarray, int]:
    """A reading's lengths ``L`` (one per bin of ``bins``; ``tips`` its tips in the grain's frame, None where it has
    none) with the young ones measured from the learned exit; and how many changed."""
    L = np.asarray(L, float)
    fade = float(kw.get("fade", FADE))
    young = [i for i in range(len(L)) if 0 < L[i] <= fade and tips[i] is not None]
    if not young:
        return L.copy(), 0
    lo, hi = bins[young[0]] - window, bins[young[-1]] + window
    tr = track(renderer, meta, grain, drift, range(lo, hi + 1), window, model)
    at = {b: n for n, b in enumerate(tr["bins"])}
    ex, cf, tp = np.full((len(L), 2), np.nan), np.zeros(len(L)), np.full((len(L), 2), np.nan)
    for i in young:
        n = at.get(int(bins[i]))
        if n is not None:
            ex[i], cf[i], tp[i] = tr["exit"][n], tr["confidence"][n], tips[i]
    out = young_lengths(L, tp, (float(grain[0]), float(grain[1])), ex, cf, **kw)
    return out, int(np.sum(np.abs(out - L) > 0.05))
