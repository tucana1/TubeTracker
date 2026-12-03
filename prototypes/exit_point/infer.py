"""The exit-point network applied to one grain: heat maps per bin, pooled over bins in the grain's frame.

For integration (nothing here touches the tracker):

    from prototypes.exit_point.infer import predict_exit
    out = predict_exit("runs/sparsetrack/<movie>", grain=(x, y, r), offsets=drift, bins=range(onset_bin, n_bins))
    out["exit"]        # (dx, dy): the exit relative to the grain's centre, i.e. at bin b the exit is at
                       # (x, y) + offsets[b] + out["exit"] in reference coordinates
    out["confidence"]  # the pooled heat map's value at the exit (0..1; ~0 on a grain without a tube)

``offsets``: (n_bins, 2) the grain's offset from its census place at every bin (the tracker's drift,
``tiptraj.drift_per_bin``); ``bins``: the bins to pool, after the reading's onset. A grain may turn and take the exit
with it (README.md), so where the length at one bin is wanted use ``exit_track``: every bin's exit from the bins within
+/- ``window`` of it (``window=0``: that bin alone). ``per_bin`` gives each bin's own peak (dx, dy, value) for anything
else (an onset signal).

The network (models/exit_all.pt, trained on the four labelled movies; README.md) reads the tip detector's version 3
inputs (prototypes/tip_detector/common3.py) on a 96 px crop round the grain and marks where the tube leaves it.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from prototypes.tip_detector.common3 import CHANNELS3

from .common import HEAT_HALF, NET_HALF, P_SCALE, SEARCH, CacheInputs, grain_frame, load_net, origin, peak, pooled_exit

MODEL = Path(__file__).parent / "models" / "exit_all.pt"
CHUNK = 24   # bins read on one crop centre (the grain where it is in their middle): they share their single-bin crops


def _forward(net, x: np.ndarray, batch: int = 32) -> np.ndarray:
    """(n, H, W) sigmoid of the exit head for inputs (n, 5, H, W) (H, W multiples of 8)."""
    import torch
    ci = [CHANNELS3.index(c) for c in net.channels]
    dev = next(net.parameters()).device
    out = []
    with torch.no_grad():
        for i in range(0, len(x), batch):
            xb = torch.from_numpy(np.ascontiguousarray(x[i:i + batch][:, ci])).to(dev)
            out.append(torch.sigmoid(net(xb)[:, 0]).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0,) + x.shape[-2:], np.float32)


def grain_heat(src, nets: dict, xy, offsets: np.ndarray, bins) -> tuple[dict, np.ndarray]:
    """Heat maps of one grain at ``bins`` for every network of ``nets``: ({name: uint8 (n, 80, 80), P x 250},
    (n, 2) the crops' centres). ``src``: a CacheInputs (or Mov); ``xy``: the grain's census place; ``offsets``:
    (n_bins, 2). Crop n is centred on ``centres[n]`` (reference, whole pixels), half HEAT_HALF."""
    bins = [int(b) for b in bins]
    heats = {k: np.zeros((len(bins), 2 * HEAT_HALF, 2 * HEAT_HALF), np.uint8) for k in nets}
    centres = np.zeros((len(bins), 2))
    cut = NET_HALF - HEAT_HALF
    src.forget()
    for i in range(0, len(bins), CHUNK):
        part = bins[i:i + CHUNK]
        mid = part[len(part) // 2]
        cx, cy = (float(round(xy[k] + offsets[mid][k])) for k in (0, 1))
        x = np.stack([src.inputs3(b, cx, cy, NET_HALF) for b in part])
        centres[i:i + len(part)] = (cx, cy)
        for k, net in nets.items():
            y = _forward(net, x)[:, cut:cut + 2 * HEAT_HALF, cut:cut + 2 * HEAT_HALF]
            heats[k][i:i + len(part)] = np.round(np.clip(y, 0, 1) * P_SCALE).astype(np.uint8)
    src.forget()
    return heats, centres


def per_bin_exit(heat: np.ndarray, centre, grain_xy, r: float, search: float = SEARCH) -> tuple[float, float, float]:
    """One bin's own answer: the heat crop's peak within r + ``search`` of the grain (``grain_xy``: where it is at that
    bin, reference): (dx, dy) relative to the grain's centre, and the value (0..1)."""
    g = np.asarray(grain_xy, float) - origin(centre[0], centre[1], HEAT_HALF)
    x, y, v = peak(np.asarray(heat, np.float32) / P_SCALE, g[0], g[1], r + search)
    return x - g[0], y - g[1], v


def window_exit(heats: np.ndarray, centres: np.ndarray, grain_xy: np.ndarray, r: float, search: float = SEARCH):
    """Several bins pooled in the grain's frame (``pooled_exit``): heats (n, 80, 80) uint8, their crop centres, the
    grain's place at each bin (n, 2). Returns (dx, dy, value)."""
    orgs = [origin(c[0], c[1], HEAT_HALF) for c in centres]
    dx, dy, v, _ = pooled_exit([np.asarray(h, np.float32) / P_SCALE for h in heats], orgs, grain_xy, r, search=search)
    return dx, dy, v


def exit_track(cache_dir, grain, offsets, bins, window: int = 12, model=MODEL, device: str | None = None) -> dict:
    """The exit at every bin of ``bins``, each pooled over the bins of ``bins`` within +/- ``window`` of it (the
    setting the study judged: README.md): {"bins": [...], "exit": (n, 2) relative to the grain's centre at that bin,
    "confidence": (n,)}. One pass over the grain; use this where lengths at many bins are wanted."""
    net = load_net(model, device) if isinstance(model, (str, Path)) else model
    src = cache_dir if isinstance(cache_dir, CacheInputs) else CacheInputs(cache_dir)
    x, y, r = (float(v) for v in grain)
    offsets = np.asarray(offsets, float)
    bins = [int(b) for b in bins if src.rs + 1 <= int(b) <= src.nb - 2]
    if not bins:
        return {"bins": [], "exit": np.zeros((0, 2)), "confidence": np.zeros(0)}
    heats, centres = grain_heat(src, {"m": net}, (x, y), offsets, bins)
    S = 32
    G = np.stack([grain_frame(h.astype(np.float32) / P_SCALE, origin(c[0], c[1], HEAT_HALF),
                              (x + offsets[b][0], y + offsets[b][1]), S) for h, c, b in zip(heats["m"], centres, bins)])
    ba = np.asarray(bins)
    out = np.zeros((len(bins), 3))
    for n, b in enumerate(bins):
        px, py, v = peak(G[np.abs(ba - b) <= window].mean(0), S, S, r + SEARCH)
        out[n] = (px - S, py - S, v)
    return {"bins": bins, "exit": out[:, :2], "confidence": out[:, 2]}


def predict_exit(cache_dir, grain, offsets, bins, model=MODEL, device: str | None = None) -> dict:
    """The exit of one grain's tube, pooled over ``bins`` (module docstring). ``grain``: (x, y, r) of the census;
    ``offsets``: (n_bins, 2); ``model``: a checkpoint path or a loaded network."""
    net = load_net(model, device) if isinstance(model, (str, Path)) else model
    src = cache_dir if isinstance(cache_dir, CacheInputs) else CacheInputs(cache_dir)
    x, y, r = (float(v) for v in grain)
    offsets = np.asarray(offsets, float)
    bins = [int(b) for b in bins if src.rs + 1 <= int(b) <= src.nb - 2]
    if not bins:
        return {"exit": (0.0, 0.0), "confidence": 0.0, "bins": [], "per_bin": []}
    heats, centres = grain_heat(src, {"m": net}, (x, y), offsets, bins)
    where = np.array([[x + offsets[b][0], y + offsets[b][1]] for b in bins])
    dx, dy, v = window_exit(heats["m"], centres, where, r)
    per_bin = [per_bin_exit(h, c, g, r) for h, c, g in zip(heats["m"], centres, where)]
    return {"exit": (float(dx), float(dy)), "confidence": float(v), "bins": bins, "per_bin": per_bin}
