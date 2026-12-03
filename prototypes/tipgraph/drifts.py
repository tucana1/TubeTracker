"""Every labelled grain's followed drift (``analyze.followed_drift``), computed once per movie and kept
(runs/research/tipgraph/<movie>/followed.npz: grain id -> (n_bins, 2), held after a loss)."""
from __future__ import annotations

import json

import numpy as np

from sparsetrack import stack
from sparsetrack.analyze import Params, followed_drift, hold_nan
from sparsetrack.render import Renderer

from .nodes import MOVIES, OUT, REPO


def followed(movie: str, gids: list[str] | None = None) -> dict[str, np.ndarray]:
    cache, _, labels = MOVIES[movie]
    f = OUT / movie / "followed.npz"
    have = dict(np.load(f)) if f.exists() else {}
    lab = json.loads((REPO / labels).read_text())
    gids = gids or [g for g, v in lab["grains"].items() if not v.get("excluded")]
    todo = [g for g in gids if g not in have]
    if todo:
        bins, meta = stack.load(REPO / cache)
        rend = Renderer(bins, meta)
        rs, nb = int(meta.get("ref_start", 0)), int(meta["n_bins"])
        census = json.loads((REPO / cache / "grains.json").read_text())["grains"]
        for gid in todo:
            g = next(c for c in census if c["id"] == gid)
            fd = followed_drift(rend, meta, g, [o for o in census if o["id"] != gid], Params())
            d = np.zeros((nb, 2))
            d[rs:] = hold_nan(fd["drift"])
            have[gid] = d
        f.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(f, **have)
    return {g: have[g] for g in gids}
