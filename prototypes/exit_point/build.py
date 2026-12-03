"""Training samples for the exit-point network: grain-centred extractions of the tip detector's version 3 inputs.

    python -m prototypes.exit_point.build ld m2 m1 wt

Per movie ``samples_<movie>.npy`` (int8 inputs, N x 5 x 128 x 128, 1/24 unit a step, memory-mapped in training) and
``samples_<movie>.npz`` (per sample: grain, bin, kind, where the grain's centre and the exit are in the extraction, the
traced body packed). An extraction is centred on the grain where it is at that bin (rounded to a pixel).

Kinds of sample:
- ``trace``: a FULL or PARTIAL trace at its own bin; the exit is its first clicked point, the body its path.
- ``near``: the same trace at bins b + k (k in NEAR): the exit moved with the grain by the labelling tool's per-bin
  offsets. Weak labels, so only where the grain moved at most MAX_MOVE px from bin b, the bin is after the human's first
  visible bin, and the grain has no trace of its own there. No body (the tube was shorter or longer).
- ``pre``: bins before the human onset bracket (last_absent_bin - k, k in PRE_BACK): the grain has NO exit yet.
- ``none``: a "no tube" trace, and NONE_BINS bins spread over the movie of a grain that never emerged: no exit.
UNSURE and BURST traces give nothing. Bins whose inputs do not exist (before ref_start + 7, after n_bins - 2) are left
out.
"""
from __future__ import annotations

import sys
import time

import numpy as np

from prototypes.tip_detector.build import seg_dist
from prototypes.tip_detector.common3 import CHANNELS3, Q

from .common import OUT, Mov

EXT = 64                                  # extraction half (128 px)
KINDS = ("trace", "near", "pre", "none")
NEAR = (-4, -2, 2, 4, 7)
MAX_MOVE = 1.5
PRE_BACK = (1, 2, 4, 6, 9, 12, 18, 24, 36, 48)
NONE_BINS = 10
COLS = ("grain", "bin", "kind", "k", "cx", "cy", "gx", "gy", "r", "ex", "ey", "L", "full", "contact")


def plan(mv: Mov) -> list[dict]:
    """Every sample of a movie: grain, bin, kind, the grain's centre and the exit (reference coordinates)."""
    out = []

    def add(gid, b, kind, centre, exit_=None, path=None, k=0, t=None):
        if mv.lo <= b <= mv.hi:
            out.append({"gid": gid, "bin": int(b), "kind": kind, "centre": np.asarray(centre, float), "exit": exit_,
                        "path": path, "k": k, "L": float((t or {}).get("length_px") or 0.0),
                        "full": bool(t and t["state"] == "full"), "contact": bool(t and t.get("contact"))})

    for gid in sorted(mv.labels):
        lab = mv.labels[gid]
        on = lab.get("onset") or {}
        traced = {b for b, _ in mv.traces(gid, ("full", "partial", "no_tube", "unsure", "burst"))}
        first = int(on["first_visible_bin"]) if on.get("verdict") == "emerged_within" else -1
        f = mv.follow.get(gid)
        for b, t in mv.traces(gid, ("full", "partial", "no_tube")):
            c = mv.centre(gid, b)
            if t["state"] == "no_tube":
                add(gid, b, "none", c)
                continue
            p = np.asarray(t.get("path_xy_ref") or [], float).reshape(-1, 2)
            if len(p) < 2:
                continue
            add(gid, b, "trace", c, p[0], p, 0, t)
            for k in NEAR:
                bk = b + k
                if f is None or not 0 <= bk < len(f) or bk in traced or bk <= first:
                    continue
                move = np.asarray(f[bk], float) - np.asarray(f[b], float)
                if np.hypot(*move) <= MAX_MOVE:
                    add(gid, bk, "near", c + move, p[0] + move, None, k, t)
        if on.get("verdict") == "emerged_within":
            for k in PRE_BACK:
                b = int(on["last_absent_bin"]) - k
                if b >= mv.lo and b not in traced:
                    add(gid, b, "pre", mv.centre(gid, b))
        elif on.get("verdict") == "no_emergence_by_end":
            for b in np.linspace(mv.lo, mv.hi, NONE_BINS).round().astype(int):
                if int(b) not in traced:
                    add(gid, int(b), "none", mv.centre(gid, int(b)))
    return out


def build(name: str, log=print) -> None:
    mv = Mov(name)
    gids = sorted(mv.labels)
    todo = sorted(plan(mv), key=lambda s: (s["gid"], s["bin"]))
    N, S = len(todo), 2 * EXT
    xpath = OUT / f"samples_{name}.npy"
    X = np.lib.format.open_memmap(xpath, mode="w+", dtype=np.int8, shape=(N, len(CHANNELS3), S, S))
    jj, ii = np.meshgrid(np.arange(S, dtype=np.float32), np.arange(S, dtype=np.float32))
    info, bodies = np.full((N, len(COLS)), np.nan, np.float32), []
    t0, last = time.time(), None
    for n, s in enumerate(todo):
        if s["gid"] != last:
            mv.forget()
            last = s["gid"]
        cx, cy = float(round(s["centre"][0])), float(round(s["centre"][1]))
        X[n] = np.round(mv.inputs3(s["bin"], cx, cy, EXT) * Q).astype(np.int8)
        o = np.array([cx - EXT + 0.5, cy - EXT + 0.5])
        g = s["centre"] - o
        e = (s["exit"] - o) if s["exit"] is not None else (np.nan, np.nan)
        body = np.zeros((S, S), bool)
        if s["path"] is not None:
            body = seg_dist(jj, ii, s["path"] - o) <= 2.5
        bodies.append(np.packbits(body, axis=-1))
        info[n] = (gids.index(s["gid"]), s["bin"], KINDS.index(s["kind"]), s["k"], cx, cy, g[0], g[1],
                   mv.grains[s["gid"]]["r"], e[0], e[1], s["L"], s["full"], s["contact"])
    X.flush()
    del X
    np.savez_compressed(OUT / f"samples_{name}.npz", info=info, body=np.stack(bodies), gids=np.array(gids),
                        cols=np.array(COLS), kinds=np.array(KINDS), channels=np.array(CHANNELS3))
    kinds = {k: int((info[:, 2] == i).sum()) for i, k in enumerate(KINDS)}
    log(f"{name}: {N} samples {kinds} on {len(set(info[:, 0]))} grains, young traces "
        f"{int(((info[:, 2] == 0) & (info[:, 11] < 15)).sum())}, {time.time() - t0:.0f} s -> {xpath.name} "
        f"({xpath.stat().st_size / 1e6:.0f} MB)", flush=True)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for m in sys.argv[1:] or ["ld", "m2", "m1", "wt"]:
        build(m)
