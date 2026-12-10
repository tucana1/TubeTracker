"""Why the tip reader misses a trace although a right candidate exists: the search forced through that candidate.

    python -m prototypes.four_movies.forced [MOVIE ...] [--min PX] [key=value ...]

Per full trace the reading gets wrong (kept candidates: retune.py) with a candidate at that bin (or within 2 bins)
whose tip is on the annotator's apex and whose length is right: the Viterbi run again with that bin's state forced
onto such a candidate ("the right answer"). Three outcomes:
  costlier    the settings permit the right answer and prefer another: by how much, and where the two readings part;
  forbidden   no chain reaches the candidate under the hard limits: which limit, lifted alone, opens the way
              (vmax: growth per bin; caps: the body-agreement limits of a step and of a re-acquisition; shrink);
  (no line)   no right candidate: the candidates' own miss (long_cands.py).
"""
from __future__ import annotations

import sys
from collections import Counter

import numpy as np

from sparsetrack import tiptraj
from sparsetrack.analyze import Params

from .bench import MOVIES
from .retune import load, reading, targets, tip_read

LIFT = {"vmax": {"vmax": 1e6}, "step caps": {"cap_tip": 1e6, "cap_share": 1e6}, "re-acquisition cap": {"cap_reacq": 1e6},
        "shrink": {"shrink": 1e6}, "germination length": {"l0_max": 1e6},
        "vmax + step caps": {"vmax": 1e6, "cap_tip": 1e6, "cap_share": 1e6},
        "vmax + re-acquisition cap": {"vmax": 1e6, "cap_reacq": 1e6},
        "all": {"vmax": 1e6, "cap_tip": 1e6, "cap_share": 1e6, "cap_reacq": 1e6, "shrink": 1e6, "l0_max": 1e6}}


class Forced(tiptraj._Forward):
    """The forward pass with some bins' states limited to given candidates (no 'not yet', no 'held' across them)."""

    def __init__(self, *a, force: dict[int, np.ndarray] | None = None, **kw):
        super().__init__(*a, **kw)
        self.force = force or {}

    def push(self, b, B, bins):
        super().push(b, B, bins)
        if b in self.force:
            allow = self.force[b]
            if self.prev is not None and self.prev[0] == b:
                self.prev = (b, np.where(allow, self.prev[1], np.inf), self.prev[2])
            self.cH, self.hold, self.cN = np.inf, None, np.inf

    def cost(self) -> float:
        return float(min(self.prev[1].min() if self.prev is not None else np.inf, self.cH, self.cN))


def run(C: dict, w: dict, force: dict | None = None):
    fw = Forced(C["rs"], C["nb"], w, C["det_scale"] if w.get("det_norm") else 1.0, force=force)
    for b in range(C["rs"], C["nb"]):
        fw.push(b, C["bins"].get(b, {"n": 0}), C["bins"])
    cost = fw.cost()
    if force and not np.isfinite(cost):
        return cost, None, None
    choice, L = fw.finish(C["bins"])
    return cost, choice, L


def right(C: dict, w: dict, i: int, h: float, apex) -> dict[int, np.ndarray]:
    """{bin: mask of the candidates whose tip is on the apex and whose length is right} over the bins within 2."""
    tol, ttol = max(2.0, 0.1 * h), max(5.0, 0.1 * h)
    out = {}
    for b in range(C["rs"] + i - 2, C["rs"] + i + 3):
        B = C["bins"].get(b)
        if B and B["n"]:
            ok = (np.hypot(*(B["tips"] - apex).T) <= ttol) & (np.abs(tiptraj.lengths(B["F"], w) + B["mid"] - h) <= tol)
            if ok.any():
                out[b] = ok
    return out


def main(movies: list[str], lmin: float, wset: dict) -> None:
    w = {**tiptraj.weights(Params()), **wset}
    count = Counter()
    for m in movies:
        ids = tip_read(m)
        Cs, T = load(m, ids), targets(m, ids)
        for gid in ids:
            C = Cs[gid]
            rd = reading(C, w)
            free = None
            for i, state, h, apex in T[gid]["traces"]:
                if state != "full" or apex is None or h < lmin:
                    continue
                tol = max(2.0, 0.1 * h)
                if abs(round(float(rd["L"][i]), 2) - h) <= tol:
                    count["read right"] += 1
                    continue
                good = right(C, w, i, h, apex)
                if not good:
                    count["no right candidate"] += 1
                    continue
                free = free or run(C, w)
                # the forced bin: the one nearest the trace's that has a right candidate
                b = min(good, key=lambda bb: abs(bb - (C["rs"] + i)))
                cost, choice, L = run(C, w, {b: good[b]})
                head = f"{m} {gid} b{C['rs'] + i}: annotator {h:.0f} px, read {rd['L'][i]:.0f}"
                if choice is not None:
                    part = np.flatnonzero((choice != free[1]) | (np.abs(L - free[2]) > 0.5))
                    part = part[part <= b - C["rs"]]
                    k0 = int(part[0]) if len(part) else b - C["rs"]
                    count["costlier"] += 1
                    print(f"{head} | costlier by {cost - free[0]:.1f} (the reading's total {free[0]:.0f}); the two part at "
                          f"b{C['rs'] + k0} (reading {free[2][k0]:.0f} px, right answer's {L[k0]:.0f} px)", flush=True)
                else:
                    opens = [name for name, d in LIFT.items() if run(C, {**w, **d}, {b: good[b]})[1] is not None]
                    count["forbidden: " + (opens[0] if opens else "not opened by any limit")] += 1
                    print(f"{head} | forbidden; opened by lifting: {', '.join(opens) or 'nothing'}", flush=True)
    print(" | ".join(f"{k} {v}" for k, v in sorted(count.items())), flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    lmin = float(a.pop(a.index("--min") + 1)) if "--min" in a else 0.0
    a = [x for x in a if x != "--min"]
    wset = {k: float(v) for k, v in (x.split("=", 1) for x in a if "=" in x)}
    main([x for x in a if x in MOVIES] or list(MOVIES), lmin, wset)
