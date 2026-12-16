"""Was the tube already out before the analysis first reads it? The crossing tracer, stepped backwards from the onset.

    python -m prototypes.population.look_back [READING] [key=value ...]

From the first time the reading is ``from_px`` long, backwards every ``step`` bins: is there a tube leaving the rim at
the same place (within ``turn`` degrees of where it left at the last look)? Up to ``miss`` looks in a row may see none.
The onset goes back to the first look that saw it if at least ``least`` looks before the old onset did and it was short
then (one of the first three looks ``young`` px or less): a tube seen growing out, not one that passes by."""
from __future__ import annotations

import json
import math
import sys

import numpy as np

from sparsetrack import crossing as X, stack, tiptraj
from sparsetrack.evaluate import interval_distance
from sparsetrack.report import turned_path

from prototypes.four_movies.bench import HELD_OUT, MOVIES, OUT, REPO

W = {"from_px": 8.0, "step": 2, "turn": 30.0, "miss": 3, "least": 3, "shortest": 5.0, "young": 25.0}


def back(res: dict, prob, rs: int, nb: int, pred: dict, w: dict) -> tuple[int | None, list]:
    """(the earlier first time, [(time, length)]) or (None, seen)."""
    px = np.asarray(res["length"]["px"], float)
    k = np.flatnonzero(px >= w["from_px"])
    on = np.flatnonzero(px > 0)
    if not len(k) or not len(on):
        return None, []
    t0, first = int(k[0]), int(on[0])
    drift = tiptraj.drift_per_bin(res, rs, nb + 1)
    c0 = np.array([res["x"], res["y"]], float)
    r = float(res.get("r") or 12.0)
    q = turned_path(res, t0, pred)
    if len(q) < 2:
        return None, []
    d = np.hypot(*(q - c0).T)
    out = q[np.argmin(np.abs(d - (r + 3)))] - c0
    a, seen, missed = math.atan2(out[1], out[0]), [], 0
    for t in range(t0, 0, -int(w["step"])):
        c = c0 + drift[t + rs]
        M = X.Map(prob[t + rs], c, 130)
        best = None
        for p0, h in X.starts(M, c, r):
            da = abs(math.remainder(h - a, 2 * math.pi))
            if da > math.radians(w["turn"]):
                continue
            p = X.trace(M, p0, h)
            n = 2.0 + float(np.hypot(*np.diff(p, axis=0).T).sum()) if len(p) > 1 else 0.0
            if n < w["shortest"]:
                continue
            if best is None or da < best[0]:
                best = (da, n, h)
        if best is None:
            missed += 1
            if missed > w["miss"]:
                break
            continue
        missed = 0
        a = best[2]
        seen.append((t, best[1]))
    early = [s for s in seen if s[0] < first]
    young = len(early) >= w["least"] and min(s[1] for s in early[-3:]) <= w["young"]
    return (early[-1][0] if young else None), seen


def main(name: str, w: dict) -> None:
    tot = np.zeros(4, int)
    for m, (cache, labels, *_) in MOVIES.items():
        P = json.loads((OUT / f"{m}_{name}" / "predictions.json").read_text())
        meta, lab = json.loads((REPO / cache / "meta.json").read_text()), json.loads((REPO / labels).read_text())["labels"]
        rs, nb, fpb = int(meta.get("ref_start", 0)), int(meta["n_bins"]), int(P["frames_per_bin"])
        prob, _ = stack.load(REPO / cache / f"prob_{HELD_OUT[m]['model'].split('/')[-1][:-3]}")
        n = np.zeros(4, int)
        for g in P["grains"]:
            if g["status"] != "emerged_within":
                continue
            t, seen = back(g, prob, rs, nb, P, w)
            on = lab.get(g["id"], {}).get("onset") or {}
            old = g["onset_frame"]
            new = old if t is None else (t + rs) * fpb + fpb // 2
            if on.get("verdict") == "emerged_within":
                a, b = (interval_distance(float(x), on.get("last_absent_frame"), on.get("first_visible_frame")) for x in (old, new))
                n += [1, abs(a) <= 600, abs(b) <= 600, t is not None]
                if t is not None:
                    absent = [int(k) for k, v in (lab[g["id"]].get("traces") or {}).items() if v["state"] == "no_tube" and t + rs <= int(k) < old // fpb]
                    print(f"  {m} {g['id']}: annotator b{on['first_visible_bin']}, onset b{old // fpb} ({a / fpb:+.0f}) -> b{t + rs} ({b / fpb:+.0f})"
                          f"{'  better' if abs(b) < abs(a) else '  WORSE' if abs(b) > abs(a) else ''}{'  annotator saw none at ' + str(absent) if absent else ''}"
                          f"  lengths seen {[round(s[1]) for s in seen if s[0] < old // fpb - rs][::-1][:12]}")
            elif t is not None:
                print(f"  {m} {g['id']}: annotator {on.get('verdict')}, onset b{old // fpb} -> b{t + rs}")
        print(f"{m}: {n[0]} onsets, hits {n[1]} -> {n[2]}, moved {n[3]}", flush=True)
        tot += n
    print(f"all: {tot[0]} onsets, hits {tot[1]} -> {tot[2]}, moved {tot[3]}")


if __name__ == "__main__":
    a = sys.argv[1:]
    main(next((x for x in a if "=" not in x), "v14"), {**W, **{k: float(v) for k, v in (x.split("=") for x in a if "=" in x)}})
