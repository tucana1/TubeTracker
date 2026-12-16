"""Which onsets to check so that T50 is right soonest.

    python -m prototypes.population.t50_checks [READING]

An onset is drawn out: a knob on the rim that becomes a tube over 10-30 bins. How uncertain one is shows in the
reading itself: the time between the first reading and the tube being ``x`` px long. T50 moves only with grains whose
onset may lie on the other side of it. Orders compared by T50's error after k grains' onsets are as the annotator
said: the app's (least sure length first), the most drawn out first, nearest to T50 first, and nearest to T50 for how
drawn out they are (the distance from T50 as a share of the onset's own uncertainty; re-reckoned after every check)."""
from __future__ import annotations

import sys

import numpy as np

from sparsetrack.report import grain_confidence

from prototypes.four_movies.bench import MOVIES, OUT

from .error_bars import table as conf_table
from .onset_rule import at, table


def t50(o: np.ndarray) -> float:
    return float(np.sort(o)[int(np.ceil(0.5 * len(o))) - 1])


def main(name: str) -> None:
    import json
    KS = (0, 3, 5, 8, 10, 15)
    res, corr = {}, []
    for m in MOVIES:
        T = table(m, name)
        P = json.loads((OUT / f"{m}_{name}" / "predictions.json").read_text())
        c = {g["id"]: grain_confidence(g, P["frames_per_bin"]) for g in P["grains"]}
        on, hi = np.array([t["on"] for t in T]), np.array([t["hi"] for t in T])
        conf = np.array([1.0 if c[t["id"]] is None else c[t["id"]] for t in T])
        drawn = np.array([at(t, 10.0) - t["on"] for t in T])
        rank = lambda v: np.argsort(np.argsort(v))  # noqa: E731
        corr.append((m, np.corrcoef(rank(drawn), rank(np.abs(on - hi)))[0, 1], np.corrcoef(rank(-conf), rank(np.abs(on - hi)))[0, 1]))
        truth = t50(hi)
        for how in ("least sure", "most drawn out", "nearest T50", "nearest T50 for its spread", "random"):
            runs = 300 if how == "random" else 1
            E = np.zeros((runs, len(KS)))
            for r in range(runs):
                rng = np.random.default_rng(r)
                o, left = on.copy(), list(range(len(on)))
                E[r, 0] = abs(t50(o) - truth)
                for k in range(1, max(KS) + 1):
                    if not left:
                        break
                    mid = t50(o)
                    key = {"least sure": conf, "most drawn out": -drawn, "nearest T50": np.abs(o - mid),
                           "nearest T50 for its spread": np.abs(o - mid) / (3.0 + 0.5 * drawn), "random": rng.random(len(o))}[how]
                    i = min(left, key=lambda j: key[j])
                    left.remove(i)
                    o[i] = hi[i]
                    if k in KS:
                        E[r, KS.index(k)] = abs(t50(o) - truth)
            res.setdefault(how, []).append(E.mean(0))
    print("rank correlation with the onset's error: " + "; ".join(f"{m} drawn out {a:+.2f}, least sure length {b:+.2f}" for m, a, b in corr))
    print("error of T50 in bins after checking " + ", ".join(map(str, KS)) + " grains (mean of the movies | each movie after 5 and 10)")
    for how, v in res.items():
        v = np.array(v)
        print(f"  {how:>28}: " + " ".join(f"{x:5.1f}" for x in v.mean(0)) + "  | " + "  ".join(f"{m} {a[2]:.0f},{a[4]:.0f}" for m, a in zip(MOVIES, v)))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "v14")
