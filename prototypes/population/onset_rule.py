"""When does a tube count as out? The onset read from the length curve, against the annotator's.

    python -m prototypes.population.onset_rule [READING]

The analysis puts the onset at the first bin with any reading. Rules tried: the first bin the curve reaches ``x`` px;
between the first reading and that bin by a share ``a``. ``x`` and ``a`` are chosen on the three other movies (least
mean capped error), then scored on the one left out: hits (within 2 bins of the annotator's interval), the median and
the capped mean of the error, T50."""
from __future__ import annotations

import json
import sys

import numpy as np

from sparsetrack.evaluate import interval_distance, load, score

from prototypes.four_movies.bench import MOVIES, OUT, REPO

CAP = 20.0


def table(movie: str, name: str) -> list[dict]:
    P = json.loads((OUT / f"{movie}_{name}" / "predictions.json").read_text())
    fpb, pr = P["frames_per_bin"], {g["id"]: g for g in P["grains"]}
    out = []
    for r in score(load(str(REPO / MOVIES[movie][1])), P)["rows"]:
        if r["human"] != "emerged_within" or r.get("pred_onset") is None or not r.get("human_bracket"):
            continue
        g = pr[r["grain"]]
        out.append({"id": r["grain"], "lo": r["human_bracket"][0] / fpb if r["human_bracket"][0] is not None else None,
                    "hi": r["human_bracket"][1] / fpb, "on": r["pred_onset"] / fpb, "px": np.array(g["length"]["px"], float),
                    "b0": g["length"]["frames"][0] / fpb})
    return out


def at(t: dict, x: float) -> float:
    k = np.flatnonzero(t["px"] >= x)
    return t["on"] if x <= 0 else max(float(k[0]) + t["b0"], t["on"]) if len(k) else t["on"]


def err(t: dict, x: float, a: float) -> float:
    o = t["on"] + a * (at(t, x) - t["on"])
    return o, interval_distance(o, t["lo"], t["hi"])


def stats(T: list[dict], x: float, a: float) -> dict:
    v = [err(t, x, a) for t in T]
    d = np.array([e[1] for e in v])
    o, h = np.sort([e[0] for e in v]), np.sort([t["hi"] for t in T])
    k = int(np.ceil(0.5 * len(T))) - 1
    return {"n": len(T), "hits": int((np.abs(d) <= 2.0 + 1e-6).sum()), "median": float(np.median(d)),
            "mean": float(np.minimum(np.abs(d), CAP).mean()), "t50": o[k] - h[k]}


def main(name: str) -> None:
    D = {m: table(m, name) for m in MOVIES}
    grid = [(x, a) for x in (0, 2, 3, 4, 5, 6, 8) for a in ((0.0,) if x == 0 else (0.25, 0.5, 0.75, 1.0))]
    tot = {}
    for m in MOVIES:
        rest = [t for o in MOVIES if o != m for t in D[o]]
        # every other movie counts the same
        pick = min(grid, key=lambda g: np.mean([stats(D[o], *g)["mean"] for o in MOVIES if o != m]))
        for nm, g in (("now", (0, 0.0)), (f"x={pick[0]} a={pick[1]}", pick)):
            s = stats(D[m], *g)
            tot.setdefault("now" if nm == "now" else "new", []).append(s)
            print(f"{m} {nm:>12}: hits {s['hits']}/{s['n']}, median error {s['median']:+.1f} bins, mean |error| (capped at {CAP:.0f}) "
                  f"{s['mean']:.1f}, T50 off by {s['t50']:+.0f}")
    for k, v in tot.items():
        print(f"{k}: hits {sum(s['hits'] for s in v)}/{sum(s['n'] for s in v)}, mean |error| {np.mean([s['mean'] for s in v]):.2f}, "
              f"mean |T50 error| {np.mean([abs(s['t50']) for s in v]):.1f}")
    print("every rule, all movies (in sample): " + "; ".join(
        f"x={x} a={a}: {sum(stats(D[m], x, a)['hits'] for m in MOVIES)} hits, {np.mean([stats(D[m], x, a)['mean'] for m in MOVIES]):.2f}"
        for x, a in grid if a in (0.0, 0.5, 1.0)))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "v14")
