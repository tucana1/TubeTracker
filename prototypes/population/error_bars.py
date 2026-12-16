"""Error bars for a movie's numbers (median final length, median growth, T50, share germinated), from no check at all
to every grain checked.

    python -m prototypes.population.error_bars [--draws 2000]
    python -m prototypes.population.error_bars build       # sparsetrack/models/errors_v12.json

Filling in the unchecked grains many times over: a draw takes one earlier movie (its grains' errors go together: one
movie's model reads everything short, another's does not), and gives every unchecked grain the error the model made on
one of that movie's grains of about the same confidence; the checked grains are as the person said. Where grains of
this movie have been checked, they are a source of errors too, the likelier the more there are (n / (n + SELF)). The
movie's number is computed in every draw; its 95% interval is the middle 95% of them. Nothing is assumed about the
shape of the errors, and any number of the movie can be given its interval this way.

Judged leave one movie out (errors from the three other movies' held-out readings, ``bench v12``): how often the
interval holds the annotator's number and how wide it is, when the first n grains of the app's check list (least sure
first) have been checked, or n at random."""
from __future__ import annotations

import json
import sys

import numpy as np

from sparsetrack import error_bars as eb
from sparsetrack.evaluate import load, score
from sparsetrack.report import grain_confidence

from prototypes.four_movies.bench import MOVIES, OUT, REPO

NEVER = eb.NEVER


def table(movie: str, name: str = "v12") -> dict[str, np.ndarray]:
    """Per labelled grain: person's and model's last length and growth (nan: not traced), onset (bins), confidence."""
    pred = json.loads((OUT / f"{movie}_{name}" / "predictions.json").read_text())
    rep = score(load(str(REPO / MOVIES[movie][1])), pred)
    fpb = int(pred["frames_per_bin"])
    conf = {g["id"]: grain_confidence(g, fpb) for g in pred["grains"]}
    rows = []
    for r in rep["rows"]:
        if not str(r["human"]).startswith(("emerged", "no_emergence")):
            continue
        full = [f for f in r.get("full", []) if f.get("pred") is not None]
        hl = ml = hr = mr = np.nan
        if full:
            hl, ml = full[-1]["human"], full[-1]["pred"]
            d = (full[-1]["frame"] - full[0]["frame"]) / fpb
            if d >= 10:
                hr, mr = (hl - full[0]["human"]) / d, (ml - full[0]["pred"]) / d

        def when(status, v):
            return -1.0 if status == "emerged_at_start" else NEVER if not str(status).startswith("emerged") or v is None else v / fpb
        c = conf.get(r["grain"])
        rows.append((hl, ml, hr, mr, when(r["human"], (r.get("human_bracket") or [None, None])[1]),
                     when(r.get("pred"), r.get("pred_onset")), 1.0 if c is None else c))
    a = np.array(rows, float).T
    return dict(zip(("hl", "ml", "hr", "mr", "ho", "mo", "c"), a))


def draws(T: dict, others: list[dict], checked: np.ndarray, n: int, rng) -> np.ndarray:
    """``sparsetrack.error_bars.draws`` with the grains ``checked`` as the person said, the errors of ``others``."""
    src = [{"conf": D["c"], **eb.errors(*(D[k] for k in ("hl", "ml", "hr", "mr", "ho", "mo")))} for D in others]
    own = eb.errors(*(T[k] for k in ("hl", "ml", "hr", "mr", "ho", "mo")))
    own = {"conf": T["c"], **{q: np.where(checked, v, np.nan) for q, v in own.items()}}
    shown = {q: np.where(checked, T[h], T[m]) for q, h, m in (("final", "hl", "ml"), ("rate", "hr", "mr"), ("t50", "ho", "mo"))}
    return eb.draws(shown, T["c"], checked, src, own, n, int(rng.integers(1 << 30)))


def numbers(L, R, O) -> np.ndarray:
    return eb.numbers(L, R, O)


def build(name: str = "v12") -> None:
    """The errors of every labelled movie's held-out reading, for the package (no names, no places)."""
    movies = []
    for m in MOVIES:
        T = table(m, name)
        e = eb.errors(*(T[k] for k in ("hl", "ml", "hr", "mr", "ho", "mo")))
        movies.append({"conf": [round(float(c), 3) for c in T["c"]],
                       **{q: [None if not np.isfinite(x) else round(float(x), 3) for x in v] for q, v in e.items()}})
    eb.ERRORS.write_text(json.dumps({"what": f"person against model, held-out readings {name}; see sparsetrack/error_bars.py",
                                     "movies": movies}))
    print(eb.ERRORS, [len(m["conf"]) for m in movies])


def main(n: int) -> None:
    rng = np.random.default_rng(0)
    G = {m: table(m) for m in MOVIES}
    names = ("last length px", "growth px/bin", "T50 bin")
    total = {}
    for m, T in G.items():
        N = len(T["c"])
        truth = numbers(T["hl"], T["hr"], T["ho"])
        order = np.argsort(T["c"], kind="stable")
        for k in (0, 5, 10, 15, 20):
            if k >= N - 2:
                break
            for how, reps in (("least sure first", 1), ("at random", 12 if k else 0)):
                for _ in range(reps):
                    ch = np.zeros(N, bool)
                    ch[order[:k] if how == "least sure first" else rng.choice(N, k, replace=False)] = True
                    D = draws(T, [G[o] for o in G if o != m], ch, n if reps == 1 else n // 4, rng)
                    lo, mid, hi = np.percentile(D, [2.5, 50, 97.5], axis=0)
                    plain = numbers(*(np.where(ch, T[h], T[q]) for h, q in (("hl", "ml"), ("hr", "mr"), ("ho", "mo"))))
                    for a in range(3):
                        total.setdefault((k, how, a), []).append(((lo[a] <= truth[a] <= hi[a]), (hi[a] - lo[a]) / 2 / truth[a],
                                                                  abs(plain[a] / truth[a] - 1), abs(mid[a] / truth[a] - 1)))
                    if reps == 1:
                        print(f"{m} {k:2d} checked: " + "  |  ".join(
                            f"{names[a]} person {truth[a]:.3g}, shown {plain[a]:.3g} [{lo[a]:.3g} - {hi[a]:.3g}]"
                            f"{'' if lo[a] <= truth[a] <= hi[a] else ' MISSED'}" for a in range(3)), flush=True)
    for (k, how, a), v in sorted(total.items(), key=lambda x: (x[0][2], x[0][1], x[0][0])):
        v = np.array(v, float).mean(0)
        print(f"{names[a]}, {k} {how}: holds it {100 * v[0]:.0f}%, +-{100 * v[1]:.0f}%; number shown {100 * v[2]:.0f}% off, middle of the draws {100 * v[3]:.0f}%")


if __name__ == "__main__":
    a = sys.argv[1:]
    if "build" in a:
        build()
        sys.exit()
    main(int(a[a.index("--draws") + 1]) if "--draws" in a else 2000)
