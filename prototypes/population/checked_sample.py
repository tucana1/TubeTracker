"""How many grains must a person check before the movie's numbers can be trusted - and which ones?

    python -m prototypes.population.checked_sample [READING] [--draws 4000]

The movie's numbers are means over its grains (length at the last look, growth rate, the share germinated by a time,
the onset time). The model reads every grain but its errors do not average out (wild type, held out: the last length
168 px against the annotator's 217). A person who checks n of the N grains can use that in four ways:

* ``checked only``  - the mean of the n checked grains (the model thrown away);
* ``replaced``      - the checked grains' own values, the model's elsewhere (what the app does today);
* ``corrected``     - the model's mean over all grains plus the mean of (person - model) over the checked ones
                      (prediction-powered inference, Angelopoulos et al. 2023);
* ``tuned``         - the same with the model weighted by how well it goes with the person on the checked grains
                      (PPI++, the survey statisticians' regression estimator): never much worse than ``checked only``.

* ``weighed``       - ``corrected`` on the grains not checked, the bias weighed against what other movies say
                      (``weighed``): before any check the model's number with the bias other movies had as its error,
                      and the checks take over as they come in.

``corrected``, ``tuned`` and ``weighed`` need the checked grains to be a random sample of the movie's; the app's own check list
(least sure first) is not one. Judged by simulation: the annotator's labels of a held-out movie are the truth for its N
labelled grains, n are drawn at random many times; the error is against the mean over all N. Every estimator becomes
exact at n = N. The 95% intervals are Student's t with the finite-population factor; ``covers`` is how often they hold
the truth."""
from __future__ import annotations

import json
import sys

import numpy as np
from scipy.stats import t as student

from sparsetrack.evaluate import load, score

from prototypes.four_movies.bench import MOVIES, OUT, REPO

NS = (4, 6, 8, 10, 12, 15, 20)


def grains(movie: str, name: str) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Per quantity (person's, model's) values over the movie's labelled grains."""
    pred = json.loads((OUT / f"{movie}_{name}" / "predictions.json").read_text())
    rep = score(load(str(REPO / MOVIES[movie][1])), pred)
    fpb = float(pred["frames_per_bin"])
    last, rate, onset, bracket = [], [], [], []
    for r in rep["rows"]:
        full = [f for f in r.get("full", []) if f.get("pred") is not None]
        if full:
            last.append((full[-1]["human"], full[-1]["pred"]))
        if len(full) >= 2 and full[-1]["frame"] - full[0]["frame"] >= 10 * fpb:
            d = (full[-1]["frame"] - full[0]["frame"]) / fpb
            rate.append(((full[-1]["human"] - full[0]["human"]) / d, (full[-1]["pred"] - full[0]["pred"]) / d))
        if r["human"] == "emerged_within" and r.get("human_bracket") and r.get("pred_onset") is not None:
            onset.append((r["human_bracket"][1] / fpb, r["pred_onset"] / fpb))
    q = {"last length, px": last, "growth, px/bin": rate, "onset, bins": onset}
    return {k: tuple(np.array(v, float).T) for k, v in q.items() if len(v) >= 12}


BIAS = 0.15          # how far off the model's mean may be in a new movie (one sd, as a share of it): the four held-out
                     # movies had -20 to +29%, most within 12%
PRIOR_N = 5.0        # what the other movies' scatter of (person - model) counts for, in grains


def weighed(h: np.ndarray, m: np.ndarray, S: np.ndarray, scatter: float, bias: float = BIAS, prior_n: float = PRIOR_N) -> tuple[float, float]:
    """(estimate, half width of the 95% interval) of the mean over all grains, from the checked ones ``S``.

    person_i - model_i = b + e_i; b ~ N(0, (bias x mean model)^2), e_i of variance s^2, s^2 known from the other
    movies (``scatter``, a share of the mean) as if from ``prior_n`` grains, updated by this movie's. The checked
    grains count as the person said; the others as the model plus the bias as now known."""
    N, n = len(m), len(S)
    scale = abs(float(m.mean()))
    d = h[S] - m[S]
    prior = (scatter * scale) ** 2
    s2 = (prior_n * prior + (((d - d.mean()) ** 2).sum() if n > 1 else 0.0)) / (prior_n + max(n - 1, 0))
    tau2 = (bias * scale) ** 2
    prec = 1 / tau2 + n / s2
    b, vb = (d.sum() / s2 / prec if n else 0.0), 1 / prec
    rest = N - n
    est = (h[S].sum() + (m.sum() - m[S].sum()) + rest * b) / N
    var = (rest ** 2 * vb + rest * s2) / N ** 2
    return est, float(student.ppf(0.975, prior_n + max(n - 1, 0)) * np.sqrt(var))


def estimates(h: np.ndarray, m: np.ndarray, S: np.ndarray, scatter: float | None = None) -> dict[str, tuple[float, float]]:
    """(estimate, half width of the 95% interval) by each way, for checked grains ``S`` (indices) of all ``m``."""
    n, N = len(S), len(m)
    fpc, tq = np.sqrt((1 - n / N) / n), student.ppf(0.975, n - 1)
    hs, ms = h[S], m[S]
    rest = np.setdiff1d(np.arange(N), S)
    d = hs - ms
    vm = ms.var(ddof=1)
    lam = float(np.clip(np.cov(hs, ms)[0, 1] / vm, 0, 1)) if vm > 0 else 0.0
    e = hs - lam * ms
    dof = np.sqrt((n - 1) / max(n - 2, 1))                   # the weight is fitted on the same grains
    more = {} if scatter is None else {"weighed": weighed(h, m, S, scatter)}
    return {**more, "checked only": (hs.mean(), tq * fpc * hs.std(ddof=1)),
            "replaced": ((hs.sum() + m[rest].sum()) / N, np.nan),
            "corrected": (m.mean() + d.mean(), tq * fpc * d.std(ddof=1)),
            "tuned": (lam * m.mean() + e.mean(), tq * fpc * dof * e.std(ddof=1))}


def simulate(h, m, n, draws, rng, scatter=None) -> dict[str, tuple[float, float, float]]:
    """{way: (root mean square error, mean half width, coverage)}."""
    out = {}
    for _ in range(draws):
        for k, (v, w) in estimates(h, m, rng.choice(len(h), n, replace=False), scatter).items():
            out.setdefault(k, []).append((v - h.mean(), w))
    return {k: (float(np.sqrt(np.mean(np.array(v)[:, 0] ** 2))), float(np.mean(np.array(v)[:, 1])),
                float(np.mean(np.abs(np.array(v)[:, 0]) <= np.array(v)[:, 1]))) for k, v in out.items()}


def main(name: str, draws: int) -> None:
    rng = np.random.default_rng(0)
    total = {}
    G = {movie: grains(movie, name) for movie in MOVIES}
    rel = {(movie, q): float(np.std(h - m, ddof=1) / m.mean()) for movie in MOVIES for q, (h, m) in G[movie].items()}
    for movie in MOVIES:
        for q, (h, m) in G[movie].items():
            s = h.mean()
            scatter = float(np.sqrt(np.mean([v ** 2 for (mv, k), v in rel.items() if k == q and mv != movie])))
            print(f"\n{movie}, {q}: {len(h)} grains, person {s:.2f}, model {m.mean():.2f} "
                  f"({100 * (m.mean() / s - 1):+.0f}%), correlation {np.corrcoef(h, m)[0, 1]:.2f}")
            for n in NS:
                if n >= len(h) - 2:
                    break
                r = simulate(h, m, n, draws, rng, scatter)
                print(f"  {n:2d} checked: " + "   ".join(
                    f"{k} {100 * e / s:4.1f}%" + ("" if k == "replaced" else f" (+-{100 * w / s:.0f}, covers {100 * c:.0f}%)")
                    for k, (e, w, c) in r.items()))
                for k, (e, w, c) in r.items():
                    total.setdefault((n, k), []).append((e / s, c))
                total.setdefault((n, "model alone"), []).append((abs(m.mean() / s - 1), np.nan))
    print("\nall movies and quantities: mean error, % of the person's number (how often the interval holds it)")
    ways = ("model alone", "checked only", "replaced", "corrected", "tuned", "weighed")
    for n in NS:
        row = [(k, np.array(total[(n, k)])) for k in ways if (n, k) in total]
        print(f"  {n:2d} checked: " + "   ".join(f"{k} {100 * a[:, 0].mean():.1f}%" + (
            f" ({100 * np.nanmean(a[:, 1]):.0f}%)" if k not in ("replaced", "model alone") else "") for k, a in row))


# ---------------------------------------------------------------- half by the check list, half at random; T50
def split(movie: str, name: str, draws: int, rng) -> dict:
    """The same error when k of the n checked grains are the app's least sure ones (they count as the person said and
    drop out) and the other n - k are a random sample of the rest (whose bias they measure)."""
    from sparsetrack.report import grain_confidence
    pred = json.loads((OUT / f"{movie}_{name}" / "predictions.json").read_text())
    rep = score(load(str(REPO / MOVIES[movie][1])), pred)
    fpb = int(pred["frames_per_bin"])
    conf = {g["id"]: grain_confidence(g, fpb) for g in pred["grains"]}
    out = {}
    for q in ("last", "rate"):
        v = []
        for r in rep["rows"]:
            full = [f for f in r.get("full", []) if f.get("pred") is not None]
            if len(full) < (1 if q == "last" else 2):
                continue
            a, z = full[0], full[-1]
            c = conf.get(r["grain"])
            if q == "last":
                v.append((z["human"], z["pred"], 1.0 if c is None else c))
            elif z["frame"] - a["frame"] >= 10 * fpb:
                d = (z["frame"] - a["frame"]) / fpb
                v.append(((z["human"] - a["human"]) / d, (z["pred"] - a["pred"]) / d, 1.0 if c is None else c))
        h, m, c = np.array(v, float).T
        order = np.argsort(c, kind="stable")
        for n in NS:
            if n >= len(h) - 2:
                break
            for part in (0.0, 0.5, 1.0):
                k = int(round(part * n))
                err = []
                for _ in range(draws if part < 1 else 1):
                    sure, rest = order[:k], order[k:]
                    S = np.concatenate([np.arange(0), rng.choice(len(rest), n - k, replace=False)]).astype(int)
                    if n - k:
                        est, w = weighed(h[rest], m[rest], S, SCATTER[q])
                    else:
                        est, w = m[rest].mean(), np.nan
                    N = len(h)
                    e = (h[sure].sum() + est * len(rest)) / N - h.mean()
                    err.append((e / h.mean(), w * len(rest) / N / h.mean()))
                err = np.array(err)
                out[(movie, q, n, part)] = (float(np.sqrt((err[:, 0] ** 2).mean())), float(np.mean(np.abs(err[:, 0]) <= err[:, 1])))
    return out


SCATTER = {"last": 0.35, "rate": 0.35}


def t50_table(name: str, draws: int) -> None:
    """T50 from the germination curve: its share at every bin corrected the same way, made to never fall."""
    rng = np.random.default_rng(1)
    for movie in MOVIES:
        pred = json.loads((OUT / f"{movie}_{name}" / "predictions.json").read_text())
        rep = score(load(str(REPO / MOVIES[movie][1])), pred)
        fpb = float(pred["frames_per_bin"])
        nb = int(pred.get("n_bins") or 400)
        H, M = [], []
        for r in rep["rows"]:
            if not str(r["human"]).startswith(("emerged", "no_emergence")) or not str(r.get("pred")).startswith(("emerged", "no_emergence")):
                continue
            def when(status, v):
                return -1.0 if status == "emerged_at_start" else 1e9 if status.startswith("no_") else (1e9 if v is None else v / fpb)
            H.append(when(r["human"], (r.get("human_bracket") or [None, None])[1]))
            M.append(when(r["pred"], r.get("pred_onset")))
        H, M = np.array(H), np.array(M)
        t = np.arange(nb)
        Ch, Cm = (H[:, None] <= t).astype(float), (M[:, None] <= t).astype(float)
        def t50(curve):
            k = np.flatnonzero(np.maximum.accumulate(curve) >= 0.5 - 1e-9)
            return float(k[0]) if len(k) else float(nb)
        truth, alone = t50(Ch.mean(0)), t50(Cm.mean(0))
        line = [f"{movie}: {len(H)} grains, T50 person {truth:.0f}, model {alone:.0f}"]
        for n in (6, 10, 15, 20):
            if n >= len(H) - 2:
                break
            E = {k: [] for k in ("checked only", "replaced", "corrected", "weighed")}
            for _ in range(draws):
                S = rng.choice(len(H), n, replace=False)
                d = (Ch[S] - Cm[S]).mean(0)
                rest = len(H) - n
                base = Ch[S].sum(0) + Cm.sum(0) - Cm[S].sum(0)
                s2 = (5 * 0.25 ** 2 + ((Ch[S] - Cm[S] - d) ** 2).sum(0)) / (5 + n - 1)
                w = (n / s2) / (n / s2 + 1 / 0.15 ** 2)
                E["checked only"].append(t50(Ch[S].mean(0)) - truth)
                E["replaced"].append(t50(base / len(H)) - truth)
                E["corrected"].append(t50((base + rest * d) / len(H)) - truth)
                E["weighed"].append(t50((base + rest * w * d) / len(H)) - truth)
            line.append(f"   {n} checked: " + "   ".join(f"{k} {np.sqrt(np.mean(np.square(v))):.1f}" for k, v in E.items()) + " bins off (rms)")
        print("\n".join(line))


if __name__ == "__main__":
    a = sys.argv[1:]
    draws = int(a.pop(a.index("--draws") + 1)) if "--draws" in a else 4000
    if "split" in a:
        rng, tot = np.random.default_rng(0), {}
        for mv in MOVIES:
            for (m_, q, n, part), (e, c) in split(mv, "v12", draws, rng).items():
                tot.setdefault((n, part), []).append((e, c))
                if n == 10:
                    print(f"{m_} {q}: {n} checked, {100 * part:.0f}% of them the least sure: {100 * e:.1f}% off, interval holds it {100 * c:.0f}%")
        for (n, part), v in sorted(tot.items()):
            print(f"all: {n} checked, {100 * part:.0f}% least sure: {100 * np.mean([x[0] for x in v]):.1f}% off ({100 * np.mean([x[1] for x in v]):.0f}%)")
        sys.exit()
    if "t50" in a:
        t50_table("v12", draws)
        sys.exit()
    main(next((x for x in a if not x.startswith("--")), "v12"), draws)
