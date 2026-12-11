"""Which readings are wrong? The order a person checks them in, learned leave one movie out.

    python -m prototypes.four_movies.risk [NAME] [--save]

The app lists a movie's readings least sure first, by ``review.trace_confidence`` (two terms: how long the reading
has stood still, how long it is; fitted on the 0.6-era flood's readings of two movies). Here: the held-out readings
of all four movies (bench ``NAME``, default v11), each FULL trace of a scored grain one example (right = length
within tolerance), and a logistic model on what ``predictions.json`` alone holds, fitted on three movies and asked
about the fourth.

Result, 10 Dec 2026 (v11, 291 traces, 183 right): the app's formula 0.66 / 0.64 / 0.59 / 0.79 (ld, m2, m1, wt);
all 15 features no better (0.65 / 0.61 / 0.74 / 0.76: flags and counts that differ between movies mislead it);
eight of them (``CORE``, chosen after seeing that) 0.68 / 0.66 / 0.78 / 0.85, mean +0.07 over the app's (interval
+0.02 .. +0.13 over grains). A frozen candidate (risk_v11.json, "core") for the next labelled movie, not in the app.

On 0.11.0's readings (v12, 291 traces, 195 right), same day: the app's formula 0.74 / 0.65 / 0.56 / 0.72, core
0.70 / 0.61 / 0.64 / 0.76: +0.01 (-0.05 .. +0.08). The lead did not carry over; core is no longer a candidate.

Features of a reading at bin i (all from the grain's own series and the other grains' readings):
  logL        log(1 + length)                       stall     log(1 + bins since it last grew)
  ahead       log(1 + bins until it next grows; the series' end if never)
  rate        growth over the last 20 bins, px a bin
  jump        the largest one-bin growth so far, px (a takeover of another tube shows as a leap)
  when        the bin's place in the movie, 0..1
  on_tube     the share of the drawn tube that lies on the tube map (``drawn_on_tube``, the nearest check)
  sinuous     drawn path's length over its chord (a reading that wanders through a web)
  shared      another grain's reading has its tip within 10 px of this one's at that bin
  near_tip    log(1 + distance to the nearest other reading's tip), capped at 100 px
  crowd       census grains within 150 px
  young, edge, off_tube, lost    the reading's flags

Printed per left-out movie: the area under the ROC curve (1: every wrong reading is listed before every right one;
0.5: no better than chance) for the app's formula, the two-term model refitted, and the full model; and the share
of the traces a person must check, in the model's order, to have seen 80% of the wrong ones."""
from __future__ import annotations

import json
import math
import sys

import numpy as np

from sparsetrack.review import trace_confidence

from prototypes.four_movies.bench import MOVIES, OUT, REPO, scored
from prototypes.four_movies.retune import targets

NAMES = ["logL", "stall", "ahead", "rate", "jump", "when", "on_tube", "sinuous", "shared", "near_tip", "crowd", "young",
         "edge", "off_tube", "lost"]
SMALL = ["logL", "stall"]
# Chosen 10 Dec 2026 AFTER the first run's one-feature-dropped table (so its held-out numbers flatter it a little):
# the flags and counts that differ between movies more than between readings (young, crowd, near_tip, on_tube) out.
CORE = ["logL", "stall", "ahead", "rate", "jump", "shared", "off_tube", "when"]
OUT_F = REPO / "runs/research/four_movies/risk"


def examples(movie: str, name: str) -> list[dict]:
    lab = json.loads((REPO / MOVIES[movie][1]).read_text())
    ids = scored(lab)
    P = json.loads((OUT / f"{movie}_{name}" / "predictions.json").read_text())
    pred = {g["id"]: g for g in P["grains"]}
    T = targets(movie, ids)
    series = {}
    for gid, g in pred.items():
        px = np.asarray((g.get("length") or {}).get("px") or [], float)
        tip = np.asarray((g.get("tip") or {}).get("xy") or [], float).reshape(-1, 2)
        dr = np.asarray((g.get("drift") or {}).get("xy") or [], float).reshape(-1, 2)
        if len(px) and len(tip) == len(px):
            series[gid] = (px, tip + (dr if len(dr) == len(px) else 0.0))
    census = np.array([[g["x"], g["y"]] for g in P["grains"]], float)
    rows = []
    for gid in ids:
        g = pred[gid]
        px = np.asarray((g.get("length") or {}).get("px") or [0.0], float)
        flags = [f.split(":")[0] for f in g.get("flags", [])]
        dot = g.get("drawn_on_tube") or {}
        frames = np.asarray((g.get("length") or {}).get("frames") or [0], float)
        path = np.asarray(g.get("path") or [], float).reshape(-1, 2)
        sin = 1.0
        if len(path) >= 2:
            arc, chord = float(np.hypot(*np.diff(path, axis=0).T).sum()), float(np.hypot(*(path[-1] - path[0])))
            sin = min(arc / max(chord, 1.0), 3.0)
        crowd = int((np.hypot(*(census - [g["x"], g["y"]]).T) <= 150).sum()) - 1
        for i, state, h, apex in T[gid]["traces"]:
            if state != "full":
                continue
            i = min(i, len(px) - 1)
            L = float(px[i])
            grew = np.flatnonzero(np.diff(px[: i + 1]) > 0.25) if i > 0 else np.array([], int)
            stall = float(i - (grew[-1] + 1)) if len(grew) else float(i)
            nxt = np.flatnonzero(np.diff(px[i:]) > 0.25)
            ahead = float(nxt[0]) if len(nxt) else float(len(px) - 1 - i)
            rate = float(L - px[max(i - 20, 0)]) / 20.0
            jump = float(np.diff(px[: i + 1]).max()) if i > 0 else 0.0
            on = 1.0
            if dot.get("frames") and L > 0:
                on = float(dot["share"][int(np.argmin(np.abs(np.asarray(dot["frames"], float) - frames[i])))])
            near = 100.0
            if gid in series and L > 0:
                me = series[gid][1][i]
                for o, (opx, otip) in series.items():
                    if o != gid and i < len(opx) and opx[i] > 0:
                        near = min(near, float(np.hypot(*(otip[i] - me))))
            x = {"logL": math.log1p(max(L, 0.0)), "stall": math.log1p(stall), "ahead": math.log1p(ahead), "rate": rate,
                 "jump": math.log1p(max(jump, 0.0)), "when": i / max(len(px) - 1, 1), "on_tube": on, "sinuous": sin,
                 "shared": float(near <= 10.0), "near_tip": math.log1p(near), "crowd": float(crowd),
                 "young": float("young" in flags), "edge": float("tube_at_frame_edge" in flags),
                 "off_tube": float("drawn_off_tube" in flags), "lost": float("grain_lost_after" in flags)}
            rows.append({"movie": movie, "grain": gid, "bin": int(i), "h": h, "L": L, "hit": abs(round(L, 2) - h) <= max(2.0, 0.1 * h),
                         "app": trace_confidence(px, i), "x": x})
    return rows


def fit(X: np.ndarray, y: np.ndarray, l2: float = 1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Logistic regression on standardised features (Newton steps; the ridge keeps 15 weights sane on ~200 rows)."""
    mu, sd = X.mean(0), np.maximum(X.std(0), 1e-6)
    Z = np.hstack([(X - mu) / sd, np.ones((len(X), 1))])
    w = np.zeros(Z.shape[1])
    R = np.eye(Z.shape[1]) * l2
    R[-1, -1] = 0.0
    for _ in range(50):
        p = 1.0 / (1.0 + np.exp(-Z @ w))
        H = Z.T @ (Z * (p * (1 - p))[:, None]) + R
        step = np.linalg.solve(H, Z.T @ (y - p) - R @ w)
        w += step
        if np.abs(step).max() < 1e-8:
            break
    return w, mu, sd


def predict(model, X: np.ndarray) -> np.ndarray:
    w, mu, sd = model
    return 1.0 / (1.0 + np.exp(-(np.hstack([(X - mu) / sd, np.ones((len(X), 1))]) @ w)))


def auc(score: np.ndarray, y: np.ndarray) -> float:
    """P(a right reading scores above a wrong one), ties half."""
    a, b = score[y > 0], score[y == 0]
    if not len(a) or not len(b):
        return float("nan")
    return float(((a[:, None] > b[None, :]).sum() + 0.5 * (a[:, None] == b[None, :]).sum()) / (len(a) * len(b)))


def effort(score: np.ndarray, y: np.ndarray, share: float = 0.8) -> float:
    """Share of the readings checked, least sure first, when ``share`` of the wrong ones have been seen."""
    order = np.argsort(score, kind="stable")
    wrong = np.cumsum(y[order] == 0)
    if not wrong[-1]:
        return 0.0
    return float((np.searchsorted(wrong, math.ceil(share * wrong[-1])) + 1) / len(y))


def main(argv: list[str]) -> None:
    name = next((a for a in argv if not a.startswith("--")), "v11")
    rows = [r for m in MOVIES for r in examples(m, name)]
    y = np.array([r["hit"] for r in rows], float)
    mv = np.array([r["movie"] for r in rows])
    cols = {"two terms": SMALL, "all": NAMES, "core": CORE}
    X = {k: np.array([[r["x"][n] for n in v] for r in rows]) for k, v in cols.items()}
    app = np.array([r["app"] for r in rows])
    held = {k: np.zeros(len(rows)) for k in cols}
    for m in MOVIES:
        te = mv == m
        for k in cols:
            held[k][te] = predict(fit(X[k][~te], y[~te]), X[k][te])
        line = f"{m}: {int(te.sum())} traces, {int(y[te].sum())} right | area under ROC: app {auc(app[te], y[te]):.2f}"
        line += "".join(f", {k} {auc(held[k][te], y[te]):.2f}" for k in cols)
        line += f" | checked to see 80% of the wrong: app {effort(app[te], y[te]):.2f}"
        line += "".join(f", {k} {effort(held[k][te], y[te]):.2f}" for k in cols)
        print(line, flush=True)
    print(f"all four (each movie by the model that never saw it): area app {auc(app, y):.2f}"
          + "".join(f", {k} {auc(held[k], y):.2f}" for k in cols)
          + f" | checked to see 80% of the wrong: app {effort(app, y):.2f}"
          + "".join(f", {k} {effort(held[k], y):.2f}" for k in cols))
    # calibration of the full model, held out: of the readings it calls p, how many are right
    for lo, hi in ((0, .3), (.3, .5), (.5, .7), (.7, .85), (.85, 1.01)):
        s = (held["all"] >= lo) & (held["all"] < hi)
        a = (app >= lo) & (app < hi)
        print(f"  called {lo:.2f}-{min(hi, 1):.2f}: all {int(s.sum())} readings, {int(y[s].sum())} right"
              f" ({(y[s].mean() if s.any() else float('nan')):.2f}) | app {int(a.sum())}, {int(y[a].sum())} right "
              f"({(y[a].mean() if a.any() else float('nan')):.2f})")
    w, mu, sd = fit(X["all"], y)
    print("all four movies, standardised weights (positive: more often right): "
          + ", ".join(f"{n} {v:+.2f}" for n, v in sorted(zip(NAMES, w[:-1]), key=lambda t: -abs(t[1]))))
    # one feature dropped at a time, leave one movie out
    base = auc(held["all"], y)
    drops = []
    for j, n in enumerate(NAMES):
        keep = [k for k in range(len(NAMES)) if k != j]
        h = np.zeros(len(rows))
        for m in MOVIES:
            te = mv == m
            h[te] = predict(fit(X["all"][~te][:, keep], y[~te]), X["all"][te][:, keep])
        drops.append((n, auc(h, y) - base))
    print("without one feature, change of the held-out area: " + ", ".join(f"{n} {d:+.3f}" for n, d in sorted(drops, key=lambda t: t[1])))
    # core against the app's formula: the mean of the four movies' areas (an order is used within a movie), grains
    # drawn again with replacement
    gk = np.array([r["movie"] + r["grain"] for r in rows])

    def areas(idx):
        a, b = [], []
        for m in MOVIES:
            k = idx[mv[idx] == m]
            if len(set(y[k])) < 2:
                return None
            a.append(auc(held["core"][k], y[k]))
            b.append(auc(app[k], y[k]))
        return float(np.mean(a)), float(np.mean(b))

    full = areas(np.arange(len(rows)))
    rng, by = np.random.default_rng(0), {g: np.flatnonzero(gk == g) for g in np.unique(gk)}
    keys = sorted(by)
    d = [v[0] - v[1] for v in (areas(np.concatenate([by[g] for g in rng.choice(keys, len(keys))])) for _ in range(2000)) if v]
    print(f"core against the app's formula, mean of the four movies' areas: {full[0]:.3f} against {full[1]:.3f}, difference "
          f"{full[0] - full[1]:+.3f} (95% interval {np.percentile(d, 2.5):+.3f} .. {np.percentile(d, 97.5):+.3f} over grains)")
    wc, muc, sdc = fit(X["core"], y)
    print("core, all four movies, standardised weights: " + ", ".join(f"{n} {v:+.2f}" for n, v in zip(CORE, wc[:-1])))
    if "--save" in argv:
        OUT_F.mkdir(parents=True, exist_ok=True)
        (OUT_F / f"risk_{name}.json").write_text(json.dumps({"names": NAMES, "w": w.tolist(), "mu": mu.tolist(), "sd": sd.tolist(),
                                                              "core": {"names": CORE, "w": wc.tolist(), "mu": muc.tolist(), "sd": sdc.tolist()},
                                                              "rows": [{**{k: r[k] for k in ("movie", "grain", "bin", "h", "L")}, "hit": bool(r["hit"]),
                                                                        "app": r["app"], "held": float(held["all"][n]), "held_core": float(held["core"][n])} for n, r in enumerate(rows)]}))


if __name__ == "__main__":
    main(sys.argv[1:])
