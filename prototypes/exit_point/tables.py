"""The held-out tables of the exit-point study (README.md), from collect.py's records.

    python -m prototypes.exit_point.tables [--prefix exit_] [--window 12] [--out tables] > tables_exit.md

The tables are printed as Markdown; ``<out>_<prefix>.json`` under runs/research/exit_point/ holds the counts. Leave one
movie out: movie T is judged with the network that never saw it (``<prefix><the other three>``); every fitted
number of a fold - the length constants, the calibrated edge's line, the rim-profile ridge and its strength - comes from
the three training movies alone. Three tables:

(a) the exit itself: distance from the predicted exit to the annotator's, its radial part (along the grain's radius)
    and its angle, for every FULL or PARTIAL trace; the rules that place the exit on a GIVEN direction (census circle,
    visible edge, the two fits) are given the annotator's own exit angle, so their error is radial only;
(b1) young FULL traces the scorer counts (isolated grain, not touching), length = exit -> the ANNOTATOR'S apex + c;
(b2) the same traces where the stored reading has a tip, length = exit -> the READING'S tip + c, against the reading's
    own length; the grain is where the reading has it (census + drift). Rows marked "label-free" use nothing of the
    annotator on the test movie; rows "at the annotator's angle" are given the trace's exit direction.
A hit is |length - traced| <= max(2 px, 10%). c is the median of traced - measured over the training movies' young
scored traces, per method; for the network it is the constant of the ANNOTATOR'S exits on the training movies (what
is left between a right exit and the traced length: ~0 to the annotator's apex, the tip offset to the reading's tip),
because the network's own exits on its training movies are in-sample and would tell the same. (b2) is given twice:
over every stored reading, and over the grains the tip-trajectory reader read alone (tips and constants of one
reader). Intervals: paired bootstrap over grains (95%), ``common.boot_sum``.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict

import numpy as np

from .baselines import EDGE_CLIP, Ridge, fit_line
from .collect import WINDOWS
from .common import NAMES, OUT, boot_sum

A_METHODS = ["census", "edge", "edge_cal", "ridge"] + [f"net_w{w}" for w in WINDOWS] + ["net_all", "carried"]
B2_METHODS = (["oracle", "census_h", "edge_h", "edge_cal_h", "ridge_h", "census_tip", "edge_tip", "edge_cal_tip",
               "ridge_tip"] + [f"net_w{w}" for w in WINDOWS] + ["net_all", "net_on"])
LABEL = {"census": "census circle (annotator's angle)", "edge": "visible edge, as the tracker (annotator's angle)",
         "edge_cal": "visible edge, calibrated (annotator's angle)", "ridge": "rim-profile ridge (annotator's angle)",
         "net_w0": "network, that bin alone", "net_all": "network, pooled over every bin",
         "net_on": "network, pooled from the reading's onset on",
         "carried": "(the annotator's exit at the grain's nearest other trace, carried with the grain)",
         "oracle": "(the annotator's exit, oracle)", "census_h": "census circle (annotator's angle)",
         "edge_h": "visible edge (annotator's angle)", "edge_cal_h": "visible edge, calibrated (annotator's angle)",
         "edge_cal_tip": "visible edge, calibrated, along the tip's direction, label-free",
         "ridge_h": "rim-profile ridge (annotator's angle)",
         "census_tip": "census circle along the tip's direction, label-free",
         "edge_tip": "visible edge along the tip's direction, label-free",
         "ridge_tip": "rim-profile ridge along the tip's direction, label-free", "reading": "the reading's own length"}
LABEL.update({f"net_w{w}": f"network, pooled over +/- {w} bins" for w in WINDOWS if w})


def unit(theta):
    return np.stack([np.cos(theta), np.sin(theta)], -1)


class Movie:
    def __init__(self, name: str):
        d = json.loads((OUT / f"records_{name}.json").read_text())
        self.name, self.reading, self.rows = name, d["reading"], d["rows"]
        self.feats = dict(np.load(OUT / f"records_{name}.npz"))
        R = self.rows
        self.n = len(R)
        arr = lambda k: np.array([r[k] for r in R], float)
        self.exit, self.apex, self.centre, self.r, self.L = arr("exit"), arr("apex"), arr("centre"), arr("r"), arr("L")
        self.edge = np.clip(arr("edge"), -EDGE_CLIP, EDGE_CLIP)
        e = self.exit - self.centre
        self.rad, self.theta = np.hypot(*e.T), np.arctan2(e[:, 1], e[:, 0])
        flag = lambda k: np.array([bool(r[k]) for r in R])
        self.scored, self.young, self.inside, self.full = flag("scored"), flag("young"), flag("inside"), flag("full")
        self.gid = np.array([r["gid"] for r in R])
        self.bin = np.array([r["bin"] for r in R])
        # the reading's side
        t = [r.get("trk") or {} for r in R]
        nan2 = [np.nan, np.nan]
        self.has_tip = np.array(["tip" in q for q in t])
        self.tip = np.array([q.get("tip", nan2) for q in t], float)
        self.c_trk = np.array([q.get("centre", nan2) for q in t], float)
        self.L_read = np.array([q.get("L", np.nan) for q in t], float)
        self.edge_trk = np.clip(np.array([q.get("edge", np.nan) for q in t], float), -EDGE_CLIP, EDGE_CLIP)
        self.edge_tip = np.clip(np.array([q.get("edge_tip", np.nan) for q in t], float), -EDGE_CLIP, EDGE_CLIP)
        self.start = np.array([q.get("start", nan2) for q in t], float)
        self.dir = np.array([q.get("dir", nan2) for q in t], float)
        self.tiptraj = np.array([bool(q.get("tiptraj")) for q in t])
        e = self.exit - self.c_trk
        self.rad_trk, self.theta_trk = np.hypot(*e.T), np.arctan2(e[:, 1], e[:, 0])
        d = self.tip - self.c_trk
        self.theta_tip = np.arctan2(d[:, 1], d[:, 0])
        self._net = {}

    def net(self, model: str) -> dict:
        if model not in self._net:
            f = OUT / f"net_{model}__{self.name}.json"
            rows = {(r["gid"], r["bin"]): r for r in json.loads(f.read_text())["rows"]} if f.exists() else {}
            out = defaultdict(lambda: np.full((self.n, 3), np.nan))
            for i, r in enumerate(self.rows):
                for k, v in rows.get((r["gid"], r["bin"]), {}).items():
                    if k not in ("gid", "bin"):
                        out[k][i] = v
            self._net[model] = out
        return self._net[model]

    def along(self, E: np.ndarray, sel: np.ndarray) -> np.ndarray:
        """The reading's route at each trace of ``sel`` measured from exits E (n, 2) to its tip: the arc between the
        route's points nearest the exit and nearest the tip, plus the two gaps (as
        prototypes/four_movies/exit_oracle.py)."""
        out = np.full(self.n, np.nan)
        for i in np.flatnonzero(sel & np.isfinite(E[:, 0])):
            route = np.asarray((self.rows[i].get("trk") or {}).get("route") or [], float).reshape(-1, 2)
            if len(route) < 2:
                continue
            s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(route, axis=0).T))])
            dense = np.arange(0.0, s[-1] + 1e-9, 0.25)
            pts = np.stack([np.interp(dense, s, route[:, 0]), np.interp(dense, s, route[:, 1])], 1)
            ia, ib = (int(np.argmin(np.hypot(*(pts - q).T))) for q in (E[i], self.tip[i]))
            out[i] = abs(dense[ib] - dense[ia]) + np.hypot(*(pts[ia] - E[i])) + np.hypot(*(pts[ib] - self.tip[i]))
        return out

    def carried(self) -> np.ndarray:
        """The annotator's exit at the grain's nearest other trace, moved with the grain to this bin."""
        out = np.full((self.n, 2), np.nan)
        for i in range(self.n):
            j = [k for k in np.flatnonzero(self.gid == self.gid[i]) if k != i]
            if j:
                k = min(j, key=lambda q: abs(self.bin[q] - self.bin[i]))
                out[i] = self.centre[i] + (self.exit[k] - self.centre[k])
        return out


class Fold:
    """One held-out movie: everything fitted on the other three."""

    def __init__(self, movies: dict, test: str, model: str):
        self.test, self.model = movies[test], model
        self.train = [movies[m] for m in NAMES if m != test and m in movies]
        tr = self.train
        cat = lambda f: np.concatenate([f(m) for m in tr])
        self.line = fit_line(cat(lambda m: m.edge), cat(lambda m: m.rad - m.r))
        self.ridge = Ridge().fit(cat(lambda m: m.feats["tool_h"]), cat(lambda m: m.rad - m.r),
                                 cat(lambda m: np.array([f"{m.name}/{g}" for g in m.gid])))

    # ---- exits in the tool's frame (tables a, b1)
    def exits_a(self, m: Movie) -> dict:
        u = unit(m.theta)
        net = m.net(self.model)
        out = {"census": m.centre + m.r[:, None] * u, "edge": m.centre + (m.r + m.edge)[:, None] * u,
               "edge_cal": m.centre + (m.r + self.line[0] + self.line[1] * m.edge)[:, None] * u,
               "ridge": m.centre + (m.r + self.ridge.predict(m.feats["tool_h"]))[:, None] * u,
               "carried": m.carried()}
        for w in WINDOWS:
            out[f"net_w{w}"] = net[f"w{w}"][:, :2]
        out["net_all"] = net["all"][:, :2]
        return out

    # ---- exits in the reading's frame (table b2)
    def exits_b2(self, m: Movie) -> dict:
        uh, ut = unit(m.theta_trk), unit(m.theta_tip)
        net = m.net(self.model)
        ok = np.isfinite(m.c_trk[:, 0])
        rh, rt = (np.where(ok, self.ridge.predict(np.nan_to_num(m.feats[k])), np.nan) for k in ("trk_h", "trk_tip"))
        out = {"oracle": m.exit.copy(), "census_h": m.c_trk + m.r[:, None] * uh,
               "edge_h": m.c_trk + (m.r + m.edge_trk)[:, None] * uh, "ridge_h": m.c_trk + (m.r + rh)[:, None] * uh,
               "edge_cal_h": m.c_trk + (m.r + self.line[0] + self.line[1] * m.edge_trk)[:, None] * uh,
               "edge_cal_tip": m.c_trk + (m.r + self.line[0] + self.line[1] * m.edge_tip)[:, None] * ut,
               "census_tip": m.c_trk + m.r[:, None] * ut, "edge_tip": m.c_trk + (m.r + m.edge_tip)[:, None] * ut,
               "ridge_tip": m.c_trk + (m.r + rt)[:, None] * ut}
        for w in WINDOWS:
            out[f"net_w{w}"] = net[f"w{w}_trk"][:, :2]
        out["net_all"], out["net_on"] = net["all_trk"][:, :2], net["on_trk"][:, :2]
        return out

    def constant(self, sel, measure) -> float:
        """Median of traced - measured over the training movies' traces chosen by ``sel(m)``; ``measure(m)`` -> (n,)."""
        d = np.concatenate([(m.L - measure(m))[sel(m)] for m in self.train])
        d = d[np.isfinite(d)]
        return float(np.median(d)) if len(d) else 0.0


def hits(length, L):
    return np.abs(length - L) <= np.maximum(2.0, 0.1 * L)


def by_grain(m: Movie, sel, value) -> dict:
    out = defaultdict(float)
    for i in np.flatnonzero(sel):
        out[f"{m.name}/{m.gid[i]}"] += float(value[i])
    return out


def paired(a: dict, b: dict) -> str:
    keys = sorted(set(a) | set(b))
    d = np.array([a.get(k, 0.0) - b.get(k, 0.0) for k in keys])
    lo, hi = boot_sum(d)
    return f"{int(round(d.sum())):+d} [{lo:+.0f}, {hi:+.0f}]"


def err_cells(m: Movie, E: np.ndarray, sel) -> dict:
    """Error of exits E (n, 2) on the traces ``sel``: 2D, radial and angular parts (round the tool's grain centre)."""
    ok = sel & np.isfinite(E[:, 0])
    d = E[ok] - m.exit[ok]
    e2 = np.hypot(*d.T)
    v = E[ok] - m.centre[ok]
    dr = np.hypot(*v.T) - m.rad[ok]
    da = np.degrees(np.angle(np.exp(1j * (np.arctan2(v[:, 1], v[:, 0]) - m.theta[ok]))))
    return {"n": int(ok.sum()), "missing": int((sel & ~np.isfinite(E[:, 0])).sum()), "e2": e2, "dr": dr, "da": da}


def fmt_err(c: dict) -> str:
    if not c["n"]:
        return "- | - | - | - | - | -"
    e2, dr, da = c["e2"], c["dr"], c["da"]
    return (f"{np.median(e2):.2f} | {np.percentile(e2, 90):.1f} | {100 * np.mean(e2 <= 1):.0f}% | "
            f"{100 * np.mean(e2 <= 2):.0f}% | {np.median(np.abs(dr)):.2f} ({np.median(dr):+.2f}) | "
            f"{np.median(np.abs(da)):.0f}")


def retest(P=print) -> None:
    """The annotator against themselves: the exits of the blind repeats (the same bin traced twice)."""
    from .common import MOVIES, REPO, TIP_OUT
    P("## (0) the annotator's own repeats: where a trace starts, traced twice at the same bin\n")
    P("| movie | repeated traces | exit moved: median | 90th pct | within 1 px | within 2 px | radial part: median "
      "abs | young FULL pairs: length within max(2 px, 10%) |")
    P("|---|---|---|---|---|---|---|---|")
    tot = []
    for name in NAMES:
        doc = json.loads((REPO / MOVIES[name][1]).read_text())
        f = OUT / f"offsets_{name}.npz"
        fol = dict(np.load(f if f.exists() else TIP_OUT / f"offsets_{name}.npz"))
        rows = []
        for key, t2 in ((doc.get("retest") or {}).get("trace_labels") or {}).items():
            gid, b = key.split(":")
            t1 = ((doc["labels"].get(gid) or {}).get("traces") or {}).get(b)
            ok = lambda t: t and t["state"] in ("full", "partial") and len(t.get("path_xy_ref") or []) >= 2
            if not (ok(t1) and ok(t2)):
                continue
            g = doc["grains"][gid]
            c = np.array([g["x"], g["y"]], float) + (fol[gid][int(b)] if gid in fol else 0.0)
            e1, e2 = (np.asarray(t["path_xy_ref"][0], float) for t in (t1, t2))
            both = t1["state"] == t2["state"] == "full" and t1["length_px"] < 15
            rows.append((np.hypot(*(e2 - e1)), np.hypot(*(e2 - c)) - np.hypot(*(e1 - c)), both,
                         both and abs(t2["length_px"] - t1["length_px"]) <= max(2.0, 0.1 * t1["length_px"])))
        tot += rows
        for label, R in ((name, rows), ("pooled", tot)) if name == NAMES[-1] else ((name, rows),):
            if not R:
                P(f"| {label} | 0 | - | - | - | - | - | - |")
                continue
            d, dr = np.array([r[0] for r in R]), np.array([r[1] for r in R])
            P(f"| {label} | {len(R)} | {np.median(d):.2f} | {np.percentile(d, 90):.1f} | "
              f"{100 * np.mean(d <= 1):.0f}% | {100 * np.mean(d <= 2):.0f}% | {np.median(np.abs(dr)):.2f} | "
              f"{sum(r[3] for r in R)}/{sum(r[2] for r in R)} |")
    P("")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="exit_")
    ap.add_argument("--window", type=int, default=12, help="the pooled window named as the headline (set beforehand)")
    ap.add_argument("--out", default="tables")
    args = ap.parse_args(argv)
    movies = {m: Movie(m) for m in NAMES if (OUT / f"records_{m}.json").exists()}
    folds = {t: Fold(movies, t, args.prefix + "".join(m for m in NAMES if m != t)) for t in movies}
    P = print
    res = {"reading": {m: movies[m].reading for m in movies}, "fits": {}}
    retest(P)

    # ------------------------------------------------------------------ (a) the exit itself
    P("## (a) the exit: predicted vs the annotator's (held out)\n")
    groups = (("all traces", lambda m: np.ones(m.n, bool)), ("young scored", lambda m: m.young & m.scored),
              ("not from inside", lambda m: ~m.inside), ("from inside the outline", lambda m: m.inside))
    EA = {t: f.exits_a(f.test) for t, f in folds.items()}
    res["a"] = {}
    for gname, gsel in groups:
        n = {t: int(gsel(f.test).sum()) for t, f in folds.items()}
        P(f"### {gname} ({', '.join(f'{t} {n[t]}' for t in folds)}; pooled {sum(n.values())})\n")
        P("| method | " + " | ".join(f"{t}: 2D median, radial median abs, within 2 px" for t in folds)
          + " | pooled 2D: median | 90th pct | within 1 px | within 2 px | radial: median abs (median signed) | "
          "angle: median abs, deg |")
        P("|---|" + "---|" * (len(folds) + 6))
        for k in A_METHODS:
            cs = [err_cells(f.test, EA[t][k], gsel(f.test)) for t, f in folds.items()]
            cells = [("-" if not c["n"] else f"{np.median(c['e2']):.2f}, {np.median(np.abs(c['dr'])):.2f}, "
                      f"{100 * np.mean(c['e2'] <= 2):.0f}%") + (f" ({c['missing']} none)" if c["missing"] else "")
                     for c in cs]
            c = {"n": sum(x["n"] for x in cs), **{q: np.concatenate([x[q] for x in cs]) for q in ("e2", "dr", "da")}}
            P(f"| {LABEL[k]} | " + " | ".join(cells) + f" | {fmt_err(c)} |")
            if c["n"]:
                res["a"].setdefault(gname, {})[k] = {"n": c["n"], "median": float(np.median(c["e2"])),
                                                     "within2": float(np.mean(c["e2"] <= 2)),
                                                     "radial": float(np.median(np.abs(c["dr"])))}
        P("")
    P("### per movie in full: all traces, then the young scored ones\n")
    cols = "n | 2D median | 90th pct | within 1 px | within 2 px | radial: median abs (median signed) | angle, deg"
    P(f"| held out | method | all: {cols} | young scored: {cols} |")
    P("|---|---|" + "---|" * 14)
    for t, f in folds.items():
        for k in ("census", "edge", "edge_cal", "ridge", "net_w0", f"net_w{args.window}"):
            ca, cy = (err_cells(f.test, EA[t][k], g(f.test)) for g in (groups[0][1], groups[1][1]))
            P(f"| {t} | {LABEL[k]} | {ca['n']} | {fmt_err(ca)} | {cy['n']} | {fmt_err(cy)} |")
    P("")
    P("### how far out: the radial part within 1 px of the annotator's (traces; paired over grains, 95%)\n")
    P("| method | all traces | vs census circle | vs calibrated edge | young scored | vs census circle | "
      "vs calibrated edge |")
    P("|---|---|---|---|---|---|---|")
    rad_ok = {}
    for gname, gsel in groups[:2]:
        for k in A_METHODS:
            g = {}
            for t, f in folds.items():
                m, E = f.test, EA[t][k]
                dr = np.abs(np.hypot(*(E - m.centre).T) - m.rad)
                g.update(by_grain(m, gsel(m), np.nan_to_num(dr, nan=99.0) <= 1.0))
            rad_ok[(gname, k)] = g
    for k in A_METHODS:
        cells = []
        for gname, gsel in groups[:2]:
            tot = sum(int(gsel(f.test).sum()) for f in folds.values())
            mine = rad_ok[(gname, k)]
            cells += [f"{int(sum(mine.values()))}/{tot}", paired(mine, rad_ok[(gname, 'census')]),
                      paired(mine, rad_ok[(gname, 'edge_cal')])]
        P(f"| {LABEL[k]} | " + " | ".join(cells) + " |")
    P("")
    for t, f in folds.items():
        res["fits"][t] = {"edge_line": f.line, "ridge_alpha": f.ridge.alpha, "ridge_cv": f.ridge.cv}
        P(f"fold {t}: calibrated edge offset = {f.line[0]:+.2f} + {f.line[1]:.2f} x edge; ridge strength "
          f"{f.ridge.alpha:g} (grouped CV median abs error {f.ridge.cv[f.ridge.alpha]:.2f} px)")
    every = list(movies.values())
    line = fit_line(np.concatenate([m.edge for m in every]), np.concatenate([m.rad - m.r for m in every]))
    res["fits"]["all"] = {"edge_line": line}
    P(f"all four movies (for use; cannot be judged): calibrated edge offset = {line[0]:+.2f} + {line[1]:.2f} x edge")
    P("")

    # ------------------------------------------------------------------ (b1) lengths to the annotator's apex
    P("## (b1) young scored FULL traces: length = exit -> the annotator's apex + c (held out)\n")
    sel1 = lambda m: m.young & m.scored
    tab, grains = defaultdict(dict), defaultdict(dict)
    for t, f in folds.items():
        m = f.test
        Et = f.exits_a(m)
        Etr = {x.name: f.exits_a(x) for x in f.train}
        s = sel1(m)
        for k in ["oracle"] + A_METHODS:
            ex = (lambda x, E=None: x.exit) if k == "oracle" else (lambda x, k=k: (Et if x is m else Etr[x.name])[k])
            exc = (lambda x: x.exit) if k.startswith("net") else ex   # the network's c: see the docstring
            c = f.constant(sel1, lambda x: np.hypot(*(exc(x) - x.apex).T))
            h = hits(np.nan_to_num(np.hypot(*(ex(m) - m.apex).T) + c, nan=-99.0), m.L) & s
            tab[k][t] = (int(h.sum()), int(s.sum()), c)
            grains[k][t] = by_grain(m, s, h)
    P("| method | " + " | ".join(f"{t} (c)" for t in folds) + " | pooled | vs census circle | vs visible edge |")
    P("|---|" + "---|" * (len(folds) + 3))
    pool = lambda g: {k: v for t in g for k, v in g[t].items()}
    for k in ["oracle"] + A_METHODS:
        cells = " | ".join(f"{tab[k][t][0]}/{tab[k][t][1]} ({tab[k][t][2]:+.2f})" for t in folds)
        tot = f"{sum(tab[k][t][0] for t in folds)}/{sum(tab[k][t][1] for t in folds)}"
        P(f"| {LABEL[k]} | {cells} | {tot} | {paired(pool(grains[k]), pool(grains['census']))} | "
          f"{paired(pool(grains[k]), pool(grains['edge']))} |")
    res["b1"] = {k: {t: tab[k][t] for t in folds} for k in tab}
    P("\nper movie against the visible edge as the tracker has it (paired over grains, 95%):")
    for k in ("census", "edge_cal", "ridge", f"net_w{args.window}", "net_w0"):
        P(f"- {LABEL[k]}: " + "; ".join(f"{t} {tab[k][t][0]} vs {tab['edge'][t][0]} of {tab[k][t][1]} "
                                        f"({paired(grains[k][t], grains['edge'][t])})" for t in folds))
    P("")

    # ------------------------------------------------------------------ (b2) lengths to the reading's tip
    sel2 = lambda m: m.young & m.scored & m.has_tip
    dang = lambda m, s: np.abs(np.degrees(np.angle(np.exp(1j * (m.theta_tip - m.theta_trk)))))[s]

    def b2(title: str, sel, key: str) -> None:
        """Table (b2) over the traces ``sel(m)``; the constants come from the same kind of traces of the training
        movies."""
        P(f"## {title}\n")
        tab, grains = defaultdict(dict), defaultdict(dict)
        for t, f in folds.items():
            m = f.test
            Et = f.exits_b2(m)
            Etr = {x.name: f.exits_b2(x) for x in f.train}
            s = sel(m)
            h = hits(m.L_read, m.L) & s
            tab["reading"][t] = (int(h.sum()), int(s.sum()), 0.0, 0)
            grains["reading"][t] = by_grain(m, s, h)
            for k in B2_METHODS:
                ex = lambda x, k=k: (Et if x is m else Etr[x.name])[k]
                exc = (lambda x: x.exit) if k.startswith("net") else ex
                c = f.constant(sel, lambda x: np.hypot(*(exc(x) - x.tip).T))
                Lm = np.hypot(*(ex(m) - m.tip).T) + c
                h = hits(np.nan_to_num(Lm, nan=-99.0), m.L) & s
                tab[k][t] = (int(h.sum()), int(s.sum()), c, int((s & ~np.isfinite(Lm)).sum()))
                grains[k][t] = by_grain(m, s, h)
        med = lambda v: f"{np.median(v):.1f}" if len(v) else "-"
        P("the tip's direction against the annotator's exit direction (both round the reading's grain centre), median "
          "abs degrees: " + ", ".join(f"{t} {med(dang(f.test, sel(f.test)))}" for t, f in folds.items())
          + "; the reading's tip from the annotator's apex, median px: "
          + ", ".join(f"{t} {med(np.hypot(*(f.test.tip - f.test.apex).T)[sel(f.test)])}" for t, f in folds.items())
          + "\n")
        P("| method | " + " | ".join(f"{t} (c)" for t in folds) + " | pooled | vs the reading's own length | vs census "
          "along the tip's direction |")
        P("|---|" + "---|" * (len(folds) + 3))
        for k in ["reading"] + B2_METHODS:
            cells = " | ".join(f"{tab[k][t][0]}/{tab[k][t][1]}" + ("" if k == "reading" else f" ({tab[k][t][2]:+.2f})")
                               + (f" [{tab[k][t][3]} none]" if tab[k][t][3] else "") for t in folds)
            tot = f"{sum(tab[k][t][0] for t in folds)}/{sum(tab[k][t][1] for t in folds)}"
            P(f"| {LABEL[k]} | {cells} | {tot} | {paired(pool(grains[k]), pool(grains['reading']))} | "
              f"{paired(pool(grains[k]), pool(grains['census_tip']))} |")
        res[key] = {k: {t: tab[k][t] for t in folds} for k in tab}
        P("\nper movie against the reading's own length (paired over grains, 95%):")
        for k in ("oracle", "census_tip", "edge_cal_tip", "ridge_tip", f"net_w{args.window}", "net_w0"):
            P(f"- {LABEL[k]}: " + "; ".join(f"{t} {tab[k][t][0]} vs {tab['reading'][t][0]} of {tab[k][t][1]} "
                                            f"({paired(grains[k][t], grains['reading'][t])})" for t in folds))
        P("")

    P("young scored traces without a tip in the reading (misses for every method, in no table): "
      + ", ".join(f"{t} {int((sel1(f.test) & ~f.test.has_tip).sum())} of {int(sel1(f.test).sum())}"
                  for t, f in folds.items()))
    P("readings: " + ", ".join(f"{t}: {movies[t].reading}" for t in folds) + "\n")
    b2("(b2) young scored FULL traces with a tip in the stored reading: length = exit -> the reading's tip + c", sel2,
       "b2")
    b2("(b2, tip-trajectory reader only) the same, only traces of grains the tip-trajectory reader read (flag "
       "reader:tiptraj), the constants from such traces too", lambda m: sel2(m) & m.tiptraj, "b2_tiptraj")

    # ------------------------------------------------------------------ older tubes
    P("## older tubes (>= 15 px), scored FULL traces with a route in the stored reading: the reading's own route "
      "measured from the predicted exit to its tip (`along`) + c\n")
    selo = lambda m: m.full & m.scored & ~m.young & m.has_tip & np.isfinite(m.start[:, 0])
    tab, grains = defaultdict(dict), defaultdict(dict)
    for t, f in folds.items():
        m = f.test
        Et = f.exits_b2(m)
        Etr = {x.name: f.exits_b2(x) for x in f.train}
        s = selo(m)
        h = hits(m.L_read, m.L) & s
        tab["reading"][t] = (int(h.sum()), int(s.sum()), 0.0)
        grains["reading"][t] = by_grain(m, s, h)
        for k in ("oracle", "census_h", "edge_h", "edge_cal_h", "net_w0", f"net_w{args.window}", "net_w24", "net_all"):
            ex = lambda x, k=k: (Et if x is m else Etr[x.name])[k]
            meas = lambda x, ex=ex: x.along(ex(x), selo(x))
            c = f.constant(selo, (lambda x: x.along(x.exit, selo(x))) if k.startswith("net") else meas)
            h = hits(np.nan_to_num(meas(m) + c, nan=-99.0), m.L) & s
            tab[k][t] = (int(h.sum()), int(s.sum()), c)
            grains[k][t] = by_grain(m, s, h)
    P("| method | " + " | ".join(f"{t} (c)" for t in folds) + " | pooled | vs the reading's own length |")
    P("|---|" + "---|" * (len(folds) + 2))
    for k in tab:
        cells = " | ".join(f"{tab[k][t][0]}/{tab[k][t][1]}" + ("" if k == "reading" else f" ({tab[k][t][2]:+.2f})")
                           for t in folds)
        tot = f"{sum(tab[k][t][0] for t in folds)}/{sum(tab[k][t][1] for t in folds)}"
        P(f"| {LABEL[k]} | {cells} | {tot} | {paired(pool(grains[k]), pool(grains['reading']))} |")
    res["older"] = {k: {t: tab[k][t] for t in folds} for k in tab}
    P("")

    # ------------------------------------------------------------------ the network's confidence
    key = f"w{args.window}"
    P(f"## the network's confidence (the pooled map's value at its exit, +/- {args.window} bins), held out\n")
    P("| confidence | traces (all) | 2D error median | within 2 px | young scored traces | length to the annotator's "
      "apex in tolerance |")
    P("|---|---|---|---|---|---|")
    conf, e2, yng, hit1 = [], [], [], []
    for t, f in folds.items():
        m = f.test
        nt = m.net(f.model)[key]
        c0 = f.constant(sel1, lambda x: np.hypot(*(x.exit - x.apex).T))
        conf.append(nt[:, 2])
        e2.append(np.hypot(*(nt[:, :2] - m.exit).T))
        yng.append(sel1(m))
        hit1.append(hits(np.nan_to_num(np.hypot(*(nt[:, :2] - m.apex).T) + c0, nan=-99.0), m.L))
    conf, e2, yng, hit1 = (np.concatenate(v) for v in (conf, e2, yng, hit1))
    for lo, hi in ((0.0, 0.05), (0.05, 0.15), (0.15, 0.3), (0.3, 0.5), (0.5, 1.01)):
        s = (conf >= lo) & (conf < hi)
        if s.any():
            P(f"| {lo:g} to {min(hi, 1):g} | {int(s.sum())} | {np.median(e2[s]):.2f} | "
              f"{100 * np.mean(e2[s] <= 2):.0f}% | "
              f"{int((s & yng).sum())} | {int((s & yng & hit1).sum())}/{int((s & yng).sum())} |")
    P(f"| no map (bin outside the maps) | {int(np.isnan(conf).sum())} | | | {int((np.isnan(conf) & yng).sum())} | |")
    (OUT / f"{args.out}_{args.prefix.strip('_')}.json").write_text(json.dumps(res, default=float))


if __name__ == "__main__":
    main()
