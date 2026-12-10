"""The tip-trajectory reader's settings on kept candidates: checked against the bench and asked what the candidates
could give at best, and tuned leave one movie out.

    python -m prototypes.four_movies.retune build MOVIE [--all] [GID ...]   # candidates of the grains the reader reads
    python -m prototypes.four_movies.retune check [MOVIE ...]               # the offline reading against bench v11
    python -m prototypes.four_movies.retune oracle [MOVIE ...]              # is the right tip among the candidates?
    python -m prototypes.four_movies.retune tune TAG [--n N] [--seed S] [--no-ld-all] [--workers K]
    python -m prototypes.four_movies.retune show TAG                        # a finished tuning's table again

``tune``: five searches at once, one per movie left out and one on all four; each starts at the shipped settings and
tries changes of its own best (``tip_trajectory/tune.py``'s moves, wider ranges). Every setting tried is read on all
grains, and each search takes it over if it is better on ITS training movies: objective = lengths within tolerance +
length-and-tip + onsets + half the soft count (``tally``). A fold's settings never see its movie; the networks whose
candidates they are tuned on did see that movie's traces (each movie's candidates come from networks without ITS
traces only: the strict version needs twelve more networks). Output runs/research/four_movies/retune/<TAG>.json.

A grain's candidates do not depend on the Viterbi's settings (``tiptraj.candidates``: 17 s a grain), the search over
them takes 60 ms. They are kept once per grain (runs/research/four_movies/cands/<movie>/<gid>.pkl: the candidates with
every body's middle-of-the-tube correction, the grain's drift, the learned exit at every bin), built as bench.py reads
the movie (the networks that never saw it, the drift of the reading named v11). ``reading`` is then ``tiptraj.read``
without its images: the search, the lengths along the tube's middle, young tubes from the learned exit, non-decreasing.
The exit is pooled from one pass over all bins (the reader's own pass covers the young bins only and cuts its chunks
there): a few readings differ from the bench's in the second decimal.

Only the grains the hybrid dispatch gives to the tip reader count (ld 3 of 28 grains, m2 23 of 24, m1 30 of 30, the
wild type 28 of 30); ``--all`` also keeps the others (ld: read by the change reader in the tracker).
"""
from __future__ import annotations

import json
import os
import pickle
import sys
import time

import numpy as np

from sparsetrack import exitpoint, tiptraj
from sparsetrack.analyze import Params
from sparsetrack.evaluate import interval_distance

from .bench import HELD_OUT, MOVIES, OUT, REPO, scored

# TT_CANDS names another set of kept candidates (cands_<name>), TT_MEMORY the map memory they are built with
CANDS = REPO / "runs/research/four_movies" / ("cands_" + os.environ["TT_CANDS"] if os.environ.get("TT_CANDS") else "cands")
MEMORY = int(os.environ.get("TT_MEMORY", "0"))
# TT_GUIDE: a pickle {grain: {bin: body in the grain's frame}} (prototypes/follow_tube ``auto``): the candidates are
# built with it as the reader's guide (its tip, the map beyond it and a corridor along it join each bin's candidates)
GUIDE = pickle.loads((REPO / os.environ["TT_GUIDE"]).read_bytes()) if os.environ.get("TT_GUIDE") else {}
RES = REPO / "runs/research/four_movies/retune"
PAD = 24   # px round the candidates' crop for the middle-of-the-tube correction


# ----------------------------------------------------------------------------- the kept candidates
def tip_read(movie: str) -> list[str]:
    """The scored grains bench v11 read with the tip reader."""
    lab = json.loads((REPO / MOVIES[movie][1]).read_text())
    pred = {g["id"]: g for g in json.loads((OUT / f"{movie}_v11" / "predictions.json").read_text())["grains"]}
    return [g for g in scored(lab) if g in pred and "reader:tiptraj" in pred[g]["flags"]]


def build(movie: str, ids: list[str] | None = None, every: bool = False) -> None:
    from .look_stall import setup
    cache, meta, R, prob, det, pred, census = setup(movie)
    rs, nb = int(meta.get("ref_start", 0)), int(meta["n_bins"])
    half = int(Params().tiptraj_half)
    net = exitpoint.load(REPO / HELD_OUT[movie]["young_exit_model"], "cpu")
    lab = json.loads((REPO / MOVIES[movie][1]).read_text())
    todo = ids or (scored(lab) if every else tip_read(movie))
    (CANDS / movie).mkdir(parents=True, exist_ok=True)
    for n, gid in enumerate(todo):
        f = CANDS / movie / f"{gid}.pkl"
        if f.exists() and "exit" in pickle.loads(f.read_bytes()):
            continue
        t0 = time.time()
        g = census[gid]
        drift = tiptraj.drift_per_bin(pred[gid], rs, nb)
        bins = tiptraj.candidates(R, prob, det, meta, g, drift, half, GUIDE.get(gid) or None, memory=MEMORY)
        t1 = time.time()
        H = half + PAD
        for b, B in bins.items():
            if not B["n"]:
                continue
            ix, iy = int(round(g["x"] + drift[b][0])), int(round(g["y"] + drift[b][1]))
            Pc = tiptraj._crop(prob.bins[b], ix, iy, H).astype(np.float32) / tiptraj.P_SCALE_MAP
            org = np.array([ix - H, iy - H], float)
            B["mid"] = np.array([tiptraj.mid_correction(bd + drift[b] - org, Pc) for bd in B["bodies"]], np.float32)
            B["bodies"] = [np.asarray(bd, np.float32) for bd in B["bodies"]]
        t2 = time.time()
        ex = exitpoint.track(R, meta, (g["x"], g["y"], g["r"]), drift, range(rs, nb), exitpoint.WINDOW, net)
        out = {"bins": bins, "drift": drift, "det_scale": float(det.scale()), "exit": ex,
               "grain": {k: float(g[k]) for k in ("x", "y", "r")}, "rs": rs, "nb": nb}
        f.write_bytes(pickle.dumps(out))
        print(f"{movie} {gid} ({n + 1}/{len(todo)}): candidates {t1 - t0:.0f} s, middles {t2 - t1:.0f} s, exit "
              f"{time.time() - t2:.0f} s, {f.stat().st_size / 1e6:.1f} MB", flush=True)


def load(movie: str, ids: list[str] | None = None) -> dict[str, dict]:
    out = {}
    for gid in ids or tip_read(movie):
        f = CANDS / movie / f"{gid}.pkl"
        if f.exists():
            out[gid] = pickle.loads(f.read_bytes())
    return out


# ----------------------------------------------------------------------------- one reading, and its score
def reading(C: dict, w: dict) -> dict:
    """``tiptraj.read`` on kept candidates: {"t0": the first bin with a tube (index from rs; None: none), "L": the
    lengths, "tips": (n, 2) the tip at every bin (grain frame; NaN before the first), "choice"}."""
    rs, nb, bins = C["rs"], C["nb"], C["bins"]
    choice, L = tiptraj.viterbi(bins, rs, nb, w, C["det_scale"] if w.get("det_norm") else 1.0)
    n = nb - rs
    tips = np.full((n, 2), np.nan)
    germ = np.flatnonzero(choice != -1)
    if not len(germ):
        return {"t0": None, "L": np.zeros(n), "tips": tips, "choice": choice}
    t0 = int(germ[0])
    last_mid, last_tip = 0.0, None
    for i, k in enumerate(choice):
        if k >= 0:
            B = bins[rs + i]
            last_mid, last_tip = float(B["mid"][k]), B["tips"][k]
        if k != -1:
            L[i] += last_mid
        if last_tip is not None:
            tips[i] = last_tip
    ex = C["exit"]
    young = np.flatnonzero((L > 0) & (L <= exitpoint.FADE) & np.isfinite(tips[:, 0]))
    if len(young) and len(ex["bins"]):
        at = np.asarray(ex["bins"]) - rs
        E, cf, tp = np.full((n, 2), np.nan), np.zeros(n), np.full((n, 2), np.nan)
        ok = young[np.isin(young, at)]
        idx = np.searchsorted(at, ok)
        E[ok], cf[ok], tp[ok] = ex["exit"][idx], ex["confidence"][idx], tips[ok]
        L = exitpoint.young_lengths(L, tp, (C["grain"]["x"], C["grain"]["y"]), E, cf)
    if w.get("iso", True):
        L[t0:] = tiptraj._isotonic(L[t0:])
    first = tips[np.flatnonzero(np.isfinite(tips[:, 0]))[0]]
    tips[~np.isfinite(tips[:, 0])] = first
    return {"t0": t0, "L": L, "tips": tips, "choice": choice}


def targets(movie: str, ids: list[str]) -> dict[str, dict]:
    """What the scorer asks of each grain (``evaluate.score``): its traces as (index of the reading's bin, state,
    length, the apex in the reading's frame or None) and its onset bracket."""
    lab = json.loads((REPO / MOVIES[movie][1]).read_text())
    meta = json.loads((REPO / MOVIES[movie][0] / "meta.json").read_text())
    pred = {g["id"]: g for g in json.loads((OUT / f"{movie}_v11" / "predictions.json").read_text())["grains"]}
    rs, nb, fpb = int(meta.get("ref_start", 0)), int(meta["n_bins"]), int(meta["frames_per_bin"])
    frames = np.array([b * fpb + fpb // 2 for b in range(rs, nb)])
    out = {}
    for gid in ids:
        L = lab["labels"].get(gid, {})
        rows = []
        for key, tr in sorted((L.get("traces") or {}).items(), key=lambda kv: int(kv[0])):
            if tr["state"] in ("burst", "unsure", "centre") or tr.get("contact"):
                continue
            frame = tr.get("source_frame") or int(key) * lab["frames_per_bin"] + lab["frames_per_bin"] // 2
            i = int(np.argmin(np.abs(frames - frame)))
            apex = None
            if tr["state"] == "full":
                d = pred[gid].get("drift") or {}
                if d.get("frames") and tr.get("path_xy_ref"):
                    dv = np.asarray(d["xy"][int(np.argmin(np.abs(np.asarray(d["frames"]) - frame)))], float)
                    apex = np.asarray(tr["path_xy_ref"][-1], float) - dv
                else:
                    a = (tr.get("path_xy_view") or tr.get("path_xy_ref") or [None])[-1]
                    apex = None if a is None else np.asarray(a, float)
            rows.append((i, tr["state"], float(tr.get("length_px") or 0.0), apex))
        on = L.get("onset") or {}
        out[gid] = {"traces": rows, "frames": frames,
                    "onset": (on.get("last_absent_frame"), on.get("first_visible_frame"))
                    if on.get("verdict") == "emerged_within" else None}
    return out


def marks(rd: dict, T: dict) -> dict:
    """One grain's reading against its labels: per full trace (error, annotator's length, tip error or None), the
    onset's distance from the annotator's bracket (None: not timed)."""
    full, absent, partial = [], [], []
    for i, state, h, apex in T["traces"]:
        m = float(rd["L"][i])
        if state == "no_tube":
            absent.append(m < 2.0)
        elif state == "full":
            te = None
            if apex is not None and m > 0:
                te = float(np.hypot(*(rd["tips"][i] - apex)))
            full.append((round(m, 2) - h, h, te))
        else:
            partial.append(m >= h - 2.0)
    on = None
    if T["onset"] is not None and rd["t0"] is not None and rd["t0"] > 0:
        on = interval_distance(float(T["frames"][rd["t0"]]), T["onset"][0], T["onset"][1])
    return {"full": full, "absent": absent, "partial": partial, "onset": on}


def tally(ms: list[dict]) -> dict:
    """Marks summed as the bench prints them, and a soft count of the lengths (1 at no error, 0 from three
    tolerances on) that tells near misses apart."""
    out = {"n": 0, "lengths": 0, "lt": 0, "onsets": 0, "n_on": 0, "soft": 0.0}
    for m in ms:
        for e, h, te in m["full"]:
            tol = max(2.0, 0.1 * h)
            hit = abs(e) <= tol
            out["n"] += 1
            out["lengths"] += hit
            out["lt"] += bool(hit and te is not None and te <= max(5.0, 0.1 * h))
            out["soft"] += max(0.0, 1.0 - abs(e) / (3.0 * tol))
        if m["onset"] is not None:
            out["n_on"] += 1
            out["onsets"] += abs(m["onset"]) <= 600.0
    return out


# ----------------------------------------------------------------------------- checks
def check(movies: list[str]) -> None:
    """The offline reading with the shipped settings against bench v11's own lengths."""
    w = tiptraj.weights(Params())
    for m in movies:
        ids = tip_read(m)
        Cs, T = load(m, ids), targets(m, ids)
        pred = {g["id"]: g for g in json.loads((OUT / f"{m}_v11" / "predictions.json").read_text())["grains"]}
        worst, ms, ref = [], [], []
        t0 = time.time()
        for gid in ids:
            if gid not in Cs:
                continue
            rd = reading(Cs[gid], w)
            ms.append(marks(rd, T[gid]))
            px = np.asarray(pred[gid]["length"]["px"], float)
            ref.append(marks({"L": px, "t0": None if pred[gid]["status"] == "no_emergence_by_end" else
                              int(np.flatnonzero(T[gid]["frames"] == pred[gid]["onset_frame"])[0]),
                              "tips": np.asarray(pred[gid]["tip"]["xy"], float) if pred[gid].get("tip") else
                              np.full((len(px), 2), np.nan)}, T[gid]))
            worst.append((float(np.abs(rd["L"] - px).max()), gid))
        a, b = tally(ms), tally(ref)
        worst.sort(reverse=True)
        print(f"{m}: {len(ms)} of {len(ids)} grains kept, {time.time() - t0:.1f} s | offline lengths {a['lengths']}/{a['n']} "
              f"l&t {a['lt']} onsets {a['onsets']}/{a['n_on']} | bench v11 on them {b['lengths']}/{b['n']} l&t {b['lt']} "
              f"onsets {b['onsets']}/{b['n_on']} | largest difference of a length series: "
              + ", ".join(f"{g} {d:.2f} px" for d, g in worst[:4]), flush=True)


def oracle(movies: list[str]) -> None:
    """What the candidates could give: per full trace, is there a candidate at that bin (or within 2 bins) whose tip
    is on the annotator's apex, and one whose length is right too. By the annotator's length."""
    w = tiptraj.weights(Params())
    classes = ((0, 15), (15, 60), (60, 200), (200, 1e9))
    for m in movies:
        ids = tip_read(m)
        Cs, T = load(m, ids), targets(m, ids)
        tab = {c: [0, 0, 0, 0, 0] for c in classes}   # n, read right, a tip there, a tip there with the right length, any length right
        for gid in ids:
            if gid not in Cs:
                continue
            C = Cs[gid]
            rd = reading(C, w)
            for i, state, h, apex in T[gid]["traces"]:
                if state != "full" or apex is None:
                    continue
                c = next(c for c in classes if c[0] <= h < c[1])
                tol, ttol = max(2.0, 0.1 * h), max(5.0, 0.1 * h)
                tab[c][0] += 1
                tab[c][1] += abs(round(float(rd["L"][i]), 2) - h) <= tol
                tip_ok = both = any_len = False
                for b in range(C["rs"] + i - 2, C["rs"] + i + 3):
                    B = C["bins"].get(b)
                    if not B or not B["n"]:
                        continue
                    Lc = tiptraj.lengths(B["F"], w) + B["mid"]
                    near = np.hypot(*(B["tips"] - apex).T) <= ttol
                    good = np.abs(Lc - h) <= tol
                    tip_ok |= bool(near.any())
                    both |= bool((near & good).any())
                    any_len |= bool(good.any())
                tab[c][2] += tip_ok
                tab[c][3] += both
                tab[c][4] += any_len
        print(f"{m}: " + " | ".join(f"{int(c[0])}-{'' if c[1] > 1e8 else int(c[1])} px: {v[0]} traces, read right {v[1]}, "
                                    f"a candidate's tip on the apex {v[2]}, and its length right {v[3]}"
                                    for c, v in tab.items() if v[0]), flush=True)


# ----------------------------------------------------------------------------- the search
SPACE = {  # name: (low, high); the settings not named keep the shipped values
    "c": (-2.5, 3.0), "theta": (-0.5, 1.5), "w_det": (0.0, 3.0), "w_sup": (0.0, 3.0), "w_gap": (0.0, 2.0),
    "w_ahead": (0.0, 1.0), "w_tan": (0.0, 2.0), "w_carry": (0.0, 0.5), "w_on": (0.0, 3.0), "l0": (5.0, 30.0),
    "vmax": (2.0, 10.0), "shrink": (0.5, 8.0), "w_shrink": (0.0, 1.5), "w_cons": (0.0, 1.5), "w_share": (0.0, 1.5),
    "cap_tip": (3.0, 20.0), "cap_share": (3.0, 20.0), "w_ext": (0.0, 1.0), "c_end": (-3.0, 3.0), "w_l0": (0.0, 3.0),
    "w_hold": (0.0, 1.5), "w_reacq": (0.0, 3.0), "cap_reacq": (4.0, 40.0), "edge_clip": (1.5, 7.0),
    "l0_max": (30.0, 120.0)}
FOLDS = ("ld", "m2", "m1", "wt", "none")   # the movie a search never sees


def move(rng, around: dict, scale: float) -> dict:
    p = dict(around)
    names = [k for k in SPACE if rng.random() < 0.3] or [str(rng.choice(list(SPACE)))]
    for k in names:
        lo, hi = SPACE[k]
        p[k] = float(np.clip(around[k] + rng.normal(0, scale * (hi - lo)), lo, hi))
    return p


def _worker(conn, jobs: list[tuple[str, str]]) -> None:
    Cs, Ts = {}, {}
    for m in sorted({m for m, _ in jobs}):
        ids = [g for mm, g in jobs if mm == m]
        Cs.update({(m, g): C for g, C in load(m, ids).items()})
        Ts.update({(m, g): T for g, T in targets(m, ids).items()})
    conn.send(sorted(Cs))
    while True:
        w = conn.recv()
        if w is None:
            return
        conn.send({k: marks(reading(C, w), Ts[k]) for k, C in Cs.items()})


class Readers:
    """All kept grains read under one setting, in ``k`` processes (each keeps its share of the candidates)."""

    def __init__(self, jobs: list[tuple[str, str]], k: int = 3):
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        sizes = sorted(((CANDS / m / f"{g}.pkl").stat().st_size, m, g) for m, g in jobs
                       if (CANDS / m / f"{g}.pkl").exists())
        self.procs = []
        for i in range(k):
            a, b = ctx.Pipe()
            pr = ctx.Process(target=_worker, args=(b, [(m, g) for _, m, g in sizes[::-1][i::k]]), daemon=True)
            pr.start()
            self.procs.append((pr, a))
        self.keys = sorted(key for _, a in self.procs for key in a.recv())

    def __call__(self, w: dict) -> dict:
        for _, a in self.procs:
            a.send(w)
        out = {}
        for _, a in self.procs:
            out.update(a.recv())
        return out

    def close(self) -> None:
        for pr, a in self.procs:
            a.send(None)
            pr.join(5)


def objective(t: dict) -> float:
    return t["lengths"] + t["lt"] + t["onsets"] + 0.5 * t["soft"]


def by_movie(ms: dict, movies, tip_only: bool = True, extra: set | None = None) -> dict:
    return tally([v for (m, g), v in ms.items() if m in movies and (not tip_only or (m, g) not in (extra or set()))])


def paired(a: dict, b: dict, keys: list, n: int = 2000, seed: int = 0) -> tuple[int, int, int]:
    """Lengths within tolerance, b less a, with a 95% bootstrap interval over grains."""
    d = np.array([tally([b[k]])["lengths"] - tally([a[k]])["lengths"] for k in keys])
    rng = np.random.default_rng(seed)
    bs = np.sort([d[rng.integers(0, len(d), len(d))].sum() for _ in range(n)]) if len(d) else np.zeros(1)
    return int(d.sum()), int(bs[int(0.025 * len(bs))]), int(bs[int(0.975 * len(bs)) - 1])


def table(doc: dict) -> str:
    lines = []
    for f in FOLDS:
        r = doc["folds"][f]
        test = (f"test {f}: lengths {r['test']['lengths']}/{r['test']['n']} (shipped {r['test0']['lengths']}; "
                f"{r['paired'][0]:+d}, {r['paired'][1]:+d}..{r['paired'][2]:+d}) l&t {r['test']['lt']} "
                f"({r['test0']['lt']}) onsets {r['test']['onsets']}/{r['test']['n_on']} ({r['test0']['onsets']})"
                if f != "none" else "all four movies in the tuning")
        lines.append(f"without {f}: tuning lengths {r['train']['lengths']}/{r['train']['n']} (shipped "
                     f"{r['train0']['lengths']}) l&t {r['train']['lt']} ({r['train0']['lt']}) onsets "
                     f"{r['train']['onsets']}/{r['train']['n_on']} ({r['train0']['onsets']}) | {test}")
    loo = [doc["folds"][f] for f in FOLDS if f != "none"]
    lines.append(f"left-out movies together: lengths {sum(r['test']['lengths'] for r in loo)}/"
                 f"{sum(r['test']['n'] for r in loo)} (shipped {sum(r['test0']['lengths'] for r in loo)}), onsets "
                 f"{sum(r['test']['onsets'] for r in loo)}/{sum(r['test']['n_on'] for r in loo)} (shipped "
                 f"{sum(r['test0']['onsets'] for r in loo)})")
    return "\n".join(lines)


def tune(tag: str, n: int = 2000, seed: int = 0, ld_all: bool = True, workers: int = 3) -> None:
    rng = np.random.default_rng(seed)
    jobs, extra = [], set()
    for m in MOVIES:
        tr = tip_read(m)
        jobs += [(m, g) for g in tr]
        if m == "ld" and ld_all:   # the sparse movie's other grains (the change reader's in the tracker): tuning only
            lab = json.loads((REPO / MOVIES[m][1]).read_text())
            more = [(m, g) for g in scored(lab) if g not in tr and (CANDS / m / f"{g}.pkl").exists()]
            jobs += more
            extra |= set(more)
    R = Readers(jobs, workers)
    keys = R.keys
    w0 = {**tiptraj.weights(Params()), "l0_max": 60.0}
    m0 = R(w0)
    train_of = {f: [k for k in keys if k[0] != f] for f in FOLDS}
    test_of = {f: [k for k in keys if k[0] == f and k not in extra] for f in FOLDS}
    J = lambda ms, ks: objective(tally([ms[k] for k in ks]))  # noqa: E731
    best = {f: (J(m0, train_of[f]), w0, m0) for f in FOLDS}
    RES.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print(f"{len(keys)} grains ({len(extra)} for tuning only), start: "
          + " ".join(f"{f} {best[f][0]:.1f}" for f in FOLDS), flush=True)
    for i in range(n):
        f = FOLDS[i % len(FOLDS)]
        scale = 0.25 if i < n // 4 else 0.15 if i < n // 2 else 0.08 if i < 3 * n // 4 else 0.04
        w = move(rng, best[f][1], scale)
        ms = R(w)
        for ff in FOLDS:
            j = J(ms, train_of[ff])
            if j > best[ff][0]:
                best[ff] = (j, w, ms)
                if ff == f or ff == "none":
                    t = tally([ms[k] for k in train_of[ff]])
                    print(f"[{i}] without {ff}: {j:.1f} lengths {t['lengths']}/{t['n']} l&t {t['lt']} onsets "
                          f"{t['onsets']}/{t['n_on']} ({time.time() - t0:.0f} s)", flush=True)
        if i % 100 == 99 or i == n - 1:
            doc = {"tag": tag, "n": i + 1, "seed": seed, "ld_all": ld_all, "shipped": w0, "folds": {}}
            for ff in FOLDS:
                j, w, ms = best[ff]
                doc["folds"][ff] = {
                    "weights": w, "objective": j,
                    "train": tally([ms[k] for k in train_of[ff]]), "train0": tally([m0[k] for k in train_of[ff]]),
                    "test": tally([ms[k] for k in test_of[ff]]), "test0": tally([m0[k] for k in test_of[ff]]),
                    "paired": paired(m0, ms, test_of[ff]),
                    "per_movie": {m: tally([ms[k] for k in keys if k[0] == m and k not in extra]) for m in MOVIES}}
            (RES / f"{tag}.json").write_text(json.dumps(doc, default=float))
    R.close()
    print(table(doc), flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    cmd, a = a[0], a[1:]
    if cmd == "tune":
        opt = lambda k, d: type(d)(a[a.index(k) + 1]) if k in a else d  # noqa: E731
        tune(a[0], opt("--n", 2000), opt("--seed", 0), "--no-ld-all" not in a, opt("--workers", 3))
        raise SystemExit
    if cmd == "show":
        print(table(json.loads((RES / f"{a[0]}.json").read_text())))
        raise SystemExit
    if cmd == "build":
        build(a[0], [x for x in a[1:] if not x.startswith("--")] or None, "--all" in a)
    elif cmd == "check":
        check(a or list(MOVIES))
    elif cmd == "oracle":
        oracle(a or list(MOVIES))
    else:
        raise SystemExit(__doc__)
