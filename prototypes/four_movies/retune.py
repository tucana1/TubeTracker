"""The tip-trajectory reader's settings on kept candidates: checked against the bench and asked what the candidates
could give at best. Work in progress (3 Dec 2026): ``build`` has run; ``check`` and ``oracle`` have not been run yet;
the leave-one-movie-out tuner these are for is not written.

    python -m prototypes.four_movies.retune build MOVIE [--all] [GID ...]   # candidates of the grains the reader reads
    python -m prototypes.four_movies.retune check [MOVIE ...]               # the offline reading against bench v11
    python -m prototypes.four_movies.retune oracle [MOVIE ...]              # is the right tip among the candidates?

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
import pickle
import sys
import time

import numpy as np

from sparsetrack import exitpoint, tiptraj
from sparsetrack.analyze import Params
from sparsetrack.evaluate import interval_distance

from .bench import HELD_OUT, MOVIES, OUT, REPO, scored

CANDS = REPO / "runs/research/four_movies/cands"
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
        bins = tiptraj.candidates(R, prob, det, meta, g, drift, half)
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


if __name__ == "__main__":
    a = sys.argv[1:]
    cmd, a = a[0], a[1:]
    if cmd == "build":
        build(a[0], [x for x in a[1:] if not x.startswith("--")] or None, "--all" in a)
    elif cmd == "check":
        check(a or list(MOVIES))
    elif cmd == "oracle":
        oracle(a or list(MOVIES))
    else:
        raise SystemExit(__doc__)
