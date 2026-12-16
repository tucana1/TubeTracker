"""Follower, reader and crossing tracer side by side at every time, and the one growth story that runs through them.

    python -m prototypes.follow_tube.arbiter build MOVIE NET      # candidates: runs/research/follow_tube/arb_<movie>.pkl
    python -m prototypes.follow_tube.arbiter score [key=value ...]

The follower (told which tube, step by step) and the tracer (streamlines in one bin's tube map, straight through
crossings, started wherever the map leads away from the grain's rim) are wrong on different tubes: of the wild type's
53 traces of 40 px or more the follower has 32, one of the two 41. Which to believe is a matter of time: a tube's
length grows by a few px a bin; a tracer that runs on into a tube lying in line gains a hundred px at once, and a
follower that is stuck says the same length while no tip is seen there. ``build`` keeps, every STRIDE bins, what each
says: length, end, and how strongly the tip detector sees a tip at that end. ``choose`` is a dynamic programme over
them: at each time one candidate or none; a candidate earns ``base`` + its tip's strength; lengths may grow by at most
``vmax`` px a bin since the last one believed, shrink by at most ``slack``; the end must have moved no further than the
length says."""
from __future__ import annotations

import json
import math
import pickle
import sys
import time

import cv2
import numpy as np

from sparsetrack import tiptraj
from sparsetrack.tiptraj import _isotonic

from prototypes.four_movies.bench import HELD_OUT, MOVIES, OUT as BENCH, REPO
from prototypes.four_movies.retune import targets
from prototypes.tip_detector.common3 import Movie3

from .carry import HALF, Tracer, length
from .follow import OUT

STRIDE = 3
NETS = {"ld": "fol2_m2m1wt", "m2": "fol2_ldm1wt", "m1": "fol2_ldm2wt", "wt": "fol2_ldm2m1"}


def build(movie: str) -> None:
    mv, Tr = Movie3(movie), Tracer(movie)
    tag = f"auto_{movie}_{NETS[movie]}_s2_relay_across_tta4"
    S, B = json.loads((OUT / f"{tag}.json").read_text()), pickle.loads((OUT / f"{tag}.bodies.pkl").read_bytes())
    pred = {g["id"]: g for g in json.loads((BENCH / f"{movie}_v11" / "predictions.json").read_text())["grains"]}
    cen = {c["id"]: c for c in json.loads((REPO / MOVIES[movie][0] / "grains.json").read_text())["grains"]}
    det = tiptraj.DetMaps(REPO / HELD_OUT[movie]["tiptraj_det"])
    scale = det.scale()
    discs = np.zeros((mv.R.height, mv.R.width), np.uint8)
    for c in cen.values():
        cv2.circle(discs, (int(round(c["x"])), int(round(c["y"]))), int(math.ceil(c["r"] + 1)), 1, -1)

    def tip(b, e) -> float:
        m = det.tip(b)
        if m is None:
            return 0.0
        x, y = int(round(e[0] - 0.5)), int(round(e[1] - 0.5))
        w = m[max(y - 6, 0):y + 7, max(x - 6, 0):x + 7]
        return float(w.max()) / 250.0 / scale if w.size else 0.0
    out, t0 = {}, time.time()
    for gid in S:
        g, F, Rd = pred[gid], S[gid]["follower"], S[gid]["reader"]
        if not str(g["status"]).startswith("emerged") and not any(F):
            continue
        D = tiptraj.drift_per_bin(g, mv.rs, mv.nb + 1)
        r = float(cen.get(gid, {}).get("r") or 12.0)
        own = {b: np.asarray(v, float) for b, v in (B.get(gid) or {}).items()}
        rtips = np.asarray((g.get("tip") or {}).get("xy") or np.zeros((len(Rd), 2)), float)
        first = next((i for i, v in enumerate(F) if v > 0), 0) + mv.rs
        rows = {}
        for b in range(max(first, mv.rs + 8), mv.nb - 1, STRIDE):
            i = min(b - mv.rs, len(F) - 1)
            c = np.array([g["x"], g["y"]]) + D[b]
            cand = []
            ks = [k for k in own if abs(k - b) <= 1]
            if ks:
                e = own[ks[0]][-1] + D[b]
                cand.append(("follower", float(F[i]), e - D[b], tip(b, e), np.nan))
            if Rd[i] > 2 and i < len(rtips) and np.isfinite(rtips[i][0]):
                cand.append(("reader", float(Rd[i]), rtips[i], tip(b, rtips[i] + D[b]), np.nan))
            Tr.window(b, c)
            x0, y0 = Tr.org.astype(int)
            over = discs[y0:y0 + Tr.crop.shape[0], x0:x0 + Tr.crop.shape[1]].copy()
            for st, a, v in Tr.rim(b, c, r):
                p = Tr.run(b, c, st, a, over=over)
                L = 2.0 + length(p)
                if L >= 8:
                    edge = min(p[-1][0] - Tr.org[0], p[-1][1] - Tr.org[1], Tr.org[0] + Tr.crop.shape[1] - p[-1][0],
                               Tr.org[1] + Tr.crop.shape[0] - p[-1][1]) < 6
                    cand.append(("tracer", L, p[-1] - D[b], tip(b, p[-1]), -1.0 if edge else a))
            rows[b - mv.rs] = cand
        out[gid] = rows
        print(f"{movie} {gid}: {len(rows)} times, {sum(len(v) for v in rows.values())} candidates ({time.time() - t0:.0f} s)", flush=True)
    (OUT / f"arb_{movie}.pkl").write_bytes(pickle.dumps(out))


def support(movie: str) -> None:
    """Adds to the follower's and the reader's candidates the share of their drawn body that lies on the tube map
    (the tracer's lies on it by its making): {(grain, time): {"follower": share, "reader": share}}."""
    from sparsetrack.report import turned_path
    from sparsetrack.review import to_length
    mv, Tr = Movie3(movie), Tracer(movie)
    C = pickle.loads((OUT / f"arb_{movie}.pkl").read_bytes())
    B = pickle.loads((OUT / f"auto_{movie}_{NETS[movie]}_s2_relay_across_tta4.bodies.pkl").read_bytes())
    P = json.loads((BENCH / f"{movie}_v11" / "predictions.json").read_text())
    pred = {g["id"]: g for g in P["grains"]}
    out = {}
    for gid, rows in C.items():
        D = tiptraj.drift_per_bin(pred[gid], mv.rs, mv.nb + 1)
        r = float(pred[gid].get("r") or 12.0)
        for t, cand in rows.items():
            b = t + mv.rs
            M = cv2.dilate(np.asarray(Tr.P[b]), np.ones((5, 5), np.uint8)) if any(c[0] != "tracer" for c in cand) else None
            c0 = np.array([pred[gid]["x"], pred[gid]["y"]]) + D[b]
            for c in cand:
                if c[0] == "tracer":
                    continue
                if c[0] == "follower":
                    q = np.asarray(B[gid][min(B[gid], key=lambda k: abs(k - b))], float) + D[b]
                else:
                    q = turned_path(pred[gid], t, P)
                    q = to_length(q, c[1]) + D[b] if len(q) >= 2 else np.zeros((0, 2))
                q = tiptraj._resample(q, 2.0)[0] if len(q) >= 2 else q
                q = q[np.hypot(*(q - c0).T) > r + 2] if len(q) else q           # what lies outside the grain
                if len(q) < 3:
                    continue
                x = np.clip(np.round(q - 0.5).astype(int), 0, [M.shape[1] - 1, M.shape[0] - 1])
                out.setdefault((gid, t), {})[c[0]] = float((M[x[:, 1], x[:, 0]] >= 100).mean())
    (OUT / f"arbs_{movie}.pkl").write_bytes(pickle.dumps(out))


# how a candidate is paid and what a step may do
W = {"base": 0.15, "follower": 0.10, "reader": 0.0, "tracer": 0.0, "cap": 1.0, "vmax": 5.0, "slack": 6.0, "jump": 0.5,
     "switch": 0.15, "miss": 0.0, "on": 0.5, "apart": 10.0}


def choose(rows: dict[int, list], F: np.ndarray, w: dict, on: dict | None = None) -> np.ndarray:
    """The lengths over time of the best story through the candidates (``F``: the follower's, kept before the first)."""
    ts = sorted(rows)
    nodes = [(t, *c) for t in ts for c in rows[t]]
    if not nodes:
        return F
    T = np.array([n[0] for n in nodes], float)
    L = np.array([n[2] for n in nodes])
    E = np.array([n[3] for n in nodes], float)
    src = np.array([n[1] for n in nodes])
    pay = w["base"] + np.minimum(np.array([n[4] for n in nodes]), w["cap"]) + np.array([w[s] for s in src])
    if on is not None and w["on"]:                                        # a body that is not on a tube costs
        pay = pay - w["on"] * np.array([1.0 - on.get(n[0], {}).get(n[1], 1.0) for n in nodes])
    best, prev = np.full(len(nodes), -1e9), np.full(len(nodes), -1)
    start = L <= 40.0                                                     # a story begins with a short tube
    for k in range(len(nodes)):
        if start[k]:
            best[k] = pay[k]
        j = np.flatnonzero(T < T[k])
        if len(j):
            dt, dL = T[k] - T[j], L[k] - L[j]
            ok = (dL >= -w["slack"]) & (dL <= w["vmax"] * dt + 8.0)
            move = np.hypot(*(E[k] - E[j]).T)
            cost = w["jump"] * np.clip((move - np.abs(dL) - 8.0 - 0.3 * np.sqrt(dt)) / 10.0, 0, 4) + w["switch"] * (src[j] != src[k]) \
                + w["miss"] * (dt / STRIDE - 1)
            v = np.where(ok, best[j] - cost, -1e9) + pay[k]
            m = int(np.argmax(v))
            if v[m] > best[k]:
                best[k], prev[k] = v[m], j[m]
    k = int(np.argmax(best))
    if best[k] <= 0:
        return F
    way = []
    while k >= 0:
        way.append(k)
        k = prev[k]
    way = way[::-1]
    x, y = T[way], L[way]
    out = np.asarray(F, float).copy()
    n = np.arange(len(out))
    m = n >= x[0]
    out[m] = np.interp(n[m], x, y)
    out[m] = _isotonic(out[m])
    near = np.abs(out - F) <= w["apart"]          # one tube by both: the follower measures it better
    out = np.where(near, F, out)
    out[m] = _isotonic(out[m])
    return out


def marks(w: dict, movies=("ld", "m2", "m1", "wt"), show: bool = False):
    tot = {}
    for m in movies:
        C = pickle.loads((OUT / f"arb_{m}.pkl").read_bytes())
        S = json.loads((OUT / f"auto_{m}_{NETS[m]}_s2_relay_across_tta4.json").read_text())
        f = OUT / f"arbs_{m}.pkl"
        on = pickle.loads(f.read_bytes()) if f.exists() else None
        T = targets(m, list(S))
        t = np.zeros(4, int)
        for gid in S:
            F = np.asarray(S[gid]["follower"], float)
            G = choose(C[gid], F, w, None if on is None else {t_: on.get((gid, t_), {}) for t_ in C[gid]}) if gid in C else F
            for i, st, h, _ in T[gid]["traces"]:
                if st != "full":
                    continue
                tol = max(2.0, 0.1 * h)
                i = min(i, len(F) - 1)
                a, b = abs(F[i] - h) <= tol, abs(G[i] - h) <= tol
                ever = a or any(abs(c[1] - h) <= tol for c in C.get(gid, {}).get(min(C[gid], key=lambda k: abs(k - i)), [])) if gid in C else a
                t += [1, a, b, ever]
                if show and a != b:
                    print(f"   {m} {gid} {i}: annotator {h:.0f}, follower {F[i]:.0f}{'*' if a else ''}, chosen {G[i]:.0f}{'*' if b else ''}")
        tot[m] = t
    return tot


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build(sys.argv[2])
        support(sys.argv[2])
    elif sys.argv[1] == "support":
        support(sys.argv[2])
    else:
        w = {**W, **{k: float(v) for k, v in (a.split("=") for a in sys.argv[2:] if "=" in a)}}
        have = [m for m in ("ld", "m2", "m1", "wt") if (OUT / f"arb_{m}.pkl").exists()]
        for m, t in marks(w, have, show=True).items():
            print(f"{m}: {t[0]} traces, follower {t[1]}, chosen {t[2]}, one of the candidates {t[3]}")
