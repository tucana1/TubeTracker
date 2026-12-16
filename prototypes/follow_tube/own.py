"""A tip has one owner: grains whose follower leapt onto another tube's tip are followed again, that tip not theirs.

    python -m prototypes.follow_tube.own MOVIE --net NAME [--tta 4]     # needs `auto ... --relay` of the same net

Each grain is followed by itself, so in a crowded field two followers can end on one tip; one of them is then wrong.
Who came how tells them apart: the owner's end has moved 0-5 px a step, the other's has leapt (16-170 px in every
case seen on the wild type and movie 1). ``intruders``: pairs whose ends are within NEAR px for at least STAY steps;
the one that leapt by more than LEAP px (and further than the other) as that began. They are followed again with the
ends of all other tubes (except where those are intruders themselves) closed to leaps - from the network's answer and
from the reader's reading the relay would take over."""
from __future__ import annotations

import argparse
import json
import pickle

import numpy as np

from sparsetrack import tiptraj
from sparsetrack.report import turned_path
from sparsetrack.review import to_length

from prototypes.four_movies.bench import OUT as BENCH, scored
from prototypes.four_movies.retune import targets
from prototypes.tip_detector.common3 import Movie3

from . import follow as F

STAY = 5


def intruders(tips: dict[str, dict[int, np.ndarray]]) -> dict[str, tuple[int, str]]:
    """{grain: (bin it leapt, onto whose tip)} from the followed ends (reference coordinates) at every step."""
    out = {}
    gs = sorted(tips)
    for i, a in enumerate(gs):
        for b in gs[i + 1:]:
            ks = sorted(set(tips[a]) & set(tips[b]))
            near = [k for k in ks if np.hypot(*(tips[a][k] - tips[b][k])) <= F.NEAR]
            if len(near) < STAY:
                continue

            def leap(g):                                   # the longest move up to the step they met
                kk = [k for k in sorted(tips[g]) if k <= near[0]][-3:]
                return max((float(np.hypot(*(tips[g][y] - tips[g][x]))) for x, y in zip(kk, kk[1:])), default=0.0)
            la, lb = leap(a), leap(b)
            if max(la, lb) <= F.LEAP:
                continue
            g, o = (a, b) if la > lb else (b, a)
            if g not in out or near[0] < out[g][0]:
                out[g] = (near[0], o)
    return out


def main(movie: str, name: str, tta: int, log=print) -> None:
    F.SNAP, F.TTA = "across", tta
    tag = f"auto_{movie}_{name}_s2_relay_across" + (f"_tta{tta}" if tta > 1 else "")
    S = json.loads((F.OUT / f"{tag}.json").read_text())
    B = pickle.loads((F.OUT / f"{tag}.bodies.pkl").read_bytes())
    net, mv = F.load(name), Movie3(movie)
    P = json.loads((BENCH / f"{movie}_v11" / "predictions.json").read_text())
    pred = {g["id"]: g for g in P["grains"]}
    rs, nb = mv.rs, mv.nb
    D = {g: tiptraj.drift_per_bin(pred[g], rs, nb + 1) for g in B if B[g]}
    tips = {g: {b: np.asarray(v[-1], float) + D[g][b] for b, v in B[g].items()} for g in D}
    bad = intruders(tips)
    log(f"{movie}: {len(bad)} of {len(tips)} followed grains leapt onto another's tip: "
        + ", ".join(f"{g} (b{k}, {o}'s)" for g, (k, o) in sorted(bad.items())), flush=True)
    for gid in sorted(bad):
        g = pred[gid]
        px = np.asarray(g["length"]["px"], float)
        drift = D[gid]
        t0 = max(int(np.flatnonzero(px >= 25.0)[0]), mv.lo - rs)

        def other(b):
            t = b - rs
            if not 0 <= t < len(px) or px[t] < 25.0:
                return None
            q = turned_path(g, t, P)
            return (to_length(q, float(px[t])) + drift[b], float(px[t])) if len(q) >= 2 else None

        def taken(b):
            return [tips[o][b] for o in tips if o != gid and b in tips[o] and not (o in bad and b >= bad[o][0])]
        hist, _ = F.follow(net, mv, gid, rs + t0, to_length(turned_path(g, t0, P), float(px[t0])) + drift[rs + t0],
                           float(px[t0]), mv.hi, 2, 0.3, 1.0, off=drift, keep={}, relay=other, taken=taken)
        hb, hl = np.array([h[0] for h in hist]) - rs, np.array([h[1] for h in hist])
        L = px.copy()
        for t in range(t0 + 1, len(px)):
            L[t] = hl[min(int(np.searchsorted(hb, t)), len(hl) - 1)]
        S[gid]["owned"] = L.tolist()
    T = targets(movie, scored(mv.L))
    n = a = c = 0
    for gid, v in S.items():
        for i, st, h, _ in T[gid]["traces"]:
            if st != "full":
                continue
            tol = max(2.0, 0.1 * h)
            x, y = (np.asarray(v[k])[min(i, len(v["follower"]) - 1)] for k in ("follower", "owned" if "owned" in v else "follower"))
            n, a, c = n + 1, a + (abs(x - h) <= tol), c + (abs(y - h) <= tol)
            if abs(x - y) > 2:
                log(f"  {gid} b{rs + i}: annotator {h:.0f}, followed {x:.0f}{'*' if abs(x - h) <= tol else ''}, "
                    f"tip given back {y:.0f}{'*' if abs(y - h) <= tol else ''}")
    log(f"{movie}: {n} traces, lengths within tolerance {a} -> {c}", flush=True)
    (F.OUT / f"{tag}_own.json").write_text(json.dumps(S))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("movie")
    ap.add_argument("--net", required=True)
    ap.add_argument("--tta", type=int, default=4)
    a = ap.parse_args()
    main(a.movie, a.net, a.tta)
