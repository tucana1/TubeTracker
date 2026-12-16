"""``sparsetrack.crossing`` on the kept held-out follower readings, quickly (a few minutes for all four movies).

    python -m prototypes.follow_tube.settle build NAME [crossing.CONSTANT=value ...]     # candidates of every grain
    python -m prototypes.follow_tube.settle score NAME [weight=value ...]                # the story through them, scored"""
from __future__ import annotations

import json
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from sparsetrack import crossing as X, stack, tiptraj
from sparsetrack.render import Renderer
from sparsetrack.report import turned_path
from sparsetrack.review import to_length

from prototypes.four_movies.bench import HELD_OUT, MOVIES, OUT as BENCH, REPO
from prototypes.four_movies.retune import targets

from .arbiter import NETS
from .follow import OUT

ORDER = ("ld", "m2", "m1", "wt")


def one(job):
    """One movie's grains: {gid: (times, candidates)} with the constants given."""
    movie, part, parts, const = job
    for k, v in const.items():
        setattr(X, k, type(getattr(X, k))(v))
    cache = REPO / MOVIES[movie][0]
    meta = json.loads((cache / "meta.json").read_text())
    rs, nb = int(meta.get("ref_start", 0)), int(meta["n_bins"])
    prob = Renderer(*stack.load(cache / f"prob_{HELD_OUT[movie]['model'].split('/')[-1][:-3]}"))
    det = tiptraj.DetMaps(REPO / HELD_OUT[movie]["tiptraj_det"])
    tag = f"auto_{movie}_{NETS[movie]}_s2_relay_across_tta4"
    S, B = json.loads((OUT / f"{tag}.json").read_text()), pickle.loads((OUT / f"{tag}.bodies.pkl").read_bytes())
    P = json.loads((BENCH / f"{movie}_v11" / "predictions.json").read_text())
    pred, lab = {g["id"]: g for g in P["grains"]}, json.loads((REPO / MOVIES[movie][1]).read_text())
    physical = [g for g in lab["grains"].values() if g.get("exclude_reason") != "not_a_grain"]
    out, kept = {}, []
    real = X.choose
    X.choose = lambda t, c, w=None: kept.append((t, c)) or []          # only the candidates are wanted here
    for gid in sorted(S)[part::parts]:
        g, F, Rd = pred[gid], np.asarray(S[gid]["follower"], float), np.asarray(S[gid]["reader"], float)
        if not str(g["status"]).startswith("emerged") or not F.any():
            continue
        D = tiptraj.drift_per_bin(g, rs, nb + 1)
        tips = np.asarray((g.get("tip") or {}).get("xy") or np.full((len(Rd), 2), np.nan), float)

        def line(t, g=g, Rd=Rd):
            q = turned_path(g, t, P)
            return to_length(q, float(Rd[t])) if len(q) >= 2 else None
        kept.clear()
        X.settle(F, max(int(np.flatnonzero(F > 0)[0]), 8), {"px": Rd, "tips": tips, "line": line},
                 {b - rs: v for b, v in (B.get(gid) or {}).items()}, prob, det, det.scale(), g, D, rs, nb - 1,
                 [o for o in physical if o["id"] != gid])
        if kept:
            out[gid] = kept[0]
    X.choose = real
    return movie, out


def build(name: str, const: dict) -> None:
    t0 = time.time()
    jobs = [(m, p, 2, const) for m in ("wt", "m1", "m2", "ld") for p in range(2)]
    all_ = {m: {} for m in ORDER}
    with ProcessPoolExecutor(4) as ex:
        for m, o in ex.map(one, jobs):
            all_[m].update(o)
    (OUT / f"settle_{name}.pkl").write_bytes(pickle.dumps(all_))
    print(f"{name}: {sum(len(v) for v in all_.values())} grains in {time.time() - t0:.0f} s")


def story(F: np.ndarray, times, cands, w: dict) -> np.ndarray:
    from sparsetrack.tiptraj import _isotonic
    w = {**X.W, **w}
    s = X.choose(times, cands, w)
    if not s:
        return F
    n = np.arange(len(F))
    m = n >= s[0][0]
    new = F.copy()
    new[m] = np.interp(n[m], [t for t, _ in s], [c["L"] for _, c in s])
    new[m] = _isotonic(new[m])
    out = np.where((np.abs(new - F) > w["apart"]) & X.in_trouble(times, cands, len(F), w), new, F)
    out[m] = _isotonic(out[m])
    return out


_T: dict = {}
ERR: dict = {}       # {movie: [(length, error before, error after)]} of the last scoring


def score(name: str, w: dict, show: bool = False) -> dict:
    C = pickle.loads((OUT / f"settle_{name}.pkl").read_bytes())
    res = {}
    ERR.clear()
    for m in ORDER:
        S = json.loads((OUT / f"auto_{m}_{NETS[m]}_s2_relay_across_tta4.json").read_text())
        if m not in _T:
            _T[m] = targets(m, list(S))
        t = np.zeros(4, int)
        for gid in S:
            F = np.asarray(S[gid]["follower"], float)
            G = story(F, *C[m][gid], w) if gid in C[m] else F
            for i, st, h, _ in _T[m][gid]["traces"]:
                if st != "full":
                    continue
                i, tol = min(i, len(F) - 1), max(2.0, 0.1 * h)
                a, b = abs(F[i] - h) <= tol, abs(G[i] - h) <= tol
                near = C[m][gid][1][int(np.argmin(np.abs(C[m][gid][0] - i)))] if gid in C[m] else []
                ERR.setdefault(m, []).append((h, abs(F[i] - h), abs(G[i] - h)))
                t += [1, a, b, a or any(abs(c["L"] - h) <= tol for c in near)]
                if show and a != b:
                    print(f"   {m} {gid} {i}: annotator {h:.0f}, follower {F[i]:.0f}{'*' if a else ''}, settled {G[i]:.0f}{'*' if b else ''}")
        res[m] = t
    return res


def line(r: dict) -> str:
    return " ".join(f"{m} {t[1]}->{t[2]}" for m, t in r.items()) + \
        f" | all {sum(t[1] for t in r.values())} -> {sum(t[2] for t in r.values())} (ceiling {sum(t[3] for t in r.values())})" + \
        " | mean error px " + " ".join(f"{m} {np.mean([e[1] for e in v]):.1f}->{np.mean([e[2] for e in v]):.1f}" for m, v in ERR.items())


if __name__ == "__main__":
    kv = {k: float(v) for k, v in (a.split("=") for a in sys.argv[3:] if "=" in a)}
    if sys.argv[1] == "build":
        build(sys.argv[2], kv)
    else:
        print(sys.argv[2], line(score(sys.argv[2], kv, show=True)))
