"""Is a follower reading more often right where differently set followers agree? (sweep.py's kept tracks)

    python -m prototypes.tipgraph.consensus MOVIE BASE GRID [GRID ...]

Per FULL trace after a hand-over: the followers' lengths over every setting of the grids, their median (the
consensus) and the share of settings within 10% of it (the agreement). Prints the hits of "consensus where the
agreement is >= tau, else the stored reading" for several tau, against the stored reading and the single settings."""
from __future__ import annotations

import pickle
import sys

import numpy as np

from .fuse import Setup
from .nodes import OUT


def table(movie: str, base: str, grids: list[str], verbose: bool = False):
    S = Setup(movie, base)
    tracks = {}
    for g in grids:
        z = pickle.loads((OUT / movie / f"sweep_{base}_{g}.pkl").read_bytes())
        tracks.update({f"{g}:{k}": v for k, v in z["tracks"].items()})
    per = {name: {(r["gid"], r["bin"]): r for r in S.rows(tr)} for name, tr in tracks.items()}
    keys = [k for k, r in next(iter(per.values())).items() if r["after"]]
    rows = []
    for k in keys:
        r0 = next(iter(per.values()))[k]
        Ls = np.array([per[n][k]["L_new"] for n in per])
        tips = np.array([per[n][k]["tip_new"] for n in per])
        med = float(np.median(Ls))
        rows.append(dict(key=k, h=r0["h"], stored=r0["L_old"], med=med, agree=float(np.mean(np.abs(Ls - med) <= 0.1 * max(med, 1.0))),
                         hit_share=float(np.mean(np.abs(Ls - r0["h"]) <= np.maximum(2.0, 0.1 * r0["h"]))),
                         tip_med=float(np.median(tips))))
    ok = lambda v, h: abs(v - h) <= max(2.0, 0.1 * h)
    n = len(rows)
    out = [f"{movie} {base}: {n} traces after a hand-over, {len(per)} settings | stored {sum(ok(r['stored'], r['h']) for r in rows)} | "
           f"consensus alone {sum(ok(r['med'], r['h']) for r in rows)} | single settings {min(sum(ok(per[m][k]['L_new'], per[m][k]['h']) for k in keys) for m in per)}"
           f"-{max(sum(ok(per[m][k]['L_new'], per[m][k]['h']) for k in keys) for m in per)}"]
    for tau in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
        use = [r["agree"] >= tau for r in rows]
        hits = sum(ok(r["med"] if u else r["stored"], r["h"]) for r, u in zip(rows, use))
        out.append(f"   agreement >= {tau:.1f}: consensus used for {sum(use):2d} (right for {sum(ok(r['med'], r['h']) for r, u in zip(rows, use) if u):2d}; stored "
                   f"right for {sum(ok(r['stored'], r['h']) for r, u in zip(rows, use) if u):2d} of those) -> {hits} hits")
    # the same, but only where the consensus reads a longer tube than the stored reading (a stuck stored reading)
    for tau in (0.5, 0.7, 0.9):
        use = [r["agree"] >= tau and r["med"] > 1.1 * r["stored"] for r in rows]
        hits = sum(ok(r["med"] if u else r["stored"], r["h"]) for r, u in zip(rows, use))
        out.append(f"   agreement >= {tau:.1f} and consensus > 1.1 x stored: used for {sum(use):2d} (right {sum(ok(r['med'], r['h']) for r, u in zip(rows, use) if u):2d}; "
                   f"stored right {sum(ok(r['stored'], r['h']) for r, u in zip(rows, use) if u):2d}) -> {hits} hits")
    print("\n".join(out), flush=True)
    if verbose:
        for r in sorted(rows, key=lambda r: r["key"]):
            print(f"     {r['key'][0]} b{r['key'][1]:>3} you {r['h']:6.1f} | stored {r['stored']:6.1f} {'ok' if ok(r['stored'], r['h']) else '  '} | consensus "
                  f"{r['med']:6.1f} {'ok' if ok(r['med'], r['h']) else '  '} agreement {r['agree']:.2f} right in {r['hit_share']:.2f} of settings")
    return rows


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if x != "-v"]
    table(a[0], a[1], a[2:], "-v" in sys.argv)
