"""Settings of the whole-body follower (snake.CFG) scored on one movie, all followed in one pass over the bins.

    python -m prototypes.tipgraph.sweep MOVIE BASE [--stack STACK] [--grid NAME]

Per setting: the FULL traces after a hand-over (lengths and tips in tolerance: the base's stored reading, the
follower, either), and the official scores of the fused reading (rules "follow" and "max") against the base.
Tracks are kept in runs/research/tipgraph/<movie>/sweep_<BASE>_<grid>.pkl (name -> grain -> track) for choosing
between the two readings afterwards (select.py)."""
from __future__ import annotations

import json
import pickle
import sys
import time

from sparsetrack.evaluate import load, score

from .fuse import Setup
from .nodes import OUT

GRIDS = {
    "v1": {"v1": {}},
    "two": {  # the three repairs the first sweep's failures asked for, alone and together
        "v1": {},
        "arc6": {"arc_step": 6.0},
        "arc10": {"arc_step": 10.0},
        "stored": {"stored": True},
        "gap5": {"gap_hold": 5},
        "gap15": {"gap_hold": 15},
        "arc6_stored": {"arc_step": 6.0, "stored": True},
        "arc10_stored": {"arc_step": 10.0, "stored": True},
        "arc6_stored_gap5": {"arc_step": 6.0, "stored": True, "gap_hold": 5},
        "arc6_stored_gap15": {"arc_step": 6.0, "stored": True, "gap_hold": 15},
        "arc6_stored_noend": {"arc_step": 6.0, "stored": True, "end": False},
        "arc6_stored_turn35": {"arc_step": 6.0, "stored": True, "stored_turn": 35.0},
        "arc6_stored_corr4": {"arc_step": 6.0, "stored": True, "corridor": 4.0},
    },
    "one": {  # one option at a time around the first version
        "v1": {},
        "no_end": {"end": False},
        "no_back": {"back": 0.0},
        "no_over": {"over_gap": 0.0},
        "corr4": {"corridor": 4.0},
        "corr9": {"corridor": 9.0},
        "reach40": {"reach_max": 40.0},
        "reach25": {"reach_max": 25.0},
        "on2.5": {"on_trace": 2.5},
        "on5": {"on_trace": 5.0},
        "det_rel": {"det_rel": 0.2},
        "own": {"speed": "own"},
        "no_end_reach40": {"end": False, "reach_max": 40.0},
    },
}


def table(rows: list[dict]) -> str:
    a = [r for r in rows if r["after"]]
    n = lambda key: sum(bool(r[key]) for r in a)
    both = lambda p: sum(bool(r[p + "_len_ok"] and r[p + "_tip_ok"]) for r in a)
    long_ = [r for r in a if r["h"] >= 200]
    return (f"after hand-over n {len(a):2d}: lengths stored {n('old_len_ok'):2d} followed {n('new_len_ok'):2d} either "
            f"{sum(bool(r['old_len_ok'] or r['new_len_ok']) for r in a):2d} | tips {n('old_tip_ok'):2d} {n('new_tip_ok'):2d} | "
            f"l&t {both('old'):2d} {both('new'):2d} | >= 200 px (n {len(long_)}): {sum(bool(r['old_len_ok']) for r in long_)} "
            f"{sum(bool(r['new_len_ok']) for r in long_)}")


def main(movie: str, base: str, stk: str | None = None, grid: str = "one"):
    from prototypes.four_movies.bench import summary
    t0 = time.time()
    S = Setup(movie, base, stk)
    cfgs = GRIDS[grid]
    print(f"{movie} {base}: {len(S.gids)} scored grains, {len(S.hand)} handed over; {len(cfgs)} settings", flush=True)
    tr = S.follow(cfgs, progress=lambda b: print(f"   bin {b} ({time.time() - t0:.0f} s)", flush=True) if b % 100 == 0 else None)
    for d in tr.values():
        for t in d.values():
            if t is not None:
                t.pop("bodies", None)
    f = OUT / movie / f"sweep_{base}_{grid}.pkl"
    f.write_bytes(pickle.dumps({"cfgs": cfgs, "tracks": tr}))
    L_ = load(str(S.labels))
    lines = [f"{movie} {base}: {summary(score(L_, S.predd))}"]
    for name in cfgs:
        fo, mx = (score(L_, S.fused(tr[name], rule)) for rule in ("follow", "max"))
        lines.append(f"{name:>15} | {table(S.rows(tr[name]))} || fused follow: {summary(fo)} | max: {summary(mx)}")
    print("\n".join(lines), flush=True)
    (OUT / movie / f"sweep_{base}_{grid}.txt").write_text("\n".join(lines) + f"\n[{time.time() - t0:.0f} s]\n")


if __name__ == "__main__":
    a = list(sys.argv[1:])
    stk = a.pop(a.index("--stack") + 1) if "--stack" in a else None
    grid = a.pop(a.index("--grid") + 1) if "--grid" in a else "one"
    a = [x for x in a if x not in ("--stack", "--grid")]
    main(a[0], a[1], stk, grid)
