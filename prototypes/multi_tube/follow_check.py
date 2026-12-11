"""Does the follower confirm a tube the multi-tube screen counted?

The screen (detect.py) flags 13 grains of the four real movies as having more than one own tube, and none is a
convincing second tube (audit_real.json): rim marks and docked bodies, grains that moved, foreign tubes. The follower
(sparsetrack/follow.py) is told a tube's body and marks where that tube's growing tip is; a rim mark has no growing
tip. So: start the follower on a counted tube where the screen first reads it 15 px long, let it run ``BINS`` bins,
and see whether it answers (the strength of its tip) and whether the tube grows.

Real data on both sides: the tubes of the grains the screen counts ONE tube on (real first tubes, the positives:
what a check must not refuse) against every tube of the 13 flagged grains (with the audit's class).
Each movie is followed by the network that never saw it (runs/research/follow_tube/fol2_<the other three>.pt).

    python -m prototypes.multi_tube.follow_check [--movies ld m2 m1 wt] [--per-movie 30]
    python -m prototypes.multi_tube.follow_check --cache runs/sparsetrack/<movie>/cache

The first writes runs/research/multi_tube/follow_check.json and prints the table. The second checks the flagged
grains of any movie the screen has read (run_real --cache), with the shipped follower, and lists which stay flagged
(real/<movie>_follow_check.json).

Result (10 Dec 2026, the frozen screen's 13 flagged grains; rule: the follower answers in >= 30% of its steps and the
tube grows >= 5 px in 40 bins): 110 of 120 real first tubes pass; 5 of the 13 flagged grains keep two passing tubes
(with tip support >= 0.5 as well: 3 of 13, and 105 of 120 first tubes). The first tubes refused are slow ones."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from prototypes.four_movies.bench import MOVIES  # noqa: E402
from sparsetrack import follow, stack, tiptraj  # noqa: E402
from sparsetrack.render import Renderer  # noqa: E402
from sparsetrack.routes import cut  # noqa: E402

OUT = REPO / "runs/research/multi_tube"
FOLD = {"ld": "fol2_m2m1wt", "m2": "fol2_ldm1wt", "m1": "fol2_ldm2wt", "wt": "fol2_ldm2m1"}
START_PX, BINS = 15.0, 40
ANSWERED, GREW, TIP = 0.3, 5.0, 0.5      # the rule (set on a 4-point grid on the 13 flagged grains: not held out)


def passes(row: dict) -> tuple[bool, bool]:
    """(the follower confirms the tube, the tip detector supported it while it grew its first 25 px)."""
    c = row.get("check")
    return (bool(c) and c["answered"] >= ANSWERED and c["grew_px"] >= GREW,
            row.get("tip_support") is not None and row["tip_support"] >= TIP)


def drift_of(doc: dict, gid: str, rs: int, nb: int) -> np.ndarray:
    """(nb + 1, 2): where the grain is at every bin, less its census place (0 before the reference bin; a grain
    that was lost stays where it was last seen)."""
    d = np.array([[np.nan if v is None else v for v in row] for row in doc[gid]["xy"]], float)
    for k in range(1, len(d)):
        if not np.isfinite(d[k]).all():
            d[k] = d[k - 1]
    d = np.nan_to_num(d)
    full = np.zeros((nb + 1, 2))
    full[rs:rs + len(d)] = d[: nb + 1 - rs]
    full[rs + len(d):] = d[-1] if len(d) else 0.0
    return full


def check(F: follow.Follower, tube: dict, drift: np.ndarray, rs: int, start_px: float = START_PX, bins: int = BINS):
    """The follower on one counted tube: None where it cannot be started, else {"from_bin", "from_px", "bins",
    "answered" (share of steps with a tip at 0.3 or over), "strength" (median), "grew_px", "screen_grew_px"}."""
    L = np.asarray(tube["length_px"], float)
    line = np.asarray(tube.get("line_xy") or [], float).reshape(-1, 2)
    ok = np.flatnonzero(L >= start_px)
    if not len(ok) or len(line) < 2:
        return None
    t0 = int(ok[0])
    b0 = max(rs + t0, F.first)
    end = min(b0 + bins, F.last)
    if end - b0 < 10:
        return None
    L0 = float(L[min(b0 - rs, len(L) - 1)])
    path = cut(tiptraj._resample(line, 2.0)[0], L0)
    if len(path) < 2:
        return None
    r = F.run(b0, path + drift[b0], L0, end, drift)
    s = np.asarray(r["strength"], float)
    return {"from_bin": b0, "from_px": round(L0, 1), "bins": int(end - b0), "answered": round(float((s >= 0.3).mean()), 3),
            "strength": round(float(np.median(s)), 3), "grew_px": round(float(r["px"][-1] - L0), 1),
            "screen_grew_px": round(float(L[min(end - rs, len(L) - 1)] - L0), 1)}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--movies", nargs="*", default=["ld", "m2", "m1", "wt"])
    ap.add_argument("--per-movie", type=int, default=30)
    ap.add_argument("--cache", help="the cache of a movie the screen has read with run_real --cache: its flagged "
                                    "grains only, the shipped follower")
    a = ap.parse_args(argv)
    if a.cache:
        return one_movie(Path(a.cache))
    audit = json.loads((Path(__file__).parent / "audit_real.json").read_text())["grains"]
    out_file = OUT / "follow_check.json"
    rows = json.loads(out_file.read_text()) if out_file.exists() else []
    done = {(r["movie"], r["grain"], r["k"]) for r in rows}
    for m in a.movies:
        doc = json.loads((OUT / "real" / f"{m}.json").read_text())
        drifts = json.loads((OUT / "drift" / f"{m}.json").read_text())
        bins, meta = stack.load(REPO / MOVIES[m][0])
        rs, nb = int(meta.get("ref_start", 0)), int(meta["n_bins"])
        F = follow.Follower(Renderer(bins, meta), meta, follow.load(REPO / "runs/research/follow_tube" / f"{FOLD[m]}.pt", "cpu"))
        flagged = [g for g in doc["grains"] if g["n_tubes"] >= 2]
        single = [g for g in doc["grains"] if g["n_tubes"] == 1 and g["id"] in drifts]
        single = [single[int(i)] for i in np.linspace(0, len(single) - 1, min(a.per_movie, len(single))).round()] if single else []
        t0 = time.time()
        for g in flagged + single:
            if g["id"] not in drifts:
                continue
            drift = drift_of(drifts, g["id"], rs, nb)
            for n, tube in enumerate(g["tubes"]):
                if (m, g["id"], tube["k"]) in done:
                    continue
                r = check(F, tube, drift, rs)
                rows.append({"movie": m, "grain": g["id"], "k": tube["k"], "order": n, "n_tubes": g["n_tubes"],
                             "audit": (audit.get(m, {}).get(g["id"]) or {}).get("class"), "final_px": tube["final_px"],
                             "tip_support": tube.get("tip_support"), "check": r})
                out_file.write_text(json.dumps(rows, indent=0))
        print(f"{m}: {len(flagged)} flagged, {len(single)} one-tube grains ({time.time() - t0:.0f} s)", flush=True)
    table(rows)


def one_movie(cache: Path) -> None:
    cache = cache if cache.is_absolute() else REPO / cache
    name = cache.parent.name
    doc = json.loads((OUT / "real" / f"{name}.json").read_text())
    drifts = json.loads((OUT / "drift" / f"{name}.json").read_text())
    flagged = [g for g in doc["grains"] if g["n_tubes"] >= 2 and g["id"] in drifts]
    rows = []
    if flagged:
        bins, meta = stack.load(cache)
        rs, nb = int(meta.get("ref_start", 0)), int(meta["n_bins"])
        F = follow.Follower(Renderer(bins, meta), meta, follow.load(follow.MODEL, "cpu"))
        for g in flagged:
            drift = drift_of(drifts, g["id"], rs, nb)
            for n, tube in enumerate(g["tubes"]):
                rows.append({"movie": name, "grain": g["id"], "k": tube["k"], "order": n, "n_tubes": g["n_tubes"],
                             "final_px": tube["final_px"], "tip_support": tube.get("tip_support"),
                             "check": check(F, tube, drift, rs)})
    (OUT / "real" / f"{name}_follow_check.json").write_text(json.dumps(rows, indent=0))
    by = {}
    for r in rows:
        by.setdefault(r["grain"], []).append(passes(r))
    both = [g for g, v in by.items() if sum(f and t for f, t in v) >= 2]
    fol = [g for g, v in by.items() if sum(f for f, _ in v) >= 2 and g not in both]
    print(f"{name}: {len(by)} grains flagged by the screen; two or more tubes confirmed by the follower and the tip "
          f"detector: {', '.join(both) or 'none'}; by the follower only: {', '.join(fol) or 'none'}; "
          f"the rest ({len(by) - len(both) - len(fol)}) have at most one tube the follower confirms (rim marks and "
          f"tubes that do not grow are refused; so are slow real tubes: about one real tube in ten)", flush=True)
    for r in rows:
        c, (f, t) = r["check"], passes(r)
        print(f"   {r['grain']} tube {r['order'] + 1} of {r['n_tubes']}: final {r['final_px']:.0f} px | follower "
              f"{'confirms' if f else 'does not confirm'}" + ("" if not c else f" (answered {c['answered']:.2f}, grew {c['grew_px']:+.1f} px "
              f"in {c['bins']} bins from bin {c['from_bin']})") + f" | tip support {r['tip_support']}", flush=True)


def table(rows: list[dict]) -> None:
    pos = [r for r in rows if r["n_tubes"] == 1 and r["check"]]
    cand = [r for r in rows if r["n_tubes"] >= 2]
    print(f"\none-tube grains' tubes followed: {len(pos)} (not startable: {sum(1 for r in rows if r['n_tubes'] == 1 and not r['check'])})")
    a = np.array([r["check"]["answered"] for r in pos])
    g = np.array([r["check"]["grew_px"] for r in pos])
    for q in (0.05, 0.1, 0.25, 0.5):
        print(f"   {int(q * 100)}th percentile: answered {np.quantile(a, q):.2f}, grew {np.quantile(g, q):.1f} px")
    for ta, tg in ((0.2, 3.0), (0.3, 5.0), (0.5, 5.0), (0.5, 10.0)):
        keep = lambda r: r["check"] and r["check"]["answered"] >= ta and r["check"]["grew_px"] >= tg  # noqa: E731
        fl = {}
        for r in cand:
            fl.setdefault((r["movie"], r["grain"]), []).append(bool(keep(r)))
        print(f"   rule answered >= {ta} and grew >= {tg} px: one-tube tubes kept {sum(keep(r) for r in pos)}/{len(pos)} | "
              f"flagged grains still with two confirmed tubes {sum(sum(v) >= 2 for v in fl.values())}/{len(fl)}")
    print("\nthe flagged grains' tubes:")
    for r in sorted(cand, key=lambda r: (r["movie"], r["grain"], r["order"])):
        c = r["check"]
        print(f"   {r['movie']} {r['grain']} ({r['audit']}) tube {r['order'] + 1} of {r['n_tubes']}: final {r['final_px']:.0f} px, tip support "
              f"{r['tip_support']} | " + ("not startable" if not c else f"from bin {c['from_bin']} at {c['from_px']} px over {c['bins']} bins: answered "
                                          f"{c['answered']:.2f}, strength {c['strength']:.2f}, grew {c['grew_px']:+.1f} px (screen {c['screen_grew_px']:+.1f})"))


if __name__ == "__main__":
    main()
