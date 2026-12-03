"""Does the exit response give an onset? (optional question 5 of the study; README.md)

    python -m prototypes.exit_point.onset [--prefix exit_]

Per labelled grain the held-out network's own answer at every bin (``series_<model>__<movie>.npz`` from collect.py):
``pk`` the strongest response within r + 10 px of the grain at that bin, ``at`` the response where the exit is once
every bin is pooled. The onset is the first bin from which the response "stays high": the running median over SMOOTH
bins is >= tau at that bin and at >= 80% of the next ``hold`` bins. Two settings of (tau, hold):

- fixed beforehand (``FIXED``), nothing chosen on any movie;
- chosen for each held-out movie on the OTHER three movies' held-out responses (most onset hits there). Their networks
  did see the held-out movie's traces in training, so this choice is not strictly blind to it (its onset labels never
  enter); a strictly clean choice would need each fold's network run on its own training movies (in-sample responses).

Scored as ``sparsetrack.evaluate.score`` scores onsets: grains the annotator saw emerge during the movie (isolated, not
excluded), the bin-centre frame of the onset bin against the human bracket (last absent, first visible], a hit within
600 frames; compared per grain with the stored reading's onsets (collect.READINGS; paired bootstrap over grains).
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from sparsetrack.evaluate import interval_distance, score

from .collect import READINGS
from .common import NAMES, OUT, REPO, Mov, boot_sum, fold_name

SMOOTH = 5
FIXED = (0.2, 8)
TAUS = (0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5)
HOLDS = (4, 8, 16)


def first_stay(v: np.ndarray, tau: float, hold: int) -> int | None:
    """Index of the first sample from which the smoothed response stays >= tau (>= 80% of the next ``hold``)."""
    pad = np.pad(v, SMOOTH // 2, mode="edge")
    s = np.array([np.median(pad[i:i + SMOOTH]) for i in range(len(v))])
    ok = s >= tau
    for i in np.flatnonzero(ok):
        nxt = ok[i:i + hold]
        if len(nxt) >= min(hold, 3) and nxt.mean() >= 0.8:
            return int(i)
    return None


def grains(mv: Mov) -> list[tuple[str, dict]]:
    return [(g, mv.labels[g]["onset"]) for g in sorted(mv.labels) if mv.grains[g].get("isolated", True)
            and (mv.labels[g].get("onset") or {}).get("verdict") == "emerged_within"]


def errors(mv: Mov, series, tau: float, hold: int, key: str = "pk") -> dict:
    """grain -> signed error in frames of the onset against the human bracket (None: no onset found)."""
    fpb, bins = int(mv.L["frames_per_bin"]), series["bins"]
    out = {}
    for gid, on in grains(mv):
        v = series[f"pk_{gid}"][:, 2] if key == "pk" else series[f"at_{gid}"]
        i = first_stay(v, tau, hold)
        out[gid] = None if i is None else interval_distance(int(bins[i]) * fpb + fpb // 2, on.get("last_absent_frame"),
                                                             on.get("first_visible_frame"))
    return out


def hit(e) -> bool:
    return e is not None and abs(e) <= 600


def reading_hits(mv: Mov) -> dict:
    """grain -> whether the stored reading's onset is a hit (as score() counts them), for the grains of ``grains``."""
    for p in READINGS[mv.name]:
        if (REPO / p).exists():
            rows = {r["grain"]: r for r in score(mv.L, json.loads((REPO / p).read_text()))["rows"]}
            return {g: hit(rows.get(g, {}).get("onset_error")) for g, _ in grains(mv)}
    return {}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="exit_")
    args = ap.parse_args(argv)
    movies = {m: Mov(m) for m in NAMES}
    ser = {m: np.load(OUT / f"series_{args.prefix}{fold_name(m)[5:]}__{m}.npz") for m in NAMES}
    read = {m: reading_hits(movies[m]) for m in NAMES}
    print("| held out | signal | tau, hold | onset hits | early / late / none | median abs error (bins) | the stored "
          "reading's onsets | paired (95%) |")
    print("|---|---|---|---|---|---|---|---|")
    for key, label in (("pk", "strongest response on the grain"), ("at", "response at the pooled exit")):
        for mode in ("fixed", "chosen on the other movies"):
            diff, tot = [], [0, 0, 0]
            for t in NAMES:
                if mode == "fixed":
                    tau, hold = FIXED
                else:
                    others = [m for m in NAMES if m != t]
                    best = max((sum(sum(map(hit, errors(movies[m], ser[m], tau, hold, key).values())) for m in others),
                                -tau, -hold) for tau in TAUS for hold in HOLDS)
                    tau, hold = -best[1], -best[2]
                err = errors(movies[t], ser[t], tau, hold, key)
                e = np.array([v for v in err.values() if v is not None], float)
                fpb = movies[t].L["frames_per_bin"]
                d = [float(hit(err[g])) - float(read[t].get(g, False)) for g in err]
                diff += d
                lo, hi = boot_sum(np.array(d))
                n_hit, n_read = sum(map(hit, err.values())), sum(read[t].get(g, False) for g in err)
                tot = [tot[0] + n_hit, tot[1] + len(err), tot[2] + n_read]
                print(f"| {t} | {label} | {mode}: {tau:g}, {hold} | {n_hit}/{len(err)} | {int((e < -600).sum())} / "
                      f"{int((e > 600).sum())} / {len(err) - len(e)} | "
                      f"{np.median(np.abs(e)) / fpb if len(e) else float('nan'):.1f} | {n_read}/{len(err)} | "
                      f"{int(sum(d)):+d} [{lo:+.0f}, {hi:+.0f}] |")
            lo, hi = boot_sum(np.array(diff))
            print(f"| pooled | {label} | {mode} | {tot[0]}/{tot[1]} | | | {tot[2]}/{tot[1]} | {int(sum(diff)):+d} "
                  f"[{lo:+.0f}, {hi:+.0f}] |")


if __name__ == "__main__":
    main()
