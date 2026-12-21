"""Every tube that grows out of a grain, not only the one the analysis reads: tracks round the rim.

    python -m prototypes.multi_tube.rim_tracks MOVIE [...]            # the labelled movies, held-out tube maps
    python -m prototypes.multi_tube.rim_tracks RUN_FOLDER             # an analysed movie of the app

The screen itself is in the package now (``sparsetrack/rim_tracks.py``); here: running it on the labelled movies, on an
analysed movie's folder and on the kept synthetic crops."""
from __future__ import annotations

import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from sparsetrack import crossing as X, stack, tiptraj

from sparsetrack.rim_tracks import (APART, BORN, DENSE, GAP, GREW, GROWN, HELD, LOOKS, NOT_OWN, RING, SAME_END, STEP, TOGETHER,  # noqa: F401
                                    TURN, WHILE, arrived, folded, good, looks, several, tracks)


def one(job):
    prob_dir, g, drift, rs, nb, last = job
    prob, _ = stack.load(prob_dir)
    c0 = np.array([g["x"], g["y"]], float)
    seen = looks(lambda b: (np.asarray(prob[b]), c0 + drift[b]), float(g.get("r") or 12.0), range(rs + 8, last, STEP))
    ts = [t for t in tracks(seen) if good(t)]
    return g["id"], ts, several(ts, seen), bool(g.get("isolated", True))


def movie(name: str):
    """(tube maps' folder, meta, every census grain with where it is at every bin and until when)"""
    from prototypes.four_movies.bench import HELD_OUT, MOVIES, REPO
    if Path(name).is_dir():
        from sparsetrack.learned import MODEL
        cache, prob = Path(name) / "cache", Path(name) / "cache" / f"prob_{Path(MODEL).stem}"
    else:
        cache = REPO / MOVIES[name][0]
        prob = cache / f"prob_{HELD_OUT[name]['model'].split('/')[-1][:-3]}"
    meta = json.loads((cache / "meta.json").read_text())
    rs, nb = int(meta.get("ref_start", 0)), int(meta["n_bins"])
    f = REPO / "runs/research/multi_tube/drift" / f"{Path(name).name}.json"     # run_real.py followed every grain
    D = json.loads(f.read_text()) if f.exists() else None
    if D is None and (Path(name) / "analysis/predictions.json").exists():
        P = json.loads((Path(name) / "analysis/predictions.json").read_text())
        D = {g["id"]: {"xy": tiptraj.drift_per_bin(g, rs, nb)[rs:].tolist(),
                       "lost_from": None if g.get("observed_until_frame") is None else int(g["observed_until_frame"]) // int(meta["frames_per_bin"])}
             for g in P["grains"]}
    jobs = []
    for g in json.loads((cache / "grains.json").read_text())["grains"]:
        if g["id"] not in D:
            continue
        d = np.zeros((nb + 1, 2))
        xy = np.array([[np.nan if v is None else v for v in p] for p in D[g["id"]]["xy"]], float)
        d[rs:rs + len(xy)] = xy
        ok = np.flatnonzero(np.isfinite(d).all(1))
        d[ok[-1] + 1:] = d[ok[-1]]
        last = D[g["id"]]["lost_from"]
        jobs.append((str(prob), {k: g.get(k) for k in ("id", "x", "y", "r", "isolated")}, np.nan_to_num(d), rs, nb, nb - 1 if last is None else min(int(last), nb - 1)))
    return jobs


def synth(seed: int) -> dict:
    """The kept synthetic crops (synth_eval.py), scored by its ``score_movie``: what of the grains with two tubes is
    found, and what is flagged of the others."""
    from .synth_eval import SYN, load_stacks, name_of, score_movie
    n = name_of(seed)
    S, truth = load_stacks(SYN / f"{n}_stacks.npz"), json.loads((SYN / f"{n}_truth.json").read_text())
    census = [g for g in json.loads((SYN / f"{n}_census.json").read_text())["grains"] if g["id"] in S]
    res, why = [], {}
    for g in census:
        p = S[g["id"]]["pstack"]
        h = p.shape[1] / 2
        seen = looks(lambda k: (p[k], np.array([h, h])), float(g["r"]), range(8, len(p) - 1, STEP))  # noqa: B023
        ts = [q for q in tracks(seen) if good(q)]
        yes, no = several(ts, seen)
        why[g["id"]] = (len(ts), [x[2] for x in no])
        use = sorted({i for y in yes for i in y}) if yes else range(min(len(ts), 1))
        res.append({"id": g["id"], "n_tubes": len(use), "flags": [], "first_bin": 0, "tubes": [
            {"exit_deg": math.degrees(np.median(ts[i]["a"])), "confidence": 1.0, "onset_bin": ts[i]["b"][0], "emerge_bin": ts[i]["b"][0],
             "at_window_edge": False, "length_px": np.interp(np.arange(len(p)), ts[i]["b"], ts[i]["iso"], left=0).tolist()} for i in use]})
    t: dict = {}
    for r in score_movie(truth, census, res, seed=seed):
        c = t.setdefault(r["kind"], [0, 0, 0])
        c[0] += 1
        c[1] += r["flagged"]
        c[2] += bool(r.get("exits_ok")) and r["flagged"]
        if (r["kind"] == "two") != r["flagged"] and r["kind"] in ("two", "one", "none"):
            print(f"   {n} {r['grain']} ({r['kind']}: {r['first_len']:.0f} and {r['second_len']:.0f} px, {r.get('separation_deg', 0):.0f} deg apart): "
                  f"{why[r['grain']][0]} good tracks, not believed {why[r['grain']][1]}, {r['attrs']}")
    return t


if __name__ == "__main__":
    import pickle
    from prototypes.four_movies.bench import REPO
    if sys.argv[1] == "synth":
        T: dict = {}
        for x in sys.argv[2:] or ("0", "1"):
            for k, v in synth(int(x)).items():
                T[k] = [a + b for a, b in zip(T.get(k, [0, 0, 0]), v)]
        print("synthetic: " + "; ".join(f"{k}: {v[1]} of {v[0]} flagged" + (f" ({v[2]} with both exits right)" if k == "two" else "")
                                        for k, v in sorted(T.items())))
        sys.exit()
    out = REPO / "runs/research/multi_tube"
    tot = [0, 0]
    for name in sys.argv[1:]:
        with ProcessPoolExecutor(4) as ex:
            R = list(ex.map(one, movie(name)))
        tag = Path(name).name
        (out / f"rim_{tag}.pkl").write_bytes(pickle.dumps(R))
        clumped = sum(bool(y) and not iso for _, _, (y, _), iso in R)
        yes = [(g, ts, y) for g, ts, (y, n), iso in R if y and iso]
        no = {}
        for _, _, (_, n), _ in R:
            for *_, w in n:
                no[w] = no.get(w, 0) + 1
        tot = [tot[0] + len(R), tot[1] + len(yes)]
        print(f"{tag}: {len(R)} grains, {sum(bool(ts) for _, ts, *_ in R)} with a tube, {len(yes)} on their own with two ({clumped} more in clumps or at the edge); pairs not believed {no}", flush=True)
        for gid, ts, y in yes:
            for i, j in y:
                print("   " + gid + ": " + " and ".join(
                    f"{math.degrees(np.median(q['a'])):.0f} deg, bins {q['b'][0]}-{q['b'][-1]}, {q['iso'][0]:.0f} -> {q['iso'][-1]:.0f} px" for q in (ts[i], ts[j])))
    print(f"all: {tot[1]} of {tot[0]} grains flagged")
