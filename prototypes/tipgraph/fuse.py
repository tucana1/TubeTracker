"""A stored reading with its long-tube phase read by the whole-body follower (snake.py), scored as predictions.

    python -m prototypes.tipgraph.fuse MOVIE BASE NAME [rule]

BASE: runs/research/four_movies/bench/<movie>_<BASE>/predictions.json. Per scored grain the follower takes over at
the first bin the stored tube is >= ``snake.HAND`` px (its drawn tube there is the body to follow). Rules for the
bins after that: "follow" (the follower's length and tip), "max" (whichever reads the longer tube then), "stored"
(nothing changed: the check). Lengths are made non-decreasing. Writes .../<movie>_<NAME>/predictions.json (drift =
the followed drift, tips in the grain's frame) and prints the scores, paired against BASE. Follower tracks are kept
in runs/research/tipgraph/<movie>/tracks_<BASE>.pkl (delete to recompute after changing snake.py)."""
from __future__ import annotations

import json
import pickle
import sys
import time

import numpy as np

from sparsetrack import stack, tiptraj
from sparsetrack.evaluate import load, score
from sparsetrack.render import Renderer

from . import snake
from .ceiling import registered
from .drifts import followed
from .graph import Graph
from .nodes import MOVIES, OUT, PROB, REPO

BENCH = REPO / "runs/research/four_movies/bench"


def tracks(movie: str, base: str, gids: list[str], redo: bool = False) -> dict:
    f = OUT / movie / f"tracks_{base}.pkl"
    if f.exists() and not redo:
        return pickle.loads(f.read_bytes())
    from tubetracker.app import overlay
    from prototypes.four_movies.exit_oracle import run_data
    cache = MOVIES[movie][0]
    meta = json.loads((REPO / cache / "meta.json").read_text())
    rs, nb, fpb = int(meta.get("ref_start", 0)), int(meta["n_bins"]), int(meta["frames_per_bin"])
    pred_path = BENCH / f"{movie}_{base}" / "predictions.json"
    predd = json.loads(pred_path.read_text())
    pred = {g["id"]: g for g in predd["grains"]}
    vmax = float(predd.get("params", {}).get("vmax_px", snake.VMAX))
    G = Graph(movie)
    rend = Renderer(*stack.load(REPO / cache))
    maps = snake.Maps(Renderer(*stack.load(REPO / cache / PROB)))
    census = {c["id"]: c for c in json.loads((REPO / cache / "grains.json").read_text())["grains"]}
    data = run_data(f"fuse_{movie}_{base}", REPO / cache, pred_path)
    drifts = followed(movie, gids)
    out = {}
    for gid in gids:
        res = pred[gid]
        L = np.asarray(res["length"]["px"], float)
        bins_of = np.asarray(res["length"]["frames"]) // fpb
        rec = {**data.grain(gid), "human": []}
        out[gid] = None
        for i in np.flatnonzero(L >= snake.HAND)[:1]:
            b = int(bins_of[i])
            t = overlay.tube_at(rec, b)
            if t and len(t) >= 3:
                k = max(int(i) - snake.SPEED_BINS, int(np.flatnonzero(L > 0)[0]))
                tr = snake.follow(G, maps, np.asarray(t, float), b, drifts[gid], census[gid], vmax=vmax,
                                  speed0=float(L[i] - L[k]) / max(int(i) - k, 1), image=lambda bb: registered(rend, bb))
                tr["i0"] = int(i)
                tr.pop("bodies", None)
                out[gid] = tr
    f.write_bytes(pickle.dumps(out))
    return out


def main(movie: str, base: str, name: str, rule: str = "follow", redo: bool = False):
    sys.path.insert(0, str(REPO / "scripts"))
    from compare_predictions import paired, per_grain
    from prototypes.four_movies.bench import scored, summary
    cache, _, labels = MOVIES[movie]
    lab = json.loads((REPO / labels).read_text())
    meta = json.loads((REPO / cache / "meta.json").read_text())
    rs, nb, fpb = int(meta.get("ref_start", 0)), int(meta["n_bins"]), int(meta["frames_per_bin"])
    predd = json.loads((BENCH / f"{movie}_{base}" / "predictions.json").read_text())
    have = {g["id"] for g in predd["grains"]}
    gids = [g for g in scored(lab) if g in have]
    t0 = time.time()
    tr = tracks(movie, base, gids, redo)
    drifts = followed(movie, gids)
    new = []
    for res in predd["grains"]:
        gid = res["id"]
        t = tr.get(gid)
        if t is None or rule == "stored":
            new.append(res)
            continue
        res = dict(res)
        frames = list(res["length"]["frames"])
        L = np.asarray(res["length"]["px"], float).copy()
        stored_drift = tiptraj.drift_per_bin(res, rs, nb)
        d = drifts[gid]
        tips = [None if q is None else list(q) for q in (res.get("tip") or {}).get("xy") or [None] * len(frames)]
        bins_of = np.asarray(frames) // fpb
        for i, b in enumerate(bins_of):  # the stored tips, in the followed drift's frame
            if tips[i] is not None:
                tips[i] = (np.asarray(tips[i], float) + stored_drift[b] - d[b]).round(2).tolist()
        i0 = t["i0"]
        b0 = t["bins"][0]
        arc = np.asarray(t["arc"], float)
        for i in range(i0 + 1, len(frames)):
            k = int(bins_of[i]) - b0
            if not 0 <= k < len(arc):
                continue
            Lf = float(L[i0] + arc[k] - arc[0])
            if rule == "follow" or (rule == "max" and Lf > L[i]):
                L[i] = Lf
                tips[i] = (np.asarray(t["tip"][k], float) - d[int(bins_of[i])]).round(2).tolist()
        L[i0:] = np.maximum.accumulate(L[i0:])
        res["length"] = {"frames": frames, "px": [round(float(v), 2) for v in L]}
        res["final_length_px"] = round(float(L[-1]), 2)
        res["tip"] = {"frames": frames, "xy": tips}
        res["drift"] = {"frames": frames, "xy": np.round(d[bins_of], 2).tolist()}
        res["flags"] = list(res.get("flags", [])) + ["reader:follower"]
        new.append(res)
    out = BENCH / f"{movie}_{name}"
    out.mkdir(parents=True, exist_ok=True)
    fused = {**predd, "grains": new}
    (out / "predictions.json").write_text(json.dumps(fused))
    L_ = load(str(REPO / labels))
    rep, b_rep = score(L_, fused), score(L_, predd)
    txt = (f"{movie} {name} (rule {rule}): {summary(rep)} | {base}: {summary(b_rep)} | paired: "
           + "; ".join(paired(per_grain(b_rep), per_grain(rep))) + f" [{time.time() - t0:.0f} s]")
    print(txt, flush=True)
    (out / "bench.json").write_text(json.dumps({"summary": txt}))
    return rep


if __name__ == "__main__":
    redo = "--redo" in sys.argv
    a = [x for x in sys.argv[1:] if x != "--redo"]
    main(a[0], a[1], a[2], *(a[3:4]), redo=redo)
