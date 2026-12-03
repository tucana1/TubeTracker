"""Stored readings with their young lengths measured from the learned exit (``sparsetrack.exitpoint``), scored.

    python -m prototypes.exit_point.apply MOVIE BASE NAME [--model PATH] [key=value ...]

BASE: runs/research/four_movies/bench/<movie>_<BASE>/predictions.json. Only grains the tip-trajectory reader read
(flag reader:tiptraj) are measured again; the exit per bin is pooled over +/- 12 bins (``infer.exit_track``), the
network the fold that never saw the movie unless ``--model`` says otherwise. key=value: c, conf_min, young, fade
(``exitpoint.young_lengths``), window, all=1 (every reader's grains). Writes .../<movie>_<NAME>/ and prints the scores
paired against BASE. The Viterbi does not see lengths measured this way, so this equals the reader with the option on
up to the order of the monotone fit."""
from __future__ import annotations

import json
import sys
import time

import numpy as np

from sparsetrack import exitpoint, tiptraj
from sparsetrack.evaluate import load, score

from .common import OUT, REPO, CacheInputs, fold_name, load_net
from .infer import exit_track

BENCH = REPO / "runs/research/four_movies/bench"


def main(movie: str, base: str, name: str, model: str | None = None, **kw):
    sys.path.insert(0, str(REPO / "scripts"))
    from compare_predictions import paired, per_grain
    from prototypes.four_movies.bench import MOVIES, summary
    cache, labels, _ = MOVIES[movie]
    predd = json.loads((BENCH / f"{movie}_{base}" / "predictions.json").read_text())
    meta = json.loads((REPO / cache / "meta.json").read_text())
    rs, nb, fpb = int(meta.get("ref_start", 0)), int(meta["n_bins"]), int(meta["frames_per_bin"])
    net = load_net(model or OUT / f"{fold_name(movie)}.pt")
    src = CacheInputs(REPO / cache)
    window, every = int(kw.pop("window", 12)), bool(kw.pop("all", 0))
    t0, new, n_changed = time.time(), [], 0
    for res in predd["grains"]:
        L = np.asarray(res["length"]["px"], float)
        tips = (res.get("tip") or {}).get("xy")
        fade = float(kw.get("fade", exitpoint.FADE))
        young = np.flatnonzero((L > 0) & (L <= fade))
        if (not every and "reader:tiptraj" not in res.get("flags", [])) or tips is None or not len(young):
            new.append(res)
            continue
        bins_of = np.asarray(res["length"]["frames"]) // fpb
        drift = tiptraj.drift_per_bin(res, rs, nb)
        lo, hi = int(bins_of[young[0]]) - window, int(bins_of[young[-1]]) + window
        tr = exit_track(src, (res["x"], res["y"], res["r"]), drift, range(max(lo, rs + 1), min(hi, nb - 2) + 1), window, net)
        at = {b: n for n, b in enumerate(tr["bins"])}
        ex, cf, tp = np.full((len(L), 2), np.nan), np.zeros(len(L)), np.full((len(L), 2), np.nan)
        for i in young:
            n = at.get(int(bins_of[i]))
            if n is not None and tips[i] is not None:
                ex[i], cf[i], tp[i] = tr["exit"][n], tr["confidence"][n], tips[i]
        L2 = exitpoint.young_lengths(L, tp, (res["x"], res["y"]), ex, cf, **kw)
        i0 = int(np.flatnonzero(L > 0)[0])
        L2[i0:] = tiptraj._isotonic(L2[i0:])
        n_changed += int(np.sum(np.abs(L2 - L) > 0.05))
        res = dict(res)
        res["length"] = {"frames": res["length"]["frames"], "px": [round(float(v), 2) for v in L2]}
        res["final_length_px"] = round(float(L2[-1]), 2)
        res["flags"] = list(res.get("flags", [])) + ["young:learned_exit"]
        new.append(res)
    out = BENCH / f"{movie}_{name}"
    out.mkdir(parents=True, exist_ok=True)
    fused = {**predd, "grains": new}
    (out / "predictions.json").write_text(json.dumps(fused))
    L_ = load(str(REPO / labels))
    rep, b_rep = score(L_, fused), score(L_, predd)
    yo = lambda r: sum(abs(e["error"]) <= max(2.0, 0.1 * e["human"]) for row in r["rows"] for e in row.get("full", []) if e["human"] < 15)
    n_yo = sum(1 for row in rep["rows"] for e in row.get("full", []) if e["human"] < 15)
    txt = (f"{movie} {name}: {summary(rep)} | {base}: {summary(b_rep)} | young (< 15 px, n {n_yo}): {yo(rep)} vs {yo(b_rep)} | "
           f"paired: " + "; ".join(paired(per_grain(b_rep), per_grain(rep))) + f" [{n_changed} readings changed, {time.time() - t0:.0f} s]")
    print(txt, flush=True)
    (out / "bench.json").write_text(json.dumps({"summary": txt, "set": kw}))


if __name__ == "__main__":
    a = list(sys.argv[1:])
    model = a.pop(a.index("--model") + 1) if "--model" in a else None
    a = [x for x in a if x != "--model"]
    kw = {k: float(v) for k, v in (x.split("=", 1) for x in a if "=" in x)}
    a = [x for x in a if "=" not in x]
    main(a[0], a[1], a[2], model, **kw)
