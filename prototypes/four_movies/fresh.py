"""The bench with the grains where a fresh census puts them, as in the app, instead of where the labels have them.

    python -m prototypes.four_movies.fresh census                       # how far apart the two are
    python -m prototypes.four_movies.fresh run NAME MOVIE [key=value]   # bench NAME on the fresh places (held-out nets)

The labels' census was made once, long ago; the app makes its own (``cli.write_census``, flat field evened out). The
labelled grains keep their names and take the place and radius of the fresh census' nearest grain (none within 8 px:
their own)."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

from sparsetrack import grains, stack
from sparsetrack.cli import registered_mean

from .bench import HELD_OUT, MOVIES, OUT, REPO

DIR = REPO / "runs/research/four_movies/fresh"


def fresh(movie: str) -> tuple[Path, np.ndarray]:
    """(the labels file with the fresh places, (n, 3) the moves dx, dy, dr of the scored grains)."""
    cache, labels = MOVIES[movie][0], MOVIES[movie][1]
    lab = json.loads((REPO / labels).read_text())
    bins, meta = stack.load(REPO / cache)
    rs = int(meta.get("ref_start", 0))
    found = grains.detect(registered_mean(bins, meta["shifts"], [rs, rs + 1, rs + 2]), flatfield=True)
    moves = []
    for g in lab["grains"].values():
        n = min(found, key=lambda f: np.hypot(f["x"] - g["x"], f["y"] - g["y"]))
        if np.hypot(n["x"] - g["x"], n["y"] - g["y"]) <= 8:
            if not g.get("excluded"):
                moves.append((n["x"] - g["x"], n["y"] - g["y"], n["r"] - g["r"]))
            g.update(x=n["x"], y=n["y"], r=n["r"])
        elif not g.get("excluded"):
            moves.append((np.nan,) * 3)
    DIR.mkdir(parents=True, exist_ok=True)
    f = DIR / f"{movie}.json"
    f.write_text(json.dumps(lab))
    return f, np.array(moves, float)


if __name__ == "__main__":
    if sys.argv[1] == "census":
        for m in MOVIES:
            _, d = fresh(m)
            s = np.hypot(d[:, 0], d[:, 1])
            print(f"{m}: {len(d)} scored grains, {int(np.isnan(s).sum())} not in the fresh census; moved by median {np.nanmedian(s):.1f} px, "
                  f"90% {np.nanpercentile(s, 90):.1f}, most {np.nanmax(s):.1f}; radius by median {np.nanmedian(d[:, 2]):+.1f} (90% of |dr| {np.nanpercentile(abs(d[:, 2]), 90):.1f})")
        sys.exit()
    from dataclasses import fields
    from sparsetrack.analyze import Params, analyze
    from sparsetrack.evaluate import load, score
    from .bench import scored, summary
    name, movie = sys.argv[2], sys.argv[3]
    path, _ = fresh(movie)
    if os.environ.get("JITTER"):                              # every grain read from a place this far off: "dx,dy"
        dx, dy = (float(v) for v in os.environ["JITTER"].split(","))
        doc = json.loads(path.read_text())
        for g in doc["grains"].values():
            g["x"], g["y"] = g["x"] + dx, g["y"] + dy
        path = path.with_name(f"{movie}_{name}.json")
        path.write_text(json.dumps(doc))
    kw = {k: str(REPO / v) if "/" in v else v for k, v in HELD_OUT[movie].items()}
    kw.update(dict(a.split("=", 1) for a in sys.argv[4:]))
    assert set(kw) <= {f.name for f in fields(Params)}
    lab = json.loads((REPO / MOVIES[movie][1]).read_text())
    out = OUT / f"{movie}_{name}"
    pred = analyze(REPO / MOVIES[movie][0], out, grains_path=path, params=Params(**kw), only=scored(lab), log=lambda *a: None)
    rep = score(load(str(REPO / MOVIES[movie][1])), json.loads((out / "predictions.json").read_text()))
    e = [abs(x["error"]) for r in rep["rows"] for x in r.get("full", [])]
    print(f"{movie} {name}: {summary(rep)}, mean error {np.mean(e):.1f} px", flush=True)
    if kw.get("crossings") == "compare":
        P = json.loads((out / "predictions.json").read_text())
        for g in P["grains"]:
            if g.get("px_before_crossings"):
                g["length"]["px"] = g["px_before_crossings"]
        rep = score(load(str(REPO / MOVIES[movie][1])), P)
        e = [abs(x["error"]) for r in rep["rows"] for x in r.get("full", [])]
        print(f"{movie} {name}, before the crossing step: lengths {rep['length_full']['within_tolerance']}/{rep['length_full']['n']}, mean error {np.mean(e):.1f} px", flush=True)
