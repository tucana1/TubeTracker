"""Per scored grain: the annotator's onset bracket and traces against the reading's onset and first lengths.
python -m prototypes.four_movies.onset_rows NAME MOVIE [late|early|all]"""
import json, sys
import numpy as np
from sparsetrack.evaluate import load, score
from .bench import MOVIES, OUT, REPO
name, m = sys.argv[1], sys.argv[2]
which = sys.argv[3] if len(sys.argv) > 3 else "all"
pred = json.loads((OUT / f"{m}_{name}" / "predictions.json").read_text())
by = {g["id"]: g for g in pred["grains"]}
meta = json.loads((REPO / MOVIES[m][0] / "meta.json").read_text())
fpb, rs = meta["frames_per_bin"], int(meta.get("ref_start", 0))
rep = score(load(str(REPO / MOVIES[m][1])), pred)
for r in rep["rows"]:
    g = by.get(r["grain"])
    hb = r.get("human_bracket")
    if g is None or not hb or hb[0] is None or hb[1] is None:
        continue
    L = np.asarray(g["length"]["px"], float)
    fr = np.asarray(g["length"]["frames"])
    on = g.get("onset_frame")
    err = None if on is None else (on - (hb[0] + hb[1]) / 2) / fpb
    kind = "none" if on is None else ("late" if on > hb[1] + 600 else "early" if on < hb[0] - 600 else "ok")
    if which != "all" and kind != which:
        continue
    t0 = int(np.flatnonzero(L > 0)[0]) if (L > 0).any() else None
    first = "" if t0 is None else " ".join(f"{v:.0f}" for v in L[t0:t0 + 14])
    tr = " ".join(f"b{f['frame'] // fpb}:{f['human']:.0f}/{f['pred']:.0f}" for f in r.get("full", []))
    rd = [f.split(":")[1] for f in g.get("flags", []) if f.startswith("reader:")]
    print(f"{m} {r['grain']} {kind:5s} you [{hb[0] // fpb},{hb[1] // fpb}] read {None if on is None else on // fpb} ({'' if err is None else f'{err:+.0f}'}) "
          f"| first L from b{None if t0 is None else fr[t0] // fpb}: {first} | traces you/read: {tr} | {','.join(rd)}")
