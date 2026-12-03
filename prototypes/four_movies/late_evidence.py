"""For grains whose reading starts late: what the held-out maps show at the reading's first tip, bin by bin.
python -m prototypes.four_movies.late_evidence NAME MOVIE"""
import json, sys
import numpy as np
from sparsetrack import stack, tiptraj
from sparsetrack.evaluate import load, score
from sparsetrack.render import Renderer
from .bench import HELD_OUT, MOVIES, OUT, REPO
name, m = sys.argv[1], sys.argv[2]
cache = REPO / MOVIES[m][0]
pred = json.loads((OUT / f"{m}_{name}" / "predictions.json").read_text())
by = {g["id"]: g for g in pred["grains"]}
meta = json.loads((cache / "meta.json").read_text())
fpb, rs, nb = meta["frames_per_bin"], int(meta.get("ref_start", 0)), int(meta["n_bins"])
prob = Renderer(*stack.load(cache / f"prob_{HELD_OUT[m]['model'].split('/')[-1][:-3]}"))
det = tiptraj.DetMaps(REPO / HELD_OUT[m]["tiptraj_det"])
scale = det.scale()
rep = score(load(str(REPO / MOVIES[m][1])), pred)
print(f"det scale {scale:.3f}")
for r in rep["rows"]:
    g, hb = by.get(r["grain"]), r.get("human_bracket")
    if g is None or not hb or hb[0] is None or g.get("onset_frame") is None:
        continue
    on_h, on_r = hb[1] // fpb, g["onset_frame"] // fpb
    if on_r - on_h < 3:
        continue
    drift = tiptraj.drift_per_bin(g, rs, nb)
    L = np.asarray(g["length"]["px"], float)
    i0 = int(np.flatnonzero(L > 0)[0])
    tip = np.asarray(g["tip"]["xy"][i0], float)      # grain frame
    c0 = np.array([g["x"], g["y"]])
    u = tip - c0
    u /= max(np.hypot(*u), 1e-6)
    line = [c0 + u * (g["r"] + s) for s in np.arange(1.0, max(np.hypot(*(tip - c0)) - g["r"], 2.0) + 0.01, 1.0)]
    out = []
    for b in range(max(on_h - 6, rs), min(on_r + 4, nb)):
        P = np.asarray(prob.bins[b], np.float32) / 250.0
        D = det.tip(b)
        d = drift[b]
        pv = [P[int(round(q[1] + d[1] - 0.5)), int(round(q[0] + d[0] - 0.5))] for q in line]
        x, y = int(round(tip[0] + d[0] - 0.5)), int(round(tip[1] + d[1] - 0.5))
        dv = float(D[max(y - 2, 0):y + 3, max(x - 2, 0):x + 3].max()) / 250.0 / scale if D is not None else float("nan")
        mark = "H" if b == on_h else ("R" if b == on_r else " ")
        out.append(f"{mark}{b}:{np.mean(pv):.1f}/{dv:.1f}")
    print(f"{m} {r['grain']} you {on_h} read {on_r} first L {L[i0]:.0f} tip {np.hypot(*(tip - c0)) - g['r']:.0f} px from the rim | bin: P along the stub / detector at the tip (x its scale) |", " ".join(out))
