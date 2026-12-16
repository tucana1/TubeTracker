"""Grains read as never germinated (or not readable): is a tube seen leaving them all the same? Held-out maps.

    python -m prototypes.follow_tube.never [READING]"""
import json
import sys

import numpy as np

from sparsetrack import crossing as X, stack, tiptraj
from sparsetrack.render import Renderer

from prototypes.four_movies.bench import HELD_OUT, MOVIES, OUT, REPO

name = sys.argv[1] if len(sys.argv) > 1 else "v14"
for m, (cache, labels, *_) in MOVIES.items():
    P = json.loads((OUT / f"{m}_{name}" / "predictions.json").read_text())
    meta, lab = json.loads((REPO / cache / "meta.json").read_text()), json.loads((REPO / labels).read_text())
    rs, nb = int(meta.get("ref_start", 0)), int(meta["n_bins"])
    prob = Renderer(*stack.load(REPO / cache / f"prob_{HELD_OUT[m]['model'].split('/')[-1][:-3]}"))
    det = tiptraj.DetMaps(REPO / HELD_OUT[m]["tiptraj_det"])
    phys = [g for g in lab["grains"].values() if g.get("exclude_reason") != "not_a_grain"]
    seen = {}
    for g in P["grains"]:
        v = (lab["labels"].get(g["id"], {}).get("onset") or {})
        seen[(g["status"], v.get("verdict"))] = seen.get((g["status"], v.get("verdict")), 0) + 1
        if str(g["status"]).startswith("emerged"):
            continue
        px = np.zeros(nb - rs)
        nan = np.full((nb - rs, 2), np.nan)
        s = X.settle(px, 8, {"px": px, "tips": nan, "line": lambda t: None}, {}, prob, det, det.scale(), g,
                     tiptraj.drift_per_bin(g, rs, nb + 1), rs, nb - 1, [o for o in phys if o["id"] != g["id"]])
        tr = {int(b): (t["state"], round(float(t.get("length_px") or 0))) for b, t in (lab["labels"].get(g["id"], {}).get("traces") or {}).items()}
        print(f"  {m} {g['id']} read {g['status']}, annotator {v.get('verdict')} b{v.get('first_visible_bin')}, traces {tr} | tracer:",
              "nothing" if s is None else f"out at b{s['onset'] + rs}, lengths " + " ".join(f"b{b}:{s['px'][b - rs]:.0f}" for b in sorted(tr) if b - rs < len(px)) + f" end {s['px'][-1]:.0f}")
    print(m, {f"{a} / {b}": n for (a, b), n in seen.items()}, flush=True)
