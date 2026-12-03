"""Where the tracker puts each labelled grain at the traced bins, against where the annotator's view had it
(``view_offset``: the labelling tool's own following plus the annotator's "the grain is here" clicks).

    python -m prototypes.four_movies.grain_place MOVIE PREDICTIONS

Three estimates of the grain's move from its census place: the stored reading's drift; ``analyze.followed_drift``
(the grain followed by its look, 0.7.0); the plain phase-correlation track (``local_shifts``) unchecked."""
from __future__ import annotations

import json
import sys

import numpy as np

from sparsetrack import stack, tiptraj
from sparsetrack.analyze import Params, followed_drift, hold_nan, local_shifts, plausible_drift
from sparsetrack.render import Renderer
from prototypes.tipgraph.nodes import MOVIES, REPO


def main(movie, pred_path):
    cache, _, labels = MOVIES[movie]
    lab = json.loads((REPO / labels).read_text())
    bins, meta = stack.load(REPO / cache)
    rend = Renderer(bins, meta)
    rs, nb = int(meta.get("ref_start", 0)), int(meta["n_bins"])
    pred = {g["id"]: g for g in json.loads((REPO / pred_path).read_text())["grains"]}
    census = json.loads((REPO / cache / "grains.json").read_text())["grains"]
    p = Params()
    rows = []
    for gid, gl in lab["grains"].items():
        if gl.get("excluded") or gid not in pred:
            continue
        g = next(c for c in census if c["id"] == gid)
        others = [o for o in census if o["id"] != gid]
        stored = tiptraj.drift_per_bin(pred[gid], rs, nb)
        fd = followed_drift(rend, meta, g, others, p)
        fol = np.zeros((nb, 2)); fol[rs:] = hold_nan(fd["drift"])
        crops = np.stack([np.nan_to_num(rend.crop(b, g["x"], g["y"], p.half)) for b in range(rs, nb)])
        ph = np.zeros((nb, 2)); ph[rs:] = local_shifts(crops, p.half - 0.5, g["r"], p.reg_pad, p.ref_bins)
        del crops
        flags = pred[gid]["flags"]
        for b, t in (lab["labels"][gid].get("traces") or {}).items():
            if t["state"] not in ("full", "partial"):
                continue
            b = int(b)
            vo = np.asarray(t.get("view_offset") or [0, 0], float)
            rows.append(dict(gid=gid, bin=b, moved=float(np.hypot(*vo)), stored=float(np.hypot(*(stored[b] - vo))),
                             followed=float(np.hypot(*(fol[b] - vo))), phase=float(np.hypot(*(ph[b] - vo))),
                             rejected="drift_rejected" in flags, lost=any(f.startswith("grain_lost") for f in flags),
                             lost_from=fd["lost_from"], plausible=plausible_drift(ph[rs:])))
    print(f"{movie}: {len(rows)} traces on {len({r['gid'] for r in rows})} grains; drift rejected on "
          f"{len({r['gid'] for r in rows if r['rejected']})} grains, lost on {len({r['gid'] for r in rows if r['lost']})}")
    for name, sel in (("all", lambda r: True), ("grain moved > 10 px", lambda r: r["moved"] > 10),
                      ("drift rejected", lambda r: r["rejected"]), ("grain lost", lambda r: r["lost"])):
        s = [r for r in rows if sel(r)]
        if s:
            print(f"   {name:>20}: n {len(s):3d} | off the annotator's place by > 5 px: stored {sum(r['stored'] > 5 for r in s):2d}, "
                  f"followed {sum(r['followed'] > 5 for r in s):2d}, phase {sum(r['phase'] > 5 for r in s):2d} | medians "
                  f"{np.median([r['stored'] for r in s]):.1f} / {np.median([r['followed'] for r in s]):.1f} / {np.median([r['phase'] for r in s]):.1f} px")
    for r in sorted(rows, key=lambda r: -r["stored"])[:14]:
        print(f"      {r['gid']} b{r['bin']:>3}: moved {r['moved']:5.1f} | stored off {r['stored']:5.1f}, followed off {r['followed']:5.1f}, "
              f"phase off {r['phase']:5.1f} {'rejected' if r['rejected'] else ''} {'lost@%s' % r['lost_from'] if r['lost_from'] is not None else ''}")
    return rows


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
