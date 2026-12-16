"""The grains with two good rim tracks, looked at: the frame when the second is born, 20 and 50 bins on, and late, then the
late one with both tubes drawn.   python -m prototypes.multi_tube.rim_sheet NAME [GID ...]   (after rim_tracks)"""
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np

from sparsetrack import stack
from sparsetrack.render import Renderer

from prototypes.four_movies.bench import MOVIES, REPO

from .rim_tracks import movie

H, Z = 70, 3
OUT = REPO / "runs/research/multi_tube"
arg, only = sys.argv[1], sys.argv[2:]
name = Path(arg).name
R = pickle.loads((OUT / f"rim_{name}.pkl").read_bytes())
cache = REPO / MOVIES[name][0] if name in MOVIES else REPO / "runs/sparsetrack" / name / "cache"
rend = Renderer(*stack.load(cache))
place = {j[1]["id"]: (j[1], j[2]) for j in movie(arg)}
rows = []
for gid, ts, (pairs, _), iso in R:
    if not iso and gid not in only:
        continue
    for i, j in pairs:
        if only and gid not in only:
            continue
        (g, D), (a, b) = place[gid], sorted((ts[i], ts[j]), key=lambda t: t["b"][0])
        nb = rend.bins.shape[0]
        end = min(a["b"][-1], b["b"][-1])
        born = b["b"][0]
        ims = []
        for k, t in enumerate(sorted({max(born - 12, 1), born, min(born + 16, end), (born + end) // 2, end}) + [end]):
            c = np.array([g["x"], g["y"]]) + D[t]
            im = np.mean([np.nan_to_num(rend.crop(q, float(round(c[0])), float(round(c[1])), H), nan=170.0) for q in (max(t - 1, 0), t, min(t + 1, nb - 1))], axis=0)
            lo, hi = np.percentile(im, [1, 99.5])
            v = cv2.cvtColor(cv2.resize(np.clip((im - lo) / max(hi - lo, 15) * 255, 0, 255).astype(np.uint8), None, fx=Z, fy=Z,
                                        interpolation=cv2.INTER_CUBIC), cv2.COLOR_GRAY2BGR)
            if len(ims) >= 1 and k == len(sorted({max(born - 12, 1), born, min(born + 16, end), (born + end) // 2, end})):
                for q, col in ((a, (80, 200, 80)), (b, (200, 80, 255))):
                    n = int(np.argmin(np.abs(np.array(q["b"]) - t)))
                    ln = q["line"][n] + c - np.round(c)
                    cv2.polylines(v, [np.round((ln + H) * Z).astype(np.int32)], False, col, 1, cv2.LINE_AA)
            cv2.putText(v, f"{gid} b{t}" if not ims else f"b{t}", (3, 13), 0, 0.42, (0, 140, 255), 1, cv2.LINE_AA)
            ims.append(v)
        while len(ims) < 6:
            ims.insert(0, np.zeros_like(ims[0]))
        rows.append(np.hstack(ims))
if rows:
    cv2.imwrite(str(OUT / f"rim_sheet_{name}.png"), np.vstack(rows))
print(len(rows), "pairs")
