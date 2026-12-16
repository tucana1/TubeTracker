"""What is at the place where a followed tube stops short: the frame there when it stopped and later, with the
annotator's later path beside it.   python -m prototypes.follow_tube.stuck MOVIE TAG GID:BIN [...]"""
import json
import pickle
import sys

import cv2
import numpy as np

from sparsetrack import tiptraj
from prototypes.tip_detector.common3 import Movie3
from prototypes.four_movies.bench import OUT as BENCH
from .follow import OUT

H, Z = 80, 3


def view(mv, b, c, half=H):
    img = np.nan_to_num(mv.M(b, c[0], c[1], half), nan=150.0)
    lo, hi = np.percentile(img, [1, 99.5])
    v = np.clip((img - lo) / max(hi - lo, 12) * 255, 0, 255).astype(np.uint8)
    return cv2.cvtColor(cv2.resize(v, None, fx=Z, fy=Z, interpolation=cv2.INTER_CUBIC), cv2.COLOR_GRAY2BGR)


def line(im, pts, c, colour, half=H):
    q = np.round((np.asarray(pts, float) - c + half) * Z).astype(np.int32)
    cv2.polylines(im, [q], False, colour, 1, cv2.LINE_AA)


def main(movie, tag, items):
    mv = Movie3(movie)
    S = json.loads((OUT / f"{tag}.json").read_text())
    B = pickle.loads((OUT / f"{tag}.bodies.pkl").read_bytes())
    pred = {g["id"]: g for g in json.loads((BENCH / f"{movie}_v11" / "predictions.json").read_text())["grains"]}
    rows = []
    for it in items:
        gid, b = it.split(":")
        b = int(b)
        L = np.array(S[gid]["follower"])
        drift = tiptraj.drift_per_bin(pred[gid], mv.rs, mv.nb + 1)
        t = min(b - mv.rs, len(L) - 1)
        stop = int(np.flatnonzero(L >= L[t] - 1.0)[0]) + mv.rs       # when it got as far as it ever got by then
        tr = mv.labels[gid]["traces"][str(b)]
        human = np.asarray(tr["path_xy_ref"], float)
        bodies = B.get(gid) or {}
        at = [k for k in sorted(bodies) if k <= stop] or sorted(bodies)[:1]
        body = np.asarray(bodies[at[-1]], float) if at else None
        c = (body[-1] + drift[stop]) if body is not None else human[0]
        c = np.round(np.clip(c, [H + 4, H + 4], [mv.R.width - H - 4, mv.R.height - H - 4]))
        ims = []
        for k in (stop, min(stop + 12, b), min(stop + 30, b), b):
            ims.append(view(mv, k, c))
        lab = view(mv, b, c)
        line(lab, human, c, (80, 220, 80))
        if body is not None:
            line(lab, body + drift[b], c, (180, 80, 255))
        ims.append(lab)
        cv2.putText(ims[0], f"{gid} stops b{stop} at {L[t]:.0f}", (4, 14), 0, 0.5, (0, 200, 255), 1, cv2.LINE_AA)
        cv2.putText(lab, f"b{b} annotator {tr['length_px']:.0f}", (4, 14), 0, 0.5, (0, 200, 255), 1, cv2.LINE_AA)
        rows.append(np.hstack(ims))
    cv2.imwrite(str(OUT / f"stuck_{movie}.png"), np.vstack(rows))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
