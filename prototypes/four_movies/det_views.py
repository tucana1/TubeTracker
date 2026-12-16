"""The tip detector's maps averaged over mirrored and turned views, for the movie each network has not seen.

    python -m prototypes.four_movies.det_views MOVIE [...]        # runs/research/tip_detector/det4views/<movie>
    TT_DET=runs/research/tip_detector/det4views TT_CANDS=views python -m prototypes.four_movies.retune build MOVIE
    TT_CANDS=views python -m prototypes.four_movies.retune check MOVIE"""
import sys

import numpy as np

from sparsetrack import tiptraj

from .bench import HELD_OUT, MOVIES, REPO

VIEWS = ((False, False), (True, True), (True, False), (False, True))   # upside down, left to right
NETS = {"ld": "runs/research/tip_detector/tip4_m2m1wt.pt", "m2": "runs/research/tip_detector/tip4_ldm1wt.pt",
        "m1": "runs/research/tip_detector/tip4_ldm2wt.pt", "wt": "sparsetrack/models/tips_v3_all.pt"}

if __name__ == "__main__":
    plain = tiptraj._tiles

    def averaged(net, x, n=2, ctx=64):
        out = 0.0
        for ud, lr in VIEWS:
            s = (slice(None, None, -1 if ud else 1), slice(None, None, -1 if lr else 1))
            out = out + plain(net, np.ascontiguousarray(x[(slice(None), *s)]), n, ctx)[s]
        return (out / len(VIEWS)).astype(np.float32)
    tiptraj._tiles = averaged
    for m in sys.argv[1:]:
        assert m == "wt" or NETS[m].split("/")[-1][:-3] in HELD_OUT[m]["tiptraj_det"]
        out = REPO / "runs/research/tip_detector/det4views" / m
        tiptraj.det_cache(REPO / MOVIES[m][0], REPO / NETS[m], out=out)
