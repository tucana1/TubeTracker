"""Streamlines against the annotator's traces: per case the image and the tube map with the trace (yellow), the
streamline (magenta, its end ringed) and the start (green).  python -m prototypes.tipgraph.look_trace MOVIE OUT gid@bin ..."""
import json, math, sys
import cv2, numpy as np
from sparsetrack import stack
from sparsetrack.render import Renderer
from .nodes import MOVIES, PROB, REPO, OUT
from . import streamline as sl

movie, out = sys.argv[1], sys.argv[2]
cases = [(c.split("@")[0], int(c.split("@")[1])) for c in sys.argv[3:]]
cache, _, labels = MOVIES[movie]
lab = json.loads((REPO / labels).read_text()); pbins, _ = stack.load(REPO / cache / PROB); rend = Renderer(*stack.load(REPO / cache))
tiles = []
for gid, b in cases:
    t = lab["labels"][gid]["traces"][str(b)]; H = np.asarray(t["path_xy_ref"], float)
    lo = np.floor(H.min(axis=0) - 80).astype(int); hi = np.ceil(H.max(axis=0) + 80).astype(int)
    full = np.asarray(pbins[b]); x0, y0 = max(lo[0], 0), max(lo[1], 0); x1, y1 = min(hi[0], full.shape[1]), min(hi[1], full.shape[0])
    P = full[y0:y1, x0:x1].astype(np.float32) / 250.0
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(H, axis=0).T))])
    a = np.array([np.interp(8.0, s, H[:, 0]), np.interp(8.0, s, H[:, 1])]); st = np.array([np.interp(3.0, s, H[:, 0]), np.interp(3.0, s, H[:, 1])])
    pts = sl.end_extension(P, sl.trace(P, st - [x0, y0], math.atan2(a[1] - st[1], a[0] - st[0])))
    img = np.asarray(rend.bins[b], np.float32); sh = rend.shifts[b]
    img = cv2.warpAffine(img, np.float32([[1, 0, -sh[0]], [0, 1, -sh[1]]]), (img.shape[1], img.shape[0]), borderMode=cv2.BORDER_REPLICATE)[y0:y1, x0:x1]
    l, u = np.percentile(img, [1, 99.5]); u8 = np.clip((img - l) / max(u - l, 1e-6) * 255, 0, 255).astype(np.uint8)
    up = max(1, min(3, int(900 / max(P.shape))))
    row = []
    for base in (u8, (P * 255).astype(np.uint8)):
        im = cv2.cvtColor(cv2.resize(base, None, fx=up, fy=up, interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
        cv2.polylines(im, [np.int32((H - [x0, y0]) * up)], False, (0, 220, 255), 1, cv2.LINE_AA)
        cv2.polylines(im, [np.int32(pts * up)], False, (255, 0, 255), 1, cv2.LINE_AA)
        cv2.circle(im, tuple(np.int32(pts[-1] * up)), 7, (255, 0, 255), 2); cv2.circle(im, tuple(np.int32((st - [x0, y0]) * up)), 5, (0, 255, 0), 2)
        cv2.putText(im, f"{gid} b{b} you {t['length_px']:.0f}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        row.append(im)
    tile = np.hstack(row)
    tiles.append(tile)
W = max(t.shape[1] for t in tiles)
tiles = [np.pad(t, ((0, 0), (0, W - t.shape[1]), (0, 0))) for t in tiles]
cv2.imwrite(str(OUT / movie / out), np.vstack(tiles)); print(OUT / movie / out)
