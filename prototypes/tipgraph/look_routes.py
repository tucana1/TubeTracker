"""The beam tracer's routes against the annotator's trace, on the tube map (routes coloured, straightest = magenta;
trace yellow; grain mask blue tint).  python -m prototypes.tipgraph.look_routes MOVIE OUT gid@bin ..."""
import json, sys
import cv2, numpy as np
from sparsetrack import stack
from sparsetrack.render import Renderer
from . import tracer
from .ceiling import crop_for, registered, routes_for
from .nodes import MOVIES, PROB, REPO, OUT

movie, out = sys.argv[1], sys.argv[2]
cache, _, labels = MOVIES[movie]
lab = json.loads((REPO / labels).read_text()); pbins, _ = stack.load(REPO / cache / PROB); rend = Renderer(*stack.load(REPO / cache))
COL = [(255, 0, 255), (0, 255, 0), (255, 160, 0), (0, 160, 255), (160, 160, 255), (0, 255, 255), (120, 255, 120), (255, 120, 120), (200, 200, 0), (200, 0, 200)]
tiles = []
for c in sys.argv[3:]:
    gid, b = c.split("@")[0], int(c.split("@")[1])
    t = lab["labels"][gid]["traces"][str(b)]; H = np.asarray(t["path_xy_ref"], float)
    full = np.asarray(pbins[b]); x0, y0, x1, y1 = crop_for(H, full.shape)
    P = full[y0:y1, x0:x1]; img = registered(rend, b)[y0:y1, x0:x1]; G = tracer.grain_mask(img)
    routes = routes_for(pbins, rend, b, H)
    l, u = np.percentile(img, [1, 99.5]); u8 = np.clip((img - l) / max(u - l, 1e-6) * 255, 0, 255).astype(np.uint8)
    up = max(1, min(3, int(800 / max(P.shape))))
    row = []
    for base in (u8, np.clip(P.astype(np.float32) * 255 / 250, 0, 255).astype(np.uint8)):
        im = cv2.cvtColor(cv2.resize(base, None, fx=up, fy=up, interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
        gm = cv2.resize(G.astype(np.uint8), None, fx=up, fy=up, interpolation=cv2.INTER_NEAREST) > 0
        im[gm] = (0.6 * im[gm] + 0.4 * np.array([255, 80, 0])).astype(np.uint8)
        cv2.polylines(im, [np.int32((H - [x0, y0]) * up)], False, (0, 220, 255), 2, cv2.LINE_AA)
        for k, r in list(enumerate(routes))[::-1]:
            cv2.polylines(im, [np.int32((r["pts"] - [x0, y0]) * up)], False, COL[k % len(COL)], 1, cv2.LINE_AA)
            cv2.circle(im, tuple(np.int32((r["pts"][-1] - [x0, y0]) * up)), 6, COL[k % len(COL)], 2)
        cv2.putText(im, f"{gid} b{b} you {t['length_px']:.0f}: " + " ".join(f"{r['L']:.0f}" for r in routes), (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)
        row.append(im)
    tiles.append(np.hstack(row))
W = max(t.shape[1] for t in tiles)
cv2.imwrite(str(OUT / movie / out), np.vstack([np.pad(t, ((0, 0), (0, W - t.shape[1]), (0, 0))) for t in tiles])); print(OUT / movie / out)
