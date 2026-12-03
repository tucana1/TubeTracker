"""A place over time: registered image crops (top) and tube-map crops (bottom) at given bins, detected tips ringed
(yellow, brighter = stronger), optional marks.  python -m prototypes.tipgraph.look MOVIE X Y HALF BINS OUT [mx,my ...]"""
import sys
import cv2, numpy as np
from sparsetrack import stack
from sparsetrack.render import Renderer
from .graph import Graph
from .nodes import MOVIES, REPO, OUT

movie, x, y, half = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4])
bins_ = [int(b) for b in sys.argv[5].split(",")]
marks = [tuple(float(v) for v in m.split(",")) for m in sys.argv[7:]]
G = Graph(movie); rend = Renderer(*stack.load(REPO / MOVIES[movie][0])); up = 3
rows = [[], []]
for b in bins_:
    img = np.nan_to_num(rend.crop(b, x, y, half)).astype(np.float32)
    lo, hi = np.percentile(img, [1, 99.5]); u8 = np.clip((img - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
    P = np.asarray(G.pbins[b]); x0, y0 = int(round(x)) - half, int(round(y)) - half
    pc = np.zeros((2 * half, 2 * half), np.uint8)
    a0, a1, b0, b1 = max(0, y0), min(P.shape[0], y0 + 2 * half), max(0, x0), min(P.shape[1], x0 + 2 * half)
    pc[a0 - y0:a1 - y0, b0 - x0:b1 - x0] = P[a0:a1, b0:b1]
    for k, base in enumerate((u8, pc)):
        t = cv2.cvtColor(cv2.resize(base, None, fx=up, fy=up, interpolation=cv2.INTER_CUBIC if k == 0 else cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
        s = G.nodes_at(b)
        for n in range(s.start, s.stop):
            px, py = (G.x[n] - (x - half)) * up, (G.y[n] - (y - half)) * up
            if 0 <= px < t.shape[1] and 0 <= py < t.shape[0]:
                c = int(min(255, 80 + 400 * G.v[n]))
                cv2.circle(t, (int(px), int(py)), 6, (0, c, c), 1)
        for mx, my in marks:
            cv2.drawMarker(t, (int((mx - (x - half)) * up), int((my - (y - half)) * up)), (255, 0, 255), cv2.MARKER_CROSS, 12, 1)
        cv2.putText(t, f"b{b}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        rows[k].append(t)
out = OUT / movie / sys.argv[6]
cv2.imwrite(str(out), np.vstack([np.hstack(rows[0]), np.hstack(rows[1])])); print(out)
