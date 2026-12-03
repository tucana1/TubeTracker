"""The follower against the annotator's traces, case by case: the frame and the tube map with the trace (yellow), the
follower's body (magenta, its end ringed), the stored reading's drawn tube (cyan) and that bin's detected tips (green).

    python -m prototypes.tipgraph.look_follow MOVIE BASE OUT.png gid@bin ... [key=value ...]   (snake.CFG options)

Prints, per case, how the tip moved between the hand-over and that bin."""
import sys
from collections import Counter

import cv2
import numpy as np

from tubetracker.app import overlay

from . import snake
from .fuse import Setup
from .nodes import OUT, REPO

sys.path.insert(0, str(REPO / "scripts"))
from synth_bench import parse_value  # noqa: E402

a = sys.argv[1:]
cfg = {k: parse_value(v) for k, v in (x.split("=", 1) for x in a if "=" in x)}
a = [x for x in a if "=" not in x]
movie, base, out = a[0], a[1], a[2]
cases = [(c.split("@")[0], int(c.split("@")[1])) for c in a[3:]]
S = Setup(movie, base)
tubes = {gid: t for gid, t in S.tubes(cfg, keep_bodies=True).items() if gid in {g for g, _ in cases}}
snake.follow_many(S.G, S.maps, list(tubes.values()), S.frames, last_bin=max(b for _, b in cases))
tiles = []
for gid, b in cases:
    lt = S.lab["labels"][gid]["traces"][str(b)]
    H = np.asarray(lt["path_xy_ref"], float)
    t = tubes[gid]
    body = t.out["bodies"].get(b)
    stored = overlay.tube_at({**S.data.grain(gid), "human": []}, b)
    stored = None if not stored else np.asarray(stored, float)
    allp = np.vstack([p for p in (H, body, stored) if p is not None and len(p)])
    lo, hi = np.floor(allp.min(axis=0) - 30).astype(int), np.ceil(allp.max(axis=0) + 30).astype(int)
    P = S.maps.P(b)
    x0, y0, x1, y1 = max(lo[0], 0), max(lo[1], 0), min(hi[0], P.shape[1]), min(hi[1], P.shape[0])
    img = S.frames(b)[y0:y1, x0:x1]
    l, u = np.percentile(img, [1, 99.5])
    u8 = np.clip((img - l) / max(u - l, 1e-6) * 255, 0, 255).astype(np.uint8)
    up = 2 if max(y1 - y0, x1 - x0) <= 380 else 1
    sl = S.G.nodes_at(b)
    nodes = S.G.xy[sl][(S.G.v[sl] >= 0.08)]
    row = []
    for k, basei in enumerate((u8, (P[y0:y1, x0:x1] * 255).astype(np.uint8))):
        im = cv2.cvtColor(cv2.resize(basei, None, fx=up, fy=up, interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
        to = lambda p: np.int32((np.asarray(p) - [x0, y0]) * up)
        if k == 0:
            for q in nodes:
                if x0 <= q[0] < x1 and y0 <= q[1] < y1:
                    cv2.circle(im, tuple(to(q)), 2, (0, 255, 0), -1)
        if stored is not None:
            cv2.polylines(im, [to(stored)], False, (255, 255, 0), 1, cv2.LINE_AA)
        cv2.polylines(im, [to(H)], False, (0, 220, 255), 1, cv2.LINE_AA)
        if body is not None:
            cv2.polylines(im, [to(body)], False, (255, 0, 255), 1, cv2.LINE_AA)
            cv2.circle(im, tuple(to(body[-1])), 6, (255, 0, 255), 1)
        cv2.circle(im, tuple(to(H[-1])), 4, (0, 220, 255), 1)
        k_b = t.out["bins"].index(b) if b in t.out["bins"] else None
        Lf = None if k_b is None else S.pred[gid]["length"]["px"][S.hand[gid][0]] + t.out["arc"][k_b] - t.out["arc"][0]
        cv2.putText(im, f"{gid} b{b} you {lt['length_px']:.0f} followed {Lf if Lf is None else round(Lf)}", (4, 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)
        row.append(im)
    tiles.append(np.hstack(row))
    if b in t.out["bins"]:
        k_b = t.out["bins"].index(b)
        mv = t.out["moved"][:k_b + 1]
        runs, last = [], None
        for i, m in enumerate(mv):  # runs of the same kind of move, with the body's length at their ends
            if m != last:
                runs.append([m, t.out["bins"][i], 0])
                last = m
            runs[-1][2] += 1
        txt = " ".join(f"{m}x{n}@{b_}" for m, b_, n in runs if not (m == "hold" and n < 3))
        print(f"{gid} b{b}: you {lt['length_px']:.0f}; from bin {t.b0}: {dict(Counter(mv))} | {txt[:900]}")
W = max(t.shape[1] for t in tiles)
tiles = [np.pad(t, ((0, 0), (0, W - t.shape[1]), (0, 0))) for t in tiles]
cv2.imwrite(str(OUT / movie / out), np.vstack(tiles))
print(OUT / movie / out)
