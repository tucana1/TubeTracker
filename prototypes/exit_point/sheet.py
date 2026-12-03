"""Contact sheet: traces of a movie with the annotator's exit, the network's, and the census circle.

    python -m prototypes.exit_point.sheet MODEL MOVIE [--young] [--worst] [--n 48] [--window 12]

Per trace one tile (the three-bin mean round the grain, 64 px shown at x 5): census circle (grey), the traced path
(green, its first point the annotator's exit, a green ring), the network's exit from that bin alone (red cross) and
pooled over +/- ``window`` bins (yellow cross), the pooled heat map in red. Title: grain, bin, traced length, the two
errors in px. Written to runs/research/exit_point/sheet_<model>__<movie>.png.
"""
from __future__ import annotations

import argparse
import json

import cv2
import numpy as np

from .collect import S as GS
from .common import HEAT_HALF, OUT, P_SCALE, Mov, grain_frame, keypoints, origin

HALF, ZOOM = 32, 5


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("movie")
    ap.add_argument("--young", action="store_true")
    ap.add_argument("--worst", action="store_true")
    ap.add_argument("--n", type=int, default=48)
    ap.add_argument("--window", type=int, default=12)
    a = ap.parse_args(argv)
    mv = Mov(a.movie)
    z = np.load(OUT / "maps" / f"{a.model}__{a.movie}.npz")
    bins = z["bins"].astype(int)
    rows = {(r["gid"], r["bin"]): r for r in json.loads((OUT / f"net_{a.model}__{a.movie}.json").read_text())["rows"]}
    K = [k for k in keypoints(mv) if (k["young"] or not a.young) and k["bin"] in set(bins.tolist())]
    if a.worst:   # the traces the network misses by most first (that bin alone)
        err = lambda k: -float(np.hypot(*(np.asarray(rows[(k["gid"], k["bin"])]["w0"][:2]) - k["exit"])))
        K = sorted(K, key=err)
    K = K[: a.n]
    side, cols = 2 * HALF * ZOOM, 8
    sheet = np.full((-(-len(K) // cols) * (side + 18), cols * side, 3), 255, np.uint8)
    for n, k in enumerate(K):
        gid, b, c = k["gid"], k["bin"], k["centre"]
        img = mv.R.mean_crop(b - 1, b + 1, c[0], c[1], HALF)
        lo, hi = np.percentile(img, [1, 99.5])
        u8 = np.clip((img - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
        tile = cv2.cvtColor(cv2.resize(u8, (side, side), interpolation=cv2.INTER_CUBIC), cv2.COLOR_GRAY2BGR)
        i0 = int(np.searchsorted(bins, b))
        sel = range(max(0, i0 - a.window), min(len(bins), i0 + a.window + 1))
        H, C = z[f"h_{gid}"], z[f"c_{gid}"]
        G = np.mean([grain_frame(H[i].astype(np.float32) / P_SCALE, origin(C[i][0], C[i][1], HEAT_HALF),
                                 mv.centre(gid, bins[i]), GS) for i in sel], axis=0)
        heat = cv2.resize(G[GS - HALF:GS + HALF, GS - HALF:GS + HALF], (side, side), interpolation=cv2.INTER_LINEAR)
        # grain-frame pixel j is centred on centre + (j - GS); the tile's pixel j covers centre - HALF + j .. + 1:
        # the resized heat lies half a source pixel too far right and down
        heat = np.roll(heat, (-(ZOOM // 2), -(ZOOM // 2)), (0, 1))
        tile[..., 2] = np.clip(tile[..., 2].astype(np.float32) + 255 * np.clip(heat * 2, 0, 1), 0, 255).astype(np.uint8)
        to = lambda p: tuple(int(round(v)) for v in ((np.asarray(p, float) - c + HALF) * ZOOM))
        cv2.circle(tile, to(c), int(round(k["r"] * ZOOM)), (160, 160, 160), 1, cv2.LINE_AA)
        path = np.array([to(p) for p in k["path"]], np.int32).reshape(-1, 1, 2)
        cv2.polylines(tile, [path], False, (0, 200, 0), 1, cv2.LINE_AA)
        cv2.circle(tile, to(k["exit"]), 5, (0, 200, 0), 1, cv2.LINE_AA)
        r = rows.get((gid, b), {})
        txt = f"{gid} b{b} L{k['L']:.0f}"
        for key, col in (("w0", (0, 0, 255)), (f"w{a.window}", (0, 220, 255))):
            if key in r:
                cv2.drawMarker(tile, to(r[key][:2]), col, cv2.MARKER_TILTED_CROSS, 9, 1, cv2.LINE_AA)
                txt += f" {np.hypot(*(np.asarray(r[key][:2]) - k['exit'])):.1f}"
        y, x = divmod(n, cols)
        sheet[y * (side + 18) + 18:(y + 1) * (side + 18), x * side:(x + 1) * side] = tile
        cv2.putText(sheet, txt, (x * side + 3, y * (side + 18) + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1,
                    cv2.LINE_AA)
    out = OUT / f"sheet_{a.model}__{a.movie}{'_young' if a.young else ''}{'_worst' if a.worst else ''}.png"
    cv2.imwrite(str(out), sheet)
    print(out)


if __name__ == "__main__":
    main()
