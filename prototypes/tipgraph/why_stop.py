"""Why a chain stops: the detected tips near its end over the next bins, and which gate refuses each."""
import json, sys
import numpy as np, cv2
from sparsetrack import tiptraj
from .graph import Graph
from .nodes import MOVIES, REPO
from .probe import HAND

movie, pred_path, gids = sys.argv[1], sys.argv[2], sys.argv[3].split(",")
cache, _, labels = MOVIES[movie]
lab = json.loads((REPO / labels).read_text()); meta = json.loads((REPO / cache / "meta.json").read_text())
rs, nb, fpb = int(meta.get("ref_start", 0)), int(meta["n_bins"]), int(meta["frames_per_bin"])
pred = {g["id"]: g for g in json.loads((REPO / pred_path).read_text())["grains"]}
G = Graph(movie); k = G.kw
for gid in gids:
    res = pred[gid]; L = np.asarray(res["length"]["px"], float); tips = res["tip"]["xy"]; drift = tiptraj.drift_per_bin(res, rs, nb)
    bins_of = np.asarray(res["length"]["frames"]) // fpb
    chain = None
    for i in np.flatnonzero(L >= HAND)[:12]:
        n0 = G.nearest(int(bins_of[i]), np.asarray(tips[i], float) + drift[int(bins_of[i])], 6.0)
        if n0 is not None:
            chain = G.follow(n0); break
    e = chain[-1]; be = int(G.b[e]); pe = G.xy[e]
    tr = {int(b): t for b, t in lab["labels"][gid]["traces"].items() if t["state"] == "full"}
    nxt = min((b for b in tr if b > be), default=None)
    apex = np.asarray(tr[nxt]["path_xy_ref"][-1]) if nxt else None
    print(f"== {gid}: chain of {len(chain)} tips from bin {int(G.b[chain[0]])} ends at bin {be} at ({pe[0]:.0f},{pe[1]:.0f}), v {G.v[e]:.2f}; "
          + (f"your apex at bin {nxt} is {np.hypot(*(apex - pe)):.0f} px away" if nxt else "no later trace"))
    if apex is None: continue
    u = (apex - pe) / max(np.hypot(*(apex - pe)), 1e-9)
    for b in range(be + 1, min(be + 16, nb)):
        s = G.nodes_at(b)
        if s.stop == s.start: print(f"   bin {b}: no detector map"); continue
        d = G.xy[s] - pe; dist = np.hypot(d[:, 0], d[:, 1]); near = np.flatnonzero(dist <= 45)
        P = np.asarray(G.pbins[b]); on = cv2.dilate((P >= k["P_ON"] * 250).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        out = []
        for j in near[np.argsort(dist[near])][:5]:
            t = np.linspace(0, 1, 16); sx = np.clip((pe[0] + t * d[j, 0] - 0.5).round().astype(int), 0, P.shape[1] - 1); sy = np.clip((pe[1] + t * d[j, 1] - 0.5).round().astype(int), 0, P.shape[0] - 1)
            m = on[sy, sx]; sup = m.mean()
            n = s.start + j; cosax = abs(d[j, 0] * G.ax[n] + d[j, 1] * G.ay[n]) / max(dist[j], 1e-9)
            fwd = float(d[j] @ u)
            g = b - be; r = min(k["R0"] + k["VSTEP"] * g, k["RMAX"])
            why = []
            if dist[j] > r: why.append(f"far>{r:.0f}")
            if sup < k["MIN_SUP"]: why.append(f"sup{sup:.2f}")
            if dist[j] >= 3 and G.lin[n] >= k["LIN_MIN"] and cosax < k["MIN_COS"]: why.append(f"axis{cosax:.2f}")
            out.append(f"[{dist[j]:.0f}px fwd{fwd:+.0f} v{G.v[n]:.2f} {'OK' if not why else ','.join(why)}]")
        Pe = P[int(np.clip(pe[1] - 0.5, 0, P.shape[0] - 1)), int(np.clip(pe[0] - 0.5, 0, P.shape[1] - 1))] / 250
        print(f"   bin {b}: {len(near)} tips within 45 px; map at the end {Pe:.2f}; nearest: {' '.join(out)}")
