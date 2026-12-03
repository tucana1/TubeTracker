"""Where each chain leaves the truth: its tips against the annotator's LAST trace of that grain (the tube's whole way).
Per grain: how far along the traced tube the chain got before its tips leave it (> 6 px away), and whether it then
stops on the tube (a stall) or goes on elsewhere (a switch)."""
import json, sys
import numpy as np
from sparsetrack import tiptraj
from sparsetrack.routes import dist_to
from .graph import Graph
from .nodes import MOVIES, REPO
from .probe import HAND


def arc_pos(poly, pts):
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(poly, axis=0).T))])
    dense = np.arange(0.0, s[-1] + 1e-9, 0.5)
    P = np.stack([np.interp(dense, s, poly[:, 0]), np.interp(dense, s, poly[:, 1])], 1)
    d = np.hypot(P[None, :, 0] - pts[:, None, 0], P[None, :, 1] - pts[:, None, 1])
    return dense[d.argmin(axis=1)], d.min(axis=1)


GRAIN_FRAME = True


def main(movie, pred_path, **kw):
    cache, _, labels = MOVIES[movie]
    lab = json.loads((REPO / labels).read_text()); meta = json.loads((REPO / cache / "meta.json").read_text())
    rs, nb, fpb = int(meta.get("ref_start", 0)), int(meta["n_bins"]), int(meta["frames_per_bin"])
    pred = {g["id"]: g for g in json.loads((REPO / pred_path).read_text())["grains"]}
    G = Graph(movie, **kw)
    from sparsetrack import stack
    from sparsetrack.analyze import Params, followed_drift, hold_nan
    from sparsetrack.render import Renderer
    rend = Renderer(*stack.load(REPO / cache)); census = json.loads((REPO / cache / "grains.json").read_text())["grains"]

    def followed(gid):
        g = next(c for c in census if c["id"] == gid)
        fd = followed_drift(rend, meta, g, [o for o in census if o["id"] != gid], Params())
        f = np.zeros((nb, 2)); f[rs:] = hold_nan(fd["drift"]); return f
    out = []
    for gid, gl in lab["grains"].items():
        if gl.get("excluded") or gid not in pred: continue
        tr = sorted((int(b), t) for b, t in lab["labels"][gid].get("traces", {}).items() if t["state"] == "full")
        if not tr or tr[-1][1]["length_px"] < 60: continue
        bl, tl = tr[-1]; H = np.asarray(tl["path_xy_ref"], float); h = tl["length_px"]
        res = pred[gid]; L = np.asarray(res["length"]["px"], float); tips = res["tip"]["xy"] if res.get("tip") else None
        drift = tiptraj.drift_per_bin(res, rs, nb); bins_of = np.asarray(res["length"]["frames"]) // fpb
        chain = None
        if tips is not None:
            for i in np.flatnonzero(L >= HAND)[:12]:
                n0 = G.nearest(int(bins_of[i]), np.asarray(tips[i], float) + drift[int(bins_of[i])], 6.0) if tips[i] else None
                if n0 is not None:
                    chain = G.follow(n0, last_bin=bl); break
        if chain is None:
            out.append((gid, bl, h, "no handover", 0, 0, 0)); continue
        cb = G.b[chain]; cxy = G.xy[chain]
        if GRAIN_FRAME:  # both in the grain's own frame: tips less the grain's followed move then, the trace less its view's
            fol = followed(gid)
            cxy = cxy - fol[cb]
            H = H - np.asarray(tl.get("view_offset") or [0, 0], float)
        s, d = arc_pos(H, cxy)
        on = d <= 6.0
        # the last chain tip still on the traced tube before two in a row are off it
        k_off = next((k for k in range(len(on) - 1) if not on[k] and not on[k + 1]), None)
        k_last = (k_off - 1) if k_off is not None else len(on) - 1
        while k_last > 0 and not on[k_last]: k_last -= 1
        reached = float(s[k_last]) if on[k_last] else 0.0
        kind = "ok" if h - reached <= max(5.0, 0.1 * h) else ("switch" if k_off is not None else "stall")
        out.append((gid, bl, h, kind, reached, int(cb[k_last]), int(cb[-1])))
    kinds = {}
    for o in out: kinds[o[3]] = kinds.get(o[3], 0) + 1
    print(f"{movie}: {len(out)} grains with a last trace >= 60 px: {kinds}")
    for gid, bl, h, kind, reached, b_at, b_end in out:
        print(f"   {gid}: last trace bin {bl}, {h:5.0f} px | chain {kind:<11} followed the traced tube for {reached:5.0f} px (until bin {b_at}); chain's last tip at bin {b_end}")
    return out


if __name__ == "__main__":
    kw = {}
    for a in sys.argv[3:]:
        k, v = a.split("="); kw[k] = float(v) if "." in v else int(v)
    main(sys.argv[1], sys.argv[2], **kw)
