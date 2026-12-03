"""Probe: does following the tip through the tip graph keep long tubes that the per-bin shortlist loses?

    python -m prototypes.tipgraph.probe MOVIE PREDICTIONS [key=value ...]

Per labelled grain: the stored reading up to the bin its tube is first >= ``HAND`` px long; from the detected tip
nearest its tip there, the cheapest chain through the graph. At the traced bins after that: is the chain's tip (and
the stored reading's) within max(5 px, 10%) of the annotator's apex; lengths as the handover length plus the
smoothed chain's arc. Stored readings carry tips in the grain's frame (+ drift)."""
from __future__ import annotations

import json
import sys
import time

import numpy as np

from sparsetrack import tiptraj

from .graph import Graph
from .nodes import MOVIES, REPO

HAND = 15.0


def smooth_arc(xy: np.ndarray, sigma: float = 2.0) -> np.ndarray:
    """Cumulative arc length of the chain's positions, smoothed along the chain (its ends kept)."""
    if len(xy) < 3:
        return np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(xy, axis=0).T))]) if len(xy) > 1 else np.zeros(len(xy))
    from scipy.ndimage import gaussian_filter1d
    s = np.stack([gaussian_filter1d(xy[:, 0], sigma, mode="nearest"), gaussian_filter1d(xy[:, 1], sigma, mode="nearest")], 1)
    s[0], s[-1] = xy[0], xy[-1]
    return np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(s, axis=0).T))])


def main(movie: str, pred_path: str, **kw):
    cache, _, labels = MOVIES[movie]
    lab = json.loads((REPO / labels).read_text())
    meta = json.loads((REPO / cache / "meta.json").read_text())
    rs, nb, fpb = int(meta.get("ref_start", 0)), int(meta["n_bins"]), int(meta["frames_per_bin"])
    pred = {g["id"]: g for g in json.loads((REPO / pred_path).read_text())["grains"]}
    G = Graph(movie, **kw)
    t0 = time.time()
    rows = []
    for gid, gl in lab["grains"].items():
        if gl.get("excluded") or gid not in pred:
            continue
        res = pred[gid]
        frames = np.asarray(res["length"]["frames"])
        L = np.asarray(res["length"]["px"], float)
        tips = (res.get("tip") or {}).get("xy")
        drift = tiptraj.drift_per_bin(res, rs, nb)
        bins_of = frames // fpb
        chain, i0 = None, None
        if tips is not None and (L >= HAND).any():
            for i in np.flatnonzero(L >= HAND)[:12]:
                b = int(bins_of[i])
                if tips[i] is None:
                    continue
                n0 = G.nearest(b, np.asarray(tips[i], float) + drift[b], 6.0)
                if n0 is not None:
                    chain, i0 = G.follow(n0), int(i)
                    break
        cb = np.array([G.b[n] for n in chain]) if chain else np.zeros(0, int)
        cxy = G.xy[chain] if chain else np.zeros((0, 2))
        arc = smooth_arc(cxy) if chain else np.zeros(0)
        for b, t in (lab["labels"][gid].get("traces") or {}).items():
            if t["state"] != "full":
                continue
            b = int(b)
            H = np.asarray(t["path_xy_ref"], float)
            h = float(t["length_px"])
            i = int(np.argmin(np.abs(frames - (t.get("source_frame") or b * fpb + fpb // 2))))
            row = {"gid": gid, "bin": b, "h": h, "L_old": float(L[i]), "contact": bool(t.get("contact")),
                   "after": chain is not None and b > int(bins_of[i0])}
            tol_t, tol_l = max(5.0, 0.1 * h), max(2.0, 0.1 * h)
            if tips is not None and tips[i] is not None and L[i] > 0:
                row["tip_old"] = float(np.hypot(*(np.asarray(tips[i], float) + drift[b] - H[-1])))
            if row["after"]:
                k = int(np.searchsorted(cb, b, side="right")) - 1
                row["tip_new"] = float(np.hypot(*(cxy[k] - H[-1])))
                row["L_new"] = float(L[i0] + arc[k])
                row["held"] = int(b - cb[k])
            row["old_tip_ok"] = row.get("tip_old", 1e9) <= tol_t
            row["new_tip_ok"] = row.get("tip_new", 1e9) <= tol_t
            row["old_len_ok"] = abs(row["L_old"] - h) <= tol_l
            row["new_len_ok"] = abs(row.get("L_new", -1e9) - h) <= tol_l
            rows.append(row)
    after = [r for r in rows if r["after"]]
    print(f"{movie}: {len(rows)} FULL traces; {len(after)} after a handover ({time.time() - t0:.0f} s for the graph and chains)")
    for name, sel in (("all after handover", lambda r: True), ("60-200 px", lambda r: 60 <= r["h"] < 200),
                      (">= 200 px", lambda r: r["h"] >= 200), ("< 60 px", lambda r: r["h"] < 60)):
        s = [r for r in after if sel(r)]
        if s:
            print(f"   {name:>18}: n {len(s):2d} | tip in tolerance: stored reading {sum(r['old_tip_ok'] for r in s):2d}, chain "
                  f"{sum(r['new_tip_ok'] for r in s):2d} | length in tolerance: stored {sum(r['old_len_ok'] for r in s):2d}, "
                  f"chain arc {sum(r['new_len_ok'] for r in s):2d} | chain held (median bins since its last tip) "
                  f"{int(np.median([r['held'] for r in s]))}")
    return rows


if __name__ == "__main__":
    kw = {}
    for a in sys.argv[3:]:
        k, v = a.split("=")
        kw[k] = float(v) if "." in v or "e" in v else int(v)
    rows = main(sys.argv[1], sys.argv[2], **kw)
    for r in sorted(rows, key=lambda r: (r["gid"], r["bin"])):
        if r["after"] and r["h"] >= 60:
            print(f"     {r['gid']} b{r['bin']:>3} you {r['h']:6.1f} | stored {r['L_old']:6.1f} tip {r.get('tip_old', float('nan')):6.1f} "
                  f"| chain {r.get('L_new', float('nan')):6.1f} tip {r.get('tip_new', float('nan')):6.1f} held {r.get('held', -1):3d} "
                  f"{'<- gained' if r['new_tip_ok'] and not r['old_tip_ok'] else '<- LOST' if r['old_tip_ok'] and not r['new_tip_ok'] else ''}")
