"""A tube followed as a whole through time (a stretching open contour on the tube maps, grown only at its tip).

The body at one bin is a polyline from the grain to the tip. To the next bin it (1) moves with the grain (the
followed drift), (2) is fitted again to that bin's tube map inside a corridor of ``CORRIDOR`` px either side (each
vertex to the middle of the band it is on, as ``learned.centre_route`` centres a route; smoothed along the body):
sway, bending and a tube pushed a few px are followed, and a web of other tubes is not searched; (3) is changed only
at its tip: the band is traced on ahead of the tip (``streamline.trace``, straight through crossings) for as far as
the tube can have grown since it last moved (``VMAX`` px a bin), and the tip goes to the detected tip farthest along
that trace (``Graph`` nodes within ``ON_TRACE`` px of it), else to the trace's end if the band itself ends within
reach; else it holds. Where the band at the tip has gone (the last ``BACK`` px of the body off the map), the tip
retreats to the body's last point on the map.

    python -m prototypes.tipgraph.snake MOVIE PREDICTIONS   (handover from a stored reading at >= HAND px)"""
from __future__ import annotations

import json
import math
import sys
import time

import cv2
import numpy as np

from sparsetrack import learned, routes, stack, tiptraj
from sparsetrack.render import Renderer

from . import streamline
from .ceiling import registered
from .graph import Graph
from .nodes import MOVIES, PROB, REPO

HAND = 15.0
STEP = 2.0          # px between body vertices
CORRIDOR = 6.0      # the fit's reach either side of the body (px)
MIN_P, MAX_W = 0.35, 14.0
SMOOTH = 4          # vertices either side the fitted shifts are median-filtered over
VMAX = 4.5          # px a bin a tip may advance (the movie's own cap is passed in)
REACH0, REACH_MAX = 5.0, 70.0
ON_TRACE = 3.5      # a detected tip belongs to the band ahead if this near its trace
DET_MIN = 0.08      # a detected tip counts from this (and from DET_REL x the movie's detector scale)
DET_REL = 0.2
SPEED_BINS = 12     # the tube's own recent speed: its advance over this many bins...
SPEED_K, SPEED_0 = 2.0, 1.5   # ...a tip may advance SPEED_K x that + SPEED_0 px a bin (at most the movie's cap)
OVER_GAP = 40.0     # px a held tip's trace may cross a grain
BACK = 6.0
HALF = 72           # half-size of the window the band ahead is traced in


class Maps:
    """Tube maps as floats (0..1) by bin, with a small cache; map sampling at float positions."""

    def __init__(self, prob: Renderer):
        self.prob = prob
        self._b, self._P = None, None

    def P(self, b: int) -> np.ndarray:
        if b != self._b:
            self._b, self._P = b, np.asarray(self.prob.bins[b], np.float32) / learned.P_SCALE
        return self._P

    def at(self, b: int, pts: np.ndarray) -> np.ndarray:
        P = self.P(b)
        q = (np.asarray(pts, np.float32) - 0.5).reshape(-1, 1, 2)
        return cv2.remap(P, q[..., 0], q[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0).ravel()


def refit(maps: Maps, b: int, body: np.ndarray, rim: float, centre: np.ndarray) -> tuple[np.ndarray, float]:
    """``body`` fitted to bin b's map inside the corridor; and the share of it (beyond the rim) found on a band."""
    pts, _ = routes.resample(body, STEP)
    if len(pts) < 4:
        return pts, 1.0
    nrm = routes.normals(pts)
    offs = np.arange(-CORRIDOR, CORRIDOR + 1e-6, 0.5)
    q = pts[:, None, :] + offs[None, :, None] * nrm[:, None, :]
    prof = maps.at(b, q.reshape(-1, 2)).reshape(len(pts), len(offs))
    c = learned._band_centres(prof, offs, MIN_P, MAX_W)
    far = np.hypot(*(pts - centre).T) > rim + 3.0
    ok = np.isfinite(c)
    found = float(np.mean(ok[far])) if far.any() else 1.0
    if ok.sum() < 2:
        return pts, found
    n = np.arange(len(c))
    c = np.interp(n, n[ok], c[ok])
    c = learned._running_median(c, SMOOTH)
    c[0] = 0.0 if not ok[0] else c[0]
    out = pts + c[:, None] * nrm
    return routes.resample(out, STEP)[0], found


def tip_window(P: np.ndarray, tip: np.ndarray, half: int = HALF):
    x0, y0 = int(round(tip[0])) - half, int(round(tip[1])) - half
    a0, a1, b0, b1 = max(0, y0), min(P.shape[0], y0 + 2 * half), max(0, x0), min(P.shape[1], x0 + 2 * half)
    win = np.zeros((2 * half, 2 * half), np.float32)
    if a1 > a0 and b1 > b0:  # (a tip beyond the frame: an empty window, the tube holds there)
        win[a0 - y0:a1 - y0, b0 - x0:b1 - x0] = P[a0:a1, b0:b1]
    return win, np.array([x0, y0], float)


def follow(G: Graph, maps: Maps, body0: np.ndarray, b0: int, drift: np.ndarray, grain: dict, vmax: float = VMAX,
           last_bin: int | None = None, speed0: float | None = None, image=None) -> dict:
    """The tube with body ``body0`` (field coordinates, grain end first) at bin ``b0``, followed to ``last_bin``.
    Returns per bin from b0: "arc" (the body's length), "tip", "found" (the fit's share), "moved" (how the tip
    changed: det, end, hold, back), and "bodies" (every 10th bin and the last)."""
    last_bin = G.nb - 1 if last_bin is None else last_bin
    centre0 = np.array([grain["x"], grain["y"]], float)
    body = routes.resample(np.asarray(body0, float), STEP)[0]
    out = {"bins": [], "arc": [], "tip": [], "found": [], "moved": [], "bodies": {}}
    hold = 0
    arcs = [float(routes.arc(body)[-1])]
    v0 = float(speed0) if speed0 is not None else 0.6 * vmax
    det_min = max(DET_MIN, DET_REL * G.scale)
    for b in range(b0, last_bin + 1):
        how = "start"
        if b > b0:
            body = body + (drift[b] - drift[b - 1])
            centre = centre0 + drift[b]
            body, found = refit(maps, b, body, float(grain["r"]), centre)
            P = maps.P(b)
            # the tip's band gone: back to the body's last point on the map
            on = maps.at(b, body) >= 0.3
            how = "hold"
            if len(body) > 4 and not on[-int(BACK / STEP):].any() and on.any():
                k = int(np.flatnonzero(on)[-1])
                if routes.arc(body)[-1] - routes.arc(body)[k] <= 4 * vmax + BACK:  # a little: the map flickers; a lot: keep
                    body, how = body[:k + 1], "back"
            inside = 2 <= body[-1][0] < P.shape[1] - 2 and 2 <= body[-1][1] < P.shape[0] - 2
            if len(body) >= 3 and inside:  # (a tube at the frame's edge is known only up to it: it holds)
                tip = body[-1]
                d = tip - body[max(0, len(body) - 5)]
                heading = math.atan2(d[1], d[0])
                k0 = max(0, len(arcs) - 1 - SPEED_BINS)
                recent = (arcs[-1] - arcs[k0]) / max(len(arcs) - 1 - k0, 1) if len(arcs) > 3 else v0
                step = min(vmax, SPEED_K * max(recent, 0.5 * v0) + SPEED_0)   # px a bin this tube may advance now
                reach = min(REACH0 + step * (1 + hold), REACH_MAX)
                win, org = tip_window(P, tip)
                over = None
                if hold >= 3 and image is not None:  # a held tip: the band may go on beyond a grain it passed over
                    from . import tracer
                    over = tracer.grain_mask(tip_window(image(b), tip)[0])
                ahead = streamline.trace(win, tip - org, heading, max_len=reach + streamline.RAY, over=over,
                                         over_gap=OVER_GAP)
                ahead = streamline.end_extension(win, ahead) + org
                s_ahead = routes.arc(ahead)
                new = None
                sl = G.nodes_at(b)
                if sl.stop > sl.start and len(ahead) >= 2:
                    near = np.flatnonzero((np.abs(G.xy[sl] - tip).max(axis=1) <= reach + 6) & (G.v[sl] >= det_min))
                    if len(near):
                        dd = routes.dist_to(G.xy[sl][near], ahead)
                        # arc position of each near node along the trace ahead
                        k_on = near[dd <= ON_TRACE]
                        if len(k_on):
                            pos = np.array([s_ahead[int(np.argmin(np.hypot(*(ahead - G.xy[sl][k]).T)))] for k in k_on])
                            ok = (pos >= 1.0) & (pos <= reach)
                            if ok.any():
                                j = int(np.argmax(np.where(ok, pos + 4.0 * G.v[sl][k_on], -1.0)))
                                new, how = float(pos[j]) + 1.5, "det"   # the peak sits ~1.5 px behind the apex
                if new is None and len(ahead) >= 2 and 1.0 <= s_ahead[-1] <= reach and s_ahead[-1] > 2.0:
                    new, how = float(s_ahead[-1]), "end"                # the band itself ends within reach
                if new is not None:
                    ext = routes.cut(ahead, min(new, s_ahead[-1]), 0.0)
                    body = routes.resample(np.vstack([body, ext[1:]]), STEP)[0]
                    hold = 0
                else:
                    hold += 1
        else:
            found = 1.0
        arcs.append(float(routes.arc(body)[-1]))
        out["bins"].append(b)
        out["arc"].append(float(routes.arc(body)[-1]))
        out["tip"].append(body[-1].copy())
        out["found"].append(found)
        out["moved"].append(how)
        if (b - b0) % 10 == 0 or b == last_bin:
            out["bodies"][b] = body.copy()
    return out


def main(movie: str, pred_path: str, verbose: bool = True):
    from sparsetrack.analyze import Params, followed_drift, hold_nan
    from tubetracker.app import overlay
    from prototypes.four_movies.exit_oracle import run_data
    cache, _, labels = MOVIES[movie]
    lab = json.loads((REPO / labels).read_text())
    meta = json.loads((REPO / cache / "meta.json").read_text())
    rs, nb, fpb = int(meta.get("ref_start", 0)), int(meta["n_bins"]), int(meta["frames_per_bin"])
    predd = json.loads((REPO / pred_path).read_text())
    pred = {g["id"]: g for g in predd["grains"]}
    vmax = float(predd.get("params", {}).get("vmax_px", VMAX))
    G = Graph(movie)
    rend = Renderer(*stack.load(REPO / cache))
    maps = Maps(Renderer(*stack.load(REPO / cache / PROB)))
    census = json.loads((REPO / cache / "grains.json").read_text())["grains"]
    data = run_data(f"snake_{movie}", REPO / cache, REPO / pred_path)
    from .drifts import followed
    drifts = followed(movie)
    rows, t0 = [], time.time()
    for gid, gl in lab["grains"].items():
        if gl.get("excluded") or gid not in pred:
            continue
        res = pred[gid]
        frames = np.asarray(res["length"]["frames"])
        L = np.asarray(res["length"]["px"], float)
        bins_of = frames // fpb
        g = next(c for c in census if c["id"] == gid)
        drift = drifts[gid]
        stored_drift = tiptraj.drift_per_bin(res, rs, nb)
        rec = {**data.grain(gid), "human": []}
        track, i0 = None, None
        for i in np.flatnonzero(L >= HAND)[:1]:
            b = int(bins_of[i])
            t = overlay.tube_at(rec, b)  # the stored reading's drawn tube then (field coordinates, its own drift)
            if t and len(t) >= 3:
                k = max(int(i) - SPEED_BINS, int(np.flatnonzero(L > 0)[0]))
                speed0 = float(L[i] - L[k]) / max(int(i) - k, 1)
                track, i0 = follow(G, maps, np.asarray(t, float), b, drift, g, vmax=vmax, speed0=speed0,
                                   image=lambda bb: registered(rend, bb)), int(i)
        for b, t in (lab["labels"][gid].get("traces") or {}).items():
            if t["state"] != "full":
                continue
            b = int(b)
            H = np.asarray(t["path_xy_ref"], float)
            h = float(t["length_px"])
            i = int(np.argmin(np.abs(frames - (t.get("source_frame") or b * fpb + fpb // 2))))
            row = {"gid": gid, "bin": b, "h": h, "L_old": float(L[i]), "after": track is not None and b > int(bins_of[i0])}
            tips = (res.get("tip") or {}).get("xy")
            if tips is not None and tips[i] is not None and L[i] > 0:
                row["tip_old"] = float(np.hypot(*(np.asarray(tips[i], float) + stored_drift[b] - H[-1])))
            if row["after"]:
                k = track["bins"].index(b)
                row["tip_new"] = float(np.hypot(*(track["tip"][k] - H[-1])))
                row["L_new"] = float(L[i0] + track["arc"][k] - track["arc"][0])
                row["found"] = track["found"][k]
            tol_t, tol_l = max(5.0, 0.1 * h), max(2.0, 0.1 * h)
            row["old_tip_ok"], row["new_tip_ok"] = row.get("tip_old", 1e9) <= tol_t, row.get("tip_new", 1e9) <= tol_t
            row["old_len_ok"], row["new_len_ok"] = abs(row["L_old"] - h) <= tol_l, abs(row.get("L_new", -1e9) - h) <= tol_l
            rows.append(row)
    after = [r for r in rows if r["after"]]
    print(f"{movie}: {len(rows)} FULL traces; {len(after)} after a handover ({time.time() - t0:.0f} s)")
    for name, sel in (("all after handover", lambda r: True), ("< 60 px", lambda r: r["h"] < 60),
                      ("60-200 px", lambda r: 60 <= r["h"] < 200), (">= 200 px", lambda r: r["h"] >= 200)):
        s = [r for r in after if sel(r)]
        if s:
            print(f"   {name:>18}: n {len(s):2d} | tip in tolerance: stored {sum(r['old_tip_ok'] for r in s):2d}, followed "
                  f"{sum(r['new_tip_ok'] for r in s):2d}, either {sum(r['old_tip_ok'] or r['new_tip_ok'] for r in s):2d} | length in "
                  f"tolerance: stored {sum(r['old_len_ok'] for r in s):2d}, followed {sum(r['new_len_ok'] for r in s):2d}, either "
                  f"{sum(r['old_len_ok'] or r['new_len_ok'] for r in s):2d} | length AND tip: stored "
                  f"{sum(r['old_len_ok'] and r['old_tip_ok'] for r in s):2d}, followed {sum(r['new_len_ok'] and r['new_tip_ok'] for r in s):2d}")
    if verbose:
        for r in sorted(after, key=lambda r: (r["gid"], r["bin"])):
            if r["h"] >= 40:
                mark = "<- gained" if r["new_len_ok"] and not r["old_len_ok"] else "<- LOST" if r["old_len_ok"] and not r["new_len_ok"] else ""
                print(f"     {r['gid']} b{r['bin']:>3} you {r['h']:6.1f} | stored {r['L_old']:6.1f} tip {r.get('tip_old', float('nan')):6.1f} | "
                      f"followed {r['L_new']:6.1f} tip {r['tip_new']:6.1f} fit {r['found']:.2f} {mark}")
    return rows


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
