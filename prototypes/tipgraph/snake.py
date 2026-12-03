"""A tube followed as a whole through time (a stretching open contour on the tube maps, grown only at its tip).

The body at one bin is a polyline from the grain to the tip. To the next bin it (1) moves with the grain (the
followed drift), (2) is fitted again to that bin's tube map inside a corridor of ``corridor`` px either side (each
vertex to the middle of the band it is on, as ``learned.centre_route`` centres a route; smoothed along the body):
sway, bending and a tube pushed a few px are followed, and a web of other tubes is not searched; (3) is changed only
at its tip: the band is traced on ahead of the tip (``streamline.trace``, straight through crossings) for as far as
the tube can have grown since it last moved (``VMAX`` px a bin), and the tip goes to the detected tip farthest along
that trace (``Graph`` nodes within ``on_trace`` px of it), else to the trace's end if the band itself ends within
reach; else it holds. Where the band at the tip has gone (the last ``back`` px of the body off the map), the tip
retreats to the body's last point on the map. The options are ``CFG``; ``sweep.py`` scores settings of them.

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
MIN_P, MAX_W = 0.35, 14.0
SMOOTH = 4          # vertices either side the fitted shifts are median-filtered over
VMAX = 4.5          # px a bin a tip may advance when the movie's own cap is not given
SPEED_BINS = 12     # the tube's own recent speed: its advance over this many bins
HALF = 72           # half-size of the window the band ahead is traced in
# the follower's options (``follow(cfg=...)`` overrides)
CFG = dict(
    corridor=6.0,       # the fit's reach either side of the body (px)
    reach0=5.0, reach_max=70.0,
    speed="cap",        # how far a tip may advance a bin: "cap" the movie's cap; "own" speed_k x its recent speed + speed_0
    speed_k=2.0, speed_0=1.5,   # ("own": never below half the cap)
    on_trace=3.5,       # a detected tip belongs to the band ahead if this near its trace
    det_min=0.08, det_rel=0.0,  # a detected tip counts from det_min and from det_rel x the movie's detector scale
    end=True,           # the tip goes to the band's end when it ends within reach and no tip is detected
    back=6.0,           # the tip's band gone over this many px: back to the body's last point on the map (0: never)
    over_gap=40.0,      # px a tip held for over_hold bins may cross a grain (0: never)
    over_hold=3,
    arc_step=2.0,       # the body's length is that of its points every arc_step px (2: every vertex; the fit's
                        # sideways jitter of +-0.5 px at 2 px lengthens a body by a tenth)
    gap_hold=10 ** 6,   # a tip held longer than this many bins does not cross a gap in the map (a passer-by ahead)
    stored=False,       # the stored reading's tube carries the body on where it continues it (``Tube(stored=)``)
    stored_min=3.0, stored_px=4.0, stored_share=0.9, stored_turn=60.0,
)


def measure(body: np.ndarray, step: float) -> float:
    """The body's length: the polyline through its points every ``step`` px of arc."""
    if step <= STEP or len(body) < 3:
        return float(routes.arc(body)[-1])
    return float(routes.arc(routes.resample(body, step)[0])[-1])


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


def refit(maps: Maps, b: int, body: np.ndarray, rim: float, centre: np.ndarray, corridor: float = 6.0) -> tuple[np.ndarray, float]:
    """``body`` fitted to bin b's map inside the corridor; and the share of it (beyond the rim) found on a band."""
    pts, _ = routes.resample(body, STEP)
    if len(pts) < 4:
        return pts, 1.0
    nrm = routes.normals(pts)
    offs = np.arange(-corridor, corridor + 1e-6, 0.5)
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


class Frames:
    """The registered frame of a bin, the last one kept (many tubes ask for the same bin)."""

    def __init__(self, rend: Renderer):
        self.rend, self._b, self._img = rend, None, None

    def __call__(self, b: int) -> np.ndarray:
        if b != self._b:
            self._b, self._img = b, registered(self.rend, b)
        return self._img


class Tube:
    """One tube being followed: ``step(b)`` once per bin from ``b0``; ``out`` holds per bin "arc" (the body's length),
    "tip", "found" (the share of the body the fit found on a band), "moved" (how the tip changed: start, det, end,
    hold, back) and "bodies" (every 10th bin and the last, or all)."""

    def __init__(self, body0, b0: int, drift: np.ndarray, grain: dict, vmax: float = VMAX, speed0: float | None = None,
                 cfg: dict | None = None, keep_bodies: bool = False, stored=None, L0: float = 0.0):
        """``stored``: bin -> (the stored reading's drawn tube, its length), ``L0`` its length at ``b0`` (for the
        "stored" option: the follower's length is L0 + what its body has gained since b0)."""
        self.c = {**CFG, **(cfg or {})}
        self.stored, self.L0 = stored, float(L0)
        self.b0, self.drift, self.grain, self.vmax, self.keep_bodies = int(b0), drift, grain, float(vmax), keep_bodies
        self.centre0 = np.array([grain["x"], grain["y"]], float)
        self.body = routes.resample(np.asarray(body0, float), STEP)[0]
        self.hold = 0
        self.arcs = [measure(self.body, self.c["arc_step"])]
        self.v0 = float(speed0) if speed0 is not None else 0.6 * self.vmax
        self.out = {"bins": [], "arc": [], "tip": [], "found": [], "moved": [], "bodies": {}}

    def carried_on(self, b: int, body: np.ndarray, hold: int):
        """The stored reading's tube beyond this body's tip, if it reads a longer tube that continues this body: the
        body lies along it, it goes on from the tip without a kink, no farther than the tube can have grown."""
        c = self.c
        R, Ls = self.stored.get(b, (None, 0.0))
        if R is None or len(R) < 3 or len(body) < 4:
            return None
        Lf = self.L0 + measure(body, c["arc_step"]) - self.arcs[0]
        if Ls <= Lf + c["stored_min"]:
            return None
        R = routes.resample(R, 1.0)[0]
        far = np.hypot(*(body - (self.centre0 + self.drift[b])).T) > float(self.grain["r"]) + 4.0  # (the starts differ)
        pts = body[far] if far.sum() >= 3 else body
        if np.mean(routes.dist_to(pts, R) <= c["stored_px"]) < c["stored_share"]:
            return None
        d = np.hypot(*(R - body[-1]).T)
        k = int(np.argmin(d))
        if d[k] > c["stored_px"] or k >= len(R) - 2:
            return None
        ext = R[k:]
        if routes.arc(ext)[-1] > c["reach0"] + self.vmax * (1 + hold):
            return None
        a = body[-1] - body[max(0, len(body) - 5)]
        e = ext[min(len(ext) - 1, 10)] - ext[0]
        cos = float(a @ e) / max(float(np.hypot(*a) * np.hypot(*e)), 1e-9)
        if cos < math.cos(math.radians(c["stored_turn"])):
            return None
        return np.vstack([body[-1], ext[1:]])

    def step(self, b: int, G: Graph, maps: Maps, image=None, last: bool = False) -> None:
        c, vmax, body, arcs = self.c, self.vmax, self.body, self.arcs
        how, found = "start", 1.0
        if b > self.b0:
            body = body + (self.drift[b] - self.drift[b - 1])
            centre = self.centre0 + self.drift[b]
            body, found = refit(maps, b, body, float(self.grain["r"]), centre, c["corridor"])
            P = maps.P(b)
            # the tip's band gone: back to the body's last point on the map
            on = maps.at(b, body) >= 0.3
            how = "hold"
            if c["back"] > 0 and len(body) > 4 and not on[-int(c["back"] / STEP):].any() and on.any():
                k = int(np.flatnonzero(on)[-1])
                if routes.arc(body)[-1] - routes.arc(body)[k] <= 4 * vmax + c["back"]:  # a little: the map flickers; a lot: keep
                    body, how = body[:k + 1], "back"
            inside = 2 <= body[-1][0] < P.shape[1] - 2 and 2 <= body[-1][1] < P.shape[0] - 2
            if len(body) >= 3 and inside:  # (a tube at the frame's edge is known only up to it: it holds)
                tip = body[-1]
                d = tip - body[max(0, len(body) - 5)]
                heading = math.atan2(d[1], d[0])
                k0 = max(0, len(arcs) - 1 - SPEED_BINS)
                recent = (arcs[-1] - arcs[k0]) / max(len(arcs) - 1 - k0, 1) if len(arcs) > 3 else self.v0
                step = vmax if c["speed"] == "cap" else min(vmax, max(c["speed_k"] * recent + c["speed_0"], 0.5 * vmax))
                reach = min(c["reach0"] + step * (1 + self.hold), c["reach_max"])
                h0 = self.hold
                win, org = tip_window(P, tip)
                over = None
                if c["over_gap"] > 0 and self.hold >= c["over_hold"] and image is not None:  # the band may go on beyond a grain
                    from . import tracer
                    over = tracer.grain_mask(tip_window(image(b), tip)[0])
                ahead = streamline.trace(win, tip - org, heading, max_len=reach + streamline.RAY, over=over,
                                         over_gap=c["over_gap"], ev=streamline.PointRays(win).ev,
                                         gap_max=streamline.GAP if self.hold <= c["gap_hold"] else 0.0)
                ahead = streamline.end_extension(win, ahead) + org
                s_ahead = routes.arc(ahead)
                new = None
                sl = G.nodes_at(b)
                det_min = max(c["det_min"], c["det_rel"] * G.scale)
                if sl.stop > sl.start and len(ahead) >= 2:
                    near = np.flatnonzero((np.abs(G.xy[sl] - tip).max(axis=1) <= reach + 6) & (G.v[sl] >= det_min))
                    if len(near):
                        dd = routes.dist_to(G.xy[sl][near], ahead)
                        k_on = near[dd <= c["on_trace"]]
                        if len(k_on):  # where along the trace ahead each of those detected tips is
                            pos = np.array([s_ahead[int(np.argmin(np.hypot(*(ahead - G.xy[sl][k]).T)))] for k in k_on])
                            ok = (pos >= 1.0) & (pos <= reach)
                            if ok.any():
                                j = int(np.argmax(np.where(ok, pos + 4.0 * G.v[sl][k_on], -1.0)))
                                new, how = float(pos[j]) + 1.5, "det"   # the peak sits ~1.5 px behind the apex
                if new is None and c["end"] and len(ahead) >= 2 and 1.0 <= s_ahead[-1] <= reach and s_ahead[-1] > 2.0:
                    new, how = float(s_ahead[-1]), "end"                # the band itself ends within reach
                if new is not None:
                    ext = routes.cut(ahead, min(new, s_ahead[-1]), 0.0)
                    body = routes.resample(np.vstack([body, ext[1:]]), STEP)[0]
                    self.hold = 0
                else:
                    self.hold += 1
                if c["stored"] and self.stored is not None:
                    ext = self.carried_on(b, body, h0)
                    if ext is not None:
                        body = routes.resample(np.vstack([body, ext[1:]]), STEP)[0]
                        self.hold, how = 0, "stored"
        self.body = body
        arcs.append(measure(body, c["arc_step"]))
        o = self.out
        o["bins"].append(b), o["arc"].append(arcs[-1]), o["tip"].append(body[-1].copy())
        o["found"].append(found), o["moved"].append(how)
        if self.keep_bodies or (b - self.b0) % 10 == 0 or last:
            o["bodies"][b] = body.copy()


def follow(G: Graph, maps: Maps, body0: np.ndarray, b0: int, drift: np.ndarray, grain: dict, vmax: float = VMAX,
           last_bin: int | None = None, speed0: float | None = None, image=None, cfg: dict | None = None,
           keep_bodies: bool = False) -> dict:
    """The tube with body ``body0`` (field coordinates, grain end first) at bin ``b0``, followed to ``last_bin``."""
    last_bin = G.nb - 1 if last_bin is None else last_bin
    t = Tube(body0, b0, drift, grain, vmax, speed0, cfg, keep_bodies)
    for b in range(b0, last_bin + 1):
        t.step(b, G, maps, image, last=b == last_bin)
    return t.out


def follow_many(G: Graph, maps: Maps, tubes: list[Tube], image=None, last_bin: int | None = None, progress=None) -> list[dict]:
    """Many tubes (grains x settings) followed together bin by bin: each bin's map and frame are read once."""
    last_bin = G.nb - 1 if last_bin is None else last_bin
    if not tubes:
        return []
    for b in range(min(t.b0 for t in tubes), last_bin + 1):
        for t in tubes:
            if t.b0 <= b:
                t.step(b, G, maps, image, last=b == last_bin)
        if progress is not None:
            progress(b)
    return [t.out for t in tubes]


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
                                   image=Frames(rend)), int(i)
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
