"""Following one tube from a place where it is known.

The tip detector marks every growing tip; which tip is whose is left to the reader's search, which loses long tubes
where they cross others. The follower is a network of the same kind with two more inputs - the tube's own earlier
body as a line, and a spot at its end - and one question: where is the end of THIS tube now, and its body up to
there? (prototypes/follow_tube: how it is trained, and its tests.)

``Follower.run`` starts from a tube that is known at one bin (a trace a person drew or confirmed) and goes
``STRIDE`` bins a step to a later bin, feeding each answer back as the next earlier body. At every step the last
``REFIT`` px of the body are found again on the network's body map (tubes sway), a tube never gets shorter, and the
reach widens by ``WIDEN`` px for every bin the tube has not grown (a tip hidden at a crossing comes out further on).

Leave one movie out (10 Dec 2026, four movies, each read by a follower that never saw it): from an annotator's trace
to the grain's next one, 132 of 202 lengths within tolerance against 115 for the 0.10.0 reader (and for the reviewed
curve given the first trace); tubes of 200 px or more 12 of 28 against 3. Started from the reader's own young tube
instead of a person's trace it only ties with the reader (181 against 183 of 291); relayed with the reader
(``relay_reading``, the analysis' default from 0.11.0) it reads 195 against 183."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

MODEL = Path(__file__).parent / "models" / "follow_v1_all.pt"
HALF = 96            # the crop round the tube's end, px (a half side)
REFIT = 70.0         # px of the body before its end that are found again at every step
STRIDE = 2           # bins a step
THR = 0.3            # an answer weaker than this: the tube is left as it was
WIDEN = 1.0          # px of reach added per bin the tube has not grown
REACH = (10.0, 12.0, 90.0)   # px a bin, px more, and the most
SNAP = "across"      # how the point the body is found again from is put on the tube: "across" the tube only, or
                     # anywhere in a "window" of 13 px (until 10 Dec 2026: it then also moved along the tube, forward
                     # or back, in half the steps, which left kinks in the body)
_NETS: dict = {}


def load(path: str | Path = MODEL, device: str | None = None):
    """The follower network (seven inputs: the tip detector's five, the earlier body, its end), kept once loaded."""
    import torch
    from .learned import _unet
    from .tiptraj import DET_CHANNELS3
    key = f"{Path(path).resolve()}|{device}"
    if key not in _NETS:
        if device is None:
            device = "mps" if torch.backends.mps.is_available() else "cpu"
        ck = torch.load(str(path), map_location="cpu", weights_only=False)
        net = _unet(tuple(ck["widths"]), "batch", in_ch=len(DET_CHANNELS3) + 2)
        net.load_state_dict(ck["state"])
        _NETS[key] = net.eval().to(device)
    return _NETS[key]


def arc(line: np.ndarray) -> np.ndarray:
    return np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(line, axis=0).T))])


def prior_channels(line: np.ndarray, size: int) -> np.ndarray:
    """(2, size, size): the earlier body as a soft line, and a spot (sigma 3 px) at its end; pixel-centre coordinates."""
    body = np.zeros((size, size), np.float32)
    if len(line) >= 2:
        cv2.polylines(body, [np.round(line * 8).astype(np.int32)], False, 1.0, thickness=3, lineType=cv2.LINE_AA, shift=3)
    body = cv2.GaussianBlur(body, (0, 0), 1.0)
    jj, ii = np.meshgrid(np.arange(size, dtype=np.float32), np.arange(size, dtype=np.float32))
    spot = np.exp(-((jj - line[-1][0]) ** 2 + (ii - line[-1][1]) ** 2) / 18.0).astype(np.float32)
    return np.stack([np.minimum(body * 1.5, 1.0), spot])


VIEWS = ((0, 0), (1, 2), (0, 2), (1, 0))   # (mirrored, quarter turns) the answer is averaged over: as it is, upside
                                           # down, turned half round, left to right


def answer(net, x: np.ndarray, old: np.ndarray, views=None) -> tuple[np.ndarray, np.ndarray]:
    """(tip map, body map) for the image inputs ``x`` (5, n, n) and the earlier body ``old`` (crop coordinates): the
    mean over ``views`` (default VIEWS). A tube has no up or down, the network's small leanings do (held out, the
    relay with four views against one: 198 of 291 lengths against 195, no movie worse)."""
    import torch
    views = VIEWS if views is None else views
    inp = np.concatenate([x, prior_channels(old, x.shape[-1])]).astype(np.float32)
    seen = np.stack([np.rot90(inp[:, :, ::-1] if f else inp, k, axes=(1, 2)) for f, k in views])
    with torch.no_grad():
        y = torch.sigmoid(net(torch.from_numpy(seen.copy()).to(next(net.parameters()).device))).cpu().numpy()
    y = [np.rot90(v, -k, axes=(1, 2)) for v, (_, k) in zip(y, views)]
    y = np.mean([v[:, :, ::-1] if f else v for v, (f, _) in zip(y, views)], axis=0)
    return y[0], y[1]


def anchor(bd: np.ndarray, old: np.ndarray, ia: int, mode: str | None = None, reach: int = 6) -> tuple[int, int]:
    """(row, column) the body is found again from: point ``ia`` of the earlier body ``old`` (crop coordinates), moved
    onto the tube where the body map ``bd`` shows it within ``reach`` px (at least 0.3). "across": along the body's
    normal only, to the middle of the run of the map round its maximum there (the nearest of equal maxima), so the
    anchor stays where it is along the tube; "window": to the map's maximum in the square window."""
    ay, ax = int(round(old[ia][1])), int(round(old[ia][0]))
    if ia <= 0:
        return ay, ax
    h, w = bd.shape
    if (mode or SNAP) == "window":
        win = bd[max(ay - reach, 0):ay + reach + 1, max(ax - reach, 0):ax + reach + 1]
        wy, wx = np.unravel_index(int(np.argmax(win)), win.shape)
        return (max(ay - reach, 0) + wy, max(ax - reach, 0) + wx) if win[wy, wx] >= 0.3 else (ay, ax)
    u = old[min(ia + 3, len(old) - 1)] - old[max(ia - 3, 0)]
    n = float(np.hypot(*u))
    if n < 1e-6:
        return ay, ax
    nx, ny = -u[1] / n, u[0] / n
    ks = np.arange(-reach, reach + 1)
    xs = np.round(old[ia][0] + ks * nx).astype(int)
    ys = np.round(old[ia][1] + ks * ny).astype(int)
    inside = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
    v = np.where(inside, bd[np.clip(ys, 0, h - 1), np.clip(xs, 0, w - 1)], -1.0)
    top = float(v.max())
    if top < 0.3:
        return ay, ax
    best = np.flatnonzero(v >= top - 1e-6)
    k = int(best[np.argmin(np.abs(ks[best]))])
    lo = hi = k
    while lo > 0 and v[lo - 1] >= 0.7 * top:
        lo -= 1
    while hi < len(ks) - 1 and v[hi + 1] >= 0.7 * top:
        hi += 1
    mid = (lo + hi) // 2
    if (lo + hi) % 2 and abs(ks[mid + 1]) < abs(ks[mid]):  # an even run: the nearer of its two middle points
        mid += 1
    return int(ys[mid]), int(xs[mid])


def smooth(route: np.ndarray, n: int = 5) -> np.ndarray:
    if len(route) < n + 2:
        return route
    k = np.ones(n) / n
    sm = np.stack([np.convolve(np.pad(route[:, a], n // 2, mode="edge"), k, mode="valid") for a in (0, 1)], 1)
    sm[0], sm[-1] = route[0], route[-1]
    return sm


def measure(body: np.ndarray) -> float:
    """A line's length as a tube's: resampled 2 px apart and smoothed over ~14 px (the joins of the pieces found
    again at each step would otherwise add their kinks)."""
    from .tiptraj import _resample
    if len(body) < 2:
        return 0.0
    return float(arc(smooth(_resample(body, 2.0)[0], 7))[-1])


class Follower:
    """The follower on one movie's cache (``renderer``: sparsetrack.render.Renderer; ``meta``: the cache's)."""

    def __init__(self, renderer, meta: dict, net=None):
        from .exitpoint import Inputs
        self.R, self.net = renderer, net if net is not None else load()
        self.rs, self.nb = int(meta.get("ref_start", 0)), int(meta["n_bins"])
        self.inputs = Inputs(renderer, self.rs, self.nb)
        self.first, self.last = self.rs + 7, self.nb - 2   # the bins the network's inputs exist for
        self._centre = None

    def step(self, b: int, body: np.ndarray, L: float, thr: float, reach: float) -> tuple[np.ndarray, float, float]:
        """The tube at bin ``b`` given its earlier body (reference coordinates, already moved with its grain) of
        length ``L``: (body, length, the answer's strength)."""
        from skimage.graph import MCP_Geometric
        from .tiptraj import DET_CHANNELS3, _resample
        S = 2 * HALF
        cx = float(np.clip(round(body[-1][0]), HALF + 4, self.R.width - HALF - 4))
        cy = float(np.clip(round(body[-1][1]), HALF + 4, self.R.height - HALF - 4))
        x0, y0 = cx - HALF + 0.5, cy - HALF + 0.5
        old = body - [x0, y0]
        if (cx, cy) != self._centre:          # crops are kept for one centre (a tube that stands still reuses them)
            self.inputs.forget()
            self._centre = (cx, cy)
        hm, bd = answer(self.net, self.inputs.at(b, cx, cy, HALF, DET_CHANNELS3), old)
        jj, ii = np.meshgrid(np.arange(S), np.arange(S))
        hm = np.where(np.hypot(jj - old[-1][0], ii - old[-1][1]) <= reach, hm, 0.0)
        y, x = np.unravel_index(int(np.argmax(hm)), hm.shape)
        v = float(hm[y, x])
        if v < thr:
            return body, L, v
        a = arc(old)
        d_body = np.hypot(old[:, 0] - x, old[:, 1] - y)
        j = int(np.argmin(d_body))
        if d_body[j] <= 6.0 and a[-1] - a[j] > 8.0:
            return body, L, v                                    # back on the old body: not shorter, left as it was
        ia = int(np.searchsorted(a, max(a[-1] - REFIT, 0.0)))    # the body is found again from here on
        while ia < len(old) - 1 and not (4 <= old[ia][0] <= S - 5 and 4 <= old[ia][1] <= S - 5):
            ia += 1
        ay, ax = anchor(bd, old, ia)                             # moved onto the tube, if the map shows it near
        mcp = MCP_Geometric(1.0 / (bd.astype(np.float64) + 0.05))
        mcp.find_costs([(ay, ax)], [(y, x)])
        route = smooth(_resample(np.array(mcp.traceback((y, x)), float)[:, ::-1], 2.0)[0])
        new = np.vstack([body[:ia], route + [x0, y0]])
        L_new = L + measure(new) - measure(body)                 # the change of the line's own length
        if L_new < L - 0.1 * max(L, 20.0):                       # much shorter than it was: not believed
            return body, L, v
        return new, L_new, v

    def run(self, start_bin: int, path, L: float, end_bin: int, drift: np.ndarray, stride: int = STRIDE,
            thr: float = THR, widen: float = WIDEN, relay=None, cancel=None, routes_every: int = 0) -> dict:
        """From a tube known at ``start_bin`` (``path``: reference coordinates, exit first; ``L``: its length) to
        ``end_bin``. ``drift``: (bins, 2), where the tube's grain is at every bin (the tube is moved with it).
        ``relay(bin) -> (path, length) | None``: another reading of the tube; where it has got further by over 10%
        (5 px), the follower carries on from it. ``cancel() -> bool`` stops it early.
        Returns {"bins", "px", "strength"} at every step, ``"tips"`` (n, 2) and, every ``routes_every`` steps and at
        the last, ``"routes"`` {bin: body}; tips and routes in the grain's own frame (reference less drift)."""
        from .tiptraj import _resample
        drift = np.asarray(drift, float)
        body, b, grew = np.asarray(path, float), int(start_bin), int(start_bin)
        end_bin = min(int(end_bin), self.last)
        bins, px, strength, tips, routes, n = [], [], [], [], {}, 0
        while b < end_bin and not (cancel is not None and cancel()):
            nb_ = min(b + stride, end_bin)
            body = body + drift[nb_] - drift[b]
            if nb_ >= self.first:
                if relay is not None:
                    alt = relay(nb_)
                    if alt is not None and alt[1] > L + max(5.0, 0.1 * alt[1]):
                        body, L, grew = np.asarray(alt[0], float), float(alt[1]), nb_
                L0 = L
                body, L, v = self.step(nb_, body, L, thr, min(REACH[0] * (nb_ - b) + REACH[1] + widen * (b - grew), REACH[2]))
                if L > L0 + 0.5:
                    grew = nb_
            else:
                v = 0.0
            b, n = nb_, n + 1
            bins.append(b); px.append(L); strength.append(v); tips.append(body[-1] - drift[b])
            if routes_every and (n % routes_every == 0 or b >= end_bin):
                # smoothed as ``measure`` reads it: the pieces found again at each step join with small kinks, and the
                # route is drawn cut to the length (a kinked one would end short of the tip)
                kept = smooth(_resample(body, 2.0)[0], 7) if len(body) >= 2 else body
                routes[b] = (kept - drift[b]).astype(np.float32)
        return {"bins": np.array(bins, int), "px": np.array(px, float), "strength": np.array(strength, float),
                "tips": np.array(tips, float).reshape(-1, 2), "routes": routes}


# ---------------------------------------------------------------------------- a whole reading, relayed
START_PX = 25.0      # the follower starts on the reader's own tube at the first bin it is this long
ROUTES_EVERY = 5     # its body is kept as the drawn route every this many steps (and at the last)


def relay_reading(res: dict, renderer, meta: dict, p=None, net=None, cancel=None, maps: dict | None = None) -> dict:
    """A germinated grain's reading carried on by the follower (``Params.follow = "relay"``, the default), in a copy.

    Young tubes are what the reader reads best, so the follower starts on the reader's own tube at the first bin it is
    ``START_PX`` long and goes to the movie's end (or to where the grain was lost). Wherever the reader's own reading
    has got further than the follower's by over 10% (5 px), the follower carries on from the reader's tube: the two
    relay each other past the crossings each alone stalls at. From the start on, the lengths, tips and drawn routes
    are the follower's (lengths made never to shrink); before it, the reader's. Flag ``follower:relay_from:<frame>``.

    Leave one movie out (10 Dec 2026, through the whole analysis): 195 of 291 traced lengths within tolerance against
    183 for the reader alone (95% interval of the difference +2 to +23 over grains; sparse movie 78 against 75 of
    104, movie 2 33 and 33 of 54, movie 1 36 against 34 of 50, wild type 48 against 41 of 83), length and tip 174
    against 169, onsets the same; tubes of 200 px or more 7 of 19 against 2; the median error of tubes of 60 px or
    more on the two densest movies -2 px against -10 and -13.

    ``maps`` ({"prob": the tube maps' renderer, "det": the tip maps, "det_scale", "others": the other grains}): the
    result is then settled against tubes traced afresh through crossings (``sparsetrack.crossing``)."""
    from .report import turned_path
    from .routes import cut, keep_once
    from .tiptraj import _isotonic, drift_per_bin
    px = np.asarray((res.get("length") or {}).get("px") or [], float)
    unread = res.get("status") == "no_emergence_by_end" and maps is not None      # was a tube seen all the same?
    if not len(px) or not (unread or str(res.get("status", "")).startswith("emerged") and len(res.get("path") or []) >= 2):
        return res
    if unread:
        px = np.zeros(len(px))
    frames = res["length"]["frames"]
    fpb, nb = int(meta["frames_per_bin"]), int(meta["n_bins"])
    rs = int(frames[0]) // fpb
    drift = drift_per_bin(res, rs, nb + 1)
    pred = {"params": {"rot_pivot": getattr(p, "rot_pivot", None)}}
    end = nb - 2
    if res.get("observed_until_frame") is not None:           # the grain was lost: nothing is read after that
        end = min(end, int(res["observed_until_frame"]) // fpb)

    def own(t: int):
        q = turned_path(res, t, pred)
        return cut(q, float(px[t])) if len(q) >= 2 else None

    def relay(b: int):
        t = b - rs
        if not 0 <= t < len(px) or px[t] < START_PX:
            return None
        q = own(t)
        return None if q is None or len(q) < 2 else (q + drift[b], float(px[t]))
    rtips = np.asarray((res.get("tip") or {}).get("xy") or np.full((len(px), 2), np.nan), float)
    if len(rtips) != len(px):
        rtips = np.full((len(px), 2), np.nan)
    L, tips, flags = px.copy(), [list(t) for t in (res.get("tip") or {}).get("xy") or []], []
    if len(tips) != len(px):
        tips = [[round(float(res["x"]), 2), round(float(res["y"]), 2)] for _ in px] if unread else tips
    seen = None
    per_bin, bodies = [None] * len(px), {}
    big = np.flatnonzero(px >= START_PX)
    F = Follower(renderer, meta, net) if len(big) else None
    t0 = max(int(big[0]), F.first - rs) if len(big) else len(px)
    start = own(t0) if rs + t0 < end else None
    if start is not None and len(start) >= 2:
        r = F.run(rs + t0, start + drift[rs + t0], float(px[t0]), end, drift, relay=relay, cancel=cancel, routes_every=1)
        if cancel is not None and cancel():
            return res
        if len(r["bins"]):
            at = r["bins"] - rs                                # the steps' places in the series
            bodies = {int(b) - rs: r["routes"][b] for b in r["routes"]}
            kept = [int(b) for n, b in enumerate(r["bins"], 1) if n % ROUTES_EVERY == 0 or n == len(r["bins"])]
            for t in range(t0 + 1, len(px)):
                k = min(int(np.searchsorted(at, t)), len(at) - 1)     # the first step at or after this bin (the last: held)
                L[t] = r["px"][k]
                if t < len(tips):
                    tips[t] = [round(float(v), 2) for v in r["tips"][k]]
                per_bin[t] = r["routes"][kept[min(int(np.searchsorted(kept, rs + t)), len(kept) - 1)]]
            if len(L) > t0 + 1:   # a tube does not shrink: the nearest curve that never does (as the tip reader's lengths)
                L[t0 + 1:] = np.maximum(_isotonic(L[t0 + 1:]), L[t0])
            flags.append(f"follower:relay_from:{frames[t0]}")
    before = L.copy()
    if maps is not None:
        from . import crossing
        s = crossing.settle(L, 8, {"px": px, "tips": rtips, "line": own}, bodies, maps["prob"],
                            maps["det"], maps["det_scale"], {"x": res["x"], "y": res["y"], "r": res.get("r")}, drift, rs, end + 1, maps["others"])
        if s is not None:
            L = s["px"]
            at = sorted(s["tips"])
            for t in np.flatnonzero(s["apart"]) if at else ():
                k = at[min(int(np.searchsorted(at, t)), len(at) - 1)]
                if t < len(tips):
                    tips[t] = [round(float(v), 2) for v in s["tips"][k]]
                per_bin[t] = s["routes"][k]
            seen = s["onset"] if at else None
            if seen is not None:
                flags.append(f"seen_before_onset:{res.get('onset_frame') if not unread else 'unread'}")
            if bool((s["apart"] & (np.arange(len(px)) >= (int(np.flatnonzero(px)[0]) if px.any() else 0))).any()) and not unread:
                flags.append(f"settled_at_crossing:{frames[max(s['from'], int(np.flatnonzero(px)[0]))]}")
    if not flags:
        return res if maps is None or not maps.get("keep") else {**res, "px_before_crossings": [round(float(v), 2) for v in before]}
    out = dict(res)
    out["length"] = {"frames": frames, "px": [round(float(v), 2) for v in L]}
    out["final_length_px"] = round(float(L[-1]), 2)
    if tips:
        out["tip"] = {"frames": (res.get("tip") or {}).get("frames") or frames, "xy": tips}
    if seen is not None:                       # out before it was read: the onset goes back to when it was first seen
        out["onset_frame"], out["onset_interval"] = int(frames[seen]), [int(frames[seen - 1]) if seen else None, int(frames[seen])]
        if unread:
            line = np.asarray(per_bin[max(i for i, q in enumerate(per_bin) if q is not None)], float)
            out["status"], out["path"] = "emerged_within", [[round(float(x), 2), round(float(y), 2)] for x, y in line]
            out["exit_xy"] = out["path"][0]
    by_bin = keep_once(per_bin, res.get("path_by_bin"))
    if by_bin:
        out["path_by_bin"] = by_bin
    out["flags"] = list(res.get("flags", [])) + flags
    if maps is not None and maps.get("keep"):
        out["px_before_crossings"] = [round(float(v), 2) for v in before]
    return out


# ---------------------------------------------------------------------------- one tip, one tube
NEAR, LEAP, STAY = 10.0, 8.0, 10   # px: two tubes' ends this near are one end; a longer move than this within two bins is
                                   # a leap, not growth; bins they share it for


def shared_tips(grains: list[dict], meta: dict) -> dict[str, tuple[int, str]]:
    """{grain: (bin, other grain)}: readings that leapt onto a tip another tube was already on, and when.

    Every grain is read by itself, so in a crowded field two readings can end on one tip, and one of them is wrong. The
    one whose tip it is was growing there; the other came by a leap (16-170 px on the labelled movies). Held out (bench
    v12), the last length of the grains this picks was wrong 8 times of 10 (others 27 of 78), by 26% at the median
    (others 4%); with the readings settled at crossings (0.13.0) 6 of 11 (others 21 of 77); by the model's own confidence they came up to 24th in their check list. Giving the tip back and
    following them again does not help: they stay where they were (prototypes/follow_tube/own.py)."""
    from .tiptraj import drift_per_bin
    nb, fpb = int(meta["n_bins"]), int(meta["frames_per_bin"])
    ends = {}
    for res in grains:
        px = np.asarray((res.get("length") or {}).get("px") or [], float)
        xy = np.asarray((res.get("tip") or {}).get("xy") or [], float)
        if not str(res.get("status", "")).startswith("emerged") or len(px) < 2 or len(xy) != len(px):
            continue
        b0 = int(res["length"]["frames"][0]) // fpb
        at = np.arange(len(px)) + b0
        until = res.get("observed_until_frame")
        on = (px >= START_PX) & np.isfinite(xy[:, 0]) & (at <= (nb if until is None else int(until) // fpb))
        E = np.full((nb + 1, 2), np.nan)
        E[at[on]] = xy[on] + drift_per_bin(res, b0, nb + 1)[at[on]]
        ends[res["id"]] = E
    out: dict[str, tuple[int, str]] = {}
    ids = sorted(ends)
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            near = np.flatnonzero(np.hypot(*(ends[a] - ends[b]).T) <= NEAR)
            if len(near) < STAY:
                continue
            k = int(near[0])

            def leap(E):                                 # the longest move within two bins, up to where they met
                m = [float(np.hypot(*(E[t] - E[t - 2]))) for t in range(max(k - 2, 2), k + 1)]
                return max([v for v in m if np.isfinite(v)], default=0.0)
            la, lb = leap(ends[a]), leap(ends[b])
            if max(la, lb) <= LEAP:
                continue
            g, o = (a, b) if la > lb else (b, a)
            if g not in out or k < out[g][0]:
                out[g] = (k, o)
    return out
