"""A second opinion on long tubes: traced afresh in single frames, straight through crossings, and settled over time.

The follower (``sparsetrack/follow.py``) goes step by step, so where a tube meets another it can stop for good or leave
with the other one; trained on the very movie it does no better. The tracer here has no memory: in one time step's tube
map it starts wherever the map leads away from the grain's rim and walks on, at a crossing to the direction with the
most tube ahead that needs the least turn. It runs on into tubes that lie in line and stops at holes in the map - other
mistakes than the follower's: of the wild type's 53 traces of 40 px or more the follower has 32, one of the two 41.

It also sees tubes that were out and not read: what it saw leaving the grain without a break up to the onset moves the
onset back (``merge``; 0.14.0: 204 of 291, the wild type's g059 from bin 276 to 35, annotator 36).

Which to believe is a matter of time (``choose``): a tube grows by a few px a time step. A tracer that runs on gains a
hundred px at once; a follower that is stuck says the same length while no tip is seen at its end, or its body no
longer lies on a tube. So at every time step all answers are laid side by side - the follower's, the reader's, the
tracer's from every start - and the one story through them is kept that has most of its ends at seen tips and its body
on the map, and grows no faster than tubes do. It overrules the follower only where that is in trouble (``in_trouble``: no tip
seen at its end, or its body off the map) and the two are more than ``apart`` px apart: which tube is meant, not how
long exactly.

Leave one movie out (16 Dec 2026, four movies; looks every 3 time steps, from the onset on): 203 of 291 traced lengths within tolerance against 198 for the follower
alone (movie 1 39 against 37 of 50, the wild type 51 against 48 of 83, the other two the same), tubes of 200 px or more
11 of 19 against 7, the mean error of all 9.3 px against 11.0. Without ``in_trouble`` 204, but a healthy reading of 40 px
(annotator 35) became 161. The story's settings varied one at a time, widely: 201 to 205
(``prototypes/follow_tube/arbiter.py``, ``settle.py``)."""
from __future__ import annotations

import math

import cv2
import numpy as np

K, RAY = 48, 14.0                       # directions; px looked ahead along each
FAN, TURN, MAX_TURN = 40.0, 0.35, 12.0  # degrees either side of the heading, the cost of a radian, degrees a px at most
STOP, GAP, OVER_GAP = 0.45, 10.0, 30.0  # evidence ahead below which it stops; px bridged straight on; ... over a grain
REACH_GRAIN = 12                        # px ahead a grain is looked for where the map ends (0: only under the walk)
HALF = 450                              # px round the grain
STRIDE = 1                              # time steps between two looks
UNSEEN = 10                             # a tube seen before the analysis' onset: at most this many time steps not seen
RIM = 0.45                              # the map's evidence outwards from the rim for a start
W = {"base": 0.15, "follower": 0.10, "cap": 1.0, "vmax": 5.0, "slack": 6.0, "jump": 0.5, "switch": 0.15, "on": 0.5,
     "apart": 10.0, "start": 40.0, "seen": 0.3, "lies": 0.6, "span": 15.0}


class Map:
    """One time step's tube map (uint8, P x 250) round a place: what lies ahead of a pixel in each direction (the mean
    along the ray), worked out only where it is asked for. Reference coordinates outside, the crop's inside."""

    THETA = np.arange(K) * 2 * math.pi / K
    _S = np.arange(1.0, RAY + 0.01, 0.5)
    DX, DY = _S[None, :] * np.cos(THETA)[:, None], _S[None, :] * np.sin(THETA)[:, None]
    PAD = int(math.ceil(RAY)) + 2

    def __init__(self, full: np.ndarray, c, half: int | None = None):
        h, w = full.shape
        half = HALF if half is None else half
        x0, y0 = max(int(c[0]) - half, 0), max(int(c[1]) - half, 0)
        self.org = np.array([x0, y0], float)
        self.P = np.asarray(full[y0:min(int(c[1]) + half, h), x0:min(int(c[0]) + half, w)], np.float32) / 250.0
        self.padded = np.pad(self.P, self.PAD)
        blurred = cv2.GaussianBlur(self.P, (0, 0), 2.5)
        self.gy, self.gx = np.gradient(blurred)

    def ahead(self, k, i, j) -> np.ndarray:
        """The evidence from pixel(s) (i, j) in direction(s) ``k`` (arrays broadcast along the last axis but one)."""
        x, y = np.asarray(j)[..., None] + self.PAD + self.DX[k], np.asarray(i)[..., None] + self.PAD + self.DY[k]
        x0, y0 = np.floor(x).astype(np.intp), np.floor(y).astype(np.intp)
        fx, fy = x - x0, y - y0
        P = self.padded
        return (P[y0, x0] * (1 - fx) * (1 - fy) + P[y0, x0 + 1] * fx * (1 - fy) + P[y0 + 1, x0] * (1 - fx) * fy
                + P[y0 + 1, x0 + 1] * fx * fy).mean(axis=-1)


def trace(M: Map, start, heading: float, over: np.ndarray | None = None, max_len: float = 900.0) -> np.ndarray:
    """(n, 2) points 1 px apart (reference coordinates) from ``start`` along the tube it stands on, to its end.
    ``over``: the other grains in the crop (bool): tubes passing under a grain are not marked there, so the walk goes
    straight on across one for up to OVER_GAP px."""
    h, w = M.P.shape
    pos = np.asarray(start, float) - M.org
    fan = int(round(FAN / (360.0 / K)))
    pts, seen = [pos.copy()], {}
    gap, crossing = 0.0, False
    turns = np.arange(-fan, fan + 1)

    def grain_ahead(i: int, j: int, th: float) -> bool:             # the ray thins some px before the map ends at a rim
        d = np.arange(1, REACH_GRAIN + 1)
        x, y = np.round(j + d * math.cos(th)).astype(int), np.round(i + d * math.sin(th)).astype(int)
        ok = (x >= 0) & (x < w) & (y >= 0) & (y < h)
        return bool(over[y[ok], x[ok]].any())
    for _ in range(int(max_len)):
        j, i = int(round(pos[0] - 0.5)), int(round(pos[1] - 0.5))
        if not (2 <= i < h - 2 and 2 <= j < w - 2):
            break
        kc = int(round(heading / (2 * math.pi / K))) % K
        cand = (kc + turns) % K
        dth = np.remainder(M.THETA[cand] - heading + math.pi, 2 * math.pi) - math.pi
        ev = M.ahead(cand, i, j)
        b = int(np.argmax(ev - TURN * np.abs(dth)))
        if ev[b] < STOP:
            on = pos + (gap + 4.0) * np.array([math.cos(heading), math.sin(heading)])
            aj, ai = int(round(on[0] - 0.5)), int(round(on[1] - 0.5))
            if gap < GAP and 0 <= ai < h and 0 <= aj < w and float(M.ahead(kc, ai, aj)) >= STOP:
                gap += 1.0
            elif over is not None and gap < OVER_GAP and ((gap > 0 and crossing) or over[i, j] or grain_ahead(i, j, heading)):
                gap, crossing = gap + 1.0, True
            else:
                break
        else:
            gap, crossing = 0.0, False
            heading += float(np.clip(dth[b], -math.radians(MAX_TURN), math.radians(MAX_TURN)))
        pos = pos + np.array([math.cos(heading), math.sin(heading)])
        j, i = int(np.clip(round(pos[0] - 0.5), 1, w - 2)), int(np.clip(round(pos[1] - 0.5), 1, h - 2))
        n = np.array([-math.sin(heading), math.cos(heading)])      # pulled across the heading to the band's middle
        pos = pos + n * float(np.clip(4.0 * (M.gx[i, j] * n[0] + M.gy[i, j] * n[1]), -0.5, 0.5))
        pts.append(pos.copy())
        seen[(i, j)] = seen.get((i, j), 0) + 1
        if seen[(i, j)] > 6:
            break                                                  # going round in circles
    if gap > 0:
        pts = pts[:max(len(pts) - int(gap), 1)]
    if len(pts) >= 3:                                              # the ray thins before the end: on to the band's end
        d = pts[-1] - pts[max(0, len(pts) - 6)]
        n = float(np.hypot(*d))
        for _ in range(int(RAY) + 2 if n > 1e-6 else 0):
            q = pts[-1] + d / n
            j, i = int(round(q[0] - 0.5)), int(round(q[1] - 0.5))
            if not (0 <= i < h and 0 <= j < w) or M.P[i, j] < 0.5:
                break
            pts.append(q)
    return np.asarray(pts) + M.org


def starts(M: Map, c, r: float) -> list[tuple[np.ndarray, float]]:
    """(place, heading) wherever the map leads outwards from just outside the rim of the grain at ``c``."""
    n = 72
    a = np.arange(n) * 2 * math.pi / n
    k0 = np.round(a / (2 * math.pi / K)).astype(int) % K
    ks = (k0[:, None] + np.arange(-5, 6)[None]) % K
    v = np.zeros(n)
    for rr in (r + 1, r + 4):
        x = np.asarray(c, float)[None] + rr * np.stack([np.cos(a), np.sin(a)], 1) - M.org
        j, i = np.round(x[:, 0] - 0.5).astype(int), np.round(x[:, 1] - 0.5).astype(int)
        ok = (i >= 0) & (i < M.P.shape[0]) & (j >= 0) & (j < M.P.shape[1])
        if ok.any():
            e = M.ahead(ks[ok], np.repeat(i[ok][:, None], 11, 1), np.repeat(j[ok][:, None], 11, 1)).max(axis=1)
            v[ok] = np.maximum(v[ok], e)
    out: list[tuple[np.ndarray, float]] = []
    for m in range(n):
        if v[m] >= RIM and v[m] >= max(v[(m + d) % n] for d in range(-4, 5)) - 1e-9 and \
                not any(abs(math.remainder(a[m] - x[1], 2 * math.pi)) < 0.3 for x in out):
            out.append((np.asarray(c, float) + (r + 2) * np.array([math.cos(a[m]), math.sin(a[m])]), float(a[m])))
    return out


def on_tube(full: np.ndarray, line: np.ndarray, c, r: float) -> float:
    """The share of a drawn tube (reference coordinates) outside its grain that lies on the map, 2 px of play."""
    from .tiptraj import _resample
    q = _resample(np.asarray(line, float), 2.0)[0] if len(line) >= 2 else np.zeros((0, 2))
    q = q[np.hypot(*(q - c).T) > r + 2] if len(q) else q
    if len(q) < 3:
        return 1.0
    h, w = full.shape
    x, y = np.clip(np.round(q[:, 0] - 0.5).astype(int), 2, w - 3), np.clip(np.round(q[:, 1] - 0.5).astype(int), 2, h - 3)
    best = np.zeros(len(q), np.uint8)
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            best = np.maximum(best, np.asarray(full[y + dy, x + dx], np.uint8))
    return float((best >= 100).mean())


def choose(times: np.ndarray, cands: list[list[dict]], w: dict | None = None) -> list[tuple[int, dict]]:
    """The best story: [(time, candidate)], at most one candidate a time. A candidate ({"src", "L", "end", "tip",
    "on"}) earns ``base`` + the strength of the tip seen at its end (and a little for being the follower's), less what
    of its body is not on the map; between two, the length may grow by ``vmax`` px a time step + 8 and shrink by
    ``slack``, the end should have moved no further than the length says, and a change of source costs a little. It
    begins with a tube of at most ``start`` px."""
    w = {**W, **(w or {})}
    nodes = [(float(t), c) for t, cs in zip(times, cands) for c in cs]
    if not nodes:
        return []
    T = np.array([t for t, _ in nodes])
    L = np.array([c["L"] for _, c in nodes], float)
    E = np.array([c["end"] for _, c in nodes], float)
    src = np.array([c["src"] for _, c in nodes])
    pay = w["base"] + np.minimum([c["tip"] for _, c in nodes], w["cap"]) + w["follower"] * (src == "follower") \
        - w["on"] * (1.0 - np.array([c["on"] for _, c in nodes]))
    best, prev = np.where(L <= w["start"], pay, -1e9), np.full(len(nodes), -1)
    for k in range(len(nodes)):
        j = np.flatnonzero(T < T[k])
        if not len(j):
            continue
        dt, dL = T[k] - T[j], L[k] - L[j]
        move = np.hypot(*(E[k] - E[j]).T)
        cost = w["jump"] * np.clip((move - np.abs(dL) - 8.0 - 0.3 * np.sqrt(dt)) / 10.0, 0, 4) + w["switch"] * (src[j] != src[k])
        v = np.where((dL >= -w["slack"]) & (dL <= w["vmax"] * dt + 8.0), best[j] - cost, -1e9) + pay[k]
        m = int(np.argmax(v))
        if v[m] > best[k]:
            best[k], prev[k] = v[m], j[m]
    k = int(np.argmax(best))
    if best[k] <= 0:
        return []
    way = []
    while k >= 0:
        way.append(k)
        k = int(prev[k])
    return [(int(nodes[k][0]), nodes[k][1]) for k in way[::-1]]


def in_trouble(times: np.ndarray, cands: list[list[dict]], n: int, w: dict | None = None) -> np.ndarray:
    """(n,) bool: where the follower may be overruled - in most looks within ``span`` time steps no tip is seen at its
    end (strength under ``seen``) or its body does not lie on a tube (a share under ``lies``). A follower whose tip is
    seen and whose body is on the map is left alone, whatever else could be traced from the grain."""
    w = {**W, **(w or {})}
    ok = np.array([next((c["tip"] >= w["seen"] and c["on"] >= w["lies"] for c in cs if c["src"] == "follower"), False) for cs in cands], float)
    t = np.asarray(times, float)
    if not len(t):
        return np.ones(n, bool)
    return np.array([ok[np.abs(t - i) <= w["span"]].mean() < 0.5 if (np.abs(t - i) <= w["span"]).any() else ok[-1] < 0.5 for i in range(n)])


def merge(px: np.ndarray, times: np.ndarray, cands: list[list[dict]], w: dict | None = None) -> dict | None:
    """The follower's lengths ``px`` (by time, 0 before the analysis' onset) with the story through all candidates put in
    where it belongs: {"px", "apart": (n,) bool, where the story stands, "onset": the onset if it is earlier now, else
    None, "story"}; None where nothing changes. After the onset the story stands where the follower is in trouble and
    the two are more than ``apart`` px apart. Before it, where the tube was seen leaving its grain without a break of
    more than UNSEEN time steps up to the onset: a tube that was out and not read."""
    from .tiptraj import _isotonic
    w = {**W, **(w or {})}
    story = choose(times, cands, w)
    if not story:
        return None
    n, on = np.arange(len(px)), np.flatnonzero(px > 0)
    first = int(on[0]) if len(on) else len(px)
    k = next((i for i, (t, _) in enumerate(story) if t >= first), len(story))      # the story's part before the onset
    begin, last = k, first
    while begin > 0 and last - story[begin - 1][0] <= UNSEEN:
        begin -= 1
        last = story[begin][0]
    story = story[begin:]
    if not story:
        return None
    m = n >= story[0][0]
    new = np.asarray(px, float).copy()
    new[m] = np.interp(n[m], [t for t, _ in story], [c["L"] for _, c in story])
    new[m] = _isotonic(new[m])
    early = m & (n < first)
    apart = early | ((np.abs(new - px) > w["apart"]) & in_trouble(times, cands, len(px), w))
    if not apart.any():
        return None
    out = np.where(apart, new, px)
    out[m] = _isotonic(out[m])
    return {"px": out, "apart": apart, "onset": int(np.flatnonzero(early)[0]) if early.any() else None, "story": story}


def settle(px: np.ndarray, start: int, reader: dict, follower: dict, prob, det, det_scale: float, g: dict, drift: np.ndarray,
           rs: int, end: int, others: list[dict], w: dict | None = None) -> dict | None:
    """The follower's reading against the reader's and the tracer's. ``px``: its lengths by time from ``rs`` on, made
    never to shrink; ``start``: the first time to look at (before the onset: is the tube out already?). ``reader``: {"px", "tips" (grain's frame), "line"(t) -> its drawn tube
    in the grain's frame or None}; ``follower``: {time: body} in the grain's frame. ``prob``: the tube maps' renderer,
    ``det``: the tip maps. Returns None where the story agrees with the follower, else {"px": the lengths, "tips":
    {time: end}, "routes": {time: line}, "from": the first time that differs, "apart": where, "onset": the onset if it
    is earlier now, else None}."""
    r = float(g.get("r") or 12.0)
    h, wd = prob.bins.shape[1:]
    discs = np.zeros((h, wd), np.uint8)
    for o in [g, *others]:
        cv2.circle(discs, (int(round(o["x"])), int(round(o["y"]))), int(math.ceil(float(o.get("r") or 12.0) + 1)), 1, -1)

    def tip(b: int, e) -> float:
        m = det.tip(b)
        if m is None:
            return 0.0
        x, y = int(round(e[0] - 0.5)), int(round(e[1] - 0.5))
        q = m[max(y - 6, 0):y + 7, max(x - 6, 0):x + 7]
        return float(q.max()) / 250.0 / det_scale if q.size else 0.0
    steps = np.array(sorted(follower), int)
    times, cands = [], []
    for t in range(start, min(end - rs, len(px)), STRIDE):
        b = t + rs
        full = np.asarray(prob.bins[b])
        c, cs = np.array([g["x"], g["y"]], float) + drift[b], []
        if len(steps) and abs(steps[k := int(np.argmin(np.abs(steps - t)))] - t) <= 1:
            q = np.asarray(follower[int(steps[k])], float) + drift[b]
            cs.append({"src": "follower", "L": float(px[t]), "end": q[-1] - drift[b], "tip": tip(b, q[-1]), "on": on_tube(full, q, c, r),
                       "line": q - drift[b]})
        if reader["px"][t] > 2 and np.isfinite(reader["tips"][t][0]):
            q = reader["line"](t)
            e = np.asarray(reader["tips"][t], float)
            cs.append({"src": "reader", "L": float(reader["px"][t]), "end": e, "tip": tip(b, e + drift[b]),
                       "on": 1.0 if q is None else on_tube(full, q + drift[b], c, r), "line": q})
        M = Map(full, c)
        x0, y0 = M.org.astype(int)
        over = discs[y0:y0 + M.P.shape[0], x0:x0 + M.P.shape[1]] > 0
        for p0, a in starts(M, c, r):
            p = trace(M, p0, a, over)
            L = 2.0 + float(np.hypot(*np.diff(p, axis=0).T).sum()) if len(p) > 1 else 0.0
            if L >= 8:
                cs.append({"src": "tracer", "L": L, "end": p[-1] - drift[b], "tip": tip(b, p[-1]), "on": 1.0, "line": p - drift[b]})
        times.append(t)
        cands.append(cs)
    got = merge(px, np.array(times), cands, w)
    if got is None:
        return None
    tips, routes = {}, {}
    for t, c in got["story"]:
        if got["apart"][min(t, len(px) - 1)] and c["line"] is not None and len(c["line"]) >= 2:
            tips[t], routes[t] = np.asarray(c["end"], float), np.asarray(c["line"], np.float32)
    return {"px": got["px"], "tips": tips, "routes": routes, "from": int(np.flatnonzero(got["apart"])[0]), "apart": got["apart"],
            "onset": got["onset"]}
