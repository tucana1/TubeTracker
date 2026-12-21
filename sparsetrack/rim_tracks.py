"""Every tube that grows out of a grain, not only the one the analysis reads: tracks round the rim (the second screen
for grains with more than one tube; ``sparsetrack/two_tubes.py`` puts it together with the first, ``multi_tube.py``).

At every ``STEP``-th time step the crossing tracer (``sparsetrack/crossing.py``) is started wherever the tube map leads
away from the rim; starts at about the same angle are linked through time. A tube of the grain's own is *born short*
(``BORN`` px or less) and grows: a tube of a neighbour that reaches the rim is long from its first look on, for the
tracer walks back along it. Two such tracks at once, ``APART`` degrees or more apart, are two tubes - unless

* one was born while something not of the grain's own lay at the rim elsewhere (``arrived``): a foreign tube that passes
  under the grain comes out on the far side born short and growing, like an own one, but it arrived first;
* one ends on the other (``folded``): the same tube, bent back past its own grain.

Its making and its numbers: ``prototypes/multi_tube/README.md`` (16 Dec 2026)."""
from __future__ import annotations

import math

import numpy as np

from . import crossing as X
from .tiptraj import _isotonic

STEP, TURN, GAP = 2, 30.0, 10          # bins a look; degrees a start may turn between looks; bins unseen
BORN, LOOKS, DENSE = 25.0, 12, 0.6     # px at most when first seen; looks at least; share of them it is seen in
GROWN, GREW = 14.0, 6.0                # px long at the end at least, and longer than at the start by
APART, TOGETHER = 40.0, 20             # degrees; bins both are there
SAME_END = 10.0                        # px: two starts whose walks end together are one tube
RING, HELD = (3.0, 10.0), 0.5          # px outside the rim something is looked for in; the map's value that counts
NOT_OWN, WHILE = 35.0, (-12, 6)        # degrees from every own tube; bins round a birth


def looks(frame, r: float, bins) -> list[tuple[int, list[dict], np.ndarray]]:
    """Per look (bin, the tubes leaving the rim, the directions (72) in which anything lies just outside it).
    ``frame(b)`` -> (tube map uint8, the grain's centre in it)."""
    out = []
    th = np.arange(72) * 2 * math.pi / 72
    for b in bins:
        full, c = frame(b)
        M = X.Map(full, c)
        got = []
        for p0, a in X.starts(M, c, r):
            p = X.trace(M, p0, a)
            if len(p) < 2:
                continue
            L = 2.0 + float(np.hypot(*np.diff(p, axis=0).T).sum())
            if L < 6:
                continue
            q = {"a": a, "L": L, "end": p[-1] - c, "line": (p - c).astype(np.float32)}
            twin = next((k for k in got if np.hypot(*(k["end"] - q["end"])) <= SAME_END), None)
            if twin is None:
                got.append(q)
            elif q["L"] < twin["L"]:                        # one tube from two starts: the more direct walk
                got[got.index(twin)] = q
        ring = np.zeros(72)
        for d in np.arange(RING[0], RING[1] + 0.1, 1.0):
            x = np.round(c[0] - M.org[0] + (r + d) * np.cos(th) - 0.5).astype(int)
            y = np.round(c[1] - M.org[1] + (r + d) * np.sin(th) - 0.5).astype(int)
            ok = (x >= 0) & (x < M.P.shape[1]) & (y >= 0) & (y < M.P.shape[0])
            ring[ok] = np.maximum(ring[ok], M.P[y[ok], x[ok]])
        out.append((b, got, ring >= HELD))
    return out


def tracks(seen: list[tuple[int, list[dict]]]) -> list[dict]:
    live, done = [], []
    for b, got, _ in seen:
        pairs = sorted(((abs(math.remainder(q["a"] - t["a"][-1], 2 * math.pi)), i, k) for i, t in enumerate(live) for k, q in enumerate(got)))
        used_t, used_q = set(), set()
        for d, i, k in pairs:
            if d > math.radians(TURN) or i in used_t or k in used_q:
                continue
            used_t.add(i), used_q.add(k)
            t, q = live[i], got[k]
            t["b"].append(b), t["a"].append(q["a"]), t["L"].append(q["L"]), t["line"].append(q["line"])
        for k, q in enumerate(got):
            if k not in used_q:
                live.append({"b": [b], "a": [q["a"]], "L": [q["L"]], "line": [q["line"]]})
        keep = []
        for t in live:
            (keep if b - t["b"][-1] <= GAP else done).append(t)
        live = keep
    return done + live


def good(t: dict) -> bool:
    """A tube of this grain: born short, there most of the time, grown, and growing all along."""
    b, L = np.array(t["b"]), np.array(t["L"])
    if len(b) < LOOKS or min(L[:3]) > BORN or len(b) < DENSE * ((b[-1] - b[0]) / STEP + 1):
        return False
    iso = _isotonic(L)
    t["iso"] = iso
    return iso[-3] >= GROWN and iso[-3] - iso[2] >= GREW and float(np.median(np.abs(L - iso))) <= 3.0 + 0.05 * iso[-3]


def arrived(t: dict, own: list[dict], seen: list) -> bool:
    """Whether something that is none of the grain's ``own`` tubes lay at the rim elsewhere when ``t`` was born."""
    th = np.arange(72) * 2 * math.pi / 72
    hit = n = 0
    for b, _, ring in seen:
        if not t["b"][0] + WHILE[0] <= b <= t["b"][0] + WHILE[1]:
            continue
        free = ring.copy()
        for q in own:
            if b < q["b"][0] - 2 * GAP:                     # not there yet
                continue
            a = q["a"][int(np.argmin(np.abs(np.array(q["b"]) - b)))]
            free &= np.abs(np.angle(np.exp(1j * (th - a)))) > math.radians(NOT_OWN)
        n, hit = n + 1, hit + bool(free.sum() >= 2)
    return n > 0 and hit >= 0.5 * n


def folded(a: dict, b: dict) -> bool:
    """Whether the one runs along the other, or ends on it, in a third of the looks (one tube met twice)."""
    A, hit = dict(zip(a["b"], a["line"])), []
    for k, q in zip(b["b"], b["line"]):
        if k in A:
            d = np.hypot(*(A[k][:, None] - q[None]).transpose(2, 0, 1))
            own = np.hypot(*q.T) > np.hypot(*q[0]) + 8           # what lies beyond the rim
            oth = np.hypot(*A[k].T) > np.hypot(*A[k][0]) + 8
            along = max(np.mean(d.min(0)[own] <= 8) if own.sum() > 4 else 0, np.mean(d.min(1)[oth] <= 8) if oth.sum() > 4 else 0)
            hit.append(along >= 0.5 or d[:, -1].min() <= 8 or d[-1].min() <= 8)
    return len(hit) > 0 and np.mean(hit) >= 1 / 3


def several(ts: list[dict], seen: list) -> tuple[list[tuple[int, int]], list[tuple[int, int, str]]]:
    """(pairs of own tubes there at once and far apart round the rim, pairs not believed and why)."""
    out, no = [], []
    for i in range(len(ts)):
        for j in range(i + 1, len(ts)):
            A, B = dict(zip(ts[i]["b"], ts[i]["a"])), dict(zip(ts[j]["b"], ts[j]["a"]))
            both = [b for b in A if b in B and abs(math.remainder(A[b] - B[b], 2 * math.pi)) >= math.radians(APART)]
            if len(both) * STEP < TOGETHER:
                continue
            pair = [ts[i], ts[j]]
            why = "folded" if folded(*pair) else "arrived" if any(arrived(t, pair, seen) for t in pair) else ""
            (no.append((i, j, why)) if why else out.append((i, j)))
    return out, no


def read(frame, r: float, bins) -> tuple[list[dict], list[tuple[int, int]], list[tuple[int, int, str]]]:
    """(the grain's own tubes, the pairs of them that are two tubes, the pairs not believed and why).
    ``frame(b)`` -> (the tube map of time step b (uint8, P x 250), the grain's centre in it); ``r``: its radius."""
    seen = looks(frame, r, bins)
    ts = [t for t in tracks(seen) if good(t)]
    return (ts, *several(ts, seen))
