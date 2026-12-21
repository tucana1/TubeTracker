"""More than one tube from one grain: the two screens together, as the analysis runs them on every grain.

Every reader here takes a grain to have one tube. Two screens look for a second one, on different things, and make
different mistakes:

* ``multi_tube.py`` - when material arrives along each tube (an own tube is laid down outwards from the rim);
* ``rim_tracks.py`` - tubes traced afresh from the rim at every other time step (an own tube is born short and grows).

Of 293 grains of four movies in which no grain is known to have two tubes they flag 13 and 7, both together 1; of 20
synthetic grains with two tubes, in movies made after both were fixed, they find 19 and 12, both together 11; of 29
synthetic grains with one tube or none, neither any (``prototypes/multi_tube/README.md``). So a grain that both give
has two tubes with hardly an exception, and about half of the grains with two tubes are given by both; what only one
gives is to be looked at. ``read`` leaves what was found in the grain's reading:

    res["second_tube"] = {"by": "both" | "arrival" | "rim", "exit_deg", "from_frame", "final_px",
                          "length": {"frames", "px"}, "routes": {"bins", "xy"}}
    res["flags"] += ["second_tube:<by>:<frame>"]

``by`` "both" on a grain on its own is the analysis saying "two tubes"; the others are for a person to look at. The
second tube is the one the reading itself is not on (the one leaving the rim farthest from the reading's own exit).
Lengths are along that tube from the rim, by time step as the grain's own; routes are in the grain's own frame."""
from __future__ import annotations

import math

import numpy as np

KEEP_EVERY = 6        # of the rim screen's looks: a route is kept for drawing (and the last)


def _own_exit(res: dict) -> float | None:
    """The angle (radians, image axes) at which the reading's own tube leaves its grain, if it has one."""
    e = res.get("exit_xy")
    if not e or not str(res.get("status", "")).startswith("emerged"):
        return None
    return math.atan2(float(e[1]) - float(res["y"]), float(e[0]) - float(res["x"]))


def _apart(a: float, b: float) -> float:
    return abs(math.remainder(a - b, 2 * math.pi))


def read(res: dict, renderer, prob, meta: dict, g: dict, others: list[dict], det=None, det_scale: float = 1.0) -> dict:
    """Both screens on one grain (``g``: its census record, ``others``: the other grains'); ``res``: its reading, which
    gives where the grain is at every time step. Returns ``res``, with ``second_tube`` and a flag where a screen finds
    two tubes of its own."""
    from . import multi_tube, rim_tracks
    from .tiptraj import _resample, drift_per_bin
    if res.get("status") == "unobservable" or not (res.get("length") or {}).get("frames"):
        return res
    rs, nb, fpb = int(meta.get("ref_start", 0)), int(meta["n_bins"]), int(meta["frames_per_bin"])
    drift = drift_per_bin(res, rs, nb + 1)
    lost = None if res.get("observed_until_frame") is None else min(int(res["observed_until_frame"]) // fpb + 1, nb - 1)
    first = multi_tube.detect_grain(renderer, prob, meta, g, others, None, drift[rs:nb], lost, det, det_scale)
    c0, r = np.array([g["x"], g["y"]], float), float(g.get("r") or 12.0)
    ts, pairs, _ = rim_tracks.read(lambda b: (np.asarray(prob.bins[b]), c0 + drift[b]), r,
                                   range(rs + 8, nb - 1 if lost is None else lost, rim_tracks.STEP))
    a, b = first["n_tubes"] >= 2, bool(pairs)
    if not (a or b):
        return res
    frames = res["length"]["frames"]
    at = np.asarray(frames, float) // fpb                       # the time steps of the grain's own series
    own = _own_exit(res)
    if b:   # the pair that is there together longest; of it, the tube the reading is not on (else the later one)
        i, j = max(pairs, key=lambda p: len(set(ts[p[0]]["b"]) & set(ts[p[1]]["b"])))
        two = sorted((ts[i], ts[j]), key=lambda t: t["b"][0])
        t = two[1] if own is None else max(two, key=lambda q: _apart(float(np.median(q["a"])), own))
        px = np.interp(at, t["b"], t["iso"], left=0.0)
        keep = sorted(set(range(0, len(t["b"]), KEEP_EVERY)) | {len(t["b"]) - 1})
        routes = {"bins": [int(t["b"][k]) for k in keep],
                  "xy": [[[round(float(x), 1), round(float(y), 1)] for x, y in _resample(t["line"][k] + c0, 3.0)[0]] for k in keep]}
        exit_deg, start = math.degrees(float(np.median(t["a"]))) % 360.0, int(t["b"][0])
    else:
        tubes = first["tubes"]
        t = tubes[1] if own is None else max(tubes[:2], key=lambda q: _apart(math.radians(q["exit_deg"]), own))
        series = np.asarray(t["length_px"], float)
        px = np.interp(at, first["first_bin"] + np.arange(len(series)), series, left=0.0)
        line = t.get("line_xy") or []
        routes = {"bins": [int(at[-1])] if len(line) >= 2 else [], "xy": [line] if len(line) >= 2 else []}
        exit_deg, start = float(t["exit_deg"]) % 360.0, int(t["onset_bin"])
    by = "both" if a and b else "rim" if b else "arrival"
    frame = int(start) * fpb + fpb // 2
    res["second_tube"] = {"by": by, "exit_deg": round(exit_deg, 1), "from_frame": frame, "final_px": round(float(px[-1]), 2),
                          "length": {"frames": list(frames), "px": [round(float(v), 2) for v in px]}, "routes": routes}
    res["flags"] = [f for f in res.get("flags", []) if not f.startswith("second_tube:")] + [f"second_tube:{by}:{frame}"]
    return res


def called(res: dict, isolated: bool = True) -> bool:
    """Whether the analysis itself says "two tubes": both screens, on a grain that touches no other."""
    return bool(isolated) and (res.get("second_tube") or {}).get("by") == "both"
