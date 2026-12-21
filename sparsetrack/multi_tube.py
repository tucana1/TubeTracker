"""Grains with more than one tube, first screen: a multi-start arrival flood on the learned tube maps
(``prototypes/multi_tube/README.md`` has its making and its numbers; ``sparsetrack/two_tubes.py`` puts it together
with the second screen, ``rim_tracks.py``, for the analysis).

Every reader in ``sparsetrack`` assumes one tube per grain. This detector reads the neighbourhood of one grain
(``Settings.half`` px round it, in the grain's own frame: the census place + its followed drift) on the tube
network's maps and returns every tube that is the grain's OWN, each with its exit angle, emergence bin, length per
bin, a confidence and the reasons it is believed to be the grain's own.

A tube is the grain's own when it first appears at the rim as a short stub and then elongates outward: along it,
material arrives later the farther from the rim. ``multi_flood`` grows tubes through an arrival map (per pixel, the
first bin from which P >= ``Settings.p`` persists) exactly as ``sparsetrack.learned.flood`` grows its one tube - a
start on a piece in the band beyond the rim's halo that spans at most 60 degrees and is not the leading end of
material that was there earlier farther out; growth only from the tube's most recently joined pixels - but it keeps
looking for new stubs at other places of the rim after the first tube has started. A new stub must also not be joined
(through arrived material, at the lower ``Settings.weak_p`` and across gaps of ``Settings.join_px``) to a tube already
claimed, nor lie opposite an older foreign tube's end at the rim (that tube coming out from under the grain), nor
start in the movie's last ``persist`` bins. ``judge`` then counts a tube as the grain's own only if it got
``count_len`` px long and ``count_radial`` px out from the rim, was shorter than that when it started and got longer
in at least ``grow_bins`` bins over its first ``order_px`` (it was not there at once), was laid down in order
outwards (rank correlation of rim distance and arrival), did not start in another grain's start band, and leaves the
rim at least ``sep_deg`` from every own tube that emerged before it. A tube with two tips (a fork) stays one tube;
its second arm is reported apart (``branches``).

    from sparsetrack.multi_tube import detect
    res = detect("runs/sparsetrack/ld", "g010")      # {"n_tubes": 1, "tubes": [{...}], "others": [...], ...}

Angles are degrees in image axes: 0 = +x (right), 90 = +y (down on screen). Bins are the movie's own (absolute);
lengths are px along the tube from the census rim.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

from sparsetrack import stack
from sparsetrack.learned import P_SCALE, _extend_dist, arrivals, centreline
from sparsetrack.render import Renderer

PROB = "prob_tubes_bn_real_ld_m2"   # the tube maps the screen was made on (0.9.x's network), where a cache has them


@dataclass
class Settings:
    half: int = 100              # crop half-size round the grain (px): tubes are followed this far, no further
    # the arrival map and the flood's own rules: the values of sparsetrack.analyze.Params.flood_* (learned.flood)
    p: float = 0.5               # a pixel is tube where P >= this...
    persist: int = 10            # ...and arrives at the first bin from which it is tube in >= frac of the next
    frac: float = 0.7            # persist bins
    halo: float = 3.0            # nothing within this of the rim is claimed
    start_band: float = 4.0      # a tube starts on a piece reaching this far beyond the halo
    arc_deg: float = 60.0        # a start spanning more than this round the grain is an arc on the rim
    old_far_px: float = 10.0     # a start joined to material this far beyond the rim that arrived more than...
    old_far_bins: int = 3        # ...this many bins earlier is the leading end of a structure already there
    recent: int = 12             # bins: a new piece joins a tube if it touches pixels claimed this recently
    bridge: int = 4              # px a new piece may be from them
    min_len: float = 8.0         # a tube that stops for give_up bins before getting this far beyond the rim...
    give_up: int = 40            # ...was rim noise: forgotten
    other_block_px: float = 2.0  # another grain's disc (radius + this) is never tube
    # added for more than one tube
    weak_p: float = 0.25         # "joined through arrived material": through material arrived at this lower P...
    join_px: int = 3             # ...and across gaps of up to twice this many px (a foreign tube's map has gaps)
    through_deg: float = 60.0    # no stub starts within this of the point opposite an older foreign tube's end at
                                 # the rim: that tube passing under (or over) the grain and out the far side (0: off)
    through_rim_px: float = 5.0  # ..."at the rim": this far beyond the start band
    sway_px: int = 8             # ...foreign: older, far material not within this of a claimed tube (its own sway)
    count_len: float = 15.0      # an own tube counts once it is this long (px along it from the rim)...
    count_radial: float = 10.0   # ...and reaches this far out from the rim (it does not creep round it)...
    grow_bins: int = 4           # ...having got longer in at least this many bins over its first order_px, and
                                 # shorter than count_len when it started (it was not there at once)...
    order_min: float = 0.5       # ...its first order_px laid down in order outwards (rank correlation of rim
    order_px: float = 25.0       # distance and arrival bin)
    sep_deg: float = 40.0        # two own tubes leave the rim at least this far apart
    shared_px: float = 2.0       # a start this close to another grain's start band may be that grain's tube
    lookback: float = 0.25       # the onset walks back while P at the tube's exit stays above this (0 = off)
    # a branch (one exit, two tips): reported apart, never counted as a second tube (branches())
    branch_off_px: float = 7.0   # an arm: a piece of the tube further than this from its main route...
    branch_len: float = 20.0     # ...that runs on this far from where it parts...
    branch_away_px: float = 15.0  # ...gets this far from the route...
    branch_from_px: float = 10.0  # ...and parts at least this far from the rim (nearer: the tube's wide base)


# ----------------------------------------------------------------------------- the flood
def _disc(r: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def _mean_angle(a: np.ndarray) -> float:
    return float(np.angle(np.mean(np.exp(1j * a))))


def _ang_diff(a: float, b: float) -> float:
    """|a - b| round the circle, degrees in, degrees out."""
    return abs((a - b + 180.0) % 360.0 - 180.0)


def _foreign_at_rim(arrived: np.ndarray, blocked: np.ndarray, owner: np.ndarray, old_far: np.ndarray,
                    rg: np.ndarray, ang: np.ndarray, gr: float, st: Settings) -> np.ndarray:
    """The angles (rad) at which older foreign tubes end at the grain's rim: pixels within ``through_rim_px`` of the
    start band that belong to a piece of arrived, unclaimed material (``arrived`` less the claimed tubes, joined
    across gaps of ``join_px``) which holds material that was there earlier farther out (``old_far``) and more than
    ``sway_px`` from every claimed tube - what lies along a claimed tube all the way is that tube's own sway and
    widening, a foreign tube leaves it. A tube that reaches a grain and goes on under or over it comes out on the far
    side as a stub at the rim that elongates outward - in every way a tube of the grain, except for this end on the
    other side (which may be right beside the grain's own tube: m2 g074, g023)."""
    un = arrived & (owner == 0)
    if st.join_px > 0:
        un = cv2.dilate(un.astype(np.uint8), _disc(st.join_px)).astype(bool) & ~blocked & (owner == 0)
    seeds = un & old_far
    if (owner > 0).any():
        seeds &= ~cv2.dilate((owner > 0).astype(np.uint8), _disc(st.sway_px)).astype(bool)
    if not seeds.any():
        return np.zeros(0)
    _, lab = cv2.connectedComponents(un.astype(np.uint8), connectivity=8)
    ids = np.unique(lab[seeds])
    rim = np.isin(lab, ids[ids > 0]) & (rg <= gr + st.halo + st.start_band + st.through_rim_px)
    return ang[rim]


def multi_flood(arr: np.ndarray, rg: np.ndarray, ang: np.ndarray, blocked: np.ndarray, gr: float,
                st: Settings | None = None, arr_weak: np.ndarray | None = None, n: int | None = None) -> dict:
    """Grow every tube that starts on one grain's rim through an arrival map.

    ``arr``: per pixel the arrival bin (``n`` where never), ``rg`` / ``ang``: each pixel's distance and angle from
    the grain centre, ``blocked``: never tube (the grain's own disc, other grains), ``gr``: the grain's radius.
    ``arr_weak``: the arrival map at the lower threshold (``Settings.weak_p``), used only to decide what a new stub is
    joined to (default: ``arr`` itself).

    One tube grows as in ``learned.flood``; what differs: a new stub may start at any bin, wherever it is not joined
    to a tube already claimed (nor the leading end of older material), so several tubes can be alive at once, each
    growing from its own recent pixels. A tube that stops for ``give_up`` bins short of ``min_len`` is forgotten.
    Two more starts are refused: one opposite an older foreign tube's end at the rim (``_foreign_at_rim``: that tube
    coming out from under the grain), and one in the movie's last ``persist`` bins.

    Returns {"owner": per pixel the tube's number (0 none), "t_in": the bin it was claimed, "dist": its rim distance
    along the tube, "tubes": [{"k", "emerge", "grew" (last bin it claimed anything), "alive", "start_deg",
    "start_mask" (the piece it started on), "length": per bin}], "rejected": starts that were refused
    [{"bin", "deg", "px", "why": "late" | "arc" | "joined_to_tube:<k>" | "older_material" | "through_grain"}]}.
    """
    st = st or Settings()
    n = int(arr.max()) if n is None else int(n)
    weak = arr if arr_weak is None else arr_weak
    blocked = blocked | (rg < gr + st.halo)
    start = (rg >= gr + st.halo) & (rg <= gr + st.halo + st.start_band)
    ker = _disc(st.bridge)
    jker = _disc(st.join_px) if st.join_px > 0 else None
    owner = np.zeros(arr.shape, np.int16)
    t_in = np.full(arr.shape, -1, np.int32)
    dist = np.full(arr.shape, np.inf)
    tubes: list[dict] = []
    rejected: list[dict] = []
    for b in range(n):
        for T in tubes:  # stopped short: rim noise, forgotten (its pixels are free again)
            if T["alive"] and b - T["grew"] > st.give_up:
                mine = owner == T["k"]
                if not (mine & (rg > gr + st.min_len)).any():
                    owner[mine], t_in[mine], dist[mine] = 0, -1, np.inf
                    T["alive"], T["forgotten"] = False, b
                    T["length"][:] = 0.0
        new = (arr == b) & ~blocked & (owner == 0)
        if not new.any():
            continue
        nl, lab = cv2.connectedComponents(new.astype(np.uint8), connectivity=8)
        comps = [lab == l for l in range(1, nl)]
        joined = [False] * len(comps)
        for T in tubes:  # growth: a piece touching a tube's recent pixels joins it (the earliest tube first)
            if not T["alive"]:
                continue
            mine = owner == T["k"]
            tip = mine & (t_in >= int(t_in[mine].max()) - st.recent)
            seeds = cv2.dilate(tip.astype(np.uint8), ker).astype(bool)
            for i, c in enumerate(comps):
                if not joined[i] and (c & seeds).any():
                    _extend_dist(dist, c, tip, st.bridge)
                    owner[c], t_in[c] = T["k"], b
                    T["grew"], joined[i] = b, True
        cand = [i for i, c in enumerate(comps) if not joined[i] and (c & start).any()]
        if cand:
            arrived = (weak <= b) & ~blocked
            mat = arrived
            if jker is not None:
                mat = cv2.dilate(arrived.astype(np.uint8), jker).astype(bool) & ~blocked
            _, lab_all = cv2.connectedComponents(mat.astype(np.uint8), connectivity=8)
            old_far = (weak < b - st.old_far_bins) & (rg > gr + st.old_far_px)
            far_side = None  # angles at which older foreign tubes end at the rim (found when first needed)
            for i in cand:
                c = comps[i]
                mid = _mean_angle(ang[c])
                rec = {"bin": b, "deg": round(math.degrees(mid) % 360.0, 1), "px": int(c.sum())}
                if b >= n - st.persist:                              # what arrives in the last bins may not stay
                    rejected.append({**rec, "why": "late"})
                    continue
                if np.ptp(np.angle(np.exp(1j * (ang[c] - mid)))) > np.deg2rad(st.arc_deg):
                    rejected.append({**rec, "why": "arc"})          # an arc round the rim, not a stub leaving it
                    continue
                ids = np.unique(lab_all[c])
                region = np.isin(lab_all, ids[ids > 0])
                # joined to a claimed tube: that tube widening or swaying, or a branch - if it is a tube (long enough
                # to count, or still growing); a short mark that stopped (a docked particle, rim noise not yet
                # forgotten) does not keep a stub from starting beside it
                hit = [int(k) for k in np.unique(owner[region & (owner > 0)])
                       if tubes[k - 1]["length"][max(b - 1, 0)] >= st.count_len or b - tubes[k - 1]["grew"] <= st.recent]
                if hit:
                    rejected.append({**rec, "why": f"joined_to_tube:{hit[0]}"})
                    continue
                if (region & old_far).any():
                    rejected.append({**rec, "why": "older_material"})  # the leading end of a structure already there
                    continue
                if st.through_deg > 0:
                    if far_side is None:
                        far_side = _foreign_at_rim(arrived, blocked, owner, old_far, rg, ang, gr, st)
                    if len(far_side) and (np.abs(np.angle(np.exp(1j * (far_side - mid - np.pi))))
                                          <= np.deg2rad(st.through_deg)).any():
                        rejected.append({**rec, "why": "through_grain"})  # a tube coming out from under the grain
                        continue
                k = len(tubes) + 1
                owner[c], t_in[c] = k, b
                dist[c & start] = rg[c & start] - gr                 # lengths count from the rim, gap included
                _extend_dist(dist, c, c & start, 1)
                tubes.append({"k": k, "emerge": b, "grew": b, "alive": True, "forgotten": None,
                              "start_deg": rec["deg"], "start_mask": c.copy(), "length": np.zeros(n)})
        for T in tubes:
            if T["alive"] and T["grew"] == b:
                mine = (owner == T["k"]) & np.isfinite(dist)
                reach = float(dist[mine].max()) if mine.any() else 0.0
                T["length"][b:] = max(reach, float(T["length"][b - 1]) if b else 0.0)
    return {"owner": owner, "t_in": t_in, "dist": dist, "tubes": tubes, "rejected": rejected, "n": n}


# ----------------------------------------------------------------------------- which tubes are the grain's own
def _rank_corr(x: np.ndarray, y: np.ndarray) -> float:
    """Spearman rank correlation (average ranks for ties); 0 when either side is constant."""
    from scipy.stats import rankdata
    rx, ry = rankdata(x), rankdata(y)
    if np.std(rx) == 0 or np.std(ry) == 0:
        return 0.0
    return float(np.corrcoef(rx, ry)[0, 1])


def judge(fl: dict, rg: np.ndarray, gr: float, st: Settings | None = None, centre: float | None = None,
          near_other: np.ndarray | None = None) -> list[dict]:
    """Every tube ``multi_flood`` kept, measured and judged: is it the grain's own? In order of emergence.

    Per tube: "emerge" (bin index), "exit_deg", "length" (per bin), "final_px", "radial_px" (its farthest pixel beyond
    the rim), "grow_bins" (bins from its start until it was ``count_len`` long; None if never), "steps" (bins in which
    it got longer while it laid down its first ``order_px``), "order" (rank correlation of rim distance and arrival
    over those px), "shared_rim" (it started within another grain's start band; needs ``near_other``: per pixel the
    distance to the nearest other grain's rim), "own" (it passes every test), "fails" (the tests it fails: "short",
    "along_rim", "at_once", "not_in_order", "shared_rim", "same_exit_as:<k>"), "line" (rim-to-tip polyline, (y, x) in
    the crop; needs ``centre``).
    """
    st = st or Settings()
    owner, t_in, dist = fl["owner"], fl["t_in"], fl["dist"]
    out = []
    for T in fl["tubes"]:
        if not T["alive"]:
            continue
        mine = (owner == T["k"]) & np.isfinite(dist)
        L = T["length"]
        final = float(L[-1]) if len(L) else 0.0
        reached, far = np.flatnonzero(L >= st.count_len), np.flatnonzero(L >= st.order_px)
        grow = int(reached[0] - T["emerge"]) if len(reached) else None
        steps = 1 + int(np.sum(np.diff(L[T["emerge"]:(far[0] if len(far) else len(L) - 1) + 1]) > 0.25))
        near = mine & (dist <= st.order_px)
        order = _rank_corr(dist[near], t_in[near]) if near.sum() >= 8 else 0.0
        radial = float(rg[mine].max() - gr) if mine.any() else 0.0
        shared = bool(near_other is not None
                      and (near_other[T["start_mask"]] <= st.halo + st.start_band + st.shared_px).any())
        fails = []
        if final < st.count_len:
            fails.append("short")
        if radial < st.count_radial:
            fails.append("along_rim")
        if final >= st.count_len and (L[T["emerge"]] >= st.count_len or steps < st.grow_bins):
            fails.append("at_once")
        if order < st.order_min:
            fails.append("not_in_order")
        if shared:
            fails.append("shared_rim")
        rec = {"k": T["k"], "emerge": int(T["emerge"]), "exit_deg": float(T["start_deg"]), "length": L.copy(),
               "final_px": round(final, 2), "radial_px": round(radial, 2), "grow_bins": grow, "steps": steps,
               "order": round(order, 3), "shared_rim": shared, "fails": fails, "own": not fails}
        if centre is not None and mine.any():
            tip = np.unravel_index(int(np.argmax(np.where(mine, dist, -1.0))), dist.shape)
            rec["line"] = centreline(mine, dist, (int(tip[0]), int(tip[1])), centre, gr, st.bridge + 0.5)
            a = math.atan2(rec["line"][0][0] - centre, rec["line"][0][1] - centre)
            rec["exit_deg"] = round(math.degrees(a) % 360.0, 1)  # where its route meets the rim
        out.append(rec)
    out.sort(key=lambda r: r["emerge"])
    kept: list[dict] = []
    for rec in out:  # exits too close to an earlier own tube's: one exit (a wide base, or a branch at the base)
        if rec["own"]:
            clash = [o for o in kept if _ang_diff(rec["exit_deg"], o["exit_deg"]) < st.sep_deg]
            if clash:
                rec["own"] = False
                rec["fails"].append(f"same_exit_as:{clash[0]['k']}")
            else:
                kept.append(rec)
    return out


def branches(fl: dict, k: int, line: list, st: Settings | None = None, arr_weak: np.ndarray | None = None
             ) -> list[dict]:
    """Arms of tube ``k`` that leave its main route: one exit, two tips - a branch (or a tube that forked), which is
    not a second tube of the grain. Both arms of a fork grow from the tube's recent pixels, so the flood claims both
    as the one tube; the main route (``line``: rim to the farthest tip, (y, x)) follows one, and an arm is a piece of
    the tube more than ``branch_off_px`` from that route which parts at least ``branch_from_px`` from the rim, runs
    on at least ``branch_len`` px from there, gets ``branch_away_px`` away from the route, took at least
    ``grow_bins`` bins and arrived in order.

    Returns [{"at_px": the rim distance where it parts, "length_px", "from_bin", "tip": (y, x), "older_beside":
    material that is not the tube's and arrived before the arm lies within 8 px of where it parts - then the "arm" is
    more likely a foreign tube that the flood ran on to where the two met (``arr_weak``: the weak arrival map; None:
    not checked)}]. A branch that leaves the old part of a tube (not its recent pixels) is never claimed by the flood
    and is not seen here. Not validated: no movie here has a known branch, and where tubes cross, what the flood
    claims forks for other reasons (README).
    """
    st = st or Settings()
    owner, t_in, dist = fl["owner"], fl["t_in"], fl["dist"]
    mine = (owner == k) & np.isfinite(dist)
    if line is None or len(line) < 2 or not mine.any():
        return []
    route = np.ones(mine.shape, np.uint8)
    cv2.polylines(route, [np.round(np.asarray(line, float)[:, ::-1]).astype(np.int32).reshape(-1, 1, 2)], False, 0, 1)
    d_route = cv2.distanceTransform(route, cv2.DIST_L2, 5)
    nl, lab = cv2.connectedComponents((mine & (d_route > st.branch_off_px)).astype(np.uint8), connectivity=8)
    out = []
    for l in range(1, nl):
        c = lab == l
        d0, t0 = float(dist[c].min()), int(t_in[c].min())
        ext = float(dist[c].max()) - d0 + st.branch_off_px
        if ext < st.branch_len or float(d_route[c].max()) < st.branch_away_px:
            continue
        if d0 - st.branch_off_px < st.branch_from_px:
            continue
        if int(t_in[c].max()) - t0 < st.grow_bins or _rank_corr(dist[c], t_in[c]) < st.order_min:
            continue
        y, x = np.unravel_index(int(np.argmax(np.where(c, dist, -1.0))), dist.shape)
        rec = {"at_px": round(d0 - st.branch_off_px, 1), "length_px": round(ext, 1), "from_bin": t0,
               "tip": (int(y), int(x)), "older_beside": None}
        if arr_weak is not None:
            base = cv2.dilate((c & (dist <= d0 + 6.0)).astype(np.uint8), _disc(8)).astype(bool)
            rec["older_beside"] = bool((base & (arr_weak < t0 - st.old_far_bins) & (owner != k)).any())
        out.append(rec)
    return sorted(out, key=lambda r: r["from_bin"])


# ----------------------------------------------------------------------------- one grain of a movie
def grain_stack(renderer: Renderer, prob: Renderer, meta: dict, grain: dict, half: int,
                drift: np.ndarray | None = None, lost_from: int | None = None) -> dict:
    """The tube map round one grain at every bin, in the grain's own frame (all the detector reads from a movie).

    ``drift``: (bins from the reference start, 2) the grain's (dx, dy) from its census place (``followed``; None:
    none), ``lost_from``: the first bin (absolute) the grain could no longer be followed at (bins from there on are
    not read). Returns {"pstack": uint8 (bins, 2 half, 2 half) P x 250, "outside": the same shape, pixels beyond the
    movie frame (None when none are), "drift": (bins, 2) as used, "rs": the first bin, "half"}.
    """
    rs, nb = int(meta.get("ref_start", 0)), int(meta["n_bins"])
    gx, gy = float(grain["x"]), float(grain["y"])
    n = nb - rs if lost_from is None else max(min(int(lost_from), nb) - rs, 0)
    d = np.zeros((nb - rs, 2)) if drift is None else np.array(drift, float)
    fin = np.flatnonzero(np.isfinite(d).all(axis=1))
    if len(fin) and fin[-1] < len(d) - 1:
        d[fin[-1] + 1:] = d[fin[-1]]
    d = np.nan_to_num(d)[:n]
    off = np.round(d)
    off_abs = np.zeros((nb, 2))
    off_abs[rs:rs + n] = off
    resid = d - off

    def warp(c, s):
        c = np.nan_to_num(c).astype(np.float32)
        if abs(s[0]) < 0.02 and abs(s[1]) < 0.02:
            return c
        return cv2.warpAffine(c, np.float32([[1, 0, -s[0]], [0, 1, -s[1]]]), (2 * half, 2 * half),
                              flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)

    pstack = np.zeros((n, 2 * half, 2 * half), np.uint8)
    outside = None
    for t in range(n):
        b = rs + t
        pstack[t] = np.clip(warp(prob.crop(b, gx, gy, half, off_abs), resid[t]), 0, 255).astype(np.uint8)
        o = renderer.outside(b, gx, gy, half, off_abs)
        if o.any():
            if outside is None:
                outside = np.zeros(pstack.shape, bool)
            outside[t] = warp(o.astype(np.float32), resid[t]) > 0.5
    return {"pstack": pstack, "outside": outside, "drift": d, "rs": rs, "half": int(half)}


def grain_maps(stk: dict, grain: dict, others: list[dict], st: Settings | None = None) -> dict:
    """What the flood needs, from a grain's map stack (``grain_stack``): the arrival maps at ``st.p`` and
    ``st.weak_p``, the polar coordinates, what is never tube. Other grains' discs are taken out of the map at every
    bin where they are then in this grain's frame (at their census places: they are not followed here).

    Returns {"pstack", "arr", "arr_weak", "rg", "ang", "blocked", "centre", "n", "rs", "drift", "near_other" (per
    pixel: px to the nearest other grain's rim at the census), "outside" (pixels ever beyond the movie frame)}.
    """
    st = st or Settings()
    pstack, d, half = stk["pstack"], stk["drift"], int(stk["half"])
    n = len(pstack)
    gx, gy, gr = float(grain["x"]), float(grain["y"]), float(grain["r"])
    centre = half - 0.5
    off = np.round(d)
    yy, xx = np.mgrid[0:2 * half, 0:2 * half].astype(np.float32)
    rg, ang = np.hypot(xx - centre, yy - centre), np.arctan2(yy - centre, xx - centre)
    reach = 1.5 * half + float(np.abs(d).max(initial=0.0)) + 8
    near = [o for o in others if math.hypot(o["x"] - gx, o["y"] - gy) < reach + o["r"]]
    near_other = np.full(rg.shape, np.inf, np.float32)
    for o in near:
        near_other = np.minimum(near_other, np.hypot(xx - (o["x"] - gx + centre), yy - (o["y"] - gy + centre)) - o["r"])
    gone = stk["outside"]
    if near:  # one mask per whole-px offset of the grain
        gone = np.zeros(pstack.shape, bool) if gone is None else gone.copy()
        masks: dict[tuple, np.ndarray] = {}
        for t in range(n):
            key = (int(off[t][0]), int(off[t][1]))
            if key not in masks:
                m = np.zeros(rg.shape, bool)
                for o in near:
                    ox, oy = o["x"] - gx - key[0] + centre, o["y"] - gy - key[1] + centre
                    if -o["r"] - 5 < ox < 2 * half + o["r"] + 5 and -o["r"] - 5 < oy < 2 * half + o["r"] + 5:
                        m |= np.hypot(xx - ox, yy - oy) < o["r"] + st.other_block_px
                masks[key] = m
            gone[t] |= masks[key]
    blocked = rg < gr - 1.0
    present, weak = pstack >= st.p * P_SCALE, pstack >= st.weak_p * P_SCALE
    if gone is not None:
        present, weak = present & ~gone, weak & ~gone
    arr = arrivals(present, blocked, st.persist, st.frac) if n else np.zeros(rg.shape, int)
    arr_weak = np.minimum(arrivals(weak, blocked, st.persist, st.frac), arr) if n else arr
    outside = np.zeros(rg.shape, bool) if stk["outside"] is None else stk["outside"].any(axis=0)
    return {"pstack": pstack, "arr": arr, "arr_weak": arr_weak, "rg": rg, "ang": ang, "blocked": blocked,
            "centre": centre, "n": n, "rs": int(stk["rs"]), "drift": d, "near_other": near_other, "outside": outside,
            "half": half}


def _onset_lookback(pstack: np.ndarray, rg: np.ndarray, ang: np.ndarray, gr: float, exit_deg: float, emerge: int,
                    level: float) -> int:
    """The bin a tube's exit first shows at the lower certainty ``level`` (as ``learned.read_grain``'s look-back):
    back from ``emerge`` while P in the exit's sector (1-8 px beyond the rim, +/-25 degrees) reaches ``level`` in at
    least 2 of the 3 bins before."""
    if level <= 0:
        return emerge
    a0 = math.radians(exit_deg)
    sector = (rg >= gr + 1.0) & (rg <= gr + 8.0) & (np.abs(np.angle(np.exp(1j * (ang - a0)))) <= np.deg2rad(25))
    if not sector.any():
        return emerge
    sig = pstack[:, sector].max(axis=1) / P_SCALE
    t = emerge
    while t > 0 and np.sum(sig[max(0, t - 3):t] >= level) >= 2:
        t -= 1
    return t


def confidence(rec: dict, grain: dict, moved_px: float, st: Settings) -> float:
    """How sure the detector is that a tube it counts is the grain's own, 0-1: the product of how far past each
    counting test it is (length, order of arrival, bins of growth) and of what makes any reading of this grain less
    sure (a clump or the frame's edge, a grain that moved, a tip detector that saw no growing tip there). A rule of
    thumb, not a calibrated probability (README: what it is worth on the synthetic movies)."""
    if not rec["own"]:
        return 0.0
    s_len = 0.5 + 0.5 * min(1.0, (rec["final_px"] - st.count_len) / 25.0)
    s_ord = 0.5 + 0.5 * min(1.0, max(0.0, (rec["order"] - st.order_min) / max(0.9 - st.order_min, 1e-6)))
    s_grow = 0.5 + 0.5 * min(1.0, (rec["steps"] - 1) / 8.0)
    c = s_len * s_ord * s_grow
    if not grain.get("isolated", True):
        c *= 0.6
    if moved_px > 2.0 * float(grain["r"]):
        c *= 0.7
    if rec.get("tip_support") is not None:
        c *= 0.6 + 0.4 * min(1.0, rec["tip_support"] / 0.5)
    return round(float(c), 3)


def read_maps(gm: dict, grain: dict, st: Settings | None = None, det=None, det_scale: float = 1.0,
              lost_from: int | None = None, keep_maps: bool = False) -> dict:
    """One grain's own tubes from its maps (``grain_maps``): the flood, the tests, and the reading as plain data.
    ``det``: the movie's tip-detector maps (``tiptraj.DetMaps``), if any: each own tube then gets "tip_support", the
    share of the bins in which it grew its first ``order_px`` with a detector peak (>= 0.1 x ``det_scale``) within
    6 px of its tip.

    Returns {"id", "n_tubes" (own tubes), "tubes": [own tubes in order of emergence: {"k", "exit_deg",
    "emerge_bin", "onset_bin" (after the look-back), "length_px" (per bin from "first_bin"), "final_px",
    "confidence", "why", "line_xy" (rim-to-tip route, reference coordinates in the grain's frame), ...}], "others":
    [tubes the flood kept that are not counted, with "fails"], "rejected": refused starts, "flags", "first_bin",
    "n_bins", "moved_px"}; with ``keep_maps`` also "_maps" (``gm``) and "_flood" (``multi_flood``'s result).
    """
    st = st or Settings()
    gr = float(grain["r"])
    rs, n = gm["rs"], gm["n"]
    fl = multi_flood(gm["arr"], gm["rg"], gm["ang"], gm["blocked"], gr, st, gm["arr_weak"], n)
    recs = judge(fl, gm["rg"], gr, st, gm["centre"], gm["near_other"])
    moved = float(np.hypot(*gm["drift"].T).max()) if n else 0.0
    flags = []
    if not grain.get("isolated", True):
        flags.append("not_isolated")
    if moved > 2.0 * gr:
        flags.append(f"moved:{moved:.0f}px")
    if lost_from is not None:
        flags.append(f"lost_from_bin:{int(lost_from)}")
    edge = gm["rg"] >= gm["half"] - 3
    tubes, rest = [], []
    for rec in recs:
        mine = fl["owner"] == rec["k"]
        rec["at_window_edge"] = bool((mine & (edge | gm["outside"])).any())
        if det is not None and rec["own"]:
            rec["tip_support"] = _tip_support(det, det_scale, fl, rec, grain, gm, st)
        L = rec.pop("length")
        on = _onset_lookback(gm["pstack"], gm["rg"], gm["ang"], gr, rec["exit_deg"], rec["emerge"], st.lookback)
        if on < rec["emerge"]:  # lengths ramp from the earlier onset to the flood's first reading
            L = L.copy()
            L[on:rec["emerge"]] = np.linspace(0.0, L[rec["emerge"]], rec["emerge"] - on, endpoint=False)
        line = rec.pop("line", None)
        arms = branches(fl, rec["k"], line, st, gm["arr_weak"]) if rec["own"] else []
        o = {"k": rec["k"], "exit_deg": rec["exit_deg"], "emerge_bin": rs + rec["emerge"], "onset_bin": rs + on,
             "final_px": rec["final_px"], "radial_px": rec["radial_px"], "grow_bins": rec["grow_bins"],
             "steps": rec["steps"], "order": rec["order"], "shared_rim": rec["shared_rim"],
             "at_window_edge": rec["at_window_edge"], "length_px": [round(float(v), 1) for v in L],
             "line_xy": None if line is None else [[round(float(x - gm["centre"] + grain["x"]), 1),
                                                    round(float(y - gm["centre"] + grain["y"]), 1)] for y, x in line]}
        if "tip_support" in rec:
            o["tip_support"] = rec["tip_support"]
        if rec["own"]:
            o["confidence"] = confidence({**rec, **o}, grain, moved, st)
            o["why"] = (f"a stub at the rim at {o['exit_deg']:.0f} deg from bin {o['emerge_bin']}, not joined to "
                        f"older material or to another tube; {rec['final_px']:.0f} px long, {rec['radial_px']:.0f} px "
                        f"out, {st.count_len:.0f} px after {rec['grow_bins']} bins, longer in {rec['steps']} bins "
                        f"over its first {st.order_px:.0f} px, arrival in order outwards (rank correlation "
                        f"{rec['order']:.2f})")
            o["branches"] = [{"at_px": a["at_px"], "length_px": a["length_px"], "from_bin": rs + a["from_bin"],
                              "older_beside": a["older_beside"],
                              "tip_xy": [round(float(a["tip"][1] - gm["centre"] + grain["x"]), 1),
                                         round(float(a["tip"][0] - gm["centre"] + grain["y"]), 1)]} for a in arms]
            tubes.append(o)
        else:
            o["fails"] = rec["fails"]
            rest.append(o)
    out = {"id": grain["id"], "x": grain["x"], "y": grain["y"], "r": grain["r"], "n_tubes": len(tubes),
           "tubes": tubes, "others": rest, "rejected": fl["rejected"], "flags": flags, "first_bin": rs, "n_bins": n,
           "moved_px": round(moved, 1)}
    if keep_maps:
        out["_maps"], out["_flood"] = gm, fl
    return out


def detect_grain(renderer: Renderer, prob: Renderer, meta: dict, grain: dict, others: list[dict],
                 st: Settings | None = None, drift: np.ndarray | None = None, lost_from: int | None = None,
                 det=None, det_scale: float = 1.0, keep_maps: bool = False) -> dict:
    """One grain's own tubes, read from the movie's caches: ``grain_stack``, ``grain_maps``, ``read_maps`` (which
    describes the result). ``drift`` / ``lost_from`` as ``grain_stack`` (None: the grain is taken to stay at its
    census place; ``detect`` follows it first)."""
    st = st or Settings()
    stk = grain_stack(renderer, prob, meta, grain, st.half, drift, lost_from)
    return read_maps(grain_maps(stk, grain, others, st), grain, st, det, det_scale, lost_from, keep_maps)


def _tip_support(det, det_scale: float, fl: dict, rec: dict, grain: dict, gm: dict, st: Settings) -> float | None:
    """The share of a tube's growing bins (while it laid down its first ``order_px``) at which the tip detector has a
    peak of at least 0.1 x ``det_scale`` within 6 px of the tube's tip then; None without maps for those bins."""
    owner, t_in, dist = fl["owner"], fl["t_in"], fl["dist"]
    mine = (owner == rec["k"]) & np.isfinite(dist) & (dist <= st.order_px + 5.0)
    hits, seen = 0, 0
    c, rs = gm["centre"], gm["rs"]
    for t in np.unique(t_in[mine]):
        sel = mine & (t_in <= t)
        y, x = np.unravel_index(int(np.argmax(np.where(sel, dist, -1.0))), dist.shape)
        m = det.tip(rs + int(t))
        if m is None:
            continue
        fx = x - c + grain["x"] + gm["drift"][int(t)][0]
        fy = y - c + grain["y"] + gm["drift"][int(t)][1]
        x0, x1, y0, y1 = int(round(fx)) - 6, int(round(fx)) + 7, int(round(fy)) - 6, int(round(fy)) + 7
        sub = m[max(y0, 0):max(y1, 0), max(x0, 0):max(x1, 0)]
        seen += 1
        hits += bool(sub.size) and float(sub.max()) / 250.0 >= 0.1 * det_scale
    return round(hits / seen, 2) if seen else None


# ----------------------------------------------------------------------------- a cache directory
def followed(renderer: Renderer, meta: dict, grain: dict, others: list[dict]) -> tuple[np.ndarray, int | None]:
    """The grain's drift per bin and the bin it is lost at (``sparsetrack.analyze.followed_drift``, the tracker's
    own settings)."""
    from sparsetrack.analyze import Params, followed_drift
    fd = followed_drift(renderer, meta, grain, others, Params())
    return fd["drift"], fd["lost_from"]


class Drifts:
    """The followed drifts of a movie's grains, kept in a JSON file (following a grain takes far longer than
    reading it): ``of`` reads a grain's from the file, or follows the grain now and writes the file (a run that is
    stopped keeps what it followed)."""

    def __init__(self, path: str | Path | None):
        self.path = Path(path) if path else None
        self.doc = json.loads(self.path.read_text()) if self.path and self.path.exists() else {}

    def of(self, renderer: Renderer, meta: dict, grain: dict, others: list[dict]) -> tuple[np.ndarray, int | None]:
        if grain["id"] not in self.doc:
            d, lost = followed(renderer, meta, grain, others)
            self.doc[grain["id"]] = {"xy": [[None if not np.isfinite(v) else round(float(v), 2) for v in row]
                                            for row in d], "lost_from": lost}
            if self.path:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                tmp = self.path.with_suffix(".tmp")
                tmp.write_text(json.dumps(self.doc))
                tmp.replace(self.path)
        rec = self.doc[grain["id"]]
        return np.array([[np.nan if v is None else v for v in row] for row in rec["xy"]], float), rec["lost_from"]


def open_cache(cache_dir: str | Path, prob_dir: str | Path | None = None
               ) -> tuple[Renderer, Renderer, dict, list[dict]]:
    """(image renderer, tube-map renderer, meta, census grains) of a prepared cache; the tube maps default to the
    shipped network's cache inside it (``learned.prob_cache`` builds it)."""
    cache_dir = Path(cache_dir)
    bins, meta = stack.load(cache_dir)
    if prob_dir is None:                     # the maps the first screen was made on, else the shipped network's
        from sparsetrack import learned
        prob_dir = next((d for d in (cache_dir / PROB, cache_dir / f"prob_{learned.MODEL.stem}") if (d / "meta.json").exists()), cache_dir / PROB)
    pb, pmeta = stack.load(Path(prob_dir))
    grains = json.loads((cache_dir / "grains.json").read_text())["grains"]
    return Renderer(bins, meta), Renderer(pb, pmeta), meta, grains


def open_det(det_dir: str | Path | None):
    """(tip-detector maps, their scale) of a ``tiptraj.det_cache`` directory; (None, 1.0) without one. The scale is
    the one the tracker left there (``scale.json``, ``DetMaps.scale``), 1.0 if it has not: nothing is written into
    the maps' directory from here."""
    if not det_dir or not (Path(det_dir) / "meta.json").exists():
        return None, 1.0
    from sparsetrack.tiptraj import DetMaps
    f = Path(det_dir) / "scale.json"
    return DetMaps(det_dir), float(json.loads(f.read_text())["q99"]) if f.exists() else 1.0


def detect(cache_dir: str | Path, grain: dict | str, st: Settings | None = None, prob_dir: str | Path | None = None,
           det_dir: str | Path | None = None, keep_maps: bool = False) -> dict:
    """The own tubes of one census grain (a grain record, or its id) of the movie cached at ``cache_dir``: the grain
    is followed, then read (``detect_grain``; ``read_maps`` describes the result)."""
    renderer, prob, meta, grains = open_cache(cache_dir, prob_dir)
    g = next(x for x in grains if x["id"] == grain) if isinstance(grain, str) else grain
    others = [o for o in grains if o["id"] != g["id"]]
    drift, lost = followed(renderer, meta, g, others)
    det, scale = open_det(det_dir)
    return detect_grain(renderer, prob, meta, g, others, st, drift, lost, det, scale, keep_maps)


def detect_movie(cache_dir: str | Path, st: Settings | None = None, prob_dir: str | Path | None = None,
                 det_dir: str | Path | None = None, drift_file: str | Path | None = None,
                 only: list[str] | None = None, log=print) -> dict:
    """Every census grain of a movie (``only``: these ids). ``drift_file``: where the grains' followed drifts are
    kept (``Drifts``). Returns {"cache", "settings", "grains": [``read_maps`` results]}."""
    st = st or Settings()
    renderer, prob, meta, grains = open_cache(cache_dir, prob_dir)
    det, scale = open_det(det_dir)
    drifts = Drifts(drift_file)
    out, started = [], time.time()
    for g in grains:
        if only and g["id"] not in only:
            continue
        others = [o for o in grains if o["id"] != g["id"]]
        d, lost = drifts.of(renderer, meta, g, others)
        res = detect_grain(renderer, prob, meta, g, others, st, d, lost, det, scale)
        out.append(res)
        log(f"{g['id']}: {res['n_tubes']} own tube(s)" + "".join(
            f" [{t['exit_deg']:.0f} deg, bin {t['emerge_bin']}, {t['final_px']:.0f} px, c {t['confidence']:.2f}]"
            for t in res["tubes"]) + (f"  {' '.join(res['flags'])}" if res["flags"] else ""))
    log(f"{Path(cache_dir).name}: {len(out)} grains in {time.time() - started:.0f} s, "
        f"{sum(r['n_tubes'] >= 2 for r in out)} with more than one own tube")
    return {"cache": str(cache_dir), "settings": asdict(st), "grains": out}
