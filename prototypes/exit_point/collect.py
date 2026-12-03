"""Everything the tables need, per labelled trace, computed once.

    python -m prototypes.exit_point.collect base MOVIE [MOVIE ...]          # traces, baselines, the stored reading
    python -m prototypes.exit_point.collect net MODEL MOVIE [MOVIE ...]     # the network's exits decoded from its maps

``base`` writes ``records_<movie>.json`` (+ ``.npz`` with the rim-profile features): per FULL or PARTIAL trace the
annotator's exit and apex, the grain's place by the labelling tool and by the stored reading (census + its drift), the
visible-edge offsets either way, and the reading at that bin: its length, tip, drawn route's start and first direction.
``net`` writes ``net_<model>__<movie>.json``: the network's exit per trace from that bin alone ("w0") and pooled over
the bins within +/- W of it (W in WINDOWS) and over every bin ("all"), in the tool's frame and in the reading's
(``_trk``; there also "on": every bin from the reading's onset), and ``series_<model>__<movie>.npz``: per grain every
bin's own peak (for the onset question).

Stored readings (``READINGS``; the first that exists): the wild type by 0.9.1 with a tip detector that never saw it; ld
by 0.9.1 with the held-out version 3 detector; movies 2 and 1 by today's four-movie bench if it is there, else by 0.8.8
(the flood reader, not the tip-trajectory reader).
"""
from __future__ import annotations

import json
import math
import sys

import numpy as np

from sparsetrack import routes
from sparsetrack.tiptraj import drift_per_bin

from .baselines import edge_at, edges72, rim_profiles
from .common import HEAT_HALF, OUT, P_SCALE, REPO, SEARCH, Mov, grain_frame, keypoints, origin, peak

READINGS = {
    "wt": ["runs/research/four_movies/bench/wt_base/predictions.json",
           "runs/research/wt_preview_0.9.1/predictions.json"],
    "ld": ["runs/research/four_movies/bench/ld_base/predictions.json",
           "runs/research/tip_detector/bench4/ld_v3/predictions.json"],
    "m2": ["runs/research/four_movies/bench/m2_base/predictions.json",
           "runs/research/baselines/base088/m2_real_0/predictions.json"],
    "m1": ["runs/research/four_movies/bench/m1_base/predictions.json",
           "runs/research/baselines/base088/m1_real_0/predictions.json"],
}
WINDOWS = (0, 3, 6, 12, 24)
S = 32


def reading(name: str) -> tuple[dict, str]:
    for p in READINGS[name]:
        if (REPO / p).exists():
            doc = json.loads((REPO / p).read_text())
            return {g["id"]: g for g in doc["grains"]}, p
    return {}, ""


def _xy(v) -> list:
    return [round(float(v[0]), 3), round(float(v[1]), 3)]


def base(name: str, log=print) -> None:
    mv = Mov(name)
    by, src = reading(name)
    K = keypoints(mv)
    rows, feats = [], {"tool_h": [], "trk_h": [], "trk_tip": []}
    edges_tool, edges_trk, drifts = {}, {}, {}
    zero = np.zeros(len(rim_profiles(mv, mv.lo, mv.census(K[0]["gid"]), K[0]["r"], 0.0)), np.float32)
    last = None
    for k in K:
        gid, b, r = k["gid"], k["bin"], k["r"]
        if gid != last:
            mv.forget()
            last = gid
        if gid not in edges_tool:
            c0 = mv.centre(gid, mv.rs)
            edges_tool[gid] = edges72(mv, c0[0], c0[1], r)
            res = by.get(gid)
            if res is not None and np.hypot(res["x"] - mv.grains[gid]["x"], res["y"] - mv.grains[gid]["y"]) <= 1.0:
                drifts[gid] = drift_per_bin(res, mv.rs, mv.nb)
                c0 = mv.census(gid) + drifts[gid][mv.rs]
                edges_trk[gid] = edges72(mv, c0[0], c0[1], r)
        row = {"gid": gid, "bin": b, "state": k["state"], "L": k["L"], "r": r, "exit": _xy(k["exit"]),
               "apex": _xy(k["apex"]), "centre": _xy(k["centre"]), "scored": k["scored"], "young": k["young"],
               "full": k["full"], "inside": bool(k["inside"]), "contact": k["contact"], "isolated": k["isolated"],
               "edge": edge_at(edges_tool[gid], k["theta"]),
               "onset": (mv.labels[gid].get("onset") or {}).get("first_visible_bin")}
        feats["tool_h"].append(rim_profiles(mv, b, k["centre"], r, k["theta"]))
        f_h, f_tip = zero, zero
        if gid in drifts:
            res, d = by[gid], drifts[gid]
            i = int(np.argmin(np.abs(np.asarray(res["length"]["frames"]) - k["frame"])))
            c = mv.census(gid) + d[b]
            e = k["exit"] - c
            th = math.atan2(e[1], e[0])
            on = res.get("onset_frame")
            row["trk"] = {"centre": _xy(c), "L": float(res["length"]["px"][i]), "status": res.get("status"),
                          "onset_bin": None if on is None else int(on // mv.L["frames_per_bin"]),
                          "tiptraj": "reader:tiptraj" in (res.get("flags") or []), "edge": edge_at(edges_trk[gid], th)}
            f_h = rim_profiles(mv, b, c, r, th)
            tips = (res.get("tip") or {}).get("xy")
            if row["trk"]["L"] > 0 and tips and tips[i]:
                tip = np.asarray(tips[i], float) + d[b]
                tt = math.atan2(tip[1] - c[1], tip[0] - c[0])
                row["trk"].update(tip=_xy(tip), edge_tip=edge_at(edges_trk[gid], tt))
                f_tip = rim_profiles(mv, b, c, r, tt)
                route = np.asarray(routes.route_at(res, i), float).reshape(-1, 2)
                if len(route) >= 2:
                    q, s = routes.resample(route, 1.0)
                    u = q[min(3, len(q) - 1)] - q[0]
                    row["trk"].update(start=_xy(q[0] + d[b]), dir=_xy(u / max(np.hypot(*u), 1e-9)),
                                      route=np.round(q + d[b], 2).tolist())
        feats["trk_h"].append(f_h)
        feats["trk_tip"].append(f_tip)
        rows.append(row)
    (OUT / f"records_{name}.json").write_text(json.dumps({"movie": name, "reading": src, "rows": rows}))
    np.savez_compressed(OUT / f"records_{name}.npz", **{k: np.stack(v) for k, v in feats.items()})
    n_r = sum("trk" in r for r in rows)
    log(f"{name}: {len(rows)} traces on {len(edges_tool)} grains; reading {src or 'none'}: {n_r} traces on read "
        f"grains, {sum('tip' in r.get('trk', {}) for r in rows)} with a tip", flush=True)


def net(model: str, name: str, log=print) -> None:
    mv = Mov(name)
    z = np.load(OUT / "maps" / f"{model}__{name}.npz")
    bins = z["bins"].astype(int)
    at = {int(b): n for n, b in enumerate(bins)}
    by, _ = reading(name)
    K = keypoints(mv)
    out, series = [], {}
    stacks = {}

    def stack_for(gid, kind):
        """The grain's heat maps moved into its own frame (tool's following or the reading's drift): (bins, 65, 65)."""
        if (gid, kind) not in stacks:
            if len(stacks) >= 2:
                stacks.clear()
            H, C = z[f"h_{gid}"], z[f"c_{gid}"]
            if kind == "tool":
                where = np.array([mv.centre(gid, b) for b in bins])
            else:
                res = by.get(gid)
                if res is None or np.hypot(res["x"] - mv.grains[gid]["x"], res["y"] - mv.grains[gid]["y"]) > 1.0:
                    stacks[(gid, kind)] = None
                    return None
                where = mv.census(gid) + drift_per_bin(res, mv.rs, mv.nb)[bins]
            G = np.stack([grain_frame(H[n].astype(np.float32) / P_SCALE, origin(C[n][0], C[n][1], HEAT_HALF),
                                      where[n], S) for n in range(len(bins))])
            stacks[(gid, kind)] = (G, where)
        return stacks[(gid, kind)]

    def decode(G, where, n0, n1, n, r):
        x, y, v = peak(G[n0:n1].mean(0), S, S, r + SEARCH)
        return [round(float(where[n][0] + x - S), 3), round(float(where[n][1] + y - S), 3), round(float(v), 4)]

    for k in K:
        gid, b, r = k["gid"], k["bin"], k["r"]
        row = {"gid": gid, "bin": b}
        if b in at:
            n = at[b]
            for kind, suf in (("tool", ""), ("trk", "_trk")):
                st = stack_for(gid, kind)
                if st is None:
                    continue
                G, where = st
                for W in WINDOWS:
                    row[f"w{W}{suf}"] = decode(G, where, max(0, n - W), n + W + 1, n, r)
                row[f"all{suf}"] = decode(G, where, 0, len(bins), n, r)
                if kind == "trk":
                    res = by[gid]
                    if res.get("onset_frame") is not None:
                        ob = int(res["onset_frame"] // mv.L["frames_per_bin"])
                        n0 = int(np.searchsorted(bins, ob))
                        if n0 < len(bins):
                            row["on_trk"] = decode(G, where, n0, len(bins), n, r)
        out.append(row)
    for gid in sorted(mv.labels):
        G, where = stack_for(gid, "tool")
        r = float(mv.grains[gid]["r"])
        pk = np.array([peak(g, S, S, r + SEARCH) for g in G], np.float32)
        ax, ay, av = peak(G.mean(0), S, S, r + SEARCH)
        i, j = int(round(ay)), int(round(ax))
        series[f"pk_{gid}"] = pk - np.array([S, S, 0], np.float32)
        series[f"at_{gid}"] = G[:, max(i - 1, 0):i + 2, max(j - 1, 0):j + 2].max(axis=(1, 2)).astype(np.float32)
        series[f"all_{gid}"] = np.array([ax - S, ay - S, av], np.float32)
    (OUT / f"net_{model}__{name}.json").write_text(json.dumps({"movie": name, "model": model, "rows": out}))
    np.savez_compressed(OUT / f"series_{model}__{name}.npz", bins=bins, **series)
    log(f"{model} on {name}: {len(out)} traces decoded", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "base":
        for m in sys.argv[2:]:
            base(m)
    else:
        for m in sys.argv[3:]:
            net(sys.argv[2], m)
