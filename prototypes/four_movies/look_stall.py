"""Look at where a tip-trajectory reading stalls: one grain's candidates round the reading's tip at chosen bins.

    python -m prototypes.four_movies.look_stall MOVIE GID [BIN ...] [--half 110] [--zoom 3] [--gate PX] [weight=value ...]

The grain is read as bench.py reads it (the held-out networks, the drift of the reading named v11). Per bin a tile
centred on the reading's tip then: the image, the chosen body (yellow), every candidate's tip (cyan: found at this
bin, blue: carried from earlier bins), the detector's peaks (red crosses, larger = stronger), and the annotator's
trace of the nearest traced bin within 8 bins (green). Second row: the tube map. Candidates are kept in
runs/research/four_movies/cands/<movie>/<gid>.pkl. Output: runs/research/four_movies/look/<movie>_<gid>.png"""
from __future__ import annotations

import json
import os
import pickle
import sys

import cv2
import numpy as np

from sparsetrack import stack, tiptraj
from sparsetrack.analyze import Params
from sparsetrack.render import Renderer

from .bench import HELD_OUT, MOVIES, OUT, REPO

CANDS = REPO / "runs/research/four_movies/cands"


def setup(movie: str):
    cache = REPO / MOVIES[movie][0]
    meta = json.loads((cache / "meta.json").read_text())
    R = Renderer(*stack.load(cache))
    prob = Renderer(*stack.load(cache / f"prob_{HELD_OUT[movie]['model'].split('/')[-1][:-3]}"))
    # TT_DET: another detector's maps (a folder with one sub-folder a movie, as prototypes/tip_detector/maps3 writes)
    det = tiptraj.DetMaps(REPO / os.environ["TT_DET"] / movie if os.environ.get("TT_DET") else REPO / HELD_OUT[movie]["tiptraj_det"])
    pred = {g["id"]: g for g in json.loads((OUT / f"{movie}_v11" / "predictions.json").read_text())["grains"]}
    census = {c["id"]: c for c in json.loads((cache / "grains.json").read_text())["grains"]}
    return cache, meta, R, prob, det, pred, census


def cands_of(movie: str, gid: str, S=None) -> dict:
    """{"bins": tiptraj.candidates, "drift", "det_scale"} of one grain, built once."""
    f = CANDS / movie / f"{gid}.pkl"
    if f.exists():
        return pickle.loads(f.read_bytes())
    cache, meta, R, prob, det, pred, census = S or setup(movie)
    rs, nb = int(meta.get("ref_start", 0)), int(meta["n_bins"])
    drift = tiptraj.drift_per_bin(pred[gid], rs, nb)
    bins = tiptraj.candidates(R, prob, det, meta, census[gid], drift, int(Params().tiptraj_half))
    out = {"bins": bins, "drift": drift, "det_scale": float(det.scale())}
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_bytes(pickle.dumps(out))
    return out


def main(movie: str, gid: str, show: list[int], half: int = 110, zoom: int = 3, gate: float = 0.0, wset: dict | None = None):
    S = setup(movie)
    cache, meta, R, prob, det, pred, census = S
    rs, nb = int(meta.get("ref_start", 0)), int(meta["n_bins"])
    w = dict(tiptraj.weights(Params()), **(wset or {}))
    if gate > 0:   # the gated reader: candidates and search in one pass (nothing kept)
        drift = tiptraj.drift_per_bin(pred[gid], rs, nb)
        C = {"drift": drift, "det_scale": float(det.scale())}
        bins, choice, L = tiptraj.track_gated(R, prob, det, meta, census[gid], drift, int(Params().tiptraj_half), w,
                                              C["det_scale"] if w.get("det_norm") else 1.0, gate)
    else:
        C = cands_of(movie, gid, S)
        bins, drift = C["bins"], C["drift"]
        choice, L = tiptraj.viterbi(bins, rs, nb, w, C["det_scale"] if w.get("det_norm") else 1.0)
    if not show:   # no bins named: the reading in words (runs of chosen / held bins with their lengths)
        runs, start = [], 0
        for i in range(1, len(choice) + 1):
            kind = lambda k: "none" if k == -1 else "held" if k == -2 else "cand"  # noqa: E731
            if i == len(choice) or kind(choice[i]) != kind(choice[start]):
                runs.append(f"b{rs + start}-{rs + i - 1} {kind(choice[start])} L {L[start]:.0f}->{L[i - 1]:.0f}")
                start = i
        print(f"{movie} {gid} gate {gate}: " + "; ".join(runs))
        return choice, L
    lab = json.loads((REPO / MOVIES[movie][1]).read_text())["labels"].get(gid, {})
    traces = {int(b): np.asarray(t["path_xy_ref"], float) for b, t in (lab.get("traces") or {}).items()
              if t["state"] in ("full", "partial") and len(t["path_xy_ref"]) >= 2}
    g = census[gid]
    top, bot = [], []
    last = None
    state = {}
    for i, k in enumerate(choice):   # the reading's tip and body at every bin (held bins: the last chosen)
        if k >= 0:
            last = (bins[rs + i]["tips"][k], bins[rs + i]["bodies"][k])
        state[rs + i] = last
    for b in show:
        st = state.get(b)
        centre = (np.asarray(st[0], float) + drift[b]) if st else np.array([g["x"], g["y"]]) + drift[b]
        cx, cy = float(round(centre[0])), float(round(centre[1]))
        org = np.array([cx - half, cy - half])
        img = np.nan_to_num(R.crop(b, cx, cy, half), nan=0.0)
        lo, hi = np.percentile(img, 1), np.percentile(img, 99)
        img = np.clip((img - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
        img = cv2.cvtColor(cv2.resize(img, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC), cv2.COLOR_GRAY2BGR)
        pm = np.clip(np.nan_to_num(prob.crop(b, cx, cy, half), nan=0.0), 0, 250).astype(np.uint8)
        pm = cv2.cvtColor(cv2.resize(pm, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)

        def px(q):
            return tuple(int(round(v)) for v in ((np.asarray(q, float) - org) * zoom))

        def line(canvas, pts, colour, thick=1):
            cv2.polylines(canvas, [np.round((np.asarray(pts, float) - org) * zoom).astype(np.int32).reshape(-1, 1, 2)],
                          False, colour, thick, cv2.LINE_AA)
        tb = min(traces, key=lambda t: abs(t - b)) if traces else None
        if tb is not None and abs(tb - b) <= 8:
            for canvas in (img, pm):
                line(canvas, traces[tb], (0, 220, 0), 1)
        D = det.tip(b)
        if D is not None:
            x0, y0 = int(cx - half), int(cy - half)
            sub = tiptraj._crop(D, int(cx), int(cy), half).astype(np.float32) / 250.0
            pk = (sub == cv2.dilate(sub, np.ones((9, 9), np.uint8))) & (sub >= tiptraj.DET_MIN)
            for y, x in zip(*np.nonzero(pk)):
                s = 2 + int(6 * min(sub[y, x] / max(C["det_scale"], 1e-6), 1.0))
                cv2.drawMarker(img, (int((x + 0.5) * zoom), int((y + 0.5) * zoom)), (0, 0, 255), cv2.MARKER_TILTED_CROSS, s, 1)
        B = bins.get(b, {"n": 0})
        if B["n"]:
            for t, f in zip(B["tips"], B["F"]):
                col = (255, 255, 0) if f[tiptraj.SRC] < 4 else (255, 120, 0)
                cv2.circle(img, px(np.asarray(t, float) + drift[b]), 4, col, 1, cv2.LINE_AA)
        if st:
            for canvas in (img, pm):
                line(canvas, np.asarray(st[1], float) + drift[b], (0, 255, 255), 1)
            cv2.circle(img, px(np.asarray(st[0], float) + drift[b]), 6, (0, 255, 255), 1, cv2.LINE_AA)
        k = choice[b - rs]
        cv2.putText(img, f"{gid} b{b} L {L[b - rs]:.0f} {'held' if k == -2 else 'none' if k == -1 else 'cand'} n {B['n']}",
                    (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
        top.append(img)
        bot.append(pm)
    out = REPO / "runs/research/four_movies/look" / f"{movie}_{gid}{'_gate' if gate > 0 else ''}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), np.vstack([np.hstack(top), np.hstack(bot)]))
    print(out)
    return choice, L


if __name__ == "__main__":
    a = sys.argv[1:]
    half = int(a.pop(a.index("--half") + 1)) if "--half" in a else 110
    zoom = int(a.pop(a.index("--zoom") + 1)) if "--zoom" in a else 3
    gate = float(a.pop(a.index("--gate") + 1)) if "--gate" in a else 0.0
    a = [x for x in a if x not in ("--half", "--zoom", "--gate")]
    wset = {k: float(v) for k, v in (x.split("=", 1) for x in a if "=" in x)}
    main(a[0], a[1], [int(x) for x in a[2:] if "=" not in x], half, zoom, gate, wset)
