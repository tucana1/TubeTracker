"""Tips between the traces: a grain's later trace says where its tube lay, the tip detector says how far it had
grown.

    python -m prototypes.dense_labels.front validate [MOVIE ...]     # a middle trace hidden, then asked for
    python -m prototypes.dense_labels.front build [MOVIE ...]        # every bin between traces -> dense_<movie>.json

A pollen tube grows at its tip only, and what has grown stays. So between two FULL traces of one grain (bins b1 < b2,
lengths L1 < L2) the tip was, at every bin, at a place on the later trace between L1 and L2 along it, further on
with time. An annotator gives 2 to 4 traces a grain; this gives a tip and a length at many of the bins between them.

Per pair of traces (the later trace moved with the grain: its drift at b less its drift at b2):
- every peak of the tip detector within ``NEAR`` px of the trace, between L1 and L2 along it, is a possible tip of
  its bin; the chain of peaks from the first trace to the second that never goes back along the trace (3 px
  allowed), never faster than ``VMAX`` px a bin, and collects the most detector response, is the tip's history;
- a bin with a peak of the chain has its tip there ("peak"); a bin between two links of the chain (a link: a peak
  or a trace) no more than ``BRACKET`` px apart along the trace and ``BRACKET_BINS`` bins apart in time has its tip
  between them, placed by time ("bracketed": the detector did not see this tip, the labels do); other bins stay
  unknown, with the stretch of the trace the tip is somewhere on. (Links far apart in time are not trusted to
  bracket: a peak on an old stretch of the tube is often another tube's tip crossing it. Without the limit in time
  the hidden middle traces of the wild type that fell in such a bracket were 60 px off.)

First tried and dropped: the far end of the tube map along the later trace as the front (made non-decreasing in
time). On the dense movies the map along the trace is ahead of or behind the tip by tens of px (other tubes lie on
the trace, the tube swings): hidden middle traces of the wild type, median error 48 px (a detector peak: 3 px).

``validate``: for grains with three traces the middle one is hidden; its bin's tip and length against the
annotator's. Maps: each movie's held-out ones (bench.HELD_OUT)."""
from __future__ import annotations

import json
import sys

import cv2
import numpy as np

from sparsetrack import tiptraj

from prototypes.four_movies.bench import MOVIES, REPO, scored
from prototypes.four_movies.look_stall import setup

OUT = REPO / "runs/research/dense_labels"
NEAR, WEAK, VMAX, BACK, BRACKET, BRACKET_BINS = 5.0, 0.15, 8.0, 3.0, 12.0, 12


def peaks_on(D, seg: np.ndarray, floor: float) -> list[tuple[int, float, float, float]]:
    """Detector peaks within NEAR px of the points ``seg``: (index of the nearest point, strength, x, y)."""
    x0, y0 = max(int(seg[:, 0].min()) - 8, 0), max(int(seg[:, 1].min()) - 8, 0)
    x1, y1 = int(seg[:, 0].max()) + 9, int(seg[:, 1].max()) + 9
    sub = np.asarray(D[y0:y1, x0:x1], np.float32) / 250.0
    out = []
    if sub.size:
        pk = (sub == cv2.dilate(sub, np.ones((9, 9), np.uint8))) & (sub >= floor)
        for y, x in zip(*np.nonzero(pk)):
            d = np.hypot(seg[:, 0] - (x + x0 + 0.5), seg[:, 1] - (y + y0 + 0.5))
            j = int(np.argmin(d))
            if d[j] <= NEAR:
                out.append((j, float(sub[y, x]), x + x0 + 0.5, y + y0 + 0.5))
    return out


def between(det, scale: float, b1: int, L1: float, b2: int, t2: dict, drift) -> dict | None:
    """Every bin from b1 to b2: {"bins", "length" (NaN: unknown), "tip" (reference coordinates at that bin), "kind"
    ("trace", "peak", "bracketed", "unknown"), "lo", "hi" (the tip is between these lengths along the trace)}.
    ``det``: the detector's maps (``tiptraj.DetMaps``); ``drift``: indexable by bin, where the grain was."""
    L2 = float(t2["length_px"])
    q, s = tiptraj._resample(np.asarray(t2["path_xy_ref"], float), 1.0)
    if len(q) < 8 or s[-1] < 8 or L2 < L1:
        return None
    s = s * (L2 / s[-1])                                   # along the trace, in the annotator's own length
    bins = list(range(b1, b2 + 1))
    lo_i = int(np.searchsorted(s, max(L1 - NEAR, 0.0)))
    nodes = [(b1, L1, 0.0, None)]                          # (bin, place along the trace, response, (x, y))
    for b in bins[1:-1]:
        D = det.tip(b)
        if D is None:
            continue
        seg = q[lo_i:] - drift[b2] + drift[b]
        for j, v, x, y in peaks_on(D, seg, WEAK * scale):
            nodes.append((b, float(s[lo_i + j]), min(v / max(scale, 1e-6), 1.0), (x, y)))
    nodes.append((b2, L2, 0.0, None))
    nodes.sort(key=lambda n: n[0])
    nb_, ns = np.array([n[0] for n in nodes]), np.array([n[1] for n in nodes])
    score, back = np.full(len(nodes), -np.inf), np.full(len(nodes), -1)
    score[0] = 0.0
    for j in range(1, len(nodes)):
        ok = (nb_[:j] < nb_[j]) & (ns[j] >= ns[:j] - BACK) & (ns[j] - ns[:j] <= VMAX * (nb_[j] - nb_[:j]) + NEAR) & np.isfinite(score[:j])
        if ok.any():
            i = int(np.argmax(np.where(ok, score[:j], -np.inf)))
            score[j], back[j] = score[i] + nodes[j][2], i
    if not np.isfinite(score[-1]):
        return None
    chain, j = [], len(nodes) - 1
    while j >= 0:
        chain.append(nodes[j])
        j = back[j]
    chain = chain[::-1]
    cs = np.maximum.accumulate([c[1] for c in chain])       # the links' places, never back
    at = {c[0]: (k, c) for k, c in enumerate(chain)}
    cb = np.array([c[0] for c in chain])
    length, tips, kind, lo, hi = [], [], [], [], []
    for b in bins:
        if b in at:
            k, c = at[b]
            pos = np.array(c[3]) if c[3] is not None else q[int(np.argmin(np.abs(s - cs[k])))] - drift[b2] + drift[b]
            length.append(float(cs[k])); tips.append(pos); kind.append("trace" if c[3] is None else "peak")
            lo.append(float(cs[k])); hi.append(float(cs[k]))
            continue
        k = int(np.searchsorted(cb, b)) - 1                 # between links k and k + 1
        a, c = float(cs[k]), float(cs[k + 1])
        lo.append(a); hi.append(c)
        if c - a <= BRACKET and cb[k + 1] - cb[k] <= BRACKET_BINS:
            v = a + (c - a) * (b - cb[k]) / (cb[k + 1] - cb[k])
            length.append(v); kind.append("bracketed")
            tips.append(q[int(np.argmin(np.abs(s - v)))] - drift[b2] + drift[b])
        else:
            length.append(float("nan")); kind.append("unknown"); tips.append(np.array([np.nan, np.nan]))
    return {"bins": bins, "length": np.asarray(length), "tip": np.asarray(tips), "kind": kind,
            "lo": np.asarray(lo), "hi": np.asarray(hi)}


def traces_of(lab: dict, gid: str) -> list[tuple[int, dict]]:
    return sorted((int(k), t) for k, t in (lab["labels"].get(gid, {}).get("traces") or {}).items()
                  if t["state"] == "full" and len(t.get("path_xy_ref") or []) >= 2)


def validate(movies: list[str]) -> None:
    for m in movies:
        S = setup(m)
        cache, meta, R, prob, det, pred, census = S
        lab = json.loads((REPO / MOVIES[m][1]).read_text())
        rs, nb = int(meta.get("ref_start", 0)), int(meta["n_bins"])
        scale = float(det.scale())
        rows, kinds = [], {"peak": 0, "bracketed": 0, "unknown": 0}
        for gid in scored(lab):
            tr = traces_of(lab, gid)
            drift = tiptraj.drift_per_bin(pred[gid], rs, nb)
            for i in range(len(tr) - 2):
                (b1, t1), (b2, t2), (b3, t3) = tr[i:i + 3]
                if t3["length_px"] - t1["length_px"] < 10:
                    continue
                d = between(det, scale, b1, float(t1["length_px"]), b3, t3, drift)
                if d is None:
                    continue
                for kd in d["kind"][1:-1]:
                    kinds[kd] += 1
                n = b2 - b1
                h = float(t2["length_px"])
                inside = d["lo"][n] - 3 <= h <= d["hi"][n] + 3
                if d["kind"][n] == "unknown":
                    rows.append((h, np.nan, np.nan, 0, inside))
                    continue
                e = float(d["length"][n] - h)
                te = float(np.hypot(*(d["tip"][n] - np.asarray(t2["path_xy_ref"][-1], float))))
                rows.append((h, e, te, 1 if d["kind"][n] == "peak" else 2, inside))
                print(f"{m} {gid} b{b1}-[{b2}]-{b3}: annotator {h:.0f} px, read {d['length'][n]:.0f} ({e:+.0f}), tip "
                      f"{te:.0f} px from the apex, {d['kind'][n]}", flush=True)
        if rows:
            A = np.array(rows, float)
            tol, ttol = np.maximum(2.0, 0.1 * A[:, 0]), np.maximum(5.0, 0.1 * A[:, 0])
            tot = sum(kinds.values())
            txt = (f"{m}: bins between traces {tot}: peak {kinds['peak']}, bracketed {kinds['bracketed']}, unknown "
                   f"{kinds['unknown']} | hidden middle traces {len(A)}, the annotator's length inside the bracket "
                   f"{int(A[:, 4].sum())}")
            for name, code in (("peak", 1), ("bracketed", 2)):
                sel = A[:, 3] == code
                if sel.any():
                    txt += (f" | {name} {int(sel.sum())}: length within tolerance {int((np.abs(A[sel, 1]) <= tol[sel]).sum())}"
                            f" (median |error| {np.median(np.abs(A[sel, 1])):.1f} px), tip within tolerance "
                            f"{int((A[sel, 2] <= ttol[sel]).sum())} (median {np.median(A[sel, 2]):.1f} px)")
            print(txt, flush=True)


def build(movies: list[str]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for m in movies:
        S = setup(m)
        cache, meta, R, prob, det, pred, census = S
        lab = json.loads((REPO / MOVIES[m][1]).read_text())
        rs, nb = int(meta.get("ref_start", 0)), int(meta["n_bins"])
        scale = float(det.scale())
        out, count = {}, {"peak": 0, "bracketed": 0, "unknown": 0}
        for gid in scored(lab):
            tr = traces_of(lab, gid)
            drift = tiptraj.drift_per_bin(pred[gid], rs, nb)
            rows = []
            for (b1, t1), (b2, t2) in zip(tr[:-1], tr[1:]):
                if b2 - b1 < 2:
                    continue
                d = between(det, scale, b1, float(t1["length_px"]), b2, t2, drift)
                if d is None:
                    continue
                for n in range(1, len(d["bins"]) - 1):
                    count[d["kind"][n]] += 1
                    known = d["kind"][n] != "unknown"
                    rows.append({"bin": int(d["bins"][n]), "kind": d["kind"][n], "from_trace_bin": int(b2),
                                 "length_px": round(float(d["length"][n]), 1) if known else None,
                                 "tip_xy_ref": [round(float(v), 1) for v in d["tip"][n]] if known else None,
                                 "between_px": [round(float(d["lo"][n]), 1), round(float(d["hi"][n]), 1)]})
            if rows:
                out[gid] = rows
        (OUT / f"dense_{m}.json").write_text(json.dumps({"movie": m, "frames_per_bin": meta["frames_per_bin"], "grains": out}))
        print(f"{m}: {len(out)} grains, bins between traces: " + ", ".join(f"{k} {v}" for k, v in count.items()), flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    (validate if a[0] == "validate" else build)([x for x in a[1:] if x in MOVIES] or ["wt", "m1", "m2", "ld"])
