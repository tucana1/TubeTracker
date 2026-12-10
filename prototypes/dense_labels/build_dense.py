"""Training samples for the tip detector from the tips between the traces (front.py), in build3.py's format.

    python -m prototypes.dense_labels.build_dense MOVIE --det DIR [--cap 700] [--tag D]

Per movie: ``samplesD_<movie>.npy`` / ``.npz`` beside ``samples3_<movie>`` (prototypes/tip_detector), kind
"dense_apex" (index 7): 192 px extractions at bins BETWEEN the traces, each centred (+/- 40 px) on a tip that
front.py placed (a detector peak on the later trace, or bracketed between two links), up to ``--cap`` of them (long
tubes and bracketed tips first: a tip of at least 40 px weighs 1, a shorter one 0.3, a bracketed one twice that).

Every labelled grain in an extraction is given what is known of it AT THAT BIN:
- traced at that bin: as build.annotate;
- between two traces with a placed tip: the later trace (moved with the grain) cut at the tip's length is the body,
  its end the apex (sigma 2.5 px, bracketed 3.5), the rest of the later trace is "not tube yet" (scored);
- between two traces, tip unknown: the later trace up to the last link is body, the stretch the tip is somewhere on
  is blind, the rest scored;
- before its first trace or after its last: blind (its grain, its nearest trace, 40 px round that trace's end).

``--det``: the detector maps the tips are placed with (a network that saw neither this movie nor the movie the
samples will be tested on: for the wild type's fold, the version 3 folds, runs/research/tip_detector/det3/...).
The grain's place at a bin: the labelling tool's following (offsets_<movie>.npz), as build3's shifted samples.

Result, 10 Dec 2026 (wild type held out; ld, m2, m1 placed with the version 3 folds' maps, 700 extractions each;
``train3 --train ld m2 m1 --shift --long-w 2 --protect --dense 0.7`` = tip5d_ldm2m1, against tip3_all, the same
recipe without them): the tip of a long wild-type tube has a peak at 0.54 of the bins between two traces (0.45), the
longest blind run 28 bins (31), medians of 55 stretches; the reader with its maps reads 41 of 77 lengths (41), tips
36 (37), onsets 9 of 27 (9), at least 200 px 2 of 15 (2), a candidate at the apex 7 of 15 (7). Not adopted: the
tips it adds are ones a detector already saw (peak) or nearly (bracketed); where the detector is blind for tens of
bins the labels say only "somewhere on this stretch", and those bins stay unscored."""
from __future__ import annotations

import argparse
import time

import numpy as np

from sparsetrack import tiptraj

from prototypes.tip_detector.build import BAND, EXT, seg_dist
from prototypes.tip_detector.build3 import KINDS3, N_AP, cut_path
from prototypes.tip_detector.common import OUT, REPO
from prototypes.tip_detector.common3 import CHANNELS3, Q, Movie3

from .front import between

KIND_DENSE = len(KINDS3)   # 7


def place(mv: Movie3, det) -> dict:
    """(gid, bin) -> {"kind", "len", "lo", "hi", "b2"} for every bin between two FULL traces of a labelled grain."""
    scale = float(det.scale())
    zero = np.zeros((mv.nb + 1, 2))
    out = {}
    for gid in mv.labels:
        tr = [(b, t) for b, t in mv.traces(gid, ("full",)) if len(t.get("path_xy_ref") or []) >= 2]
        drift = np.asarray(mv.offsets[gid], float) if gid in mv.offsets else zero
        for (b1, t1), (b2, t2) in zip(tr[:-1], tr[1:]):
            if b2 - b1 < 2:
                continue
            d = between(det, scale, b1, float(t1["length_px"]), b2, t2, drift)
            if d is None:
                continue
            for n in range(1, len(d["bins"]) - 1):
                out[(gid, int(d["bins"][n]))] = {"kind": d["kind"][n], "len": float(d["length"][n]), "lo": float(d["lo"][n]),
                                                 "hi": float(d["hi"][n]), "b2": int(b2)}
    return out


def moved(mv: Movie3, gid: str, t: dict, bt: int, b: int) -> np.ndarray:
    """A trace of bin ``bt`` where its grain is at bin ``b`` (reference coordinates)."""
    path = np.asarray(t.get("path_xy_ref") or [], float).reshape(-1, 2)
    if gid in mv.offsets and len(path):
        path = path + np.asarray(mv.offsets[gid][b], float) - np.asarray(mv.offsets[gid][bt], float)
    return path


def stretch(q: np.ndarray, a: float, c: float) -> np.ndarray:
    line, s = tiptraj._resample(q, 1.0)
    keep = (s >= a) & (s <= c)
    return line[keep] if keep.sum() >= 2 else line[[int(np.argmin(np.abs(s - a))), int(np.argmin(np.abs(s - c)))]]


def annotate_dense(mv: Movie3, D: dict, b: int, cx: float, cy: float, half: int):
    """Scored region, body, apexes (x, y, sigma, L), blind and near masks of an extraction of bin b."""
    S = 2 * half
    x0, y0 = cx - half + 0.5, cy - half + 0.5
    jj, ii = np.meshgrid(np.arange(S, dtype=np.float32), np.arange(S, dtype=np.float32))
    scored, blind, body, near = (np.zeros((S, S), bool) for _ in range(4))
    apexes = []
    for gid, lab in mv.labels.items():
        traces = {int(k): t for k, t in (lab.get("traces") or {}).items()}
        t = traces.get(b)
        gx, gy, r = mv.grain_at(gid, b, t)
        longest = max([float(v.get("length_px") or 0.0) for v in traces.values()] or [0.0])
        if np.hypot(gx - cx, gy - cy) > half * 1.5 + r + 40 + longest:
            continue
        gd = np.hypot(jj - (gx - x0), ii - (gy - y0))
        near |= gd <= r + 8
        if t is not None:                                   # traced at this bin: as build.annotate
            q = np.asarray(t.get("path_xy_ref") or [], float).reshape(-1, 2) - [x0, y0]
            st = t["state"]
            if len(q) >= 2:
                near |= seg_dist(jj, ii, q) <= 8
            if st == "full" and len(q) >= 2:
                d = seg_dist(jj, ii, q)
                scored |= (gd <= r + BAND) | (d <= BAND)
                body |= d <= 2.5
                apexes.append((q[-1][0], q[-1][1], 2.0, float(t.get("length_px") or 0.0)))
            elif st == "partial" and len(q) >= 2:
                d = seg_dist(jj, ii, q)
                scored |= (gd <= r + BAND) | (d <= BAND)
                body |= d <= 2.5
                blind |= np.hypot(jj - q[-1][0], ii - q[-1][1]) <= 40
            elif st in ("no_tube", "burst"):
                scored |= gd <= r + BAND
            else:
                blind |= gd <= r + 40
                if len(q) >= 2:
                    blind |= (seg_dist(jj, ii, q) <= BAND) | (np.hypot(jj - q[-1][0], ii - q[-1][1]) <= 40)
            continue
        e = D.get((gid, b))
        if e is not None:                                   # between two traces
            t2 = traces[e["b2"]]
            q = moved(mv, gid, t2, e["b2"], b) - [x0, y0]
            s_tot = float(np.hypot(*np.diff(q, axis=0).T).sum())
            k = s_tot / max(float(t2["length_px"]), 1e-6)   # the trace's own arc per annotator's px
            d = seg_dist(jj, ii, q)
            near |= d <= 8
            scored |= (gd <= r + BAND) | (d <= BAND)
            if e["kind"] in ("peak", "bracketed"):
                qc = cut_path(q, max(1.0, e["len"] * k))
                body |= seg_dist(jj, ii, qc) <= 2.5
                apexes.append((qc[-1][0], qc[-1][1], 2.5 if e["kind"] == "peak" else 3.5, e["len"]))
            else:
                if e["lo"] * k > 2.0:
                    body |= seg_dist(jj, ii, cut_path(q, e["lo"] * k)) <= 2.5
                blind |= seg_dist(jj, ii, stretch(q, max(e["lo"] * k - 10.0, 0.0), e["hi"] * k + 10.0)) <= BAND
            continue
        # before the first trace or after the last: nothing is known here
        blind |= gd <= r + 40
        full = sorted(bt for bt, v in traces.items() if v["state"] in ("full", "partial") and len(v.get("path_xy_ref") or []) >= 2)
        if full:
            bt = min(full, key=lambda v: abs(v - b))
            q = moved(mv, gid, traces[bt], bt, b) - [x0, y0]
            blind |= (seg_dist(jj, ii, q) <= BAND) | (np.hypot(jj - q[-1][0], ii - q[-1][1]) <= 40)
    scored &= ~blind
    return scored, body, apexes, blind, near


def build(name: str, det_dir: str, cap: int = 700, seed: int = 0, log=print) -> None:
    mv = Movie3(name)
    det = tiptraj.DetMaps(REPO / det_dir if not str(det_dir).startswith("/") else det_dir)
    D = place(mv, det)
    rng = np.random.default_rng(seed)
    W, H = mv.R.width, mv.R.height
    gids = sorted(mv.labels)
    keys = [(g, b) for (g, b), e in D.items() if e["kind"] in ("peak", "bracketed") and mv.lo <= b <= mv.hi and e["len"] >= 4.0]
    w = np.array([(1.0 if D[k]["len"] >= 40 else 0.3) * (2.0 if D[k]["kind"] == "bracketed" else 1.0) for k in keys])
    pick = rng.choice(len(keys), size=min(cap, len(keys)), replace=False, p=w / w.sum()) if keys else []
    plan = []
    for i in sorted(pick):
        gid, b = keys[i]
        e = D[(gid, b)]
        t2 = mv.labels[gid]["traces"][str(e["b2"])]
        q = moved(mv, gid, t2, e["b2"], b)
        k = float(np.hypot(*np.diff(q, axis=0).T).sum()) / max(float(t2["length_px"]), 1e-6)
        tip = cut_path(q, max(1.0, e["len"] * k))[-1]
        cx = float(np.clip(round(tip[0] + rng.uniform(-40, 40)), EXT + 4, W - EXT - 4))
        cy = float(np.clip(round(tip[1] + rng.uniform(-40, 40)), EXT + 4, H - EXT - 4))
        plan.append((b, cx, cy, gid))
    N, S = len(plan), 2 * EXT
    xpath = OUT / f"samplesD_{name}.npy"
    X = np.lib.format.open_memmap(xpath, mode="w+", dtype=np.int8, shape=(N, len(CHANNELS3), S, S))
    SC, BO, BL, NE, AP, INFO = [], [], [], [], [], []
    t0 = time.time()
    for n, (b, cx, cy, gid) in enumerate(plan):
        X[n] = np.round(mv.inputs3(b, cx, cy, EXT) * Q).astype(np.int8)
        sc, bo, ap, bl, ne = annotate_dense(mv, D, b, cx, cy, EXT)
        a = np.full((N_AP, 4), np.nan, np.float32)
        for i, p in enumerate(ap[:N_AP]):
            a[i] = p
        SC.append(np.packbits(sc, axis=-1)); BO.append(np.packbits(bo, axis=-1)); BL.append(np.packbits(bl, axis=-1))
        NE.append(np.packbits(ne, axis=-1)); AP.append(a)
        INFO.append((gids.index(gid), b, KIND_DENSE, cx, cy, 0))
    X.flush()
    del X
    apx = np.stack(AP)
    np.savez_compressed(OUT / f"samplesD_{name}.npz", scored=np.stack(SC), body=np.stack(BO), blind=np.stack(BL),
                        near=np.stack(NE), apex=apx, info=np.array(INFO, np.float32), gids=np.array(gids),
                        channels=np.array(CHANNELS3), labelled_fraction=len(mv.labels) / len(mv.grains), det=str(det_dir))
    kinds = {k: sum(1 for e in D.values() if e["kind"] == k) for k in ("peak", "bracketed", "unknown")}
    log(f"{name}: bins between traces {kinds}; {N} extractions (bracketed tips at their centre "
        f"{sum(D[keys[i]]['kind'] == 'bracketed' for i in pick)}), apexes {int(np.isfinite(apx[:, :, 0]).sum())} "
        f"(long {int((apx[:, :, 3] >= 60).sum())}), {time.time() - t0:.0f} s -> {xpath.name} "
        f"({xpath.stat().st_size / 1e6:.0f} MB)", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("movie")
    ap.add_argument("--det", required=True)
    ap.add_argument("--cap", type=int, default=700)
    a = ap.parse_args()
    build(a.movie, a.det, a.cap)
