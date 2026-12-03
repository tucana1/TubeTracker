"""One grain read by the tip-trajectory reader with and without gated candidates (held-out networks), against its traces.

    python -m prototypes.four_movies.gate_try MOVIE GID[,GID...] [key=value ...]     (e.g. tiptraj_gate=20)

Prints per FULL trace the annotator's length, and for the reading as v11 has it and as read now: length and how far
its tip is from the annotator's apex."""
from __future__ import annotations

import json
import sys
import time

import numpy as np

from sparsetrack import tiptraj
from sparsetrack.analyze import Params

from .bench import HELD_OUT, MOVIES, REPO
from .look_stall import setup


def at(res: dict, frame: int, drift: np.ndarray, fpb: int, apex: np.ndarray) -> tuple[float, float]:
    frames = np.asarray(res["length"]["frames"])
    i = int(np.argmin(np.abs(frames - frame)))
    L = float(res["length"]["px"][i])
    tip = (res.get("tip") or {}).get("xy")
    if not tip or tip[i] is None or L <= 0:
        return L, float("nan")
    return L, float(np.hypot(*(np.asarray(tip[i], float) + drift[frames[i] // fpb] - apex)))


def main(movie: str, gids: list[str], sets: dict):
    cache, meta, R, prob, det, pred, census = setup(movie)
    rs, nb, fpb = int(meta.get("ref_start", 0)), int(meta["n_bins"]), int(meta["frames_per_bin"])
    lab = json.loads((REPO / MOVIES[movie][1]).read_text())["labels"]
    p = Params(young_exit_model=str(REPO / HELD_OUT[movie]["young_exit_model"]), **sets)
    scale = det.scale()
    for gid in gids:
        t0 = time.time()
        new = tiptraj.read(pred[gid], R, prob, meta, census[gid], p, det, scale)
        drift = tiptraj.drift_per_bin(pred[gid], rs, nb)
        cells = []
        for b, t in sorted((int(b), t) for b, t in (lab[gid].get("traces") or {}).items()):
            if t["state"] != "full":
                continue
            H = np.asarray(t["path_xy_ref"], float)
            f = t.get("source_frame") or b * fpb + fpb // 2
            (L0, d0), (L1, d1) = at(pred[gid], f, drift, fpb, H[-1]), at(new, f, drift, fpb, H[-1])
            ok = lambda L: "*" if abs(L - t["length_px"]) <= max(2.0, 0.1 * t["length_px"]) else " "  # noqa: E731
            cells.append(f"b{b} you {t['length_px']:.0f} | v11 {L0:.0f}{ok(L0)} tip {d0:.0f} | now {L1:.0f}{ok(L1)} tip {d1:.0f}")
        print(f"{movie} {gid} [{time.time() - t0:.0f} s] onset v11 {pred[gid].get('onset_frame') and pred[gid]['onset_frame'] // fpb} now "
              f"{new.get('onset_frame') and new['onset_frame'] // fpb}: " + " || ".join(cells), flush=True)


if __name__ == "__main__":
    sys.path.insert(0, str(REPO / "scripts"))
    from synth_bench import parse_value
    a = sys.argv[1:]
    main(a[0], a[1].split(","), {k: parse_value(v) for k, v in (x.split("=", 1) for x in a[2:])})
