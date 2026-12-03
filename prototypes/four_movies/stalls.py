"""Long traces read too short: is the reading's tip ON the annotator's tube (it stalled on the way) or off it?

    python -m prototypes.four_movies.stalls NAME [MOVIE ...] [--min 60]

Per FULL trace of at least ``--min`` px that the reading NAME has too short (< 90%): the reading's tip at that bin
against the annotator's path - how far from the path it is, and how far along the path its nearest point lies (the
reading "got this far"); and since when the reading's length has not grown (by more than 2 px)."""
from __future__ import annotations

import json
import sys

import numpy as np

from sparsetrack import tiptraj

from .bench import MOVIES, OUT, REPO, scored


def along(path: np.ndarray, q: np.ndarray) -> tuple[float, float]:
    """(distance from q to the polyline, arc length of its nearest point)."""
    best, s0 = (np.inf, 0.0), 0.0
    for a, b in zip(path[:-1], path[1:]):
        d = b - a
        n = float(d @ d)
        t = 0.0 if n == 0 else float(np.clip((q - a) @ d / n, 0.0, 1.0))
        dist = float(np.hypot(*(q - (a + t * d))))
        if dist < best[0]:
            best = (dist, s0 + t * np.sqrt(n))
        s0 += np.sqrt(n)
    return best


def main(name: str, movies: list[str], min_len: float = 60.0):
    tot = {"on": 0, "off": 0}
    for m in movies:
        cache, labels = REPO / MOVIES[m][0], REPO / MOVIES[m][1]
        lab = json.loads(labels.read_text())
        meta = json.loads((cache / "meta.json").read_text())
        fpb, rs, nb = int(meta["frames_per_bin"]), int(meta.get("ref_start", 0)), int(meta["n_bins"])
        pred = {g["id"]: g for g in json.loads((OUT / f"{m}_{name}" / "predictions.json").read_text())["grains"]}
        for gid in scored(lab):
            g = pred.get(gid)
            if g is None or not g.get("tip"):
                continue
            frames = np.asarray(g["length"]["frames"])
            L = np.asarray(g["length"]["px"], float)
            drift = tiptraj.drift_per_bin(g, rs, nb)
            for b, t in sorted((int(b), t) for b, t in (lab["labels"][gid].get("traces") or {}).items()):
                h = float(t["length_px"])
                if t["state"] != "full" or t.get("contact") or h < min_len:
                    continue
                i = int(np.argmin(np.abs(frames - (t.get("source_frame") or b * fpb + fpb // 2))))
                if L[i] >= 0.9 * h:
                    continue
                tip = g["tip"]["xy"][i]
                if tip is None or L[i] <= 0:
                    print(f"{m} {gid} b{b}: you {h:.0f} px, nothing read")
                    continue
                H = np.asarray(t["path_xy_ref"], float)
                d, s = along(H, np.asarray(tip, float) + drift[b])
                flat = i
                while flat > 0 and L[i] - L[flat - 1] <= 2.0:
                    flat -= 1
                on = d <= 6.0
                tot["on" if on else "off"] += 1
                print(f"{m} {gid} b{b}: you {h:.0f} px, read {L[i]:.0f} | tip {d:.0f} px from your tube"
                      f"{', ' + format(s, '.0f') + ' px along it (' + format(100 * s / h, '.0f') + '%)' if on else ' (OFF it)'}"
                      f" | not grown since bin {int(frames[flat]) // fpb} ({b - int(frames[flat]) // fpb} bins)")
    print(f"too short and on the annotator's tube: {tot['on']}; off it: {tot['off']}")


if __name__ == "__main__":
    a = sys.argv[1:]
    mn = float(a.pop(a.index("--min") + 1)) if "--min" in a else 60.0
    a = [x for x in a if x != "--min"]
    main(a[0], [x for x in a[1:] if x in MOVIES] or list(MOVIES), mn)
