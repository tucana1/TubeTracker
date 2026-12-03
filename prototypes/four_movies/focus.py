"""Focus changes in a movie, and the onset labels that sit on them.

    python -m prototypes.four_movies.focus [NAME] [MOVIE ...]

Per movie: the sharpness of every bin (mean |Laplacian| of the bin average, the frame's middle) and the bins where it
jumps UP by more than ``JUMP`` from one bin to the next (the microscope was refocused). An onset label whose first
visible bin is at such a jump says when the tube became VISIBLE to the annotator, not when it emerged: before the
jump the movie is blurred and a tube of a few px cannot be seen (the wild type, bin 36: 12 of 28 onset labels; the
traces six bins later are already 6 to 31 px long). With NAME (runs/research/four_movies/bench/<movie>_<NAME>), that
reading's onsets with and without those grains, and where the reading puts the censored ones.
"""
from __future__ import annotations

import json
import sys

import cv2
import numpy as np

from sparsetrack import stack
from sparsetrack.evaluate import load, score

from .bench import MOVIES, OUT, REPO

JUMP = 1.25   # a bin this much sharper than the one before it
NEAR = 1      # an onset label within this many bins of the jump is censored by it


def sharpness(cache) -> np.ndarray:
    bins, meta = stack.load(cache)
    out = []
    for b in range(int(meta["n_bins"])):
        f = np.nan_to_num(np.asarray(bins[b], np.float32))
        h, w = f.shape
        out.append(float(np.abs(cv2.Laplacian(f[h // 6:-h // 6:2, w // 6:-w // 6:2], cv2.CV_32F)).mean()))
    return np.asarray(out)


def refocus_bins(sh: np.ndarray, jump: float = JUMP) -> list[int]:
    """Bins sharper than the bin before by ``jump`` (and still so against the two bins before that)."""
    out = []
    for b in range(3, len(sh)):
        if sh[b] >= jump * sh[b - 1] and sh[b] >= jump * np.median(sh[b - 3:b]):
            out.append(b)
    return out


def censored(lab: dict, jumps: list[int], near: int = NEAR) -> dict[str, int]:
    """grain -> the refocus bin its onset label sits on."""
    out = {}
    for gid, L in lab["labels"].items():
        o = L.get("onset") or {}
        fv = o.get("first_visible_bin")
        if o.get("verdict") == "emerged_within" and fv is not None:
            for j in jumps:
                if abs(int(fv) - j) <= near:
                    out[gid] = j
    return out


def main(name: str | None, movies: list[str]):
    for m in movies:
        cache = REPO / MOVIES[m][0]
        lab = json.loads((REPO / MOVIES[m][1]).read_text())
        sh = sharpness(cache)
        jumps = refocus_bins(sh)
        cen = censored(lab, jumps)
        n_on = sum(1 for L in lab["labels"].values() if (L.get("onset") or {}).get("verdict") == "emerged_within")
        txt = (f"{m}: refocused at bin(s) {jumps or 'none'} "
               + " ".join(f"(bin {j}: sharpness {sh[j - 1]:.2f} -> {sh[j]:.2f})" for j in jumps)
               + f" | onset labels on a refocus: {len(cen)} of {n_on}")
        if name:
            fpb = int(json.loads((cache / "meta.json").read_text())["frames_per_bin"])
            pred = json.loads((OUT / f"{m}_{name}" / "predictions.json").read_text())
            rep = score(load(str(REPO / MOVIES[m][1])), pred)
            rows = [r for r in rep["rows"] if "onset_error" in r]
            hit = lambda rs: sum(abs(r["onset_error"]) <= 600 for r in rs)  # noqa: E731
            free = [r for r in rows if r["grain"] not in cen]
            on = [r for r in rows if r["grain"] in cen]
            txt += (f" | {name} onsets {hit(rows)}/{len(rows)}; without those grains {hit(free)}/{len(free)}; on them "
                    f"the reading is before the refocus for {sum(r['onset_error'] < -600 for r in on)}, at it for "
                    f"{hit(on)}, after it for {sum(r['onset_error'] > 600 for r in on)} "
                    f"(bins before: {sorted(int(-r['onset_error'] // fpb) for r in on if r['onset_error'] < -600)})")
        print(txt, flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    name = a[0] if a and a[0] not in MOVIES else None
    main(name, [x for x in a if x in MOVIES] or list(MOVIES))
