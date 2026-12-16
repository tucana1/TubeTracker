"""The two screens for grains with more than one tube, side by side: what both find, and what only one does.

    python -m prototypes.multi_tube.both NAME          (after run_real.py and rim_tracks.py on the same movie)

They work on different things - ``detect.py`` on when material arrives along each tube, ``rim_tracks.py`` on tubes
traced from the rim at every look - and their mistakes are different ones: of 293 grains of the four labelled movies
(none known to have two tubes) they flag 13 and 7, both together 1. Of 20 synthetic grains with two tubes in movies made
after both were fixed they find 19 and 12, both together 11; of 29 with one or none, neither any. So: what both give is
nearly certain and about half of what there is; what one gives is worth a look."""
from __future__ import annotations

import csv
import json
import math
import pickle
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "runs/research/multi_tube"


def main(name: str) -> None:
    old = {g["id"]: g for g in json.loads((OUT / "real" / f"{name}.json").read_text())["grains"]}
    rows, n = [], 0
    for gid, ts, (pairs, _), alone in pickle.loads((OUT / f"rim_{name}.pkl").read_bytes()):
        n += 1
        a, b = old.get(gid, {}).get("n_tubes", 0) >= 2, bool(pairs)
        if not (a or b):
            continue
        tubes = "; ".join(f"{math.degrees(np.median(ts[i]['a'])) % 360:.0f} deg from bin {ts[i]['b'][0]}, {ts[i]['iso'][-1]:.0f} px"
                          for i in sorted({i for p in pairs for i in p})) if b else \
            "; ".join(f"{t['exit_deg'] % 360:.0f} deg from bin {t['emerge_bin']}, {t['final_px']:.0f} px" for t in old[gid]["tubes"])
        rows.append((gid, "both" if a and b else "arrival only" if a else "rim only", "alone" if alone else "touching others or at the edge", tubes))
    rows.sort(key=lambda r: (r[2] != "alone", r[1] != "both", r[0]))
    with open(OUT / f"two_tubes_{name}.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(("grain", "found by", "grain is", "tubes"))
        w.writerows(rows)
    sure = [r for r in rows if r[1] == "both" and r[2] == "alone"]
    print(f"{name}: {n} grains. Two tubes by both screens: {len(sure)}" + "".join(f"\n   {r[0]}: {r[3]}" for r in sure))
    rest = [r for r in rows if r not in sure]
    if rest:
        print(f"to look at - by one screen only, or on grains that touch others ({len(rest)}; most are tubes passing by): " + ", ".join(f"{r[0]} ({r[1]})" for r in rest))
    print(f"table: runs/research/multi_tube/two_tubes_{name}.csv")


if __name__ == "__main__":
    main(Path(sys.argv[1]).name)
