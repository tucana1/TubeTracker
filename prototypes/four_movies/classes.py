"""Where a reading's lengths are right and wrong, by the traced tube's length.

    python -m prototypes.four_movies.classes NAME [MOVIE ...]     (runs/research/four_movies/bench/<movie>_<NAME>)

Per class of traced length: hits / scored traces, and of the misses how many read no tube at all (a late onset),
too short (< 90%) and too long (> 110%)."""
from __future__ import annotations

import json
import sys

from sparsetrack.evaluate import load, score

from .bench import MOVIES, OUT, REPO

CLASSES = (("< 15 px", 0, 15), ("15-60", 15, 60), ("60-200", 60, 200), (">= 200", 200, 1e9))


def main(name: str, movies: list[str]):
    tot = {c[0]: [0, 0, 0, 0, 0] for c in CLASSES}
    for m in movies:
        pred = json.loads((OUT / f"{m}_{name}" / "predictions.json").read_text())
        rep = score(load(str(REPO / MOVIES[m][1])), pred)
        cells = []
        for cname, lo, hi in CLASSES:
            e = [x for row in rep["rows"] for x in row.get("full", []) if lo <= x["human"] < hi]
            ok = [abs(x["error"]) <= max(2.0, 0.1 * x["human"]) for x in e]
            none = sum(1 for x, o in zip(e, ok) if not o and x["pred"] <= 0)
            short = sum(1 for x, o in zip(e, ok) if not o and 0 < x["pred"] < x["human"])
            long_ = sum(1 for x, o in zip(e, ok) if not o and x["pred"] > x["human"])
            for i, v in enumerate((sum(ok), len(e), none, short, long_)):
                tot[cname][i] += v
            cells.append(f"{cname}: {sum(ok):2d}/{len(e):2d} (none {none}, short {short}, long {long_})")
        print(f"{m:>3} {name}: onsets {rep['onset']['hits']}/{rep['onset']['n_timed']} (early {rep['onset']['early']}, late "
              f"{rep['onset']['late']}) | " + " | ".join(cells))
    print("all: " + " | ".join(f"{k}: {v[0]}/{v[1]} (none {v[2]}, short {v[3]}, long {v[4]})" for k, v in tot.items())
          + f" | lengths {sum(v[0] for v in tot.values())}/{sum(v[1] for v in tot.values())}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:] or list(MOVIES))
