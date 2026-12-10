"""What a biologist reads off a movie, held out: the germination curve's T50, the median growth rate, the median
last traced length, the reading's against the annotator's.

    python -m prototypes.four_movies.bio [NAME ...] [--movies ld,m2,m1,wt]

NAME: readings of bench.py (runs/research/four_movies/bench/<movie>_<NAME>; default v11). Numbers are
``evaluate.score``'s ``population`` and ``growth`` (grains with labels only): T50 in bins, rates in px a bin over
the annotator's traced span, "within" = grains whose rate is within the scorer's tolerance of the annotator's."""
from __future__ import annotations

import json
import sys

from sparsetrack.evaluate import load, score

from .bench import MOVIES, OUT, REPO


def line(movie: str, name: str) -> str:
    f = OUT / f"{movie}_{name}" / "predictions.json"
    if not f.exists():
        return f"{movie} {name}: no reading"
    pred = json.loads(f.read_text())
    rep = score(load(str(REPO / MOVIES[movie][1])), pred)
    pop, gr, fpb = rep["population"] or {}, rep["growth"] or {}, int(pred["frames_per_bin"])
    t50 = lambda v: "-" if v is None else f"{v / fpb:.0f}"  # noqa: E731
    return (f"{movie} {name}: T50 bin {t50(pop.get('t50_model'))} (annotator {t50(pop.get('t50_human'))}), largest gap "
            f"between the germination curves {pop.get('max_gap')} | growth px/bin {gr.get('rate_model_median', 0) * 1:.2f} "
            f"(annotator {gr.get('rate_human_median', 0):.2f}), rank correlation {gr.get('rate_spearman', 0):.2f}, within "
            f"tolerance {gr.get('rate_within')}/{gr.get('grains_with_rate')} | last traced length {gr.get('last_length_model_median')} px "
            f"(annotator {gr.get('last_length_human_median')}), rank correlation {gr.get('last_length_spearman', 0):.2f}")


if __name__ == "__main__":
    a = sys.argv[1:]
    movies = a.pop(a.index("--movies") + 1).split(",") if "--movies" in a else list(MOVIES)
    a = [x for x in a if x != "--movies"]
    for name in a or ["v11"]:
        for m in movies:
            print(line(m, name), flush=True)
