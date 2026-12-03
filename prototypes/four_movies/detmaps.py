"""A tip detector's maps of one labelled movie, every bin (``tiptraj.det_cache``), into a given folder.

    python -m prototypes.four_movies.detmaps MOVIE CHECKPOINT OUT_DIR"""
import sys

from sparsetrack import tiptraj

from .bench import MOVIES, REPO

if __name__ == "__main__":
    movie, model, out = sys.argv[1:4]
    tiptraj.det_cache(REPO / MOVIES[movie][0], model, print, out=out)
