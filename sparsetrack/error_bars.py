"""Ranges for a movie's numbers (T50, median growth, median final length) once some of its grains have been checked.

The unchecked grains are filled in many times over with errors the model is known to make. A draw takes one labelled
movie (a movie's errors go together: in a crowded one everything is read short) and gives every unchecked grain the
error the model made on one of that movie's grains of about the same confidence, read by networks that had never seen
the movie (``models/errors_v12.json``: four movies, 109 grains). The grains already checked here are a source of
errors as well, the likelier the more there are (n / (n + SELF)). The movie's number is computed in every draw; the
range is the middle 95% of them, set round the number shown.

Tried leaving one movie out (``prototypes/population/error_bars.py``; 16 Dec 2026): with the least sure 10 grains
checked the range held the annotator's number 12 times of 12 (four movies, three numbers), with four versions of the
model 46 of 48; half its width was then about 20-25% of the number, 13-17% with 15 checked. With nothing checked it
held 8 of 12 - a movie can be worse than any seen before - so no range is given below MIN_CHECKED."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

ERRORS = Path(__file__).parent / "models" / "errors_v12.json"
MIN_CHECKED = 10
SELF = 10.0          # this movie's own checked grains count as a source like one labelled movie once there are ~3 of 4
NEAR = 8             # an error comes from one of this many grains nearest in confidence
NEVER = 1e9          # the onset of a grain that does not germinate; -1: germinated before the movie
PX, RATE = 5.0, 0.1  # lengths and rates are compared as ratios, short ones damped by this much (px; px a bin)
NUMBERS = ("final", "rate", "t50")


def errors(hl, ml, hr, mr, ho, mo) -> dict[str, np.ndarray]:
    """A person's values against the model's (arrays over grains): length and growth ratios, onset differences in bins
    (nan where one of the two has none)."""
    hl, ml, hr, mr, ho, mo = (np.asarray(v, float) for v in (hl, ml, hr, mr, ho, mo))
    timed = (ho > 0) & (ho < NEVER) & (mo > 0) & (mo < NEVER)
    return {"final": (hl + PX) / (ml + PX), "rate": (hr + RATE) / (mr + RATE), "t50": np.where(timed, ho - mo, np.nan)}


def numbers(final, rate, onset) -> np.ndarray:
    """(median final length, median growth, T50) of the grains' values; nan where there is none."""
    final, rate, o = final[np.isfinite(final)], rate[np.isfinite(rate)], np.sort(onset[np.isfinite(onset)])
    t50 = float(o[math.ceil(0.5 * len(o)) - 1]) if len(o) else np.nan
    return np.array([np.median(final) if len(final) else np.nan, np.median(rate) if len(rate) else np.nan,
                     t50 if 0 < t50 < NEVER else np.nan])


def draws(shown: dict, conf, checked, sources: list[dict], own: dict | None = None, n: int = 600, seed: int = 0) -> np.ndarray:
    """(n, 3): the movie's numbers in ``n`` fillings-in. ``shown``: {"final", "rate", "t50"} arrays over the counted
    grains (onset in bins for "t50"); ``conf``: the model's confidence; ``checked``: bool. ``sources``: labelled movies
    ({"conf", "final", "rate", "t50"}: errors); ``own``: this movie's, with the errors of its checked grains."""
    rng = np.random.default_rng(seed)
    conf, checked = np.asarray(conf, float), np.asarray(checked, bool)
    base = [np.asarray(shown[q], float) for q in NUMBERS]
    free = np.flatnonzero(~checked)
    k = int(checked.sum())

    def near(D) -> list[np.ndarray] | None:
        out = []
        for q in NUMBERS:
            pool = np.flatnonzero(np.isfinite(np.asarray(D[q], float)))
            if len(pool) < 2:
                return None
            d = np.abs(np.asarray(D["conf"], float)[pool][None] - conf[free][:, None])
            d = d + 1e-6 * rng.random(d.shape)
            out.append(np.asarray(D[q], float)[pool[np.argsort(d, axis=1)[:, :min(NEAR, len(pool))]]])
        return out
    ways = [w for w in map(near, sources) if w is not None]
    mine = near(own) if own is not None and k >= 3 else None
    res = np.zeros((n, 3))
    at = np.arange(len(free))
    for i in range(n):
        W = mine if mine is not None and rng.random() < k / (k + SELF) else ways[rng.integers(len(ways))]
        v = [b.copy() for b in base]
        if len(free):
            f, r, o = (w[at, rng.integers(w.shape[1], size=len(free))] for w in W)
            v[0][free] = np.maximum((v[0][free] + PX) * f - PX, 0)
            v[1][free] = np.maximum((v[1][free] + RATE) * r - RATE, 0)
            t = v[2][free]
            v[2][free] = np.where((t > 0) & (t < NEVER), np.maximum(t + o, 0.5), t)
        res[i] = numbers(*v)
    return res


def sources(path: Path = ERRORS) -> list[dict]:
    return json.loads(path.read_text())["movies"]


def ranges(shown: dict, conf, checked, own: dict | None = None) -> dict[str, tuple[float, float]]:
    """{"final" | "rate" | "t50": (low, high)} of the movie's numbers, as differences from the number the grains' own
    values give; empty while fewer than MIN_CHECKED grains are checked, or when all are."""
    checked = np.asarray(checked, bool)
    if checked.sum() < MIN_CHECKED or checked.all():
        return {}
    D = draws(shown, conf, checked, sources(), own)
    plain = numbers(*(np.asarray(shown[q], float) for q in NUMBERS))
    out = {}
    for i, q in enumerate(NUMBERS):
        d = D[:, i][np.isfinite(D[:, i])]
        if np.isfinite(plain[i]) and len(d) >= 0.9 * len(D):
            lo, hi = np.percentile(d, [2.5, 97.5])
            out[q] = (float(min(lo - plain[i], 0.0)), float(max(hi - plain[i], 0.0)))
    return out
