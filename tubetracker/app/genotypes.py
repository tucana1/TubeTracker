"""Genotypes compared (the Compare window): each genotype's movies taken together, and how the others differ from one.

A movie - one dish - is the unit: a genotype's number is the mean of its movies' numbers (the share germinated, T50,
the median growth, the median final length), each movie counting once however many grains it has. How sure a
difference is depends on what there is to go by:

* three or more movies of each genotype: the movies' numbers are compared as replicates (Welch's interval; for growth
  and length on the ratio);
* fewer: only the grains can be drawn again. Every movie's counted grains are resampled with replacement and its
  numbers computed anew, many times; the interval is the middle 95% of the differences. That says how well these
  movies are known from their grains. It does not say how much two dishes of one genotype differ, which only more
  movies show - and the words under the table say so.

Neither interval covers readings that are wrong: that is each movie's own range (``sparsetrack.error_bars``), given
once ten of its grains are checked.

The share germinated differs in percentage points, T50 in the movies' time unit, growth and final length in percent.
A number is left out where the movies do not share its unit, or where a movie has none (T50 where fewer than half
germinated)."""
from __future__ import annotations

import math
import re

import numpy as np

from sparsetrack import report

QUANTITIES = ("share", "t50", "rate", "final")
ROW_KEY = {"share": "germinated", "t50": "t50", "rate": "median_rate", "final": "median_final"}
UNIT_KEY = {"share": None, "t50": "time_unit", "rate": "rate_unit", "final": "length_unit"}
RATIO = ("rate", "final")       # compared as ratios; the others as differences
WORDS = {"share": "germinated", "t50": "T50", "rate": "growth", "final": "final length"}
DRAWS = 400
ENOUGH_MOVIES = 3               # of each genotype, for the movies themselves to be compared
MOSTLY = 0.9                    # of the draws must have the number (a T50, tubes) for an interval from them
REFERENCE = re.compile(r"^(wt|wild[\s_-]?type|col[\s_-]?0|ler|control|ctrl|ref(erence)?)\b")


def curve_numbers(masses: list[tuple[float, float, float]]) -> tuple[float | None, float | None]:
    """(T50, share germinated by the end) of a germination curve as ``report.turnbull`` gives it: the time by which
    half had surely germinated (None if fewer did), and the mass at finite times (None without grains)."""
    cum, t50 = 0.0, None
    for q, p, m in masses:
        cum += m
        if cum >= 0.5 - 1e-9 and math.isfinite(p):
            t50 = float(p)
            break
    share = float(sum(m for q, p, m in masses if math.isfinite(p))) if masses else None
    return t50, share


def numbers(iv, rate, final, tol: float = 1e-9, max_iter: int = 5000) -> np.ndarray:
    """(share germinated, T50, median growth, median final length) of grains with onset intervals ``iv`` and tubes'
    ``rate`` and ``final`` (nan: no tube); nan where there is none."""
    t50, share = curve_numbers(report.turnbull(list(iv), tol, max_iter) if len(iv) else [])
    rate, final = (np.asarray(v, float) for v in (rate, final))
    rate, final = rate[np.isfinite(rate)], final[np.isfinite(final)]
    nan = math.nan
    return np.array([nan if share is None else share, nan if t50 is None else t50,
                     float(np.median(rate)) if len(rate) else nan, float(np.median(final)) if len(final) else nan])


def resampled(sample: dict, n: int = DRAWS, seed: int = 0) -> np.ndarray:
    """(n, 4): a movie's numbers with its counted grains drawn again with replacement, ``n`` times. ``sample``:
    {"iv": [(low, high)], "rate": [...], "final": [...]} over those grains (``exports.compare_row``)."""
    iv, rate, final = sample["iv"], np.asarray(sample["rate"], float), np.asarray(sample["final"], float)
    k = len(iv)
    out = np.full((n, len(QUANTITIES)), math.nan)
    if not k:
        return out
    rng = np.random.default_rng(seed)
    for i in range(n):
        idx = rng.integers(0, k, k)
        out[i] = numbers([iv[j] for j in idx], rate[idx], final[idx], 1e-6, 500)
    return out


def cached_draws(row: dict) -> np.ndarray:
    """A compared movie's resampled numbers, drawn once and kept with its row."""
    if "_draws" not in row:
        row["_draws"] = resampled(row["sample"])
    return row["_draws"]


def name_key(genotype: str | None) -> str:
    return " ".join(str(genotype or "").split()).casefold()


def groups(rows: list[dict]) -> list[tuple[str, list[dict]]]:
    """The movies by genotype (as first written; case and spacing do not matter), in the order they come. Movies
    without a genotype are left out."""
    out: dict[str, tuple[str, list[dict]]] = {}
    for r in rows:
        k = name_key(r.get("genotype"))
        if k:
            out.setdefault(k, (" ".join(str(r["genotype"]).split()), []))[1].append(r)
    return list(out.values())


def reference(names: list[str]) -> int:
    """Which genotype the others are set against: the one named like a wild type or control, else the first."""
    return next((i for i, n in enumerate(names) if REFERENCE.match(name_key(n))), 0)


def _values(members: list[dict], q: str) -> np.ndarray | None:
    """The movies' numbers for ``q``; None where they are in different units, or (T50) a movie has none."""
    unit = UNIT_KEY[q]
    if unit and len({m[unit] for m in members}) > 1:
        return None
    v = np.array([math.nan if m.get(ROW_KEY[q]) is None else float(m[ROW_KEY[q]]) for m in members], float)
    if q == "t50" and not np.isfinite(v).all():
        return None
    v = v[np.isfinite(v)]
    return v if len(v) else None


def table(rows: list[dict]) -> list[dict]:
    """One record per genotype: its movies and counted grains, and per number the mean of its movies' numbers with
    the least and the most among them (None where there is none to give), in the movies' units."""
    out = []
    for name, members in groups(rows):
        rec = {"genotype": name, "movies": len(members), "grains": int(sum(m["grains"] for m in members)),
               "names": [m.get("sample_id") or m["name"] for m in members],
               "units": {q: members[0][UNIT_KEY[q]] if UNIT_KEY[q] else "" for q in QUANTITIES}}
        for q in QUANTITIES:
            v = _values(members, q)
            rec[q] = None if v is None else float(v.mean())
            rec[q + "_range"] = None if v is None or len(v) < 2 else (float(v.min()), float(v.max()))
        out.append(rec)
    return out


def _welch(a: np.ndarray, b: np.ndarray, ratio: bool) -> tuple[float, float]:
    """The 95% interval of mean(b) - mean(a), or of mean(b) / mean(a), from the movies' numbers as replicates."""
    from scipy.special import stdtrit
    ma, mb = a.mean(), b.mean()
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    if ratio:   # on the log of the ratio of the means (delta method)
        va, vb = va / ma ** 2, vb / mb ** 2
    se = math.sqrt(va + vb)
    if se == 0:
        d = mb / ma if ratio else mb - ma
        return d, d
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    half = float(stdtrit(df, 0.975)) * se
    if ratio:
        return (mb / ma) * math.exp(-half), (mb / ma) * math.exp(half)
    return mb - ma - half, mb - ma + half


def difference(ref: list[dict], other: list[dict], draws) -> dict:
    """How the genotype of movies ``other`` differs from that of ``ref``, per number: {"value", "low", "high",
    "basis"} - the difference (share: a fraction; T50: time units) or the ratio (growth, final length), with its 95%
    interval (None where none can be given), from the "movies" as replicates or the "grains" drawn again.
    ``draws(row)``: that movie's ``resampled`` numbers (kept by the caller, so each movie is resampled once)."""
    out = {}
    by_movies = len(ref) >= ENOUGH_MOVIES and len(other) >= ENOUGH_MOVIES
    for k, q in enumerate(QUANTITIES):
        unit = UNIT_KEY[q]
        a, b = _values(ref, q), _values(other, q)
        if a is None or b is None or (unit and ref[0][unit] != other[0][unit]):
            continue
        ratio = q in RATIO
        if ratio and not (a.mean() > 0 and b.mean() > 0):
            continue
        rec = {"value": float(b.mean() / a.mean() if ratio else b.mean() - a.mean()), "low": None, "high": None,
               "basis": "movies" if by_movies else "grains", "ratio": ratio, "unit": ref[0][unit] if unit else ""}
        if by_movies and len(a) >= ENOUGH_MOVIES and len(b) >= ENOUGH_MOVIES:
            rec["low"], rec["high"] = (float(v) for v in _welch(a, b, ratio))
        elif not by_movies:
            with np.errstate(invalid="ignore"):   # a genotype's number per draw: the mean of its movies' (all must have it)
                da = np.mean([draws(m)[:, k] for m in ref], axis=0)
                db = np.mean([draws(m)[:, k] for m in other], axis=0)
                d = db / da if ratio else db - da
            d = d[np.isfinite(d)]
            if len(d) >= MOSTLY * DRAWS:
                rec["low"], rec["high"] = (float(v) for v in np.percentile(d, [2.5, 97.5]))
        out[q] = rec
    return out


def differences(rows: list[dict], draws) -> list[dict]:
    """Every other genotype against the reference one: [{"genotype", "against", "movies": (n, n of the reference),
    "numbers": {...}}]. Empty with fewer than two genotypes."""
    gs = groups(rows)
    if len(gs) < 2:
        return []
    r = reference([name for name, _ in gs])
    ref_name, ref = gs[r]
    return [{"genotype": name, "against": ref_name, "movies": (len(members), len(ref)),
             "numbers": difference(ref, members, draws)} for i, (name, members) in enumerate(gs) if i != r]


def _signed(v: float, fmt: str) -> str:
    text = fmt.format(abs(v))
    return ("-" if v < 0 and float(text) != 0 else "+") + text


def number_words(q: str, rec: dict) -> str:
    """``germinated -37 points (-52 to -21)``, ``growth -33% (-48% to -15%)``."""
    if rec["ratio"]:
        show = lambda v: _signed(100 * (v - 1), "{:.0f}") + "%"
    elif q == "share":
        show = lambda v: _signed(100 * v, "{:.0f}")
    else:
        show = lambda v: _signed(v, "{:.0f}")
    unit = " points" if q == "share" else f" {rec['unit']}" if not rec["ratio"] and rec["unit"] else ""
    text = f"{WORDS[q]} {show(rec['value'])}{unit}"
    if rec["low"] is not None:
        text += f" ({show(rec['low'])} to {show(rec['high'])})"
    return text


def difference_words(d: dict) -> str:
    """One line for a genotype against the reference."""
    parts = [number_words(q, d["numbers"][q]) for q in QUANTITIES if q in d["numbers"]]
    return f"{d['genotype']} against {d['against']}: " + ("; ".join(parts) if parts else "nothing to compare (units differ)")


def basis_words(ds: list[dict]) -> str:
    """What the intervals are from, and what they leave out."""
    if not ds:
        return ""
    bases = {rec["basis"] for d in ds for rec in d["numbers"].values()}
    out = []
    if "movies" in bases:
        out.append("In brackets: 95% intervals from the movies of each genotype, each movie counted once.")
    if "grains" in bases:
        out.append(f"In brackets: 95% intervals from the grains of these movies drawn again. They say how well these "
                   f"movies are known, not how much dishes of one genotype differ: that takes {ENOUGH_MOVIES} or more "
                   f"movies of each.")
    if bases:
        out.append("Readings nobody checked can be off as well: each movie's own range, once 10 of its grains are checked.")
    return " ".join(out)
