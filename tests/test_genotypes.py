"""Genotypes in the Compare window: each genotype's movies together, and what differs between them."""
import csv
import json
import math

import numpy as np
import pytest

from tubetracker.app import genotypes as gt

from app_fixture import make_run


def movie(name, genotype, share, t50, rate, final, grains=40, seed=0, units=("min", "µm/min", "µm")):
    """A compared movie as ``exports.compare_row`` gives it, with ``grains`` grains: ``share`` of them germinate round
    ``t50``, growing at about ``rate`` to about ``final``."""
    rng = np.random.default_rng(seed)
    up = rng.random(grains) < share
    onset = np.where(up, t50 + rng.normal(0, 15, grains), np.inf)
    sample = {"iv": [(o - 5, o) if u else (400.0, math.inf) for o, u in zip(onset, up)],
              "rate": [float(rate * rng.lognormal(0, 0.25)) if u else math.nan for u in up],
              "final": [float(final * rng.lognormal(0, 0.25)) if u else math.nan for u in up]}
    v = gt.numbers(sample["iv"], sample["rate"], sample["final"])
    val = lambda x: None if math.isnan(x) else float(x)
    return {"name": name, "sample_id": name, "genotype": genotype, "grains": grains, "germinated": val(v[0]), "t50": val(v[1]),
            "median_rate": val(v[2]), "median_final": val(v[3]), "time_unit": units[0], "rate_unit": units[1],
            "length_unit": units[2], "sample": sample}


def test_a_movies_numbers_are_the_curves_and_the_medians():
    iv = [(-math.inf, 10.0), (20.0, 30.0), (40.0, 50.0), (300.0, math.inf)]
    v = gt.numbers(iv, [1.0, 3.0, 2.0, math.nan], [10.0, 30.0, 50.0, math.nan])
    assert v[0] == pytest.approx(0.75) and v[1] == 30.0 and v[2] == 2.0 and v[3] == 30.0
    none = gt.numbers([(300.0, math.inf)] * 3, [math.nan] * 3, [math.nan] * 3)
    assert none[0] == 0.0 and all(math.isnan(x) for x in none[1:])
    assert all(math.isnan(x) for x in gt.numbers([], [], []))


def test_grains_drawn_again_scatter_round_the_movies_numbers_and_less_with_more_grains():
    few, many = (movie("m", "wt", 0.9, 100.0, 2.0, 50.0, n, seed=1) for n in (30, 300))
    a, b = gt.resampled(few["sample"]), gt.resampled(many["sample"])
    assert a.shape == (gt.DRAWS, 4) and np.isfinite(a).all()
    for k, key in enumerate(("germinated", "t50", "median_rate", "median_final")):
        assert abs(np.median(b[:, k]) - many[key]) < 0.1 * abs(many[key])
        assert b[:, k].std() < a[:, k].std()
    assert np.array_equal(gt.resampled(few["sample"]), a)            # the same every time it is asked


def test_movies_go_together_by_genotype_however_it_is_typed_and_the_wild_type_is_the_reference():
    rows = [movie("a", "mutant", 0.4, 150, 1, 30), movie("b", "Wild  type", 0.8, 100, 2, 60, seed=1),
            movie("c", "wild type", 0.8, 100, 2, 60, seed=2), movie("d", "", 0.5, 100, 2, 60, seed=3)]
    groups = gt.groups(rows)
    assert [(n, len(m)) for n, m in groups] == [("mutant", 1), ("Wild type", 2)]
    assert gt.reference(["mutant", "Wild type"]) == 1 and gt.reference(["Col-0", "x"]) == 0
    assert gt.reference(["abc", "xyz"]) == 0 and gt.reference(["x", "WT-HZ"]) == 1 and gt.reference(["wtf1", "x"]) == 0
    t = gt.table(rows)
    wt = t[1]
    assert wt["movies"] == 2 and wt["grains"] == 80 and wt["names"] == ["b", "c"]
    assert wt["share"] == pytest.approx((rows[1]["germinated"] + rows[2]["germinated"]) / 2)
    assert wt["rate_range"] == (min(rows[1]["median_rate"], rows[2]["median_rate"]), max(rows[1]["median_rate"], rows[2]["median_rate"]))
    assert t[0]["share_range"] is None and t[0]["t50"] is None      # one movie; under half germinated: no T50


def test_one_movie_each_is_compared_by_its_grains_and_says_so():
    wt, mut = movie("wt1", "WT", 0.85, 100.0, 2.0, 60.0, 150, seed=1), movie("m1", "mutant", 0.65, 160.0, 1.2, 60.0, 150, seed=2)
    d, = gt.differences([mut, wt], gt.cached_draws)
    assert d["genotype"] == "mutant" and d["against"] == "WT" and d["movies"] == (1, 1)
    n = d["numbers"]
    assert all(rec["basis"] == "grains" for rec in n.values())
    assert n["share"]["value"] == pytest.approx(mut["germinated"] - wt["germinated"]) and n["share"]["high"] < 0
    assert n["t50"]["low"] > 0 and n["t50"]["low"] < n["t50"]["value"] < n["t50"]["high"]
    assert n["rate"]["ratio"] and 0.45 < n["rate"]["value"] < 0.75 and n["rate"]["high"] < 1
    assert 0.75 < n["final"]["low"] < n["final"]["value"] < n["final"]["high"] < 1.2   # the same length: a ratio near 1
    words = gt.difference_words(d)
    assert words.startswith("mutant against WT: germinated -") and "points (" in words and "growth -" in words and "% (" in words
    assert "T50 +" in words and " min (" in words
    assert "not how much dishes of one genotype differ" in gt.basis_words([d])
    assert "_draws" in wt and gt.cached_draws(wt) is wt["_draws"]


def test_three_movies_each_are_compared_as_replicates():
    rows = [movie(f"w{i}", "wt", 0.8, 100.0 + 5 * i, 2.0, 60.0, seed=i) for i in range(3)] + \
           [movie(f"m{i}", "mut", 0.65, 150.0 + 5 * i, 1.0, 60.0, seed=10 + i) for i in range(4)]
    d, = gt.differences(rows, lambda row: pytest.fail("no grains are drawn when the movies themselves are compared"))
    n = d["numbers"]
    assert d["movies"] == (4, 3) and all(rec["basis"] == "movies" for rec in n.values())
    a = np.array([r["t50"] for r in rows[:3]])
    b = np.array([r["t50"] for r in rows[3:]])
    from scipy import stats
    res = stats.ttest_ind(b, a, equal_var=False).confidence_interval(0.95)
    assert n["t50"]["value"] == pytest.approx(b.mean() - a.mean())
    assert (n["t50"]["low"], n["t50"]["high"]) == pytest.approx((res.low, res.high))
    assert n["rate"]["low"] < n["rate"]["value"] < n["rate"]["high"] < 1 and n["share"]["high"] < 0
    assert "each movie counted once" in gt.basis_words([d]) and "drawn again" not in gt.basis_words([d])


def test_what_cannot_be_compared_is_left_out():
    wt = movie("w", "wt", 0.8, 100.0, 2.0, 60.0)
    px = movie("m", "mut", 0.8, 100.0, 2.0, 60.0, seed=1, units=("min", "px/min", "px"))
    n = gt.differences([wt, px], gt.cached_draws)[0]["numbers"]
    assert set(n) == {"share", "t50"}                                # lengths in other units
    slow = movie("s", "mut", 0.3, 100.0, 2.0, 60.0, seed=2)
    n = gt.differences([wt, slow], gt.cached_draws)[0]["numbers"]
    assert "t50" not in n and "share" in n and "rate" in n           # under half germinated: no T50
    assert gt.differences([wt], gt.cached_draws) == [] and gt.differences([wt, movie("x", "", 0.5, 1, 1, 1)], gt.cached_draws) == []
    two = [movie(f"w{i}", "wt", 0.8, 100.0, 2.0, 60.0, seed=i) for i in range(3)] + [movie("m", "mut", 0.5, 150.0, 1.0, 60.0, seed=9)]
    n = gt.differences(two, gt.cached_draws)[0]["numbers"]
    assert all(rec["basis"] == "grains" and rec["low"] is not None for rec in n.values())   # one side has too few movies


def test_a_compared_movie_carries_its_grains_and_the_export_writes_the_genotypes(tmp_path):
    from tubetracker.app.exports import compare_rows, export_summary
    from tubetracker.app.runfolder import RunFolder
    folders = []
    for name, genotype in (("a", "wt"), ("b", "wt"), ("c", "mut")):
        run = make_run(tmp_path / name, {"duration_s": 24000.0, "um_per_px": 0.5, "genotype": genotype, "sample_id": name})
        folders.append(RunFolder(run))
    rows = compare_rows(folders)
    r = rows[0]
    v = gt.numbers(r["sample"]["iv"], r["sample"]["rate"], r["sample"]["final"])
    assert v[0] == pytest.approx(r["germinated"]) and v[1] == pytest.approx(r["t50"])
    assert v[2] == pytest.approx(r["median_rate"]) and v[3] == pytest.approx(r["median_final"])
    json.dumps({k: x for k, x in r.items() if k != "_draws"}, allow_nan=True)
    out = export_summary(folders, tmp_path / "summary", rows)
    names = [f.rsplit("/", 1)[-1] for f in out["files"]]
    assert names == ["summary.csv", "summary.png", "genotypes.csv", "genotype_differences.csv"]
    table = list(csv.DictReader(open(tmp_path / "summary" / "genotypes.csv")))
    assert [(t["genotype"], t["movies"]) for t in table] == [("wt", "2"), ("mut", "1")] and table[0]["movie_names"] == "a; b"
    assert float(table[0]["germinated_share"]) == pytest.approx(r["germinated"], abs=1e-3) and table[0]["growth_unit"] == "µm/min"
    diffs = list(csv.DictReader(open(tmp_path / "summary" / "genotype_differences.csv")))
    assert {d["number"] for d in diffs} == {"germinated", "T50", "growth", "final length"}
    assert all(d["genotype"] == "mut" and d["against"] == "wt" and d["interval_from"] == "grains" for d in diffs)
    same = next(d for d in diffs if d["number"] == "growth")          # the same movie three times: no difference
    assert float(same["difference"]) == pytest.approx(1.0) and same["kind"] == "ratio"
    export_summary(folders[:1], tmp_path / "summary")
    assert not (tmp_path / "summary" / "genotypes.csv").exists()      # one movie: nothing by genotype, and no stale table
