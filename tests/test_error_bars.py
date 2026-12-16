import json

import numpy as np

from sparsetrack import error_bars as eb


def movie(n=40, seed=0):
    rng = np.random.default_rng(seed)
    final = rng.uniform(40, 200, n)
    return {"final": final, "rate": final / 100, "t50": np.round(rng.uniform(10, 60, n))}, rng.uniform(0.1, 0.9, n)


def test_no_range_before_ten_checks_or_after_all():
    shown, conf = movie()
    for k in (0, 9, 40):
        assert eb.ranges(shown, conf, np.arange(40) < k) == {}
    r = eb.ranges(shown, conf, np.arange(40) < 10)
    assert set(r) == {"final", "rate", "t50"} and all(lo <= 0 <= hi and hi > lo for lo, hi in r.values())


def test_range_closes_in_as_grains_are_checked_right():
    shown, conf = movie()
    order = np.argsort(conf)
    width = []
    for k in (10, 25, 38):
        checked = np.zeros(40, bool)
        checked[order[:k]] = True
        own = {"conf": conf, **{q: np.where(checked, v, np.nan) for q, v in eb.errors(
            shown["final"], shown["final"], shown["rate"], shown["rate"], shown["t50"], shown["t50"]).items()}}
        lo, hi = eb.ranges(shown, conf, checked, own)["final"]
        width.append(hi - lo)
    assert width[0] > width[1] > width[2]


def test_a_model_that_reads_short_here_is_believed_once_it_is_seen():
    shown, conf = movie()
    checked = np.arange(40) < 20
    model = {q: v.copy() for q, v in shown.items()}
    truth = shown["final"] * 1.5                       # the checked grains turned out half as long again
    half = np.where(checked, truth, shown["final"])
    own = {"conf": conf, **{q: np.where(checked, v, np.nan) for q, v in eb.errors(
        half, model["final"], shown["rate"], shown["rate"], shown["t50"], shown["t50"]).items()}}
    lo, hi = eb.ranges({**shown, "final": half}, conf, checked, own)["final"]
    assert np.median(truth) - np.median(half) <= hi and hi > 3 * -lo


def test_the_shipped_errors():
    doc = json.loads(eb.ERRORS.read_text())
    assert len(doc["movies"]) == 4
    for m in doc["movies"]:
        assert set(m) == {"conf", "final", "rate", "t50"} and len({len(v) for v in m.values()}) == 1
