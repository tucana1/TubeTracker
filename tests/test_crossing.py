"""The crossing tracer and the story through all answers (sparsetrack/crossing.py)."""
import math

import cv2
import numpy as np

from sparsetrack import crossing as X


def tube_map(lines, size=240):
    m = np.zeros((size, size), np.uint8)
    for line in lines:
        cv2.polylines(m, [np.round(np.asarray(line, float)).astype(np.int32)], False, 250, 5)
    return m


def test_a_tube_is_traced_straight_through_a_crossing():
    full = tube_map([[(40, 120), (200, 120)], [(120, 30), (120, 210)]])
    M = X.Map(full, (40, 120))
    p = X.trace(M, (42.0, 120.5), 0.0)
    assert abs(p[-1][0] - 201) <= 5 and abs(p[-1][1] - 120.5) <= 2


def test_a_tube_passing_under_a_grain_is_carried_on():
    full = tube_map([[(40, 120), (100, 120)], [(128, 120), (200, 120)]])
    over = np.zeros_like(full, bool)
    over[106:135, 100:129] = True
    M = X.Map(full, (40, 120))
    assert X.trace(M, (42.0, 120.5), 0.0)[-1][0] < 110                       # a gap of 28 px: not bridged by itself
    assert X.trace(M, (42.0, 120.5), 0.0, over[: M.P.shape[0], : M.P.shape[1]])[-1][0] > 190


def test_starts_are_where_the_map_leaves_the_rim():
    full = tube_map([[(120, 120), (200, 120)], [(120, 120), (120, 30)]])
    got = sorted(round(math.degrees(a)) % 360 for _, a in X.starts(X.Map(full, (120, 120)), (120.5, 120.5), 12.0))
    assert min(abs(g) for g in got) <= 6 and min(abs(g - 270) for g in got) <= 6
    assert all(min(abs(g), abs(g - 270), abs(g - 360)) <= 20 for g in got)


def cand(src, L, tip=1.0, on=1.0):
    return {"src": src, "L": float(L), "end": np.array([float(L), 0.0]), "tip": tip, "on": on, "line": np.array([[0.0, 0], [L, 0]])}


def test_a_stuck_follower_is_left_for_a_tracer_that_grows_on():
    t = np.arange(0, 90, 3)
    real = 20 + 2.0 * t
    cands = [[cand("follower", min(r, 80), tip=1.0 if r <= 80 else 0.0), cand("tracer", r)] for r in real]
    story = X.choose(t, cands)
    assert abs(story[-1][1]["L"] - real[-1]) < 1


def test_a_tracer_that_runs_on_into_another_tube_is_not_believed():
    t = np.arange(0, 60, 3)
    cands = [[cand("follower", 30 + t_), cand("tracer", 30 + t_ + (150 if t_ > 30 else 0), tip=0.1 if t_ > 30 else 1.0)] for t_ in t]
    story = X.choose(t, cands)
    assert abs(story[-1][1]["L"] - (30 + t[-1])) < 1


def test_a_story_needs_a_beginning():
    assert X.choose(np.array([0, 3]), [[cand("tracer", 200)], [cand("tracer", 203)]]) == []


def test_a_healthy_follower_is_left_alone():
    t = np.arange(0, 60, 3)
    well = [[cand("follower", 40, tip=0.8), cand("tracer", 160)] for _ in t]
    lost = [[cand("follower", 40, tip=0.0), cand("tracer", 160)] for _ in t]
    off = [[cand("follower", 40, tip=0.8, on=0.2)] for _ in t]
    assert not X.in_trouble(t, well, 70).any()
    assert X.in_trouble(t, lost, 70).all() and X.in_trouble(t, off, 70).all()
    assert X.in_trouble(t, [[cand("reader", 20)] for _ in t], 70).all()          # none at all: nothing to leave alone


def test_a_tube_that_was_out_unread_moves_the_onset_back():
    t = np.arange(8, 100)
    px = np.zeros(100)
    px[80:] = 5.0                                                # read at last, far too short
    cands = [[cand("tracer", 10 + (t_ - 20))] if t_ >= 20 else [] for t_ in t]
    got = X.merge(px, t, cands)
    assert got["onset"] == 20 and abs(got["px"][60] - 50) < 1 and not got["px"][:20].any()


def test_something_seen_long_before_and_lost_is_not_the_tube():
    t = np.arange(8, 100)
    px = np.zeros(100)
    px[80:] = 10.0 + np.arange(20)
    cands = [[cand("tracer", 14)] if t_ < 30 else [cand("tracer", 10 + t_ - 80)] if t_ >= 78 else [] for t_ in t]
    got = X.merge(px, t, cands)
    assert got is None or got["onset"] is None or got["onset"] >= 78


def test_a_grain_never_read_germinated_if_a_tube_is_seen_to_the_end():
    t = np.arange(8, 100)
    assert X.merge(np.zeros(100), t, [[] for _ in t]) is None
    assert X.merge(np.zeros(100), t, [[cand("tracer", 12)] if 30 <= t_ < 60 else [] for t_ in t]) is None       # passed by
    got = X.merge(np.zeros(100), t, [[cand("tracer", 10 + t_ - 50)] if t_ >= 50 else [] for t_ in t])
    assert got["onset"] == 50 and got["px"][-1] > 50
