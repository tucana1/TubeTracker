"""More than one tube from a grain (prototypes/multi_tube): the multi-start flood and its "own tube" tests on small
arrival maps, the detector end to end on a tiny map movie, and the synthetic generator's second tubes (off by default:
every preset renders the scene it rendered before)."""

import json
import math

import numpy as np
import pytest

from prototypes.multi_tube.detect import Settings, branches, detect_grain, judge, multi_flood
from sparsetrack import stack
from sparsetrack.grains import annotate_layout
from sparsetrack.learned import P_SCALE, flood
from sparsetrack.render import Renderer

SIZE, C, GR, NEVER = 141, 70.0, 10.0, 120


def _polar():
    yy, xx = np.mgrid[0:SIZE, 0:SIZE].astype(np.float32)
    return np.hypot(xx - C, yy - C), np.arctan2(yy - C, xx - C)


def _stub(arr, rg, ang, deg, r0, r1, t0, per_px=1.0, half_px=2.0):
    """A radial bar at ``deg``, ``half_px`` either side of its axis, from ``r0`` to ``r1`` px beyond the rim, arriving
    outwards from bin ``t0`` at ``per_px`` bins per px (0: all of it at once)."""
    a = np.deg2rad(deg)
    yy, xx = np.mgrid[0:SIZE, 0:SIZE].astype(np.float32)
    along = (xx - C) * np.cos(a) + (yy - C) * np.sin(a)
    across = -(xx - C) * np.sin(a) + (yy - C) * np.cos(a)
    sel = (np.abs(across) <= half_px) & (along >= GR + r0) & (along <= GR + r1)
    arr[sel] = np.minimum(arr[sel], t0 + np.floor((along[sel] - GR - r0) * per_px).astype(int))
    return arr


def _line(arr, p0, p1, t0, per_px=1.0, half_px=2.0, skip=()):
    """A straight bar from ``p0`` to ``p1`` (x, y), arriving from p0 on from bin ``t0``; ``skip``: (from, to) px along
    it left out (a gap in the map)."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    u = (p1 - p0) / np.hypot(*(p1 - p0))
    yy, xx = np.mgrid[0:SIZE, 0:SIZE].astype(np.float32)
    along = (xx - p0[0]) * u[0] + (yy - p0[1]) * u[1]
    across = -(xx - p0[0]) * u[1] + (yy - p0[1]) * u[0]
    sel = (np.abs(across) <= half_px) & (along >= 0) & (along <= np.hypot(*(p1 - p0)))
    for a, b in ([skip] if skip and not isinstance(skip[0], tuple) else skip):
        sel &= ~((along >= a) & (along <= b))
    arr[sel] = np.minimum(arr[sel], t0 + np.floor(along[sel] * per_px).astype(int))
    return arr


def _own(arr, st=None, blocked=None, near_other=None):
    rg, ang = _polar()
    st = st or Settings()
    fl = multi_flood(arr, rg, ang, np.zeros(arr.shape, bool) if blocked is None else blocked, GR, st, n=NEVER)
    recs = judge(fl, rg, GR, st, C, near_other)
    return [r for r in recs if r["own"]], recs, fl


def test_one_tube_is_read_as_the_flood_reads_it():
    rg, ang = _polar()
    arr = np.full((SIZE, SIZE), NEVER)
    _stub(arr, rg, ang, 30.0, 3.0, 45.0, 10)
    own, recs, fl = _own(arr)
    ref = flood(arr, rg, ang, np.zeros(arr.shape, bool), GR)
    assert len(own) == 1 and len(recs) == 1
    assert own[0]["emerge"] == ref["emerge"] == 10
    assert np.allclose(own[0]["length"], ref["length"][:NEVER])
    assert np.array_equal(fl["owner"] == own[0]["k"], ref["tube"])
    assert abs(own[0]["exit_deg"] - 30.0) < 8 and own[0]["order"] > 0.9 and own[0]["grow_bins"] >= 8


def test_two_stubs_at_different_places_of_the_rim_are_two_own_tubes():
    rg, ang = _polar()
    arr = np.full((SIZE, SIZE), NEVER)
    _stub(arr, rg, ang, 20.0, 3.0, 50.0, 8)             # 1 px a bin from bin 8
    _stub(arr, rg, ang, 200.0, 3.0, 30.0, 40, per_px=2.0)  # the second: from bin 40, 0.5 px a bin
    own, _, _ = _own(arr)
    assert [r["emerge"] for r in own] == [8, 40]
    assert abs(own[0]["exit_deg"] - 20.0) < 8 and abs(own[1]["exit_deg"] - 200.0) < 8
    assert abs(own[0]["length"][-1] - 50.0) < 2.5 and abs(own[1]["length"][-1] - 30.0) < 2.5
    assert own[1]["length"][39] == 0.0 and 8.0 < own[1]["length"][60] < 16.0   # its own curve: ~10 px 20 bins on
    assert own[0]["length"][39] > 30.0                                          # the first is not disturbed


def test_material_beside_the_first_tubes_base_is_not_a_second_tube():
    rg, ang = _polar()
    arr = np.full((SIZE, SIZE), NEVER)
    _stub(arr, rg, ang, 0.0, 3.0, 50.0, 8)
    _stub(arr, rg, ang, 22.0, 3.0, 40.0, 50)             # leaves the rim 4 px beside the first tube's base, later
    own, recs, fl = _own(arr)
    assert len(own) == 1 and own[0]["emerge"] == 8
    assert any(r["why"].startswith("joined_to_tube") for r in fl["rejected"])


def test_a_foreign_tube_reaching_the_rim_is_not_the_grains():
    rg, ang = _polar()
    arr = np.full((SIZE, SIZE), NEVER)
    _line(arr, (C + 55, C), (C + GR + 3, C), 5)           # grows towards the grain: far end first
    own, recs, fl = _own(arr)
    assert not own and not recs
    assert {r["why"] for r in fl["rejected"]} == {"older_material"}


def test_a_foreign_tube_passing_the_rim_is_refused_through_a_gap_in_its_map():
    """A tube passing 5 px from the rim, its map broken for 4 px just before it comes abreast of the grain: what
    arrives beside the rim is cut off from the older part, and goes on growing away in order. Joined across the gap
    (``join_px``) it is the leading end of older material; without that it reads as a tube of the grain."""
    arr = np.full((SIZE, SIZE), NEVER)
    _line(arr, (C - 60, C + GR + 5), (C + 60, C + GR + 5), 5, per_px=0.5, skip=(47.0, 51.0))
    own, _, fl = _own(arr)
    assert not own and "older_material" in {r["why"] for r in fl["rejected"]}
    naive, _, _ = _own(arr, Settings(join_px=0))
    assert len(naive) == 1                                 # the gap fools the plain rule


def test_a_tube_passing_under_the_grain_is_not_a_second_tube():
    """A foreign tube reaches the grain on the left and comes out on the right: there it is a stub at the rim that
    elongates outward, joined to nothing (the grain's disc hides the join). Its end at the rim on the far side gives
    it away; the same stub without that tube is a second tube of the grain."""
    rg, ang = _polar()
    arr = np.full((SIZE, SIZE), NEVER)
    _stub(arr, rg, ang, 90.0, 3.0, 45.0, 5)                # the grain's own tube, downward
    _stub(arr, rg, ang, 0.0, 3.0, 40.0, 75)                # a stub on the right from bin 75
    assert len(_own(arr)[0]) == 2
    _line(arr, (C - 60, C), (C - GR - 3, C), 20)           # a tube from the left, at the rim from bin 67
    own, _, fl = _own(arr)
    assert len(own) == 1 and abs(own[0]["exit_deg"] - 90.0) < 12
    assert "through_grain" in {r["why"] for r in fl["rejected"]}
    assert len(_own(arr, Settings(through_deg=0.0))[0]) == 2


def test_a_tube_passing_under_is_seen_where_it_arrives_beside_the_grains_own_tube():
    """As on movie 2 (g074, g023): the foreign tube reaches the rim right beside the base of the grain's own tube,
    where unclaimed material is otherwise taken for that tube's sway."""
    rg, ang = _polar()
    arr = np.full((SIZE, SIZE), NEVER)
    _stub(arr, rg, ang, 180.0, 3.0, 45.0, 5)               # the grain's own tube, to the left
    far = (C + 60 * np.cos(np.deg2rad(215.0)), C + 60 * np.sin(np.deg2rad(215.0)))
    rim = (C + (GR + 3) * np.cos(np.deg2rad(200.0)), C + (GR + 3) * np.sin(np.deg2rad(200.0)))
    _line(arr, far, rim, 30)                               # a foreign tube: at the rim, 3 px from that base, by bin 77
    _stub(arr, rg, ang, 20.0, 3.0, 35.0, 82)               # ...and out on the far side
    own, _, fl = _own(arr)
    assert len(own) == 1 and abs(own[0]["exit_deg"] - 180.0) < 12
    assert {r["why"].split(":")[0] for r in fl["rejected"]} == {"joined_to_tube", "through_grain"}


def test_the_first_tubes_own_sway_does_not_hide_a_second_tube_opposite():
    rg, ang = _polar()
    arr = np.full((SIZE, SIZE), NEVER)
    _stub(arr, rg, ang, 180.0, 3.0, 45.0, 5)               # the first tube, to the left
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    beside = (np.abs(yy - (C + 5)) <= 1) & (xx <= C - GR - 3) & (xx >= C - GR - 25)
    arr[beside & (arr == NEVER)] = 60                      # it sways: material beside its old part, never claimed
    _stub(arr, rg, ang, 0.0, 3.0, 40.0, 70)                # a second tube opposite
    own, _, fl = _own(arr)
    assert len(own) == 2 and not (fl["owner"][beside & (arr == 60)] > 0).any()
    assert len(_own(arr, Settings(sway_px=0))[0]) == 1     # taken for a foreign tube's end, the second is refused


def test_nothing_starts_in_the_last_bins():
    rg, ang = _polar()
    arr = np.full((SIZE, SIZE), NEVER)
    _stub(arr, rg, ang, 45.0, 3.0, 30.0, NEVER - 6, per_px=0.2)   # what arrives now may not stay
    own, recs, fl = _own(arr)
    assert not recs and {r["why"] for r in fl["rejected"]} == {"late"}


def test_a_line_that_is_there_at_once_is_not_a_tube_growing():
    rg, ang = _polar()
    arr = np.full((SIZE, SIZE), NEVER)
    _stub(arr, rg, ang, 90.0, 3.0, 40.0, 20, per_px=0.0)  # a grain turned, or something settled there
    own, recs, _ = _own(arr)
    assert not own and recs[0]["fails"] == ["at_once", "not_in_order"]


def test_a_mark_creeping_round_the_rim_is_not_a_tube():
    rg, ang = _polar()
    arr = np.full((SIZE, SIZE), NEVER)
    deg = np.rad2deg(ang) % 360.0
    sel = (rg >= GR + 3) & (rg <= GR + 6) & (deg <= 150.0)
    arr[sel] = 60 + (deg[sel] // 3).astype(int)           # 3 degrees round the rim a bin, still creeping at the end
    own, recs, _ = _own(arr)
    assert not own and len(recs) == 1 and "along_rim" in recs[0]["fails"] and recs[0]["final_px"] > 15
    arr[sel] -= 50                                         # the same mark, stopped 60 bins before the end:
    assert _own(arr)[1] == []                              # forgotten, as the flood forgets rim noise


def test_rim_noise_is_forgotten_and_does_not_hold_up_a_tube_elsewhere():
    rg, ang = _polar()
    arr = np.full((SIZE, SIZE), NEVER)
    _stub(arr, rg, ang, 120.0, 3.0, 5.5, 4, per_px=0.0)   # a mark at the rim that never grows
    _stub(arr, rg, ang, 300.0, 3.0, 40.0, 12)             # a tube from bin 12, while the mark is still held
    own, recs, fl = _own(arr)
    assert len(own) == 1 and own[0]["emerge"] == 12       # learned.flood waits 40 bins on the mark: it never starts
    assert flood(arr, rg, ang, np.zeros(arr.shape, bool), GR)["emerge"] is None
    assert [t["alive"] for t in fl["tubes"]] == [False, True] and len(recs) == 1


def test_two_exits_closer_than_the_separation_count_once():
    rg, ang = _polar()
    arr = np.full((SIZE, SIZE), NEVER)
    _stub(arr, rg, ang, 0.0, 3.0, 40.0, 8, half_px=1.0)
    _stub(arr, rg, ang, 33.0, 3.0, 40.0, 30, half_px=1.0)
    st = Settings(join_px=0)                               # thin bars 7 px apart at the rim: not joined
    own, recs, _ = _own(arr, st)
    assert len(own) == 1 and recs[1]["fails"] == ["same_exit_as:1"]
    assert len(_own(arr, Settings(join_px=0, sep_deg=20.0))[0]) == 2


def test_a_tube_that_forks_is_one_tube():
    """One exit, two tips (a branch): both arms grow from the tube's recent pixels, so they are the same tube; a second
    exit is what makes a second tube."""
    rg, ang = _polar()
    arr = np.full((SIZE, SIZE), NEVER)
    _stub(arr, rg, ang, 0.0, 3.0, 18.0, 8)
    fork = (C + GR + 18.0, C)
    for turn in (-40.0, 40.0):
        a = np.deg2rad(turn)
        _line(arr, fork, (fork[0] + 30 * np.cos(a), fork[1] + 30 * np.sin(a)), 23)
    own, recs, fl = _own(arr)
    assert len(own) == 1 and len(recs) == 1
    arms = (fl["owner"] == own[0]["k"]) & (rg > GR + 35)
    assert arms[: int(C)].any() and arms[int(C) + 1:].any()   # both arms are its own
    found = branches(fl, own[0]["k"], own[0]["line"])
    assert len(found) == 1                                     # ...and the arm off the main route is reported
    assert 10.0 < found[0]["at_px"] < 30.0 and found[0]["length_px"] > 20.0 and found[0]["from_bin"] >= 23
    straight = np.full((SIZE, SIZE), NEVER)
    _stub(straight, rg, ang, 0.0, 3.0, 50.0, 8)
    own, _, fl = _own(straight)
    assert branches(fl, own[0]["k"], own[0]["line"]) == []     # a plain tube has none


def test_a_start_in_another_grains_start_band_is_not_counted():
    rg, ang = _polar()
    yy, xx = np.mgrid[0:SIZE, 0:SIZE].astype(np.float32)
    ox = C + 2 * GR + 8.0                                  # a neighbour 8 px rim to rim, to the right
    near_other = (np.hypot(xx - ox, yy - C) - GR).astype(np.float32)
    blocked = np.hypot(xx - ox, yy - C) < GR + 2.0
    arr = np.full((SIZE, SIZE), NEVER)
    _stub(arr, rg, ang, 30.0, 3.0, 40.0, 8)                # leaves between the two grains: whose is it?
    _stub(arr, rg, ang, 180.0, 3.0, 40.0, 8)               # leaves on the far side: this grain's
    own, recs, _ = _own(arr, blocked=blocked, near_other=near_other)
    assert len(own) == 1 and abs(own[0]["exit_deg"] - 180.0) < 12
    assert [r["fails"] for r in recs if not r["own"]] == [["shared_rim"]]


# ----------------------------------------------------------------------------- end to end on a tiny map movie
def _movie(n_bins, prob_pixels, size=140):
    """A still grain on a flat field and a tube-map movie in which each (y, x, first bin) of ``prob_pixels`` is tube
    from that bin on."""
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float64)
    img = 175.0 - 60.0 * (np.hypot(xx - 70.0, yy - 70.0) < 10.0)
    bins = np.stack([img + rng.normal(0, 0.6, img.shape) for _ in range(n_bins)]).astype(np.float16)
    prob = np.zeros((n_bins, size, size), np.uint8)
    for y, x, t in prob_pixels:
        prob[t:, y, x] = int(P_SCALE)
    meta = {"shifts": [[0.0, 0.0]] * n_bins, "n_bins": n_bins, "frames_per_bin": 300}
    return Renderer(bins, meta), Renderer(prob, meta), meta


def _radial(r_from, r_to, deg, t0, per_px=1.0, width=1):
    u = (math.cos(math.radians(deg)), math.sin(math.radians(deg)))
    out = []
    for s in np.arange(r_from, r_to, 0.5):
        for w in range(-width, width + 1):
            x, y = 70.0 + s * u[0] - w * u[1], 70.0 + s * u[1] + w * u[0]
            out.append((int(math.floor(y)), int(math.floor(x)), t0 + int((s - r_from) * per_px)))
    return out


def test_detect_grain_reports_each_own_tube_with_its_angle_start_and_lengths():
    renderer, prob, meta = _movie(70, _radial(13.2, 55.0, 10.0, 5) + _radial(13.2, 40.0, 150.0, 30))
    grain = {"id": "g001", "x": 70.0, "y": 70.0, "r": 10.0, "isolated": True}
    res = detect_grain(renderer, prob, meta, grain, [], Settings(half=60, lookback=0.0))
    assert res["n_tubes"] == 2 and not res["others"] and res["flags"] == []
    a, b = res["tubes"]
    assert abs(a["exit_deg"] - 10.0) < 8 and abs(b["exit_deg"] - 150.0) < 8
    assert a["emerge_bin"] == 5 and b["emerge_bin"] == 30
    assert len(a["length_px"]) == len(b["length_px"]) == 70 and b["length_px"][29] == 0.0
    assert abs(a["final_px"] - 45.0) < 3.0 and abs(b["final_px"] - 30.0) < 3.0
    assert 0.5 < b["confidence"] <= 1.0 and "not joined" in b["why"]
    assert all(abs(math.hypot(x - 70.0, y - 70.0) - 10.0) < 1.0 for x, y in (a["line_xy"][0], b["line_xy"][0]))
    one = detect_grain(renderer, prob, {**meta, "n_bins": 28}, grain, [], Settings(half=60, lookback=0.0))
    assert one["n_tubes"] == 1                              # before the second emerged


def test_detect_grain_follows_a_drifting_grain():
    """The grain (and its two tubes) glide 60 px to the right over the movie: read at its census place the tubes sweep
    past and nothing stays; read in its own frame (the followed drift) both are found."""
    n_bins, size = 70, 200
    drift = np.stack([np.linspace(0.0, 60.0, n_bins), np.zeros(n_bins)], 1)
    pix = _radial(13.2, 45.0, 90.0, 5) + _radial(13.2, 40.0, 270.0, 25)
    prob = np.zeros((n_bins, size, size), np.uint8)
    for y, x, t in pix:
        for b in range(t, n_bins):
            prob[b, y, x + int(round(drift[b][0]))] = int(P_SCALE)
    meta = {"shifts": [[0.0, 0.0]] * n_bins, "n_bins": n_bins, "frames_per_bin": 300}
    renderer = Renderer(np.full((n_bins, size, size), 170.0, np.float16), meta)
    grain = {"id": "g001", "x": 70.0, "y": 70.0, "r": 10.0, "isolated": True}
    st = Settings(half=60, lookback=0.0)
    still = detect_grain(renderer, Renderer(prob, meta), meta, grain, [], st)
    moving = detect_grain(renderer, Renderer(prob, meta), meta, grain, [], st, drift=drift)
    assert still["n_tubes"] == 0
    assert moving["n_tubes"] == 2 and [t["emerge_bin"] for t in moving["tubes"]] == [5, 25]
    assert moving["flags"] == ["moved:60px"]


# ----------------------------------------------------------------------------- the synthetic generator
def _grain_image(size, gx, gy, r):
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float64)
    d = np.hypot(xx - gx, yy - gy)
    return 180.0 - 60.0 * np.exp(-((d - r) ** 2) / 4.0) - 25.0 * (d < r - 1)


def write_field(out):
    """A small field of 12 grains as a cache in ``out`` (as tests/test_sparsetrack.py builds for the presets)."""
    rng = np.random.default_rng(3)
    size, n_bins = 420, 4
    img = np.full((size, size), 180.0)
    centres = [(70 + 95 * (i % 4), 70 + 95 * (i // 4)) for i in range(12)]
    for cx, cy in centres:
        img = np.minimum(img, _grain_image(size, cx, cy, 11.0))
    np.save(out / "bins.npy", np.stack([img + rng.normal(0, 0.5, img.shape) for _ in range(n_bins)]).astype(np.float16))
    (out / "meta.json").write_text(json.dumps({
        "schema": stack.SCHEMA, "frames_per_bin": 300, "n_bins": n_bins, "shifts": [[0.0, 0.0]] * n_bins,
        "movie": {"name": "t.mp4", "size_bytes": 1, "n_frames": 1200, "width": size, "height": size}}))
    census = annotate_layout([{"x": float(cx), "y": float(cy), "r": 11.0, "ring_contrast": 40.0} for cx, cy in centres],
                             (size, size))
    (out / "grains.json").write_text(json.dumps({"grains": census}))
    return out


@pytest.fixture(scope="module")
def field(tmp_path_factory):
    return write_field(tmp_path_factory.mktemp("field"))


def scene_config(name, synth=None, **kw):
    """The presets on the small field: a short movie with every phenomenon switched well on."""
    if synth is None:
        from sparsetrack import synth
    more = {} if name == "v1" else dict(p_move=0.2, p_dock=0.5)
    if name not in ("v1", "v2"):
        more.update(p_anchor=0.3, p_arrive=0.3, p_stub=0.3, p_evolve=1.0)
    return synth.preset(name, n_frames=80, frames_per_bin=5, onset_bins=(1.0, 4.0), rate_px_per_bin=(3.0, 6.0),
                        n_debris=1, seed=1, **{**more, **kw})


def scene_digest(scene, name):
    """Numbers that pin a scene down: its tubes, its truth file and three rendered frames."""
    truth = scene.truth(name)
    traces = [t["length_px"] for lab in truth["labels"].values() for t in lab["traces"].values()]
    return {"tubes": len(scene.tubes), "controls": len(scene.controls),
            "path_points": int(sum(len(t.path) for t in scene.tubes)),
            "path_sum": float(sum(t.path.sum() for t in scene.tubes)),
            "onset_sum": float(sum(t.onset for t in scene.tubes)),
            "trace_sum": float(sum(traces)), "config_keys": len(truth["config"]),
            "frame_means": [float(scene.render(k).mean()) for k in (0, 40, 79)]}


# What sparsetrack/synth.py rendered before SynthConfig.p_second existed: scene_digest of scene_config(name) on this
# field, computed with the file at commit 65490e5 (prototypes/multi_tube/synth_compat.py --digest prints them; the same
# script compares whole truth files and frames on a real field against that commit).
BEFORE = {
    "v1": {"tubes": 10, "controls": 2, "path_points": 2474, "path_sum": 988228.1774425964,
           "onset_sum": 149.7414064016397, "trace_sum": 90.273, "config_keys": 49,
           "frame_means": [178.47188775510205, 181.26606009070295, 174.90734126984128]},
    "v2": {"tubes": 11, "controls": 1, "path_points": 3180, "path_sum": 1371476.1682231957,
           "onset_sum": 150.32213831179175, "trace_sum": 634.024, "config_keys": 49,
           "frame_means": [178.47390589569162, 175.00828231292516, 181.1722505668934]},
    "v3": {"tubes": 11, "controls": 1, "path_points": 2726, "path_sum": 1157502.9760514167,
           "onset_sum": 127.21380188426735, "trace_sum": 569.4100000000001, "config_keys": 49,
           "frame_means": [178.4767120181406, 177.0507029478458, 179.8890873015873]},
    "v4": {"tubes": 10, "controls": 2, "path_points": 2208, "path_sum": 958728.3877906264,
           "onset_sum": 122.639290459256, "trace_sum": 413.01699999999994, "config_keys": 49,
           "frame_means": [178.4874149659864, 179.31649092970522, 176.0053514739229]},
    "v5": {"tubes": 10, "controls": 2, "path_points": 2208, "path_sum": 958728.3877906264,
           "onset_sum": 122.639290459256, "trace_sum": 413.01699999999994, "config_keys": 49,
           "frame_means": [178.4874149659864, 179.2410941043084, 175.9731462585034]},
    "v6": {"tubes": 10, "controls": 2, "path_points": 2208, "path_sum": 958728.3877906264,
           "onset_sum": 122.639290459256, "trace_sum": 413.01699999999994, "config_keys": 59,
           "frame_means": [178.48669501133787, 179.36304421768708, 176.02247732426304]},
}


@pytest.mark.parametrize("name", ["v1", "v2", "v3", "v4", "v5", "v6"])
def test_presets_render_as_before_second_tubes_were_added(field, name):
    from sparsetrack.synth import Scene
    scene = Scene(field, scene_config(name))
    got, want = scene_digest(scene, name), BEFORE[name]
    for key in ("tubes", "controls", "path_points", "config_keys"):
        assert got[key] == want[key], key
    for key in ("path_sum", "onset_sum", "trace_sum"):
        assert got[key] == pytest.approx(want[key], rel=1e-9, abs=1e-6), key
    assert got["frame_means"] == pytest.approx(want["frame_means"], abs=2e-3)   # uint8 frames: a pixel's rounding
    assert not any(t.second for t in scene.tubes)
    assert "p_second" not in scene.truth(name)["config"]                         # truth files keep their old shape


def test_second_tubes_are_added_to_the_scene_without_them(field):
    from sparsetrack.synth import Scene
    base, two = Scene(field, scene_config("v6")), Scene(field, scene_config("v6", p_second=1.0))
    n = len(base.tubes)
    added = two.tubes[n:]
    assert added and all(t.second for t in added) and not any(t.second for t in two.tubes[:n])
    for a, b in zip(base.tubes, two.tubes[:n]):            # every first tube is the scene's without second tubes
        assert np.array_equal(a.path, b.path) and a.onset == b.onset and a.rate == b.rate and a.bulb == b.bulb
    assert np.array_equal(base.drift, two.drift) and len(base.docks) == len(two.docks)
    ta, tb = base.truth("a"), two.truth("b")
    assert list(ta["labels"]) == list(tb["labels"]) and tb["config"]["p_second"] == 1.0
    seconds = {gid: lab["truth"]["second"] for gid, lab in tb["labels"].items() if "second" in lab["truth"]}
    assert len(seconds) == len(added) and all(gid.startswith("s") for gid in seconds)
    for gid, lab in tb["labels"].items():
        assert {k: v for k, v in lab["truth"].items() if k != "second"} == ta["labels"][gid]["truth"]
    first_tube = {t.grain["id"]: t for t in two.tubes[:n]}
    for t in added:
        one = first_tube[t.grain["id"]]
        g = t.grain
        assert abs(math.hypot(t.path[0, 0] - g["x"], t.path[0, 1] - g["y"]) - g["r"]) < 1e-6   # it leaves the rim...
        a1 = math.degrees(math.atan2(one.path[0, 1] - g["y"], one.path[0, 0] - g["x"]))
        a2 = math.degrees(math.atan2(t.path[0, 1] - g["y"], t.path[0, 0] - g["x"]))
        assert abs((a2 - a1 + 180.0) % 360.0 - 180.0) >= 60.0 - 1e-6                           # ...well away from the first
        assert t.rot is one.rot and t.move is one.move and t.scored                            # and goes with its grain
    s = next(iter(seconds.values()))
    assert len(s["length_px"]) == tb["n_bins"] and s["length_px"][0] == 0.0 and s["final_length_px"] == s["length_px"][-1]
    assert s["separation_deg"] >= 60.0 and 0.0 <= s["exit_deg"] < 360.0 and s["path_rel"]
    f0, f1 = base.render(79), two.render(79)               # the same noise: the frames differ only by the new tubes
    assert (f0 != f1).any() and (f0 != f1).mean() < 0.2


def test_follow_check_drift_and_rule():
    """The follower check's drift (absolute bins, a lost grain stays where it was) and its pass rule."""
    from prototypes.multi_tube import follow_check as fc
    doc = {"g1": {"xy": [[0.0, 0.0], [1.0, 2.0], [None, None], [3.0, 4.0]], "lost_from": None}}
    d = fc.drift_of(doc, "g1", rs=2, nb=8)
    assert d.shape == (9, 2)
    assert np.allclose(d[:2], 0) and np.allclose(d[3], [1, 2]) and np.allclose(d[4], [1, 2]) and np.allclose(d[5:], [3, 4])
    grows = {"check": {"answered": 0.9, "grew_px": 12.0}, "tip_support": 0.8}
    mark = {"check": {"answered": 0.0, "grew_px": 0.0}, "tip_support": 0.65}
    assert fc.passes(grows) == (True, True) and fc.passes(mark) == (False, True)
    assert fc.passes({"check": None, "tip_support": None}) == (False, False)
