"""The exit-point prototype's inference and pooling (prototypes/exit_point): sub-pixel peaks, heat maps moved into the
grain's frame, evidence pooled over bins on a moving grain, and ``predict_exit`` end to end on a small synthetic cache
with a stand-in network (it marks what is brighter than the background)."""

import json

import numpy as np
import pytest

from prototypes.exit_point import common, infer


def blob(shape, x, y, sigma=1.5, amp=1.0):
    jj, ii = np.meshgrid(np.arange(shape[1], dtype=np.float32), np.arange(shape[0], dtype=np.float32))
    return amp * np.exp(-((jj - x) ** 2 + (ii - y) ** 2) / (2 * sigma ** 2))


def test_peak_is_subpixel_and_stays_in_its_disc():
    h = blob((80, 80), 43.3, 37.6) + blob((80, 80), 70.0, 70.0, amp=2.0)   # a stronger peak outside the disc
    x, y, v = common.peak(h, 40.0, 40.0, 12.0)
    assert abs(x - 43.3) < 0.15 and abs(y - 37.6) < 0.15 and 0.8 < v <= 1.0
    assert common.peak(np.zeros((80, 80), np.float32), 40.0, 40.0, 12.0) == (40.0, 40.0, 0.0)


def test_grain_frame_puts_the_grain_centre_in_the_middle():
    S = 20
    org = common.origin(100.0, 200.0, 40)              # a crop of half 40 centred on reference (100, 200)
    exit_ref = np.array([108.4, 195.2])
    heat = blob((80, 80), *(exit_ref - org))
    centre = np.array([101.7, 199.1])                   # where the grain is (not the crop's centre)
    g = common.grain_frame(heat, org, centre, S)
    assert g.shape == (2 * S + 1, 2 * S + 1)
    x, y, _ = common.peak(g, S, S, 15.0)
    assert np.allclose([x - S, y - S], exit_ref - centre, atol=0.15)
    far = common.grain_frame(heat, org, centre + 200.0, S)   # wholly beyond the crop: nothing, not a repeated border
    assert float(np.abs(far).max()) == 0.0


def test_pooling_follows_a_moving_grain_and_outvotes_one_bin():
    rng = np.random.default_rng(0)
    r, true = 12.0, np.array([9.0, -7.5])
    heats, orgs, centres = [], [], []
    for b in range(12):
        centre = np.array([300.0 + 1.3 * b, 150.0 - 0.8 * b])          # the grain drifts 17 px over the bins
        c = np.round(centre) + rng.integers(-3, 4, 2)                   # each crop on its own whole-pixel centre
        org = common.origin(c[0], c[1], 40)
        h = 0.5 * blob((80, 80), *(centre + true - org))
        if b == 5:                                                      # one bin answers elsewhere, strongly
            h += 0.95 * blob((80, 80), *(centre + [-10.0, 6.0] - org))
        heats.append(h); orgs.append(org); centres.append(centre)       # noqa: E702
    one = common.peak(common.grain_frame(heats[5], orgs[5], centres[5]), 32, 32, r + common.SEARCH)
    assert np.hypot(one[0] - 32 - true[0], one[1] - 32 - true[1]) > 10   # that bin alone is wrong
    dx, dy, v, pooled = common.pooled_exit(heats, orgs, centres, r)
    assert np.allclose([dx, dy], true, atol=0.2) and 0.4 < v < 0.6
    assert pooled.shape == (65, 65)


def test_boot_sum_brackets_the_sum():
    d = np.array([1, 0, 0, 1, -1, 1, 0, 1, 1, 0], float)
    lo, hi = common.boot_sum(d)
    assert lo <= d.sum() <= hi and hi - lo > 0
    assert common.boot_sum(np.zeros(0)) == (0.0, 0.0)


@pytest.fixture
def cache(tmp_path):
    """30 bins of 200 x 220: a dark grain drifting slowly; from bin 10 a bright spot fixed beside its rim (the
    "exit")."""
    n, H, W, r = 30, 200, 220, 12.0
    x0, y0 = 110.0, 100.0
    theta = np.radians(35.0)
    rel = np.array([(r + 4.0) * np.cos(theta), (r + 4.0) * np.sin(theta)])   # clear of the dark disc
    offsets = np.stack([0.25 * np.arange(n), -0.15 * np.arange(n)], 1)
    shifts = np.array([[1.0, -2.0] if b % 2 else [0.0, 0.0] for b in range(n)])
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    bins = np.zeros((n, H, W), np.float16)
    for b in range(n):
        # reference (x, y) appears at (x + dx, y + dy) in bin b; reference pixel j covers [j, j + 1)
        gx, gy = x0 + offsets[b][0] + shifts[b][0] - 0.5, y0 + offsets[b][1] + shifts[b][1] - 0.5
        img = 100.0 - 25.0 * (np.hypot(xx - gx, yy - gy) <= r)
        if b >= 10:
            img += 60.0 * np.exp(-((xx - gx - rel[0]) ** 2 + (yy - gy - rel[1]) ** 2) / (2 * 1.5 ** 2))
        bins[b] = img
    np.save(tmp_path / "bins.npy", bins)
    meta = {"schema": "sparsetrack.cache.v1", "n_bins": n, "frames_per_bin": 300, "ref_start": 0, "ref_bins": 3,
            "shifts": shifts.tolist()}
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    return tmp_path, (x0, y0, r), offsets, rel


def stand_in():
    torch = pytest.importorskip("torch")   # the optional "cnn" extra

    class Bright(torch.nn.Module):
        """Marks pixels 40 grey levels above the local background (the appearance channel A = grey levels / 20)."""
        channels = ["A"]

        def __init__(self):
            super().__init__()
            self.p = torch.nn.Parameter(torch.zeros(1))

        def forward(self, x):
            return torch.cat([4.0 * (x[:, :1] - 2.0), x[:, :1]], 1)

    return Bright().eval()


def test_predict_exit_finds_the_spot_in_the_grains_frame(cache):
    path, grain, offsets, rel = cache
    out = infer.predict_exit(path, grain, offsets, range(13, 28), model=stand_in())
    assert out["bins"] == list(range(13, 28)) and len(out["per_bin"]) == 15
    assert np.allclose(out["exit"], rel, atol=0.35)                     # the grain moved 3.5 px meanwhile
    assert out["confidence"] > 0.5
    for dx, dy, v in out["per_bin"]:
        assert np.hypot(dx - rel[0], dy - rel[1]) < 0.6 and v > 0.5
    before = infer.predict_exit(path, grain, offsets, range(2, 8), model=stand_in())   # no tube yet: nothing marked
    assert before["confidence"] < 0.05
    assert infer.predict_exit(path, grain, offsets, [], model=stand_in())["confidence"] == 0.0


def test_heat_crops_follow_the_grain_and_window_pooling_agrees(cache):
    path, (x, y, r), offsets, rel = cache
    src = common.CacheInputs(path)
    bins = list(range(12, 28, 2))
    heats, centres = infer.grain_heat(src, {"m": stand_in()}, (x, y), offsets, bins)
    assert heats["m"].shape == (len(bins), 80, 80) and heats["m"].dtype == np.uint8
    assert np.all(np.hypot(*(centres - (np.array([x, y]) + offsets[bins])).T) < 4.0)
    where = np.array([x, y]) + offsets[bins]
    dx, dy, v = infer.window_exit(heats["m"], centres, where, r)
    assert np.allclose([dx, dy], rel, atol=0.35) and v > 0.5


def test_exit_track_gives_every_bin_its_pooled_exit(cache):
    path, grain, offsets, rel = cache
    bins = list(range(4, 28))
    out = infer.exit_track(path, grain, offsets, bins, window=3, model=stand_in())
    assert out["bins"] == bins and out["exit"].shape == (len(bins), 2) and out["confidence"].shape == (len(bins),)
    late = np.array(bins) >= 14            # the spot is there from bin 10; a window of +/- 3 is full of it from 13 on
    assert np.all(np.hypot(*(out["exit"][late] - rel).T) < 0.5) and np.all(out["confidence"][late] > 0.5)
    assert np.all(out["confidence"][np.array(bins) <= 5] < 0.05)       # before it: nothing
    mid = out["confidence"][np.array(bins) == 9][0]                    # 3 of its 7 bins hold the spot (10..12, blended)
    assert 0.05 < mid < out["confidence"][late].min()


def test_quick_inputs_equal_the_tip_detectors(cache):
    """``common._Fast`` (remembered crops and means, sliding-window local median) gives Movie3's numbers."""
    from prototypes.tip_detector.common3 import Movie3
    path, (x, y, r), offsets, rel = cache
    fast = common.CacheInputs(path)
    ref = object.__new__(Movie3)
    ref.bins, ref.meta, ref.R, ref.rs, ref.nb = fast.bins, fast.meta, fast.R, fast.rs, fast.nb
    for b, cx, cy in ((3, 110.0, 100.0), (14, 112.0, 99.0), (27, 30.0, 180.0)):   # the last: over the frame's corner
        a, e = fast.inputs3(b, cx, cy, 48), ref.inputs3(b, cx, cy, 48)
        assert a.shape == e.shape == (5, 96, 96)
        assert float(np.abs(a - e).max()) < 1e-5


def test_the_shipped_network_runs_on_a_cache(cache):
    """models/exit_all.pt loads and answers on any cache (what it answers on this toy movie is not the point)."""
    pytest.importorskip("torch")
    if not infer.MODEL.exists():
        pytest.skip("no shipped network")
    path, grain, offsets, rel = cache
    net = common.load_net(infer.MODEL, "cpu")
    assert list(net.channels) == ["A", "D6", "D12", "D24", "C"]
    out = infer.predict_exit(path, grain, offsets, range(12, 20), model=net)
    assert len(out["per_bin"]) == 8 and 0.0 <= out["confidence"] <= 1.0
    assert np.hypot(*out["exit"]) <= grain[2] + common.SEARCH + 4.0   # the peak is inside; its refinement may step out
