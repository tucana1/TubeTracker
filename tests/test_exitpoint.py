"""Young tubes measured from the learned exit (sparsetrack/exitpoint.py): the rule that mixes the two lengths, the
exit read on a moving grain with a stand-in network (it marks what is brighter than the background), the port against
the study's own inference (prototypes/exit_point), and the reader's option."""

import json

import numpy as np
import pytest

from sparsetrack import exitpoint, stack, tiptraj
from sparsetrack.analyze import Params
from sparsetrack.render import Renderer


def test_young_lengths_measure_from_the_exit_and_leave_older_tubes_alone():
    centre = (100.0, 50.0)
    exits = np.tile([12.0, 0.0], (6, 1))                       # the exit 12 px right of the centre
    tips = np.array([[118.0, 50.0], [118.0, 50.0], [129.0, 50.0], [150.0, 50.0], [np.nan, np.nan], [118.0, 50.0]])
    L = np.array([9.0, 9.0, 16.0, 40.0, 7.0, 0.0])
    conf = np.array([0.5, 0.05, 0.5, 0.5, 0.5, 0.5])
    out = exitpoint.young_lengths(L, tips, centre, exits, conf, c=0.35)
    assert out[0] == pytest.approx(6.35)                       # 118 - 112 + c
    assert out[1] == 9.0                                       # the network is not sure: the reader's own
    d = 17.35                                                  # between 15 and 20 px: mixed, no step
    assert out[2] == pytest.approx((20 - d) / 5 * d + (1 - (20 - d) / 5) * 16.0)
    assert out[3] == 40.0 and out[4] == 7.0 and out[5] == 0.0  # older, no tip, no tube: untouched
    # a long tube whose tip has come back near its exit is not shortened
    assert exitpoint.young_lengths([60.0], [[113.0, 50.0]], centre, [[12.0, 0.0]], [0.9])[0] == 60.0
    # an exit on the wrong side of the grain reads a "length" beyond the fade: the reader's own
    assert exitpoint.young_lengths([8.0], [[118.0, 50.0]], centre, [[-12.0, 0.0]], [0.9])[0] == 8.0


@pytest.fixture
def cache(tmp_path):
    """30 bins of 200 x 220: a dark grain drifting slowly, the frames shifted on odd bins; from bin 10 a bright spot
    fixed beside its rim (the "exit")."""
    n, H, W, r = 30, 200, 220, 12.0
    x0, y0 = 110.0, 100.0
    rel = np.array([(r + 4.0) * np.cos(np.radians(35.0)), (r + 4.0) * np.sin(np.radians(35.0))])
    offsets = np.stack([0.25 * np.arange(n), -0.15 * np.arange(n)], 1)
    shifts = np.array([[1.0, -2.0] if b % 2 else [0.0, 0.0] for b in range(n)])
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    bins = np.zeros((n, H, W), np.float16)
    for b in range(n):
        gx, gy = x0 + offsets[b][0] + shifts[b][0] - 0.5, y0 + offsets[b][1] + shifts[b][1] - 0.5
        img = 100.0 - 25.0 * (np.hypot(xx - gx, yy - gy) <= r)
        if b >= 10:
            img += 60.0 * np.exp(-((xx - gx - rel[0]) ** 2 + (yy - gy - rel[1]) ** 2) / (2 * 1.5 ** 2))
        bins[b] = img
    np.save(tmp_path / "bins.npy", bins)
    meta = {"schema": stack.SCHEMA, "n_bins": n, "frames_per_bin": 300, "ref_start": 0, "ref_bins": 3,
            "shifts": shifts.tolist()}
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    return tmp_path, (x0, y0, r), offsets, rel


def stand_in(channels=("A",)):
    torch = pytest.importorskip("torch")   # the optional "cnn" extra

    class Bright(torch.nn.Module):
        """Marks pixels 40 grey levels above the local background (the appearance channel A = grey levels / 20)."""

        def __init__(self):
            super().__init__()
            self.p = torch.nn.Parameter(torch.zeros(1))
            self.channels = tuple(channels)

        def forward(self, x):
            return torch.cat([4.0 * (x[:, :1] - 2.0), x[:, :1]], 1)

    return Bright().eval()


def test_track_finds_the_exit_in_the_moving_grains_frame(cache):
    path, grain, offsets, rel = cache
    bins_, meta = stack.load(path)
    bins = list(range(4, 28))
    out = exitpoint.track(Renderer(bins_, meta), meta, grain, offsets, bins, window=3, model=stand_in())
    assert out["bins"] == bins and out["exit"].shape == (len(bins), 2)
    late = np.array(bins) >= 14            # the spot is there from bin 10; a window of +/- 3 is full of it from 13 on
    assert np.all(np.hypot(*(out["exit"][late] - rel).T) < 0.5) and np.all(out["confidence"][late] > 0.5)
    assert np.all(out["confidence"][np.array(bins) <= 5] < 0.05)       # before it: nothing
    assert exitpoint.track(Renderer(bins_, meta), meta, grain, offsets, [], model=stand_in())["bins"] == []


def test_the_port_equals_the_studys_inference(cache):
    """sparsetrack/exitpoint.py reads the inputs, the maps and the pooled exits as prototypes/exit_point does (the
    numbers of the study's tables are the shipped code's)."""
    common = pytest.importorskip("prototypes.exit_point.common")
    infer = pytest.importorskip("prototypes.exit_point.infer")
    path, grain, offsets, rel = cache
    bins_, meta = stack.load(path)
    R = Renderer(bins_, meta)
    src, mine = common.CacheInputs(path), exitpoint.Inputs(R, 0, meta["n_bins"])
    for b, cx, cy in ((3, 110.0, 100.0), (14, 112.0, 99.0), (27, 30.0, 180.0)):   # the last: over the frame's corner
        assert float(np.abs(src.inputs3(b, cx, cy, 48) - mine.at(b, cx, cy, 48, tiptraj.DET_CHANNELS3)).max()) < 1e-5
    net = stand_in(["A"])
    a = infer.exit_track(path, grain, offsets, range(2, 28), window=5, model=net)
    b = exitpoint.track(R, meta, grain, offsets, range(2, 28), window=5, model=net)
    assert a["bins"] == b["bins"]
    assert float(np.abs(a["exit"] - b["exit"]).max()) < 1e-6 and float(np.abs(a["confidence"] - b["confidence"]).max()) < 1e-6


def test_remeasure_changes_only_young_readings(cache):
    path, grain, offsets, rel = cache
    bins_, meta = stack.load(path)
    x0, y0, r = grain
    n = meta["n_bins"]
    u = rel / np.hypot(*rel)
    tip_young, tip_old = np.array([x0, y0]) + rel + 7.0 * u, np.array([x0, y0]) + rel + 60.0 * u
    L = np.array([0.0] * 12 + [9.0] * 10 + [62.0] * 8)        # read 2 px too long while young
    tips = [None] * 12 + [tip_young.tolist()] * 10 + [tip_old.tolist()] * 8
    out, changed = exitpoint.remeasure(L, tips, list(range(n)), Renderer(bins_, meta), meta, grain, offsets, stand_in())
    assert changed == 10
    assert np.allclose(out[12:22], 7.0 + exitpoint.C_TIP, atol=0.5)      # the straight distance from the spot + c
    assert np.all(out[:12] == 0.0) and np.all(out[22:] == 62.0)
    same, none = exitpoint.remeasure(np.zeros(n), [None] * n, list(range(n)), Renderer(bins_, meta), meta, grain, offsets,
                                     stand_in())
    assert none == 0 and np.all(same == 0.0)


def test_the_shipped_network_loads_and_the_option_is_on():
    pytest.importorskip("torch")
    assert Params().young_exit == "learned" and Params().young_exit_model is None
    assert exitpoint.MODEL.name == "exit_v1_all.pt" and exitpoint.MODEL.exists()
    net = exitpoint.load(exitpoint.MODEL, "cpu")
    assert tuple(net.channels) == tiptraj.DET_CHANNELS3
    assert exitpoint.load(exitpoint.MODEL, "cpu") is net        # kept once loaded
