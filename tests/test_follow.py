"""The follower (sparsetrack/follow.py): a tube followed from a place where it is known, with a stand-in network (it
marks what is brighter than the background as the body and the bright pixel furthest along +x as the tube's end); the
relayed reading; the followed stretches in the reviewed curve."""

import json

import numpy as np
import pytest

from sparsetrack import review, stack
from sparsetrack.render import Renderer

N, H, W, X0, Y0, FPB = 44, 240, 280, 80.0, 120.0, 300


def tube_len(b: int) -> float:
    """The movie's tube: from bin 4 it grows 2 px a bin, and stops at bin 34 (60 px)."""
    return float(np.clip(2.0 * (b - 4), 0.0, 60.0))


@pytest.fixture
def cache(tmp_path):
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    bins = np.zeros((N, H, W), np.float16)
    for b in range(N):
        img = np.full((H, W), 100.0, np.float32)
        on = (np.abs(yy - Y0 + 0.5) <= 1.5) & (xx >= X0) & (xx < X0 + tube_len(b))
        img[on] += 60.0
        bins[b] = img
    np.save(tmp_path / "bins.npy", bins)
    meta = {"schema": stack.SCHEMA, "n_bins": N, "frames_per_bin": FPB, "ref_start": 0, "ref_bins": 3,
            "shifts": [[0.0, 0.0]] * N}
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    return tmp_path


def stand_in():
    torch = pytest.importorskip("torch")   # the optional "cnn" extra

    class Bright(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.p = torch.nn.Parameter(torch.zeros(1))

        def forward(self, x):
            a = x[:, 0]                                         # the appearance channel: grey levels / 20
            on = a > 1.5
            col = torch.arange(a.shape[-1], dtype=a.dtype).expand_as(a)
            far = torch.where(on, col, torch.full_like(col, -1.0))
            tip = torch.where((far == far.amax(dim=(1, 2), keepdim=True)) & on, 8.0, -8.0)
            return torch.stack([tip, 4.0 * (a - 1.5)], 1)

    return Bright().eval()


def follower(cache):
    from sparsetrack import follow
    bins, meta = stack.load(cache)
    return follow.Follower(Renderer(bins, meta), meta, stand_in()), meta


def start(b: int) -> list:
    return [[X0, Y0], [X0 + tube_len(b), Y0]]


def test_the_earlier_body_is_given_as_a_line_and_a_spot_at_its_end():
    from sparsetrack import follow
    line = np.array([[20.0, 30.0], [60.0, 30.0]])
    ch = follow.prior_channels(line, 96)
    assert ch.shape == (2, 96, 96) and ch.dtype == np.float32
    assert ch[0, 30, 40] > 0.9 and ch[0, 40, 40] == 0.0 and ch[0, 30, 70] < 0.05
    assert np.unravel_index(int(ch[1].argmax()), ch[1].shape) == (30, 60) and ch[1, 30, 60] == pytest.approx(1.0)
    assert follow.measure(np.array([[0.0, 0.0], [30.0, 0.0], [30.0, 40.0]])) == pytest.approx(70.0, abs=3.0)  # the corner: cut
    assert follow.measure(line) == pytest.approx(40.0, abs=0.01) and follow.measure(line[:1]) == 0.0


def test_the_body_is_found_again_from_a_point_moved_across_the_tube_not_along_it():
    from sparsetrack import follow
    bd = np.zeros((40, 40), np.float32)
    bd[:, 18:23] = 0.9                                         # a tube down the crop, 5 px wide, its middle at x = 20
    bd[:, 20] = 0.95
    old = np.stack([np.full(30, 17.0), np.arange(30.0)], 1)    # the earlier body, 3 px to its left
    assert follow.anchor(bd, old, 15) == (15, 20) and follow.SNAP == "across"
    bd[9:12, 18:23] = 0.99                                     # stronger a few px back along the tube
    assert follow.anchor(bd, old, 15) == (15, 20)
    assert tuple(int(v) for v in follow.anchor(bd, old, 15, "window")) == (9, 18)   # the old rule went there
    bd[:, 18:23] = 0.9                                         # a flat band: its middle
    assert follow.anchor(bd, old, 15) == (15, 20)
    assert follow.anchor(np.zeros((40, 40), np.float32), old, 15) == (15, 17)       # no tube near: left
    assert follow.anchor(bd, old, 0) == (0, 17)                                     # the body's first point: left


def test_a_tube_is_followed_from_a_trace_and_held_where_it_stops(cache):
    F, meta = follower(cache)
    r = F.run(14, start(14), tube_len(14), 42, np.zeros((N + 1, 2)), routes_every=3)
    assert list(r["bins"]) == list(range(16, 43, 2))
    for b, L, tip in zip(r["bins"], r["px"], r["tips"]):
        # the inputs are means over three bins: the tube is seen one bin (2 px) ahead while it grows
        assert tube_len(b) - 1.0 <= L <= tube_len(b) + 4.0
        assert abs(tip[1] - Y0) <= 1.5 and abs(tip[0] - (X0 + L)) <= 2.5
    assert np.all(np.diff(r["px"]) >= 0) and r["px"][-1] == pytest.approx(60.0, abs=2.0)
    assert sorted(r["routes"]) == [20, 26, 32, 38, 42]                   # every third step, and the last
    last = r["routes"][42]
    assert np.hypot(*(last[0] - [X0, Y0])) < 1.0 and np.abs(last[:, 1] - Y0).max() <= 1.5


def test_a_run_moves_with_its_grain_stops_when_told_and_takes_a_longer_reading_over(cache):
    F, meta = follower(cache)
    calls = []
    r = F.run(14, start(14), tube_len(14), 42, np.zeros((N + 1, 2)), cancel=lambda: len(calls.append(0) or calls) > 3)
    assert len(r["bins"]) == 3
    # a grain that is said to drift: the tips are given in its own frame
    drift = np.stack([np.zeros(N + 1), 0.25 * np.arange(N + 1)], 1)
    r = F.run(14, start(14), tube_len(14), 20, drift)
    assert r["tips"][-1][1] == pytest.approx(Y0 - drift[20][1], abs=1.5)
    # another reading that has got further (the tube's true end, when the follower was started too short)
    short = [[X0, Y0], [X0 + 8.0, Y0]]
    far = F.run(14, short, 8.0, 16, np.zeros((N + 1, 2)), relay=lambda b: (start(b), tube_len(b)))
    assert far["px"][-1] == pytest.approx(tube_len(16), abs=4.0)


def reading(stall_at: float = 30.0) -> dict:
    """A reading that loses the tube at ``stall_at`` px (its route is the whole tube's)."""
    frames = [b * FPB + FPB // 2 for b in range(N)]
    px = [min(tube_len(b), stall_at) for b in range(N)]
    return {"id": "g001", "x": X0 - 10.0, "y": Y0, "r": 10.0, "flags": ["reader:tiptraj"], "status": "emerged_within",
            "onset_frame": frames[5], "length": {"frames": frames, "px": px},
            "tip": {"frames": frames, "xy": [[X0 + v, Y0] for v in px]},
            "path": [[X0 + k, Y0] for k in range(0, 62, 2)], "exit_xy": [X0, Y0], "final_length_px": px[-1]}


def test_a_reading_is_carried_on_from_where_it_is_25_px_long(cache):
    from sparsetrack import follow
    F, meta = follower(cache)
    res = reading()
    out = follow.relay_reading(res, F.R, meta, net=F.net)
    px, old = np.array(out["length"]["px"]), np.array(res["length"]["px"])
    t0 = int(np.flatnonzero(old >= follow.START_PX)[0])
    assert out is not res and res["final_length_px"] == 30.0 and "path_by_bin" not in res   # the reading is left
    assert np.array_equal(px[:t0 + 1], old[:t0 + 1])                     # up to the start: the reader's own
    assert out["final_length_px"] == pytest.approx(60.0, abs=2.0) and np.all(np.diff(px) >= 0)
    assert abs(px[30] - tube_len(30)) <= 4.0 and out["tip"]["xy"][40][0] == pytest.approx(X0 + 60.0, abs=2.5)
    assert out["flags"][-1] == f"follower:relay_from:{res['length']['frames'][t0]}"
    assert out["path_by_bin"]["index"][t0] == -1 and min(out["path_by_bin"]["index"][t0 + 1:]) >= 0
    # nothing to follow: not germinated, too short, or no route
    none = {**res, "status": "no_emergence_by_end"}
    assert follow.relay_reading(none, F.R, meta, net=F.net) is none
    small = {**res, "length": {"frames": res["length"]["frames"], "px": [min(v, 20.0) for v in old]}}
    assert follow.relay_reading(small, F.R, meta, net=F.net) is small
    # a grain lost at bin 24: nothing is read after it
    lost = follow.relay_reading({**res, "observed_until_frame": 24 * FPB + FPB // 2}, F.R, meta, net=F.net)
    assert lost["final_length_px"] == pytest.approx(tube_len(24), abs=4.0)


def test_the_analysis_runs_the_follower_when_asked(cache, tmp_path, monkeypatch):
    from sparsetrack import analyze, follow
    bins, meta = stack.load(cache)
    net = stand_in()
    monkeypatch.setattr(analyze, "analyze_grain", lambda *a, **k: {**reading(), "_diag": None})
    monkeypatch.setattr(analyze, "_diagnostic", lambda res, fpb: np.zeros((4, 4, 3), np.uint8))
    monkeypatch.setattr(follow, "load", lambda *a, **k: net)
    (tmp_path / "out" / "diagnostics").mkdir(parents=True)
    assert analyze.Params().follow == "relay"                           # the default from 0.11.0
    for mode, final in (("off", 30.0), ("relay", 60.0)):
        p = analyze.Params(follow=mode, tipdet_model=None)
        reader = analyze._GrainReader(Renderer(bins, meta), meta, p, None, None, None, tmp_path / "out")
        res, line = reader.read({"id": "g001", "x": X0 - 10.0, "y": Y0, "r": 10.0}, [])
        assert res["final_length_px"] == pytest.approx(final, abs=2.0) and "_diag" not in res
        assert any(f.startswith("follower:relay_from:") for f in res["flags"]) == (mode == "relay")


def doc_with(traces: dict, carried: list) -> dict:
    return {"frames_per_bin": FPB, "n_bins": N, "grains": {"g001": {}}, "carried": {"g001": carried},
            "labels": {"g001": {"onset": {"verdict": "emerged_within", "first_visible_bin": 5, "review_origin": "human"},
                                "traces": traces}}}


def human(b: int, L: float, state: str = "full") -> dict:
    return {"bin": b, "state": state, "length_px": L, "review_origin": "human"}


def test_followed_stretches_enter_the_reviewed_curve_between_a_corrected_trace_and_the_next_answer():
    res = reading(30.0)                                        # the model lost the tube at 30 px (bin 19)
    seg = {"from_bin": 20, "from_px": 32.0, "bins": list(range(22, 43, 2)),
           "px": [min(32.0 + 2.0 * (b - 20), 60.0) for b in range(22, 43, 2)], "routes": {}}
    doc = doc_with({"20": human(20, 32.0)}, [seg])
    assert [q["to_bin"] for q in review.carried_segments(doc, "g001")] == [N]
    px = review.reviewed_series(doc, "g001", res)["px"]
    assert px[20] == 32.0 and px[27] == pytest.approx(46.0) and px[40] == 60.0 and px[N - 1] == 60.0
    assert np.all(np.diff(px) >= 0) and tube_len(10) <= px[10] <= tube_len(10) + 2.0   # before the trace: as it was
    assert np.array_equal(px[:21], review.reviewed_series({**doc, "carried": {}}, "g001", res)["px"][:21])
    without = review.reviewed_series({**doc, "carried": {}}, "g001", res)["px"]
    assert without[40] <= 32.0                                 # the model's own curve never left 30 px
    # a later answer ends the stretch, and its length is the most the stretch may read before it
    doc = doc_with({"20": human(20, 32.0), "30": human(30, 45.0)}, [seg])
    assert [q["to_bin"] for q in review.carried_segments(doc, "g001")] == [30]
    px = review.reviewed_series(doc, "g001", res)["px"]
    assert px[25] == pytest.approx(42.0) and px[29] == 45.0 and px[30] == 45.0 and px[40] == pytest.approx(45.0, abs=0.01)
    # the trace it was followed from has changed (or is the model's again): the stretch no longer stands
    for traces in ({"20": human(20, 28.0)}, {"20": {**human(20, 32.0), "review_origin": "model"}}, {}):
        doc = doc_with(traces, [seg])
        assert review.carried_segments(doc, "g001") == []
        assert review.reviewed_series(doc, "g001", res)["px"][40] <= 32.0


def test_route_cost_charges_for_leaving_the_old_body_only_when_asked():
    from sparsetrack import follow
    bd = np.full((60, 60), 0.5, np.float32)
    old = np.array([[10.0, 30.0], [30.0, 30.0]])
    base = follow.route_cost(bd, old, (30, 36), 0.0)
    assert np.allclose(base, 1.0 / 0.55)
    c = follow.route_cost(bd, old, (30, 36), 8.0)
    assert np.isclose(c[30, 20], base[30, 20])              # on the old body
    assert np.isclose(c[34, 20], base[34, 20])              # within the free sway
    assert np.isclose(c[50, 15], 9.0 * base[50, 15])        # far from it
    assert np.isclose(c[38, 34], base[38, 34])              # round the old end, where the tube has grown


def test_prefer_old_keeps_a_bend_the_map_still_shows():
    """A tube down one arm and back along another beside it: the straight line between exit and end is on the map
    too. The old body is kept and carried on while the map shows it, and given up once the map has left it."""
    from sparsetrack import follow
    bd = np.zeros((80, 80), np.float32)
    bd[10:41, 18:23] = 1.0          # the first arm, down
    bd[36:41, 18:61] = 1.0          # the second arm, to the right
    bd[10:41, 18:61] = np.maximum(bd[10:41, 18:61], 0.6)    # the corner between them is on the map as well
    old = np.array([[20.0, y] for y in range(10, 39, 2)])  # the body so far: down the first arm
    tip = (38, 40)
    cut = np.array([[20.0, 10.0], [40.0, 38.0]])            # the route found again: straight across
    kept = follow.prefer_old(bd, old, 0, cut, tip, 0.8)
    assert follow.measure(kept) > follow.measure(cut) + 5 and np.allclose(kept[:len(old)], old)
    assert follow.prefer_old(bd, old, 0, cut, tip, 0.0) is cut                    # off: as before
    gone = bd.copy()
    gone[10:34, 18:23] = 0.0                                                      # the map has left the old line
    assert follow.prefer_old(gone, old, 0, cut, tip, 0.8) is cut
