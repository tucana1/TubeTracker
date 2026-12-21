"""More than one tube from a grain in the analysis and the app: the two screens together (sparsetrack/two_tubes.py),
and what the app makes of a second tube (shown, counted, answered with 2, exported)."""
import csv
import json
import math

import numpy as np
import pytest

from sparsetrack import two_tubes
from sparsetrack.learned import P_SCALE
from sparsetrack.render import Renderer

from app_fixture import FPB, N_BINS, REF_START, frame, make_run, predictions

SIZE, GX, GY, GR = 180, 90.0, 90.0, 10.0


def movie(n_bins: int, tubes: list[tuple[float, int, float, float]]):
    """A grain at the middle and tubes (degrees, first bin, px a bin, final px) growing straight out of it, 5 px wide."""
    yy, xx = np.mgrid[0:SIZE, 0:SIZE].astype(np.float32)
    prob = np.zeros((n_bins, SIZE, SIZE), np.uint8)
    for deg, t0, rate, final in tubes:
        a = math.radians(deg)
        along = (xx - GX) * math.cos(a) + (yy - GY) * math.sin(a)
        across = -(xx - GX) * math.sin(a) + (yy - GY) * math.cos(a)
        for b in range(t0, n_bins):
            L = min(final, rate * (b - t0 + 1))
            prob[b][(np.abs(across) <= 2.5) & (along >= GR + 0.5) & (along <= GR + L)] = int(P_SCALE)
    meta = {"shifts": [[0.0, 0.0]] * n_bins, "n_bins": n_bins, "frames_per_bin": 300, "ref_start": 0}
    return Renderer(np.full((n_bins, SIZE, SIZE), 170.0, np.float16), meta), Renderer(prob, meta), meta


def reading(n_bins: int, deg: float = 0.0) -> dict:
    frames = [b * 300 + 150 for b in range(n_bins)]
    a = math.radians(deg)
    return {"id": "g001", "x": GX, "y": GY, "r": GR, "status": "emerged_within", "flags": [], "onset_frame": frames[5],
            "exit_xy": [GX + GR * math.cos(a), GY + GR * math.sin(a)], "length": {"frames": frames, "px": [0.0] * n_bins}}


GRAIN = {"id": "g001", "x": GX, "y": GY, "r": GR, "isolated": True}


def test_two_tubes_growing_from_one_grain_are_found_by_both_screens():
    n = 110
    renderer, prob, meta = movie(n, [(0.0, 5, 1.0, 60.0), (140.0, 30, 1.0, 50.0)])
    res = two_tubes.read(reading(n), renderer, prob, meta, GRAIN, [])
    s = res["second_tube"]
    assert s["by"] == "both" and two_tubes.called(res) and not two_tubes.called(res, isolated=False)
    assert abs(math.remainder(math.radians(s["exit_deg"] - 140.0), 2 * math.pi)) < math.radians(12)   # not the reading's own
    assert 28 <= s["from_frame"] // 300 <= 40 and abs(s["final_px"] - 50.0) < 8.0
    assert len(s["length"]["px"]) == n and s["length"]["px"][20] == 0.0 and s["length"]["px"][-1] == s["final_px"]
    assert s["routes"]["bins"] and all(len(r) >= 2 for r in s["routes"]["xy"])
    end = np.array(s["routes"]["xy"][-1][-1])
    assert abs(np.hypot(*(end - [GX, GY])) - (GR + 50.0)) < 8.0                                       # in the grain's own frame
    assert res["flags"] == [f"second_tube:both:{s['from_frame']}"]


def test_one_tube_is_one_tube_and_a_grain_that_cannot_be_read_is_left():
    n = 110
    renderer, prob, meta = movie(n, [(0.0, 5, 1.0, 60.0)])
    res = two_tubes.read(reading(n), renderer, prob, meta, GRAIN, [])
    assert "second_tube" not in res and res["flags"] == []
    blind = {**reading(n), "status": "unobservable"}
    assert "second_tube" not in two_tubes.read(blind, *movie(n, [(0.0, 5, 1.0, 60.0), (140.0, 30, 1.0, 50.0)]), GRAIN, [])


# ---------------------------------------------------------------------------- in the app
def with_second(tmp_path, by="both", gid="g001"):
    """The tiny run folder, its first grain with a second tube up the page from bin 20 (found by ``by``)."""
    run = make_run(tmp_path / "run", {"duration_s": FPB * N_BINS * 2.0, "um_per_px": 0.5})
    pred = predictions()
    g = next(x for x in pred["grains"] if x["id"] == gid)
    L2 = [0.0 if b < 20 else 1.5 * (b - 19) for b in range(REF_START, N_BINS)]
    route = [[g["x"], g["y"] - 8.0 - k] for k in range(0, 40, 2)]
    g["second_tube"] = {"by": by, "exit_deg": 270.0, "from_frame": frame(20), "final_px": L2[-1],
                        "length": {"frames": g["length"]["frames"], "px": L2}, "routes": {"bins": [N_BINS - 1], "xy": [route]}}
    g["flags"] = g["flags"] + [f"second_tube:{by}:{frame(20)}"]
    (run / "analysis" / "predictions.json").write_text(json.dumps(pred))
    return run


def test_a_second_tube_both_screens_found_is_shown_counted_and_asked_about(tmp_path):
    from tubetracker.app.model import RunData
    from tubetracker.app.overlay import second_at
    from tubetracker.app.runfolder import RunFolder
    d = RunData(RunFolder(with_second(tmp_path)))
    grains = d.grains()
    g = next(x for x in grains if x["id"] == "g001")
    assert g["tubes"] == 2 and g["tubes_by"] == "model" and not g["second_maybe"]
    assert [r["code"] for r in g["check"]][:1] == ["two_tubes"] and "violet" in g["check"][0]["detail"]
    assert d.checks(grains)[0]["gid"] == "g001"
    s = d.summary(grains, d.population(grains))
    assert s["two_tubes"] == 1 and s["two_tubes_maybe"] == 0 and "1 with two tubes" in s["line"]
    assert second_at(g, 10) == [] and len(second_at(g, 30)) >= 2
    tip = second_at(g, 30)[-1]
    assert tip[0] == pytest.approx(g["x"]) and tip[1] == pytest.approx(g["y"] - 8.0 - 1.5 * 11, abs=0.6)
    assert all(x["tubes"] == 1 for x in grains if x["id"] != "g001")


def test_what_only_one_screen_found_is_kept_to_look_at_and_not_counted(tmp_path):
    from tubetracker.app.model import RunData
    from tubetracker.app.runfolder import RunFolder
    d = RunData(RunFolder(with_second(tmp_path, by="rim")))
    grains = d.grains()
    g = next(x for x in grains if x["id"] == "g001")
    assert g["tubes"] == 1 and g["second_maybe"] and not any(r["code"] == "two_tubes" for r in g["check"])
    s = d.summary(grains, d.population(grains))
    assert s["two_tubes"] == 0 and s["two_tubes_maybe"] == 1 and "two tubes" not in s["line"]


def test_two_says_two_tubes_or_one_and_confirm_takes_the_models_word(tmp_path):
    from tubetracker.app.corrections import Reviewer
    from tubetracker.app.exports import export_movie
    from tubetracker.app.model import RunData
    from tubetracker.app.runfolder import RunFolder
    d = RunData(RunFolder(with_second(tmp_path)))
    rv = Reviewer(d)
    rv.start(background=False)
    assert rv.act("g001", "tubes", n=1)["message"] == "g001: one tube"
    g = d.grain("g001")
    assert g["tubes"] == 1 and g["tubes_by"] == "you" and not any(r["code"] == "two_tubes" for r in g["check"])
    rv.act(None, "undo")
    assert d.grain("g001")["tubes"] == 2 and d.grain("g001")["tubes_by"] == "model"
    assert rv.act("g001", "confirm")["message"].endswith(", two tubes")
    g = d.grain("g001")
    assert g["tubes"] == 2 and g["tubes_by"] == "you" and not any(r["code"] == "two_tubes" for r in g["check"])
    assert rv.act("g002", "tubes", n=2)["message"] == "g002: two tubes"           # a person may say so of any grain
    with pytest.raises(Exception):
        rv.act("g001", "tubes", n=3)
    out = export_movie(d)
    rows = {r["grain"]: r for r in csv.DictReader(open(d.folder.results / "grains.csv"))}
    assert rows["g001"]["tubes"] == "2" and rows["g001"]["tubes_source"] == "reviewed"
    assert float(rows["g001"]["second_tube_final_um"]) == pytest.approx(0.5 * 1.5 * (N_BINS - 20), abs=0.1)
    assert rows["g003"]["tubes"] == "1" and rows["g003"]["second_tube_final_px"] == ""
    assert "Two tubes from one grain: 1 of" in (d.folder.results / "summary.txt").read_text() and out["files"]
    rv.act("g001", "revert")
    assert d.grain("g001")["tubes_by"] == "model"


def test_a_grain_checked_before_its_second_tube_was_found_is_asked_only_that(tmp_path):
    from tubetracker.app.corrections import Reviewer
    from tubetracker.app.model import RunData
    from tubetracker.app.runfolder import RunFolder
    run = make_run(tmp_path / "run", {"duration_s": FPB * N_BINS * 2.0})
    d = RunData(RunFolder(run))
    rv = Reviewer(d)
    rv.start(background=False)
    rv.act("g001", "confirm")
    assert d.grain("g001")["done"] and d.grain("g001")["tubes"] == 1
    pred = json.loads((run / "analysis" / "predictions.json").read_text())      # analysed again, by a later version
    g = pred["grains"][0]
    g["second_tube"] = {"by": "both", "exit_deg": 270.0, "from_frame": frame(20), "final_px": 30.0,
                        "length": {"frames": g["length"]["frames"], "px": [0.0 if b < 20 else 1.5 * (b - 19) for b in range(REF_START, N_BINS)]},
                        "routes": {"bins": [N_BINS - 1], "xy": [[[g["x"], g["y"] - 8.0 - k] for k in range(0, 40, 2)]]}}
    (run / "analysis" / "predictions.json").write_text(json.dumps(pred))
    d = RunData(RunFolder(run))
    rv = Reviewer(d)
    rv.start(background=False)                                                  # the person's checks, as kept
    g = d.grain("g001")
    assert g["review"]["state"] == "checked" and g["tubes"] == 2 and not g["done"]
    assert [r["code"] for r in g["check"]] == ["two_tubes"]
    rv.act("g001", "tubes", n=1)
    assert d.grain("g001")["done"] and d.grain("g001")["tubes"] == 1
