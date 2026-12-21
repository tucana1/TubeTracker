"""The window itself on a tiny synthetic analysis: open, look, check, correct, export (skipped without a display)."""

import os
from pathlib import Path
import sys
import time

import pytest

wx = pytest.importorskip("wx")

from app_fixture import make_run  # noqa: E402


@pytest.fixture(scope="module")
def app():
    if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
        pytest.skip("no display")
    a = wx.App.Get() or wx.App(False)
    if not wx.App.IsDisplayAvailable():
        pytest.skip("no display")
    yield a


def _yield(n=5):
    for _ in range(n):
        wx.GetApp().Yield(True)


def test_the_window_opens_an_analysis_and_takes_a_correction(app, tmp_path, monkeypatch):
    from tubetracker.app import window
    from tubetracker.app.window import MainFrame

    monkeypatch.setattr(window, "reveal", lambda path: None)  # no Finder windows from tests

    run = make_run(tmp_path / "runs" / "tiny", {"duration_s": 24000.0, "um_per_px": 0.5, "sample_id": "tiny"})
    frame = MainFrame(tmp_path / "runs")
    try:
        frame.Show()
        _yield()
        assert frame.start.IsShown() and frame.start.list.GetItemCount() == 1
        frame.open_path(str(run))
        frame.reviewer.wait(30)
        _yield()
        assert frame.movie.IsShown() and frame.data is not None and len(frame.grains) == 4
        assert "tiny" in frame.title.GetLabel() and "T50" in frame.line.GetLabel()
        frame.goto_check(1)
        assert frame.sel is not None and frame.side.gid.GetLabel() == frame.sel
        frame.select("g001", zoom=True)
        frame.set_bin(30)
        for mode in ("g", "h", "n"):
            frame.set_mode(mode)
        _yield()
        frame.snapshot(tmp_path / "window.png")
        assert (tmp_path / "window.png").stat().st_size > 1000
        frame.on_action("onset")
        assert frame._by_id["g001"]["onset"] == 30 and frame._by_id["g001"]["review"]["state"] == "corrected"
        frame.on_action("undo")
        assert frame._by_id["g001"]["onset"] == 10
        frame.set_tool("path")
        frame.on_click((68.0, 50.0), None)
        frame.on_click((98.0, 50.0), None)
        frame.finish_path()
        assert any(t["bin"] == 30 for t in frame._by_id["g001"]["human"])
        frame.on_results()
        _yield()
        assert frame.results_win.table.GetItemCount() == 4
        frame.on_export()
        assert (run / "results" / "grains.csv").exists()
        frame.close_movie()
        assert frame.start.IsShown()
    finally:
        frame.Destroy()
        _yield()


def test_a_drawn_tube_is_followed_on_and_the_window_shows_it(app, tmp_path, monkeypatch):
    pytest.importorskip("torch")
    from sparsetrack import follow
    from test_app_corrections import FakeFollower
    from tubetracker.app.window import MainFrame

    FakeFollower.runs = []
    monkeypatch.setattr(follow, "Follower", FakeFollower)
    run = make_run(tmp_path / "runs" / "tiny", {"duration_s": 24000.0, "um_per_px": 0.5, "sample_id": "tiny"})
    frame = MainFrame(tmp_path / "runs")
    try:
        frame.Show()
        frame.open_path(str(run))
        frame.reviewer.wait(30)
        _yield()
        frame.select("g001", zoom=True)
        frame.set_bin(20)
        frame.set_tool("path")
        frame.on_click((68.0, 50.0), None)
        frame.on_click((78.0, 50.0), None)                       # 10 px at bin 20 (the model: 22)
        frame.finish_path()
        assert "Following the tube on" in frame.notice_text[0]
        for th in list(frame.reviewer._carry_threads):
            th.join(20.0)
        _yield()
        g = frame._by_id["g001"]
        assert FakeFollower.runs == [(20, 39, 10.0)] and g["carried"][0]["from"] == 20
        assert g["L"][30] == pytest.approx(20.0) and "followed on" in frame.notice_text[0]
        frame.close_movie()
    finally:
        frame.Destroy()
        _yield()


def test_a_finished_analysis_opens_by_itself(app, tmp_path):
    """Analyse (here a stand-in worker that puts an analysis in place): progress shows, then the movie opens."""
    import time
    from tubetracker.app.window import MainFrame

    run = make_run(tmp_path / "runs" / "tiny", {"duration_s": 24000.0})
    (run / "analysis").rename(run / "ready")
    worker = tmp_path / "worker.py"
    worker.write_text(
        "import json, os, sys, time\n"
        "def emit(**k): print('@@ ' + json.dumps(k), flush=True)\n"
        "emit(phase='grains', label='Reading the grains', k=1, n=4); time.sleep(0.3)\n"
        f"os.rename({str(run / 'ready')!r}, {str(run / 'analysis')!r})\n"
        "emit(phase='done', label='Analysis complete')\n")
    frame = MainFrame(tmp_path / "runs")
    try:
        frame.jobs.command = lambda job: [sys.executable, "-u", str(worker)]
        frame.open_path(str(run))
        assert frame.analysis.IsShown() and frame.data is None
        frame.on_analyse()
        t0 = time.time()
        while frame.data is None and time.time() - t0 < 20:
            _yield(2)
            time.sleep(0.05)
        assert frame.data is not None and frame.movie.IsShown()
    finally:
        frame.Destroy()
        _yield()


def test_the_launcher_opens_the_window_on_an_analysis_folder(app, tmp_path):
    from tubetracker.app.window import open_window, parse_args

    run = make_run(tmp_path / "runs" / "tiny", {"duration_s": 24000.0})
    frame = open_window(parse_args(["--runs", str(tmp_path / "runs"), str(run)]))
    try:
        _yield(10)
        assert frame.data is not None and frame.movie.IsShown()
    finally:
        frame.Destroy()
        _yield()


def test_the_side_panel_shows_the_movie_until_a_grain_is_chosen_and_says_what_to_do(app, tmp_path, monkeypatch):
    from tubetracker.app import window
    from tubetracker.app.window import MainFrame

    monkeypatch.setattr(window, "reveal", lambda path: None)
    run = make_run(tmp_path / "runs" / "tiny", {"duration_s": 24000.0, "sample_id": "tiny"})
    frame = MainFrame(tmp_path / "runs")
    try:
        frame.Show()
        frame.open_path(str(run))
        frame.reviewer.wait(30)
        _yield()
        frame.update_side()
        side = frame.side
        assert frame.sel is None and side.overview.IsShown() and not side.grain_panel.IsShown()
        assert side.overview.vals["grains"].GetLabel().startswith("4") and "of" in frame.time_label.GetLabel()
        frame.goto_check(1)
        assert side.grain_panel.IsShown() and not side.overview.IsShown() and side._reason_rows
        menu = frame.grain_menu()  # right-click on a grain
        assert menu.GetMenuItemCount() > 10
        menu.Destroy()
        frame.set_tool("tip")
        assert side.buttons["tip"].GetValue() and "tip" in frame.tool_hint()
        frame.set_tool(None)
        assert not side.buttons["tip"].GetValue()
        frame.on_click((5.0, 155.0), None)  # an empty place on the movie
        assert frame.sel is None and side.overview.IsShown()
        frame.goto_check(1)
        first = side.nav_label.GetLabel()
        frame.on_action("confirm")
        time.sleep(0.4)  # Confirm moves on to the next check by itself, 250 ms later (asking again raced it)
        _yield()
        assert first.startswith("Check 1 of") and side.nav_label.GetLabel().startswith("Check 2 of")
        frame.select("g001")
        frame.set_bin(30)
        frame.on_action("path")
        frame.on_click((68.0, 50.0), None)
        frame.on_click((90.0, 50.0), None)
        frame.on_action("path")  # D again: saved as Enter would
        assert frame.tool is None and any(t["bin"] == 30 for t in frame._by_id["g001"]["human"])
        frame.deselect()  # Esc
        assert frame.sel is None and side.overview.IsShown()
        frame.on_help()
        _yield()
        assert frame.help_win is not None and frame.help_win.IsShown()
        frame.help_win.show("corrections")
        frame.help_win.Close()
        _yield()
        assert frame.help_win is None
        frame.on_results()
        _yield()
        assert not frame.results_win.show_folder.IsEnabled()
        frame.on_export()
        assert frame.results_win.show_folder.IsEnabled()
        from tubetracker.app.dialogs import CompareFrame
        cmp = CompareFrame(frame, frame, [{"folder": str(run), "analysed": True, "sample_id": "tiny", "movie": "tiny",
                                           "genotype": "", "replicate": ""}])
        assert cmp.table.GetItemCount() == 1 and cmp.table.GetItemText(0, 9).endswith("of 4")  # checked, as shown
        frame.on_export_compare(cmp.chosen(), [cmp._rows[f] for f in cmp.chosen()])  # written as shown
        lines = (tmp_path / "runs" / "summary" / "summary.csv").read_text().splitlines()
        assert lines[0].startswith("movie,sample_id") and lines[1].startswith("tiny,tiny")
        assert (tmp_path / "runs" / "summary" / "summary.png").stat().st_size > 1000
        cmp.Destroy()
    finally:
        frame.Destroy()
        _yield()


def test_several_movies_opened_at_once_are_asked_about_once_and_queued(app, tmp_path, monkeypatch):
    """Three movies dropped together, one of them analysed before: one settings question for the other two, each
    with its own sample ID from its name, both queued; the list of movies shows them."""
    import json
    import shutil
    from tubetracker.app import dialogs, window
    from tubetracker.app.runfolder import RunFolder, folder_for
    from tubetracker.app.window import MainFrame

    example = window.example_movie()
    if example is None or not example.exists():
        pytest.skip("no example movie")
    movies = [tmp_path / "in" / f"{n}.mp4" for n in ("col0_rep1", "col0_rep2", "old")]
    movies[0].parent.mkdir()
    for m in movies:
        shutil.copy(example, m)
    runs = tmp_path / "runs"
    done = make_run(runs / "old", {"duration_s": 24000.0})          # "old" has an analysis already
    setup = json.loads((done / "setup.json").read_text())
    (done / "setup.json").write_text(json.dumps({**setup, "movie": str(movies[2].resolve()),
                                                 "movie_size": movies[2].stat().st_size}))
    asked = []

    def show(dlg):
        asked.append(dlg)
        dlg.hours.SetValue("4")
        dlg.um.SetValue("0.5")
        dlg.fields["genotype"].SetValue("Col-0")
        return wx.ID_OK

    monkeypatch.setattr(dialogs.SetupDialog, "ShowModal", show)
    frame = MainFrame(runs)
    try:
        submitted = []
        monkeypatch.setattr(frame.jobs, "submit", lambda folder, movie, name, flat=True: submitted.append((folder, movie)))
        frame.open_paths([str(m) for m in movies])
        _yield()
        assert len(asked) == 1 and set(asked[0].fields) == {"genotype"}
        assert [Path(f).name for f, _ in submitted] == ["col0_rep1", "col0_rep2"]
        for m in movies[:2]:
            s = folder_for(m, runs).load_setup()
            assert s["setup_done"] and s["duration_s"] == 4 * 3600 and s["um_per_px"] == 0.5 and s["genotype"] == "Col-0"
            assert s["sample_id"] == m.stem and s["n_frames"] > 0 and s["movie"] == str(m.resolve())
        assert RunFolder(done).load_setup()["duration_s"] == 24000.0  # the one analysed before: as it was
        assert frame.start.IsShown() and frame.folder is None and "2 movies queued" in frame.GetStatusBar().GetStatusText()
        asked.clear()
        frame.open_paths([str(movies[2]), str(tmp_path / "in")])     # one movie among them: opened as one is
        assert not asked and frame.folder is not None and frame.folder.root == done
    finally:
        frame.Destroy()
        _yield()
