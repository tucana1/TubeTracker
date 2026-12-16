"""The build's check of the finished app, from the outside in: open the window on an empty folder, press "Try the
Example", wait for its analysis (the packaged worker), look at the movie, correct a grain, export.

    TubeTracker --selftest REPORT.json RUNS_FOLDER      (pictures of the window go beside the report)
"""
import json
import sys
import time
import traceback
from pathlib import Path

LIMIT = 30 * 60  # s


def window_check(args: list[str]) -> None:
    report, runs = Path(args[0]), Path(args[1])
    out = {"ok": False}
    started = time.time()

    def finish(frame=None):
        out["seconds"] = round(time.time() - started)
        report.write_text(json.dumps(out, indent=1), encoding="utf-8")
        if frame is not None:
            frame.Close(True)

    try:
        import wx
        from sparsetrack import follow, video
        from tubetracker.app import window
        app = wx.App(False)
        window.reveal = lambda path: None
        frame = window.open_window(window.parse_args(["--runs", str(runs)]))

        def guarded(fn):
            def call():
                try:
                    fn()
                except Exception:  # noqa: BLE001 - reported
                    out["error"] = traceback.format_exc()
                    finish(frame)
            return call

        def start():
            out["ffmpeg"] = video.FFMPEG
            frame.snapshot(report.with_name("start.png"))
            frame.on_example()
            wx.CallLater(1000, guarded(wait))

        def wait():
            job = frame.jobs.job_for(str(frame.folder.root))
            if frame.data is not None:
                return wx.CallLater(2000, guarded(look))
            if (job and job.state in ("failed", "cancelled")) or time.time() - started > LIMIT:
                raise RuntimeError("the analysis did not finish: " + json.dumps(job.to_json() if job else None))
            if "progress" not in out and time.time() - started > 20:
                out["progress"] = True
                frame.snapshot(report.with_name("progress.png"))
            wx.CallLater(1000, guarded(wait))

        def look():
            out["grains"], out["summary"] = len(frame.grains), frame.summary["line"]
            out["analysed_after_s"] = round(time.time() - started)
            frame.set_bin(frame.data.n_bins - 1)
            longest = max(frame.grains, key=lambda g: g["final"])
            frame.select(longest["id"], zoom=False)
            frame.on_action("confirm")
            wx.CallLater(1500, guarded(export))

        def export():
            frame.snapshot(report.with_name("movie.png"))
            frame.on_export()
            out["exported"] = sorted(p.name for p in frame.data.folder.results.iterdir())
            out["follower"] = follow.load(device="cpu") is not None
            out["ok"] = out["grains"] == 10 and {"grains.csv", "growth.csv"} <= set(out["exported"])
            finish(frame)

        wx.CallLater(1500, guarded(start))
        app.MainLoop()
    except Exception:  # noqa: BLE001
        out["error"] = traceback.format_exc()
        finish()
    sys.exit(0 if out["ok"] else 1)
