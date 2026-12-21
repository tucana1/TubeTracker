"""TubeTracker's main window and ``main``.

One window: the start screen (open a movie, or one analysed before), a movie's analysis in progress, or the movie
itself (the field with every grain and tube drawn on it, the timeline of events, and the side panel for checking
and correcting grains). The analysis runs in a child process the window starts and follows (``jobs``); nothing
else has to be opened.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import wx
import wx.adv
import wx.svg

from sparsetrack.render import GROWTH_LAG

from . import theme
from .canvas import FieldCanvas
from .charts import Drawn, Timeline
from .corrections import Reviewer, ReviewError
from .dialogs import CompareFrame, ResultsFrame, SetupDialog, ShortcutsDialog
from .guide import HelpFrame
from .jobs import JobManager
from .overlay import EMERGED, MIN_TUBE_PX, needs_check, pos_at, state_at, tube_at
from .panels import AnalysisPanel, SidePanel, StartPanel, bg
from .runfolder import DEFAULT_RUNS_ROOT, MOVIE_SUFFIXES, RunFolder, find_runs, folder_for, is_movie, \
    load_prefs, looks_like_run, movie_frame_count, sample_name, save_prefs
from .system import FILE_MANAGER, FROZEN, MAC, REPO, keys, reveal, working_dir

ICON = Path(__file__).with_name("icon.svg")
DOWNLOAD = "https://github.com/tucana1/TubeTracker/releases/latest"
EXAMPLE_SETUP = {"duration_s": 6 * 3600.0, "um_per_px": 0.65, "sample_id": "Example", "notes": "Computer-drawn."}
MODES = (("n", "Movie"), ("h", "Contrast"), ("g", "Growth"))


def example_movie() -> Path | None:
    """The computer-drawn movie to try the app on (``packaging/make_example.py``); None where there is none."""
    movie = (Path(sys._MEIPASS) if FROZEN else REPO / "packaging") / "example" / "Example_movie.mp4"
    return movie if movie.exists() else None


class Legend(Drawn):
    """What the marks on the movie mean, right-aligned; on a narrow window the last entries are left out (Help has
    them all)."""

    ITEMS = (("germinated", "germinated"), ("notyet", "not yet"), ("never", "never"), ("lost", "lost"),
             ("excluded", "excluded"), ("tube", "tube"), ("tip", "tip"), ("check", "to check"),
             ("unobservable", "not readable"))

    def __init__(self, parent):
        super().__init__(parent, size=(-1, 22))
        self.SetMinSize((40, 22))
        self.SetBackgroundColour(theme.panel_bg())
        self.SetToolTip("What the marks on the movie mean (Help, F1, says more)")

    def _mark(self, gc, key, x, y):
        """Draw one entry's mark at x; returns its width."""
        if key == "tube":
            gc.SetPen(theme.pen(theme.TUBE, 3))
            gc.StrokeLine(x, y, x + 14, y)
            return 14
        if key == "tip":
            gc.SetPen(wx.TRANSPARENT_PEN)
            gc.SetBrush(wx.Brush(theme.colour(theme.TIP)))
            gc.DrawEllipse(x, y - 4, 8, 8)
            return 8
        if key == "check":  # the canvas' to-check diamond
            mark = gc.CreatePath()
            mark.MoveToPoint(x + 5, y - 5)
            mark.AddLineToPoint(x + 10, y)
            mark.AddLineToPoint(x + 5, y + 5)
            mark.AddLineToPoint(x, y)
            mark.CloseSubpath()
            gc.SetPen(wx.TRANSPARENT_PEN)
            gc.SetBrush(wx.Brush(theme.colour(theme.CHECK)))
            gc.FillPath(mark)
            return 10
        style = wx.PENSTYLE_SHORT_DASH if key in theme.DASHED else wx.PENSTYLE_SOLID
        gc.SetBrush(wx.TRANSPARENT_BRUSH)
        gc.SetPen(theme.pen((60, 60, 60), 4))
        gc.DrawEllipse(x, y - 5, 10, 10)
        gc.SetPen(theme.pen(theme.STATE[key], 2, style))
        gc.DrawEllipse(x, y - 5, 10, 10)
        return 10

    def _paint(self, e):
        dc = wx.PaintDC(self)
        dc.SetBackground(wx.Brush(theme.panel_bg()))
        dc.Clear()
        gc = wx.GraphicsContext.Create(dc)
        w, h = self.GetClientSize()
        y = h / 2
        gc.SetFont(theme.font(10), wx.SystemSettings.GetColour(wx.SYS_COLOUR_WINDOWTEXT))
        widths = [{"tube": 14, "tip": 8}.get(key, 10) + 4 + gc.GetTextExtent(name)[0] + 12 for key, name in self.ITEMS]
        n = len(self.ITEMS)
        while n and sum(widths[:n]) > w - 4:
            n -= 1
        x = w - 4 - sum(widths[:n]) + 12
        for (key, name), width in zip(self.ITEMS[:n], widths[:n]):
            mw = self._mark(gc, key, x, y)
            gc.DrawText(name, x + mw + 4, y - gc.GetTextExtent(name)[1] / 2)
            x += width


class Drop(wx.FileDropTarget):
    """A movie or analysis folder dropped on the window opens."""

    def __init__(self, ctl):
        super().__init__()
        self.ctl = ctl

    def OnDropFiles(self, x, y, names):
        if names:
            wx.CallAfter(self.ctl.open_paths, list(names))
        return True


class MainFrame(wx.Frame):
    def __init__(self, runs_root: str | Path = DEFAULT_RUNS_ROOT):
        super().__init__(None, title="TubeTracker", size=(1440, 900))
        self.runs_root = Path(runs_root).expanduser().resolve()
        self.jobs = JobManager(on_finish=lambda job: wx.CallAfter(self._job_finished, job))
        self.folder = self.data = self.frames = self.reviewer = None
        self.grains, self.events, self.checks = [], [], []
        self.population = self.summary = None
        self.b, self.mode, self.sel = 0, "n", None
        self.overlays = {"grains": True, "tubes": True, "names": True}
        self.tool, self.path_pts = None, []
        self.speed = 8
        self.results_win = self.help_win = None
        self.notice_text, self._notice_id = None, 0
        self.pool = ThreadPoolExecutor(max_workers=2)
        self._pending_prefetch = set()
        self._icons = None
        self.has_example = example_movie() is not None
        self.SetMinSize((1100, 700))
        self.SetIcons(self.icons())
        self._menus()
        self.root = bg(wx.Panel(self))
        self.start = StartPanel(self.root, self)
        self.analysis = AnalysisPanel(self.root, self)
        self.movie = self._movie_panel(self.root)
        s = wx.BoxSizer(wx.VERTICAL)
        for p in (self.start, self.analysis, self.movie):
            s.Add(p, 1, wx.EXPAND)
        self.root.SetSizer(s)
        self.CreateStatusBar(2)
        self.SetStatusWidths([-3, -2])
        for win in (self.root, self.start, self.start.list, self.analysis, self.canvas):
            win.SetDropTarget(Drop(self))
        self._restore_geometry()
        self.poll = wx.Timer(self)
        self.player = wx.Timer(self)
        self.Bind(wx.EVT_TIMER, lambda e: self._poll(), self.poll)
        self.Bind(wx.EVT_TIMER, lambda e: self._tick(), self.player)
        self.Bind(wx.EVT_CHAR_HOOK, self._on_key)
        self.Bind(wx.EVT_SIZE, lambda e: (self._fit_warn() if self.data is not None else None, e.Skip()))
        self.Bind(wx.EVT_CLOSE, self._on_close)
        self.show_start()
        self.poll.Start(600)

    # ================================================================ building
    def icons(self) -> wx.IconBundle:
        if self._icons is None:
            self._icons = wx.IconBundle()
            for size in (16, 32, 64, 128, 256):
                bmp = self.icon_bitmap(size)
                if bmp:
                    icon = wx.Icon()
                    icon.CopyFromBitmap(bmp)
                    self._icons.AddIcon(icon)
        return self._icons

    @staticmethod
    def icon_bitmap(size: int):
        try:
            return wx.svg.SVGimage.CreateFromFile(str(ICON)).ConvertToScaledBitmap((size, size))
        except Exception:  # noqa: BLE001 - no icon is better than no window
            return None

    def _menus(self):
        mb = wx.MenuBar()
        self._items = {}

        def add(menu, key, label, handler, kind=wx.ITEM_NORMAL):
            item = menu.Append(wx.ID_ANY, label, kind=kind)
            self.Bind(wx.EVT_MENU, lambda e: handler(), item)
            self._items[key] = item
            return item

        f = wx.Menu()
        add(f, "open", "Open Movie...\tCtrl+O", self.on_open_movie)
        add(f, "open_folder", "Open Analysis Folder...\tCtrl+Shift+O", self.on_open_folder)
        add(f, "close", "Close Movie\tCtrl+W", self.close_movie)
        add(f, "finder", f"Show in {FILE_MANAGER}", lambda: reveal(self.folder.root) if self.folder else None)
        f.AppendSeparator()
        add(f, "results", "Results...\tCtrl+R", self.on_results)
        add(f, "export", "Export Results\tCtrl+E", self.on_export)
        add(f, "compare", "Compare Movies...", self.on_compare)
        f.AppendSeparator()
        quit_ = f.Append(wx.ID_EXIT, "Quit TubeTracker\tCtrl+Q")
        self.Bind(wx.EVT_MENU, lambda e: self.Close(), quit_)
        mb.Append(f, "File")
        m = wx.Menu()
        add(m, "settings", "Settings...\tCtrl+,", self.on_settings)
        add(m, "analyse", "Analyse Again...", self.on_analyse_again)
        add(m, "cancel", "Cancel Analysis", self.on_cancel_analysis)
        mb.Append(m, "Movie")
        v = wx.Menu()
        for key, name in MODES:
            add(v, f"mode_{key}", name, lambda k=key: self.set_mode(k), wx.ITEM_RADIO)
        v.AppendSeparator()
        add(v, "cycle", "Next View (C)", lambda: self.set_mode({"n": "h", "h": "g", "g": "n"}[self.mode]))
        v.AppendSeparator()
        for key, name in (("grains", "Grains"), ("tubes", "Tubes"), ("names", "Names (I)")):
            it = add(v, f"ov_{key}", name, lambda k=key: self.toggle_overlay(k), wx.ITEM_CHECK)
            it.Check(True)
        v.AppendSeparator()
        add(v, "fit", "Fit Field (F)", self.fit)
        add(v, "zoomgrain", "Zoom to Grain (Z)", self.zoom_to_selected)
        add(v, "zin", "Zoom In\tCtrl+=", lambda: self.canvas.zoom_at(1.4))
        add(v, "zout", "Zoom Out\tCtrl+-", lambda: self.canvas.zoom_at(1 / 1.4))
        mb.Append(v, "View")
        g = wx.Menu()
        add(g, "play", "Play / Pause (Space)", self.toggle_play)
        add(g, "nextcheck", "Next Check (N)", lambda: self.goto_check(1))
        add(g, "prevcheck", "Previous Check (P)", lambda: self.goto_check(-1))
        add(g, "nextgrain", "Next Grain (])", lambda: self.step_grain(1))
        add(g, "prevgrain", "Previous Grain ([)", lambda: self.step_grain(-1))
        add(g, "first", "First Time (Home)", lambda: self.set_bin(0))
        add(g, "last", "Last Time (End)", lambda: self.set_bin(self.data.n_bins - 1) if self.data else None)
        mb.Append(g, "Go")
        c = wx.Menu()
        add(c, "confirm", "Confirm (Enter)", lambda: self.on_action("confirm"))
        add(c, "onset", "Onset Here (O)", lambda: self.on_action("onset"))
        add(c, "no_onset", "Never Germinated (Shift-O)", lambda: self.on_action("no_onset"))
        add(c, "tip", "Set Tip (T)", lambda: self.on_action("tip"))
        add(c, "path", "Draw Tube (D)", lambda: self.on_action("path"))
        add(c, "no_tube", "No Tube Here", lambda: self.on_action("no_tube"))
        add(c, "two_tubes", "Two Tubes / One (2)", lambda: self.on_action("two_tubes"))
        add(c, "burst", "Burst or Gone Here (B)", lambda: self.on_action("burst"))
        c.AppendSeparator()
        add(c, "not_a_grain", "Not a Grain (X)", lambda: self.on_action("not_a_grain"))
        add(c, "clump", "Clump (K)", lambda: self.on_action("clump"))
        add(c, "include", "Include Again", lambda: self.on_action("include"))
        c.AppendSeparator()
        add(c, "undo", "Undo\tCtrl+Z", lambda: self.on_action("undo"))
        add(c, "revert", "Back to Model's Answer (U)", lambda: self.on_action("revert"))
        mb.Append(c, "Grain")
        if not FROZEN:  # the packaged app carries SparseTrack only
            t = wx.Menu()
            add(t, "legacy", "Old Manual Pipeline...", self.on_legacy)
            mb.Append(t, "Tools")
        h = wx.Menu()
        add(h, "help", "TubeTracker Help\tF1", self.on_help)
        add(h, "keys", "Keyboard Shortcuts", lambda: ShortcutsDialog(self).ShowModal())
        add(h, "latest", "Get the Latest Version...", lambda: webbrowser.open(DOWNLOAD))
        about = h.Append(wx.ID_ABOUT, "About TubeTracker")
        self.Bind(wx.EVT_MENU, lambda e: self.on_about(), about)
        mb.Append(h, "Help")
        self.SetMenuBar(mb)

    def _movie_panel(self, parent):
        p = bg(wx.Panel(parent))
        outer = wx.BoxSizer(wx.VERTICAL)
        head = wx.BoxSizer(wx.HORIZONTAL)
        self.title = wx.StaticText(p, label="")
        self.title.SetFont(theme.font(14, bold=True))
        head.Add(self.title, 0, wx.ALIGN_CENTER_VERTICAL)
        self.line = wx.StaticText(p, label="", style=wx.ST_ELLIPSIZE_END)
        self.line.SetMinSize((120, -1))
        self.line.SetForegroundColour(theme.muted_fg())
        head.Add(self.line, 1, wx.LEFT | wx.ALIGN_CENTER_VERTICAL, 16)
        self.warn = wx.StaticText(p, label="", style=wx.ST_ELLIPSIZE_END)
        self.warn.SetForegroundColour(theme.colour(theme.readable(theme.WARN_TEXT, theme.rgb(theme.panel_bg()))))
        head.Add(self.warn, 0, wx.LEFT | wx.ALIGN_CENTER_VERTICAL, 16)
        outer.Add(head, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.TOP, 10)
        body = wx.BoxSizer(wx.HORIZONTAL)
        stage = wx.BoxSizer(wx.VERTICAL)
        bar = wx.BoxSizer(wx.HORIZONTAL)
        self.mode_btns = {}
        for i, (key, name) in enumerate(MODES):
            rb = wx.RadioButton(p, label=name, style=wx.RB_GROUP if i == 0 else 0)
            rb.Bind(wx.EVT_RADIOBUTTON, lambda e, k=key: self.set_mode(k))
            bar.Add(rb, 0, wx.RIGHT | wx.ALIGN_CENTER_VERTICAL, 10)
            self.mode_btns[key] = rb
        self.mode_btns["n"].SetToolTip("The movie itself (each time step averages a stretch of frames)")
        self.mode_btns["h"].SetToolTip("Stretched about the background grey so faint tubes show")
        bar.AddSpacer(12)
        self.ov_boxes = {}
        for key, name, tip in (("tubes", "Tubes", "Draw the tubes (off: the movie as it is under them)"),
                               ("names", "Names", "The grains' names (I)")):
            cb = wx.CheckBox(p, label=name)
            cb.SetToolTip(tip)
            cb.SetValue(True)
            cb.Bind(wx.EVT_CHECKBOX, lambda e, k=key: self.toggle_overlay(k))
            bar.Add(cb, 0, wx.RIGHT | wx.ALIGN_CENTER_VERTICAL, 10)
            self.ov_boxes[key] = cb
        bar.AddSpacer(12)
        fit = wx.Button(p, label="Fit", style=wx.BU_EXACTFIT)
        fit.SetToolTip("Show the whole field (F)")
        fit.Bind(wx.EVT_BUTTON, lambda e: self.fit())
        bar.Add(fit, 0, wx.ALIGN_CENTER_VERTICAL)
        self.zoom_label = wx.StaticText(p, label="", size=(48, -1))
        self.zoom_label.SetForegroundColour(theme.muted_fg())
        bar.Add(self.zoom_label, 0, wx.LEFT | wx.ALIGN_CENTER_VERTICAL, 8)
        bar.Add(Legend(p), 1, wx.ALIGN_CENTER_VERTICAL | wx.LEFT, 8)
        stage.Add(bar, 0, wx.EXPAND | wx.ALL, 6)
        self.canvas = FieldCanvas(p, self)
        stage.Add(self.canvas, 1, wx.EXPAND)
        tr = wx.BoxSizer(wx.HORIZONTAL)
        self.play_btn = wx.Button(p, label="Play")
        self.play_btn.Bind(wx.EVT_BUTTON, lambda e: self.toggle_play())
        tr.Add(self.play_btn, 0, wx.ALIGN_CENTER_VERTICAL)
        self.slider = wx.Slider(p, minValue=0, maxValue=1, value=0)
        self.slider.Bind(wx.EVT_SLIDER, lambda e: self.set_bin(self.slider.GetValue()))
        tr.Add(self.slider, 1, wx.LEFT | wx.RIGHT | wx.ALIGN_CENTER_VERTICAL, 8)
        self.time_label = wx.StaticText(p, label="", size=(190, -1))
        tr.Add(self.time_label, 0, wx.ALIGN_CENTER_VERTICAL)
        stage.Add(tr, 0, wx.EXPAND | wx.ALL, 6)
        self.timeline = Timeline(p, self)
        stage.Add(self.timeline, 0, wx.EXPAND)
        body.Add(stage, 1, wx.EXPAND)
        self.side = SidePanel(p, self)
        body.Add(self.side, 0, wx.EXPAND)
        outer.Add(body, 1, wx.EXPAND | wx.TOP, 6)
        p.SetSizer(outer)
        return p

    # ================================================================ screens
    def _show(self, which):
        for p in (self.start, self.analysis, self.movie):
            p.Show(p is which)
        self.root.Layout()
        on_movie = which is self.movie
        for key in ("close", "results", "export", "settings", "analyse", "cycle", "fit", "zoomgrain", "zin", "zout",
                    "play", "nextcheck", "prevcheck", "nextgrain", "prevgrain", "first", "last", "confirm", "onset",
                    "no_onset", "tip", "path", "no_tube", "two_tubes", "burst", "not_a_grain", "clump", "include", "undo", "revert",
                    "mode_n", "mode_h", "mode_g", "ov_grains", "ov_tubes", "ov_names"):
            self._items[key].Enable(on_movie)
        self._items["close"].Enable(which is not self.start)
        self._items["finder"].Enable(which is not self.start)
        self._items["settings"].Enable(which is not self.start)
        self._items["cancel"].Enable(False)

    def show_start(self):
        self.stop_play()
        self.SetTitle("TubeTracker")
        self.start.refresh([f.listing() for f in find_runs(self.runs_root)], self.jobs.status(), str(self.runs_root))
        self._show(self.start)

    def close_movie(self):
        self.stop_play()
        self.folder = self.data = self.frames = self.reviewer = None
        self.grains, self.sel, self.tool = [], None, None
        if self.results_win:
            self.results_win.Destroy()
            self.results_win = None
        self.show_start()

    # ================================================================ opening
    def on_open_movie(self):
        wild = "Movies|" + ";".join(f"*{s}" for s in MOVIE_SUFFIXES) + "|All files|*"
        with wx.FileDialog(self, "Open Movie", wildcard=wild,
                           style=wx.FD_OPEN | wx.FD_FILE_MUST_EXIST | wx.FD_MULTIPLE) as dlg:
            if dlg.ShowModal() == wx.ID_OK:
                self.open_paths(dlg.GetPaths())

    def on_open_folder(self):
        with wx.DirDialog(self, "Open Analysis Folder", defaultPath=str(self.runs_root),
                          style=wx.DD_DIR_MUST_EXIST) as dlg:
            if dlg.ShowModal() == wx.ID_OK:
                self.open_path(dlg.GetPath())

    def on_example(self):
        """The example movie, set up and analysed without a question asked."""
        movie = example_movie()
        folder = folder_for(movie, self.runs_root)
        if not folder.is_setup():
            folder.save_setup({"movie": str(movie), "movie_name": "Example", "movie_size": movie.stat().st_size,
                               "n_frames": movie_frame_count(movie), **EXAMPLE_SETUP, "setup_done": True})
        self.open_path(movie)
        if not folder.has_analysis() and not self._busy(folder):
            self.on_analyse()

    def open_paths(self, paths):
        """One movie or folder opens. Several movies at once (chosen together, or dropped together) are asked about
        once and queued: those not analysed yet are analysed one after the other, and the list of movies shows how
        far each is."""
        paths = [Path(p).expanduser() for p in paths]
        if len(paths) == 1:
            return self.open_path(paths[0])
        movies = [p for p in paths if p.is_file() and is_movie(p)]
        if not movies:
            return self.error("Several things were opened at once, and none of them is a movie.")
        if len(movies) == 1:
            return self.open_path(movies[0])
        wx.BeginBusyCursor()
        try:
            folders = [(p, folder_for(p, self.runs_root)) for p in movies]
            new = [(p, f) for p, f in folders if not f.has_analysis() and not self._busy(f)]
            for p, f in new:
                setup = f.load_setup()
                if setup.get("movie") != str(p.resolve()) or not setup.get("n_frames"):
                    f.save_setup({"movie": str(p.resolve()), "movie_name": p.name, "movie_size": p.stat().st_size,
                                  "n_frames": f.n_frames() or setup.get("n_frames") or movie_frame_count(p)})
        finally:
            wx.EndBusyCursor()
        if not new:
            self.close_movie()
            return self.status(f"All {len(movies)} movies are analysed already, or being analysed: they are in the list.")
        dlg = SetupDialog(self, f"{len(new)} movies", None, {}, load_prefs(self.runs_root), prepared=False, analyse=True,
                          batch=[p.name for p, _ in new])
        try:
            if dlg.ShowModal() != wx.ID_OK:
                return
            values = dlg.values()
            try:
                for p, f in new:
                    setup = f.apply_setup({**values, "sample_id": f.load_setup().get("sample_id") or sample_name(p.name)})
            except ValueError as exc:
                return self.error(str(exc))
            save_prefs(self.runs_root, um_per_px=setup.get("um_per_px"))
            for p, f in new:
                self.jobs.submit(str(f.root), str(p), f.movie_name(), bool(setup.get("flatfield", True)))
        finally:
            dlg.Destroy()
        self.close_movie()
        skipped = len(movies) - len(new)
        self.status(f"{len(new)} movies queued: analysed one after the other" +
                    (f" ({skipped} analysed already)" if skipped else "") + ". Double-click one to see how far it is.")

    def open_path(self, path):
        p = Path(path).expanduser()
        if not p.exists():
            return self.error(f"Not found: {p}")
        if p.is_file() and not is_movie(p) and p.name != "predictions.json":
            return self.error(f"Not a movie: {p.name}")
        folder = folder_for(p, self.runs_root)
        if p.is_dir() and not looks_like_run(folder.root) and not folder.has_analysis():
            return self.error(f"Not an analysis folder: {p}")
        if p.is_file() and is_movie(p):
            setup = folder.load_setup()
            if setup.get("movie") != str(p.resolve()) or not setup.get("n_frames"):
                folder.save_setup({"movie": str(p.resolve()), "movie_name": p.name, "movie_size": p.stat().st_size,
                                   "n_frames": folder.n_frames() or setup.get("n_frames") or movie_frame_count(p)})
        self.close_movie()
        self.folder = folder
        if folder.has_analysis():
            self.load_run(folder)
            if not folder.is_setup():
                wx.CallAfter(self.on_settings)
        else:
            self.show_analysis()
            if not folder.is_setup():
                wx.CallAfter(self.on_settings, True)

    def load_run(self, folder: RunFolder):
        from .imaging import FrameSource
        from .model import RunData

        wx.BeginBusyCursor()
        try:
            self.folder = folder
            self.data = RunData(folder)
            self.frames = FrameSource(folder.cache)
            self.reviewer = Reviewer(self.data, follow_on=True)
            self.reviewer.on_carried = lambda gid, msg, r=self.reviewer: wx.CallAfter(self._carried, r, gid, msg)
            self.reviewer.start(background=True)
        except Exception as exc:  # noqa: BLE001 - a broken folder must not take the window down
            self.data = None
            self.error(f"Could not open {folder.root}: {exc}")
            self.show_start()
            return
        finally:
            wx.EndBusyCursor()
        d = self.data
        self.recompute()
        self.b = self.population["t50_bin"] if self.population["t50_bin"] is not None else d.n_bins // 2
        self.slider.SetRange(0, d.n_bins - 1)
        self.sel = None
        self._show(self.movie)
        self.canvas.fit_view()
        self.update_all()
        self.status("Opened " + folder.movie_name())

    def show_analysis(self):
        self.SetTitle(f"TubeTracker: {self.folder.movie_name()}")
        job = self.jobs.job_for(str(self.folder.root))
        self.analysis.show(self.folder.movie_name(), job.to_json() if job else None)
        self._show(self.analysis)
        self._items["cancel"].Enable(bool(job) and job.state in ("running", "queued"))

    # ================================================================ settings and analysis
    def on_settings(self, analyse_after: bool = False):
        f = self.folder
        if f is None:
            return
        analysed = f.has_analysis()
        dlg = SetupDialog(self, f.movie_name(), f.n_frames(), f.load_setup(), load_prefs(self.runs_root),
                          prepared=f.has_cache(), analyse=not analysed and not self._busy(f))
        if dlg.ShowModal() == wx.ID_OK:
            try:
                setup = f.apply_setup(dlg.values())
            except ValueError as exc:
                dlg.Destroy()
                return self.error(str(exc))
            save_prefs(self.runs_root, um_per_px=setup.get("um_per_px"))
            if self.data is not None:
                with self.reviewer.lock:
                    self.data.set_units(setup)
                self.recompute()
                self.update_all()
            elif not analysed:
                self.on_analyse()
        dlg.Destroy()

    def _busy(self, folder) -> bool:
        job = self.jobs.job_for(str(folder.root))
        return bool(job) and job.state in ("running", "queued")

    def on_analyse(self):
        f = self.folder
        movie = f.movie_path()
        if not f.has_cache() and not (movie and movie.exists()):
            return self.error(f"The movie is not at {movie} any more. Open it from where it is now.")
        setup = f.load_setup()
        self.jobs.submit(str(f.root), str(movie) if movie and movie.exists() else None, f.movie_name(),
                         bool(setup.get("flatfield", True)))
        if self.data is None:
            self.show_analysis()

    def on_analyse_again(self):
        if self.folder is None:
            return
        if wx.MessageBox("Analyse this movie again? The current analysis and your checks are kept in its "
                         "'earlier' folder; the new analysis starts unchecked.", "Analyse Again",
                         wx.OK | wx.CANCEL | wx.ICON_QUESTION, self) != wx.OK:
            return
        folder = self.folder
        self.close_movie()
        self.folder = folder
        self.on_analyse()
        self.show_analysis()

    def on_cancel_analysis(self):
        job = self.jobs.job_for(str(self.folder.root)) if self.folder else None
        if job and job.state in ("running", "queued"):
            self.jobs.cancel(job.id)

    def _job_finished(self, job):
        if self.folder is not None and str(self.folder.root) == job.folder and self.data is None:
            if job.state == "done":
                self.load_run(RunFolder(job.folder))
            else:
                self.show_analysis()
        if self.start.IsShown():
            self.show_start()
        word = {"done": "finished", "failed": "failed", "cancelled": "cancelled"}.get(job.state, job.state)
        self.status(f"Analysis of {job.name} {word}", 1)
        if job.state in ("done", "failed") and self.IsShown() and not self.IsActive():  # said outside the window too
            try:
                wx.adv.NotificationMessage("TubeTracker", f"The analysis of {job.name} {word}.", self).Show()
                self.RequestUserAttention()
            except Exception:  # noqa: BLE001 - cosmetic
                pass

    def _poll(self):
        st = self.jobs.status()
        run = next((j for j in st["active"] if j["state"] == "running"), None)
        if run:
            prog = f"grain {run['k']} of {run['n']}" if run["phase"] == "grains" and run["n"] else run["label"]
            self.status(f"Analysing {run['name']}: {prog}", 1)
        if self.analysis.IsShown() and self.folder is not None:
            job = self.jobs.job_for(str(self.folder.root))
            self.analysis.show(self.folder.movie_name(), job.to_json() if job else None)
            self._items["cancel"].Enable(bool(job) and job.state in ("running", "queued"))
        if self.start.IsShown() and st["active"]:
            self.start.refresh([f.listing() for f in find_runs(self.runs_root)], st, str(self.runs_root))
        if self.reviewer is not None and not getattr(self, "_review_seen", False) and \
                (self.reviewer.ready() or self.reviewer.error):
            self._review_seen = True
            self.recompute()
            self.update_side()
            if self.reviewer.error:
                self.status(f"Corrections unavailable: {self.reviewer.error}")

    # ================================================================ state
    def recompute(self):
        d = self.data
        lock = self.reviewer.lock if self.reviewer else None
        if lock:
            lock.acquire()
        try:
            self.grains = d.grains()
            self.population = d.population(self.grains)
            self.events = d.events(self.grains, self.population)
            self.checks = d.checks(self.grains)
            self.summary = d.summary(self.grains, self.population)
        finally:
            if lock:
                lock.release()
        self._by_id = {g["id"]: g for g in self.grains}

    def selected(self):
        return self._by_id.get(self.sel) if self.sel and self.data else None

    def update_all(self):
        d = self.data
        s = d.setup
        name = s.get("sample_id") or self.folder.name
        self.SetTitle(f"TubeTracker: {name}")
        self.title.SetLabel("  ".join(x for x in (name, s.get("genotype"), f"rep {s['replicate']}" if s.get("replicate")
                                                  else "") if x))
        self.line.SetLabel(self.summary["line"])
        self.line.SetToolTip(self.summary.get("detail") or "")
        warns = d.warnings()
        if not d.units.timed:
            warns.insert(0, {"text": "times in frames", "detail": keys(
                "Give the real time the recording took in Settings (Cmd-,) to see times in minutes.")})
        self.warn.SetLabel("  ·  ".join(w["text"] for w in warns))
        self._fit_warn()
        self.warn.SetToolTip("\n\n".join(w.get("detail") or w["text"] for w in warns))
        lag = d.units.minutes(GROWTH_LAG * d.fpb)
        self.mode_btns["g"].SetToolTip(f"What changed over the last {f'{lag:.0f} min' if lag else f'{GROWTH_LAG} time steps'}"
                                       f": new tube shows dark, so growing tips stand out (G)")
        for key, rb in self.mode_btns.items():
            rb.SetValue(key == self.mode)
        self.update_side(lists=True)
        self.redraw()
        self.movie.Layout()
        if self.results_win:
            self.results_win.refresh()

    def _fit_warn(self):
        self.warn.SetMaxSize((max(self.GetClientSize()[0] // 3, 200), -1))
        self.movie.Layout()

    def update_side(self, lists: bool = True):
        if self.data is None:
            return
        ready = self.reviewer is not None and self.reviewer.ready()
        note = "" if ready else (f"Corrections unavailable: {self.reviewer.error}" if self.reviewer and self.reviewer.error
                                 else "Preparing corrections...")
        self.side.update_nav(self.checks, self.sel)
        if lists:
            self.side.update_lists(self.checks, self.events, self.data, self.sel)
        self.side.update_grain(self.selected(), self.data, self.b, ready, note)

    def redraw(self):
        if self.data is None:
            return
        d = self.data
        self.slider.SetValue(self.b)
        self.time_label.SetLabel(d.time_of(self.b))
        self.time_label.SetToolTip(f"Frame {d.frame(self.b):,}: time step {self.b + 1} of {d.n_bins}, each the average "
                                   f"of {d.fpb} frames")
        self.zoom_label.SetLabel(f"{self.canvas.zoom_percent()}%")
        self.canvas.Refresh()
        self.timeline.Refresh()
        self.side.view.Refresh()
        self.side.curve.Refresh()

    def on_view_changed(self):
        self.zoom_label.SetLabel(f"{self.canvas.zoom_percent()}%")

    # ================================================================ time
    def set_bin(self, b):
        if self.data is None:
            return
        b = int(max(0, min(int(round(b)), self.data.n_bins - 1)))
        if b == self.b:
            return
        if self.tool == "path" and self.path_pts:
            self.set_tool(None)
            self.notice("Drawing cancelled: the time changed")
        self.b = b
        self.redraw()
        g = self.selected()
        if g is not None:
            self.side.update_grain(g, self.data, self.b, self.reviewer is not None and self.reviewer.ready())
        self._prefetch()

    def _prefetch(self):
        d, fr = self.data, self.frames
        for k in (1, 2, 3, -1):
            b = self.b + k
            key = (b, self.mode)
            if 0 <= b < d.n_bins and key not in self._pending_prefetch:
                self._pending_prefetch.add(key)
                fut = self.pool.submit(fr.field, b, self.mode)
                fut.add_done_callback(lambda f, key=key: self._pending_prefetch.discard(key))

    def toggle_play(self):
        if self.data is None:
            return
        if self.player.IsRunning():
            return self.stop_play()
        if self.b >= self.data.n_bins - 1:
            self.set_bin(0)
        self.player.Start(int(1000 / self.speed))
        self.play_btn.SetLabel("Pause")

    def stop_play(self):
        if self.player.IsRunning():
            self.player.Stop()
        self.play_btn.SetLabel("Play")

    def _tick(self):
        if self.data is None or self.b >= self.data.n_bins - 1:
            return self.stop_play()
        self.set_bin(self.b + 1)

    def set_mode(self, mode):
        self.mode = mode
        for key, rb in self.mode_btns.items():
            rb.SetValue(key == mode)
        self._items[f"mode_{mode}"].Check(True)
        self.redraw()
        self._prefetch()

    def toggle_overlay(self, key):
        self.overlays[key] = not self.overlays[key]
        if key in self.ov_boxes:
            self.ov_boxes[key].SetValue(self.overlays[key])
        self._items[f"ov_{key}"].Check(self.overlays[key])
        self.redraw()

    def fit(self):
        if self.data is not None:
            self.canvas.fit_view()
            self.on_view_changed()

    def zoom_to_selected(self):
        g = self.selected()
        if g is not None:
            self.canvas.centre_on(*self.framing(g))

    def framing(self, g) -> tuple[float, float, float]:
        """Where to look at a grain: the middle of it and its tube (as long as it gets), and how wide a field."""
        last = (g["lost"] - 1) if g.get("lost") is not None else self.data.n_bins - 1
        pts = []
        for b in {self.b, max(last, 0)}:
            x, y = pos_at(g, b)
            pts += [(x - g["r"], y - g["r"]), (x + g["r"], y + g["r"]), *(tube_at(g, b) or [])]
        xs, ys = [q[0] for q in pts], [q[1] for q in pts]
        span = max(xs) - min(xs), max(ys) - min(ys)
        return (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2, max(360.0, 1.4 * max(span))

    # ================================================================ selection, checks, events
    def select(self, gid, zoom: bool = False):
        if self.data is None or (gid is not None and gid not in self._by_id):
            return
        if gid is None:
            return self.deselect()
        self.sel = gid
        if self.tool:
            self.set_tool(None)
        if zoom:
            self.canvas.centre_on(*self.framing(self._by_id[gid]))
        self.side.book.SetSelection(0)
        self.update_side(lists=False)
        self.side.update_lists(self.checks, self.events, self.data, self.sel)
        self.redraw()

    def deselect(self):
        """Back to the movie at a glance: no grain selected (Esc)."""
        if self.data is None or self.sel is None:
            return
        self.sel = None
        if self.tool:
            self.set_tool(None)
        self.update_side()
        self.redraw()

    def all_checked(self):
        if not any(not c["done"] for c in self.checks):
            self.deselect()
            self.notice(keys("Every grain to check has been looked at. Export (Cmd-E) writes the results."), ok=True)

    def goto_check(self, direction: int):
        items = self.checks
        if not items:
            return self.notice("Nothing to check")
        if all(c["done"] for c in items):
            self.notice("Every flagged grain has been checked: these are ones you looked at", ok=True)
        cur = next((i for i, c in enumerate(items) if c["gid"] == self.sel), None)
        n = len(items)
        for k in range(1, n + 1):
            i = ((cur if cur is not None else (-1 if direction > 0 else 0)) + direction * k) % n
            if not items[i]["done"] or k == n:
                return self.open_check(i)

    def open_check(self, index: int):
        if not 0 <= index < len(self.checks):
            return
        item = self.checks[index]
        self.b = item["bin"]
        self.select(item["gid"], zoom=True)
        self._prefetch()

    def goto_event(self, ev):
        self.b = ev["bin"]
        if ev.get("gid"):
            self.select(ev["gid"], zoom=True)
        else:
            self.redraw()
            self.update_side(lists=False)

    def goto_event_index(self, i):
        if 0 <= i < len(self.events):
            self.goto_event(self.events[i])

    def step_grain(self, direction: int):
        live = [g for g in self.grains if not g["excluded"]]
        if not live:
            return
        i = next((k for k, g in enumerate(live) if g["id"] == self.sel), -1)
        self.select(live[(i + direction) % len(live)]["id"], zoom=True)

    def grain_tip(self, g) -> str:
        st = state_at(g, self.b)
        L = g["L"][self.b]
        words = {"germinated": "germinated", "notyet": "not yet germinated", "never": "never germinated",
                 "lost": "lost", "excluded": "excluded", "unobservable": "not readable"}[st]
        tip = f"{g['id']}: {words}" + (f", {self.data.length_words(L)}" if L >= MIN_TUBE_PX else "")
        if not g["isolated"]:
            tip += " (not counted)"
        if needs_check(g):
            tip += "\nto check: " + " · ".join(r["text"] for r in g["check"])
        return tip

    # ================================================================ corrections
    def can_undo(self) -> bool:
        return self.reviewer is not None and self.reviewer.ready() and self.reviewer.undo_depth() > 0

    UNDO_WORDS = {"confirm": "the confirmation", "onset": "the onset", "no_onset": "never germinated",
                  "tip": "the tip", "path": "the drawn tube", "no_tube": "no tube", "burst": "the burst",
                  "exclude": "the exclusion", "include": "including it", "revert": "going back to the model",
                  "tubes": "the number of tubes"}

    def undo_words(self) -> str:
        last = self.reviewer.last() if self.can_undo() else None
        return f"Take back {self.UNDO_WORDS.get(last[1], last[1])} on {last[0]} ({keys('Cmd-Z')})" if last else \
            "Nothing to take back"

    def set_tool(self, tool):
        self.tool = tool
        self.path_pts = []
        cursor = wx.Cursor(wx.CURSOR_CROSS if tool else wx.CURSOR_DEFAULT)
        self.canvas.SetCursor(cursor)
        self.side.view.SetCursor(cursor)
        self.side.show_tool(tool)
        self.status(self.tool_hint())
        self.redraw()

    def tool_hint(self) -> str:
        """What to do with the tool in hand, in a line (shown over the movie)."""
        if self.tool == "tip":
            return f"Click the tip of {self.sel}'s tube.   Esc cancels"
        if self.tool == "path":
            n = len(self.path_pts)
            what = (f"Click where {self.sel}'s tube leaves the grain" if not n else
                    f"Click along the tube to its tip ({n} point{'s' if n > 1 else ''})")
            return f"{what}.   Enter saves, Backspace takes a point back, Esc cancels"
        return ""

    def on_click(self, ref, grain, zoomed: bool = False, empty: bool = True):
        if self.tool == "tip":
            self.set_tool(None)
            return self.correct("tip", b=self.b, x=ref[0], y=ref[1])
        if self.tool == "path":
            self.path_pts.append(list(ref))
            self.status(self.tool_hint())
            return self.redraw()
        if grain is not None and grain["id"] != self.sel:
            self.select(grain["id"])
        elif grain is None and empty and not zoomed:  # an empty place on the movie
            self.deselect()

    GRAIN_MENU = (("confirm", "Confirm"), None, ("onset", "Onset Here"), ("no_onset", "Never Germinated"), None,
                  ("tip", "Set Tip"), ("path", "Draw Tube"), ("no_tube", "No Tube Here"), ("two_tubes", "Two Tubes / One"), None,
                  ("burst", "Burst or Gone Here"), ("not_a_grain", "Not a Grain"), ("clump", "Clump"), None,
                  ("revert", "Back to Model's Answer"))

    def grain_menu(self) -> wx.Menu:
        """The selected grain's corrections as a menu (right-click on it)."""
        menu = wx.Menu()
        g = self.selected()
        ready = self.reviewer is not None and self.reviewer.ready()
        for entry in self.GRAIN_MENU:
            if entry is None:
                menu.AppendSeparator()
                continue
            key, text = entry
            if key == "not_a_grain" and g is not None and g["excluded"]:
                text = "Include Again"
            item = menu.Append(wx.ID_ANY, text)
            item.Enable(ready)
            menu.Bind(wx.EVT_MENU, lambda e, k=key: self.on_action(k), item)
        return menu

    def on_action(self, key):
        if self.data is None:
            return
        if key == "undo":
            return self.correct("undo")
        if self.selected() is None:
            return self.notice("Select a grain first: click it, or press N")
        if key == "path" and self.tool == "path" and self.path_pts:
            if len(self.path_pts) >= 2:
                return self.finish_path()
            self.set_tool(None)
            return self.notice("Drawing cancelled")
        if key in ("tip", "path"):
            return self.set_tool(None if self.tool == key else key)
        if key == "not_a_grain" and self.selected()["excluded"]:
            key = "include"
        if key in ("not_a_grain", "clump"):
            return self.correct("exclude", reason=key)
        if key == "two_tubes":
            return self.correct("tubes", n=1 if self.selected().get("tubes") == 2 else 2)
        if key in ("onset", "no_tube", "burst"):
            return self.correct(key, b=self.b)
        if key == "revert":
            if wx.MessageBox(f"Forget the corrections to {self.sel}?", "Back to Model's Answer",
                             wx.OK | wx.CANCEL, self) != wx.OK:
                return
        return self.correct(key)

    def correct(self, action, **kw):
        if self.reviewer is None or not self.reviewer.ready():
            return self.notice("Corrections are not ready yet: try again in a moment")
        wx.BeginBusyCursor()
        try:
            done = self.reviewer.act(self.sel, action, **kw)
        except ReviewError as exc:
            return self.notice(str(exc))
        finally:
            wx.EndBusyCursor()
        self.recompute()
        if action == "undo" and done.get("gid") and done["gid"] != self.sel:
            self.select(done["gid"], zoom=True)
        self.update_all()
        self.notice(f"Saved: {done['message']}" + (". Following the tube on from here..." if done.get("following") else ""),
                    ok=True)
        if action == "confirm":
            wx.CallLater(250, self.goto_check if any(not c["done"] for c in self.checks) else self.all_checked, 1)

    def _carried(self, reviewer, gid, msg):
        """A corrected tube has been followed on (in the background): show its lengths and routes."""
        if not self or reviewer is not self.reviewer or self.data is None:  # the window or that movie is closed
            return
        self.recompute()
        self.update_all()
        self.notice(msg, ok=True, secs=5.0)

    def finish_path(self):
        pts = list(self.path_pts)
        self.set_tool(None)
        if len(pts) < 2:
            return self.notice("Click at least where the tube leaves the grain and its tip")
        self.correct("path", b=self.b, points=pts)

    # ================================================================ results, export, compare
    def on_results(self):
        if self.data is None:
            return
        if self.results_win is None:
            self.results_win = ResultsFrame(self, self)
            self.results_win.Bind(wx.EVT_CLOSE, self._results_closed)
        self.results_win.refresh()
        self.results_win.Show()
        self.results_win.Raise()

    def _results_closed(self, e):
        self.results_win = None
        e.Skip()

    def on_export(self):
        if self.data is None:
            return
        from .exports import export_movie
        wx.BeginBusyCursor()
        try:
            with self.reviewer.lock:
                out = export_movie(self.data)
        except Exception as exc:  # noqa: BLE001 - reported
            return self.error(f"Export failed: {exc}")
        finally:
            wx.EndBusyCursor()
        self.status(f"Exported to {out['folder']}")
        if self.results_win:
            self.results_win.refresh()
        reveal(out["folder"])

    def show_results_folder(self):
        if self.data is not None and self.data.folder.results.exists():
            reveal(self.data.folder.results)

    def on_help(self, section: str | None = None):
        if self.help_win is None:
            self.help_win = HelpFrame(self, section)
            self.help_win.Bind(wx.EVT_CLOSE, self._help_closed)
        elif section:
            self.help_win.show(section)
        self.help_win.Show()
        self.help_win.Raise()

    def _help_closed(self, e):
        self.help_win = None
        e.Skip()

    def on_compare(self):
        runs = [f.listing() for f in find_runs(self.runs_root)]
        if not any(r["analysed"] for r in runs):
            return self.status("No analysed movies to compare")
        CompareFrame(self, self, runs).Show()

    def compare_rows(self, folders: list[str]):
        from .exports import compare_rows
        return compare_rows([RunFolder(f) for f in folders])

    def on_export_compare(self, folders: list[str], rows: list[dict] | None = None):
        from .exports import export_summary
        if not folders:
            return
        try:
            out = export_summary([RunFolder(f) for f in folders], self.runs_root / "summary", rows)
        except Exception as exc:  # noqa: BLE001 - reported
            return self.error(f"Export failed: {exc}")
        self.status(f"Exported to {out['folder']}")
        reveal(out["folder"])

    def on_legacy(self):
        subprocess.Popen([sys.executable, "-m", "tubetracker", "--legacy"], cwd=working_dir())

    def on_about(self):
        info = wx.adv.AboutDialogInfo()
        info.SetName("TubeTracker")
        from sparsetrack import __version__

        from . import VERSION
        info.SetVersion(f"{VERSION} (SparseTrack {__version__})")
        info.SetDescription("Pollen germination and tube growth in time-lapse movies.")
        bmp = self.icon_bitmap(96)
        if bmp:
            icon = wx.Icon()
            icon.CopyFromBitmap(bmp)
            info.SetIcon(icon)
        wx.adv.AboutBox(info, self)

    # ================================================================ keys, status, closing
    def _on_key(self, e):
        focus = wx.Window.FindFocus()
        code, shift = e.GetKeyCode(), e.ShiftDown()
        typing = isinstance(focus, (wx.TextCtrl, wx.SpinCtrl, wx.ComboBox))
        if not typing and not e.CmdDown() and (code == wx.WXK_F1 or code == ord("?") or (code == ord("/") and shift)):
            return self.on_help()
        if self.data is None or not self.movie.IsShown() or e.CmdDown() or e.AltDown() or typing:
            e.Skip()
            return
        in_list = isinstance(focus, wx.ListCtrl)  # it keeps its arrows, Enter and type-ahead (N and P still go)
        if code == wx.WXK_ESCAPE:
            return self.set_tool(None) if self.tool else self.deselect()
        if code in (wx.WXK_RETURN, wx.WXK_NUMPAD_ENTER):
            if self.tool == "path":
                return self.finish_path()
            if not in_list:
                return self.on_action("confirm")
        if code == wx.WXK_BACK and self.tool == "path" and self.path_pts:
            self.path_pts.pop()
            self.status(self.tool_hint())
            return self.redraw()
        if isinstance(focus, (wx.Slider, wx.Choice)) and code in (wx.WXK_LEFT, wx.WXK_RIGHT, wx.WXK_UP, wx.WXK_DOWN):
            e.Skip()  # the slider moves in time itself; the zoom choice changes itself
            return
        if not in_list:
            step = 10 if shift else 1
            nav = {wx.WXK_SPACE: self.toggle_play, wx.WXK_LEFT: lambda: self.set_bin(self.b - step),
                   wx.WXK_RIGHT: lambda: self.set_bin(self.b + step), wx.WXK_HOME: lambda: self.set_bin(0),
                   wx.WXK_END: lambda: self.set_bin(self.data.n_bins - 1)}
            if code in nav:
                return nav[code]()
        ch = chr(code) if 32 <= code < 127 else ""
        keys = {"N": lambda: self.goto_check(1), "P": lambda: self.goto_check(-1), "]": lambda: self.step_grain(1),
                "[": lambda: self.step_grain(-1), "C": lambda: self.set_mode({"n": "h", "h": "g", "g": "n"}[self.mode]),
                "G": lambda: self.set_mode("n" if self.mode == "g" else "g"), "F": self.fit, "Z": self.zoom_to_selected,
                "I": lambda: self.toggle_overlay("names"), "=": lambda: self.canvas.zoom_at(1.4),
                "-": lambda: self.canvas.zoom_at(1 / 1.4),
                "O": lambda: self.on_action("no_onset" if shift else "onset"), "T": lambda: self.on_action("tip"),
                "D": lambda: self.on_action("path"), "B": lambda: self.on_action("burst"),
                "X": lambda: self.on_action("not_a_grain"), "K": lambda: self.on_action("clump"),
                "U": lambda: self.on_action("revert"), "2": lambda: self.on_action("two_tubes")}
        if ch.upper() in keys and (not in_list or ch.upper() in "NP"):
            return keys[ch.upper()]()
        e.Skip()

    def status(self, text: str, field: int = 0):
        self.SetStatusText(text, field)

    def notice(self, text: str, ok: bool = False, secs: float = 3.5):
        """Say what just happened (or why it could not), over the movie for a moment and in the status bar."""
        self.status(text)
        self.notice_text = (text, ok)
        self._notice_id += 1
        wx.CallLater(int(secs * 1000), self._end_notice, self._notice_id)
        self.canvas.Refresh()

    def _end_notice(self, which: int):
        if not self or which != self._notice_id:  # the window is gone, or a newer notice is up
            return
        self.notice_text = None
        self.canvas.Refresh()

    def error(self, text: str):
        wx.MessageBox(text, "TubeTracker", wx.OK | wx.ICON_WARNING, self)

    def _on_close(self, e):
        if any(j["state"] == "running" for j in self.jobs.status()["active"]):
            if wx.MessageBox("An analysis is running. Quit and stop it?", "Quit TubeTracker",
                             wx.OK | wx.CANCEL | wx.ICON_QUESTION, self) != wx.OK:
                e.Veto()
                return
        self._shutdown()
        e.Skip()

    def _restore_geometry(self):
        """Where the window was last time (if that is still on a screen)."""
        rect = load_prefs(self.runs_root).get("window")
        if not rect or len(rect) != 4:
            return
        x, y, w, h = (int(v) for v in rect)
        if wx.Display.GetFromPoint(wx.Point(x + 40, y + 20)) != wx.NOT_FOUND:
            self.SetSize(x, y, max(w, 1100), max(h, 700))
        if load_prefs(self.runs_root).get("maximized"):
            self.Maximize()

    def _save_geometry(self):
        try:
            if self.IsMaximized():
                save_prefs(self.runs_root, maximized=True)
            else:
                r = self.GetRect()
                save_prefs(self.runs_root, window=[r.x, r.y, r.width, r.height], maximized=False)
        except OSError:
            pass  # a read-only runs folder: the window opens at its default place next time

    def _shutdown(self):
        if not getattr(self, "_geometry_saved", False):
            self._geometry_saved = True
            self._save_geometry()
        for t in (self.poll, self.player):
            if t.IsRunning():
                t.Stop()
        self.jobs.shutdown()
        self.pool.shutdown(wait=False, cancel_futures=True)
        dock = getattr(self, "_dock", None)
        if dock is not None:  # a Dock icon left behind would keep the app from quitting
            dock.RemoveIcon()
            dock.Destroy()
            self._dock = None

    def Destroy(self):
        self._shutdown()
        return super().Destroy()

    # ================================================================ for tests and screenshots
    def snapshot(self, path) -> None:
        """Save the window's contents (without its title bar) as a PNG."""
        self.Update()
        src = wx.ClientDC(self.root)
        w, h = self.root.GetClientSize()
        bmp = wx.Bitmap(w, h, 24)  # no transparency: on Windows plain text would come out see-through
        mem = wx.MemoryDC(bmp)
        mem.Blit(0, 0, w, h, src, 0, 0)
        mem.SelectObject(wx.NullBitmap)
        bmp.SaveFile(str(path), wx.BITMAP_TYPE_PNG)


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(prog="TubeTracker", description="Pollen germination movies: analyse, check, export.")
    ap.add_argument("paths", nargs="*", help="a movie or analysis folder to open")
    ap.add_argument("--runs", default=os.environ.get("TUBETRACKER_RUNS", str(DEFAULT_RUNS_ROOT)),
                    help=f"where each movie's analysis folder goes (default {DEFAULT_RUNS_ROOT})")
    ap.add_argument("--legacy", action="store_true", help="the old manual pipeline (Hough grains, tip templates)")
    return ap.parse_args(argv)


def open_window(args: argparse.Namespace) -> MainFrame:
    """The main window, shown, with the Dock icon, opening ``args.paths[0]`` once the event loop runs."""
    frame = MainFrame(args.runs)
    frame.Show()
    if MAC:
        try:  # the Dock icon
            bmp = frame.icon_bitmap(256)
            if bmp:
                icon = wx.Icon()
                icon.CopyFromBitmap(bmp)
                frame._dock = wx.adv.TaskBarIcon(wx.adv.TBI_DOCK)
                frame._dock.SetIcon(icon, "TubeTracker")
        except Exception:  # noqa: BLE001 - cosmetic
            pass
    if args.paths:
        wx.CallAfter(frame.open_path, args.paths[0])
    return frame


def main(argv=None) -> None:
    args = parse_args(argv)
    if args.legacy:
        from tubetracker.gui import main as legacy_main
        legacy_main()
        return
    app = wx.App(False)
    app.SetAppName("TubeTracker")
    app.SetAppDisplayName("TubeTracker")
    open_window(args)
    app.MainLoop()
