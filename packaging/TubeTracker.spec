# PyInstaller recipe for the TubeTracker app: one folder with two programs, the window (TubeTracker) and the analysis
# (tubetracker-worker); on a Mac the folder becomes TubeTracker.app.   pyinstaller packaging/TubeTracker.spec
import os
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, copy_metadata

HERE = Path(SPECPATH)
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from tubetracker.app import VERSION

MAC = sys.platform == "darwin"
USED = ("tubes_bn_real_4", "tips_v4_all", "exit_v1_all", "follow_v1_all")  # the networks the default analysis reads with
datas = [(str(ROOT / "sparsetrack" / "models" / f"{m}.pt"), "sparsetrack/models") for m in USED]
datas += [(str(ROOT / "sparsetrack" / "models" / "errors.json"), "sparsetrack/models")]
datas += [(str(ROOT / "tubetracker" / "app" / "icon.svg"), "tubetracker/app"),
          (str(HERE / "example" / "Example_movie.mp4"), "example"),
          (str(ROOT / "LICENSE"), "."), (str(HERE / "THIRD_PARTY.txt"), ".")]
datas += collect_data_files("imageio_ffmpeg", include_py_files=False)
datas += copy_metadata("imageio_ffmpeg")
hidden = ["sparsetrack.analyze", "sparsetrack.bench.server", "sparsetrack.census_check", "sparsetrack.cli", "sparsetrack.error_bars", "sparsetrack.crossing", "sparsetrack.two_tubes", "sparsetrack.multi_tube",
          "sparsetrack.rim_tracks",
          "sparsetrack.exitpoint", "sparsetrack.follow", "sparsetrack.learned", "sparsetrack.review",
          "sparsetrack.tiptraj", "tubetracker.app.worker", "tubetracker.app.exports", "wx.svg._nanosvg", "wx._xml"]
# the old manual pipeline, the training code and what only they (or a notebook) use stay out
leave_out = ["tubetracker.gui", "laptrack", "pandas", "sklearn", "torchvision", "torchaudio", "tkinter", "IPython",
             "jupyter", "notebook", "pytest", "sympy.testing", "PyQt5", "PySide2", "PyQt6", "PySide6", "tensorboard"]


RUNTIME = ("msvcp140", "vcruntime140", "concrt140", "vcomp140")


def one_runtime(binaries):
    """Windows: every package brings its own copy of Microsoft's C++ runtime, and the first one loaded serves all.
    wxPython's is years old, and torch does not start on it: only the build machine's current one goes in."""
    if sys.platform != "win32":
        return binaries
    system = Path(os.environ["SystemRoot"]) / "System32"
    kept = [b for b in binaries if not Path(b[0]).name.lower().startswith(RUNTIME)]
    return kept + [(f.name, str(f), "BINARY") for name in RUNTIME for f in system.glob(name + "*.dll")]


def analysis(script):
    a = Analysis([str(HERE / script)], pathex=[str(ROOT), str(HERE)], datas=datas, hiddenimports=hidden,
                    excludes=leave_out, noarchive=False)
    a.binaries = one_runtime(a.binaries)
    return a


window, worker = analysis("app_entry.py"), analysis("worker_entry.py")
options = [("X utf8", None, "OPTION"), ("u", None, "OPTION")]  # UTF-8 files everywhere, output line by line


def program(a, name, console):
    return EXE(PYZ(a.pure), a.scripts, options, exclude_binaries=True, name=name, console=console, upx=False,
               icon=str(HERE / ("icon.icns" if MAC else "icon.ico")), codesign_identity=None,
               target_arch="arm64" if MAC else None)


folder = COLLECT(program(window, "TubeTracker", False), program(worker, "tubetracker-worker", True),
                 window.binaries, window.datas, worker.binaries, worker.datas, upx=False, name="TubeTracker")
if MAC:
    BUNDLE(folder, name="TubeTracker.app", icon=str(HERE / "icon.icns"), bundle_identifier="org.tubetracker.app",
           version=VERSION,
           # LSBackgroundOnly: the bundle takes "console" from the last program collected (the worker), and PyInstaller
           # then marks the whole app background-only: no Dock icon, no menu bar, no keyboard. It must say False.
           info_plist={"LSBackgroundOnly": False, "CFBundleName": "TubeTracker", "CFBundleDisplayName": "TubeTracker",
                       "CFBundleShortVersionString": VERSION, "CFBundleVersion": VERSION,
                       "NSHighResolutionCapable": True, "LSMinimumSystemVersion": os.environ.get("MIN_MACOS", "14.0"),
                       "NSRequiresAquaSystemAppearance": False, "LSApplicationCategoryType": "public.app-category.education",
                       "CFBundleDocumentTypes": [{"CFBundleTypeName": "Movie", "CFBundleTypeRole": "Viewer",
                                                  "LSHandlerRank": "Alternate",
                                                  "LSItemContentTypes": ["public.movie"]}]})
