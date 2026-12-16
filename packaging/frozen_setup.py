"""Set up once at the start of either packaged program."""
import os
import sys
from pathlib import Path

if getattr(sys, "frozen", False):
    if sys.platform == "darwin":
        own = Path.home() / "Library" / "Caches" / "TubeTracker"
    elif os.name == "nt":
        own = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "TubeTracker-cache"
    else:
        own = Path.home() / ".cache" / "TubeTracker"
    try:
        own.mkdir(parents=True, exist_ok=True)
        # PyInstaller gives matplotlib a throw-away folder, so it would list the fonts anew (seconds) at every start
        os.environ["MPLCONFIGDIR"] = str(own)
        if sys.stdout is None:  # the window has no console: keep what it would have printed
            sys.stdout = sys.stderr = open(own / "window.log", "w", encoding="utf-8", buffering=1)
    except OSError:
        if sys.stdout is None:
            sys.stdout = sys.stderr = open(os.devnull, "w", encoding="utf-8")
for stream in (sys.stdout, sys.stderr):  # Windows consoles default to an older encoding
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8", errors="replace")
