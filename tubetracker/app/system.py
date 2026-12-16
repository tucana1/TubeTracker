"""What differs between running from the source tree and as the packaged app, and between macOS and Windows: where
analyses are kept, how the analysis process is started and stopped, showing a folder, keeping the computer awake.

The packaged app (``packaging/``) has two programs in one folder: ``TubeTracker`` (the window) and
``tubetracker-worker`` (``packaging/worker_entry.py``: the analysis, without a window or a Dock icon).
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import threading
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
FROZEN = bool(getattr(sys, "frozen", False))
WINDOWS = os.name == "nt"
MAC = sys.platform == "darwin"
# The packaged app keeps analyses in the home folder, not in Documents: a movie's cache is several hundred MB, and
# Documents is often synced to a cloud drive (and macOS asks before an app may read it).
DEFAULT_RUNS_ROOT = Path.home() / "TubeTracker" if FROZEN else REPO / "runs" / "sparsetrack"
FILE_MANAGER = "Finder" if MAC else "File Explorer" if WINDOWS else "file manager"


def keys(text: str) -> str:
    """Shortcuts as this computer writes them: "Cmd-O" is "Ctrl-O" away from the Mac."""
    return text if MAC else text.replace("Cmd-", "Ctrl-").replace("the Finder", FILE_MANAGER)


def working_dir() -> str:
    return str(Path.home() if FROZEN else REPO)


def worker_program() -> list[str]:
    """The command that runs an analysis (its arguments follow)."""
    if FROZEN:
        return [str(Path(sys.executable).with_name("tubetracker-worker" + (".exe" if WINDOWS else "")))]
    return [sys.executable, "-u", "-m", "tubetracker.app.worker"]


def start_process(cmd: list[str], env: dict | None = None) -> subprocess.Popen:
    """Start a background process whose output is read line by line, apart from this one so that ``stop_process``
    can end it with everything it started."""
    group = {"creationflags": subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP} if WINDOWS else \
        {"start_new_session": True}
    return subprocess.Popen(cmd, cwd=working_dir(), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, encoding="utf-8", errors="replace", bufsize=1,
                            env={**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8", **(env or {})},
                            **group)


def stop_process(proc: subprocess.Popen, grace: float = 5.0) -> None:
    """Stop a process and everything it started: politely, then for good."""
    if WINDOWS:
        subprocess.Popen(["taskkill", "/T", "/F", "/PID", str(proc.pid)], stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL, creationflags=subprocess.CREATE_NO_WINDOW)
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        return

    def later():
        try:
            proc.wait(grace)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
    threading.Thread(target=later, daemon=True).start()


def keep_awake() -> None:
    """Called by the analysis process: the computer does not go to sleep by itself while it runs (the screen still
    may, and closing the lid still sleeps). Ends with the process."""
    try:
        if MAC:
            subprocess.Popen(["/usr/bin/caffeinate", "-i", "-w", str(os.getpid())], stdin=subprocess.DEVNULL,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        elif WINDOWS:
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)  # continuous, system required
    except (OSError, AttributeError):
        pass


def reveal(path) -> None:
    """Show a folder (or open a file) in the Finder or File Explorer."""
    if MAC:
        subprocess.Popen(["open", str(path)])
    elif WINDOWS:
        os.startfile(str(path))  # noqa: S606
    else:
        subprocess.Popen(["xdg-open", str(path)])
