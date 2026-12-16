"""The packaged app's window. ``TubeTracker --selftest REPORT`` opens the window on an analysed example, writes what it
found to REPORT and quits (the build's own check)."""
import multiprocessing
import sys

import frozen_setup  # noqa: F401 - first: paths and logs of the packaged app

if __name__ == "__main__":
    multiprocessing.freeze_support()
    if "--selftest" in sys.argv:
        from selftest import window_check
        window_check(sys.argv[sys.argv.index("--selftest") + 1:])
    else:
        from tubetracker.app.window import main
        main()
