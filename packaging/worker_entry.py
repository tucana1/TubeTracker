"""The packaged app's analysis process (no window, no Dock icon): ``tubetracker.app.worker`` with its own name."""
import multiprocessing
import sys

import frozen_setup  # noqa: F401 - first: paths and logs of the packaged app

if __name__ == "__main__":
    multiprocessing.freeze_support()  # the grain readers are started from this same program
    from tubetracker.app.worker import main
    sys.exit(main())
