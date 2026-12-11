#!/bin/zsh
# Look for grains with more than one tube in a movie SparseTrack has analysed (prototypes/multi_tube/README.md).
#   scripts/screen_two_tubes.sh runs/sparsetrack/<movie>
# A screen, not a count: it lists the grains worth looking at and draws a contact sheet for each. On the four
# labelled movies (no grain known to have two tubes) it flags 13 of 293 grains, 11 of them wrongly;
# the follower's check at the end leaves 5 of those 13 (3 with the tip detector's support as well).
set -e
cd "$(dirname "$0")/.."
RUN=${1:?give the run folder of the movie, e.g. runs/sparsetrack/WT-HZ-10-7-26}
NAME=$(basename "$RUN")
PY=.venv/bin/python
nice -n 10 $PY -m prototypes.multi_tube.run_real --cache "$RUN/cache"
nice -n 10 $PY -m prototypes.multi_tube.sheets --cache "$RUN/cache" --flagged --compact \
    --out "runs/research/multi_tube/sheets/$NAME"
# which of the flagged grains keep two tubes that the follower (sparsetrack/follow.py) confirms as growing tubes
nice -n 10 $PY -m prototypes.multi_tube.follow_check --cache "$RUN/cache"
echo "results: runs/research/multi_tube/real/$NAME.json and ${NAME}_tubes.csv; sheets: runs/research/multi_tube/sheets/$NAME"
