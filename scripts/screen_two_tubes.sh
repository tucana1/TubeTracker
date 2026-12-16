#!/bin/zsh
# Look for grains with more than one tube in a movie SparseTrack has analysed (prototypes/multi_tube/README.md).
#   scripts/screen_two_tubes.sh runs/sparsetrack/<movie>
# Two screens that work on different things; a grain counts when both find two tubes. On the four labelled movies (no
# grain known to have two tubes) that is 1 of 293 grains; of 20 fresh synthetic grains with two tubes it is 11, and the
# others are among the grains only one screen gives, listed to be looked at.
set -e
cd "$(dirname "$0")/.."
RUN=${1:?give the run folder of the movie, e.g. runs/sparsetrack/WT-HZ-10-7-26}
NAME=$(basename "$RUN")
PY=.venv/bin/python
nice -n 10 $PY -m prototypes.multi_tube.run_real --cache "$RUN/cache" > "runs/research/multi_tube/screen_$NAME.log"
nice -n 10 $PY -m prototypes.multi_tube.rim_tracks "$RUN" >> "runs/research/multi_tube/screen_$NAME.log"
nice -n 10 $PY -m prototypes.multi_tube.rim_sheet "$RUN" >> "runs/research/multi_tube/screen_$NAME.log" || true
$PY -m prototypes.multi_tube.both "$NAME"
[ -f "runs/research/multi_tube/rim_sheet_$NAME.png" ] && echo "pictures of the rim screen's grains: runs/research/multi_tube/rim_sheet_$NAME.png"
