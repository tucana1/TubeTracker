#!/bin/zsh
# The leave-one-movie-out networks and the all-movie one, one after another (existing files are kept):
#   prototypes/exit_point/folds.sh [PREFIX [train.py options]]
# A network is named by its training movies (PREFIX, default "exit", then their names); the movie it never saw is
# read with it straight away (maps.py: its heat maps; collect.py net: its exits per trace). <PREFIX>_all (all four
# movies) is for production only. Then: python -m prototypes.exit_point.tables --prefix <PREFIX>_
# Before each training this waits for the other trainings on the shared GPU to finish (the tip detector's and the tube
# network's), and for any other step of this study (one Python process at a time on the shared laptop). Only running
# Python modules count: a shell whose command line merely names those modules (another job's own check) does not.
WAIT='[Pp]ython( -u)? -m prototypes\.(tip_detector\.train3|tube_net\.train|exit_point\.)'
set -e
cd "$(dirname "$0")/../.."
OUT=runs/research/exit_point
PY=(nice -n 10 .venv/bin/python)
PREFIX=${1:-exit}
[ $# -gt 0 ] && shift
for fold in "ld m2 m1:wt" "m2 m1 wt:ld" "ld m1 wt:m2" "ld m2 wt:m1" "ld m2 m1 wt:"; do
  movies=${fold%%:*}; held=${fold##*:}
  name=${PREFIX}_${movies// /}; [ -z "$held" ] && name=${PREFIX}_all
  if [ ! -f $OUT/$name.pt ]; then
    until ! pgrep -f "$WAIT" > /dev/null; do sleep 60; done
    $PY -m prototypes.exit_point.train --train ${=movies} --name $name "$@" > $OUT/train_$name.log 2>&1
  fi
  if [ -n "$held" ] && [ ! -f $OUT/net_${name}__$held.json ]; then
    $PY -m prototypes.exit_point.maps $held $name > $OUT/maps_${name}__$held.log 2>&1
    $PY -m prototypes.exit_point.collect net $name $held >> $OUT/maps_${name}__$held.log 2>&1
  fi
done
echo "folds done"
