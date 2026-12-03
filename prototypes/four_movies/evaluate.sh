#!/bin/zsh
# Stage B of the four-movie study: each labelled movie read with networks that never saw it.
#   prototypes/four_movies/evaluate.sh
# Against <movie>_base (the current reader, shipped tube maps, version 3 tip-detector fold):
#   tn4   the tube network trained on the other three movies' traces (0.8.0's recipe; the wild type: the existing
#         ld + m2 + m1 network). Fair where the shipped maps never saw the movie either: movie 1 and the wild type.
#   det4  the version 4 tip detector fold (version 3's recipe with the wild type's traces): ld, m2, m1.
# Outputs runs/research/four_movies/bench/<movie>_<name>/; tube maps are built into the movie's cache
# (prob_<network>/, ~440 MB each: to be removed by hand once decided).
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
TD=runs/research/tip_detector
OUT=runs/research/four_movies/bench
[ -f $OUT/m1_tn4/bench.json ] || nice -n 5 $PY -m prototypes.four_movies.bench tn4 m1 model=runs/tube_net/tn4_ldm2wt.pt --base base
[ -f $OUT/wt_tn4/bench.json ] || nice -n 5 $PY -m prototypes.four_movies.bench tn4 wt \
    model=prototypes/learned_flood/models/tubes_bn_real_ld_m2_m1.pt --base base
for pair in m1:tip4_ldm2wt m2:tip4_ldm1wt ld:tip4_m2m1wt; do
  m=${pair%%:*}
  fold=${pair##*:}
  det=$TD/det4/$fold/$m
  [ -f $det/meta.json ] || nice -n 5 $PY -m prototypes.four_movies.detmaps $m $TD/$fold.pt $det
  [ -f $OUT/${m}_det4/bench.json ] || nice -n 5 $PY -m prototypes.four_movies.bench det4 $m tiptraj_det=$det --base base
done
echo "stage B done"
