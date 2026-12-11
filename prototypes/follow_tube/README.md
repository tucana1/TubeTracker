# A tip detector that is told which tube (the follower)

`follow.py` (its docstring has the method). Results, 10 Dec 2026, each movie read by a network that never saw it
(`fol2_<the other three>`, `--v2 --widths 16,32,64,128,128 --iters 3500`; `run`/`auto` with `--step 2 --widen 1.0`,
set on the wild type and frozen for the others):

| started from | scored | follower | reader (0.10.0, held out) |
|---|---|---|---|
| an annotator's trace, to the grain's next trace (`run`) | 202 | 131 | 115 (difference +16, 95% interval +3 to +30 over grains) |
| ... next trace 200 px or more | 28 | 12 | 3 |
| sparse / movie 2 / movie 1 / wild type | 76 / 42 / 28 / 56 | 58 / 32 / 13 / 28 | 54 / 25 / 8 / 27 |
| the reader's young tube at 25 px (`auto`) | 291 | 181 | 183 |
| ... the longer of the two at each bin | 291 | 190 | 183 (+7, 0 to +15) |

Later on 10 Dec (the follower went into the package: `sparsetrack/follow.py`, which `run` and `auto` now share
the anchor rule with):

| | scored | follower | reader |
|---|---|---|---|
| `auto --relay`: started on the reader's young tube, and carrying on from the reader's tube wherever that has got further by over 10% (5 px) | 291 | 192 | 183 (+9, -1 to +20; 200 px or more 7 of 19 against 2) |
| `--snap across` (the anchor moves across the tube only; the shipped rule): `run` | 202 | 132 | 115 (+17, +3 to +30) |
| `--snap across`: `auto --relay` | 291 | 193 (isotonic 195) | 183 (+10, 0 to +21) |

Without `--snap across` the point the body is found again from moves up to 6 px along the tube in half the steps
(the maximum of the body map in a 13 px window), which leaves back-steps in the body: lengths are the same, the
body's raw arc is not (213 px for a measured 178), and a tube drawn along it ends short.

History of the recipe (wild type held out, 56 trace pairs; the reader 27, long tubes 3 of 21):

- version 1 (gaps mostly under 40 px, sway 2.5 px, 4 levels), 6 bins a step, body kept and extended: 23, long 7.
  Tubes sway ~10 px in 6 bins, the kept body left the tube.
- the last 70 px found again at each step, 2 bins a step, length measured on the line itself: 27, long 6.
- version 2 (`--v2`: more 30-100 px gaps, sway 5 px, defocus blur, 5 levels) + a reach that widens while the tube
  does not grow: 28, long 11. One step at a 50 px gap: 59% within 5 px (version 1: 30%).
- its bodies as the reader's guide (`TT_GUIDE` in four_movies/retune.py, `w_guide`): 39 of 77 (41 without); with
  the search's limits loosened 41-42. Not adopted.

## The follower run backward (`back.py`, 10 Dec): not adopted

A young tube's place is known from the later reading; `back.py` trains a network told that later body (a line and a
spot at its exit) to mark the tube's tip, exit and body on a 112 px crop round the exit, and nothing before the
onset, then reads again every bin before the reading reaches 25 px (`read`, scored as the bench against `--base`).
Items per movie about 1,200-1,900 (young traces, tips placed between traces, bins from the onset to the first trace
with the tip placed by even growth, bins before the onset).

| held out | onsets | lengths | traces under 15 px |
|---|---|---|---|
| wild type, first version (no onset-to-first-trace items) | 5/28 (0.11.0: 9) | 38/83 (48) | 4/26 (13) |
| wild type, second version | 5/28 (9) | 38/83 (48) | 3/26 (13) |
| movie 2, second version | 2/18 (4) | 19/54 (33) | 3/25 (14) |
| movie 1, second version | 10/28 (16) | 21/50 (36) | 11/28 (25) |
| the sparse movie, second version | 8/27 (15) | 73/104 (78) | 14/30 (20) |

The tip strength separates bins after the annotator's onset from bins before (AUROC 0.86-0.88) but is weak on real
young tubes (median 0.27 after the onset), so every decision rule tried on it stays at or under 10 of 28 onsets.
The sparse movie's and movie 1's folds ran later, once the machine was on mains power (rows added by
`runs/research/follow_tube/back_record.py`).

Files under `runs/research/follow_tube` (not in git): `items_<movie>.npz`, `fol2_*.pt`, logs of every run.
`fol2_all.pt` (all four movies) is the one shipped as `sparsetrack/models/follow_v1_all.pt`.
