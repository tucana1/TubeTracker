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

## 16 Dec 2026: what limits the follower now

All held out (leave one movie out, `auto --relay --snap across`), lengths within tolerance, isotonic:

| | wild type (83) | movie 1 (50) | movie 2 (54) | sparse (104) | all |
|---|---|---|---|---|---|
| 0.11.0 | 48 | 36 | 33 | 78 | 195 |
| **four mirrored and turned views averaged** (`--tta 4`) | 48 | 37 | 35 | 78 | **198** |
| + trained 10,000 steps instead of 3,500 (`fol3`) | 46 | | | | |
| + painted long tubes in 2 of 5 training items (`paint.py`, `fol4`) | 47 | | 35 | | |
| + a tip that needs a sharp turn discounted (`--straight 1`) | 46 | 37 | 35 | | |
| + a tip has one owner, the leaper is followed again without it (`own.py`) | 48 | 37 | 35 | 78 | 198 |

(Rows 3-5 are as stepped, not isotonic; as stepped, row 2 is 48, 37, 35, 78. Empty: not run, the wild type had decided it.)

Three differently trained networks fail on the same wild-type tubes at the same places (30 of 83 traces wrong for all).
Sheets of those places (`stuck.py`): the tube meets another tube, or passes under a grain, and comes out beyond it faint
and out of focus; the follower stops there or takes the other tube's tip. Neither more training, nor 8,000 made-up long
tubes, nor a liking for straight lines gets past that. By length (198): 37 of the 93 wrong traces are of tubes under 15
px (tolerance 2 px), 24 of followed tubes of 60 px or more. The annotator's own repeatability is 79%; the sparse movie
(75%) and movie 1 (74%) are close to it, the wild type (58%) and movie 2 (65%) are not.

What the sheets did give: two readings on one tip. One of them leapt there (16-170 px in a step, the owner 0-5), and it
is wrong: `sparsetrack.follow.shared_tips`, held out 8 of 10 flagged grains with their last length wrong (others 27 of
78; p = 0.008), off by 26% at the median (others 4%). The analysis flags them (`tip_of:<owner>:<frame>`) and the app's
check list puts them first; by confidence alone they came as late as 24th. On the wild type as the app analyses it,
every grain read, 15 of 63 are flagged.

Averaging the tip detector's maps over four views the same way (`four_movies/det_views.py`): movie 1 35 against 34 of
50, wild type 40 against 41 of 77, for four times the time: not used.

**More labels would not help the follower.** The network trained on the wild type itself (`fol2_all`) reads 49 of the
wild type's 83 traces, 4 of 17 of 200 px or more: no better than one that never saw it (48, 7 of 17). Taught 800 steps
on ten checked grains of the movie (`--init --adapt`), it reads the other twenty as before (29 against 30 of 53) and
even those ten (18 and 18 of 30). What fails is the step-by-step procedure: of 21 long readings that are wrong, 7 have
changed onto another tube, 4 never started, 2 or 3 are on their tube and a little short (the other 7 or 8 no longer lie
along the annotator's later path at their base, part of which is the tube's own swing).

## 16 Dec 2026, later: a second opinion through crossings (`sparsetrack/crossing.py`)

If the step-by-step procedure is the limit, ask something without a memory. October's streamline tracer
(`prototypes/tipgraph/streamline.py`: in one bin's tube map, straight through crossings) had been set aside as no better
than the reader. It is right on *other* tubes than the follower (traces of 40 px or more, held out):

| | follower | tracer, started by the program at the rim (`carry.py`) | one of the two |
|---|---|---|---|
| wild type (53) | 32 | 28 | 41 |
| movie 1 (16) | 8 | 11 | 13 |

`arbiter.py` (prototype) and `settle.py` (the package's code on kept candidates; all four movies in 80 s) lay the
answers of follower, reader and tracer side by side every 3 bins and keep the one story through them (a dynamic
programme: ends at seen tips, bodies on the map, growth no faster than tubes grow), first settings tried:

| lengths within tolerance | sparse (104) | movie 2 (54) | movie 1 (50) | wild type (83) | all | mean error, px |
|---|---|---|---|---|---|---|
| follower, four views (0.12.0) | 78 | 35 | 37 | 48 | 198 | 3.1 / 4.1 / 11.4 / 25.2 |
| settled | 78 | 35 | 40 | 51 | 204 | 3.0 / 6.3 / 7.3 / 21.1 |
| **settled, only where the follower is in trouble** | 78 | 35 | 39 | 51 | **203** | 3.0 / 4.6 / 7.6 / 21.4 |

In trouble = no tip seen at its end or its body off the map in most looks within 15 bins. Without that a healthy
reading of 40 px (movie 2 g011, annotator 35) became 161. The prototype's settings varied one at a time, widely: 201 to
205. Not worth it: a later tube made to pass through where its end was (202), maps averaged over 3 bins, a tracer that
stops later or bridges longer gaps, looks every 2 bins (203-204), the lengths of agreeing methods averaged (198-204).
One of the candidates is right on 235: what is missing is knowing which, not another candidate.

