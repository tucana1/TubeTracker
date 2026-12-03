# Learning where the annotator starts a trace: the tube's exit point, leave one movie out (prototype, 19 Nov - 3 Dec 2026)

**Question.** A length is scored against a human trace that runs from the tube's EXIT from its grain (first click) to
its APEX (last click); half of all traces are young tubes (< 15 px) where 2 px decides. On the wild type's young tubes
the tip-trajectory reader's tip is good (median 1.5 px from the annotator's apex) and its start is not: its own lengths
hit 9 of 19, the straight distance from ITS tip to the ANNOTATOR'S exit (plus one constant) 17 of 19. The tracker
derives the start geometrically (census circle, corrected by the grain's visible edge on the first bins,
`analyze.exit_edge`), and the label-free rules tried for it did not transfer between movies
(prototypes/tip_trajectory/README.md, round 2). Can the annotator's exit be LEARNED from the traces, and does it carry
to a movie it never saw?

**Answer: it can be learned and it carries, but what it buys is narrower than hoped.** Each movie judged by a network
that never saw it (four folds, 368 traces on 109 grains, 109 young traces the scorer counts):

- **The exit itself.** A small keypoint network, told nothing about the direction, puts the exit a median 1.7 px from
  the annotator's click from one bin and 1.9 px pooled over +/- 12 bins (young traces 1.3 px; the annotator against
  themselves 1.2 px), with a tail of gross misses (a tenth of the traces beyond 13 px from one bin, beyond 8 px
  pooled). In 2D that is no nearer than rules that are HANDED the annotator's direction (census circle 1.65 px, the
  tracker's visible edge 1.76 px). Its radial part (how far out: what a length feels) is better: within 1 px of the
  annotator's for 178 of 368 traces from one bin and 196 pooled, against 119 (census circle) and 112 (visible edge)
  as those rules stand, and 155 for the edge calibrated with two numbers (network over that: +23 [-3, +48] from one
  bin, +41 [+17, +66] pooled; paired over grains, 95%). On the young traces it is level with the calibrated edge
  (61 to 66 against 60 of 109).
- **Young lengths to the annotator's apex** (isolates the exit): network 85 of 109 from one bin, 87 pooled, against
  80 (census circle) and 79 (visible edge), each rule with its own constant: +7 [-4, +18], not established. The
  annotator's own exit: 109.
- **Young lengths to the stored readings' own tips** (end to end; the readings re-measured, not re-read): over all four
  movies 66 of 93 against the readings' own 58 (+8 [-2, +18]): not established. The gain is on the grains the
  tip-trajectory reader read: 56 against 42 of 68 (+14 [+5, +23]; over the census circle along the tip's direction
  +11 [+2, +21]; the annotator's exit would give 61). There is none on ld, which the change reader reads (17 against
  19 of 28). That second count was added after a pilot had shown the wild type's share of it (below).
- **Two numbers do part of it without a network.** The tracker's visible-edge offset has the right sign and is
  trusted about twice too far: exit radius = r - 1.0 + 0.46 x edge (slope 0.41 to 0.54 over the four folds) halves
  its radial error on young traces (median 1.76 -> 0.86 px) and, given the annotator's exit angle, is the best rule
  for lengths to the annotator's apex (94 of 109: +15 [+7, +24] over the edge as it is, +14 [+6, +24] over the bare
  circle). End to end, along the reading's own tip direction, it is weaker: 64 of 93 (+6 [0, +12] over the readings'
  own; +2 [-6, +11] over the bare circle along the same direction).
- **What failed:** one exit per grain for the whole movie (no better than the readings' own lengths); any exit for
  older tubes (not even the annotator's: 101 against the readings' own 110 of 177); a ridge on rim profiles (no better
  than the two numbers); tubes from inside the grain's outline (no method finds them).

The network trained on all four movies is `models/exit_all.pt`, the functions `infer.exit_track` and
`infer.predict_exit` (not integrated). Every table in full: `tables_exit.md`.

## Data, and what the labels allow

Every FULL or PARTIAL trace gives one exit point (the first point of `path_xy_ref`) at one bin: ld 116, m2 67, m1 86,
wt 99 = 368 exits on 109 grains (31 / 19 / 29 / 30). 113 belong to young FULL traces, of which the scorer counts 109
(isolated grain, not touching: ld 30, m2 25, m1 28, wt 26). 22 traces start inside the grain's outline (within 0.6 r of
its centre: a pore facing the camera; ld 9, m2 2, m1 6, wt 5): kept everywhere, shown apart.

Three facts about the labels decide what can be asked of a model (`tables.py` section 0, `common.py`):

1. **The annotator's own exit moves a median 1.2 px between two blind traces of the same bin** (43 repeated traces on
   ld, m1 and wt: 90th percentile 2.8 px, within 1 px 33%, within 2 px 79%; its radial part a median 0.5 px). No model
   can be shown to be nearer than that to single clicks. Young repeat lengths agree within tolerance in 17 of 20 pairs.
2. **The exit does not stay put in a frame that only follows the grain's centre.** The annotator's own exit carried
   from the grain's nearest other trace misses the traced one by a median 1.6 px on ld, 2.2 on m2, 2.4 on m1 and
   4.4 px on the wild type (pooled 2.5 px: 8 degrees round the rim, radial part 1.1 px). The simplest reading is that
   grains turn and take the exit with them; it was not shown directly. Either way one exit per grain for the whole
   movie is wrong for many grains, and pooling has to be local in time.
3. **Where the grain is.** A trace's `view_offset` is where the labelling tool showed the grain when it was traced;
   movie 2 and parts of ld and movie 1 were traced in a view that did not follow the grain (offset 0 while the grain
   moved up to 35 px). The present tool's following (`Bench.follow`, `realdata.grain_offsets`) puts the exit far nearer
   the grain's radius where the two differ by more than 0.5 px (ld 9 traces, m2 24, m1 14: median |exit radius - r|
   1.8 / 1.4 / 1.1 px against 6.7 / 3.5 / 3.4 px), so the grain's place is census + following throughout (it equals
   the view offset on the wild type and most of movie 1). In the end-to-end tables the grain is where the stored
   reading has it (census + its drift).

## Method

**The keypoint network** (`build.py`, `train.py`): the tip detector's version 3 recipe with the exit as the point.
Inputs: its five channels (`prototypes/tip_detector/common3.py`: the 3-bin mean less its local median, its changes
over 6 / 12 / 24 bins and from the reference bins) on a crop centred on the grain where it is at that bin. Network and
loss unchanged (U-Net 16-32-64-128 with BatchNorm, CenterNet focal loss, a weak second head for the traced body).
Targets: a Gaussian (sigma 1.5 px) at the exit; nothing on a grain without a tube. The loss counts only within
r + 10 px of the labelled grain's centre (and 6 px round its exit): a neighbour's exit, which nobody labelled, may lie
anywhere else. Samples (2543 over the four movies, 208 MB):

| kind | what | ld | m2 | m1 | wt |
|---|---|---|---|---|---|
| trace | a FULL or PARTIAL trace at its bin: exit = its first click, body = its path (4 traces at bins without full inputs left out) | 116 | 66 | 85 | 97 |
| near | the same trace at bins b - 4, - 2, + 2, + 4, + 7: the exit moved with the grain by the tool's offsets (only where the grain moved <= 1.5 px, after the human's first visible bin, and not itself traced); no body | 479 | 267 | 295 | 378 |
| pre | bins before the human onset bracket (last absent bin - 1, 2, 4, 6, 9, 12, 18, 24, 36, 48): NO exit | 188 | 181 | 204 | 159 |
| none | "no tube" traces; ten bins of a grain that never emerged: no exit | 1 | 12 | 11 | 4 |

Augmentation: any rotation about the grain's centre, mirror, +/- 4 px, then the tip detector's gain / offset / noise /
blur; 80 px crops out of 128 px extractions. Batches: the movies equally often; 30% traces, 40% near, 30% without a
tube; young traces (< 15 px) and their near samples twice as often. Schedule: the tip detector's (2500 steps of 16,
AdamW, one cycle), fixed; nothing of a held-out movie is looked at, no early stopping. A training takes 3 to 7 minutes
on the shared laptop (MPS).

**Reading it** (`infer.py`, `common.py`): the heat map of a 96 px crop round the grain; the exit is its strongest point
within r + 10 px of the grain's centre, refined to the centre of mass of the 7 x 7 pixels round it. **Pooled over
time:** each bin's map is moved onto the grain's centre at that bin (the per-bin offsets), the maps are averaged, and
the peak of the average is the exit in the grain's frame; its value is the confidence. The network is trained to
answer nothing before the onset, so a window should need no onset: pooling from the reading's onset on scores as
pooling every bin does (55 and 56 of 93 below); its response on tubeless grains was not measured (the onset question).

**The simple alternatives** (`baselines.py`), all of which only answer "how far out" along a GIVEN direction:
- census circle: radius r;
- visible edge, as the tracker has it: r + `exit_edge` on the mean of the first three bins, nearest of 72 directions,
  clipped at +/- 4.66 px (`tiptraj.lengths`), WITHOUT the reader's constant;
- visible edge, calibrated: r + a + b x that offset, two numbers fitted on the training movies (least absolute
  deviations);
- rim-profile ridge: the radial offset regressed on oriented radial profiles of the five input channels at the trace's
  bin (median over +/- 8 degrees of the direction and mean of the flanks 16-40 degrees either side, r - 12 .. r + 10
  px: 450 numbers), ridge strength by grouped cross-validation over the training movies' grains.

**Evaluation** (`collect.py`, `tables.py`), leave one movie out: movie T is judged with the network trained on the
other three; the calibrated edge's line, the ridge and every length constant of a fold come from its three training
movies. (a) the exit itself against the annotator's, for every FULL or PARTIAL trace; (b1) young scored FULL traces,
length = straight distance from the exit to the ANNOTATOR'S apex + c; (b2) the same traces where the stored reading
has a tip, length = exit to the READING'S tip + c, against the reading's own length (at its sample nearest the trace's
frame), the grain where the reading has it. A hit is |length - traced| <= max(2 px, 10%). c is the median of traced -
measured over the training movies' young scored traces, per method; for the network it is the constant of the
annotator's own exits there (its exits on its training movies are in-sample and would say the same). So in the length
tables every rule has its own constant and a mere shift does not count; in (a) the census circle and the visible edge
stand as they are, unshifted. The rules that need a direction are given the annotator's exit angle in (a) and (b1),
which favours them; in (b2) also the reading's own tip direction ("label-free" rows). Intervals: paired bootstrap over
grains, 95% (4000 resamples). Stored readings: the four-movie bench's
(`runs/research/four_movies/bench/{ld,m2,m1,wt}_base`, SparseTrack 0.9.1; each movie read with a tip detector that
never saw it: ld tip3_m2m1, m2 tip3_ldm1, m1 tip3_ldm2, the wild type the shipped one). ld is read by the change
reader but for 3 grains; m2 (22 of 24 grains), m1 and the wild type by the tip-trajectory reader.

### What was fixed beforehand, and what was looked at

Fixed before any held-out number of the network: its inputs, targets, sampling and schedule, the search radius
(r + 10 px), the window named as the headline (+/- 12 bins), the rule for the constants. The sub-pixel window (7 x 7)
was set on a synthetic test (5 x 5 was biased by 0.2 px), not on any held-out number.

Looked at before the folds were trained, for bugs only: a pilot of the wild-type fold (ld + m2 + m1, a longer schedule,
3000 steps of 24; started before the schedule was cut to the tip detector's), run through maps, decoding and tables.
Its wild-type numbers were seen (young scored traces: to the annotator's apex 22 of 26, to the reading's tip 14 of 19;
the fold's own: 24, and 14 to 15); the network, its reading and the rules above were not changed afterwards. Added
after the pilot and before any fold's number: (b2) over the tip-trajectory reader's traces alone, with constants from
such traces (a reader's tips and constants are its own; the change reader's differ). The wild type's share of that
count was therefore known from the pilot when the count was added; movie 2's and movie 1's were not. Treat it as less
clean than the count over all readings.

Every window is listed (0, 3, 6, 12, 24 bins, every bin); choosing among them by these tables would be choosing on the
test folds. One training per fold, one seed: the run-to-run spread is unknown but for the pilot, which differs from its
fold by 2 hits of 26 and at most 1 of 19. The gross misses were not looked at one by one (`sheet.py` makes the contact
sheets; they were not made).

## Results (each movie judged by the fold that never saw it)

### (a) Where the exit is

All 368 traces, then the 109 young scored ones. "Radial" = distance from the grain's centre, predicted - annotator's.
The four rules are given the annotator's angle, so their 2D error is their radial error.

| method | all: 2D median | 90th pct | within 1 px | within 2 px | radial: median abs (signed) | radial within 1 px | young: 2D median | within 2 px | radial: median abs (signed) | radial within 1 px |
|---|---|---|---|---|---|---|---|---|---|---|
| census circle (given the angle) | 1.65 | 4.4 | 32% | 60% | 1.65 (+0.90) | 119 | 1.35 | 67% | 1.35 (+0.84) | 42 |
| visible edge, as the tracker (given the angle) | 1.76 | 4.8 | 30% | 57% | 1.76 (+1.05) | 112 | 1.76 | 61% | 1.76 (+1.30) | 26 |
| visible edge, calibrated (given the angle) | 1.19 | 4.0 | 42% | 70% | 1.19 (+0.01) | 155 | 0.86 | 84% | 0.86 (-0.08) | 60 |
| rim-profile ridge (given the angle) | 1.26 | 4.2 | 43% | 67% | 1.26 (-0.17) | 159 | 0.87 | 78% | 0.87 (-0.27) | 61 |
| **network, that bin alone** | 1.72 | 13.2 | 26% | 58% | 1.03 (-0.06) | 178 | 1.36 | 73% | 0.90 (+0.01) | 61 |
| network, pooled over +/- 3 bins | 1.79 | 13.8 | 26% | 57% | 0.98 (-0.13) | 186 | 1.35 | 72% | 0.81 (+0.06) | 64 |
| network, pooled over +/- 6 bins | 1.79 | 8.9 | 27% | 57% | 0.94 (-0.16) | 189 | 1.28 | 72% | 0.80 (+0.11) | 64 |
| **network, pooled over +/- 12 bins** | 1.85 | 7.7 | 26% | 55% | 0.93 (-0.08) | 196 | 1.31 | 70% | 0.76 (+0.16) | 66 |
| network, pooled over +/- 24 bins | 1.84 | 7.3 | 26% | 55% | 0.94 (-0.07) | 192 | 1.34 | 67% | 0.74 (+0.16) | 68 |
| network, pooled over every bin | 2.30 | 11.8 | 19% | 44% | 1.04 (-0.12) | 176 | 1.84 | 53% | 0.88 (-0.10) | 60 |
| (the annotator's exit carried from the grain's nearest other trace) | 2.51 | 9.2 | 18% | 43% | 1.13 (+0.14) | 166 | 1.75 | 54% | 0.92 (+0.19) | 58 |
| (the annotator's own repeat, 43 pairs) | 1.22 | 2.8 | 33% | 79% | 0.50 | | | | | |

Per movie (2D median px, radial median abs px, share within 2 px), all traces / young scored:

| method | ld (116 / 30) | m2 (67 / 25) | m1 (86 / 28) | wt (99 / 26) |
|---|---|---|---|---|
| census circle | 1.71, 1.71, 58% / 2.12, 2.12, 47% | 1.74, 1.74, 61% / 1.35, 1.35, 64% | 1.31, 1.31, 67% / 0.92, 0.92, 89% | 1.92, 1.92, 56% / 1.54, 1.54, 69% |
| visible edge, as the tracker | 1.23, 1.23, 70% / 1.50, 1.50, 70% | 1.76, 1.76, 57% / 1.86, 1.86, 56% | 2.01, 2.01, 50% / 1.97, 1.97, 50% | 2.03, 2.03, 48% / 1.69, 1.69, 65% |
| visible edge, calibrated | 1.09, 1.09, 71% / 1.07, 1.07, 73% | 1.21, 1.21, 67% / 0.81, 0.81, 84% | 1.13, 1.13, 77% / 0.75, 0.75, 93% | 1.51, 1.51, 66% / 1.01, 1.01, 88% |
| network, that bin alone | 1.71, 1.15, 59% / 1.63, 1.44, 67% | 1.56, 0.95, 59% / 1.39, 0.88, 58% | 1.49, 0.73, 62% / 1.13, 0.62, 82% | 1.91, 1.08, 53% / 1.34, 0.69, 85% |
| network, +/- 12 bins | 1.75, 1.08, 58% / 1.64, 1.44, 60% | 1.42, 0.73, 56% / 1.30, 0.59, 62% | 1.58, 0.80, 60% / 0.96, 0.62, 82% | 2.04, 1.14, 47% / 1.39, 0.67, 77% |

- **In 2D the network does not beat rules that are handed the direction.** Median 1.7 to 1.9 px from the click over
  all traces (1.3 px on young ones; the annotator's own repeat 1.2 px), within 2 px for 55-58% (census circle 60%,
  calibrated edge 70%). It finds the direction itself, a median 5 degrees off (3-4 on young traces). It has a tail:
  the 90th percentile is 13 px from one bin (m1: 20 px) and 7.7 px pooled over +/- 12 bins (m1: 17 px).
- **Its radial part is better than the tracker's two rules as they stand, and pooled over time better than the
  calibrated edge.** Radial part within 1 px, all traces: from one bin +59 [+32, +87] over the census circle and +23
  [-3, +48] over the calibrated edge; pooled over +/- 12 bins +77 [+50, +105] and +41 [+17, +66]. Much of the margin
  over the first two is their shift (a median +0.90 and +1.05 px too far out), which a constant takes off in lengths;
  the network is unshifted without one (-0.1 px). On young scored traces: +19 [+6, +32] and +24 [+11, +37] over the
  census circle, level with the calibrated edge (+1 [-11, +14], +6 [-6, +18]).
- **The confidence (the pooled map's value) sorts the errors.** Median 1.1 px and 85% within 2 px above 0.5 (46
  traces), 1.7 px from 0.3 to 0.5 (170), 2.5 px from 0.15 to 0.3 (128), 4.7 px from 0.05 to 0.15 (21).
- **The tracker's visible-edge rule is no better than the bare census circle.** Unshifted it is nearer on ld only
  (young: 1.50 against 2.12 px; m2 1.86 / 1.35, m1 1.97 / 0.92, wt 1.69 / 1.54). With each rule's own constant, in
  lengths (b1), the two are level: 79 against 80 of 109 (by movie 20 / 21 / 20 / 18 against 20 / 17 / 26 / 17).
- **Two numbers repair it**: exit radius = r + a + b x edge with a = -0.81 .. -1.11 px and b = 0.41 .. 0.54 in the four
  folds (all four movies: -0.98 + 0.46 x edge). Held out: radial median 1.19 px (all) and 0.86 px (young), within 1 px
  for 155 of 368 (+36 [+15, +57] over the census circle) and 60 of 109 (+18 [+8, +29]). The tip-trajectory reader's
  own constant (c = -0.9 px) already holds the shift; what is wrong is the slope.
- The ridge on 450 rim-profile numbers reaches the calibrated edge's level (1.26 / 0.87 px), not beyond.
- Tubes from inside the outline (22): the rules miss by 6-8 px, the network by a median 4.4 px (within 2 px: 4 of 22).

### (b1) Young tubes, length to the annotator's apex (isolates the exit)

| method | ld | m2 | m1 | wt | pooled | vs census circle | vs visible edge |
|---|---|---|---|---|---|---|---|
| (the annotator's exit) | 30/30 | 25/25 | 28/28 | 26/26 | 109/109 | +29 [+19, +40] | +30 [+21, +40] |
| census circle (given the angle) | 20/30 | 17/25 | 26/28 | 17/26 | 80/109 | | +1 [-10, +11] |
| visible edge, as the tracker (given the angle) | 20/30 | 21/25 | 20/28 | 18/26 | 79/109 | -1 [-11, +10] | |
| visible edge, calibrated (given the angle) | 24/30 | 21/25 | 26/28 | 23/26 | 94/109 | +14 [+6, +24] | +15 [+7, +24] |
| rim-profile ridge (given the angle) | 19/30 | 19/25 | 27/28 | 24/26 | 89/109 | +9 [+3, +16] | +10 [0, +20] |
| **network, that bin alone** | 21/30 | 17/25 | 23/28 | 24/26 | 85/109 | +5 [-6, +17] | +6 [-5, +18] |
| network, pooled over +/- 3 bins | 20/30 | 17/25 | 23/28 | 24/26 | 84/109 | +4 [-7, +15] | +5 [-6, +17] |
| network, pooled over +/- 6 bins | 20/30 | 18/25 | 23/28 | 24/26 | 85/109 | +5 [-6, +17] | +6 [-6, +18] |
| **network, pooled over +/- 12 bins** | 21/30 | 19/25 | 23/28 | 24/26 | 87/109 | +7 [-4, +18] | +8 [-3, +20] |
| network, pooled over +/- 24 bins | 21/30 | 21/25 | 24/28 | 23/26 | 89/109 | +9 [-1, +20] | +10 [-1, +22] |
| network, pooled over every bin | 20/30 | 21/25 | 20/28 | 19/26 | 80/109 | 0 [-13, +14] | +1 [-11, +13] |
| (the annotator's exit carried from the nearest other trace) | 24/30 | 20/25 | 21/28 | 13/26 | 78/109 | -2 [-16, +12] | -1 [-14, +12] |

The network against the visible edge per movie (+/- 12 bins): ld +1 [-5, +8], m2 -2 [-7, +4], m1 +3 [-3, +9], wt +6
[+2, +10]. **The learned exit's gain over the two rules the tracker has is not established on this table**, and it is
below the calibrated edge, which is handed the direction. Read with (a): a rule right about the radius within 1 px for
60 young traces turns that into 94 lengths; the network, as right about the radius (61 to 66), reaches 85 to 87: it
must also find the direction, and about one young trace in ten is a gross miss (90th percentile 10 px from one bin,
5.6 px pooled).

### (b2) Young tubes, length to the stored reading's own tip (end to end)

Young scored traces without a tip in the reading (misses for every method, in no table): ld 2 of 30, m2 4 of 25, m1 3
of 28, wt 7 of 26. The reading's tip lies a median 2.4 / 1.7 / 1.5 / 1.5 px from the annotator's apex, its direction
from the grain 6 / 4 / 3 / 4 degrees from the annotator's exit direction. (The wild type's own count is 8 of 19 here,
9 in the question above: g027 misses the tolerance by 0.12 px in this re-scoring; the difference was not run down.)

| method | ld | m2 | m1 | wt | pooled | vs the reading's own length | vs census circle along the tip's direction |
|---|---|---|---|---|---|---|---|
| the reading's own length | 19/28 | 15/21 | 16/25 | 8/19 | 58/93 | | -4 [-13, +5] |
| (the annotator's exit) | 19/28 | 21/21 | 23/25 | 17/19 | 80/93 | +22 [+11, +33] | +18 [+7, +29] |
| census circle, given the annotator's angle | 16/28 | 13/21 | 17/25 | 15/19 | 61/93 | +3 [-6, +12] | -1 [-6, +4] |
| visible edge, given the annotator's angle | 16/28 | 12/21 | 15/25 | 9/19 | 52/93 | -6 [-15, +3] | -10 [-21, +1] |
| visible edge, calibrated, given the annotator's angle | 14/28 | 15/21 | 20/25 | 11/19 | 60/93 | +2 [-6, +10] | -2 [-10, +7] |
| rim-profile ridge, given the annotator's angle | 16/28 | 14/21 | 21/25 | 15/19 | 66/93 | +8 [-1, +18] | +4 [-5, +13] |
| census circle along the tip's direction, label-free | 18/28 | 13/21 | 18/25 | 13/19 | 62/93 | +4 [-5, +13] | |
| visible edge along the tip's direction, label-free | 18/28 | 13/21 | 16/25 | 10/19 | 57/93 | -1 [-9, +7] | -5 [-15, +6] |
| visible edge, calibrated, along the tip's direction, label-free | 18/28 | 16/21 | 18/25 | 12/19 | 64/93 | +6 [0, +12] | +2 [-6, +11] |
| rim-profile ridge along the tip's direction, label-free | 16/28 | 13/21 | 18/25 | 14/19 | 61/93 | +3 [-7, +13] | -1 [-8, +7] |
| **network, that bin alone** (label-free) | 15/28 | 17/21 | 18/25 | 15/19 | 65/93 | +7 [-3, +17] | +3 [-7, +13] |
| network, pooled over +/- 3 bins | 15/28 | 17/21 | 18/25 | 14/19 | 64/93 | +6 [-5, +17] | +2 [-8, +12] |
| network, pooled over +/- 6 bins | 16/28 | 17/21 | 18/25 | 14/19 | 65/93 | +7 [-4, +18] | +3 [-7, +13] |
| **network, pooled over +/- 12 bins** (label-free) | 17/28 | 18/21 | 17/25 | 14/19 | 66/93 | +8 [-2, +18] | +4 [-6, +13] |
| network, pooled over +/- 24 bins | 17/28 | 19/21 | 19/25 | 14/19 | 69/93 | +11 [+1, +21] | +7 [-3, +17] |
| network, pooled over every bin | 15/28 | 17/21 | 13/25 | 11/19 | 56/93 | -2 [-14, +10] | -6 [-18, +6] |
| network, pooled from the reading's onset on | 15/28 | 17/21 | 12/25 | 11/19 | 55/93 | -3 [-16, +9] | -7 [-19, +5] |

Per movie against the reading's own (+/- 12 bins): ld -2 [-7, +3], m2 +3 [0, +8], m1 +1 [-5, +7], wt +6 [+1, +11]; the
annotator's exit: ld 0 [-6, +6], m2 +6 [+2, +11], m1 +7 [+2, +12], wt +9 [+5, +13]. **Over all readings the learned
exit's gain is not established** (+8 [-2, +18] over the readings' own, +4 [-6, +13] over the bare circle along the
tip's direction). On ld, read by the change reader, not even the annotator's exit beats the reading's own length.

Only the grains the tip-trajectory reader read (ld 3 traces, m2 21, m1 25, wt 19), constants from such traces:

| method | ld | m2 | m1 | wt | pooled | vs the reading's own length | vs census circle along the tip's direction |
|---|---|---|---|---|---|---|---|
| the reading's own length | 3/3 | 15/21 | 16/25 | 8/19 | 42/68 | | -3 [-12, +6] |
| (the annotator's exit) | 2/3 | 21/21 | 21/25 | 17/19 | 61/68 | +19 [+11, +28] | +16 [+6, +27] |
| census circle along the tip's direction, label-free | 2/3 | 12/21 | 18/25 | 13/19 | 45/68 | +3 [-6, +12] | |
| visible edge along the tip's direction, label-free | 3/3 | 16/21 | 16/25 | 10/19 | 45/68 | +3 [-3, +9] | 0 [-9, +9] |
| visible edge, calibrated, along the tip's direction, label-free | 2/3 | 16/21 | 18/25 | 12/19 | 48/68 | +6 [+1, +11] | +3 [-5, +12] |
| rim-profile ridge along the tip's direction, label-free | 2/3 | 13/21 | 18/25 | 14/19 | 47/68 | +5 [-4, +14] | +2 [-6, +10] |
| **network, that bin alone** | 3/3 | 17/21 | 19/25 | 15/19 | 54/68 | +12 [+3, +21] | +9 [+1, +18] |
| network, pooled over +/- 6 bins | 3/3 | 18/21 | 19/25 | 14/19 | 54/68 | +12 [+3, +22] | +9 [0, +19] |
| **network, pooled over +/- 12 bins** | 3/3 | 20/21 | 19/25 | 14/19 | 56/68 | +14 [+5, +23] | +11 [+2, +21] |
| network, pooled over +/- 24 bins | 3/3 | 19/21 | 20/25 | 15/19 | 57/68 | +15 [+6, +24] | +12 [+3, +21] |
| network, pooled over every bin | 3/3 | 17/21 | 12/25 | 10/19 | 42/68 | 0 [-11, +11] | -3 [-15, +9] |
| network, pooled from the reading's onset on | 3/3 | 17/21 | 11/25 | 10/19 | 41/68 | -1 [-12, +10] | -4 [-16, +8] |

So for the reader the question came from, the learned exit takes back about three quarters of what the annotator's
own exit would (+14 of +19), with the sign on each of its three movies (m2 +5 [+1, +10], m1 +3 [-3, +9], wt +6
[+1, +11]); the calibrated edge takes back a third (+6 [+1, +11]), and is not shown to beat the bare circle along the
same direction (+3 [-5, +12]). Two cautions: this count was added knowing the pilot's wild-type share of it (above),
and it is a re-measurement of stored tips by a straight line: what a better start does inside the reader (onsets,
growth bounds, the non-decreasing fit, lengths along the arc) is not known.

### Pooling over time, older tubes

- **A window helps the tail, not the middle.** From one bin to +/- 12 bins the young traces gain 1-2 lengths on every
  table and the gross misses shrink (90th percentile 13 -> 8 px over all traces); +/- 24 bins is level or a little
  better (not chosen beforehand). **Every bin of the movie (one exit per grain) loses it all**: 80 of 109, 56 of 93,
  42 of 68, the level of the rules or of the readings themselves; on the wild type its 2D error is 3.0 px.
- **Older tubes (>= 15 px, 177 scored traces with a route): no gain from any exit.** The reading's own route measured
  from the exit to its tip (`Movie.along`, after prototypes/four_movies/exit_oracle.py) + c: the annotator's exit 101
  against the readings' own 110 (-9 [-22, +3]), the network 93 (-17 [-33, -2]), the rules 89-94. By movie the
  annotator's exit against the reading's own: ld 44 / 57 of 70, m2 18 / 20 of 29, m1 14 / 11 of 22, wt 25 / 22 of 56:
  the loss is the change reader's ld, and on the three tip-trajectory movies the annotator's exit is level (57 against
  53 of 107; the network 52; no interval computed). (The brief's form, reading's length + (drawn start - exit) along
  the route's first direction, said the same on the earlier 0.8.8 readings: 98 against 100 of 173 with the
  annotator's exit.) Under this re-measurement a long tube's length error is not at its start.

| confidence (+/- 12 bins) | traces (all) | 2D error median | within 2 px | young scored traces | length to the annotator's apex in tolerance |
|---|---|---|---|---|---|
| 0 to 0.05 | 2 | 6.70 | 0% | 1 | 0/1 |
| 0.05 to 0.15 | 21 | 4.70 | 29% | 10 | 6/10 |
| 0.15 to 0.3 | 128 | 2.53 | 41% | 30 | 26/30 |
| 0.3 to 0.5 | 170 | 1.65 | 62% | 52 | 43/52 |
| 0.5 to 1 | 46 | 1.12 | 85% | 15 | 12/15 |

### What failed or did not help

- One exit per grain (the network pooled over every bin or from the reading's onset on; the annotator's own exit
  carried from another trace).
- The tracker's visible edge at full weight: level with the bare census circle in lengths, worse unshifted on three
  movies of four.
- A bigger simple model: the ridge on 450 rim-profile numbers against two numbers.
- Re-measuring older tubes from any exit, the annotator's included.
- Tubes from inside the outline: 22 traces are too few to teach them (they were kept in training and scoring).
- The network over ALL stored readings (+8 [-2, +18]) and against the rules on lengths to the annotator's apex
  (+7 [-4, +18]): gains of the expected sign whose intervals reach zero. The change reader's ld gains nothing.
- The network in 2D against rules handed the annotator's direction: no nearer, and a tail of gross misses.

### Not tried

- The tube-probability map as an input channel: the shipped maps (`tubes_bn_real_ld_m2`) were trained on ld's and
  movie 2's traces, their bodies starting at these very exits, so two folds could not be judged with it; the
  four-movie study's fold maps would allow it.
- The onset question (optional in the brief): `onset.py` is written (first bin from which the response stays high,
  scored as the repository scores onsets, paired with the stored readings') and was NOT run.
- A second training seed for the folds; the grain's rotation (only a window in time); the network given the reader's
  tip or body as a hint, which would attack its gross misses; a look at the gross misses; the function inside the
  tracker.

## Recommendation

1. **First, the cheap one: let the tip-trajectory reader trust the visible edge by half.** In `tiptraj.lengths` the
   edge term enters at weight 1 (`- np.clip(F[:, EDGE], -ec, ec)`); give it a weight (~0.46 by all four movies) and
   re-fit c with it in the reader's own tuning. The evidence: the slope alone is worth +15 [+7, +24] of 109 on lengths
   to the annotator's apex; end to end, as a straight re-measurement along the tip's direction, 48 against the
   readings' own 42 of 68 (+6 [+1, +11]), though not shown better than no edge term at all there (45; +3 [-5, +12]).
   One number, no network.
2. **Then the learned exit for the tip-trajectory reader's young tubes, behind a parameter, judged against (1).**
   After the Viterbi, where the chosen tip is within ~15 px of the exit: length = |tip - (grain centre + exit)| + c,
   the exit from `infer.exit_track(..., window=12)` on the reading's drift (the reader's stored tips are in the
   grain's frame, census + drift; the exit is relative to the grain's centre at that bin; `collect.py` `base` has the
   conversion these tables used), c from the annotator's exits on the labelled movies (+0.25 .. +0.44 px over the
   folds). The re-measurement says 56 against 42 of 68 young traces on movies it never saw (+14 [+5, +23]; +11
   [+2, +21] over the bare circle along the tip), with the cautions under (b2). Fall back to the reading's own length
   where the confidence is low: under ~0.15 the exit is a median 4.7 px off (a threshold read off the held-out table,
   itself untested). Keep the arc for older tubes, and never use one exit for a whole movie. It has to run inside the
   reader and be scored end to end by the four-movie bench before it is believed; it costs about 6 s a grain.
3. **Leave alone:** the change reader's lengths (ld: nothing here beats them, not even the annotator's exit) and all
   older tubes.

## The inference function (not integrated)

`prototypes/exit_point/infer.py`, with `models/exit_all.pt` (the same recipe on all four movies' traces, 2 MB; it
cannot be judged, every labelled movie is in it):

```python
from prototypes.exit_point.infer import exit_track, predict_exit
from sparsetrack.tiptraj import drift_per_bin

drift = drift_per_bin(res, rs, nb)                         # (n_bins, 2): where the reading `res` has its grain
trk = exit_track(cache_dir, (g["x"], g["y"], g["r"]), drift, range(onset_bin, nb), window=12)
trk["exit"][i], trk["confidence"][i]                       # the exit at trk["bins"][i], pooled over +/- 12 bins
one = predict_exit(cache_dir, (g["x"], g["y"], g["r"]), drift, range(onset_bin, onset_bin + 25))
one["exit"], one["confidence"]                             # (dx, dy) in the grain's frame, pooled over those bins
```

At bin b the exit lies at `(x, y) + drift[b] + exit` in reference coordinates. `exit_track` gives every bin its own
exit from the bins within +/- `window` of it (`window=0`: that bin alone; one pass over the grain): the setting the
tables judged. `predict_exit` pools every bin it is given into one exit (right only while the exit stays put in the
grain's frame) and also returns each bin's own peak (`per_bin`). The confidence is the pooled heat map's value at the
exit (0..1). Bins without inputs (before ref_start + 1, after n_bins - 2) are dropped from the answer. Cost: the five
input channels of a 96 px crop per bin (the quick path of `common._Fast`, equal to the tip detector's inputs) and one
small network pass: 6 s for a grain's 354 bins on the shared laptop (wild-type grain g005). A `CacheInputs(cache_dir)`
may be passed instead of the directory to share the open cache between grains, and a loaded network
(`common.load_net`) instead of the checkpoint path.

## Files

- `common.py` movies, the labelled exits, where a grain is, the quick input path, heat-map decoding (sub-pixel peak,
  the grain's frame, pooling), the bootstrap; `build.py` samples; `train.py`; `folds.sh` the five networks, each
  fold's held-out movie read straight after its training;
- `infer.py` the network on one grain (`exit_track`, `predict_exit`, `grain_heat`); `maps.py` heat maps of every
  labelled grain at every bin; `baselines.py` census circle, visible edge, calibrated edge, rim-profile ridge;
- `collect.py` per trace: the annotator's exit and apex, the rules' inputs, the stored reading at that bin (`base`),
  the network's exits decoded from its maps (`net`); `tables.py` the held-out tables; `tables_exit.md` its output;
  `onset.py` the onset question (not run); `sheet.py` contact sheets (not run);
- `models/exit_all.pt`; `tests/test_exit_point.py` (9 tests: peaks, the grain's frame, pooling on a moving grain, the
  bootstrap, the inference functions on a synthetic cache with a stand-in network, the quick inputs equal to the tip
  detector's, the shipped network on a cache).
- Outputs under `runs/research/exit_point/` (git-ignored): `offsets_<movie>.npz`, `samples_<movie>.{npy,npz}`,
  `exit_<training movies>.pt`, `exit_all.pt`, `pilot_ldm2m1.pt`, `maps/<net>__<movie>.npz`,
  `records_<movie>.{json,npz}`, `net_<net>__<movie>.json`, `series_<net>__<movie>.npz`, `tables_exit.{md,json}`, logs.

Reproduce (one Python process at a time; about an hour in all on the shared laptop). The per-bin grain offsets
`runs/research/exit_point/offsets_<movie>.npz` are the labelling tool's following, `realdata.grain_offsets(movie)`
saved per grain as `prototypes/tip_detector/offsets.py` saves them into its own folder (`Mov` falls back to those):

```
python -m prototypes.exit_point.build ld m2 m1 wt
python -m prototypes.exit_point.collect base ld m2 m1 wt
zsh prototypes/exit_point/folds.sh                            # five trainings; maps and exits of each held-out movie
python -m prototypes.exit_point.tables --prefix exit_ > prototypes/exit_point/tables_exit.md
python -m pytest -q -p no:cacheprovider tests/test_exit_point.py
```
