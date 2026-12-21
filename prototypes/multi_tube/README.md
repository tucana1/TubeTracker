# More than one tube from one grain: a first detector (research prototype, 19 Nov - 3 Dec 2026)

**Question.** The investigator expects mutants whose pollen grains put out more than one tube. Every reader in
`sparsetrack` assumes one tube per grain and every human label traces one. Can the existing pieces (the tube
network's maps and the arrival flood) say, per grain, how many tubes are the grain's OWN, and give each further
tube's exit angle, start and length curve - without mistaking the tubes of other grains, which pass, touch and cross
everywhere in the crowded movies, for a second tube?

**Answer (first version; rules frozen at commit 113715b).**

- On synthetic two-tube grains it works: 18 of 19 found (recall 0.95, 95% CI 0.75-0.99), all 18 flagged grains truly
  two-tube (precision 1.00, 0.82-1.00), none of 32 one-tube or tubeless grains flagged. Two movies only, one of them
  used during development; on the held-out one 6 of 7 found (0.86, 0.49-0.97).
- On the four real movies (293 census grains, none known to have two tubes) it flags 13 grains (ld 0, m2 2, m1 6,
  wt 5). I looked at every one: **none is a convincing second tube.** Two are possible short stubs (m2 g065,
  wt g026); the other 11 are rim marks or docked bodies (5), grains that moved or a tube that shifted (3), a foreign
  tube grazing or turning at the rim (2) and a tube from between two touching grains (1).
- The rule that removed most false second tubes (a foreign tube passing under the grain and out the far side) also
  refuses real first tubes: the one synthetic miss, and at least one clear case on movie 2 (g106; two more probable).
- So this is a screen that brings 293 grains down to 13 to look at, not a counter to trust on its own, and whether it
  finds real second tubes is unknown: the synthetic scenes are easier than the real movies in exactly the ways that
  matter (0 false flags there, 11 here), and no movie on this machine has a known two-tube grain.

There is no multi-tube annotation and the mutant movie is not on this machine. The audit is my (Claude's) reading of
contact sheets, not the investigator's.

**10 Dec: the follower as a check on the screen's tubes** (`follow_check.py`; real tubes on both sides). The
follower (`sparsetrack/follow.py`) is told a tube's body and marks that tube's growing tip; a rim mark has none. It
is started on each counted tube where the screen first reads it 15 px long and run 40 bins, each movie with the
network that never saw it. A tube passes if the follower answers in at least 30% of its steps and the tube grows at
least 5 px.

| | real first tubes that pass (one-tube grains, 30 a movie) | flagged grains that keep two passing tubes |
|---|---|---|
| the screen alone | 120/120 | 13/13 (11 judged not real, 2 possible stubs) |
| tip support >= 0.5 (the evidence the screen already had) | 114/120 | 8/13 |
| the follower | 110/120 | 5/13 (m1 g033 rim, m1 g059 neighbour, wt g016 and g019 foreign, wt g037 moved) |
| both | 105/120 | 3/13 (m1 g059, wt g019, wt g037) |

Four of the five rim marks and two of the three moved grains go; foreign tubes and a neighbour's tube stay, as they
must (they are growing tubes; whose they are is the screen's question, not the follower's). The cost: one real first
tube in twelve is refused by the follower (one in eight with tip support too), nearly all slow tubes (the screen
itself reads 3-15 px of growth in those 40 bins) - a second tube that stays a short stub would be refused the same
way, and both "possible stub" grains (m2 g065, wt g026) are among those dropped. The thresholds were read off a
four-point grid on these 13 grains (7, 5, 5, 5 left), so the 13 -> 5 is not a held-out number; the pass rate of first
tubes is. Synthetic two-tube grains were not re-run (their caches are deleted and the follower has never seen a
synthetic tube). `scripts/screen_two_tubes.sh` now ends with this check and lists which flagged grains keep two
confirmed tubes; on the wild type's app folder (shipped networks) 6 flagged -> 3.

**16 Dec: a second screen on another principle, and the two together** (`rim_tracks.py`, `both.py`;
`scripts/screen_two_tubes.sh` runs both). The crossing tracer (`sparsetrack/crossing.py`) is started all round the rim at
every second bin and what leaves at about the same angle is linked through time. An own tube is born short at the rim and
grows; a neighbour's tube that reaches the rim is long from its first look (the tracer walks back along it). The case that
defeats this - a foreign tube passes under the grain and comes out on the far side, born short and growing - is told by
what lay at the rim elsewhere when it was born: something arrived first. Tubes bent back on themselves and grains that
touch others are left out.

| | this one | the first screen (arrival times) | both |
|---|---|---|---|
| real grains flagged, of 293 (none known to have two tubes; all looked at, none convincing) | 7 | 13 | **1** (wild type g046: a tube passing beneath) |
| synthetic, two tubes: found, of 19 | 15 | 18 | 15 |
| synthetic, one tube or none: flagged, of 32 | 0 | 0 | 0 |
| the wild type as the app analysed it, 63 grains | 5 | 6 | 0 |
| **fresh synthetic movies (seeds 2 and 3, made afterwards)**, two tubes: found, of 20 | 12 | 19 | **11** (55%, 95% interval 34-74%) |
| ... one tube or none: flagged, of 29 | 0 | 0 | 0 |

The rim screen's limits were set with the real grains and these synthetic ones in view (looks at least 12, a tube at
least 14 px long at the end); on the fresh ones, made once they were fixed, it finds fewer (12 of 20; half of what it
misses are second tubes it saw and took for passing ones, the rest short). So read the result in two steps: grains both
screens give are two-tube grains with hardly an exception, but only about half of them; the grains only one gives hold
most of the rest among tubes that pass by, and are to be looked at (19 of the 293 real grains). A mutant is told from
the wild type by how many grains both give: in 293 grains of wild-type-like movies, one.

**21 Dec: in the analysis and the app.** Both screens are in the package now (`sparsetrack/multi_tube.py`, the first;
`sparsetrack/rim_tracks.py`, the second; `sparsetrack/two_tubes.py` runs both on every grain of an analysis, about 3 s a
grain, from the grain's drift as the analysis has it - within 0.01 px of what the screens followed themselves for 62 of
63 wild-type grains). A reading gets `second_tube` (found by "both", "arrival" or "rim"; the exit angle, the start, the
length by time step, routes for drawing) and a flag. The app counts a grain as having two tubes where both found one and
the grain touches no other, or where a person says so (key 2), draws the second tube, and lists what one screen alone
found without counting it. On the wild type as the app analyses it the package gives the prototype's table: 11 grains
by one screen, none by both. The prototype's scripts here still run (`detect.py` now only points to the package).

## What makes a tube the grain's own

An own tube first appears at the grain's rim as a short stub and then elongates outward: along it, material arrives
later the farther from the rim. What must not count as a second own tube:

1. another grain's tube passing by, touching or crossing: near our rim it arrives as the leading end of something
   that was already there farther away, or all along a line at once;
2. a neighbouring grain's tube (clumps, touching grains);
3. the first tube curling back onto its own grain;
4. a tube that branches (one exit, two tips): a different phenotype, reported apart;
5. rim marks of the tube network, debris docking on the rim, focus changes;
6. a grain that moves or turns: its one tube seen twice.

## Method (`detect.py`)

Per grain, only its neighbourhood is read: the tube network's map (`prob_tubes_bn_real_ld_m2`) in a window of
`half` = 100 px round the grain at every bin, in the grain's own frame (census place + the followed drift,
`analyze.followed_drift`, as `learned.read_grain` reads moved grains), other census grains' discs taken out.
`bins.npy` is only ever read as per-grain crops. About 1 s a grain once it has been followed (following is 2-15 s a
grain the first time; the drifts are kept in `runs/research/multi_tube/drift/`). The tracker is not touched
(`analyze.py` unchanged); the detector imports `learned.arrivals`, `_extend_dist`, `centreline` and
`analyze.followed_drift`.

**A multi-start arrival flood** (`multi_flood`). The arrival map gives every pixel the first bin from which it stays
tube (P >= 0.5 in >= 70% of the next 10 bins: `learned.arrivals`, the flood's own). `learned.flood` grows ONE tube
through it: a start on a piece in the band 3-7 px beyond the rim that spans at most 60 degrees round the grain and
is not joined to material that arrived more than 3 bins earlier more than 10 px beyond the rim (the leading end of
a structure already there); then growth only from the tube's most recently joined pixels. The multi-start variant
keeps those rules and values and goes on looking for new stubs at other places of the rim after a tube has started:

- every start piece is its own tube; several tubes are alive at once, each growing from its own recent pixels;
- a new stub must not be joined to a tube already claimed (`joined_to_tube`) - that is the claimed tube widening,
  swaying, or a branch at its base, not a new exit. Only an established tube blocks a stub this way (15 px long, or
  grown within the last 12 bins): a short mark that stopped (a docked particle, rim noise not yet forgotten) does not;
- "joined" is judged generously, for both tests (older material, claimed tube): through material that arrived at
  the lower threshold P >= 0.25 (`weak_p`) and across gaps of up to 6 px (`join_px` 3) - a foreign tube's map has
  gaps, and what arrives beside the rim beyond a gap would otherwise read as a stub that then "grows" away;
- no stub starts within 60 degrees of the point opposite an older foreign tube's end at the rim (`through_grain`;
  `_foreign_at_rim`): a tube that reaches a grain and goes on under or over it comes out on the far side as a stub
  that elongates outward - in every way a tube of the grain except for that end on the other side. "Foreign": a
  piece of arrived, unclaimed material within 12 px of the rim that holds older material farther out and more than
  8 px (`sway_px`) from every claimed tube;
- no stub starts in the movie's last 10 bins (`late`): the persistence test has nothing to test it against there;
- rim noise is forgotten as the flood forgets it (40 bins without reaching 8 px), but it no longer holds up a real
  tube elsewhere on the rim meanwhile.

**Which tubes count** (`judge`). A tube the flood kept is the grain's own only if all of these hold:

| test | setting | rejects |
|---|---|---|
| long enough | `count_len` 15 px along the tube from the rim | rim marks, stubs that never elongate ("short") |
| leaves the rim | `count_radial` 10 px out | marks creeping round the rim, a tube curled on its own grain ("along_rim") |
| not there at once | shorter than 15 px when it started, and longer in >= `grow_bins` 4 bins over its first 25 px | a tube that swung or was carried there, a map that switched on ("at_once") |
| laid down in order outwards | rank correlation of rim distance and arrival bin over its first `order_px` 25 px >= `order_min` 0.5 | blobs, material appearing in no order ("not_in_order") |
| the start is this grain's | not within 2 px of another census grain's start band | a tube between two grains ("shared_rim") |
| its own exit | >= `sep_deg` 40 degrees round the rim from every own tube that emerged before | a wide base read twice, a branch at the base ("same_exit_as") |

Per own tube the result has its exit angle (where its route meets the census rim; degrees, 0 = +x, 90 = down on
screen), the flood's start bin (`emerge_bin`) and the onset after a look-back (`onset_bin`: back while P >= 0.25 at
the exit), its length at every bin (px along the tube from the census rim, read inside the window only), its route,
a confidence, the reasons in words (`why`), and `branches`. Per grain also the tubes kept but not counted (with the
tests they fail), every refused start (bin, angle, reason) and flags (`not_isolated`, `moved:<px>` beyond two radii,
`lost_from_bin`).

**Branches** (`branches`). Both arms of a fork grow from the tube's recent pixels, so the flood claims both as the
one tube: one exit with two tips is never two tubes. An arm is reported when it leaves the main route by more than
7 px, parts at least 10 px from the rim, runs on 20 px, gets 15 px away and arrived in order; `older_beside` says
that older material that is not the tube's lies where it parts (then it is more likely a crossing).

**Confidence** (`confidence`) is a rule of thumb, not a probability: the product of how far past the counting tests
a tube is (length, order, bins of growth), lowered for a grain in a clump or at the border (x 0.6), a grain that
moved more than two radii (x 0.7), and a tip detector that saw no growing tip at the tube's end while it grew its
first 25 px (`tip_support`: the share of those bins with a peak of the movie's tip-detector map within 6 px of the
tube's tip; x 0.6-1.0; real movies only). It is supporting evidence only and does not gate anything.

Scope: isolated grains first. A grain in a clump or at the border is read and flagged `not_isolated` (confidence
x 0.6), and what starts in a neighbour's start band is never counted; clumps are otherwise not handled.

Not built: the brief's alternative cross-check, a second pass of the tip-trajectory reader with the first tube's
body made impassable. It needs the reader's candidate search taken apart (~25 s a grain).

## Synthetic two-tube grains (`sparsetrack/synth.py`, `synth_eval.py`, `synth_compat.py`)

**The generator.** `SynthConfig.p_second` (default 0.0: nothing changes): the chance that a scored grain with a
tube grows a second one (`Scene._second_tubes`). The second tube has its own onset, rate, slow start, contrast,
width (and, where the preset has them, pauses, a stop, a curl, sway, a look that changes with age); it leaves the
rim at least `second_sep_deg` (60) from the first tube's exit and 40 degrees from a docked particle, keeps clear of
every other tube and grain, and turns, drifts or bends with its grain as the first tube does. Its truth is written
beside the first's: `labels[gid]["truth"]["second"]` (onset and first-visible frame, rate, exit angle, separation,
final length, length per bin, path).

**Backward compatible, checked three ways.** Second tubes are drawn from a generator of their own
(`default_rng([seed, 7])`) after the rest of the scene and appended to `Scene.tubes`, and the new settings stay out
of the truth's config while at their defaults. (1) `tests/test_multi_tube.py`: the scenes of presets v1-v6 on a small
test field have the digests (truth and frames) that the file at commit 65490e5 gives, and a scene with second tubes
is the scene without them plus them. (2) `synth_compat` on the real ld field, presets v1-v6, seeds 0 and 3: truth
file (as JSON text) and 8 rendered frames each, noise included, identical to 65490e5 in all 12 cases; with
`p_second` 0.5 the frames differ only within reach of a second tube (16 and 13 second tubes, 61-178 degrees from the
first). (3) The existing tests that use the generator pass (`tests/test_sparsetrack.py`).

**The evaluation.** Preset v6 on the ld field (`runs/sparsetrack/ld` as the base cache), `p_second` 0.5, seeds 0
and 1: movie, cache (25 frames a bin, 176 bins), census, tube maps by the shipped network, every census grain read;
then cache and movie are deleted and the truth, census, drifts, readings and per-grain map stacks (5-6 MB a movie)
kept in `runs/research/multi_tube/synth/`, so `rescore` can read a movie again under other settings. A census grain
is scored against the truth grain within 6 px: "two" = both tubes at least 15 px long at the end (the detector's
counting length), "one", "none" (controls), "short" (one of the two tubes stays under 15 px; scored apart),
unscored (the scene's foreign-material grains, clump grains, unmatched census grains).

| | seed 0 (development) | seed 1 (held out) | both |
|---|---|---|---|
| two-tube grains found (recall) | 12/12 | 6/7 | 18/19 = 0.95 (95% CI 0.75-0.99) |
| flagged grains truly two-tube (precision) | 12/12 | 6/6 | 18/18 = 1.00 (0.82-1.00) |
| one-tube grains flagged | 0/7 | 0/14 | 0/21 |
| tubeless grains flagged | 0/6 | 0/5 | 0/11 |
| unscored grains flagged | 0/12 | 0/10 | 0/22 |
| grains with one short tube flagged | 1/3 | 1/2 | 2/5 |
| both true exits found (within 40 degrees + the grain's turn) | 12/12 | 6/6 | 18/18 |
| tube count right (0 / 1 / 2 or more) | 25/28 | 25/28 | 50/56 |
| second tube's start, onset less the truth passing 2 px (bins): median, mean abs, within 2 bins | +5.5, 4.8, 3/12 | +4.5, 6.7, 1/6 | +5.5, 5.4, 4/18 |
| ...the flood's start: median, mean abs | +7.0, 6.3 | +4.5, 6.7 | +6.5, 6.4 |
| second tube's length within max(2 px, 10%) (every 12th bin, true 0-60 px) | 59/89 | 33/48 | 92/137 (67%) |
| ...median abs error, bias | 1.1, -0.5 px | 1.2, +0.1 px | 1.2, -0.3 px |

- Seed 0 is a development movie: under the rules of its first run it scored 11/12; its miss (g015, a true second
  tube beside a docked particle's rim mark, refused as joined to a "tube") led to the established-tube rule. Seed 1
  was built after the rules were frozen and read once.
- The held-out miss (s1 g031, `synth/sheets/mt_v6_s1/miss_mt_v6_s1_g031.png`): a neighbour's tube reaches the
  grain's upper left just as the grain's own tubes start at the bottom and upper right; both were refused as
  `through_grain` (detected 0 tubes). The rule has no test of timing or direction.
- Count errors: 6 of 56, each a tube not counted: 2 one-tube grains read as 0 (30 and 43 px tubes), the miss, and
  3 grains with a short tube (6-11 px), where not counting it is by design.
- The second tube's start is read late, by a median 5.5 bins (4 of 18 within 2 bins): the tube map marks a young
  tube late and the look-back recovers only part of it. Lengths are right to about a pixel once the tube is marked.
- Confidence of the less sure tube of each found pair: 0.52-1.00 (median 0.85).
- The contact sheets of seed 0 were drawn on the day of its first run and their file names (hit / miss / false) are
  that day's; under the frozen rules g015 is found and g038 is not flagged.
- Timing for one movie: render 162-389 s, cache 36-81 s, tube maps 39-64 s (GPU), reading 38-40 grains 27-47 s.

**What these numbers do not show.** The synthetic scenes have foreign tubes, docking particles and grains that
turn and drift, yet nothing in them fooled the detector, while on the real movies 11 of 13 flags are false. The
synthetic precision is an upper bound, not an estimate of the real one.

## The four real movies (`run_real.py`, `sheets.py`, `audit.py`, `audit_real.json`)

Every census grain, frozen rules; tip-detector maps of the fold that never saw the movie where there is one.

| movie | census grains | isolated: 0 / 1 / 2+ own tubes | clump or border: 0 / 1 / 2+ | flagged | my reading of the flagged |
|---|---|---|---|---|---|
| ld (sparse) | 39 | 5 / 27 / 0 of 32 | 2 / 5 / 0 of 7 | 0 | - |
| m2 | 122 | 35 / 45 / 2 of 82 | 17 / 23 / 0 of 40 | 2 | second? 1, rim 1 |
| m1 | 69 | 17 / 25 / 4 of 46 | 15 / 6 / 2 of 23 | 6 | rim 4, neighbour 1, moved 1 |
| wt (wild type) | 63 | 1 / 50 / 5 of 56 | 3 / 4 / 0 of 7 | 5 | second? 1, foreign 2, moved 2 |
| all | 293 | | | 13 (11 isolated) | second? 2, rim 5, moved 3, foreign 2, neighbour 1 |

Reading took 39 s (ld), 189 s (m2), 59 s (m1), 93 s (wt) with the drifts kept. Classes (`audit.py`): `second?` =
possibly a second tube of this grain, the images leave room; `rim` = a rim mark, a docked body, an edge streak;
`foreign` = another grain's tube; `neighbour` = a tube between touching grains; `moved` = the grain moved or turned,
or its tube shifted, and one tube was read twice.

**The two possible second tubes (both weak).** Sheets: `runs/research/multi_tube/sheets/candidates/`.

- **m2 g065** (`m2_g065.png`; isolated, stayed put). The main tube leaves at the bottom from bin ~92. On the
  opposite side (upper left, 222 degrees) a dark point is there by bin 86 and becomes a short stub with a bright
  tip, 10-12 px long by bin 146; the images do not show it getting longer after that. Later (by bin ~218) a foreign
  tube passes through the same place and the flood runs on along it: the 63 px and the confidence 1.00 read for
  this tube are wrong for the stub. A second tube that stopped short, or the shape of the grain (it is pointed there
  in the first image).
- **wt g026** (`wt_g026.png`; isolated, stayed put). A bump on the lower-right rim from bin 37 (read 23 px along,
  12 px out, confidence 0.42; 6-8 px in the images) that never elongates. 110 bins later the grain's real tube
  appears over the grain's disc (it seems to grow toward the camera first) and runs up to the right (68 px). An
  aborted first tube, or a pore bulge.

Both are stubs shorter than the detector's own counting length; they were flagged only because the flood's length
ran on over other material. Neither shows two tubes that both elongate.

**The 11 false flags.** Sheets: `runs/research/multi_tube/sheets/flagged_false/`.

| grain | class | what the images show |
|---|---|---|
| m2 g016 | rim | a dark crescent lying on the rim from the start; the map marks 15.2 px of it over 69 bins |
| m1 g001 (not isolated) | rim | grain at the top frame edge (moved 75 px); 20 px of the edge streak above it |
| m1 g033 | rim | a nub on the right rim there from the start, 141 bins to 15 px, tip support 0.04, later a passing tube |
| m1 g044 | rim | three bumps on the rim before anything grows (pores?); the tube leaves one, another is marked slowly (93 bins) |
| m1 g058 | rim | a dark body docked on the grain from the start; the map marks the neck between them (64 bins) |
| m1 g059 (not isolated) | neighbour | two touching grains; a thin tube from their junction: whose it is cannot be told |
| m1 g068 | moved | grain at the frame edge drifting out (lost at bin 328); edge streaks and a blurred fan |
| wt g016 | foreign | the left neighbour's tube reaches the upper left (refused there) and grazes on over the top: exit ~70 degrees from entry, so not "opposite" |
| wt g019 | foreign | the left neighbour's tube reaches the left side (refused there) and turns down along the rim; its lower wall arrived as a piece of its own |
| wt g037 | moved | moved 57 px and turned (3 tubes read); one real tube, a rim crescent and passing tubes |
| wt g046 | moved | the grain's thick tube shifts sideways late in the movie; its new place reads as a stub (tip support 0.0) |

Of the 13 flagged grains, 10 carry a `moved`, `lost_from_bin` or `not_isolated` flag; the three that do not are the
two candidates and wt g046. That is not a screen to rely on: 36 of 63 wt grains and 36 of 69 m1 grains carry
`moved`.

**What the rules refuse** (typical cases; sheets: `runs/research/multi_tube/sheets/refused/`; ticks outside the
rim: red = `through_grain`, blue = `older_material`).

- m2 g011, g023, g026, g074, g085: a foreign tube reaches the grain and comes out on the far side (flagged under
  the first rules, one own tube now); m2 g010: a grain sitting in a thick tube;
- m2 g066: a mark arriving in the last 6 bins of the movie (`late`);
- ld g018: a clump of four, a tube leaving between two grains (`shared_rim`);
- ld g014: an isolated grain whose tube stays coiled on its own rim: kept, not counted (`along_rim`,
  `not_in_order`), so 0 own tubes;
- ld g005: a grain in a tight clump at the top frame edge (the census calls it isolated; moved 49 px): one tube
  under the first rules, none now (20 stubs refused as `through_grain`). Which is right cannot be told.

Refused starts, all grains of a movie (ld / m2 / m1 / wt): older material 169 / 1635 / 1241 / 562, joined to a
claimed tube 124 / 1016 / 1321 / 1803, through the grain 21 / 225 / 100 / 77, late 55 / 286 / 176 / 164, arc 0 / 25
/ 17 / 17.

**What the tightening bought and cost.** Flags: ld 1 in the first run (g018, a clump) -> 0; m2 12 under the rules
of commit 83e8625 (8 foreign, 2 rim, 1 moved, 1 second?; sheets in `audit_r1/`) -> 2. Own-tube counts on m2, the
first run of 19 Nov (`real_v0/`: before the shared-rim test counted and before the through-grain refusal) against
the frozen rules: 12 grains that had an own tube now have none, 3 gained one. Of the 12, 5 lost it to the
through-grain refusal at that place (g013, g061, g087, g095, g106), 5 to the shared-rim test (g020, g055, g062,
g090, g107), 2 otherwise (g002, g015). I looked at the four isolated ones lost to the through-grain refusal
(`audit_r2/m2_lost_first/`): g106 is clearly the grain's own tube (older foreign material and a docked body sit on
the other side); g095 and g061 probably are (the stub is there before, or as, the neighbour's tube arrives opposite);
g013 cannot be told (a tangle). The other eight were not looked at. The detector's first-tube counts were not
checked against the human labels.

**Branches** are reported and not validated: no movie here has a known branch. "Clear" arms (no older material
beside the fork): ld 1, m2 10, m1 7, wt 13; with older material beside: 1, 25, 18, 46. In the crowded movies most
are crossings that the flood ran on along.

## What was tried and changed

- First rules (flood + counting tests only): 12 flags on m2, 8 of them foreign tubes, 6 of those passing under or
  over the grain. A first through-grain test missed the cases where the foreign tube's end lies right beside the
  grain's own tube (m2 g023, g074: its end was taken for the own tube's sway); the frozen version finds foreign
  pieces on the whole unclaimed map and asks only that their old, far part is away from claimed tubes.
- `joined_to_tube` for any claimed mark: cost a true synthetic second tube beside a docked particle (seed 0 g015).
- "At least `grow_bins` bins to 15 px" as the not-at-once test would have failed fast wild-type tubes (labels: up
  to ~2.5 px a bin); it became "under 15 px at the start and longer in 4 bins over the first 25 px".
- A creeping rim mark that stops is forgotten by the flood's own rule, not judged; one still creeping at the end is
  judged (`along_rim`, `short`).
- The first branch report (arms 15 px long) was dominated by widenings at the base and crossings; thresholds were
  raised and `older_beside` added. Still not usable in crowded movies.
- Looked at afterwards and not applied (rules frozen): a cap on the bins a tube takes to reach 15 px does not
  separate the false flags (the own tubes read on m2 take a median 43 bins, synthetic tubes up to 63, the slow rim
  marks 64-141); a threshold of 0.5 on the lower confidence of a pair would keep all 18 synthetic pairs (the lowest
  is 0.52) and drop 5 of the 13 real flags (4 false ones and the candidate wt g026).

## Limits

- No real two-tube grain is known here, so real recall is unknown and the real "precision" is 0 to 2 of 13.
- The through-grain refusal has no test of timing or direction: it refuses the grain's own tubes when a foreign tube
  ends on the other side of the rim (synthetic s1 g031; m2 g106, probably g095 and g061). In crowded movies the
  detector's 0 / 1 counts are therefore not to be used in place of the tracker's.
- False second tubes that remain: slow rim marks, pore bulges and docked bodies that creep to 15 px; frame-edge
  streaks; grains that move or turn and tubes that shift; a foreign tube that grazes the rim or turns along it; a
  tube between touching grains.
- A second tube shorter than 15 px is not counted by design, and the two real candidates are such stubs. Near
  crossings the length of a tube is the length of whatever the flood ran on to.
- The start of a second tube is read about 5 bins late.
- Clumps are not handled; the synthetic second tubes are on scored (isolated) grains only.
- The branch report is not validated. The confidence is not calibrated. Lengths are read only inside the 100 px
  window.
- Two synthetic movies, 19 two-tube grains, 7 of them held out: the intervals are wide.

## Next steps

1. Real positives. Have the investigator look at the 13 sheets (`sheets/candidates`, `sheets/flagged_false`; a few
   minutes) and run the detector on the mutant movie once it is cached. Without a real two-tube grain neither the
   recall nor the right counting length can be set, and the two candidates suggest short stubs may be what matters.
2. Make the through-grain refusal ask for more than position: the stub must appear after the foreign end reached the
   rim and carry on in its direction. That should give back the first tubes it costs (s1 g031, m2 g106) and catch the
   grazing passes (wt g016, g019); then check the 0 / 1 counts against the human labels of the four movies.
3. Put what fools the detector on real movies into the synthetic scenes (slow rim marks and pore bulges, a body
   docked with a neck, a tube grazing the rim, a grain that moves beyond two radii, the frame edge) so that a rule
   for them can be measured, and build the independent cross-check (the tip-trajectory reader run again with the
   first tube's body impassable; a second tube must co-exist with the first).

## How to reproduce

    # the four real movies (drifts are kept, so a re-run is 1-3 min a movie), the table, the audit, sheets
    nice -n 10 .venv/bin/python -m prototypes.multi_tube.run_real
    nice -n 10 .venv/bin/python -m prototypes.multi_tube.run_real --report
    nice -n 10 .venv/bin/python -m prototypes.multi_tube.audit
    nice -n 10 .venv/bin/python -m prototypes.multi_tube.sheets --movie wt --flagged
    nice -n 10 .venv/bin/python -m prototypes.multi_tube.sheets --movie m2 --grains g065 --out DIR [--compact]
    # a synthetic movie: made, read, scored, sheets, then deleted (~440 MB while it lives; GPU once for the maps)
    nice -n 10 .venv/bin/python -m prototypes.multi_tube.synth_eval all --seed 1 --list
    nice -n 10 .venv/bin/python -m prototypes.multi_tube.synth_eval rescore --seeds 0 1 --list   # from kept stacks
    nice -n 10 .venv/bin/python -m prototypes.multi_tube.synth_compat      # synth.py against commit 65490e5
    # tests (77 pass, 16 s)
    .venv/bin/python -m pytest -q -p no:cacheprovider --basetemp=runs/research/multi_tube/pt \
        tests/test_multi_tube.py tests/test_sparsetrack.py tests/test_flood_rules.py tests/test_learned_maps.py

    from prototypes.multi_tube.detect import detect, detect_movie
    res = detect("runs/sparsetrack/ld", "g010")    # {"n_tubes", "tubes": [...], "others", "rejected", "flags", ...}

## Files

- `detect.py`: `Settings`, `multi_flood`, `judge`, `branches`, `grain_stack`, `grain_maps`, `read_maps`,
  `detect_grain`, `detect` (a cache directory + a grain record or id), `detect_movie`, `Drifts`.
- `run_real.py`, `sheets.py`, `audit.py` + `audit_real.json` (every flagged grain's class and note, by round).
- `synth_eval.py` (make / score / sheets / clean / rescore / report), `synth_compat.py`.
- `tests/test_multi_tube.py` (24 tests: the flood and the counting tests on drawn arrival maps, a grain end to end
  and a drifting one, the synthetic generator's compatibility and its second tubes).
- Outputs, `runs/research/multi_tube/` (not in git): `real/` (results and one CSV row per tube, frozen rules),
  `real_v0/`, `real_r2a/` (earlier rules), `sheets/{candidates,flagged_false,refused}/` (final sheets),
  `audit_r0/`, `audit_r1/`, `audit_r2/` (the sheets each round was read from), `synth/` (truth, census, drifts,
  readings, map stacks, sheets), `drift/`, `logs/`.
