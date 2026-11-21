# More than one tube from one grain: a first detector (research prototype, 19 Nov 2026)

**Question.** The investigator expects mutants whose pollen grains put out more than one tube. Every reader in
`sparsetrack` assumes one tube per grain and every human label traces one. Can the existing pieces (the tube
network's maps and the arrival flood) say, per grain, how many tubes are the grain's OWN, and give each further
tube's exit angle, start and length curve - without mistaking the tubes of other grains, which pass, touch and cross
everywhere in the crowded movies, for a second tube?

**Answer (first version).** TBD.

There is no multi-tube annotation and the mutant movie is not on this machine: the detector is validated on
synthetic two-tube grains (truth known) and audited on the four real movies by looking at what it flags. The audit
is mine (Claude's) reading of contact sheets, not the investigator's.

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
~1 s a grain once it has been followed (following is 2-15 s a grain; the drifts are kept).

**A multi-start arrival flood** (`multi_flood`). The arrival map gives every pixel the first bin from which it stays
tube (P >= 0.5 in >= 70% of the next 10 bins: `learned.arrivals`, the flood's own). `learned.flood` grows ONE tube
through it: a start on a piece in the band 3-7 px beyond the rim that spans at most 60 degrees round the grain and
is not joined to material that arrived more than 3 bins earlier more than 10 px beyond the rim (the leading end of
a structure already there); then growth only from the tube's most recently joined pixels. The multi-start variant
keeps those rules and values and goes on looking for new stubs at other places of the rim after a tube has started:

- every start piece is its own tube (the flood merges all pieces that start in the same bin); several tubes are
  alive at once, each growing from its own recent pixels;
- a new stub must not be joined to a tube already claimed - that is the claimed tube widening, swaying, or a branch
  at its base, not a new exit;
- "joined" is judged generously, for both tests (older material, claimed tube): through material that arrived at
  the lower threshold P >= 0.25 (`weak_p`) and across gaps of up to 6 px (`join_px` 3) - a foreign tube's map has
  gaps, and what arrives beside the rim beyond a gap would otherwise read as a stub that then "grows" away as the
  foreign tube goes on (tests/test_multi_tube.py has that case);
- rim noise is forgotten as the flood forgets it (40 bins without reaching 8 px), but it no longer holds up a real
  tube elsewhere on the rim meanwhile.

**Which tubes count** (`judge`). A tube the flood kept is the grain's own only if all of these hold:

| test | setting | rejects |
|---|---|---|
| long enough | `count_len` 15 px along the tube from the rim | rim marks, stubs that never elongate ("short") |
| leaves the rim | `count_radial` 10 px out | marks creeping round the rim ("along_rim") |
| not there at once | shorter than 15 px when it started, and longer in >= `grow_bins` 4 bins over its first 25 px | a tube that swung or was carried there, a map that switched on ("at_once") |
| laid down in order outwards | rank correlation of rim distance and arrival bin over its first `order_px` 25 px >= `order_min` 0.5 | blobs, material appearing in no order ("not_in_order") |
| the start is this grain's | not within 2 px of another census grain's start band | a tube between two grains ("shared_rim") |
| its own exit | >= `sep_deg` 40 degrees round the rim from every own tube that emerged before | a wide base read twice, a branch at the base ("same_exit_as") |

Per own tube the result has its exit angle (where its route meets the census rim; degrees, 0 = +x, 90 = down on
screen), the flood's start bin and the onset after the flood's look-back (P >= 0.25 at the exit), its length at
every bin (px along the tube from the census rim, as the flood measures; it stops at the window: 85 px), its route,
a confidence, the reasons in words ("why"), and `branches`: arms of the same tube that leave its main route by more
than 7 px for at least 15 px (a fork: both tips grow from the tube's recent pixels, so the flood claims both as one
tube - one exit, two tips is never two tubes).

**Confidence** (`confidence`) is a rule of thumb, not a probability: the product of how far past the counting tests
a tube is (length, order, bins of growth), lowered for a grain in a clump or at the border (x 0.6), a grain that
moved more than two radii (x 0.7), and a tip detector that saw no growing tip at the tube's end while it grew its
first 25 px (`tip_support`: the share of those bins with a peak of the movie's tip-detector map within 6 px of the
tube's tip; x 0.6-1.0).

Not used: a second pass of the tip-trajectory reader with the first tube's body made impassable (the brief's
alternative). It needs the reader's candidate search taken apart (~25 s a grain); left as the next cross-check.

## Synthetic two-tube grains (`sparsetrack/synth.py`, `synth_eval.py`)

TBD
