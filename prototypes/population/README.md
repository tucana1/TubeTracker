# The movie's numbers: how far off, and how many checks they need

Everything else here scores single tubes. A researcher reports a movie's T50, growth and final length, so this asks how
far off *those* are, and what checking some of the grains does for them. The four labelled movies, each read by networks
that never saw it (`bench v12` = SparseTrack 0.11.0); the annotator's numbers are the truth.

**Which grains to check** (`checked_sample.py split`; error of the mean last length and growth rate, all movies):

| checked | a random sample, the bias it shows corrected | half and half | the app's list (least sure first) |
|---|---|---|---|
| 4 | 7.9% | 6.8% | 4.3% |
| 10 | 6.0% | 5.1% | **2.7%** |
| 20 | 4.2% | 2.3% | 2.8% |

Least sure first is the best use of a person's time, against what was expected (a list that is not a random sample
cannot measure the bias of the rest; but it removes most of it). With a random sample, the plain mean of the checked
grains is 14.9% off at 10 checked; adding the model's reading of the others (prediction-powered inference) 10.9%, and
weighing the bias against what other movies showed 7.8%, its 95% intervals holding 94% of the time.

Other orders were no better (after 10 checks, error of the median length, growth and T50 and of the mean length and
growth, averaged: least sure first 5.2%, least sure weighted by length 7.6%, longest first 8.8%, shortest first 6.6%,
random 7.6%; the same ranking with 0.10.0's readings, 8.9% against 12.1-14.2%).

**Ranges round the numbers** (`error_bars.py`; in the package as `sparsetrack/error_bars.py`, in the app from 10 checked
grains on): the unchecked grains filled in many times with errors the model made on other movies' grains of like
confidence. Leaving one movie out, the app's list checked in order:

| checked | the range holds the annotator's number (T50, growth, length; 4 movies) | with three earlier readings too | half width |
|---|---|---|---|
| 0 | 8 of 12 | 33 of 48 | 31% |
| 4 | 11 of 12 | 45 of 48 | 29% |
| 8 | 12 of 12 | 46 of 48 | 25% |
| 10 | 12 of 12 | 46 of 48 | 21% |
| 15 | 12 of 12 | 46 of 48 | 13% |

Four movies is few, and nothing here was tuned on them (the settings were the first tried). With nothing checked a
crowded movie can be worse than any seen before, so no range is shown then.

## Onsets (16 Dec 2026, evening)

100 timed onsets, held out (`bench v14`): 44 within 2 bins, T50 off by 1, 3, 9 and 13 bins. The annotator's own blind
repeats agreed 4 times of 7.

- **Looking at the worst 25** (crops around both times): most are drawn out, not wrong - a dark knob at the rim that
  becomes a bubble and then a tube over 10 to 30 bins. No rule on the length curve puts the moment where the annotator
  does: "the first bin the tube is x px long", x and the share of the way chosen on the other three movies, 35 hits
  against 44 (`onset_rule.py`).
- **Which onsets to check for T50** (`t50_checks.py`): those nearest T50 bring it right sooner when only timed onsets
  count (3.0 bins off after 5 checks against 5.8 in the app's order), but with every grain counted the difference is
  small (2.0 against 2.5 after 10) and the lengths get a little worse: the app's order stays.
- **A few are plain misses**: a tube in full view, nothing read. The crossing tracer sees them (the wild type's g059: 16
  px at bin 44 growing to 256 at 272, the annotator's 79 and 257 hit to 1 px, where the analysis read nothing until bin
  276). So the story through the candidates (`sparsetrack/crossing.py`) now starts at the movie's beginning: where it
  was seen without a break of more than 10 bins up to the onset, the onset goes back to when it was first seen. Of the
  labelled grains 5 move: g059 276 -> 35 (annotator 36), g024 46 -> 31 (24), g039 60 -> 29 (before the start), g069
  66 -> 65 (64), and one the annotator calls unreadable; none goes wrong. Grains read as never germinated are looked at
  the same way: movie 2's g022 comes out at 173 (annotator 168), the one true non-germinator stays one.
