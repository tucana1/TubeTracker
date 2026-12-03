## (0) the annotator's own repeats: where a trace starts, traced twice at the same bin

| movie | repeated traces | exit moved: median | 90th pct | within 1 px | within 2 px | radial part: median abs | young FULL pairs: length within max(2 px, 10%) |
|---|---|---|---|---|---|---|---|
| ld | 14 | 1.27 | 3.2 | 21% | 64% | 0.97 | 2/3 |
| m2 | 0 | - | - | - | - | - | - |
| m1 | 15 | 1.22 | 1.6 | 47% | 93% | 0.39 | 11/12 |
| wt | 14 | 1.23 | 3.0 | 29% | 79% | 0.42 | 4/5 |
| pooled | 43 | 1.22 | 2.8 | 33% | 79% | 0.50 | 17/20 |

## (a) the exit: predicted vs the annotator's (held out)

### all traces (ld 116, m2 67, m1 86, wt 99; pooled 368)

| method | ld: 2D median, radial median abs, within 2 px | m2: 2D median, radial median abs, within 2 px | m1: 2D median, radial median abs, within 2 px | wt: 2D median, radial median abs, within 2 px | pooled 2D: median | 90th pct | within 1 px | within 2 px | radial: median abs (median signed) | angle: median abs, deg |
|---|---|---|---|---|---|---|---|---|---|---|
| census circle (annotator's angle) | 1.71, 1.71, 58% | 1.74, 1.74, 61% | 1.31, 1.31, 67% | 1.92, 1.92, 56% | 1.65 | 4.4 | 32% | 60% | 1.65 (+0.90) | 0 |
| visible edge, as the tracker (annotator's angle) | 1.23, 1.23, 70% | 1.76, 1.76, 57% | 2.01, 2.01, 50% | 2.03, 2.03, 48% | 1.76 | 4.8 | 30% | 57% | 1.76 (+1.05) | 0 |
| visible edge, calibrated (annotator's angle) | 1.09, 1.09, 71% | 1.21, 1.21, 67% | 1.13, 1.13, 77% | 1.51, 1.51, 66% | 1.19 | 4.0 | 42% | 70% | 1.19 (+0.01) | 0 |
| rim-profile ridge (annotator's angle) | 1.39, 1.39, 63% | 1.44, 1.44, 64% | 0.86, 0.86, 77% | 1.52, 1.52, 64% | 1.26 | 4.2 | 43% | 67% | 1.26 (-0.17) | 0 |
| network, that bin alone | 1.71, 1.15, 59% | 1.56, 0.95, 59% (1 none) | 1.49, 0.73, 62% | 1.91, 1.08, 53% | 1.72 | 13.2 | 26% | 58% | 1.03 (-0.06) | 5 |
| network, pooled over +/- 3 bins | 1.80, 1.18, 59% | 1.55, 0.85, 58% (1 none) | 1.43, 0.79, 59% | 1.98, 1.15, 53% | 1.79 | 13.8 | 26% | 57% | 0.98 (-0.13) | 5 |
| network, pooled over +/- 6 bins | 1.74, 1.16, 59% | 1.45, 0.77, 58% (1 none) | 1.47, 0.81, 62% | 1.98, 1.06, 52% | 1.79 | 8.9 | 27% | 57% | 0.94 (-0.16) | 5 |
| network, pooled over +/- 12 bins | 1.75, 1.08, 58% | 1.42, 0.73, 56% (1 none) | 1.58, 0.80, 60% | 2.04, 1.14, 47% | 1.85 | 7.7 | 26% | 55% | 0.93 (-0.08) | 5 |
| network, pooled over +/- 24 bins | 1.68, 1.03, 59% | 1.54, 0.74, 64% (1 none) | 1.56, 0.89, 56% | 2.24, 1.01, 44% | 1.84 | 7.3 | 26% | 55% | 0.94 (-0.07) | 5 |
| network, pooled over every bin | 1.85, 1.07, 54% | 1.88, 0.98, 53% (1 none) | 2.42, 0.89, 42% | 3.01, 1.30, 28% | 2.30 | 11.8 | 19% | 44% | 1.04 (-0.12) | 7 |
| (the annotator's exit at the grain's nearest other trace, carried with the grain) | 1.60, 0.85, 64% (1 none) | 2.21, 0.97, 45% | 2.42, 0.91, 45% (3 none) | 4.39, 1.61, 14% | 2.51 | 9.2 | 18% | 43% | 1.13 (+0.14) | 8 |

### young scored (ld 30, m2 25, m1 28, wt 26; pooled 109)

| method | ld: 2D median, radial median abs, within 2 px | m2: 2D median, radial median abs, within 2 px | m1: 2D median, radial median abs, within 2 px | wt: 2D median, radial median abs, within 2 px | pooled 2D: median | 90th pct | within 1 px | within 2 px | radial: median abs (median signed) | angle: median abs, deg |
|---|---|---|---|---|---|---|---|---|---|---|
| census circle (annotator's angle) | 2.12, 2.12, 47% | 1.35, 1.35, 64% | 0.92, 0.92, 89% | 1.54, 1.54, 69% | 1.35 | 4.2 | 39% | 67% | 1.35 (+0.84) | 0 |
| visible edge, as the tracker (annotator's angle) | 1.50, 1.50, 70% | 1.86, 1.86, 56% | 1.97, 1.97, 50% | 1.69, 1.69, 65% | 1.76 | 3.4 | 24% | 61% | 1.76 (+1.30) | 0 |
| visible edge, calibrated (annotator's angle) | 1.07, 1.07, 73% | 0.81, 0.81, 84% | 0.75, 0.75, 93% | 1.01, 1.01, 88% | 0.86 | 3.1 | 55% | 84% | 0.86 (-0.08) | 0 |
| rim-profile ridge (annotator's angle) | 1.38, 1.38, 60% | 1.13, 1.13, 76% | 0.52, 0.52, 93% | 0.78, 0.78, 85% | 0.87 | 3.6 | 56% | 78% | 0.87 (-0.27) | 0 |
| network, that bin alone | 1.63, 1.44, 67% | 1.39, 0.88, 58% (1 none) | 1.13, 0.62, 82% | 1.34, 0.69, 85% | 1.36 | 10.1 | 36% | 73% | 0.90 (+0.01) | 4 |
| network, pooled over +/- 3 bins | 1.64, 1.44, 63% | 1.37, 0.73, 58% (1 none) | 1.10, 0.67, 82% | 1.52, 0.76, 85% | 1.35 | 11.4 | 36% | 72% | 0.81 (+0.06) | 4 |
| network, pooled over +/- 6 bins | 1.62, 1.46, 60% | 1.31, 0.55, 62% (1 none) | 1.05, 0.58, 82% | 1.52, 0.80, 85% | 1.28 | 8.1 | 37% | 72% | 0.80 (+0.11) | 3 |
| network, pooled over +/- 12 bins | 1.64, 1.44, 60% | 1.30, 0.59, 62% (1 none) | 0.96, 0.62, 82% | 1.39, 0.67, 77% | 1.31 | 5.6 | 34% | 70% | 0.76 (+0.16) | 3 |
| network, pooled over +/- 24 bins | 1.68, 1.27, 57% | 1.49, 0.61, 67% (1 none) | 1.04, 0.68, 75% | 1.16, 0.61, 69% | 1.34 | 5.3 | 37% | 67% | 0.74 (+0.16) | 4 |
| network, pooled over every bin | 2.35, 1.40, 47% | 2.08, 0.81, 46% (1 none) | 1.47, 0.84, 68% | 1.91, 0.69, 50% | 1.84 | 10.1 | 20% | 53% | 0.88 (-0.10) | 6 |
| (the annotator's exit at the grain's nearest other trace, carried with the grain) | 1.97, 0.85, 53% | 1.26, 0.90, 64% | 1.56, 0.76, 76% (3 none) | 3.36, 1.37, 23% | 1.75 | 7.3 | 23% | 54% | 0.92 (+0.19) | 6 |

### not from inside (ld 107, m2 65, m1 80, wt 94; pooled 346)

| method | ld: 2D median, radial median abs, within 2 px | m2: 2D median, radial median abs, within 2 px | m1: 2D median, radial median abs, within 2 px | wt: 2D median, radial median abs, within 2 px | pooled 2D: median | 90th pct | within 1 px | within 2 px | radial: median abs (median signed) | angle: median abs, deg |
|---|---|---|---|---|---|---|---|---|---|---|
| census circle (annotator's angle) | 1.56, 1.56, 63% | 1.66, 1.66, 63% | 1.12, 1.12, 72% | 1.89, 1.89, 59% | 1.48 | 3.8 | 34% | 64% | 1.48 (+0.76) | 0 |
| visible edge, as the tracker (annotator's angle) | 1.08, 1.08, 75% | 1.75, 1.75, 58% | 1.91, 1.91, 54% | 1.87, 1.87, 51% | 1.64 | 4.1 | 32% | 60% | 1.64 (+0.95) | 0 |
| visible edge, calibrated (annotator's angle) | 0.93, 0.93, 77% | 1.18, 1.18, 69% | 1.06, 1.06, 82% | 1.41, 1.41, 69% | 1.14 | 3.1 | 45% | 75% | 1.14 (-0.08) | 0 |
| rim-profile ridge (annotator's angle) | 1.25, 1.25, 68% | 1.38, 1.38, 66% | 0.82, 0.82, 82% | 1.41, 1.41, 67% | 1.14 | 3.2 | 46% | 71% | 1.14 (-0.28) | 0 |
| network, that bin alone | 1.67, 1.05, 62% | 1.56, 0.89, 59% (1 none) | 1.37, 0.70, 66% | 1.81, 1.06, 54% | 1.67 | 11.8 | 27% | 60% | 0.96 (-0.18) | 5 |
| network, pooled over +/- 3 bins | 1.68, 1.11, 63% | 1.45, 0.80, 59% (1 none) | 1.37, 0.76, 64% | 1.89, 1.07, 55% | 1.71 | 13.8 | 28% | 60% | 0.92 (-0.21) | 4 |
| network, pooled over +/- 6 bins | 1.72, 1.05, 63% | 1.45, 0.77, 58% (1 none) | 1.32, 0.78, 66% | 1.91, 1.02, 54% | 1.72 | 7.9 | 29% | 60% | 0.88 (-0.19) | 4 |
| network, pooled over +/- 12 bins | 1.67, 0.95, 61% | 1.42, 0.73, 56% (1 none) | 1.43, 0.69, 65% | 2.00, 1.02, 50% | 1.72 | 6.4 | 28% | 58% | 0.86 (-0.21) | 4 |
| network, pooled over +/- 24 bins | 1.65, 0.89, 62% | 1.54, 0.69, 64% (1 none) | 1.44, 0.77, 60% | 2.04, 0.96, 47% | 1.68 | 6.1 | 28% | 58% | 0.84 (-0.15) | 5 |
| network, pooled over every bin | 1.76, 1.01, 57% | 1.84, 0.95, 55% (1 none) | 2.22, 0.77, 45% | 2.90, 1.27, 30% | 2.14 | 11.4 | 20% | 46% | 0.99 (-0.23) | 7 |
| (the annotator's exit at the grain's nearest other trace, carried with the grain) | 1.52, 0.68, 66% (1 none) | 2.15, 0.97, 46% | 2.42, 0.91, 45% (3 none) | 4.33, 1.61, 15% | 2.42 | 9.2 | 19% | 44% | 1.11 (+0.03) | 8 |

### from inside the outline (ld 9, m2 2, m1 6, wt 5; pooled 22)

| method | ld: 2D median, radial median abs, within 2 px | m2: 2D median, radial median abs, within 2 px | m1: 2D median, radial median abs, within 2 px | wt: 2D median, radial median abs, within 2 px | pooled 2D: median | 90th pct | within 1 px | within 2 px | radial: median abs (median signed) | angle: median abs, deg |
|---|---|---|---|---|---|---|---|---|---|---|
| census circle (annotator's angle) | 7.89, 7.89, 0% | 5.22, 5.22, 0% | 9.25, 9.25, 0% | 6.79, 6.79, 0% | 7.95 | 10.0 | 0% | 0% | 7.95 (+7.95) | 0 |
| visible edge, as the tracker (annotator's angle) | 4.65, 4.65, 11% | 3.62, 3.62, 0% | 8.75, 8.75, 0% | 8.49, 8.49, 0% | 7.44 | 9.5 | 0% | 5% | 7.44 (+7.44) | 0 |
| visible edge, calibrated (annotator's angle) | 5.10, 5.10, 0% | 3.43, 3.43, 0% | 8.17, 8.17, 0% | 7.20, 7.20, 0% | 6.69 | 9.0 | 0% | 0% | 6.69 (+6.69) | 0 |
| rim-profile ridge (annotator's angle) | 6.06, 6.06, 0% | 3.81, 3.81, 0% | 9.40, 9.40, 0% | 7.98, 7.98, 0% | 6.43 | 9.5 | 0% | 0% | 6.43 (+6.43) | 0 |
| network, that bin alone | 3.28, 3.24, 22% | 1.76, 1.40, 50% | 7.20, 6.95, 0% | 6.75, 6.01, 20% | 4.37 | 14.7 | 0% | 18% | 3.94 (+3.94) | 11 |
| network, pooled over +/- 3 bins | 3.28, 3.24, 11% | 2.15, 1.59, 0% | 7.21, 5.75, 0% | 5.85, 5.14, 0% | 4.75 | 13.0 | 0% | 5% | 4.10 (+4.10) | 12 |
| network, pooled over +/- 6 bins | 3.31, 3.29, 11% | 1.77, 1.46, 50% | 7.22, 4.91, 0% | 5.65, 4.96, 0% | 4.28 | 12.9 | 0% | 9% | 3.90 (+3.90) | 12 |
| network, pooled over +/- 12 bins | 3.36, 3.34, 22% | 1.81, 1.59, 50% | 9.75, 6.03, 0% | 4.95, 4.37, 0% | 3.99 | 12.9 | 0% | 14% | 3.93 (+3.93) | 12 |
| network, pooled over +/- 24 bins | 3.39, 3.37, 22% | 1.79, 1.40, 50% | 9.76, 6.27, 0% | 5.61, 4.84, 0% | 4.47 | 12.8 | 0% | 14% | 4.36 (+4.36) | 11 |
| network, pooled over every bin | 3.49, 3.48, 22% | 3.03, 2.58, 0% | 10.70, 7.00, 0% | 6.54, 5.43, 0% | 5.89 | 13.0 | 5% | 9% | 5.13 (+5.13) | 14 |
| (the annotator's exit at the grain's nearest other trace, carried with the grain) | 2.67, 2.37, 44% | 3.75, 3.64, 0% | 4.71, 4.64, 33% | 6.65, 4.35, 0% | 4.39 | 9.7 | 9% | 27% | 3.78 (+3.64) | 8 |

### per movie in full: all traces, then the young scored ones

| held out | method | all: n | 2D median | 90th pct | within 1 px | within 2 px | radial: median abs (median signed) | angle, deg | young scored: n | 2D median | 90th pct | within 1 px | within 2 px | radial: median abs (median signed) | angle, deg |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ld | census circle (annotator's angle) | 116 | 1.71 | 5.0 | 32% | 58% | 1.71 (+1.12) | 0 | 30 | 2.12 | 5.8 | 27% | 47% | 2.12 (+2.12) | 0 |
| ld | visible edge, as the tracker (annotator's angle) | 116 | 1.23 | 4.0 | 44% | 70% | 1.23 (+0.60) | 0 | 30 | 1.50 | 3.5 | 40% | 70% | 1.50 (+0.41) | 0 |
| ld | visible edge, calibrated (annotator's angle) | 116 | 1.09 | 4.0 | 47% | 71% | 1.09 (-0.03) | 0 | 30 | 1.07 | 4.9 | 47% | 73% | 1.07 (+0.03) | 0 |
| ld | rim-profile ridge (annotator's angle) | 116 | 1.39 | 4.6 | 39% | 63% | 1.39 (+0.37) | 0 | 30 | 1.38 | 6.1 | 33% | 60% | 1.38 (+0.68) | 0 |
| ld | network, that bin alone | 116 | 1.71 | 8.2 | 24% | 59% | 1.15 (-0.25) | 4 | 30 | 1.63 | 4.8 | 33% | 67% | 1.44 (-0.19) | 3 |
| ld | network, pooled over +/- 12 bins | 116 | 1.75 | 7.7 | 27% | 58% | 1.08 (-0.29) | 4 | 30 | 1.64 | 4.2 | 27% | 60% | 1.44 (+0.06) | 3 |
| m2 | census circle (annotator's angle) | 67 | 1.74 | 4.5 | 33% | 61% | 1.74 (+0.32) | 0 | 25 | 1.35 | 4.8 | 44% | 64% | 1.35 (+0.36) | 0 |
| m2 | visible edge, as the tracker (annotator's angle) | 67 | 1.76 | 4.6 | 28% | 57% | 1.76 (+0.97) | 0 | 25 | 1.86 | 3.3 | 28% | 56% | 1.86 (+1.73) | 0 |
| m2 | visible edge, calibrated (annotator's angle) | 67 | 1.21 | 4.3 | 45% | 67% | 1.21 (-0.59) | 0 | 25 | 0.81 | 3.1 | 56% | 84% | 0.81 (-0.50) | 0 |
| m2 | rim-profile ridge (annotator's angle) | 67 | 1.44 | 4.0 | 39% | 64% | 1.44 (-1.10) | 0 | 25 | 1.13 | 3.4 | 44% | 76% | 1.13 (-0.85) | 0 |
| m2 | network, that bin alone | 66 | 1.56 | 6.5 | 32% | 59% | 0.95 (-0.36) | 5 | 24 | 1.39 | 20.0 | 33% | 58% | 0.88 (-0.23) | 5 |
| m2 | network, pooled over +/- 12 bins | 66 | 1.42 | 4.5 | 27% | 56% | 0.73 (-0.30) | 5 | 24 | 1.30 | 7.6 | 33% | 62% | 0.59 (+0.01) | 5 |
| m1 | census circle (annotator's angle) | 86 | 1.31 | 3.7 | 41% | 67% | 1.31 (+0.76) | 0 | 28 | 0.92 | 2.0 | 57% | 89% | 0.92 (+0.76) | 0 |
| m1 | visible edge, as the tracker (annotator's angle) | 86 | 2.01 | 5.2 | 21% | 50% | 2.01 (+1.83) | 0 | 28 | 1.97 | 3.5 | 7% | 50% | 1.97 (+1.75) | 0 |
| m1 | visible edge, calibrated (annotator's angle) | 86 | 1.13 | 4.3 | 43% | 77% | 1.13 (+0.58) | 0 | 28 | 0.75 | 1.8 | 68% | 93% | 0.75 (+0.37) | 0 |
| m1 | rim-profile ridge (annotator's angle) | 86 | 0.86 | 3.9 | 57% | 77% | 0.86 (+0.05) | 0 | 28 | 0.52 | 1.1 | 89% | 93% | 0.52 (-0.01) | 0 |
| m1 | network, that bin alone | 86 | 1.49 | 19.8 | 34% | 62% | 0.73 (+0.07) | 5 | 28 | 1.13 | 15.9 | 43% | 82% | 0.62 (+0.19) | 2 |
| m1 | network, pooled over +/- 12 bins | 86 | 1.58 | 16.9 | 35% | 60% | 0.80 (+0.03) | 4 | 28 | 0.96 | 15.9 | 50% | 82% | 0.62 (+0.25) | 3 |
| wt | census circle (annotator's angle) | 99 | 1.92 | 4.0 | 25% | 56% | 1.92 (+1.28) | 0 | 26 | 1.54 | 2.8 | 27% | 69% | 1.54 (+1.26) | 0 |
| wt | visible edge, as the tracker (annotator's angle) | 99 | 2.03 | 4.9 | 24% | 48% | 2.03 (+1.20) | 0 | 26 | 1.69 | 2.9 | 19% | 65% | 1.69 (+1.12) | 0 |
| wt | visible edge, calibrated (annotator's angle) | 99 | 1.51 | 3.6 | 34% | 66% | 1.51 (+0.14) | 0 | 26 | 1.01 | 2.1 | 50% | 88% | 1.01 (-0.45) | 0 |
| wt | rim-profile ridge (annotator's angle) | 99 | 1.52 | 3.2 | 39% | 64% | 1.52 (-0.27) | 0 | 26 | 0.78 | 2.1 | 58% | 85% | 0.78 (-0.46) | 0 |
| wt | network, that bin alone | 99 | 1.91 | 10.0 | 16% | 53% | 1.08 (+0.24) | 6 | 26 | 1.34 | 2.3 | 35% | 85% | 0.69 (+0.22) | 4 |
| wt | network, pooled over +/- 12 bins | 99 | 2.04 | 5.2 | 16% | 47% | 1.14 (+0.39) | 6 | 26 | 1.39 | 2.4 | 27% | 77% | 0.67 (+0.25) | 4 |

### how far out: the radial part within 1 px of the annotator's (traces; paired over grains, 95%)

| method | all traces | vs census circle | vs calibrated edge | young scored | vs census circle | vs calibrated edge |
|---|---|---|---|---|---|---|
| census circle (annotator's angle) | 119/368 | +0 [+0, +0] | -36 [-57, -15] | 42/109 | +0 [+0, +0] | -18 [-29, -8] |
| visible edge, as the tracker (annotator's angle) | 112/368 | -7 [-34, +19] | -43 [-66, -20] | 26/109 | -16 [-27, -5] | -34 [-47, -21] |
| visible edge, calibrated (annotator's angle) | 155/368 | +36 [+15, +57] | +0 [+0, +0] | 60/109 | +18 [+8, +29] | +0 [+0, +0] |
| rim-profile ridge (annotator's angle) | 159/368 | +40 [+15, +66] | +4 [-21, +29] | 61/109 | +19 [+7, +31] | +1 [-12, +14] |
| network, that bin alone | 178/368 | +59 [+32, +87] | +23 [-3, +48] | 61/109 | +19 [+6, +32] | +1 [-11, +14] |
| network, pooled over +/- 3 bins | 186/368 | +67 [+41, +94] | +31 [+6, +56] | 64/109 | +22 [+10, +35] | +4 [-8, +16] |
| network, pooled over +/- 6 bins | 189/368 | +70 [+43, +98] | +34 [+9, +60] | 64/109 | +22 [+9, +35] | +4 [-8, +17] |
| network, pooled over +/- 12 bins | 196/368 | +77 [+50, +105] | +41 [+17, +66] | 66/109 | +24 [+11, +37] | +6 [-6, +18] |
| network, pooled over +/- 24 bins | 192/368 | +73 [+47, +99] | +37 [+12, +62] | 68/109 | +26 [+14, +39] | +8 [-4, +20] |
| network, pooled over every bin | 176/368 | +57 [+31, +81] | +21 [-1, +44] | 60/109 | +18 [+5, +31] | +0 [-12, +13] |
| (the annotator's exit at the grain's nearest other trace, carried with the grain) | 166/368 | +47 [+17, +77] | +11 [-17, +40] | 58/109 | +16 [+2, +30] | -2 [-15, +11] |

fold ld: calibrated edge offset = -1.01 + 0.41 x edge; ridge strength 100 (grouped CV median abs error 1.16 px)
fold m2: calibrated edge offset = -1.11 + 0.43 x edge; ridge strength 1000 (grouped CV median abs error 1.30 px)
fold m1: calibrated edge offset = -0.81 + 0.54 x edge; ridge strength 1000 (grouped CV median abs error 1.25 px)
fold wt: calibrated edge offset = -1.00 + 0.53 x edge; ridge strength 1000 (grouped CV median abs error 1.17 px)
all four movies (for use; cannot be judged): calibrated edge offset = -0.98 + 0.46 x edge

## (b1) young scored FULL traces: length = exit -> the annotator's apex + c (held out)

| method | ld (c) | m2 (c) | m1 (c) | wt (c) | pooled | vs census circle | vs visible edge |
|---|---|---|---|---|---|---|---|
| (the annotator's exit, oracle) | 30/30 (-0.00) | 25/25 (-0.00) | 28/28 (-0.00) | 26/26 (+0.00) | 109/109 | +29 [+19, +40] | +30 [+21, +40] |
| census circle (annotator's angle) | 20/30 (+0.63) | 17/25 (+0.86) | 26/28 (+0.82) | 17/26 (+0.73) | 80/109 | +0 [+0, +0] | +1 [-10, +11] |
| visible edge, as the tracker (annotator's angle) | 20/30 (+1.32) | 21/25 (+1.02) | 20/28 (+0.96) | 18/26 (+1.12) | 79/109 | -1 [-11, +10] | +0 [+0, +0] |
| visible edge, calibrated (annotator's angle) | 24/30 (-0.12) | 21/25 (-0.14) | 26/28 (-0.00) | 23/26 (+0.07) | 94/109 | +14 [+6, +24] | +15 [+7, +24] |
| rim-profile ridge (annotator's angle) | 19/30 (+0.09) | 19/25 (-0.22) | 27/28 (-0.25) | 24/26 (-0.15) | 89/109 | +9 [+3, +16] | +10 [+0, +20] |
| network, that bin alone | 21/30 (-0.00) | 17/25 (-0.00) | 23/28 (-0.00) | 24/26 (+0.00) | 85/109 | +5 [-6, +17] | +6 [-5, +18] |
| network, pooled over +/- 3 bins | 20/30 (-0.00) | 17/25 (-0.00) | 23/28 (-0.00) | 24/26 (+0.00) | 84/109 | +4 [-7, +15] | +5 [-6, +17] |
| network, pooled over +/- 6 bins | 20/30 (-0.00) | 18/25 (-0.00) | 23/28 (-0.00) | 24/26 (+0.00) | 85/109 | +5 [-6, +17] | +6 [-6, +18] |
| network, pooled over +/- 12 bins | 21/30 (-0.00) | 19/25 (-0.00) | 23/28 (-0.00) | 24/26 (+0.00) | 87/109 | +7 [-4, +18] | +8 [-3, +20] |
| network, pooled over +/- 24 bins | 21/30 (-0.00) | 21/25 (-0.00) | 24/28 (-0.00) | 23/26 (+0.00) | 89/109 | +9 [-1, +20] | +10 [-1, +22] |
| network, pooled over every bin | 20/30 (-0.00) | 21/25 (-0.00) | 20/28 (-0.00) | 19/26 (+0.00) | 80/109 | +0 [-13, +14] | +1 [-11, +13] |
| (the annotator's exit at the grain's nearest other trace, carried with the grain) | 24/30 (-0.37) | 20/25 (-0.24) | 21/28 (-0.05) | 13/26 (-0.13) | 78/109 | -2 [-16, +12] | -1 [-14, +12] |

per movie against the visible edge as the tracker has it (paired over grains, 95%):
- census circle (annotator's angle): ld 20 vs 20 of 30 (+0 [-4, +4]); m2 17 vs 21 of 25 (-4 [-11, +1]); m1 26 vs 20 of 28 (+6 [+2, +11]); wt 17 vs 18 of 26 (-1 [-6, +4])
- visible edge, calibrated (annotator's angle): ld 24 vs 20 of 30 (+4 [+0, +9]); m2 21 vs 21 of 25 (+0 [-3, +3]); m1 26 vs 20 of 28 (+6 [+2, +11]); wt 23 vs 18 of 26 (+5 [+0, +10])
- rim-profile ridge (annotator's angle): ld 19 vs 20 of 30 (-1 [-5, +3]); m2 19 vs 21 of 25 (-2 [-7, +2]); m1 27 vs 20 of 28 (+7 [+3, +12]); wt 24 vs 18 of 26 (+6 [+0, +12])
- network, pooled over +/- 12 bins: ld 21 vs 20 of 30 (+1 [-5, +8]); m2 19 vs 21 of 25 (-2 [-7, +4]); m1 23 vs 20 of 28 (+3 [-3, +9]); wt 24 vs 18 of 26 (+6 [+2, +10])
- network, that bin alone: ld 21 vs 20 of 30 (+1 [-5, +8]); m2 17 vs 21 of 25 (-4 [-8, +0]); m1 23 vs 20 of 28 (+3 [-3, +9]); wt 24 vs 18 of 26 (+6 [+1, +11])

young scored traces without a tip in the reading (misses for every method, in no table): ld 2 of 30, m2 4 of 25, m1 3 of 28, wt 7 of 26
readings: ld: runs/research/four_movies/bench/ld_base/predictions.json, m2: runs/research/four_movies/bench/m2_base/predictions.json, m1: runs/research/four_movies/bench/m1_base/predictions.json, wt: runs/research/four_movies/bench/wt_base/predictions.json

## (b2) young scored FULL traces with a tip in the stored reading: length = exit -> the reading's tip + c

the tip's direction against the annotator's exit direction (both round the reading's grain centre), median abs degrees: ld 5.7, m2 4.3, m1 2.6, wt 4.4; the reading's tip from the annotator's apex, median px: ld 2.4, m2 1.7, m1 1.5, wt 1.5

| method | ld (c) | m2 (c) | m1 (c) | wt (c) | pooled | vs the reading's own length | vs census along the tip's direction |
|---|---|---|---|---|---|---|---|
| the reading's own length | 19/28 | 15/21 | 16/25 | 8/19 | 58/93 | +0 [+0, +0] | -4 [-13, +5] |
| (the annotator's exit, oracle) | 19/28 (+0.27) | 21/21 (+0.11) | 23/25 (+0.11) | 17/19 (+0.27) | 80/93 | +22 [+11, +33] | +18 [+7, +29] |
| census circle (annotator's angle) | 16/28 (+1.04) | 13/21 (+0.95) | 17/25 (+0.93) | 15/19 (+0.75) | 61/93 | +3 [-6, +12] | -1 [-6, +4] |
| visible edge (annotator's angle) | 16/28 (+1.62) | 12/21 (+1.11) | 15/25 (+1.12) | 9/19 (+1.22) | 52/93 | -6 [-15, +3] | -10 [-21, +1] |
| visible edge, calibrated (annotator's angle) | 14/28 (-0.03) | 15/21 (-0.34) | 20/25 (-0.10) | 11/19 (-0.04) | 60/93 | +2 [-6, +10] | -2 [-10, +7] |
| rim-profile ridge (annotator's angle) | 16/28 (+0.26) | 14/21 (-0.12) | 21/25 (-0.22) | 15/19 (-0.25) | 66/93 | +8 [-1, +18] | +4 [-5, +13] |
| census circle along the tip's direction, label-free | 18/28 (+1.15) | 13/21 (+1.22) | 18/25 (+1.30) | 13/19 (+1.09) | 62/93 | +4 [-5, +13] | +0 [+0, +0] |
| visible edge along the tip's direction, label-free | 18/28 (+1.63) | 13/21 (+1.44) | 16/25 (+1.82) | 10/19 (+1.48) | 57/93 | -1 [-9, +7] | -5 [-15, +6] |
| visible edge, calibrated, along the tip's direction, label-free | 18/28 (+0.14) | 16/21 (+0.17) | 18/25 (+0.57) | 12/19 (+0.37) | 64/93 | +6 [+0, +12] | +2 [-6, +11] |
| rim-profile ridge along the tip's direction, label-free | 16/28 (+0.49) | 13/21 (+0.33) | 18/25 (+0.31) | 14/19 (+0.23) | 61/93 | +3 [-7, +13] | -1 [-8, +7] |
| network, that bin alone | 15/28 (+0.27) | 17/21 (+0.11) | 18/25 (+0.11) | 15/19 (+0.27) | 65/93 | +7 [-3, +17] | +3 [-7, +13] |
| network, pooled over +/- 3 bins | 15/28 (+0.27) | 17/21 (+0.11) | 18/25 (+0.11) | 14/19 (+0.27) | 64/93 | +6 [-5, +17] | +2 [-8, +12] |
| network, pooled over +/- 6 bins | 16/28 (+0.27) | 17/21 (+0.11) | 18/25 (+0.11) | 14/19 (+0.27) | 65/93 | +7 [-4, +18] | +3 [-7, +13] |
| network, pooled over +/- 12 bins | 17/28 (+0.27) | 18/21 (+0.11) | 17/25 (+0.11) | 14/19 (+0.27) | 66/93 | +8 [-2, +18] | +4 [-6, +13] |
| network, pooled over +/- 24 bins | 17/28 (+0.27) | 19/21 (+0.11) | 19/25 (+0.11) | 14/19 (+0.27) | 69/93 | +11 [+1, +21] | +7 [-3, +17] |
| network, pooled over every bin | 15/28 (+0.27) | 17/21 (+0.11) | 13/25 (+0.11) | 11/19 (+0.27) | 56/93 | -2 [-14, +10] | -6 [-18, +6] |
| network, pooled from the reading's onset on | 15/28 (+0.27) | 17/21 (+0.11) | 12/25 (+0.11) | 11/19 (+0.27) | 55/93 | -3 [-16, +9] | -7 [-19, +5] |

per movie against the reading's own length (paired over grains, 95%):
- (the annotator's exit, oracle): ld 19 vs 19 of 28 (+0 [-6, +6]); m2 21 vs 15 of 21 (+6 [+2, +11]); m1 23 vs 16 of 25 (+7 [+2, +12]); wt 17 vs 8 of 19 (+9 [+5, +13])
- census circle along the tip's direction, label-free: ld 18 vs 19 of 28 (-1 [-5, +3]); m2 13 vs 15 of 21 (-2 [-5, +0]); m1 18 vs 16 of 25 (+2 [-3, +7]); wt 13 vs 8 of 19 (+5 [+0, +10])
- visible edge, calibrated, along the tip's direction, label-free: ld 18 vs 19 of 28 (-1 [-4, +2]); m2 16 vs 15 of 21 (+1 [+0, +3]); m1 18 vs 16 of 25 (+2 [+0, +5]); wt 12 vs 8 of 19 (+4 [+1, +8])
- rim-profile ridge along the tip's direction, label-free: ld 16 vs 19 of 28 (-3 [-8, +2]); m2 13 vs 15 of 21 (-2 [-5, +0]); m1 18 vs 16 of 25 (+2 [-3, +7]); wt 14 vs 8 of 19 (+6 [+0, +11])
- network, pooled over +/- 12 bins: ld 17 vs 19 of 28 (-2 [-7, +3]); m2 18 vs 15 of 21 (+3 [+0, +8]); m1 17 vs 16 of 25 (+1 [-5, +7]); wt 14 vs 8 of 19 (+6 [+1, +11])
- network, that bin alone: ld 15 vs 19 of 28 (-4 [-10, +1]); m2 17 vs 15 of 21 (+2 [-2, +6]); m1 18 vs 16 of 25 (+2 [-4, +8]); wt 15 vs 8 of 19 (+7 [+3, +11])

## (b2, tip-trajectory reader only) the same, only traces of grains the tip-trajectory reader read (flag reader:tiptraj), the constants from such traces too

the tip's direction against the annotator's exit direction (both round the reading's grain centre), median abs degrees: ld 1.2, m2 4.3, m1 2.6, wt 4.4; the reading's tip from the annotator's apex, median px: ld 2.3, m2 1.7, m1 1.5, wt 1.5

| method | ld (c) | m2 (c) | m1 (c) | wt (c) | pooled | vs the reading's own length | vs census along the tip's direction |
|---|---|---|---|---|---|---|---|
| the reading's own length | 3/3 | 15/21 | 16/25 | 8/19 | 42/68 | +0 [+0, +0] | -3 [-12, +6] |
| (the annotator's exit, oracle) | 2/3 (+0.27) | 21/21 (+0.25) | 21/25 (+0.44) | 17/19 (+0.38) | 61/68 | +19 [+11, +28] | +16 [+6, +27] |
| census circle (annotator's angle) | 2/3 (+1.04) | 13/21 (+1.05) | 17/25 (+1.20) | 14/19 (+0.92) | 46/68 | +4 [-4, +12] | +1 [-2, +5] |
| visible edge (annotator's angle) | 3/3 (+1.62) | 15/21 (+1.62) | 15/25 (+2.01) | 9/19 (+1.92) | 42/68 | +0 [-7, +7] | -3 [-13, +7] |
| visible edge, calibrated (annotator's angle) | 2/3 (-0.03) | 16/21 (-0.06) | 18/25 (+0.16) | 12/19 (+0.30) | 48/68 | +6 [+0, +13] | +3 [-5, +12] |
| rim-profile ridge (annotator's angle) | 2/3 (+0.26) | 13/21 (+0.03) | 21/25 (-0.14) | 13/19 (+0.04) | 49/68 | +7 [-1, +16] | +4 [-5, +13] |
| census circle along the tip's direction, label-free | 2/3 (+1.15) | 12/21 (+1.29) | 18/25 (+1.31) | 13/19 (+1.07) | 45/68 | +3 [-6, +12] | +0 [+0, +0] |
| visible edge along the tip's direction, label-free | 3/3 (+1.63) | 16/21 (+1.63) | 16/25 (+2.34) | 10/19 (+1.92) | 45/68 | +3 [-3, +9] | +0 [-9, +9] |
| visible edge, calibrated, along the tip's direction, label-free | 2/3 (+0.14) | 16/21 (+0.18) | 18/25 (+0.64) | 12/19 (+0.40) | 48/68 | +6 [+1, +11] | +3 [-5, +12] |
| rim-profile ridge along the tip's direction, label-free | 2/3 (+0.49) | 13/21 (+0.35) | 18/25 (+0.29) | 14/19 (+0.22) | 47/68 | +5 [-4, +14] | +2 [-6, +10] |
| network, that bin alone | 3/3 (+0.27) | 17/21 (+0.25) | 19/25 (+0.44) | 15/19 (+0.38) | 54/68 | +12 [+3, +21] | +9 [+1, +18] |
| network, pooled over +/- 3 bins | 3/3 (+0.27) | 17/21 (+0.25) | 19/25 (+0.44) | 14/19 (+0.38) | 53/68 | +11 [+2, +20] | +8 [-1, +17] |
| network, pooled over +/- 6 bins | 3/3 (+0.27) | 18/21 (+0.25) | 19/25 (+0.44) | 14/19 (+0.38) | 54/68 | +12 [+3, +22] | +9 [+0, +19] |
| network, pooled over +/- 12 bins | 3/3 (+0.27) | 20/21 (+0.25) | 19/25 (+0.44) | 14/19 (+0.38) | 56/68 | +14 [+5, +23] | +11 [+2, +21] |
| network, pooled over +/- 24 bins | 3/3 (+0.27) | 19/21 (+0.25) | 20/25 (+0.44) | 15/19 (+0.38) | 57/68 | +15 [+6, +24] | +12 [+3, +21] |
| network, pooled over every bin | 3/3 (+0.27) | 17/21 (+0.25) | 12/25 (+0.44) | 10/19 (+0.38) | 42/68 | +0 [-11, +11] | -3 [-15, +9] |
| network, pooled from the reading's onset on | 3/3 (+0.27) | 17/21 (+0.25) | 11/25 (+0.44) | 10/19 (+0.38) | 41/68 | -1 [-12, +10] | -4 [-16, +8] |

per movie against the reading's own length (paired over grains, 95%):
- (the annotator's exit, oracle): ld 2 vs 3 of 3 (-1 [-3, +0]); m2 21 vs 15 of 21 (+6 [+2, +11]); m1 21 vs 16 of 25 (+5 [+0, +10]); wt 17 vs 8 of 19 (+9 [+5, +13])
- census circle along the tip's direction, label-free: ld 2 vs 3 of 3 (-1 [-3, +0]); m2 12 vs 15 of 21 (-3 [-8, +0]); m1 18 vs 16 of 25 (+2 [-3, +7]); wt 13 vs 8 of 19 (+5 [+0, +10])
- visible edge, calibrated, along the tip's direction, label-free: ld 2 vs 3 of 3 (-1 [-3, +0]); m2 16 vs 15 of 21 (+1 [+0, +3]); m1 18 vs 16 of 25 (+2 [+0, +5]); wt 12 vs 8 of 19 (+4 [+1, +8])
- rim-profile ridge along the tip's direction, label-free: ld 2 vs 3 of 3 (-1 [-3, +0]); m2 13 vs 15 of 21 (-2 [-5, +0]); m1 18 vs 16 of 25 (+2 [-3, +7]); wt 14 vs 8 of 19 (+6 [+0, +11])
- network, pooled over +/- 12 bins: ld 3 vs 3 of 3 (+0 [+0, +0]); m2 20 vs 15 of 21 (+5 [+1, +10]); m1 19 vs 16 of 25 (+3 [-3, +9]); wt 14 vs 8 of 19 (+6 [+1, +11])
- network, that bin alone: ld 3 vs 3 of 3 (+0 [+0, +0]); m2 17 vs 15 of 21 (+2 [-2, +6]); m1 19 vs 16 of 25 (+3 [-3, +9]); wt 15 vs 8 of 19 (+7 [+3, +11])

## older tubes (>= 15 px), scored FULL traces with a route in the stored reading: the reading's own route measured from the predicted exit to its tip (`along`) + c

| method | ld (c) | m2 (c) | m1 (c) | wt (c) | pooled | vs the reading's own length |
|---|---|---|---|---|---|---|
| the reading's own length | 57/70 | 20/29 | 11/22 | 22/56 | 110/177 | +0 [+0, +0] |
| (the annotator's exit, oracle) | 44/70 (+0.14) | 18/29 (-0.04) | 14/22 (-0.07) | 25/56 (-0.73) | 101/177 | -9 [-22, +3] |
| census circle (annotator's angle) | 41/70 (+0.61) | 17/29 (+0.41) | 14/22 (+0.30) | 22/56 (-0.16) | 94/177 | -16 [-31, -2] |
| visible edge (annotator's angle) | 37/70 (+1.42) | 17/29 (+0.56) | 14/22 (+0.05) | 21/56 (-0.47) | 89/177 | -21 [-36, -6] |
| visible edge, calibrated (annotator's angle) | 40/70 (+0.17) | 16/29 (-0.43) | 14/22 (-0.42) | 21/56 (-1.03) | 91/177 | -19 [-34, -5] |
| network, that bin alone | 40/70 (+0.14) | 18/29 (-0.04) | 12/22 (-0.07) | 21/56 (-0.73) | 91/177 | -19 [-34, -5] |
| network, pooled over +/- 12 bins | 41/70 (+0.14) | 17/29 (-0.04) | 13/22 (-0.07) | 22/56 (-0.73) | 93/177 | -17 [-33, -2] |
| network, pooled over +/- 24 bins | 40/70 (+0.14) | 17/29 (-0.04) | 12/22 (-0.07) | 22/56 (-0.73) | 91/177 | -19 [-34, -5] |
| network, pooled over every bin | 40/70 (+0.14) | 17/29 (-0.04) | 11/22 (-0.07) | 19/56 (-0.73) | 87/177 | -23 [-39, -8] |

## the network's confidence (the pooled map's value at its exit, +/- 12 bins), held out

| confidence | traces (all) | 2D error median | within 2 px | young scored traces | length to the annotator's apex in tolerance |
|---|---|---|---|---|---|
| 0 to 0.05 | 2 | 6.70 | 0% | 1 | 0/1 |
| 0.05 to 0.15 | 21 | 4.70 | 29% | 10 | 6/10 |
| 0.15 to 0.3 | 128 | 2.53 | 41% | 30 | 26/30 |
| 0.3 to 0.5 | 170 | 1.65 | 62% | 52 | 43/52 |
| 0.5 to 1 | 46 | 1.12 | 85% | 15 | 12/15 |
| no map (bin outside the maps) | 1 | | | 1 | |
