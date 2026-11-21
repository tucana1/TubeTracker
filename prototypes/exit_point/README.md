# Learning where the annotator starts a trace: the tube's exit point, leave one movie out (prototype, 19 Nov 2026)

**Question.** A length is scored against a human trace that runs from the tube's EXIT from its grain (first click) to
its APEX (last click); half of all traces are young tubes (< 15 px) where 2 px decides. On the wild type's young tubes
the tip-trajectory reader's tip is good (median 1.5 px from the annotator's apex) and its start is not: its own lengths
hit 9 of 19, the straight distance from ITS tip to the ANNOTATOR'S exit (plus one constant) 17 of 19. The tracker
derives the start geometrically (census circle, corrected by the grain's visible edge on the first bins,
`analyze.exit_edge`), and the label-free rules tried for it did not transfer between movies
(prototypes/tip_trajectory/README.md, round 2). Can the annotator's exit be LEARNED from the traces, and does it carry
to a movie it never saw?

**Status: in progress** (code, samples and baselines done; the leave-one-movie-out networks and the tables follow).
