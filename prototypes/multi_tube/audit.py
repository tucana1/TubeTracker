"""The audit of what the detector flags on the real movies: every flagged grain looked at and classified.

    .venv/bin/python -m prototypes.multi_tube.audit                 # the table for the current results (real/)
    .venv/bin/python -m prototypes.multi_tube.audit --tag v0        # ...for an earlier round's (real_v0/)

``audit_real.json`` (next to this file) holds, per movie and grain, the class I gave it after looking at its contact
sheet (``sheets.py``; images over time with the detected tubes drawn) and a note. There are no multi-tube labels:
the classes are one reader's judgement of the images (Claude, not the investigator), and "second" means "looks
like a second tube of this grain to me", to be confirmed. Classes:

- ``second``: a second tube that looks like the grain's own (a stub at its rim that then elongates);
- ``second?``: probably, but the images leave room (short, faint, crowded);
- ``foreign``: another grain's tube passing, touching or crossing;
- ``neighbour``: a neighbouring grain's tube (clumps, touching grains), or a tube between two grains;
- ``curl``: the first tube coming back to its own grain;
- ``branch``: one exit, two tips;
- ``rim``: a rim mark of the tube network, debris docking, a focus change;
- ``moved``: the grain moved or turned (or was followed badly) and its one tube was read twice;
- ``unclear``.

The table: per movie the grains flagged in the results file, by class; flagged grains not yet classified; and
classified grains that the current rules no longer flag (what a tightening removed).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from prototypes.multi_tube.run_real import MOVIES, OUT  # noqa: E402

FILE = Path(__file__).with_name("audit_real.json")
CLASSES = ("second", "second?", "foreign", "neighbour", "curl", "branch", "rim", "moved", "unclear")


def table(tag: str = "") -> str:
    audit = json.loads(FILE.read_text())["grains"] if FILE.exists() else {}
    lines = []
    total = {c: 0 for c in CLASSES}
    for m, (cache, _) in MOVIES.items():
        f = OUT / ("real" + (f"_{tag}" if tag else "")) / f"{m}.json"
        if not f.exists():
            continue
        census = {g["id"]: g for g in json.loads((REPO / cache / "grains.json").read_text())["grains"]}
        flagged = [g["id"] for g in json.loads(f.read_text())["grains"] if g["n_tubes"] >= 2]
        seen = audit.get(m, {})
        by = {c: [g for g in flagged if seen.get(g, {}).get("class") == c] for c in CLASSES}
        todo = [g for g in flagged if g not in seen]
        gone = [g for g in seen if g not in flagged]
        iso = sum(bool(census[g]["isolated"]) for g in flagged)
        lines.append(f"{m}: {len(flagged)} of {len(census)} grains flagged ({iso} isolated, {len(flagged) - iso} in "
                     f"clumps or at the border): " + ", ".join(f"{c} {len(v)}" for c, v in by.items() if v))
        for c, v in by.items():
            total[c] += len(v)
            for g in v:
                lines.append(f"    {c:10s} {g}{'' if census[g]['isolated'] else ' (not isolated)'}: {seen[g].get('note', '')}")
        if todo:
            lines.append(f"    not yet classified: {', '.join(todo)}")
        if gone:
            lines.append("    classified earlier, no longer flagged: "
                         + ", ".join(f"{g} ({seen[g]['class']})" for g in gone))
    lines.append("all movies: " + ", ".join(f"{c} {n}" for c, n in total.items() if n))
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tag", default="")
    print(table(ap.parse_args().tag))
