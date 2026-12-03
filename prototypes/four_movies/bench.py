"""A SparseTrack variant on one labelled movie's scored grains, each movie read with networks that never saw it.

    python -m prototypes.four_movies.bench NAME MOVIE [key=value ...] [--base BASENAME] [--only-flag FLAG]

Writes runs/research/four_movies/bench/<movie>_<NAME>/ (predictions.json, bench.json) and prints the scores, paired
against <movie>_<BASENAME> when given. ``--only-flag FLAG`` (with --base): only the grains whose base reading carries a
flag starting with FLAG are read again, the others are the base's (for a change that touches only those grains).
Tip-detector maps: the fold that never saw the movie (ld tip3_m2m1, m2 tip3_ldm1, m1 tip3_ldm2; the wild type the
shipped all-movie detector, trained before it existed) unless ``tiptraj_det=`` says otherwise."""
from __future__ import annotations

import json
import sys
from dataclasses import fields
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
from sparsetrack.analyze import Params, analyze  # noqa: E402
from sparsetrack.evaluate import load, score  # noqa: E402

OUT = REPO / "runs/research/four_movies/bench"
MOVIES = {"ld": ("runs/sparsetrack/ld", "benchmark/labels/ld_v1.json", "runs/research/tip_detector/det3/tip3_m2m1/ld"),
          "m2": ("runs/sparsetrack/m2", "benchmark/labels/m2_v1.json", "runs/research/tip_detector/det3/tip3_ldm1/m2"),
          "m1": ("runs/sparsetrack/m1", "benchmark/labels/m1_v1.json", "runs/research/tip_detector/det3/tip3_ldm2/m1"),
          "wt": ("runs/sparsetrack/heldout_WT-HZ-10-7-26", "benchmark/labels/heldout_WT-HZ-10-7-26_v1.json", None)}


def scored(lab: dict) -> list[str]:
    return sorted(g for g, v in lab["grains"].items() if not v.get("excluded") and v.get("isolated", True))


def summary(rep: dict) -> str:
    return (f"onsets {rep['onset']['hits']}/{rep['onset']['n_timed']}, lengths {rep['length_full']['within_tolerance']}/"
            f"{rep['length_full']['n']}, length+tip {rep['tips']['length_and_tip']}")


def main(argv=None):
    from compare_predictions import paired, per_grain
    from synth_bench import parse_value
    argv = list(sys.argv[1:] if argv is None else argv)
    base = argv.pop(argv.index("--base") + 1) if "--base" in argv else None
    only_flag = argv.pop(argv.index("--only-flag") + 1) if "--only-flag" in argv else None
    argv = [a for a in argv if a not in ("--base", "--only-flag")]
    name, movie, sets = argv[0], argv[1], argv[2:]
    cache, labels, det = MOVIES[movie]
    names = {f.name for f in fields(Params)}
    kw = {"workers": 2}
    if det:
        kw["tiptraj_det"] = str(REPO / det)
    for kv in sets:
        k, v = kv.split("=", 1)
        if k not in names:
            raise SystemExit(f"unknown Params field {k}")
        kw[k] = parse_value(v)
    lab = json.loads((REPO / labels).read_text())
    ids = scored(lab)
    out = OUT / f"{movie}_{name}"
    base_pred = json.loads((OUT / f"{movie}_{base}" / "predictions.json").read_text()) if base else None
    if only_flag:
        flagged = {g["id"] for g in base_pred["grains"] if any(f.startswith(only_flag) for f in g.get("flags", []))}
        ids = [g for g in ids if g in flagged]
    pred = analyze(REPO / cache, out, grains_path=REPO / labels, params=Params(**kw), only=ids, log=lambda *a: None) \
        if ids else {"grains": []}
    if only_flag:  # the grains not read again are the base's
        again = {g["id"]: g for g in pred["grains"]}
        pred = {**base_pred, "grains": [again.get(g["id"], g) for g in base_pred["grains"]], "reread": sorted(again)}
        out.mkdir(parents=True, exist_ok=True)
        (out / "predictions.json").write_text(json.dumps(pred))
    rep = score(load(str(REPO / labels)), pred)
    txt = f"{movie} {name} {' '.join(sets)}: {summary(rep)}" + (f" [{len(ids)} grains read again]" if only_flag else "")
    if base_pred is not None:
        b_rep = score(load(str(REPO / labels)), base_pred)
        txt += f" | {base}: {summary(b_rep)} | paired: " + "; ".join(paired(per_grain(b_rep), per_grain(rep)))
    print(txt, flush=True)
    (out / "bench.json").write_text(json.dumps({"set": sets, "summary": txt}))


if __name__ == "__main__":
    main()
