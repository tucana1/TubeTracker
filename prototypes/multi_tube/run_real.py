"""Run the multi-tube detector on every census grain of the four real movies.

    nice -n 10 .venv/bin/python -m prototypes.multi_tube.run_real                 # all four movies
    nice -n 10 .venv/bin/python -m prototypes.multi_tube.run_real --movies ld --tag try --set join_px=5
    nice -n 10 .venv/bin/python -m prototypes.multi_tube.run_real --report        # the table, from the files
    nice -n 10 .venv/bin/python -m prototypes.multi_tube.run_real --cache runs/sparsetrack/<movie>/cache
                                                                                  # any analysed movie (its own maps)

Writes ``runs/research/multi_tube/real[_<tag>]/<movie>.json`` (per grain: its own tubes, the tubes not counted and
why, the refused starts) and prints one line per grain. The grains' followed drifts are kept in
``runs/research/multi_tube/drift/<movie>.json`` (following a grain is most of the time: 2-15 s a grain on a busy
machine; the detector itself ~1 s). One process, no network: the tube maps and tip-detector maps are the movies' own
caches.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from prototypes.multi_tube.detect import Settings, detect_movie  # noqa: E402

OUT = REPO / "runs/research/multi_tube"
# movie key -> (cache, tip-detector maps: the fold that never saw the movie where there is one)
MOVIES = {
    "ld": ("runs/sparsetrack/ld", "runs/sparsetrack/ld/det_tips_v3_all"),
    "m2": ("runs/sparsetrack/m2", "runs/research/tip_detector/det3/tip3_ldm1/m2"),
    "m1": ("runs/sparsetrack/m1", "runs/research/tip_detector/det3/tip3_ldm2/m1"),
    "wt": ("runs/sparsetrack/heldout_WT-HZ-10-7-26", "runs/sparsetrack/heldout_WT-HZ-10-7-26/det_tips_v3_all"),
}


def own_maps(cache: Path) -> tuple[str, Path, Path | None, Path]:
    """(name, cache, tip maps or None, tube maps) of a movie SparseTrack has analysed: the shipped networks' maps
    inside its cache (the run folder's name, where the cache is a run folder's ``cache``)."""
    from sparsetrack import learned, tiptraj
    cache = cache if cache.is_absolute() else REPO / cache
    name = cache.parent.name if cache.name == "cache" else cache.name
    prob = cache / f"prob_{learned.MODEL.stem}"
    if not (prob / "meta.json").exists():
        raise SystemExit(f"{prob} is not there: analyse the movie first (the app, or `sparsetrack run MOVIE`)")
    det = cache / f"det_{tiptraj.MODEL.stem}"
    return name, cache, det if (det / "meta.json").exists() else None, prob


def parse_value(v: str):
    for cast in (int, float):
        try:
            return cast(v)
        except ValueError:
            pass
    return {"true": True, "false": False}.get(v.lower(), v)


def settings(pairs: list[str] | None) -> Settings:
    return Settings(**{k: parse_value(v) for k, v in (kv.split("=", 1) for kv in pairs or [])})


def report(movie: str, doc: dict, census: list[dict]) -> str:
    """One movie's readings in a few lines: own tubes per grain (isolated grains and the rest), the flagged grains
    with their tubes, the branches reported, why starts were refused and tubes not counted."""
    iso = {g["id"]: bool(g["isolated"]) for g in census}
    gr = doc["grains"]

    def counts(sel):
        return "/".join(str(sum(min(g["n_tubes"], 2) == k for g in sel)) for k in (0, 1, 2))
    a, b = [g for g in gr if iso[g["id"]]], [g for g in gr if not iso[g["id"]]]
    lines = [f"== {movie}: {len(gr)} census grains; own tubes 0/1/2+: isolated {counts(a)} of {len(a)}, "
             f"clump or border {counts(b)} of {len(b)}"]
    for g in gr:
        if g["n_tubes"] >= 2:
            tubes = "; ".join(f"{t['exit_deg']:.0f} deg from bin {t['emerge_bin']}, {t['final_px']:.0f} px, conf "
                              f"{t['confidence']:.2f}" for t in g["tubes"])
            lines.append(f"   flagged {g['id']}{'' if iso[g['id']] else ' (not isolated)'}: {tubes}  "
                         f"{' '.join(f for f in g['flags'] if f != 'not_isolated')}")
    arms = [(g["id"], iso[g["id"]], a) for g in gr for t in g["tubes"] for a in t.get("branches", [])]
    if arms:  # forks in what the flood claimed; with older material beside the fork: more likely two tubes meeting
        clear = [(gid, a) for gid, i, a in arms if not a["older_beside"]]
        lines.append(f"   branches (one exit, two tips) with no older material beside the fork: {len(clear)} on "
                     f"{len({gid for gid, _ in clear})} grains ("
                     + ", ".join(f"{gid} at {a['at_px']:.0f} px from bin {a['from_bin']}, {a['length_px']:.0f} px"
                                 for gid, a in clear)
                     + f"); with older material beside: {len(arms) - len(clear)}")
    why: dict[str, int] = {}
    for g in gr:
        for r in g["rejected"]:
            why[r["why"].split(":")[0]] = why.get(r["why"].split(":")[0], 0) + 1
    fails: dict[str, int] = {}
    for g in gr:
        for t in g["others"]:
            for f in t["fails"]:
                fails[f.split(":")[0]] = fails.get(f.split(":")[0], 0) + 1
    lines.append(f"   refused starts: {why}; tubes kept but not counted: {fails}")
    return "\n".join(lines)


def write_csv(path: Path, movie: str, doc: dict, census: list[dict]) -> None:
    """One row per own tube (grains without one: a row with no tube): the table a person would open."""
    import csv
    iso = {g["id"]: bool(g["isolated"]) for g in census}
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["movie", "grain", "isolated", "own_tubes", "tube", "exit_deg", "start_bin", "onset_bin",
                    "final_px", "at_window_edge", "confidence", "tip_support", "branches", "flags", "why"])
        for g in doc["grains"]:
            head = [movie, g["id"], int(iso[g["id"]]), g["n_tubes"]]
            if not g["tubes"]:
                w.writerow(head + [""] * 9 + [" ".join(g["flags"]), ""])
            for i, t in enumerate(g["tubes"], 1):
                w.writerow(head + [i, t["exit_deg"], t["emerge_bin"], t["onset_bin"], t["final_px"],
                                   int(t["at_window_edge"]), t["confidence"], t.get("tip_support", ""),
                                   len(t.get("branches", [])), " ".join(g["flags"]), t["why"]])


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--movies", nargs="+", default=list(MOVIES), choices=list(MOVIES))
    ap.add_argument("--cache", help="instead of --movies: the cache of any movie SparseTrack has analysed; its tube "
                                    "and tip maps are the shipped networks' inside it (results under its folder's name)")
    ap.add_argument("--tag", default="", help="results go to real_<tag>/ (settings tried side by side)")
    ap.add_argument("--set", nargs="*", default=None, help="Settings overrides, key=value")
    ap.add_argument("--only", help="comma-separated grain ids (nothing is written)")
    ap.add_argument("--no-det", action="store_true", help="do not use the tip-detector maps")
    ap.add_argument("--report", action="store_true", help="only print the table of the results already written")
    args = ap.parse_args(argv)
    st = settings(args.set)
    out = OUT / ("real" + (f"_{args.tag}" if args.tag else ""))
    out.mkdir(parents=True, exist_ok=True)
    (OUT / "drift").mkdir(parents=True, exist_ok=True)
    todo = [(m, *MOVIES[m], None) for m in args.movies]
    if args.cache:
        todo = [own_maps(Path(args.cache))]
    for m, cache, det, prob in todo:
        census = json.loads((REPO / cache / "grains.json").read_text())["grains"]
        if args.report:
            print(report(m, json.loads((out / f"{m}.json").read_text()), census), flush=True)
            continue
        res = detect_movie(REPO / cache, st, prob_dir=prob, det_dir=None if args.no_det or det is None else REPO / det,
                           drift_file=OUT / "drift" / f"{m}.json", only=args.only.split(",") if args.only else None,
                           log=lambda s, m=m: print(f"{m} {s}", flush=True))
        if not args.only:
            (out / f"{m}.json").write_text(json.dumps(res))
            write_csv(out / f"{m}_tubes.csv", m, res, census)
            print(report(m, res, census), flush=True)


if __name__ == "__main__":
    main()
