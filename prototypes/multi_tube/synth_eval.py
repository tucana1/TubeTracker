"""Synthetic two-tube grains: render a movie with second tubes, read it with the detector, score against the truth.

    nice -n 10 .venv/bin/python -m prototypes.multi_tube.synth_eval all --seed 0     # make, score, sheets, clean
    nice -n 10 .venv/bin/python -m prototypes.multi_tube.synth_eval rescore --seeds 0 1 2 [--set join_px=0]
    nice -n 10 .venv/bin/python -m prototypes.multi_tube.synth_eval report --seeds 1 2

``make``: a codec-exact synthetic movie on the sparse movie's field (preset v6, ``p_second`` 0.5: about half of the
grains with a tube grow a second one), its cache (``prepare`` with 25 frames a bin, reference from bin 0, plain
census) and its tube maps (``learned.prob_cache``: the shipped network, once, on the GPU - refused while a training
runs). ``score``: every census grain followed and read; the grains' map stacks are kept
(``<name>_stacks.npz``, a few MB) so that ``rescore`` can read them again with other settings after the cache is gone.
``sheets``: contact sheets of every grain with a true or a detected second tube. ``clean``: the 0.7 GB cache and the
movie are deleted; truth, readings, stacks and sheets stay (``runs/research/multi_tube/synth/``).

Scoring (``score_movie``), per scored grain (isolated, clear rim: the grains ``synth`` scores):
- truth "two tubes": both tubes at least ``--min-px`` (15) long at the end; "one tube": no second tube at all
  (whatever passes by); "none": a control. A grain whose second (or first) tube stays shorter is "short": reported,
  in neither class.
- detected: two or more own tubes. Recall and precision of that call; for the grains found, the second tube's
  start against the truth (the bin its length passes 2 px, as the benchmark's onsets) and its length against the
  truth at every 12th bin (tolerance max(2 px, 10%), as the benchmark's).
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from prototypes.multi_tube.detect import (Drifts, Settings, _ang_diff, grain_maps, grain_stack, open_cache,  # noqa: E402
                                          read_maps)
from prototypes.multi_tube.run_real import settings  # noqa: E402

BASE = REPO / "runs/sparsetrack/ld"
SYN = REPO / "runs/research/multi_tube/synth"
TRAINING = "prototypes.tip_detector.train3|prototypes.tube_net.train"


def name_of(seed: int, preset: str = "v6") -> str:
    return f"mt_{preset}_s{seed}"


# ----------------------------------------------------------------------------- make
def make(seed: int, preset: str = "v6", p_second: float = 0.5, force_gpu: bool = False, log=print) -> Path:
    """The synthetic movie, its cache and its tube maps (each step skipped if already there). Returns the cache."""
    from sparsetrack import learned, stack
    from sparsetrack.cli import write_census
    from sparsetrack.synth import make_movie, preset as make_preset
    name = name_of(seed, preset)
    SYN.mkdir(parents=True, exist_ok=True)
    movie, cache = SYN / f"{name}.mp4", SYN / f"{name}_cache"
    if not movie.exists() and not (cache / "grains.json").exists():
        make_movie(BASE, SYN, make_preset(preset, seed=seed, p_second=p_second), name=name, log=log)
    if not (cache / "grains.json").exists():
        started = time.time()
        stack.prepare(movie, cache, frames_per_bin=25, ref_bins=3, ref_start=0, log=lambda *a: None)
        write_census(cache, 3, False)
        log(f"{name}: cache in {time.time() - started:.0f} s")
    if not (cache / f"prob_{learned.MODEL.stem}" / "meta.json").exists():
        busy = subprocess.run(["pgrep", "-f", TRAINING], capture_output=True, text=True).stdout.split()
        if busy and not force_gpu:
            raise SystemExit(f"{name}: a training is running (pid {', '.join(busy)}): the tube maps need the GPU; "
                             f"run `make --seed {seed}` again later")
        learned.prob_cache(cache, log=log)
    return cache


# ----------------------------------------------------------------------------- read
def save_stacks(path: Path, stacks: dict[str, dict]) -> None:
    """Every grain's map stack (``grain_stack``) in one compressed file."""
    out = {}
    for gid, s in stacks.items():
        out[f"p_{gid}"] = s["pstack"]
        out[f"d_{gid}"] = s["drift"]
        out[f"m_{gid}"] = np.array([s["rs"], s["half"], -1 if s.get("lost_from") is None else s["lost_from"]])
        if s["outside"] is not None:
            out[f"o_{gid}"] = np.packbits(s["outside"], axis=None)
    np.savez_compressed(path, **out)


def load_stacks(path: Path) -> dict[str, dict]:
    z = np.load(path)
    out = {}
    for key in z.files:
        if not key.startswith("p_"):
            continue
        gid = key[2:]
        p = z[key]
        rs, half, lost = (int(v) for v in z[f"m_{gid}"])
        outside = (np.unpackbits(z[f"o_{gid}"], count=p.size).reshape(p.shape).astype(bool)
                   if f"o_{gid}" in z.files else None)
        out[gid] = {"pstack": p, "drift": z[f"d_{gid}"], "rs": rs, "half": half, "outside": outside,
                    "lost_from": None if lost < 0 else lost}
    return out


def read_cache(seed: int, st: Settings, preset: str = "v6", log=print) -> dict:
    """Every census grain of the synthetic movie followed and read; stacks, census and readings are written."""
    name = name_of(seed, preset)
    cache = SYN / f"{name}_cache"
    renderer, prob, meta, grains = open_cache(cache)
    drifts = Drifts(SYN / f"{name}_drift.json")
    stacks, results = {}, []
    started = time.time()
    for g in grains:
        others = [o for o in grains if o["id"] != g["id"]]
        d, lost = drifts.of(renderer, meta, g, others)
        stk = grain_stack(renderer, prob, meta, g, st.half, d, lost)
        stk["lost_from"] = lost
        stacks[g["id"]] = stk
        results.append(read_maps(grain_maps(stk, g, others, st), g, st, lost_from=lost))
    save_stacks(SYN / f"{name}_stacks.npz", stacks)
    (SYN / f"{name}_census.json").write_text(json.dumps({"grains": grains, "n_bins": int(meta["n_bins"])}))
    (SYN / f"{name}_pred.json").write_text(json.dumps({"settings": st.__dict__, "grains": results}))
    log(f"{name}: {len(grains)} census grains read in {time.time() - started:.0f} s")
    return {"grains": results}


def read_stacks(seed: int, st: Settings, preset: str = "v6", save: bool = False) -> dict:
    """The same readings from the kept stacks (no cache needed). ``save``: write them over ``<name>_pred.json`` (what
    ``report`` reads), so that the kept readings are those of the rules as they now stand."""
    name = name_of(seed, preset)
    grains = json.loads((SYN / f"{name}_census.json").read_text())["grains"]
    stacks = load_stacks(SYN / f"{name}_stacks.npz")
    results = []
    for g in grains:
        stk = stacks[g["id"]]
        if stk["half"] != st.half:
            raise SystemExit(f"{name}: stacks were kept at half {stk['half']} px, not {st.half}")
        others = [o for o in grains if o["id"] != g["id"]]
        results.append(read_maps(grain_maps(stk, g, others, st), g, st, lost_from=stk["lost_from"]))
    if save:
        (SYN / f"{name}_pred.json").write_text(json.dumps({"settings": st.__dict__, "grains": results}))
    return {"grains": results}


# ----------------------------------------------------------------------------- score
def _within(err: float, truth_len: float) -> bool:
    return abs(err) <= max(2.0, 0.1 * truth_len)


def score_movie(truth: dict, census: list[dict], results: list[dict], min_px: float = 15.0, window_px: float = 60.0,
                seed: int | None = None) -> list[dict]:
    """One row per census grain of a synthetic movie: what is true of it and what the detector read.

    Row: "grain" (census id), "truth_id" (s/c/f..., None: a census grain the scene gave no tube and does not score),
    "kind" ("two", "one", "none", "short": see the module docstring; "unscored": clump, low-contrast or unmatched
    grains), "n_true", "n_det", "flagged", the truth's attributes, and for a truly two-tube grain that was flagged:
    "exits_ok" (each true exit has a detected one within 40 degrees + the grain's turn), "onset_err" / "emerge_err"
    (detected second tube's onset / flood start less the bin the true one passes 2 px), "len" [(bin, detected,
    true)] at every 12th bin where the true second tube is 0-``window_px`` long.
    """
    fpb = int(truth["frames_per_bin"])
    by_id = {r["id"]: r for r in results}
    rows = []
    tg = truth["grains"]
    for g in census:
        res = by_id[g["id"]]
        near = sorted((math.hypot(v["x"] - g["x"], v["y"] - g["y"]), k) for k, v in tg.items())
        tid = near[0][1] if near and near[0][0] <= 6.0 else None
        t = truth["labels"][tid]["truth"] if tid else {}
        first_len = float(t.get("final_length_px", 0.0)) if tid and tid[0] in "sf" else 0.0
        sec = t.get("second")
        sec_len = float(sec["final_length_px"]) if sec else 0.0
        n_true = int(first_len > 0) + int(sec_len > 0)
        if tid is None or tid[0] == "f":
            kind = "unscored"
        elif tid[0] == "c":
            kind = "none"
        elif sec is None:
            kind = "one"
        elif min(first_len, sec_len) >= min_px:
            kind = "two"
        else:
            kind = "short"
        row = {"seed": seed, "grain": g["id"], "truth_id": tid, "kind": kind, "n_true": n_true,
               "n_det": res["n_tubes"], "flagged": res["n_tubes"] >= 2, "first_len": round(first_len, 1),
               "second_len": round(sec_len, 1), "isolated": bool(g.get("isolated")),
               "flags": res["flags"], "det_exits": [x["exit_deg"] for x in res["tubes"]],
               "det_conf": [x["confidence"] for x in res["tubes"]],
               "attrs": {k: t.get(k) for k in ("rotates", "max_rotation_deg", "max_drift_px", "free",
                                                "curl_rad_per_px", "anchored", "arriving", "dock_frame", "stub",
                                                "bright_core") if k in t}}
        if sec:
            row["separation_deg"] = sec["separation_deg"]
            row["second_first_visible_bin"] = (None if sec["first_visible_frame"] is None
                                               else sec["first_visible_frame"] // fpb)
            first_exit = sec["first_exit_deg"]
            turn = float(t.get("max_rotation_deg", 0.0))
            tubes = res["tubes"]
            m1 = [x for x in tubes if _ang_diff(x["exit_deg"], first_exit) <= 40.0 + turn]
            m2 = [x for x in tubes if _ang_diff(x["exit_deg"], sec["exit_deg"]) <= 40.0 + turn]
            row["first_found"], row["second_found"] = bool(m1), bool(m2)
            row["exits_ok"] = bool(m1) and bool(m2) and (len(m1) > 1 or len(m2) > 1 or m1[0] is not m2[0])
            if m2 and row["second_first_visible_bin"] is not None:
                d = min(m2, key=lambda x: _ang_diff(x["exit_deg"], sec["exit_deg"]))
                row["onset_err"] = d["onset_bin"] - row["second_first_visible_bin"]
                row["emerge_err"] = d["emerge_bin"] - row["second_first_visible_bin"]
                row["second_at_edge"] = d["at_window_edge"]
                tl = sec["length_px"]
                row["len"] = [(b, d["length_px"][b - res["first_bin"]], tl[b]) for b in range(8, len(tl) - 1, 12)
                              if 0 < tl[b] <= window_px and 0 <= b - res["first_bin"] < len(d["length_px"])]
        rows.append(row)
    return rows


def summary(rows: list[dict]) -> dict:
    """Pooled numbers over rows (``score_movie``): the two-tube call and the second tube's timing and length."""
    kinds = {k: [r for r in rows if r["kind"] == k] for k in ("two", "one", "none", "short", "unscored")}
    tp = sum(r["flagged"] for r in kinds["two"])
    fn = len(kinds["two"]) - tp
    fp = sum(r["flagged"] for r in kinds["one"] + kinds["none"])
    found = [r for r in kinds["two"] if r["flagged"]]
    on = [r["onset_err"] for r in found if "onset_err" in r]
    em = [r["emerge_err"] for r in found if "emerge_err" in r]
    ln = [(d - t, t) for r in found for _, d, t in r.get("len", [])]
    return {"two": len(kinds["two"]), "tp": tp, "fn": fn, "negatives": len(kinds["one"]) + len(kinds["none"]),
            "one": len(kinds["one"]), "none": len(kinds["none"]), "fp": fp,
            "fp_one": sum(r["flagged"] for r in kinds["one"]), "fp_none": sum(r["flagged"] for r in kinds["none"]),
            "recall": tp / max(tp + fn, 1), "precision": tp / max(tp + fp, 1) if tp + fp else float("nan"),
            "exits_ok": sum(bool(r.get("exits_ok")) for r in found),
            "short": len(kinds["short"]), "short_flagged": sum(r["flagged"] for r in kinds["short"]),
            "unscored": len(kinds["unscored"]), "unscored_flagged": sum(r["flagged"] for r in kinds["unscored"]),
            "count_right": sum(min(r["n_det"], 2) == min(r["n_true"], 2) for r in rows if r["kind"] != "unscored"),
            "count_n": sum(r["kind"] != "unscored" for r in rows),
            "onset_n": len(on), "onset_med": float(np.median(on)) if on else float("nan"),
            "onset_mae": float(np.mean(np.abs(on))) if on else float("nan"),
            "onset_within2": sum(abs(v) <= 2 for v in on),
            "emerge_med": float(np.median(em)) if em else float("nan"),
            "emerge_mae": float(np.mean(np.abs(em))) if em else float("nan"),
            "len_n": len(ln), "len_hit": sum(_within(e, t) for e, t in ln),
            "len_med_abs": float(np.median([abs(e) for e, _ in ln])) if ln else float("nan"),
            "len_bias": float(np.median([e for e, _ in ln])) if ln else float("nan")}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson interval of k / n."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    c, h = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / (1 + z * z / n), (c + h) / (1 + z * z / n)


def show(label: str, rows: list[dict]) -> None:
    s = summary(rows)
    rl, rh = wilson(s["tp"], s["tp"] + s["fn"])
    pl, ph = wilson(s["tp"], s["tp"] + s["fp"])
    print(f"{label}: two-tube grains found {s['tp']}/{s['two']} (recall {s['recall']:.2f}, 95% CI {rl:.2f}-{rh:.2f}); "
          f"flagged {s['tp'] + s['fp']}, of them truly two-tube {s['tp']} (precision {s['precision']:.2f}, "
          f"{pl:.2f}-{ph:.2f}); false on one-tube grains {s['fp_one']}/{s['one']}, on tubeless {s['fp_none']}/{s['none']}")
    print(f"    both true exits found {s['exits_ok']}/{s['tp']}; tube count right (0/1/2+) {s['count_right']}/{s['count_n']}; "
          f"short second tubes flagged {s['short_flagged']}/{s['short']}; unscored grains flagged "
          f"{s['unscored_flagged']}/{s['unscored']}")
    print(f"    second tube start (bins; 1 bin = 300 source frames) vs the truth passing 2 px: after the look-back "
          f"median {s['onset_med']:+.1f}, mean |e| {s['onset_mae']:.1f}, within 2 bins {s['onset_within2']}/{s['onset_n']}; "
          f"flood start median {s['emerge_med']:+.1f}, mean |e| {s['emerge_mae']:.1f}")
    print(f"    second tube length (every 12th bin, true 0-60 px): in tolerance {s['len_hit']}/{s['len_n']}, "
          f"median |e| {s['len_med_abs']:.1f} px, bias {s['len_bias']:+.1f} px", flush=True)


def misses(rows: list[dict]) -> None:
    for r in rows:
        if r["kind"] == "two" and not r["flagged"]:
            print(f"    missed  s{r['seed']} {r['grain']} ({r['truth_id']}): detected {r['n_det']} at {r['det_exits']}; "
                  f"true lengths {r['first_len']}/{r['second_len']} px, {r.get('separation_deg')} deg apart; first found "
                  f"{r.get('first_found')}, second found {r.get('second_found')}; {r['attrs']} {' '.join(r['flags'])}")
        elif r["kind"] in ("one", "none", "unscored") and r["flagged"]:
            print(f"    false   s{r['seed']} {r['grain']} ({r['truth_id']}, {r['kind']}): detected {r['n_det']} at "
                  f"{r['det_exits']} conf {r['det_conf']}; {r['attrs']} {' '.join(r['flags'])}")
        elif r["kind"] != "unscored" and min(r["n_det"], 2) != min(r["n_true"], 2):
            print(f"    count   s{r['seed']} {r['grain']} ({r['truth_id']}, {r['kind']}): detected {r['n_det']}, true "
                  f"{r['n_true']} (lengths {r['first_len']}/{r['second_len']} px); {r['attrs']} {' '.join(r['flags'])}")


def scored(seed: int, results: dict, preset: str = "v6", min_px: float = 15.0) -> list[dict]:
    name = name_of(seed, preset)
    truth = json.loads((SYN / f"{name}_truth.json").read_text())
    census = json.loads((SYN / f"{name}_census.json").read_text())["grains"]
    return score_movie(truth, census, results["grains"], min_px, seed=seed)


# ----------------------------------------------------------------------------- sheets
def sheets(seed: int, st: Settings, preset: str = "v6", which: str = "events") -> None:
    """Contact sheets (cache needed) of the grains with a true or a detected second tube (``which`` "events"), or of
    every scored grain ("all")."""
    import cv2
    from prototypes.multi_tube.sheets import sheet
    name = name_of(seed, preset)
    renderer, prob, meta, grains = open_cache(SYN / f"{name}_cache")
    drifts = Drifts(SYN / f"{name}_drift.json")
    rows = {r["grain"]: r for r in scored(seed, json.loads((SYN / f"{name}_pred.json").read_text()), preset)}
    out = SYN / "sheets" / name
    out.mkdir(parents=True, exist_ok=True)
    for g in grains:
        r = rows[g["id"]]
        if which == "events" and not (r["flagged"] or r["kind"] in ("two", "short")):
            continue
        if which == "all" and r["kind"] == "unscored":
            continue
        others = [o for o in grains if o["id"] != g["id"]]
        d, lost = drifts.of(renderer, meta, g, others)
        note = [f"TRUTH {r['truth_id']}: {r['kind']}, tubes {r['n_true']}, lengths {r['first_len']} / {r['second_len']} px"]
        if "separation_deg" in r:
            note.append(f"  second tube {r['separation_deg']:.0f} deg from the first, passes 2 px at bin "
                        f"{r['second_first_visible_bin']}")
        note.append(f"  {r['attrs']}")
        img, _ = sheet(renderer, prob, meta, g, others, st, d, lost, title=f"{name} ", note=note)
        tag = (("hit" if r["flagged"] else "miss") if r["kind"] == "two" else
               ("short_flagged" if r["flagged"] else "short") if r["kind"] == "short" else
               ("false" if r["flagged"] else r["kind"]))
        cv2.imwrite(str(out / f"{tag}_{name}_{g['id']}.png"), img)
    print(f"{name}: sheets -> {out}", flush=True)


def clean(seed: int, preset: str = "v6") -> None:
    name = name_of(seed, preset)
    for p in (SYN / f"{name}_cache", SYN / f"{name}.mp4"):
        if p.is_dir():
            shutil.rmtree(p)
        elif p.exists():
            p.unlink()
    print(f"{name}: cache and movie deleted", flush=True)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("make", "score", "sheets", "clean", "all", "rescore", "report"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seeds", type=int, nargs="+", help="rescore / report: these seeds")
    ap.add_argument("--preset", default="v6")
    ap.add_argument("--p-second", type=float, default=0.5)
    ap.add_argument("--min-px", type=float, default=15.0, help="a true two-tube grain: both tubes at least this long")
    ap.add_argument("--set", nargs="*", default=None, help="Settings overrides, key=value")
    ap.add_argument("--force-gpu", action="store_true", help="build the tube maps although a training is running")
    ap.add_argument("--which", default="events", choices=("events", "all"), help="sheets: which grains")
    ap.add_argument("--list", action="store_true", help="rescore / report: list the missed and the false grains")
    args = ap.parse_args(argv)
    st = settings(args.set)
    if args.cmd in ("make", "all"):
        make(args.seed, args.preset, args.p_second, args.force_gpu)
    if args.cmd in ("score", "all"):
        rows = scored(args.seed, read_cache(args.seed, st, args.preset), args.preset, args.min_px)
        show(name_of(args.seed, args.preset), rows)
        misses(rows)
    if args.cmd in ("sheets", "all"):
        sheets(args.seed, st, args.preset, args.which)
    if args.cmd in ("clean", "all"):
        clean(args.seed, args.preset)
    if args.cmd in ("rescore", "report"):
        rows = []
        for s in args.seeds or [args.seed]:
            # rescore with the rules as they stand (no --set) also renews the kept readings
            res = (read_stacks(s, st, args.preset, save=not args.set) if args.cmd == "rescore"
                   else json.loads((SYN / f"{name_of(s, args.preset)}_pred.json").read_text()))
            r = scored(s, res, args.preset, args.min_px)
            show(name_of(s, args.preset), r)
            rows += r
        if len(args.seeds or []) > 1:
            show("pooled", rows)
        if args.list:
            misses(rows)


if __name__ == "__main__":
    main()
