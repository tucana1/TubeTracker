"""Second tubes in ``sparsetrack/synth.py`` change nothing unless asked for: checked against the file as it was.

    nice -n 10 .venv/bin/python -m prototypes.multi_tube.synth_compat                 # v1-v6, seeds 0 and 3, ld field
    nice -n 10 .venv/bin/python -m prototypes.multi_tube.synth_compat --rev 65490e5 --presets v5 v6 --seeds 0 1 2

1. Every preset and seed, on a real field (default ``runs/sparsetrack/ld``): the scene built by the working copy's
   ``synth.py`` against the one built by the file at git revision ``--rev`` (default: the commit before second tubes),
   loaded side by side - the truth file (as JSON text) and the rendered frames at ``--frames`` times, noise included,
   must be identical.
2. With ``p_second`` > 0 (preset v6): every first tube, drift, debris and control of the scene is the scene's without
   second tubes, the truth of the other grains is unchanged, and the rendered frames differ only within reach of a
   second tube.
Prints one line per check and exits 1 if any fails.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from sparsetrack import synth as new  # noqa: E402

BEFORE = "65490e5"  # the commit before SynthConfig.p_second


def synth_at(rev: str):
    """``sparsetrack/synth.py`` as it is at git revision ``rev``, as a module of the ``sparsetrack`` package."""
    src = subprocess.run(["git", "show", f"{rev}:sparsetrack/synth.py"], capture_output=True, text=True, check=True,
                         cwd=REPO).stdout
    name = f"sparsetrack._synth_at_{rev}"
    mod = importlib.util.module_from_spec(importlib.util.spec_from_loader(name, loader=None))
    mod.__package__ = "sparsetrack"
    sys.modules[name] = mod  # dataclasses look their module up
    exec(compile(src, f"sparsetrack/synth.py@{rev}", "exec"), mod.__dict__)
    return mod


def same_scene(a, b, frames: list[int]) -> list[str]:
    """What differs between two scenes: their truth files or the frames rendered at ``frames`` (in that order: each
    render draws the next noise)."""
    out = []
    if json.dumps(a.truth("t"), sort_keys=True) != json.dumps(b.truth("t"), sort_keys=True):
        out.append("truth")
    for k in frames:
        if not np.array_equal(a.render(k), b.render(k)):
            out.append(f"frame {k}")
    return out


def check_second(cache: Path, name: str, seed: int, frames: list[int], p_second: float = 0.6) -> list[str]:
    """Faults of a scene with second tubes against the same scene without them (see the module docstring)."""
    base = new.Scene(cache, new.preset(name, seed=seed))
    two = new.Scene(cache, new.preset(name, seed=seed, p_second=p_second))
    out = []
    n = len(base.tubes)
    added = two.tubes[n:]
    if not added or any(not t.second for t in added) or any(t.second for t in two.tubes[:n]):
        out.append("second tubes are not exactly the tubes after the first ones")
    for a, b in zip(base.tubes, two.tubes[:n]):
        if not (np.array_equal(a.path, b.path) and a.onset == b.onset and a.rate == b.rate and a.amp == b.amp
                and a.bulb == b.bulb and (a.sched is None) == (b.sched is None)
                and (a.sched is None or np.array_equal(a.sched, b.sched))):
            out.append(f"first tube of {a.grain['id']} differs")
    if not (np.array_equal(base.drift, two.drift) and np.array_equal(base.gain, two.gain)
            and len(base.debris) == len(two.debris) and len(base.docks) == len(two.docks)
            and [g["id"] for g in base.controls] == [g["id"] for g in two.controls]):
        out.append("drift, gain, debris, docks or controls differ")
    ta, tb = base.truth("t"), two.truth("t")
    if list(ta["labels"]) != list(tb["labels"]):
        out.append("grain ids differ")
    for gid, lab in tb["labels"].items():
        rest = {k: v for k, v in lab["truth"].items() if k != "second"}
        if gid in ta["labels"] and (rest != ta["labels"][gid]["truth"] or lab["traces"] != ta["labels"][gid]["traces"]):
            out.append(f"truth of {gid} differs beyond its second tube")
    n_second = sum("second" in lab["truth"] for lab in tb["labels"].values())
    if n_second != len(added):
        out.append(f"{len(added)} second tubes, {n_second} in the truth")
    # where a second tube may show: within 20 px of its path (its widest cross-section), wherever its grain turns or
    # carries it, moved by the frame's drift
    reach = np.zeros((base.h, base.w), bool)
    yy, xx = np.mgrid[0:base.h, 0:base.w]
    for t in added:
        gx, gy = t.grain["x"], t.grain["y"]
        far = float(np.hypot(t.path[:, 0] - gx, t.path[:, 1] - gy).max()) + 20.0
        mv = t.move if t.move is not None else t.anchor
        far += float(np.abs(mv).max()) + 2.0 if mv is not None else 0.0
        reach |= np.hypot(xx - gx, yy - gy) <= far + float(np.abs(base.drift).max()) + 2.0
    for k in frames:
        fa, fb = base.render(k), two.render(k)
        if (fa != fb)[~reach].any():
            out.append(f"frame {k} differs away from every second tube")
    seps = [lab["truth"]["second"]["separation_deg"] for lab in tb["labels"].values() if "second" in lab["truth"]]
    if seps and min(seps) < two.cfg.second_sep_deg - 0.01:
        out.append(f"a second tube leaves {min(seps):.0f} degrees from the first")
    print(f"  ({len(added)} second tubes on {sum(t.scored for t in base.tubes)} scored grains with a tube; "
          f"separation {min(seps):.0f}-{max(seps):.0f} deg)" if seps else "  (no second tube)")
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--rev", default=BEFORE)
    ap.add_argument("--cache", default=str(REPO / "runs/sparsetrack/ld"))
    ap.add_argument("--presets", nargs="+", default=["v1", "v2", "v3", "v4", "v5", "v6"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 3])
    ap.add_argument("--frames", type=int, nargs="+", default=[0, 700, 1500, 2300, 3100, 3700, 4100, 4381])
    ap.add_argument("--digest", action="store_true",
                    help="print tests/test_multi_tube.py's BEFORE: the small test field's scenes as --rev renders them")
    args = ap.parse_args(argv)
    old = synth_at(args.rev)
    if args.digest:
        import shutil
        sys.path.insert(0, str(REPO / "tests"))
        import test_multi_tube as tm
        tmp = REPO / "runs/research/multi_tube/pt_digest"
        tmp.mkdir(parents=True, exist_ok=True)
        try:
            field = tm.write_field(tmp)
            print(json.dumps({name: tm.scene_digest(old.Scene(field, tm.scene_config(name, old)), name)
                              for name in ("v1", "v2", "v3", "v4", "v5", "v6")}, indent=1))
        finally:
            shutil.rmtree(tmp)
        return
    bad = 0
    for name in args.presets:
        if name == "v6" and "v6" not in old.preset.__doc__:
            continue
        for seed in args.seeds:
            diff = same_scene(old.Scene(args.cache, old.preset(name, seed=seed)),
                              new.Scene(args.cache, new.preset(name, seed=seed)), args.frames)
            bad += bool(diff)
            print(f"{name} seed {seed}: " + ("identical to " + args.rev + f" (truth and {len(args.frames)} frames)"
                                             if not diff else "DIFFERS: " + ", ".join(diff)), flush=True)
    for seed in args.seeds:
        diff = check_second(Path(args.cache), "v6", seed, args.frames[1:4])
        bad += bool(diff)
        print(f"v6 seed {seed} with second tubes: " + ("the scene without them, plus them" if not diff
                                                         else "FAULTS: " + "; ".join(diff)), flush=True)
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
