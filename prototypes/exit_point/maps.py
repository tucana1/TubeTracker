"""Heat maps of every labelled grain of a movie at every bin, for one or more exit-point networks (one pass: the inputs
are computed once and run through each network).

    python -m prototypes.exit_point.maps MOVIE NAME[=PATH] [NAME[=PATH] ...] [--device cpu] [--stride 1]

Writes ``maps/<NAME>__<MOVIE>.npz`` under runs/research/exit_point: per grain ``h_<gid>`` (uint8 P x 250, bins x 80 x
80), ``c_<gid>`` (each crop's centre, reference, whole pixels) and ``bins``. A crop follows the grain by the labelling
tool's offsets (``Mov.centre``); any other idea of where the grain is can be decoded from the same crops as long as it
lies within ~10 px. NAME alone means runs/research/exit_point/NAME.pt.
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from .common import OUT, Mov, load_net
from .infer import grain_heat


def run(name: str, models: dict, device: str | None = None, stride: int = 1, log=print) -> None:
    mv = Mov(name)
    nets = {k: load_net(p, device) for k, p in models.items()}
    bins = list(range(mv.rs + 1, mv.nb - 1, stride))
    out = {k: {"bins": np.array(bins)} for k in nets}
    t0 = time.time()
    for n, gid in enumerate(sorted(mv.labels)):
        f = mv.follow.get(gid)
        offsets = np.zeros((mv.nb, 2)) if f is None else np.asarray(f, float)
        heats, centres = grain_heat(mv, nets, mv.census(gid), offsets, bins)
        for k in nets:
            out[k][f"h_{gid}"] = heats[k]
            out[k][f"c_{gid}"] = centres.astype(np.int32)
        if n % 5 == 0:
            log(f"{name}: grain {n + 1}/{len(mv.labels)} ({time.time() - t0:.0f} s)", flush=True)
    (OUT / "maps").mkdir(parents=True, exist_ok=True)
    for k in nets:
        np.savez_compressed(OUT / "maps" / f"{k}__{name}.npz", **out[k])
    log(f"{name}: {len(mv.labels)} grains x {len(bins)} bins x {len(nets)} networks in {time.time() - t0:.0f} s",
        flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("movie")
    ap.add_argument("models", nargs="+")
    ap.add_argument("--device", default=None)
    ap.add_argument("--stride", type=int, default=1)
    a = ap.parse_args()
    run(a.movie, {m.split("=")[0]: (m.split("=")[1] if "=" in m else OUT / f"{m}.pt") for m in a.models},
        a.device, a.stride)
