"""A stored reading with its long-tube phase read by the whole-body follower (snake.py), scored as predictions.

    python -m prototypes.tipgraph.fuse MOVIE BASE NAME [rule] [--redo] [--stack STACK] [key=value ...]

BASE: runs/research/four_movies/bench/<movie>_<BASE>/predictions.json. Per scored grain the follower takes over at
the first bin the stored tube is >= ``snake.HAND`` px (its drawn tube there is the body to follow). Rules for the
bins after that: "follow" (the follower's length and tip), "max" (whichever reads the longer tube then), "stored"
(nothing changed: the check). Lengths are made non-decreasing. Writes .../<movie>_<NAME>/predictions.json (drift =
the followed drift, tips in the grain's frame) and prints the scores, paired against BASE. ``--stack``: the maps the
base was read with (``nodes.STACKS``; "v10" for a base named v10...). key=value: follower options (``snake.CFG``).
Follower tracks are kept in runs/research/tipgraph/<movie>/tracks_<BASE>.pkl when no option is given (``--redo``
after changing snake.py)."""
from __future__ import annotations

import json
import pickle
import sys
import time

import numpy as np

from sparsetrack import stack, tiptraj
from sparsetrack.evaluate import load, score
from sparsetrack.render import Renderer

from . import snake
from .drifts import followed
from .graph import Graph
from .nodes import MOVIES, OUT, REPO, stack_of

BENCH = REPO / "runs/research/four_movies/bench"


def monotone(y: np.ndarray) -> np.ndarray:
    """The non-decreasing series nearest ``y`` in least squares (pool adjacent violators)."""
    vals, wts = [], []
    for v in np.asarray(y, float):
        vals.append(float(v)), wts.append(1.0)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            w = wts[-2] + wts[-1]
            vals[-2:] = [(vals[-2] * wts[-2] + vals[-1] * wts[-1]) / w]
            wts[-2:] = [w]
    return np.repeat(vals, np.asarray(wts, int))


def default_stack(base: str) -> str:
    return "v10" if base.startswith("v10") else ""


class Setup:
    """One movie read by one base: its predictions, maps, detected tips, drifts and the hand-overs to the follower."""

    def __init__(self, movie: str, base: str, stk: str | None = None):
        from prototypes.four_movies.bench import scored
        from prototypes.four_movies.exit_oracle import run_data
        from tubetracker.app import overlay
        self.movie, self.base = movie, base
        self.stack = default_stack(base) if stk is None else stk
        cache, _, labels = MOVIES[movie]
        self.cache, self.labels = REPO / cache, REPO / labels
        self.lab = json.loads(self.labels.read_text())
        meta = json.loads((self.cache / "meta.json").read_text())
        self.rs, self.nb, self.fpb = int(meta.get("ref_start", 0)), int(meta["n_bins"]), int(meta["frames_per_bin"])
        self.pred_path = BENCH / f"{movie}_{base}" / "predictions.json"
        self.predd = json.loads(self.pred_path.read_text())
        self.pred = {g["id"]: g for g in self.predd["grains"]}
        self.vmax = float(self.predd.get("params", {}).get("vmax_px", snake.VMAX))
        self.gids = [g for g in scored(self.lab) if g in self.pred]
        prob, _, tag = stack_of(movie, self.stack)
        self.G = Graph(movie, tag, prob)
        self.frames = snake.Frames(Renderer(*stack.load(self.cache)))
        self.maps = snake.Maps(Renderer(*stack.load(REPO / prob)))
        self.census = {c["id"]: c for c in json.loads((self.cache / "grains.json").read_text())["grains"]}
        self.drifts = followed(movie, self.gids)
        data = self.data = run_data(f"fuse_{movie}_{base}", self.cache, self.pred_path)
        self.hand = {}     # grain -> (index into its length series, bin, drawn tube there, its recent speed)
        self.stored = {}   # grain -> bin -> (the stored reading's drawn tube, its length) from the hand-over on
        for gid in self.gids:
            L = np.asarray(self.pred[gid]["length"]["px"], float)
            bins_of = np.asarray(self.pred[gid]["length"]["frames"]) // self.fpb
            rec = {**data.grain(gid), "human": []}
            for i in np.flatnonzero(L >= snake.HAND)[:1]:
                t = overlay.tube_at(rec, int(bins_of[i]))
                if t and len(t) >= 3:
                    k = max(int(i) - snake.SPEED_BINS, int(np.flatnonzero(L > 0)[0]))
                    self.hand[gid] = (int(i), int(bins_of[i]), np.asarray(t, float), float(L[i] - L[k]) / max(int(i) - k, 1))
                    self.stored[gid] = {}
                    for j in range(int(i) + 1, len(L)):
                        if L[j] > L[j - 1] or j == int(i) + 1 or (j - int(i)) % 5 == 0:   # (a tube that has not grown: as before)
                            tj = overlay.tube_at(rec, int(bins_of[j]))
                            last = None if not tj or len(tj) < 3 else np.asarray(tj, float)
                        self.stored[gid][int(bins_of[j])] = (last, float(L[j]))

    def tubes(self, cfg: dict | None = None, keep_bodies: bool = False) -> dict:
        return {gid: snake.Tube(body, b, self.drifts[gid], self.census[gid], self.vmax, v, cfg, keep_bodies,
                                stored=self.stored[gid], L0=float(self.pred[gid]["length"]["px"][i]))
                for gid, (i, b, body, v) in self.hand.items()}

    def follow(self, cfgs: dict[str, dict], progress=None) -> dict[str, dict]:
        """name -> grain -> track (``snake.Tube.out`` + "i0"), every setting followed in one pass over the bins."""
        tubes = {name: self.tubes(cfg) for name, cfg in cfgs.items()}
        snake.follow_many(self.G, self.maps, [t for d in tubes.values() for t in d.values()], self.frames, progress=progress)
        out = {}
        for name, d in tubes.items():
            out[name] = {gid: None for gid in self.gids}
            for gid, t in d.items():
                out[name][gid] = {**t.out, "i0": self.hand[gid][0]}
        return out

    def fused(self, tr: dict, rule: str = "follow") -> dict:
        """The base's predictions with the follower's lengths and tips after each hand-over, by ``rule``."""
        new = []
        for res in self.predd["grains"]:
            gid = res["id"]
            t = tr.get(gid)
            if t is None or rule == "stored":
                new.append(res)
                continue
            res = dict(res)
            frames = list(res["length"]["frames"])
            L = np.asarray(res["length"]["px"], float).copy()
            stored_drift = tiptraj.drift_per_bin(res, self.rs, self.nb)
            d = self.drifts[gid]
            tips = [None if q is None else list(q) for q in (res.get("tip") or {}).get("xy") or [None] * len(frames)]
            bins_of = np.asarray(frames) // self.fpb
            for i, b in enumerate(bins_of):  # the stored tips, in the followed drift's frame
                if tips[i] is not None:
                    tips[i] = (np.asarray(tips[i], float) + stored_drift[b] - d[b]).round(2).tolist()
            i0, b0 = t["i0"], t["bins"][0]
            arc = np.asarray(t["arc"], float)
            for i in range(i0 + 1, len(frames)):
                k = int(bins_of[i]) - b0
                if not 0 <= k < len(arc):
                    continue
                Lf = float(L[i0] + arc[k] - arc[0])
                if rule == "follow" or (rule == "max" and Lf > L[i]):
                    L[i] = Lf
                    tips[i] = (np.asarray(t["tip"][k], float) - d[int(bins_of[i])]).round(2).tolist()
            L[i0:] = np.maximum(monotone(L[i0:]), L[i0])
            res["length"] = {"frames": frames, "px": [round(float(v), 2) for v in L]}
            res["final_length_px"] = round(float(L[-1]), 2)
            res["tip"] = {"frames": frames, "xy": tips}
            res["drift"] = {"frames": frames, "xy": np.round(d[bins_of], 2).tolist()}
            res["flags"] = list(res.get("flags", [])) + ["reader:follower"]
            new.append(res)
        return {**self.predd, "grains": new}

    def rows(self, tr: dict) -> list[dict]:
        """Per FULL trace: the stored and the followed length and tip against the annotator's (after a hand-over)."""
        rows = []
        for gid in self.gids:
            res, t = self.pred[gid], tr.get(gid)
            frames = np.asarray(res["length"]["frames"])
            L = np.asarray(res["length"]["px"], float)
            stored_drift = tiptraj.drift_per_bin(res, self.rs, self.nb)
            tips = (res.get("tip") or {}).get("xy")
            for b, lt in (self.lab["labels"][gid].get("traces") or {}).items():
                if lt["state"] != "full":
                    continue
                b = int(b)
                H, h = np.asarray(lt["path_xy_ref"], float), float(lt["length_px"])
                i = int(np.argmin(np.abs(frames - (lt.get("source_frame") or b * self.fpb + self.fpb // 2))))
                r = {"gid": gid, "bin": b, "h": h, "L_old": float(L[i]), "after": t is not None and b > t["bins"][0],
                     "tip_old": np.inf, "tip_new": np.inf, "L_new": float(L[i])}
                if tips is not None and tips[i] is not None and L[i] > 0:
                    r["tip_old"] = float(np.hypot(*(np.asarray(tips[i], float) + stored_drift[b] - H[-1])))
                if r["after"]:
                    k = t["bins"].index(b)
                    r["tip_new"] = float(np.hypot(*(np.asarray(t["tip"][k], float) - H[-1])))
                    r["L_new"] = float(L[t["i0"]] + t["arc"][k] - t["arc"][0])
                    r["found"], r["k"] = float(t["found"][k]), k
                else:
                    r["tip_new"] = r["tip_old"]
                tol_t, tol_l = max(5.0, 0.1 * h), max(2.0, 0.1 * h)
                r["old_tip_ok"], r["new_tip_ok"] = r["tip_old"] <= tol_t, r["tip_new"] <= tol_t
                r["old_len_ok"], r["new_len_ok"] = abs(r["L_old"] - h) <= tol_l, abs(r["L_new"] - h) <= tol_l
                rows.append(r)
        return rows


def tracks(S: Setup, redo: bool = False, cfg: dict | None = None) -> dict:
    f = OUT / S.movie / f"tracks_{S.base}.pkl"
    if f.exists() and not redo and not cfg:
        return pickle.loads(f.read_bytes())
    out = S.follow({"x": cfg or {}})["x"]
    for t in out.values():
        if t is not None:
            t.pop("bodies", None)
    if not cfg:
        f.write_bytes(pickle.dumps(out))
    return out


def main(movie: str, base: str, name: str, rule: str = "follow", redo: bool = False, stk: str | None = None,
         cfg: dict | None = None):
    sys.path.insert(0, str(REPO / "scripts"))
    from compare_predictions import paired, per_grain
    from prototypes.four_movies.bench import summary
    t0 = time.time()
    S = Setup(movie, base, stk)
    fused = S.fused(tracks(S, redo, cfg), rule)
    out = BENCH / f"{movie}_{name}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "predictions.json").write_text(json.dumps(fused))
    L_ = load(str(S.labels))
    rep, b_rep = score(L_, fused), score(L_, S.predd)
    txt = (f"{movie} {name} (rule {rule}): {summary(rep)} | {base}: {summary(b_rep)} | paired: "
           + "; ".join(paired(per_grain(b_rep), per_grain(rep))) + f" [{time.time() - t0:.0f} s]")
    print(txt, flush=True)
    (out / "bench.json").write_text(json.dumps({"summary": txt, "cfg": cfg or {}}))
    return rep


if __name__ == "__main__":
    sys.path.insert(0, str(REPO / "scripts"))
    from synth_bench import parse_value
    a = list(sys.argv[1:])
    redo = "--redo" in a
    stk = a.pop(a.index("--stack") + 1) if "--stack" in a else None
    a = [x for x in a if x not in ("--redo", "--stack")]
    cfg = {k: parse_value(v) for k, v in (x.split("=", 1) for x in a if "=" in x)}
    a = [x for x in a if "=" not in x]
    main(a[0], a[1], a[2], *(a[3:4]), redo=redo, stk=stk, cfg=cfg)
