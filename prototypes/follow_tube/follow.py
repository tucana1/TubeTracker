"""A tip detector that is told WHICH tube: "this tube's body some bins ago was here; where is its end now?"

    python -m prototypes.follow_tube.follow build MOVIE [...]            # items: (stored image crop, one tube's line)
    python -m prototypes.follow_tube.follow train --train ld m2 m1 --name fol_ldm2m1 [--iters 2500]
    python -m prototypes.follow_tube.follow val MOVIE --net NAME         # one step, a held-out movie's traces
    python -m prototypes.follow_tube.follow run MOVIE --net NAME [--step 6] [--thr 0.3]   # trace to trace, free

Why. The tip detector (prototypes/tip_detector) marks every growing tip. In a crowded field a long tube's own tip is
one of 60 to 260 peaks in its grain's window, often not among the strongest, and for tens of bins not there at all
(four_movies/tip_life.py); which tip belongs to which grain is left to the reader's search, which loses long tubes at
crossings. Here the network gets the tube's own earlier body as two more input channels (the body as a line, and a
spot at its end) and is asked for one thing only: the end of THAT tube now, and the body up to it. Every other tip
in view is a negative, so nothing in the crop is unlabelled: the whole crop is scored.

Training needs no new labels and no new images: the stored extractions of the tip detector (samples3_<movie>, at
traced bins) and of the tips between the traces (samplesD_<movie>, dense_labels) are reused. An item is one
extraction and one labelled tube whose tip at that bin is known and lies in it. The earlier body is made up on the
fly: the tube's line cut ``s`` px short (s = 0 for a tube that has not grown; mostly under 40 px, up to 100), moved
sideways by up to ~3 px (tubes swing) - a tube only grows at its tip, so an earlier body IS a shorter piece of the
later one.

``run`` (the test that matters): on a movie the network never saw, start from an annotator's trace and follow the
tube ``--step`` bins at a time to the grain's next trace, feeding each answer back as the next earlier body; the
length and tip there against the annotator's (tolerances as the bench). This is also what the app could do after a
person corrects one trace."""
from __future__ import annotations

import argparse
import json
import sys
import time

import cv2
import numpy as np

from sparsetrack import tiptraj

from prototypes.tip_detector.build import EXT
from prototypes.tip_detector.build3 import cut_path
from prototypes.tip_detector.common import OUT as TD, REPO, unet
from prototypes.tip_detector.common3 import CHANNELS3, CLIP, Q, Movie3

OUT = REPO / "runs/research/follow_tube"
S = 2 * EXT
NPT = 320            # points kept of a tube's line (2 px apart)
DET3 = {"ld": "tip3_m2m1", "m2": "tip3_ldm1", "m1": "tip3_ldm2"}   # the maps the tips between traces were placed with


# ---------------------------------------------------------------- items
def lines_at(mv: Movie3, D: dict, b: int) -> list[tuple[str, np.ndarray, float, float]]:
    """Every labelled tube whose tip at bin b is known: (grain, line in reference coordinates, length, sigma)."""
    from prototypes.dense_labels.build_dense import moved
    out = []
    for gid, lab in mv.labels.items():
        traces = lab.get("traces") or {}
        t = traces.get(str(b))
        if t is not None:
            if t["state"] == "full" and len(t.get("path_xy_ref") or []) >= 2:
                out.append((gid, np.asarray(t["path_xy_ref"], float), float(t["length_px"]), 2.0))
            continue
        e = D.get((gid, b))
        if e is not None and e["kind"] in ("peak", "bracketed"):
            t2 = traces[str(e["b2"])]
            q = moved(mv, gid, t2, e["b2"], b)
            k = float(np.hypot(*np.diff(q, axis=0).T).sum()) / max(float(t2["length_px"]), 1e-6)
            out.append((gid, cut_path(q, max(1.0, e["len"] * k)), float(e["len"]), 2.5 if e["kind"] == "peak" else 3.5))
    return out


def build(name: str, log=print) -> None:
    from prototypes.dense_labels.build_dense import place
    OUT.mkdir(parents=True, exist_ok=True)
    mv = Movie3(name)
    D = {}
    if name in DET3 and (TD / f"samplesD_{name}.npz").exists():
        D = place(mv, tiptraj.DetMaps(TD / "det3" / DET3[name] / name))
    src, idx, pts, Ls, sig, gi = [], [], [], [], [], []
    gids = sorted(mv.labels)
    for s_id, stem in enumerate(("samples3", "samplesD")):
        f = TD / f"{stem}_{name}.npz"
        if not f.exists():
            continue
        info = np.load(f)["info"]
        cache = {}
        for n, (g, b, kind, cx, cy, shift) in enumerate(info):
            if s_id == 0 and int(kind) not in (0, 1, 2):
                continue
            b = int(b)
            if b not in cache:
                cache[b] = lines_at(mv, D if s_id == 1 else {}, b)
            x0, y0 = cx - EXT + 0.5, cy - EXT + 0.5
            for gid, line, L, sg in cache[b]:
                q = line - [x0, y0]
                if L < 4 or not (16 <= q[-1][0] <= S - 16 and 16 <= q[-1][1] <= S - 16):
                    continue
                r = tiptraj._resample(q, 2.0)[0][-NPT:]          # the last 640 px of it
                p = np.full((NPT, 2), np.nan, np.float32)
                p[: len(r)] = r
                src.append(s_id); idx.append(n); pts.append(p); Ls.append(L); sig.append(sg); gi.append(gids.index(gid))
    np.savez_compressed(OUT / f"items_{name}.npz", src=np.array(src, np.int8), idx=np.array(idx, np.int32),
                        pts=np.stack(pts), L=np.array(Ls, np.float32), sigma=np.array(sig, np.float32),
                        grain=np.array(gi, np.int16), gids=np.array(gids))
    s = np.array(src)
    log(f"{name}: {len(s)} items ({int((s == 0).sum())} at traced bins, {int((s == 1).sum())} between traces), "
        f"tubes of at least 60 px: {int((np.array(Ls) >= 60).sum())}", flush=True)


# ---------------------------------------------------------------- the earlier body, as two channels
def prior_channels(line: np.ndarray, size: int) -> np.ndarray:
    """(2, size, size): the body as a soft line, and a spot (sigma 3 px) at its end. ``line``: pixel-centre coordinates."""
    body = np.zeros((size, size), np.float32)
    if len(line) >= 2:
        cv2.polylines(body, [np.round(line * 8).astype(np.int32)], False, 1.0, thickness=3, lineType=cv2.LINE_AA, shift=3)
    body = cv2.GaussianBlur(body, (0, 0), 1.0)
    jj, ii = np.meshgrid(np.arange(size, dtype=np.float32), np.arange(size, dtype=np.float32))
    spot = np.exp(-((jj - line[-1][0]) ** 2 + (ii - line[-1][1]) ** 2) / 18.0).astype(np.float32)
    return np.stack([np.minimum(body * 1.5, 1.0), spot])


def arc(line: np.ndarray) -> np.ndarray:
    return np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(line, axis=0).T))])


def shorter(line: np.ndarray, s: float) -> np.ndarray:
    """The line less its last ``s`` px (at least its first point)."""
    a = arc(line)
    if a[-1] - s <= 1.0:
        return line[:1].copy()
    return cut_path(line, a[-1] - s)


def swing(line: np.ndarray, rng, amp: float = 2.5, shift: float = 1.5) -> np.ndarray:
    """The line moved sideways as a tube swings: a slow wave of up to ``amp`` px and a shift of up to ``shift`` px."""
    if len(line) < 2:
        return line + rng.uniform(-shift, shift, 2)
    a = arc(line)
    t = np.gradient(line, axis=0)
    t /= np.maximum(np.hypot(*t.T), 1e-9)[:, None]
    n = np.stack([-t[:, 1], t[:, 0]], 1)
    wave = rng.uniform(0, amp) * np.sin(2 * np.pi * a / rng.uniform(40, 200) + rng.uniform(0, 2 * np.pi))
    return line + wave[:, None] * n + rng.uniform(-shift, shift, 2)


class Data:
    def __init__(self, movies, rng, T=128, v2=False, paint=0.0, own=None, share=0.5):
        self.rng, self.T, self.sets, self.v2, self.paint, self.painted = rng, T, [], v2, paint, []
        self.own, self.share = None, share
        if own:                                            # (movie, grains): a few checked grains of the movie to be read
            m, gids = own
            z = np.load(OUT / f"items_{m}.npz")
            w = np.where(z["L"] >= 60, 2.0, 1.0) * np.isin(z["gids"][z["grain"]], list(gids))
            xs = [np.load(TD / f"{stem}_{m}.npy", mmap_mode="r") if (TD / f"{stem}_{m}.npy").exists() else None
                  for stem in ("samples3", "samplesD")]
            w = w * (z["src"] == 0)                        # the person's own traces only
            self.own = {"x": xs, "src": z["src"], "idx": z["idx"], "pts": z["pts"], "sigma": z["sigma"], "w": w / w.sum()}
            print(f"{m}: {int((w > 0).sum())} items of {len(gids)} checked grains", flush=True)
        for m in movies:
            z = np.load(OUT / f"items_{m}.npz")
            xs = [np.load(TD / f"{stem}_{m}.npy", mmap_mode="r") if (TD / f"{stem}_{m}.npy").exists() else None
                  for stem in ("samples3", "samplesD")]
            w = np.where(z["L"] >= 60, 2.0, 1.0)
            self.sets.append({"x": xs, "src": z["src"], "idx": z["idx"], "pts": z["pts"], "sigma": z["sigma"], "w": w / w.sum()})
            print(f"{m}: {len(w)} items", flush=True)
            if paint > 0:                                  # long tubes painted into this movie's frames (paint.py)
                z = np.load(OUT / f"itemsP_{m}.npz")
                self.painted.append({"x": [np.load(TD / f"samplesP_{m}.npy", mmap_mode="r")], "src": z["src"], "idx": z["idx"],
                                     "pts": z["pts"], "sigma": z["sigma"], "w": np.full(len(z["L"]), 1.0 / len(z["L"]))})
                print(f"{m}: {len(z['L'])} painted items", flush=True)
        self.jj, self.ii = np.meshgrid(np.arange(T, dtype=np.float32), np.arange(T, dtype=np.float32))

    def cut(self) -> float:
        r = self.rng.random()
        if self.v2:
            return 0.0 if r < 0.12 else float(self.rng.uniform(0, 30)) if r < 0.55 else float(self.rng.uniform(30, 100))
        return 0.0 if r < 0.15 else float(self.rng.uniform(0, 40)) if r < 0.75 else float(self.rng.uniform(40, 100))

    def sample(self):
        rng, T = self.rng, self.T
        for _ in range(20):
            sets = self.painted if self.paint > 0 and rng.random() < self.paint else self.sets
            d = sets[rng.integers(len(sets))] if self.own is None or rng.random() >= self.share else self.own
            i = int(rng.choice(len(d["w"]), p=d["w"]))
            line = d["pts"][i]
            line = line[np.isfinite(line[:, 0])].astype(np.float64)
            th = rng.uniform(0, 2 * np.pi)
            c, s = np.cos(th), np.sin(th)
            Rm = np.array([[c, -s], [s, c]])
            if rng.random() < 0.5:
                Rm = Rm @ np.diag([-1.0, 1.0])
            slack = max(0.0, (S / (abs(c) + abs(s)) - T) / 2 - 1)
            M = np.zeros((2, 3))
            M[:, :2] = Rm
            M[:, 2] = (T - 1) / 2 + rng.uniform(-slack, slack, 2) - Rm @ [(S - 1) / 2, (S - 1) / 2]
            apex = M[:, :2] @ line[-1] + M[:, 2]
            if not (6 <= apex[0] <= T - 7 and 6 <= apex[1] <= T - 7):
                continue
            sw = (5.0, 4.0) if self.v2 else (2.5, 1.5)
            for _ in range(8):
                old = swing(shorter(line, self.cut()), rng, *sw)
                e = M[:, :2] @ old[-1] + M[:, 2]
                if 6 <= e[0] <= T - 7 and 6 <= e[1] <= T - 7:
                    break
            else:
                old = swing(shorter(line, 0.0), rng, *sw)
            x = d["x"][int(d["src"][i])][int(d["idx"][i])].astype(np.float32) / Q
            xw = np.stack([cv2.warpAffine(np.ascontiguousarray(ch), M, (T, T), flags=cv2.INTER_LINEAR,
                                          borderMode=cv2.BORDER_REFLECT) for ch in x])
            for k in range(len(xw)):
                xw[k] = xw[k] * np.exp(rng.uniform(np.log(0.6), np.log(1.6))) + rng.uniform(-0.1, 0.1)
                if rng.random() < 0.5:
                    xw[k] += rng.normal(0, rng.uniform(0, 0.15), (T, T)).astype(np.float32)
            if rng.random() < 0.3:
                sg = rng.uniform(0.3, 1.0)
                for k in range(len(xw)):
                    xw[k] = cv2.GaussianBlur(xw[k], (0, 0), sg)
            elif self.v2 and rng.random() < 0.3:      # a tube out of focus: wide and faint
                sg, f = rng.uniform(1.0, 2.8), rng.uniform(0.5, 1.0)
                for k in range(len(xw)):
                    xw[k] = cv2.GaussianBlur(xw[k], (0, 0), sg) * f
            lw, ow = line @ M[:, :2].T + M[:, 2], old @ M[:, :2].T + M[:, 2]
            sig = float(d["sigma"][i])
            hm = np.exp(-((self.jj - apex[0]) ** 2 + (self.ii - apex[1]) ** 2) / (2 * sig ** 2)).astype(np.float32)
            pos = np.zeros((T, T), np.float32)
            qi, qj = int(round(apex[1])), int(round(apex[0]))
            pos[qi, qj] = hm[qi, qj] = 1.0
            body = np.zeros((T, T), np.float32)
            cv2.polylines(body, [np.round(lw * 8).astype(np.int32)], False, 1.0, thickness=5, lineType=cv2.LINE_8, shift=3)
            return np.concatenate([xw, prior_channels(ow, T)]), hm, pos, body
        raise RuntimeError("no item fits a crop")

    def batch(self, n):
        xs, hs, ps, bs = zip(*(self.sample() for _ in range(n)))
        f = lambda v: np.ascontiguousarray(np.stack(v), np.float32)
        return f(xs), f(hs)[:, None], f(ps)[:, None], f(bs)[:, None]


def train(args) -> None:
    import torch
    import torch.nn.functional as F
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    own = (args.adapt.split(":")[0], args.adapt.split(":")[1].split(",")) if args.adapt else None
    data = Data(args.train, np.random.default_rng(args.seed), v2=args.v2, paint=args.paint, own=own)
    widths = tuple(int(w) for w in args.widths.split(","))
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    net = unet(len(CHANNELS3) + 2, 2, widths)
    with torch.no_grad():
        net.head.bias[0] = -2.19
    if args.init:                                         # carried on from a trained network
        net.load_state_dict(torch.load(str(OUT / f"{args.init}.pt"), map_location="cpu", weights_only=False)["state"])
    net = net.to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.iters, pct_start=0.05)
    t0, run_, first = time.time(), np.zeros(3), 1
    part = OUT / f"{args.name}.part.pt"                   # carried on from here after a stop (other random items)
    if part.exists():
        ck = torch.load(str(part), map_location="cpu", weights_only=False)
        net.load_state_dict(ck["state"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        first = ck["it"] + 1
        data = Data(args.train, np.random.default_rng([args.seed, first]), v2=args.v2, paint=args.paint, own=own)
        print(f"carried on from step {first - 1}", flush=True)
    for it in range(first, args.iters + 1):
        x, hm, pos, body = (torch.from_numpy(v).to(dev) for v in data.batch(args.batch))
        out = net(x)
        lt, lb = out[:, :1], out[:, 1:2]
        p = torch.sigmoid(lt)
        l_pos = -((1 - p) ** 2 * F.logsigmoid(lt) * pos).sum()
        l_neg = -(((1 - hm) ** 4) * p ** 2 * F.logsigmoid(-lt) * (1 - pos)).sum()
        l_tip = (l_pos + l_neg) / pos.sum().clamp(min=1.0)
        l_body = F.binary_cross_entropy_with_logits(lb, body, pos_weight=torch.tensor(3.0, device=dev))
        loss = l_tip + l_body
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        run_ += [loss.item(), l_tip.item(), l_body.item()]
        if it % 250 == 0:
            print(f"it {it}: loss {run_[0] / 250:.3f} tip {run_[1] / 250:.3f} body {run_[2] / 250:.3f} ({time.time() - t0:.0f} s)", flush=True)
            run_[:] = 0
        if it % 1000 == 0 and it < args.iters:
            torch.save({"state": net.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "it": it},
                       part.with_suffix(".tmp"))
            part.with_suffix(".tmp").replace(part)
    OUT.mkdir(parents=True, exist_ok=True)
    torch.save({"state": {k: v.cpu() for k, v in net.state_dict().items()}, "widths": widths, "train": args.train,
                "args": vars(args)}, OUT / f"{args.name}.pt")
    part.unlink(missing_ok=True)
    print(f"saved {OUT / (args.name + '.pt')} ({time.time() - t0:.0f} s)", flush=True)


def load(name: str):
    """A network by name, or several (``a+b``: their answers are averaged)."""
    import torch
    if "+" in name:
        return [load(n) for n in name.split("+")]
    ck = torch.load(str(OUT / f"{name}.pt"), map_location="cpu", weights_only=False)
    net = unet(len(CHANNELS3) + 2, 2, ck["widths"])
    net.load_state_dict(ck["state"])
    return net.eval().to("mps" if torch.backends.mps.is_available() else "cpu")


def answer(net, x: np.ndarray, old: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(tip map, body map) for image channels ``x`` (5, n, n; n a multiple of 8) and the earlier body ``old``."""
    import torch
    inp = np.concatenate([np.clip(x, -CLIP, CLIP), prior_channels(old, x.shape[-1])]).astype(np.float32)
    views = VIEWS[:TTA]
    stack = np.stack([np.rot90(inp[:, :, ::-1] if f else inp, k, axes=(1, 2)) for f, k in views])
    nets = net if isinstance(net, list) else [net]
    with torch.no_grad():
        z = torch.from_numpy(stack.copy()).to(next(nets[0].parameters()).device)
        ys = np.mean([torch.sigmoid(n(z)).cpu().numpy() for n in nets], axis=0)
    back = [np.rot90(y, -k, axes=(1, 2)) for y, (_, k) in zip(ys, views)]
    y = np.mean([b[:, :, ::-1] if f else b for b, (f, _) in zip(back, views)], axis=0)
    return y[0], y[1]


TTA = 1              # --tta: the answer is the mean over this many mirrored and turned views (1: as it is)
VIEWS = [(0, 0), (1, 2), (0, 2), (1, 0), (0, 1), (1, 1), (0, 3), (1, 3)]   # (mirrored, quarter turns)


# ---------------------------------------------------------------- one step, on stored extractions
def val(movie: str, name: str) -> None:
    net = load(name)
    z = np.load(OUT / f"items_{movie}.npz")
    x3 = np.load(TD / f"samples3_{movie}.npy", mmap_mode="r")
    use = np.flatnonzero(z["src"] == 0)
    for s in (0, 5, 15, 30, 50, 80):
        err, n_long, hit_long = [], 0, 0
        for i in use:
            line = z["pts"][i]
            line = line[np.isfinite(line[:, 0])].astype(np.float64)
            if arc(line)[-1] <= s + 4:
                continue
            old = shorter(line, s)
            if not (8 <= old[-1][0] <= S - 9 and 8 <= old[-1][1] <= S - 9):
                continue
            hm, _ = answer(net, x3[int(z["idx"][i])].astype(np.float32) / Q, old)
            y, x = np.unravel_index(int(np.argmax(hm)), hm.shape)
            e = float(np.hypot(x - line[-1][0], y - line[-1][1]))
            err.append(e)
            if z["L"][i] >= 150:
                n_long += 1
                hit_long += e <= 5
        err = np.array(err)
        print(f"{movie}, the earlier body {s} px short: {len(err)} items, strongest answer within 5 px of the tip "
              f"{int((err <= 5).sum())} ({(err <= 5).mean():.2f}), median {np.median(err):.1f} px | tubes of at least 150 px: "
              f"{hit_long} of {n_long}", flush=True)


# ---------------------------------------------------------------- trace to trace, free
SNAP = "window"   # how the anchor is put on the tube (sparsetrack.follow.anchor); --snap across: the shipped rule
REFIT = 70.0     # px of the body before its end that are found again at every step (a tube swings; its body must follow)


def smooth(route: np.ndarray, n: int = 5) -> np.ndarray:
    if len(route) < n + 2:
        return route
    k = np.ones(n) / n
    sm = np.stack([np.convolve(np.pad(route[:, a], n // 2, mode="edge"), k, mode="valid") for a in (0, 1)], 1)
    sm[0], sm[-1] = route[0], route[-1]
    return sm


def measure(body: np.ndarray) -> float:
    """A line's length as a tube's: resampled 2 px apart and smoothed over ~14 px (the joins of the pieces found
    again at each step would otherwise add their kinks)."""
    if len(body) < 2:
        return 0.0
    return float(arc(smooth(tiptraj._resample(body, 2.0)[0], 7))[-1])


NEAR, LEAP = 10.0, 8.0   # px: two tubes' ends this near are one end; a move longer than this is a leap, not growth
STRAIGHT = 0.0       # --straight: how much a tip that needs a sharp turn is discounted (0: not at all)


def onward(old: np.ndarray, size: int, k: float, tail: float = 24.0, full: float = 20.0) -> np.ndarray:
    """What the tip map is multiplied by: exp(-k (1 - cos turn)), the turn between the way the body's last ``tail`` px
    run and the way from its end to each pixel; nothing near the end, in full from ``full`` px on. Tubes bend, but
    they do not turn round within a few px: a strong tip there is the end of a tube this one crosses."""
    a = arc(old)
    i = int(np.searchsorted(a, max(a[-1] - tail, 0.0)))
    u = old[-1] - old[min(i, len(old) - 2)]
    n = float(np.hypot(*u))
    if n < 4.0:
        return np.ones((size, size), np.float32)
    jj, ii = np.meshgrid(np.arange(size) - old[-1][0], np.arange(size) - old[-1][1])
    d = np.hypot(jj, ii)
    cos = (jj * u[0] + ii * u[1]) / (n * np.maximum(d, 1e-6))
    return np.exp(-k * (1.0 - cos) * np.clip(d / full, 0.0, 1.0)).astype(np.float32)


def step(net, mv: Movie3, b: int, body: np.ndarray, L: float, thr: float, reach: float,
         taken=None) -> tuple[np.ndarray, float, float]:
    """The tube at bin ``b`` given its earlier body (reference coordinates, already moved with the grain) of length
    ``L``: (body, length, the answer's strength). The last REFIT px of the body are found again on the network's
    body map (from a point on the old body to the answered end), so the body follows a tube that swings; a tube
    never gets shorter (an answer back on the old body leaves it as it was)."""
    from skimage.graph import MCP_Geometric
    W, H = mv.R.width, mv.R.height
    cx = float(np.clip(round(body[-1][0]), EXT + 4, W - EXT - 4))
    cy = float(np.clip(round(body[-1][1]), EXT + 4, H - EXT - 4))
    x0, y0 = cx - EXT + 0.5, cy - EXT + 0.5
    old = body - [x0, y0]
    hm, bd = answer(net, mv.inputs3(b, cx, cy, EXT), old)
    jj, ii = np.meshgrid(np.arange(S), np.arange(S))
    hm = np.where(np.hypot(jj - old[-1][0], ii - old[-1][1]) <= reach, hm, 0.0)
    for p in (taken if taken is not None else ()):           # the ends of other tubes: not to be leapt onto (own.py)
        hm = np.where((np.hypot(jj - (p[0] - x0), ii - (p[1] - y0)) <= NEAR) & (np.hypot(jj - old[-1][0], ii - old[-1][1]) > LEAP),
                      0.0, hm)
    if STRAIGHT > 0:
        hm = hm * onward(old, hm.shape[0], STRAIGHT)
    y, x = np.unravel_index(int(np.argmax(hm)), hm.shape)
    v = float(hm[y, x])
    if v < thr:
        return body, L, v
    a = arc(old)
    d_body = np.hypot(old[:, 0] - x, old[:, 1] - y)
    j = int(np.argmin(d_body))
    if d_body[j] <= 6.0 and a[-1] - a[j] > 8.0:
        return body, L, v                                    # back on the old body: not shorter, left as it was
    ia = int(np.searchsorted(a, max(a[-1] - REFIT, 0.0)))    # the body is found again from here on
    while ia < len(old) - 1 and not (4 <= old[ia][0] <= S - 5 and 4 <= old[ia][1] <= S - 5):
        ia += 1
    from sparsetrack.follow import anchor                    # the shipped rule (--snap window: as until 10 Dec 2026)
    ay, ax = anchor(bd, old, ia, SNAP)                       # moved onto the tube, if the map shows it near
    mcp = MCP_Geometric(1.0 / (bd.astype(np.float64) + 0.05))
    mcp.find_costs([(ay, ax)], [(y, x)])
    route = smooth(tiptraj._resample(np.array(mcp.traceback((y, x)), float)[:, ::-1], 2.0)[0])
    new = np.vstack([body[:ia], route + [x0, y0]])
    L_new = L + measure(new) - measure(body)                 # the change of the line's own length
    if L_new < L - 0.1 * max(L, 20.0):                       # much shorter than it was: not believed
        return body, L, v
    return new, L_new, v


def follow(net, mv: Movie3, gid: str, b1: int, path: np.ndarray, L: float, b2: int, stride: int, thr: float,
           widen: float = 0.0, off: np.ndarray | None = None, keep: dict | None = None, relay=None, taken=None):
    """From a trace at b1 to bin b2: [(bin, length, tip, strength)] at every step, and the body at b2. ``widen``: px
    added to the reach for every bin since the tube last grew (a tip that was hidden at a crossing comes out
    further on), to 90 px in all."""
    if off is None:
        off = np.asarray(mv.offsets[gid], float) if gid in mv.offsets else np.zeros((mv.nb + 1, 2))
    body, b, out, grew = np.asarray(path, float), b1, [], b1
    while b < b2:
        nb_ = min(b + stride, b2)
        body = body + off[nb_] - off[b]
        if relay is not None:                       # another reading of this tube that has got further: carry on from it
            alt = relay(nb_)
            if alt is not None and taken is not None and np.hypot(*(np.asarray(alt[0])[-1] - body[-1])) > LEAP and any(
                    np.hypot(*(np.asarray(alt[0])[-1] - p)) <= NEAR for p in taken(nb_)):
                alt = None                          # the reader has leapt onto another tube's end
            if alt is not None and alt[1] > L + max(5.0, 0.1 * alt[1]):
                body, L, grew = np.asarray(alt[0], float), float(alt[1]), nb_
        L0 = L
        body, L, v = step(net, mv, nb_, body, L, thr, min(10.0 * (nb_ - b) + 12.0 + widen * (b - grew), 90.0),
                          taken(nb_) if taken is not None else None)
        if L > L0 + 0.5:
            grew = nb_
        b = nb_
        if keep is not None:
            keep[b] = (tiptraj._resample(body, 3.0)[0] - off[b]).astype(np.float32)   # the grain's frame, as the reader's
        out.append((b, L, body[-1].copy(), v))
    return out, body


def run(movie: str, name: str, stride: int, thr: float, widen: float = 0.0, log=print) -> None:
    from prototypes.four_movies.bench import OUT as BENCH, scored
    net = load(name)
    mv = Movie3(movie)
    lab = mv.L
    pred = {g["id"]: g for g in json.loads((BENCH / f"{movie}_v11" / "predictions.json").read_text())["grains"]}
    fpb = int(mv.meta["frames_per_bin"])
    rows = []
    t0 = time.time()
    for gid in scored(lab):
        if gid not in mv.labels:
            continue
        tr = [(b, t) for b, t in mv.traces(gid, ("full",)) if len(t.get("path_xy_ref") or []) >= 2]
        for (b1, t1), (b2, t2) in zip(tr[:-1], tr[1:]):
            if b2 > mv.hi or b1 < mv.lo:
                continue
            hist, body = follow(net, mv, gid, b1, t1["path_xy_ref"], float(t1["length_px"]), b2, stride, thr, widen)
            L = hist[-1][1]
            h = float(t2["length_px"])
            te = float(np.hypot(*(body[-1] - np.asarray(t2["path_xy_ref"][-1], float))))
            px = np.asarray(pred[gid]["length"]["px"], float)
            fr = np.asarray(pred[gid]["length"]["frames"], float)
            m = float(px[int(np.argmin(np.abs(fr - (b2 * fpb + fpb // 2))))])
            m1 = float(px[int(np.argmin(np.abs(fr - (b1 * fpb + fpb // 2))))])
            ok1 = abs(m1 - float(t1["length_px"])) <= max(2.0, 0.1 * float(t1["length_px"]))
            rows.append((h, L - h, te, m - h, float(t1["length_px"]) - h, ok1))
            log(f"{movie} {gid} b{b1}->{b2}: {t1['length_px']:.0f} -> annotator {h:.0f} px | followed {L:.0f} ({L - h:+.0f}), tip "
                f"{te:.0f} px off | the reader (not given the first trace) {m:.0f} ({m - h:+.0f})", flush=True)
    A = np.array(rows, float)
    tol, ttol = np.maximum(2.0, 0.1 * A[:, 0]), np.maximum(5.0, 0.1 * A[:, 0])
    hitf, hitr = np.abs(A[:, 1]) <= tol, np.abs(A[:, 3]) <= tol
    for nm, sel in (("all", np.ones(len(A), bool)), ("to under 60 px", A[:, 0] < 60), ("to 60-200 px", (A[:, 0] >= 60) & (A[:, 0] < 200)),
                    ("to 200 px or more", A[:, 0] >= 200)):
        if sel.any():
            log(f"{movie}, {nm}: {int(sel.sum())} trace pairs | followed: length within tolerance {int(hitf[sel].sum())}, "
                f"and tip {int((hitf & (A[:, 2] <= ttol))[sel].sum())}, tip alone {int((A[:, 2] <= ttol)[sel].sum())}, median error "
                f"{np.median(A[sel, 1]):+.0f} px | the reader {int(hitr[sel].sum())} | either {int((hitf | hitr)[sel].sum())} | the reader, "
                f"or where it was wrong at the first trace the follower: {int(np.where(A[:, 5] > 0, hitr, hitf)[sel].sum())}", flush=True)
    log(f"{time.time() - t0:.0f} s", flush=True)


# ---------------------------------------------------------------- no trace given: from the reader's own young tube
def auto(movie: str, name: str, stride: int, thr: float, widen: float, start_px: float = 25.0, bench: str = "v11",
         relay: bool = False, log=print) -> None:
    """Every scored grain: the follower started on the reader's own tube at the first bin it is ``start_px`` long
    (young tubes are what the reader reads best), run to the movie's end; all the grain's traces scored for the
    reader, for the follower (the reader's lengths before the start), and for the longer of the two at each bin."""
    from prototypes.four_movies.bench import OUT as BENCH, scored
    from prototypes.four_movies.retune import targets
    from sparsetrack.report import turned_path
    from sparsetrack.review import to_length
    net, mv = load(name), Movie3(movie)
    P = json.loads((BENCH / f"{movie}_{bench}" / "predictions.json").read_text())
    pred = {g["id"]: g for g in P["grains"]}
    ids = scored(mv.L)
    T = targets(movie, ids)
    rs, nb = mv.rs, mv.nb
    rows, t0_ = [], time.time()
    series, bodies = {}, {}
    for gid in ids:
        g = pred[gid]
        px = np.asarray((g.get("length") or {}).get("px") or np.zeros(nb - rs), float)
        Lf, tipf = px.copy(), None
        big = np.flatnonzero(px >= start_px)
        if len(big) and len(g.get("path") or []) >= 2:
            t0 = max(int(big[0]), mv.lo - rs)
            drift = tiptraj.drift_per_bin(g, rs, nb + 1)
            path = to_length(turned_path(g, t0, P), float(px[t0])) + drift[rs + t0]
            bodies[gid] = {}
            def other(b, g=g, px=px, drift=drift):      # the reader's own tube at bin b
                t = b - rs
                if not 0 <= t < len(px) or px[t] < start_px:
                    return None
                q = turned_path(g, t, P)
                return (to_length(q, float(px[t])) + drift[b], float(px[t])) if len(q) >= 2 else None
            hist, _ = follow(net, mv, gid, rs + t0, path, float(px[t0]), mv.hi, stride, thr, widen, off=drift, keep=bodies[gid],
                             relay=other if relay else None)
            hb = np.array([h[0] for h in hist]) - rs
            hl = np.array([h[1] for h in hist])
            for t in range(t0 + 1, len(px)):
                Lf[t] = hl[min(int(np.searchsorted(hb, t)), len(hl) - 1)]
            tipf = {int(h[0] - rs): h[2] - drift[h[0]] for h in hist}
        series[gid] = {"reader": px.tolist(), "follower": Lf.tolist()}
        for i, state, h, apex in T[gid]["traces"]:
            if state != "full":
                continue
            i = min(i, len(px) - 1)
            rows.append((h, px[i] - h, Lf[i] - h, max(px[i], Lf[i]) - h))
        log(f"{movie} {gid}: " + ", ".join(f"b{rs + min(i, len(px) - 1)} annotator {h:.0f} reader {px[min(i, len(px) - 1)]:.0f} follower "
                                             f"{Lf[min(i, len(px) - 1)]:.0f}" for i, st, h, _ in T[gid]["traces"] if st == "full"), flush=True)
    A = np.array(rows, float)
    tol = np.maximum(2.0, 0.1 * A[:, 0])
    for nm, sel in (("all", np.ones(len(A), bool)), ("under 60 px", A[:, 0] < 60), ("60-200 px", (A[:, 0] >= 60) & (A[:, 0] < 200)),
                    ("200 px or more", A[:, 0] >= 200)):
        if sel.any():
            log(f"{movie}, {nm}: {int(sel.sum())} traces | lengths within tolerance: the reader {int((np.abs(A[sel, 1]) <= tol[sel]).sum())}, "
                f"the follower from the reader's young tube {int((np.abs(A[sel, 2]) <= tol[sel]).sum())}, the longer of the two "
                f"{int((np.abs(A[sel, 3]) <= tol[sel]).sum())}, either {int(((np.abs(A[sel, 1]) <= tol[sel]) | (np.abs(A[sel, 2]) <= tol[sel])).sum())}"
                f" | median error: reader {np.median(A[sel, 1]):+.0f}, follower {np.median(A[sel, 2]):+.0f} px", flush=True)
    tag = f"auto_{movie}_{name}_s{stride}" + ("_relay" if relay else "") + ("" if SNAP == "window" else f"_{SNAP}") + (f"_tta{TTA}" if TTA > 1 else "") + (f"_st{STRAIGHT:g}" if STRAIGHT else "")
    (OUT / f"{tag}.json").write_text(json.dumps(series))
    import pickle
    (OUT / f"{tag}.bodies.pkl").write_bytes(pickle.dumps(bodies))   # a guide for the reader
    log(f"{time.time() - t0_:.0f} s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("build", "train", "val", "run", "auto"))
    ap.add_argument("movies", nargs="*")
    ap.add_argument("--train", nargs="+")
    ap.add_argument("--name", "--net", dest="name", default="fol")
    ap.add_argument("--widths", default="16,32,64,128")
    ap.add_argument("--iters", type=int, default=2500)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--step", type=int, default=6)
    ap.add_argument("--thr", type=float, default=0.3)
    ap.add_argument("--v2", action="store_true", help="training: more long gaps, tubes that swing more, defocus")
    ap.add_argument("--widen", type=float, default=0.0, help="run: px of reach added per bin without growth (to 90 px)")
    ap.add_argument("--snap", default="window", choices=("window", "across"), help="run, auto: the anchor's rule")
    ap.add_argument("--relay", action="store_true", help="auto: carry on from the reader's tube wherever it has got further")
    ap.add_argument("--paint", type=float, default=0.0, help="training: the share of painted long tubes (paint.py)")
    ap.add_argument("--straight", type=float, default=0.0, help="run, auto: a tip that needs a sharp turn counts for less")
    ap.add_argument("--init", help="training: start from this network")
    ap.add_argument("--adapt", help="training: MOVIE:GID,GID,... half the items from these grains of the movie to be read")
    ap.add_argument("--tta", type=int, default=1, choices=(1, 2, 4, 8), help="run, auto: mirrored and turned views averaged")
    a = ap.parse_args()
    globals()["SNAP"], globals()["TTA"], globals()["STRAIGHT"] = a.snap, a.tta, a.straight
    if a.cmd == "build":
        for m in a.movies:
            build(m)
    elif a.cmd == "train":
        train(a)
    elif a.cmd == "val":
        for m in a.movies:
            val(m, a.name)
    elif a.cmd == "auto":
        for m in a.movies:
            auto(m, a.name, a.step, a.thr, a.widen, relay=a.relay)
    else:
        for m in a.movies:
            run(m, a.name, a.step, a.thr, a.widen)
