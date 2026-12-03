"""Train an exit-point network on the traces of some movies (leave-one-movie-out: the others are never seen).

    python -m prototypes.exit_point.train --train ld m2 m1 --name exit_ldm2m1 [--channels A,D6,D12,D24,C]
        [--iters 2500] [--batch 16] [--crop 80] [--sigma 1.5] [--young-w 2] [--seed 0]

The tip detector's version 3 network and loss (prototypes/tip_detector/train3.py: U-Net 16-32-64-128 with BatchNorm,
CenterNet focal loss for the point, a weak BCE head for the traced body) with the exit as the point:
- target: a Gaussian (``--sigma`` px) at the exit, its nearest pixel the positive; nothing on a grain without a tube;
- scored (the loss counts only there): the disc r + SEARCH px round the labelled grain's centre and 6 px round its exit;
  elsewhere a neighbour's exit, which nobody labelled, may lie. The body head is scored there on ``trace`` samples and
  on the grains without a tube;
- augmentation: any rotation about the grain's centre, mirror, +/- JITTER px, then the tip detector's gain (0.6-1.6),
  offset, noise and blur per channel; crops of ``--crop`` px out of the 128 px extractions;
- a batch: every sample from a training movie drawn at random (the movies equally often), ``P_KIND`` of trace / near /
  no-tube samples; traces of young tubes (< 15 px) and their near samples are drawn ``--young-w`` times as often.
A fixed schedule (AdamW, one cycle), no early stopping: nothing of a held-out movie is looked at.
"""
from __future__ import annotations

import argparse
import json
import time

import cv2
import numpy as np

from prototypes.tip_detector.common import unet
from prototypes.tip_detector.common3 import CHANNELS3, Q

from .build import COLS, EXT, KINDS
from .common import OUT, SEARCH, YOUNG

S = 2 * EXT
JITTER = 4.0
P_KIND = (0.3, 0.4, 0.3)   # trace, near, without a tube (pre-onset and no-tube)
C = {c: i for i, c in enumerate(COLS)}


class Data:
    def __init__(self, movies, channels, rng, T=80, sigma=1.5, young_w=2.0):
        self.rng, self.T, self.sigma = rng, T, sigma
        self.ci = [CHANNELS3.index(c) for c in channels]
        self.sets = []
        for m in movies:
            x = np.load(OUT / f"samples_{m}.npy", mmap_mode="r")
            z = np.load(OUT / f"samples_{m}.npz")
            info, kind = z["info"], z["info"][:, C["kind"]].astype(int)
            groups = []
            for sel in (kind == 0, kind == 1, kind >= 2):
                idx = np.nonzero(sel)[0]
                w = np.where((info[idx, C["L"]] < YOUNG) & (kind[idx] < 2), young_w, 1.0)
                groups.append((idx, w / max(w.sum(), 1e-9)))
            self.sets.append({"x": x, "info": info, "body": z["body"], "groups": groups})
            print(f"{m}: {len(kind)} samples ({ {k: int((kind == i).sum()) for i, k in enumerate(KINDS)} }), young "
                  f"traces {int(((kind == 0) & (info[:, C['L']] < YOUNG)).sum())}", flush=True)
        self.jj, self.ii = np.meshgrid(np.arange(T, dtype=np.float32), np.arange(T, dtype=np.float32))

    def sample(self):
        rng = self.rng
        d = self.sets[rng.integers(len(self.sets))]
        k = int(rng.choice(3, p=P_KIND))
        while not len(d["groups"][k][0]):
            k = (k + 1) % 3
        idx, w = d["groups"][k]
        i = int(idx[rng.choice(len(idx), p=w)])
        x = d["x"][i, self.ci].astype(np.float32) / Q
        body = np.unpackbits(d["body"][i], axis=-1)[:, :S]
        return self.augment(x, d["info"][i], body)

    def augment(self, x, info, body):
        rng, T = self.rng, self.T
        g = np.array([info[C["gx"]], info[C["gy"]]], float)
        e = np.array([info[C["ex"]], info[C["ey"]]], float)
        kind, r = int(info[C["kind"]]), float(info[C["r"]])
        th = rng.uniform(0, 2 * np.pi)
        c, s = np.cos(th), np.sin(th)
        Rm = np.array([[c, -s], [s, c]])
        if rng.random() < 0.5:
            Rm = Rm @ np.diag([-1.0, 1.0])
        gq = (T - 1) / 2 + rng.uniform(-JITTER, JITTER, 2)   # where the grain's centre lands
        M = np.zeros((2, 3))
        M[:, :2] = Rm
        M[:, 2] = gq - Rm @ g
        xw = np.stack([cv2.warpAffine(np.ascontiguousarray(ch), M, (T, T), flags=cv2.INTER_LINEAR,
                                      borderMode=cv2.BORDER_REFLECT) for ch in x])
        bow = cv2.warpAffine(body, M, (T, T), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        jj, ii = self.jj, self.ii
        scored = np.hypot(jj - gq[0], ii - gq[1]) <= r + SEARCH
        hm = np.zeros((T, T), np.float32)
        pos = np.zeros((T, T), np.float32)
        if np.isfinite(e[0]):
            q = Rm @ e + M[:, 2]
            d2 = (jj - q[0]) ** 2 + (ii - q[1]) ** 2
            hm = np.exp(-d2 / (2 * self.sigma ** 2)).astype(np.float32)
            scored |= d2 <= 36.0
            qi, qj = int(round(q[1])), int(round(q[0]))
            if 0 <= qi < T and 0 <= qj < T:
                pos[qi, qj] = 1.0
                hm[qi, qj] = 1.0
        wb = scored if kind != 1 else np.zeros_like(scored)   # the body is known on traces and on grains without a tube
        for k in range(len(xw)):
            xw[k] = xw[k] * np.exp(rng.uniform(np.log(0.6), np.log(1.6))) + rng.uniform(-0.1, 0.1)
            if rng.random() < 0.5:
                xw[k] += rng.normal(0, rng.uniform(0, 0.15), (T, T)).astype(np.float32)
        if rng.random() < 0.3:
            sg = rng.uniform(0.3, 1.0)
            for k in range(len(xw)):
                xw[k] = cv2.GaussianBlur(xw[k], (0, 0), sg)
        return xw, hm, pos, scored.astype(np.float32), bow.astype(np.float32), wb.astype(np.float32)

    def batch(self, n):
        cols = zip(*(self.sample() for _ in range(n)))
        f = lambda v: np.ascontiguousarray(np.stack(v), np.float32)
        x, *rest = cols
        return (f(x), *(f(v)[:, None] for v in rest))


def main(argv=None):
    import torch
    import torch.nn.functional as F
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--channels", default="A,D6,D12,D24,C")
    ap.add_argument("--widths", default="16,32,64,128")
    ap.add_argument("--iters", type=int, default=2500)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--crop", type=int, default=80)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--sigma", type=float, default=1.5)
    ap.add_argument("--body-w", type=float, default=1.0)
    ap.add_argument("--young-w", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None, help="mps where there is one, else cpu")
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args(argv)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    chans = [c.strip() for c in args.channels.split(",")]
    widths = tuple(int(w) for w in args.widths.split(","))
    data = Data(args.train, chans, rng, T=args.crop, sigma=args.sigma, young_w=args.young_w)
    dev = args.device or ("mps" if torch.backends.mps.is_available() else "cpu")
    net = unet(len(chans), 2, widths)
    with torch.no_grad():
        net.head.bias[0] = -2.19
    net = net.to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.iters, pct_start=0.05)
    t0, run = time.time(), np.zeros(3)
    for it in range(1, args.iters + 1):
        x, hm, pos, w, body, wb = (torch.from_numpy(v).to(dev) for v in data.batch(args.batch))
        out = net(x)
        lt, lb = out[:, :1], out[:, 1:2]
        logp, log1p = F.logsigmoid(lt), F.logsigmoid(-lt)
        p = torch.sigmoid(lt)
        l_pos = -((1 - p) ** 2 * logp * pos).sum()
        l_neg = -(((1 - hm) ** 4) * p ** 2 * log1p * (1 - pos) * w).sum()
        l_pt = (l_pos + l_neg) / pos.sum().clamp(min=1.0)
        bce = F.binary_cross_entropy_with_logits(lb, body, pos_weight=torch.tensor(3.0, device=dev), reduction="none")
        l_body = (bce * wb).sum() / wb.sum().clamp(min=1.0)
        loss = l_pt + args.body_w * l_body
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        run += [loss.item(), l_pt.item(), l_body.item()]
        if it % 250 == 0:
            print(f"it {it}: loss {run[0] / 250:.3f} exit {run[1] / 250:.3f} body {run[2] / 250:.3f} "
                  f"({time.time() - t0:.0f} s)", flush=True)
            run[:] = 0
    path = OUT / f"{args.name}.pt"
    torch.save({"state": {k: v.cpu() for k, v in net.state_dict().items()}, "channels": chans, "version": 3,
                "out_ch": 2, "widths": widths, "train": args.train, "args": vars(args), "kind": "exit_point"}, path)
    (OUT / f"{args.name}.json").write_text(json.dumps({"args": vars(args), "seconds": time.time() - t0}))
    print(f"saved {path} ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
