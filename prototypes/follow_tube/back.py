"""The follower run backward: a tube's early life read again from where the tube is known to be later.

The reader misses onsets (44 of 100 within two bins, held out) and young lengths (72 of 109 traces under 15 px), and
55 of the 56 missed onsets and 36 of the 37 missed young lengths are on grains whose tube it does read later. So the
place of the young tube is known - it is the first px of the later reading - and only "is it there yet, and how
long" is left. A network of the follower's kind, told the tube's LATER body (a line, and a spot at its exit), marks
on a crop round the exit: the tube's tip now, the exit, and the body now; nothing when the tube is not there yet.

Unlike the grain-aware onset classifier of 4 Oct (prototypes/onset_net: negative; it was told the grain, fired on
neighbours' tubes and the grain's own rim, and gave one number a bin), this one is told the tube and answers with a
place, so it is trained on every young trace (and the tips placed between young traces, prototypes/dense_labels) and
on the bins before each onset.

    python -m prototypes.follow_tube.back build ld m2 m1 wt
    python -m prototypes.follow_tube.back train --train ld m2 m1 --name back_ldm2m1
    python -m prototypes.follow_tube.back read wt --net back_ldm2m1 [--base v12]

``read``: every scored grain of the held-out reading ``--base`` whose tube reaches 25 px is read again at every bin
before that, the result scored as the bench scores (onsets, lengths, length and tip), paired against the base.
Files: runs/research/follow_tube/back_items_<movie>.npz, back_*.pt, bench/<movie>_<base>+<net>."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
from prototypes.four_movies.bench import MOVIES, OUT as BENCH, scored, summary  # noqa: E402
from prototypes.tip_detector.common import unet  # noqa: E402
from sparsetrack import stack, tiptraj  # noqa: E402
from sparsetrack.exitpoint import Inputs  # noqa: E402
from sparsetrack.render import Renderer  # noqa: E402

OUT = REPO / "runs/research/follow_tube"
TD = REPO / "runs/research/tip_detector"
DET = {"ld": TD / "det3/tip3_m2m1/ld", "m2": TD / "det3/tip3_ldm1/m2", "m1": TD / "det3/tip3_ldm2/m1",
       "wt": REPO / "runs/sparsetrack/heldout_WT-HZ-10-7-26/det_tips_v3_all"}   # detectors that never saw the movie
H0, HN = 64, 56          # stored crops 128 px round the exit; the network sees 112 (the rest: room to shift)
Q = 24.0                 # stored as int8, inputs x 24 (they are clipped to +/- 127 / 24)
MAXL = 45.0              # tubes up to this long are positives (the tip stays inside the crop)
NC, NL = 32, 72          # points kept of the tube now, and of the later body (2 px apart)
START_PX, PRIOR_PX = 25.0, 40.0
PRE = (0, 1, 2, 3, 4, 6, 8, 11, 15, 20, 28, 38, 50)   # bins before the last bin without a tube that are negatives


def pad(line: np.ndarray, n: int) -> np.ndarray:
    r = tiptraj._resample(np.asarray(line, float), 2.0)[0][:n]
    p = np.full((n, 2), np.nan, np.float32)
    p[: len(r)] = r
    return p


def unpad(p: np.ndarray) -> np.ndarray:
    return np.asarray(p[np.isfinite(p[:, 0])], float)


def arc(line: np.ndarray) -> np.ndarray:
    return np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(line, axis=0).T))])


# ---------------------------------------------------------------- items
def build(name: str, log=print) -> None:
    from prototypes.dense_labels.build_dense import moved, place
    from prototypes.tip_detector.build3 import cut_path
    from prototypes.tip_detector.common3 import Movie3
    mv = Movie3(name)
    bins, meta = stack.load(REPO / MOVIES[name][0])
    R = Renderer(bins, meta)
    rs, nb = int(meta.get("ref_start", 0)), int(meta["n_bins"])
    inp = Inputs(R, rs, nb)
    D = place(mv, tiptraj.DetMaps(DET[name])) if Path(DET[name]).exists() else {}
    items = []    # (gid, bin, the tube now (reference) or None, the later body (reference), kind)
    for gid, lab in sorted(mv.labels.items()):
        on = lab.get("onset") or {}
        if on.get("verdict") not in ("emerged_within", "emerged_at_start"):
            continue
        tr = [(b, t) for b, t in mv.traces(gid, ("full",)) if len(t.get("path_xy_ref") or []) >= 2]
        if not tr:
            continue
        for k, (b, t) in enumerate(tr):                       # the traces of young tubes
            L = float(t["length_px"])
            if 2.0 <= L <= MAXL:
                later = moved(mv, gid, tr[k + 1][1], tr[k + 1][0], b) if k + 1 < len(tr) else None
                items.append((gid, b, np.asarray(t["path_xy_ref"], float), later, 0))
        for (g, b), e in D.items():                           # the tips placed between two traces
            if g != gid or e["kind"] not in ("peak", "bracketed") or not 2.0 <= e["len"] <= MAXL or b % 2:
                continue
            t2 = (lab.get("traces") or {})[str(e["b2"])]
            q = moved(mv, gid, t2, e["b2"], b)
            k = float(np.hypot(*np.diff(q, axis=0).T).sum()) / max(float(t2["length_px"]), 1e-6)
            items.append((gid, b, cut_path(q, max(1.0, e["len"] * k)), q, 1))
        fv = on.get("first_visible_bin")
        if on.get("verdict") == "emerged_within" and fv is not None and tr[0][0] > int(fv) and 2.0 <= float(tr[0][1]["length_px"]) <= MAXL:
            # from the onset to the first trace nobody placed the tip: about 2 px at the onset, growing evenly to the
            # first trace's length, along that trace (kind 3; its target is wider)
            b1, t1 = tr[0]
            L1 = float(t1["length_px"])
            for b in range(int(fv), b1):
                Lb = min(2.0, L1) + (L1 - min(2.0, L1)) * (b - int(fv)) / (b1 - int(fv))
                q = moved(mv, gid, t1, b1, b)
                k = float(np.hypot(*np.diff(q, axis=0).T).sum()) / max(L1, 1e-6)
                items.append((gid, b, cut_path(q, max(1.0, Lb * k)), q, 3))
        if on.get("verdict") == "emerged_within" and on.get("last_absent_bin") is not None:   # before the onset
            la = int(on["last_absent_bin"])
            ref_b, ref_t = next(((b, t) for b, t in tr if float(t["length_px"]) >= 15.0), tr[-1])
            for d in PRE:
                b = la - d
                if b >= rs + 1:
                    items.append((gid, b, None, moved(mv, gid, ref_t, ref_b, b), 2))
    gids = sorted({it[0] for it in items})
    X = np.zeros((len(items), 5, 2 * H0, 2 * H0), np.int8)
    cur = np.full((len(items), NC, 2), np.nan, np.float32)
    lat = np.full((len(items), NL, 2), np.nan, np.float32)
    info = np.zeros((len(items), 4), np.int32)
    t0 = time.time()
    for n, (gid, b, line, later, kind) in enumerate(items):
        ex = line[0] if line is not None else later[0]
        cx, cy = float(round(ex[0])), float(round(ex[1]))
        inp.forget()
        X[n] = np.round(inp.at(b, cx, cy, H0, tiptraj.DET_CHANNELS3) * Q).astype(np.int8)
        o = np.array([cx - H0 + 0.5, cy - H0 + 0.5])
        if line is not None:
            cur[n] = pad(line - o, NC)
        lat[n] = pad((later if later is not None else line) - o, NL)
        info[n] = (gids.index(gid), b, kind, int(later is not None))
    np.savez_compressed(OUT / f"back_items_{name}.npz", X=X, cur=cur, lat=lat, info=info, gids=np.array(gids))
    k = info[:, 2]
    log(f"{name}: {len(items)} items of {len(gids)} grains: {int((k == 0).sum())} young traces, {int((k == 1).sum())} tips "
        f"between traces, {int((k == 3).sum())} bins from an onset to the first trace, {int((k == 2).sum())} bins before an onset "
        f"({time.time() - t0:.0f} s)", flush=True)


# ---------------------------------------------------------------- the later body, as two channels; the targets
def prior_channels(later: np.ndarray, size: int) -> np.ndarray:
    """(2, size, size): the later body as a soft line, and a spot (sigma 3 px) at its start, the exit."""
    body = np.zeros((size, size), np.float32)
    if len(later) >= 2:
        cv2.polylines(body, [np.round(later * 8).astype(np.int32)], False, 1.0, thickness=3, lineType=cv2.LINE_AA, shift=3)
    body = cv2.GaussianBlur(body, (0, 0), 1.0)
    jj, ii = np.meshgrid(np.arange(size, dtype=np.float32), np.arange(size, dtype=np.float32))
    spot = np.exp(-((jj - later[0][0]) ** 2 + (ii - later[0][1]) ** 2) / 18.0).astype(np.float32)
    return np.stack([np.minimum(body * 1.5, 1.0), spot])


def spot(p, size: int, sigma: float) -> np.ndarray:
    jj, ii = np.meshgrid(np.arange(size, dtype=np.float32), np.arange(size, dtype=np.float32))
    return np.exp(-((jj - p[0]) ** 2 + (ii - p[1]) ** 2) / (2 * sigma ** 2)).astype(np.float32)


def sway(line: np.ndarray, rng, amp: float, shift: float) -> np.ndarray:
    """The line moved sideways by a slow wave (its start least) and as a whole by a little: a later trace is not
    where the tube is now, and a reading's exit is a few px off an annotator's."""
    if len(line) < 3:
        return line + rng.normal(0, shift, 2)
    s = arc(line)
    d = np.gradient(line, axis=0)
    nrm = np.stack([-d[:, 1], d[:, 0]], 1) / np.maximum(np.hypot(*d.T), 1e-6)[:, None]
    wave = rng.uniform(-amp, amp) * np.sin(s / rng.uniform(25, 70) + rng.uniform(0, 6.28)) * np.clip(s / 15.0, 0, 1)
    return line + nrm * wave[:, None] + rng.normal(0, shift, 2)


def extended(line: np.ndarray, rng, more: float) -> np.ndarray:
    """The line carried on ``more`` px along its end, bending a little: a later body for a tube with no later trace."""
    if len(line) < 2 or more <= 0:
        return line
    d = line[-1] - line[max(len(line) - 4, 0)]
    a = np.arctan2(d[1], d[0])
    n = int(more / 2)
    da = rng.normal(0, 0.03) + np.cumsum(rng.normal(0, 0.01, n))
    ang = a + np.cumsum(da)
    return np.vstack([line, line[-1] + np.cumsum(2.0 * np.stack([np.cos(ang), np.sin(ang)], 1), axis=0)]) if n else line


class Data:
    def __init__(self, movies, rng):
        self.rng = rng
        self.X, self.cur, self.lat, self.info, self.grain = [], [], [], [], []
        for k, m in enumerate(movies):
            z = np.load(OUT / f"back_items_{m}.npz")
            self.X.append(z["X"]); self.cur.append(z["cur"]); self.lat.append(z["lat"]); self.info.append(z["info"])  # noqa: E702
            self.grain.append(z["info"][:, 0] + 1000 * k)
        self.X, self.cur, self.lat, self.info, self.grain = (np.concatenate(v) for v in
                                                              (self.X, self.cur, self.lat, self.info, self.grain))
        kind = self.info[:, 2]
        # half the draws are bins before an onset, the rest tubes (a trace 3 x a tip placed between traces, a bin
        # between the onset and the first trace 2 x)
        w = np.where(kind == 2, 1.0, np.where(kind == 0, 3.0, np.where(kind == 3, 2.0, 1.0))).astype(float)
        for sel in (kind == 2, kind != 2):
            w[sel] *= 0.5 / w[sel].sum()
        self.p = w / w.sum()

    def one(self):
        rng = self.rng
        n = int(rng.choice(len(self.p), p=self.p))
        kind, has_later = int(self.info[n, 2]), bool(self.info[n, 3])
        cur = unpad(self.cur[n]) if kind != 2 else None
        lat = unpad(self.lat[n])
        if cur is not None:
            L = arc(cur)[-1]
            if not has_later or rng.random() < 0.25:              # no later trace (or as if): the tube itself, carried on
                lat = extended(cur, rng, rng.uniform(0, 70) if rng.random() > 0.15 else 0.0)
            else:                                                  # the later trace, cut somewhere beyond the tip now
                s = arc(lat)
                keep = rng.uniform(min(max(L + 4.0, 15.0), s[-1]), s[-1])
                lat = lat[: max(int(np.searchsorted(s, keep)) + 1, 2)]
        else:
            s = arc(lat)
            keep = rng.uniform(min(15.0, s[-1]), s[-1])
            lat = lat[: max(int(np.searchsorted(s, keep)) + 1, 2)]
        lat = sway(lat, rng, 3.0, 1.5)
        o = (H0 - HN) + rng.integers(-6, 7, 2)                      # the crop's corner inside the stored one
        x = self.X[n][:, o[1]:o[1] + 2 * HN, o[0]:o[0] + 2 * HN].astype(np.float32) / Q
        if rng.random() < 0.3:
            x = x * rng.uniform(0.7, 1.3)
        if rng.random() < 0.25:
            sg = rng.uniform(0.6, 1.8)
            x = np.stack([cv2.GaussianBlur(c, (0, 0), sg) for c in x])
        S = 2 * HN
        pri = prior_channels(lat - o, S)
        tip = np.zeros((S, S), np.float32); pos = np.zeros((S, S), np.float32)  # noqa: E702
        ext = np.zeros((S, S), np.float32); epos = np.zeros((S, S), np.float32)  # noqa: E702
        body = np.zeros((S, S), np.float32)
        if cur is not None:
            c = cur - o
            tip = spot(c[-1], S, 3.0 if kind == 3 else 2.0)
            ext = spot(c[0], S, 2.0)
            for q, m_ in ((c[-1], pos), (c[0], epos)):
                j, i = int(round(q[0])), int(round(q[1]))
                if 0 <= i < S and 0 <= j < S:
                    m_[i, j] = 1.0
            cv2.polylines(body, [np.round(c * 8).astype(np.int32)], False, 1.0, thickness=5, lineType=cv2.LINE_AA, shift=3)
        arr = np.concatenate([x, pri, tip[None], pos[None], ext[None], epos[None], body[None]])
        k = int(rng.integers(0, 4))
        arr = np.rot90(arr, k, axes=(1, 2))
        if rng.random() < 0.5:
            arr = arr[:, :, ::-1]
        arr = np.ascontiguousarray(arr)
        return arr[:7], arr[7:]

    def batch(self, n: int):
        xs, ys = zip(*(self.one() for _ in range(n)))
        return np.stack(xs).astype(np.float32), np.stack(ys).astype(np.float32)


def train(args) -> None:
    import torch
    import torch.nn.functional as F
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    data = Data(args.train, np.random.default_rng(args.seed))
    widths = tuple(int(w) for w in args.widths.split(","))
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    net = unet(7, 3, widths)
    with torch.no_grad():
        net.head.bias[0] = -2.19
        net.head.bias[1] = -2.19
    net = net.to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.iters, pct_start=0.05)
    t0, run_ = time.time(), np.zeros(3)

    def focal(logit, hm, pos):
        p = torch.sigmoid(logit)
        l_pos = -((1 - p) ** 2 * F.logsigmoid(logit) * pos).sum()
        l_neg = -(((1 - hm) ** 4) * p ** 2 * F.logsigmoid(-logit) * (1 - pos)).sum()
        return (l_pos + l_neg) / pos.sum().clamp(min=1.0)

    for it in range(1, args.iters + 1):
        x, y = (torch.from_numpy(v).to(dev) for v in data.batch(args.batch))
        out = net(x)
        l_tip = focal(out[:, 0], y[:, 0], y[:, 1])
        l_exit = focal(out[:, 1], y[:, 2], y[:, 3])
        l_body = F.binary_cross_entropy_with_logits(out[:, 2], (y[:, 4] > 0.5).float(), pos_weight=torch.tensor(3.0, device=dev))
        loss = l_tip + 0.5 * l_exit + l_body
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        run_ += [l_tip.item(), l_exit.item(), l_body.item()]
        if it % 250 == 0:
            print(f"it {it}: tip {run_[0] / 250:.3f} exit {run_[1] / 250:.3f} body {run_[2] / 250:.3f} ({time.time() - t0:.0f} s)", flush=True)
            run_[:] = 0
    torch.save({"state": {k: v.cpu() for k, v in net.state_dict().items()}, "widths": widths, "train": args.train,
                "args": vars(args)}, OUT / f"{args.name}.pt")
    print(f"saved {OUT / (args.name + '.pt')} ({time.time() - t0:.0f} s)", flush=True)


def load(name: str):
    import torch
    ck = torch.load(str(OUT / f"{name}.pt"), map_location="cpu", weights_only=False)
    net = unet(7, 3, ck["widths"])
    net.load_state_dict(ck["state"])
    return net.eval().to("mps" if torch.backends.mps.is_available() else "cpu")


def answer(net, x: np.ndarray, later: np.ndarray) -> np.ndarray:
    """(3, n, n): the tip now, the exit, the body now, for image channels ``x`` and the later body (crop coordinates)."""
    import torch
    inp = np.concatenate([x, prior_channels(later, x.shape[-1])]).astype(np.float32)
    with torch.no_grad():
        return torch.sigmoid(net(torch.from_numpy(inp)[None].to(next(net.parameters()).device)))[0].cpu().numpy()


# ---------------------------------------------------------------- a reading's early life read again
def near_line(size: int, line: np.ndarray, px: float) -> np.ndarray:
    m = np.zeros((size, size), np.uint8)
    cv2.polylines(m, [np.round(line).astype(np.int32)], False, 1, thickness=1)
    return cv2.distanceTransform(1 - m, cv2.DIST_L2, 3) <= px


def young(net, inp: Inputs, g: dict, pred: dict, rs: int, nb: int, thr: float, lane: float = 8.0):
    """(t25, lengths, tips (grain frame), strengths) at the series' bins before the reading is 25 px long, or None."""
    from sparsetrack.report import turned_path
    from sparsetrack.routes import cut
    px = np.asarray((g.get("length") or {}).get("px") or [], float)
    big = np.flatnonzero(px >= START_PX)
    if not str(g.get("status", "")).startswith("emerged") or not len(big) or len(g.get("path") or []) < 2:
        return None
    t25 = int(big[0])
    far = np.flatnonzero(px >= PRIOR_PX)
    tp = int(far[0]) if len(far) else len(px) - 1
    later = cut(turned_path(g, tp, pred), min(float(px[tp]), 90.0))          # the tube later, in the grain's frame
    if len(later) < 2:
        return None
    drift = tiptraj.drift_per_bin(g, rs, nb + 1)
    S = 2 * HN
    L, tips, vs = np.zeros(t25), np.full((t25, 2), np.nan), np.zeros(t25)
    for t in range(t25):
        b = rs + t
        e = later[0] + drift[b]
        cx, cy = float(round(e[0])), float(round(e[1]))
        o = np.array([cx - HN + 0.5, cy - HN + 0.5])
        inp.forget()
        q = later + drift[b] - o
        y = answer(net, inp.at(b, cx, cy, HN, tiptraj.DET_CHANNELS3), q)
        hm = np.where(near_line(S, q, lane), y[0], 0.0)
        i, j = np.unravel_index(int(np.argmax(hm)), hm.shape)
        vs[t] = hm[i, j]
        if vs[t] < thr:
            continue
        ex = np.where(np.hypot(*(np.mgrid[0:S, 0:S] - np.array([q[0][1], q[0][0]])[:, None, None])) <= 10.0, y[1], 0.0)
        ei, ej = np.unravel_index(int(np.argmax(ex)), ex.shape)
        e_xy = np.array([ej, ei], float) if ex[ei, ej] >= 0.3 else q[0]      # the exit the network sees, else the reading's
        L[t] = float(np.hypot(j - e_xy[0], i - e_xy[1]))
        tips[t] = np.array([j, i], float) + o - drift[b]
    return t25, L, tips, vs


def read(movie: str, name: str, base: str, thr: float, onset_px: float, log=print) -> None:
    from compare_predictions import paired, per_grain
    from sparsetrack.evaluate import load as load_labels, score
    net = load(name)
    bins, meta = stack.load(REPO / MOVIES[movie][0])
    rs, nb, fpb = int(meta.get("ref_start", 0)), int(meta["n_bins"]), int(meta["frames_per_bin"])
    inp = Inputs(Renderer(bins, meta), rs, nb)
    pred = json.loads((BENCH / f"{movie}_{base}" / "predictions.json").read_text())
    lab = json.loads((REPO / MOVIES[movie][1]).read_text())
    ids = set(scored(lab))
    new, t0, n = [], time.time(), 0
    for g in pred["grains"]:
        r = young(net, inp, g, pred, rs, nb, thr) if g["id"] in ids else None
        if r is None:
            new.append(g)
            continue
        t25, L, tips, vs = r
        px = np.asarray(g["length"]["px"], float)
        Ly = np.minimum(tiptraj._isotonic(L), px[t25])
        on = np.flatnonzero(Ly >= onset_px)
        t_on = int(on[0]) if len(on) else t25
        Ly[:t_on] = 0.0
        frames = g["length"]["frames"]
        h = dict(g)
        h["length"] = {"frames": frames, "px": [round(float(v), 2) for v in np.r_[Ly, px[t25:]]]}
        tip = [list(q) for q in g["tip"]["xy"]]
        for t in range(t_on, t25):
            if np.isfinite(tips[t][0]):
                tip[t] = [round(float(tips[t][0]), 2), round(float(tips[t][1]), 2)]
        h["tip"] = {"frames": g["tip"]["frames"], "xy": tip}
        h["status"] = "emerged_at_start" if t_on == 0 else "emerged_within"
        h["onset_frame"] = frames[t_on]
        h["onset_interval"] = None if t_on == 0 else [frames[t_on - 1], frames[t_on]]
        h["young"] = {"strength": [round(float(v), 3) for v in vs], "raw": [round(float(v), 2) for v in L]}
        new.append(h)
        n += 1
    out = BENCH / f"{movie}_{base}+{name}"
    out.mkdir(parents=True, exist_ok=True)
    npred = {**pred, "grains": new}
    (out / "predictions.json").write_text(json.dumps(npred))
    labels = load_labels(str(REPO / MOVIES[movie][1]))
    rep, b_rep = score(labels, npred), score(labels, pred)
    log(f"{movie} {base}+{name} (thr {thr}, onset at {onset_px} px; {n} grains read again, {time.time() - t0:.0f} s): {summary(rep)} | "
        f"{base}: {summary(b_rep)} | paired: " + "; ".join(paired(per_grain(b_rep), per_grain(rep))), flush=True)
    for nm, lo, hi in (("under 15 px", 0, 15), ("15 to 30 px", 15, 30)):
        c = np.zeros(3, int)
        for ra, rb in zip(b_rep["rows"], rep["rows"]):
            for a, b_ in zip(ra.get("full", []), rb.get("full", [])):
                if lo <= a["human"] < hi:
                    tol = max(2, 0.1 * a["human"])
                    c += [1, abs(a["error"]) <= tol, abs(b_["error"]) <= tol]
        log(f"   traces {nm}: {c[0]} | {base} {c[1]} | read again {c[2]}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("build", "train", "read"))
    ap.add_argument("movies", nargs="*")
    ap.add_argument("--train", nargs="*", default=[])
    ap.add_argument("--name", default="back")
    ap.add_argument("--net", default="back")
    ap.add_argument("--base", default="v12")
    ap.add_argument("--widths", default="16,32,64,128")
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--thr", type=float, default=0.3)
    ap.add_argument("--onset-px", type=float, default=2.0)
    a = ap.parse_args()
    if a.cmd == "build":
        for m in a.movies:
            build(m)
    elif a.cmd == "train":
        train(a)
    else:
        for m in a.movies:
            read(m, a.net, a.base, a.thr, a.onset_px)
