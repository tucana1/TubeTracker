import json, sys, numpy as np
from sparsetrack import exitpoint, tiptraj
from prototypes.exit_point.common import OUT, REPO, CacheInputs, fold_name, load_net
from prototypes.exit_point.infer import exit_track
from prototypes.four_movies.bench import MOVIES
movie, base = sys.argv[1], sys.argv[2]
cache, labels, _ = MOVIES[movie]
lab = json.loads((REPO / labels).read_text())
predd = json.loads((REPO / f"runs/research/four_movies/bench/{movie}_{base}/predictions.json").read_text())
pred = {g["id"]: g for g in predd["grains"]}
meta = json.loads((REPO / cache / "meta.json").read_text())
rs, nb, fpb = int(meta.get("ref_start", 0)), int(meta["n_bins"]), int(meta["frames_per_bin"])
net = load_net(OUT / f"{fold_name(movie)}.pt"); src = CacheInputs(REPO / cache)
rows = []
for gid, gl in lab["grains"].items():
    if gl.get("excluded") or not gl.get("isolated", True) or gid not in pred:
        continue
    res = pred[gid]
    for b, t in (lab["labels"][gid].get("traces") or {}).items():
        if t["state"] != "full" or t.get("contact") or t["length_px"] >= 15:
            continue
        b = int(b); h = t["length_px"]; H = np.asarray(t["path_xy_ref"], float)
        frames = np.asarray(res["length"]["frames"]); L = np.asarray(res["length"]["px"], float)
        i = int(np.argmin(np.abs(frames - (t.get("source_frame") or b * fpb + fpb // 2))))
        tips = (res.get("tip") or {}).get("xy")
        drift = tiptraj.drift_per_bin(res, rs, nb)
        row = dict(gid=gid, b=b, h=h, L=float(L[i]), reader=[f for f in res.get("flags", []) if f.startswith("reader")])
        if tips is not None and tips[i] is not None and L[i] > 0:
            tr = exit_track(src, (res["x"], res["y"], res["r"]), drift, range(max(b - 12, rs + 1), min(b + 12, nb - 2) + 1), 12, net)
            n = tr["bins"].index(b)
            tip = np.asarray(tips[i], float)
            ex = np.asarray([res["x"], res["y"]]) + tr["exit"][n]
            row.update(d=float(np.hypot(*(tip - ex))), conf=float(tr["confidence"][n]),
                       tip_err=float(np.hypot(*(tip + drift[b] - H[-1]))), exit_err=float(np.hypot(*(ex + drift[b] - H[0]))),
                       oracle=float(np.hypot(*(tip + drift[b] - H[0]))))
        rows.append(row)
ok = lambda v, h: abs(v - h) <= max(2.0, 0.1 * h)
for r in rows:
    if "d" in r:
        print(f"{r['gid']} b{r['b']:>3} you {r['h']:5.1f} | own {r['L']:5.1f} {'ok ' if ok(r['L'], r['h']) else '   '}| exit->tip {r['d']:5.1f} (+0.35 {'ok ' if ok(r['d'] + .35, r['h']) else '   '}) conf {r['conf']:.2f} | "
              f"tip err {r['tip_err']:4.1f} exit err {r['exit_err']:4.1f} | annotator's exit->tip {r['oracle']:5.1f} {'ok' if ok(r['oracle'] + .35, r['h']) else ''} {r['reader']}")
    else:
        print(f"{r['gid']} b{r['b']:>3} you {r['h']:5.1f} | own {r['L']:5.1f} (no tube read) {r['reader']}")
have = [r for r in rows if "d" in r]
print(f"{movie} {base}: young scored {len(rows)}, with a tip {len(have)}: own {sum(ok(r['L'], r['h']) for r in have)}, learned exit {sum(ok(r['d'] + .35, r['h']) for r in have)}, "
      f"learned exit where conf >= 0.15 else own {sum(ok(r['d'] + .35 if r['conf'] >= .15 else r['L'], r['h']) for r in have)}, annotator's exit {sum(ok(r['oracle'] + .35, r['h']) for r in have)}")
