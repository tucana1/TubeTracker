"""The median over readings of one movie (fresh.py with JITTER): lengths bin by bin, the onset, scored as one reading.

    python -m prototypes.four_movies.median MOVIE NAME [NAME ...]"""
import json
import sys

import numpy as np

from sparsetrack.evaluate import load, score

from .bench import MOVIES, OUT, REPO


def merged(preds: list[dict]) -> dict:
    by = [{g["id"]: g for g in P["grains"]} for P in preds]
    out = []
    for gid, g in by[0].items():
        all_ = [b[gid] for b in by if gid in b]
        L = np.median([q["length"]["px"] for q in all_], axis=0)
        # the reading nearest the median gives everything else (tips, status, route)
        k = min(range(len(all_)), key=lambda i: float(np.abs(np.array(all_[i]["length"]["px"]) - L).mean()))
        on = sorted(q["onset_frame"] if q.get("onset_frame") is not None else 10 ** 9 for q in all_)[len(all_) // 2]
        near = min(all_, key=lambda q: abs((q.get("onset_frame") if q.get("onset_frame") is not None else 10 ** 9) - on))
        out.append({**all_[k], "status": near["status"], "onset_frame": near["onset_frame"], "onset_interval": near["onset_interval"],
                    "length": {"frames": g["length"]["frames"], "px": L.tolist()}})
    return {**preds[0], "grains": out}


if __name__ == "__main__":
    m, names = sys.argv[1], sys.argv[2:]
    lab = load(str(REPO / MOVIES[m][1]))
    P = [json.loads((OUT / f"{m}_{n}" / "predictions.json").read_text()) for n in names]

    def line(nm, p):
        r = score(lab, p)
        e = [abs(x["error"]) for q in r["rows"] for x in q.get("full", [])]
        print(f"{m} {nm:>28}: lengths {r['length_full']['within_tolerance']}/{r['length_full']['n']}, length and tip {r['tips']['length_and_tip']}, "
              f"onsets {r['onset']['hits']}/{r['onset']['n_timed']}, mean error {np.mean(e):.1f} px")
    for n, p in zip(names, P):
        line(n, p)
    line(f"median of {len(P)}", merged(P))
    if len(P) > 3:
        for i in range(len(P)):
            line(f"median without {names[i]}", merged([p for j, p in enumerate(P) if j != i]))
