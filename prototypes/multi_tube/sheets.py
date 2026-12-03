"""Contact sheets for the multi-tube detector: one grain's registered image crops over time with the detected tubes.

    nice -n 10 .venv/bin/python -m prototypes.multi_tube.sheets --movie ld --grains g018,g010
    nice -n 10 .venv/bin/python -m prototypes.multi_tube.sheets --movie wt --flagged          # every flagged grain
    nice -n 10 .venv/bin/python -m prototypes.multi_tube.sheets --movie m2 --flagged --compact --out DIR
    nice -n 10 .venv/bin/python -m prototypes.multi_tube.sheets --cache DIR --prob DIR --grains g007 --out DIR
    nice -n 10 .venv/bin/python -m prototypes.multi_tube.sheets --cache runs/sparsetrack/<movie>/cache --flagged --compact
                                                         # any analysed movie, after run_real --cache (its own maps)

A sheet (PNG) for one grain, in the grain's own frame (census place + followed drift):
- rows 1 and 3: ten times as the movie shows them (bin number top left; "+k" = bins after the second tube's start);
- rows 2 and 4: the same crops with what the detector read: the census rim (orange), each own tube's route up to its
  length then (tube 1 yellow, 2 magenta, 3 cyan, 4 green), the tubes it kept but does not count (grey), and a tick
  outside the rim where it refused a stub so far: blue = the leading end of older material (a foreign tube arriving),
  red = opposite such an end (a foreign tube coming out from under the grain);
- row 5: the arrival map (red early, blue late; the whole window, the part shown above boxed), who owns what (the
  tubes' colours; white = arrived, not claimed), the tube map at the last time shown, and the reading in words.
Times are chosen round the second own tube's start (else the first uncounted tube's, else the first tube's).
``--compact``: a smaller sheet for going through many grains: five times, two of them again with the reading drawn,
the arrival and owner maps, the reading in words below.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from prototypes.multi_tube.detect import Drifts, Settings, detect_grain, open_cache, open_det  # noqa: E402
from prototypes.multi_tube.run_real import MOVIES, OUT, own_maps, settings  # noqa: E402

COLOURS = [(0, 255, 255), (255, 0, 255), (255, 255, 0), (0, 255, 0)]  # BGR: yellow, magenta, cyan, green
GREY, RIM = (170, 170, 170), (0, 140, 255)
REFUSED = {"through_grain": (0, 0, 255), "older_material": (255, 128, 0)}  # ticks at refused stubs: red, blue
VIEW, ZOOM = 64, 3
FONT = cv2.FONT_HERSHEY_SIMPLEX


def _cut(line: np.ndarray, length: float) -> np.ndarray:
    """A polyline cut at arc length ``length`` from its start."""
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(line, axis=0).T))])
    if length >= s[-1]:
        return line
    k = int(np.searchsorted(s, length))
    f = (length - s[k - 1]) / max(s[k] - s[k - 1], 1e-9)
    return np.vstack([line[:k], line[k - 1] + f * (line[k] - line[k - 1])])


def _event(res: dict) -> int | None:
    """The bin index (from the first bin read) the sheet is about: the second own tube's start, else the first
    start refused as a tube coming out from under the grain, else the first uncounted tube's, else the first tube's."""
    if len(res["tubes"]) >= 2:
        return res["tubes"][1]["emerge_bin"] - res["first_bin"]
    through = [r["bin"] for r in res["rejected"] if r["why"] == "through_grain"]
    if through:
        return int(through[0])
    for tubes in (res["others"][:1], res["tubes"][:1]):
        if tubes:
            return tubes[0]["emerge_bin"] - res["first_bin"]
    return None


def _times(e: int | None, n: int, offsets: tuple) -> list[int]:
    """Bin indices at ``offsets`` from the event (None: the last bin shown), clipped to the movie and made distinct
    by filling with times spread over it."""
    last = max(n - 2, 0)
    k = len(offsets)
    if e is None:
        return [int(v) for v in np.linspace(0, last, k).round()]
    ts = sorted({int(min(max(last if o is None else e + o, 0), last)) for o in offsets})
    extra = [int(v) for v in np.linspace(0, last, k + 4).round() if int(v) not in ts]
    while len(ts) < k and extra:
        ts.append(extra.pop(len(extra) // 2))
    return sorted(ts)[:k]


def _label(img: np.ndarray, text: str, scale: float = 0.5) -> None:
    cv2.putText(img, text, (5, 16), FONT, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, (5, 16), FONT, scale, (255, 255, 255), 1, cv2.LINE_AA)


def _words(res: dict, title: str, grain: dict, note: list[str] | None) -> list[str]:
    words = [f"{title}{grain['id']}  r {float(grain['r']):.1f}  own tubes: {res['n_tubes']}  {' '.join(res['flags'])}"]
    for i, t in enumerate(res["tubes"]):
        words.append(f" tube {i + 1} (k{t['k']}): exit {t['exit_deg']:.0f} deg, start bin {t['emerge_bin']} (onset "
                     f"{t['onset_bin']}), {t['final_px']:.0f} px, conf {t['confidence']:.2f}; {t['grow_bins']} bins to "
                     f"15 px, order {t['order']:.2f}, radial {t['radial_px']:.0f}"
                     + (f", tip support {t['tip_support']}" if t.get("tip_support") is not None else "")
                     + (", at window edge" if t["at_window_edge"] else "")
                     + "".join(f"; BRANCH at {a['at_px']:.0f} px from bin {a['from_bin']} ({a['length_px']:.0f} px"
                               f"{', older material beside' if a['older_beside'] else ''})" for a in t["branches"]))
    for t in res["others"][:5]:
        words.append(f" not counted (k{t['k']}): {t['exit_deg']:.0f} deg, bin {t['emerge_bin']}, {t['final_px']:.0f} "
                     f"px: {', '.join(t['fails'])}")
    kinds: dict[str, int] = {}
    for r in res["rejected"]:
        kinds[r["why"].split(":")[0]] = kinds.get(r["why"].split(":")[0], 0) + 1
    if kinds:
        words.append(" refused starts: " + ", ".join(f"{k} x{v}" for k, v in sorted(kinds.items())))
    return words + list(note or [])


def sheet(renderer, prob, meta, grain: dict, others: list[dict], st: Settings, drift, lost, det=None,
          det_scale: float = 1.0, title: str = "", note: list[str] | None = None, compact: bool = False
          ) -> tuple[np.ndarray, dict]:
    """The sheet image and the grain's reading. ``note``: lines added under the reading (a synthetic grain's truth)."""
    res = detect_grain(renderer, prob, meta, grain, others, st, drift, lost, det, det_scale, keep_maps=True)
    gm, fl = res.pop("_maps"), res.pop("_flood")
    n, rs, c = gm["n"], gm["rs"], gm["centre"]
    gx, gy, gr = float(grain["x"]), float(grain["y"]), float(grain["r"])
    d = gm["drift"]
    off = np.round(d)
    off_abs = np.zeros((int(meta["n_bins"]), 2))
    off_abs[rs:rs + n] = off
    view = 56 if compact else VIEW
    side = 2 * view * ZOOM
    shift = st.half - view  # crop index -> view index
    win = renderer.contrast(("mt", grain["id"]), gx, gy, view, "n", off_abs)
    e = _event(res)
    drawn = [(t, COLOURS[min(i, len(COLOURS) - 1)], 2) for i, t in enumerate(res["tubes"])]
    drawn += [(t, GREY, 1) for t in res["others"]]
    lines = []
    for t, col, w in drawn:
        if t["line_xy"]:
            q = np.asarray(t["line_xy"], float)  # reference (x, y) -> crop index (y, x)
            lines.append((t, np.stack([q[:, 1] - gy + c, q[:, 0] - gx + c], 1), col, w))

    def tile(t: int, mark: bool) -> np.ndarray:
        img = np.nan_to_num(renderer.crop(rs + t, gx, gy, view, off_abs), nan=float(np.mean(win)))
        s = d[t] - off[t]
        if abs(s[0]) >= 0.02 or abs(s[1]) >= 0.02:
            img = cv2.warpAffine(img, np.float32([[1, 0, -s[0]], [0, 1, -s[1]]]), (2 * view, 2 * view),
                                 flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        u8 = cv2.cvtColor(renderer.to_display(img, win, ZOOM), cv2.COLOR_GRAY2BGR)
        if mark:
            cv2.circle(u8, (view * ZOOM, view * ZOOM), int(round(gr * ZOOM)), RIM, 1, cv2.LINE_AA)
            for r in res["rejected"]:  # stubs refused so far: a tick outside the rim where each was
                col = REFUSED.get(r["why"].split(":")[0])
                if col is not None and r["bin"] <= t:
                    a = np.deg2rad(r["deg"])
                    x0, x1 = (int(round((view + rr * np.cos(a)) * ZOOM)) for rr in (gr + 3, gr + 8))
                    y0, y1 = (int(round((view + rr * np.sin(a)) * ZOOM)) for rr in (gr + 3, gr + 8))
                    cv2.line(u8, (x0, y0), (x1, y1), col, 2, cv2.LINE_AA)
            for tube, ln, col, w in lines:
                L = float(tube["length_px"][t]) if t < len(tube["length_px"]) else 0.0
                if L > 0:
                    q = _cut(ln, L)
                    pts = np.stack([(q[:, 1] - shift + 0.5) * ZOOM, (q[:, 0] - shift + 0.5) * ZOOM], 1)
                    cv2.polylines(u8, [np.round(pts).astype(np.int32).reshape(-1, 1, 2)], False, col, w, cv2.LINE_AA)
        _label(u8, f"bin {rs + t}" + ("" if e is None else f"  ({t - e:+d})"))
        return u8

    def window_map(img: np.ndarray, label: str) -> np.ndarray:  # a map of the whole window, the view boxed
        z = side / (2 * st.half)
        out = cv2.resize(img, (side, side), interpolation=cv2.INTER_NEAREST)
        cv2.circle(out, (int(round(st.half * z)), int(round(st.half * z))), int(round(gr * z)), RIM, 1, cv2.LINE_AA)
        v0, v1 = int(round((st.half - view) * z)), int(round((st.half + view) * z))
        cv2.rectangle(out, (v0, v0), (v1, v1), (90, 90, 90), 1)
        cv2.putText(out, label, (5, 16), FONT, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        return out

    arr = gm["arr"]
    a8 = np.where(arr < n, 255 - arr.astype(np.float32) / max(n, 1) * 235, 0).astype(np.uint8)
    am = cv2.applyColorMap(a8, cv2.COLORMAP_JET)
    am[arr >= n] = 0
    ow = np.zeros((2 * st.half, 2 * st.half, 3), np.uint8)
    ow[(arr < n) & ~gm["blocked"]] = (255, 255, 255)
    for tube, _, col, _ in lines:
        ow[fl["owner"] == tube["k"]] = col
    am, ow = window_map(am, "arrival: red early, blue late"), window_map(ow, "owner (white: not claimed)")
    words = _words(res, title, grain, note)
    if compact:
        ts = _times(e, n, (-8, 2, 8, 20, None))
        rows = [np.hstack([tile(t, False) for t in ts]),
                np.hstack([tile(ts[2], True), tile(ts[-1], True), am, ow,
                           window_map(cv2.cvtColor(gm["pstack"][ts[-1]], cv2.COLOR_GRAY2BGR), f"tube map, bin {rs + ts[-1]}")])]
        wrapped = [w[j:j + 220] for w in words for j in range(0, max(len(w), 1), 220)][:10]
        txt = np.full((16 * len(wrapped) + 10, 5 * side, 3), 255, np.uint8)
        for i, w in enumerate(wrapped):
            cv2.putText(txt, w, (8, 16 + 16 * i), FONT, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
        return np.vstack(rows + [txt]), res
    ts = _times(e, n, (-10, -3, 1, 4, 8, 13, 20, 32, 50, None))
    clean, marked = [tile(t, False) for t in ts], [tile(t, True) for t in ts]
    blank = np.full((side, side, 3), 255, np.uint8)
    while len(clean) < 10:
        clean.append(blank)
        marked.append(blank)
    pm = window_map(cv2.cvtColor(gm["pstack"][ts[-1]], cv2.COLOR_GRAY2BGR), f"tube map, bin {rs + ts[-1]}")
    txt = np.full((side, 2 * side, 3), 255, np.uint8)
    wrapped = [w[j:j + 104] for w in words for j in range(0, max(len(w), 1), 104)]
    for i, w in enumerate(wrapped[:22]):
        cv2.putText(txt, w, (8, 22 + 17 * i), FONT, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
    return np.vstack([np.hstack(clean[:5]), np.hstack(marked[:5]), np.hstack(clean[5:]), np.hstack(marked[5:]),
                      np.hstack([am, ow, pm, txt])]), res


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--movie", choices=list(MOVIES), help="one of the four real movies")
    ap.add_argument("--cache", help="or: a cache directory...")
    ap.add_argument("--prob", help="...and its tube maps (default: the shipped network's cache inside it)")
    ap.add_argument("--det", help="...and its tip-detector maps, if any")
    ap.add_argument("--drift", help="...and the JSON file its grains' drifts are kept in (run_real's)")
    ap.add_argument("--grains", help="comma-separated grain ids")
    ap.add_argument("--flagged", action="store_true", help="every grain flagged in the movie's results file")
    ap.add_argument("--results", help="results file for --flagged (default real/<movie>.json)")
    ap.add_argument("--out", help="folder for the sheets (default runs/research/multi_tube/sheets/<movie>)")
    ap.add_argument("--compact", action="store_true", help="smaller sheets (for going through many grains)")
    ap.add_argument("--set", nargs="*", default=None, help="Settings overrides, key=value")
    args = ap.parse_args(argv)
    st = settings(args.set)
    if args.movie:
        cache, det = (REPO / p for p in MOVIES[args.movie])
        drift_file = OUT / "drift" / f"{args.movie}.json"
        name = args.movie
    elif args.prob:
        cache, det = Path(args.cache), (Path(args.det) if args.det else None)
        drift_file = Path(args.drift) if args.drift else None
        name = cache.name
    else:  # a movie SparseTrack has analysed: the shipped networks' maps inside its cache, run_real's drifts
        name, cache, det, args.prob = own_maps(Path(args.cache))
        det = Path(args.det) if args.det else det
        drift_file = Path(args.drift) if args.drift else OUT / "drift" / f"{name}.json"
    renderer, prob, meta, grains = open_cache(cache, args.prob)
    dm, scale = open_det(det)
    ids = args.grains.split(",") if args.grains else []
    if args.flagged:
        doc = json.loads(Path(args.results or OUT / "real" / f"{name}.json").read_text())
        ids += [g["id"] for g in doc["grains"] if g["n_tubes"] >= 2 and g["id"] not in ids]
    drifts = Drifts(drift_file)
    out = Path(args.out) if args.out else OUT / "sheets" / name
    out.mkdir(parents=True, exist_ok=True)
    for gid in ids:
        g = next(x for x in grains if x["id"] == gid)
        others = [o for o in grains if o["id"] != gid]
        d, lost = drifts.of(renderer, meta, g, others)
        img, res = sheet(renderer, prob, meta, g, others, st, d, lost, dm, scale, title=f"{name} ", compact=args.compact)
        cv2.imwrite(str(out / f"{name}_{gid}.png"), img)
        print(f"{name} {gid}: {res['n_tubes']} own tube(s) -> {out / f'{name}_{gid}.png'}", flush=True)


if __name__ == "__main__":
    main()
