"""Score a method's predictions against human benchmark labels.

Labels: a ``sparsetrack.bench.v1`` document (from the labelling tool or converted
legacy answers). Predictions: a ``sparsetrack.pred.v1`` document::

    {"schema": "sparsetrack.pred.v1", "method": "...", "grains": [
        {"id": "g023", "x": 925.6, "y": 493.1,            # reference coordinates
         "status": "emerged_within",                      # GerminationEvent verdicts
         "onset_frame": 6150,                             # first frame judged visible
         "length": {"frames": [...], "px": [...]}}]}      # exit-to-apex length series

Onset timing error is the signed distance from the predicted onset frame to the human
bracket (0 inside ``(last_absent_frame, first_visible_frame]``, negative = early).
Lengths are compared at every human trace: FULL traces by error, PARTIAL traces as
lower bounds, "no tube" traces as absences. Where the prediction has tip positions, a FULL
trace's tip error is the distance from the predicted tip to the human apex, both in the
grain-following view the trace was clicked in (or, for a prediction that gives its grain's
drift, both in the field): a right length on the wrong tube is not a hit for "length and tip".
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

PRED_SCHEMA = "sparsetrack.pred.v1"
EMERGED = ("emerged_within", "emerged_at_start")


def load(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())


def match_grains(bench: dict, pred_grains: list[dict], radius: float = 12.0) -> dict[str, dict]:
    """Map benchmark grain id -> predicted grain: the one of the same id if it is at the same place (another census
    numbers its grains differently), else the nearest within ``radius``."""
    by_id = {g.get("id"): g for g in pred_grains if g.get("id")}
    out: dict[str, dict] = {}
    used: set[int] = set()
    for gid, g in bench["grains"].items():
        p = by_id.get(gid)
        if p is not None and float(np.hypot(p["x"] - g["x"], p["y"] - g["y"])) <= radius:
            out[gid] = by_id[gid]
            used.add(id(by_id[gid]))
    for gid, g in bench["grains"].items():
        if gid in out:
            continue
        best, bd = None, radius
        for p in pred_grains:
            if id(p) in used:
                continue
            d = float(np.hypot(p["x"] - g["x"], p["y"] - g["y"]))
            if d <= bd:
                best, bd = p, d
        if best is not None:
            out[gid] = best
            used.add(id(best))
    return out


def interval_distance(t: float, lo: float | None, hi: float | None) -> float:
    """Signed distance of ``t`` from the interval (lo, hi]; 0 inside, negative before."""
    if lo is not None and t <= lo:
        return float(t - lo)
    if hi is not None and t > hi:
        return float(t - hi)
    return 0.0


def length_at(pred: dict, frame: int) -> float | None:
    series = pred.get("length") or {}
    frames, px = series.get("frames") or [], series.get("px") or []
    if not frames:
        return 0.0 if pred.get("status") == "no_emergence_by_end" else None
    i = int(np.argmin(np.abs(np.asarray(frames) - frame)))
    return float(px[i])


def tip_at(pred: dict, frame: int, key: str = "tip") -> np.ndarray | None:
    series = pred.get(key) or {}
    frames, xy = series.get("frames") or [], series.get("xy") or []
    if not frames:
        return None
    return np.asarray(xy[int(np.argmin(np.abs(np.asarray(frames) - frame)))], float)


def tip_error(pred: dict, frame: int, trace: dict) -> float | None:
    """Distance from the predicted tip to the human apex of a trace. A prediction that says where its grain was
    (``drift``, Params.grain_track "follow") is compared in the field (reference) frame, apex ``path_xy_ref``;
    otherwise in the grain-following view the trace was clicked in (``path_xy_view``), as before."""
    tip = tip_at(pred, frame)
    if tip is None:
        return None
    drift = tip_at(pred, frame, "drift")
    if drift is not None and trace.get("path_xy_ref"):
        return float(np.hypot(*(tip + drift - np.asarray(trace["path_xy_ref"][-1], float))))
    apex = (trace.get("path_xy_view") or trace.get("path_xy_ref") or [None])[-1]
    return None if apex is None else float(np.hypot(*(tip - np.asarray(apex, float))))


def germination_curves(labels: dict, pred_grains: dict[str, dict], ids: list[str], n_grid: int = 600) -> dict | None:
    """The population result the lab reports, from the human onsets and from the model's, over the same grains:
    the Turnbull germination curves' T50 (frames), the share germinated by the end, and the largest gap between
    the two curves. Grains either side calls unobservable are left out."""
    from .report import onset_intervals, turnbull

    if not labels.get("frames_per_bin") or not labels.get("n_bins"):
        return None
    fpb, nb = int(labels["frames_per_bin"]), int(labels["n_bins"])
    first, last = fpb // 2, (nb - 1) * fpb + fpb // 2
    hum, mod = [], []
    for gid in ids:
        on = (labels["labels"].get(gid) or {}).get("onset") or {}
        v, fv, la = on.get("verdict"), on.get("first_visible_frame"), on.get("last_absent_frame")
        h = ((la if la is not None else fv - fpb, fv) if v == "emerged_within" and fv is not None
             else (-np.inf, first) if v == "emerged_at_start" else (last, np.inf) if v == "no_emergence_by_end" else None)
        m = onset_intervals({"grains": [pred_grains[gid]]})
        if h is not None and m:
            hum.append((float(h[0]), float(h[1])))
            mod.append(m[0])
    if len(hum) < 3:
        return None
    grid = np.linspace(0.0, float(last), n_grid)

    def cdf(intervals):
        out = np.zeros(n_grid)
        for q, p_, mass in turnbull(intervals):
            if not np.isfinite(p_):
                continue  # never germinated in view
            lo = q if np.isfinite(q) else p_
            out += mass * np.clip((grid - lo) / max(p_ - lo, 1e-9), 0.0, 1.0)
        return out

    ch, cm = cdf(hum), cdf(mod)
    t50 = lambda c: float(grid[int(np.argmax(c >= 0.5))]) if c[-1] >= 0.5 else None
    return {"grains": len(hum), "t50_human": t50(ch), "t50_model": t50(cm),
            "germinated_human": round(float(ch[-1]), 3), "germinated_model": round(float(cm[-1]), 3),
            "max_gap": round(float(np.max(np.abs(ch - cm))), 3)}


def growth_agreement(labels: dict, pred_grains: dict[str, dict], ids: list[str], min_bins: int = 3,
                     rate_abs: float = 0.1, rate_rel: float = 0.2) -> dict | None:
    """The growth readout per grain, the model's against the annotator's: the least-squares slope of the grain's FULL
    trace lengths over their frames (every FULL trace, touching or not; >= 2 traces >= ``min_bins`` bins apart), and
    the model's lengths at the same frames through the same fit, in px per bin; and the last traced length. A rate
    agrees within max(``rate_abs`` px/bin, ``rate_rel`` of the human's)."""
    fpb = int(labels.get("frames_per_bin") or 0)
    if not fpb:
        return None
    hr, mr, hl, ml = [], [], [], []
    for gid in ids:
        p = pred_grains.get(gid)
        tr = sorted(((int(b), t) for b, t in ((labels["labels"].get(gid) or {}).get("traces") or {}).items()
                     if t["state"] == "full"), key=lambda x: x[0])
        if p is None or not tr:
            continue
        frames = [t.get("source_frame") or b * fpb + fpb // 2 for b, t in tr]
        model = [length_at(p, f) for f in frames]
        if any(m is None for m in model):
            continue
        hl.append(tr[-1][1]["length_px"])
        ml.append(model[-1])
        if len(tr) >= 2 and tr[-1][0] - tr[0][0] >= min_bins:
            f = np.asarray(frames, float) - np.mean(frames)
            slope = lambda y: float(np.dot(f, np.asarray(y, float) - np.mean(y)) / np.dot(f, f)) * fpb
            hr.append(slope([t["length_px"] for _, t in tr]))
            mr.append(slope(model))
    if len(hl) < 3:
        return None
    hr_, mr_ = np.asarray(hr), np.asarray(mr)
    rank = lambda v: np.argsort(np.argsort(v))
    corr = lambda a, b: float(np.corrcoef(a, b)[0, 1]) if len(a) >= 3 and np.std(a) > 0 and np.std(b) > 0 else None
    return {"grains_with_rate": len(hr), "rate_human_median": float(np.median(hr_)) if len(hr) else None,
            "rate_model_median": float(np.median(mr_)) if len(hr) else None,
            "rate_pearson": corr(hr_, mr_), "rate_spearman": corr(rank(hr_), rank(mr_)) if len(hr) >= 3 else None,
            "rate_within": int(np.sum(np.abs(mr_ - hr_) <= np.maximum(rate_abs, rate_rel * np.abs(hr_)))),
            "grains_with_length": len(hl), "last_length_human_median": float(np.median(hl)),
            "last_length_model_median": float(np.median(ml)),
            "last_length_spearman": corr(rank(np.asarray(hl)), rank(np.asarray(ml)))}


def score(labels: dict, pred: dict, onset_tol: float = 600.0, len_abs: float = 2.0, len_rel: float = 0.10,
          absent_px: float = 2.0, subset: str = "isolated", tip_abs: float = 5.0, tip_rel: float = 0.10) -> dict:
    """Return a report dict; ``subset`` = "isolated" (sparse benchmark) or "all" included grains."""
    grains = {gid: g for gid, g in labels["grains"].items()
              if not g.get("excluded") and (subset == "all" or g.get("isolated", True))}
    matched = match_grains({"grains": grains}, pred.get("grains", []), radius=float(pred.get("match_radius_px", 12.0)))
    rows, onset_err, full_err, absences, partial_ok, contact_n, burst_n = [], [], [], [], [], [], []
    tips = []  # (tip error, human length, length within tolerance)
    confusion: dict[str, dict[str, int]] = {}
    for gid in sorted(grains):
        lab = labels["labels"].get(gid, {})
        on = lab.get("onset")
        p = matched.get(gid)
        row = {"grain": gid, "matched": p is not None}
        if on:
            hv = on["verdict"]
            pv = p.get("status") if p else "missing"
            confusion.setdefault(hv, {}).setdefault(pv, 0)
            confusion[hv][pv] += 1
            row.update(human=hv, pred=pv, human_bracket=[on.get("last_absent_frame"), on.get("first_visible_frame")])
            if hv == "emerged_within" and p and p.get("status") == "emerged_within" and p.get("onset_frame") is not None:
                d = interval_distance(p["onset_frame"], on.get("last_absent_frame"), on.get("first_visible_frame"))
                onset_err.append(d)
                row.update(pred_onset=p["onset_frame"], onset_error=d)
        for key, tr in sorted((lab.get("traces") or {}).items(), key=lambda kv: int(kv[0])):
            if tr["state"] == "burst":  # burst by this time: nothing left to measure (recorded, not scored)
                burst_n.append(1)
                continue
            if tr["state"] in ("unsure", "centre") or p is None:  # centre: a tube toward the camera, no length yet
                continue
            if tr.get("contact"):  # touching another tube/grain: scored apart from the sparse metric
                contact_n.append(1)
                continue
            frame = tr.get("source_frame") or int(key) * labels["frames_per_bin"] + labels["frames_per_bin"] // 2
            model = length_at(p, frame)
            if model is None:
                continue
            if tr["state"] == "no_tube":
                absences.append(model < absent_px)
                row.setdefault("absences", []).append({"frame": frame, "pred": round(model, 2)})
            elif tr["state"] == "full":
                h = tr["length_px"]
                full_err.append((model - h, h))
                entry = {"frame": frame, "human": h, "pred": round(model, 2), "error": round(model - h, 2)}
                te = tip_error(p, frame, tr)
                if te is not None and model > 0:
                    entry["tip_error"] = round(te, 2)
                    tips.append((entry["tip_error"], h, abs(model - h) <= max(len_abs, len_rel * h)))
                row.setdefault("full", []).append(entry)
            else:
                partial_ok.append(model >= tr["length_px"] - len_abs)
        rows.append(row)
    e = np.array([x for x, _ in full_err]) if full_err else np.zeros(0)
    h = np.array([y for _, y in full_err]) if full_err else np.zeros(0)
    tol = np.maximum(len_abs, len_rel * h)
    oe = np.array(onset_err) if onset_err else np.zeros(0)
    human_emerged = sum(v for hv, c in confusion.items() if hv == "emerged_within" for v in c.values())
    return {
        "method": pred.get("method"), "subset": subset, "grains_scored": len(grains),
        "grains_matched": sum(r["matched"] for r in rows),
        "germination_confusion": confusion,
        "onset": {"n_timed": int(len(oe)), "n_human_emerged_within": int(human_emerged),
                  "tolerance_frames": onset_tol,
                  "hits": int(np.sum(np.abs(oe) <= onset_tol)),
                  "median_abs_error": float(np.median(np.abs(oe))) if len(oe) else None,
                  "mean_error": float(np.mean(oe)) if len(oe) else None,
                  "early": int(np.sum(oe < -onset_tol)), "late": int(np.sum(oe > onset_tol))},
        "length_full": {"n": int(len(e)), "within_tolerance": int(np.sum(np.abs(e) <= tol)),
                        "median_abs_error": float(np.median(np.abs(e))) if len(e) else None,
                        "mean_abs_error": float(np.mean(np.abs(e))) if len(e) else None,
                        "bias": float(np.mean(e)) if len(e) else None},
        "length_partial": {"n": len(partial_ok), "consistent": int(sum(partial_ok))},
        "absences": {"n": len(absences), "correct": int(sum(absences))},
        # tips are judged where both a human apex and a predicted (non-zero) tip exist
        "tips": {"n": len(tips), "within": int(sum(te <= max(tip_abs, tip_rel * h) for te, h, _ in tips)),
                 "median_px": float(np.median([te for te, _, _ in tips])) if tips else None,
                 "length_and_tip": int(sum(ok and te <= max(tip_abs, tip_rel * h) for te, h, ok in tips))},
        "traces_in_contact_skipped": len(contact_n),
        "traces_burst_skipped": len(burst_n),
        "population": germination_curves(labels, {g: p for g, p in matched.items() if p is not None},
                                         [g for g in sorted(grains) if matched.get(g) is not None]),
        "growth": growth_agreement(labels, {g: p for g, p in matched.items() if p is not None},
                                   [g for g in sorted(grains) if matched.get(g) is not None]),
        "rows": rows,
    }


def markdown(report: dict) -> str:
    o, L, a = report["onset"], report["length_full"], report["absences"]
    fmt = lambda v, n=1: "—" if v is None else f"{v:.{n}f}"
    lines = [f"## {report['method']} — {report['subset']} grains ({report['grains_matched']}/{report['grains_scored']} matched)",
             "",
             f"- Onset: {o['hits']}/{o['n_timed']} within ±{o['tolerance_frames']:.0f} frames of the human bracket "
             f"(of {o['n_human_emerged_within']} human 'emerged during movie'); median |error| {fmt(o['median_abs_error'], 0)}, "
             f"mean {fmt(o['mean_error'], 0)}; early {o['early']}, late {o['late']}",
             f"- Length (FULL traces): {L['within_tolerance']}/{L['n']} within max(2 px, 10%); median |error| "
             f"{fmt(L['median_abs_error'], 2)} px, bias {fmt(L['bias'], 2)} px",
             f"- Tips (FULL traces with a predicted tip): {report['tips']['within']}/{report['tips']['n']} within "
             f"max(5 px, 10%) of the human apex, median {fmt(report['tips']['median_px'], 1)} px; length and tip "
             f"both right: {report['tips']['length_and_tip']}/{L['n']}",
             f"- PARTIAL traces consistent: {report['length_partial']['consistent']}/{report['length_partial']['n']}; "
             f"absences correct: {a['correct']}/{a['n']}",
             f"- Germination calls (human → predicted): {json.dumps(report['germination_confusion'])}",
             *([] if not report.get("population") else [
                 (lambda P: f"- Germination curve ({P['grains']} grains): T50 human {fmt(P['t50_human'], 0)}, model "
                            f"{fmt(P['t50_model'], 0)} frames; germinated by the end: human {100 * P['germinated_human']:.0f}%, "
                            f"model {100 * P['germinated_model']:.0f}%; largest gap between the curves "
                            f"{P['max_gap']:.2f}")(report["population"])]),
             *([] if not report.get("growth") or not report["growth"]["grains_with_rate"] else [
                 (lambda G: f"- Growth rate ({G['grains_with_rate']} grains traced at >= 2 times; slope through the "
                            f"traced times, px/bin): median human {G['rate_human_median']:.2f}, model "
                            f"{G['rate_model_median']:.2f}; correlation {fmt(G['rate_pearson'], 2)} (ranks "
                            f"{fmt(G['rate_spearman'], 2)}); within max(0.1 px/bin, 20%): {G['rate_within']}/"
                            f"{G['grains_with_rate']}. Last traced length ({G['grains_with_length']} grains): median "
                            f"human {G['last_length_human_median']:.1f} px, model {G['last_length_model_median']:.1f} "
                            f"px")(report["growth"])]),
             "", "| grain | human | predicted | bracket | pred onset | onset err | FULL errors (px) |", "|---|---|---|---|---|---|---|"]
    for r in report["rows"]:
        full = ", ".join(f"{x['error']:+.1f}" for x in r.get("full", []))
        br = r.get("human_bracket")
        lines.append(f"| {r['grain']} | {r.get('human', '')} | {r.get('pred', '' if r['matched'] else 'unmatched')} | "
                     f"{'' if not br else f'({br[0]}, {br[1]}]'} | {r.get('pred_onset', '')} | "
                     f"{'' if 'onset_error' not in r else int(r['onset_error'])} | {full} |")
    return "\n".join(lines) + "\n"


def retest_report(labels: dict, onset_tol: float = 600.0, len_abs: float = 2.0, len_rel: float = 0.10,
                  tip_abs: float = 5.0, tip_rel: float = 0.10) -> dict:
    """The annotator against themselves: blind onset repeats and blind trace repeats, judged with
    the tolerances the methods are scored with (the ceiling a method can be expected to reach)."""
    rt = labels.get("retest") or {}
    onsets = []
    for gid, lab in (rt.get("labels") or {}).items():
        a, b = (labels["labels"].get(gid) or {}).get("onset") or {}, lab.get("onset") or {}
        if a.get("verdict") == b.get("verdict") == "emerged_within":
            onsets.append((gid, b["first_visible_frame"] - a["first_visible_frame"]))
    traces = []
    for key, b in (rt.get("trace_labels") or {}).items():
        gid, bin_ = key.split(":")
        a = ((labels["labels"].get(gid) or {}).get("traces") or {}).get(bin_)
        if not a or a["state"] != "full" or b["state"] != "full":
            traces.append({"trace": key, "first": a and a["state"], "repeat": b["state"]})
            continue
        h = a["length_px"]
        tip = float(np.hypot(*(np.asarray(b["path_xy_ref"][-1]) - np.asarray(a["path_xy_ref"][-1]))))
        traces.append({"trace": key, "first": h, "repeat": b["length_px"], "diff": round(b["length_px"] - h, 2),
                       "tip_px": round(tip, 2), "length_ok": abs(b["length_px"] - h) <= max(len_abs, len_rel * h),
                       "tip_ok": tip <= max(tip_abs, tip_rel * h)})
    both = [t for t in traces if "diff" in t]
    return {"onset": {"n": len(onsets), "within": sum(abs(d) <= onset_tol for _, d in onsets), "pairs": onsets},
            "traces": {"n": len(traces), "both_full": len(both),
                       "length_within": sum(t["length_ok"] for t in both),
                       "length_and_tip": sum(t["length_ok"] and t["tip_ok"] for t in both),
                       "median_abs_diff": float(np.median([abs(t["diff"]) for t in both])) if both else None,
                       "rows": traces}}
