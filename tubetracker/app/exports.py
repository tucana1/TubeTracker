"""Results for the lab: one movie's tables and figures, and several movies side by side.

``export_movie`` writes ``<run>/results/`` from what the app shows (the review where a person answered, the
model elsewhere), in the movie's units:

- ``grains.csv``: per grain, with the sample's metadata: germinated or not, onset (as an interval: after / by),
  final length, growth rate, lost partway, the model's confidence, and whether a person checked or corrected it;
- ``growth.csv``: every grain's tube length at every time (bin centre), the lengths a person checked marked;
- ``germination.png``: the germination curve (isolated grains, interval-censored onsets) with T50;
- ``growth_curves.png``: every tube's length against time;
- ``summary.txt``: the movie's result in words.

It also refreshes SparseTrack's reviewed exports in ``<run>/review/`` (``sparsetrack.review.export``). The model's
own tables stay in ``<run>/analysis/``.

``compare_row`` reads a movie as the app shows it, for the Compare window; ``export_summary`` puts several movies
side by side in files (``sparsetrack.summary.write_summary``: the model's results and the checked onsets, each movie
in its own units, with its sample metadata).
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np

from sparsetrack import report

from . import genotypes
from .model import EMERGED, RunData
from .runfolder import RunFolder
from .units import Units, format_duration

STATUS_WORDS = {"emerged_within": "germinated", "emerged_at_start": "germinated before the start",
                "no_emergence_by_end": "not germinated", "unobservable": "could not be read"}


def _num(v, nd=2):
    return "" if v is None else round(float(v), nd)


def grain_rows(data: RunData, grains: list[dict]) -> tuple[list[str], list[list]]:
    u, s = data.units, data.setup
    head = ["sample_id", "genotype", "replicate", "grain", "x_px", "y_px", "isolated", "status",
            "onset_after_frame", "onset_by_frame"]
    if u.timed:
        head += ["onset_after_min", "onset_by_min"]
    head += ["final_length_px"] + (["final_length_um"] if u.scaled else [])
    head += ["growth_px_per_frame"] + ([f"growth_{u.rate_unit.replace('µ', 'u').replace('/', '_per_')}"]
                                        if u.timed else [])
    head += ["tubes", "tubes_source", "second_tube_from_frame"] + (["second_tube_from_min"] if u.timed else [])
    head += ["second_tube_final_px"] + (["second_tube_final_um"] if u.scaled else [])
    head += ["lost_after_frame"] + (["lost_after_min"] if u.timed else [])
    head += ["model_confidence", "source", "onset_checked", "lengths_checked", "flags"]
    rows = []
    for g in grains:
        status = "excluded: " + g["excluded"].replace("_", " ") if g["excluded"] else STATUS_WORDS.get(g["status"],
                                                                                                          g["status"])
        if g["status"] == "no_emergence_by_end" and g["lost"] is not None and not g["excluded"]:
            status = "not germinated before it was lost"
        lost_frame = data.frame(g["lost"] - 1) if g["lost"] is not None else None
        row = [s.get("sample_id", ""), s.get("genotype", ""), s.get("replicate", ""), g["id"], _num(u.px(g["x"])), _num(u.px(g["y"])),
               "yes" if g["isolated"] else "no", status, g["onset_after"] if g["onset_after"] is not None else "",
               g["onset_by"] if g["onset_by"] is not None else ""]
        if u.timed:
            row += [_num(u.minutes(g["onset_after"]), 1), _num(u.minutes(g["onset_by"]), 1)]
        grown = g["status"] in EMERGED and not g["excluded"]
        row += [_num(u.px(g["final"])) if grown else ""] + ([_num(u.um(g["final"])) if grown else ""] if u.scaled else [])
        row += [_num(u.px(g["rate"]), 6) if grown else ""] + ([_num(u.rate(g["rate"]), 4) if grown else ""] if u.timed else [])
        sec = g.get("second") if grown and (g.get("tubes") == 2 or g.get("second_maybe")) else None
        tubes_from = "" if not grown else "reviewed" if g.get("tubes_by") == "you" else \
            "model: both screens" if g.get("tubes") == 2 else "model: one screen, not counted" if g.get("second_maybe") else ""
        start = data.frame(sec["from"]) if sec else None
        row += [g.get("tubes", 1) if grown else "", tubes_from, "" if start is None else start]
        row += [_num(u.minutes(start), 1)] if u.timed else []
        row += [_num(u.px(sec["final"])) if sec else ""] + ([_num(u.um(sec["final"])) if sec else ""] if u.scaled else [])
        row += ["" if lost_frame is None else lost_frame] + ([_num(u.minutes(lost_frame), 1)] if u.timed else [])
        rv = g["review"]
        source = {"model": "model", "partly checked": "partly reviewed", "checked": "reviewed",
                  "corrected": "reviewed (corrected)", "excluded": "reviewed (excluded)"}[rv["state"]]
        row += [_num(g["conf"], 3), source, {"model": "no", "checked": "yes", "changed": "yes (changed)"}[rv["onset"]],
                f"{rv['traces_checked']}" + (f" ({rv['traces_changed']} changed)" if rv["traces_changed"] else ""),
                ";".join(g["flags"])]
        rows.append(row)
    return head, rows


def growth_rows(data: RunData, grains: list[dict]) -> tuple[list[str], list[list]]:
    u = data.units
    head = ["grain", "bin", "frame"] + (["minutes"] if u.timed else []) + ["length_px"] + (
        ["length_um"] if u.scaled else []) + ["checked_here"]
    rows = []
    for g in grains:
        if g["excluded"] or g["status"] not in EMERGED:
            continue
        checked = {t["bin"] for t in g["human"] if t["state"] in ("full", "partial", "no_tube")}
        end = g["lost"] if g["lost"] is not None else data.n_bins
        for b in range(end):
            f = data.frame(b)
            rows.append([g["id"], b, f] + ([_num(u.minutes(f), 2)] if u.timed else []) + [_num(u.px(g["L"][b]))]
                        + ([_num(u.um(g["L"][b]))] if u.scaled else []) + ["yes" if b in checked else ""])
    return head, rows


def _axes(ax):
    report._axes_style(ax)


def germination_figure(data: RunData, pop: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    u = data.units
    t = [u.time(data.frame(b)) for b in range(data.n_bins)]
    fig, ax = plt.subplots(figsize=(7.2, 4.0), dpi=150)
    fig.patch.set_facecolor(report.SURFACE)
    _axes(ax)
    ax.fill_between(t, pop["certain"], pop["possible"], step="mid", color=report.SERIES_LIGHT, linewidth=0)
    ax.step(t, pop["certain"], where="mid", color=report.SERIES, linewidth=2)
    if pop["t50_frame"] is not None:
        x = u.time(pop["t50_frame"])
        ax.axvline(x, color=report.INK2, linewidth=0.8, linestyle="--")
        ax.plot([x], [0.5], "o", color=report.SERIES, markersize=6, markeredgecolor=report.SURFACE, markeredgewidth=2)
        ax.annotate(f"T50 {x:.0f} {u.time_unit}", (x, 0.5), xytext=(8, -14), textcoords="offset points", fontsize=8,
                    color=report.INK2)
    ax.set_ylim(0, 1.02)
    ax.set_xlim(0, t[-1])
    ax.set_xlabel("Time (min)" if u.timed else "Source frame", fontsize=9, color=report.INK2)
    ax.set_ylabel("Fraction germinated", fontsize=9, color=report.INK2)
    c = pop["counts"]
    ax.set_title(f"Germination, {data.setup.get('sample_id') or data.folder.name}", fontsize=10, color=report.INK,
                 loc="left", pad=20)
    ax.text(0, 1.025, f"n = {pop['n']} isolated grains: {c['germinated']} germinated, {c['not_germinated']} not, "
            f"{c['lost_before']} lost before germinating; band = onset-interval uncertainty", transform=ax.transAxes,
            fontsize=7.5, color=report.MUTED)
    fig.tight_layout()
    fig.savefig(path, facecolor=report.SURFACE)
    plt.close(fig)


def growth_figure(data: RunData, grains: list[dict], path: Path) -> None:
    u = data.units
    curves = []
    for g in grains:
        if g["excluded"] or g["status"] not in EMERGED or not g["isolated"]:
            continue
        end = g["lost"] if g["lost"] is not None else data.n_bins
        frames = [data.frame(b) for b in range(end)]
        onset = data.frame(g["onset"]) if g["status"] == "emerged_within" and g["onset"] is not None else None
        curves.append({"id": g["id"] + (" (checked)" if g["review"]["state"] in ("checked", "corrected") else ""),
                       "status": g["status"], "onset_frame": u.time(onset), "flags": [],
                       "length": {"frames": [u.time(f) for f in frames], "px": [u.length(v) for v in g["L"][:end]]},
                       "anchors": [(u.time(data.frame(t["bin"])), u.length(t["L"])) for t in g["human"]
                                   if t["state"] in ("full", "partial")]})
    if not curves:
        return
    tmp = path.parent / ".growth_tmp"
    tmp.mkdir(exist_ok=True)
    report.write_growth_curves({"grains": curves}, tmp, [c["id"] for c in curves],
                               title=f"Tube length ({u.length_unit}) against time ({u.time_unit}), per isolated grain; "
                                     f"line = onset, dots = lengths you checked.")
    (tmp / "growth_curves.png").replace(path)
    tmp.rmdir()


def write_csv(path: Path, head: list, rows: list) -> None:
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(head)
        w.writerows(rows)


def _two_tube_lines(summ: dict) -> list[str]:
    two, maybe = summ.get("two_tubes", 0), summ.get("two_tubes_maybe", 0)
    if not (two or maybe):
        return []
    out = f"Two tubes from one grain: {two} of {summ['germinated']} germinated grains (both of the analysis' screens, or as checked)."
    if maybe:
        out += (f" {maybe} more have a possible second tube found by one screen only: not counted; most such are tubes of "
                f"other grains passing by. grains.csv: tubes_source.")
    return [out]


def _range_lines(data: RunData, summ: dict) -> list[str]:
    words, u = data.range_words(summ), data.units
    if not words:
        return []
    unit = {"t50": u.time_unit, "rate": u.rate_unit, "final": u.length_unit}
    name = {"t50": "T50", "rate": "median growth", "final": "median final length"}
    return ["Likely range, given how wrong the model can be on the grains not checked: "
            + ", ".join(f"{name[q]} {w} {unit[q]}" for q, w in words.items())]


def export_movie(data: RunData, log=lambda *a: None) -> dict:
    """Write ``results/`` (and refresh ``review/``); returns {"folder", "files": [paths]}."""
    out = data.folder.results
    out.mkdir(parents=True, exist_ok=True)
    grains = data.grains()
    pop = data.population(grains)
    summ = data.summary(grains, pop)
    files = []
    head, rows = grain_rows(data, grains)
    write_csv(out / "grains.csv", head, rows)
    head, rows = growth_rows(data, grains)
    write_csv(out / "growth.csv", head, rows)
    files += [out / "grains.csv", out / "growth.csv"]
    germination_figure(data, pop, out / "germination.png")
    files.append(out / "germination.png")
    growth_figure(data, grains, out / "growth_curves.png")
    if (out / "growth_curves.png").exists():
        files.append(out / "growth_curves.png")
    s, u = data.setup, data.units
    lines = [f"Movie: {s.get('movie_name') or (data.meta.get('movie') or {}).get('name', data.folder.name)}",
             f"Sample: {s.get('sample_id', '')}  genotype: {s.get('genotype', '')}  replicate: {s.get('replicate', '')}",
             f"Duration: {format_duration(s.get('duration_s'))} ({u.s_per_frame:.3g} s per frame)" if u.timed
             else "Duration: not given (times in frames)",
             f"Pixel size: {u.um_per_px} um" if u.scaled else "Pixel size: not given (lengths in px)",
             *([f"Grains of another size than SparseTrack knows: analysed resized {u.zoom:.2f} times; lengths here are the movie's"]
               if u.zoom != 1.0 else []),
             f"Analysis: {data.pred.get('method', '')}", "", summ["line"],
             f"{summ['reviewed']} of {summ['grains']} grains checked or corrected by a person; the rest are the "
             f"model's readings.", *_range_lines(data, summ), *_two_tube_lines(summ), "", "Files: grains.csv (per grain), growth.csv (length at every time), "
             "germination.png, growth_curves.png; the model's own tables are in ../analysis/."]
    (out / "summary.txt").write_text("\n".join(lines) + "\n")
    files.append(out / "summary.txt")
    if data.folder.review_labels.exists():
        from sparsetrack.review import export
        try:
            export(data.folder.review_labels, u.per_px if u.scaled else None, u.s_per_frame, log=log)
            review = data.folder.review_labels.parent
            files += [p for p in (review / "reviewed_grains.csv", review / "reviewed_traces.csv",
                                  review / "reviewed_growth.csv") if p.exists()]
        except Exception as exc:  # noqa: BLE001 - the app's own tables are written; say what failed
            log(f"the reviewed exports in review/ could not be refreshed: {exc}")
    return {"folder": str(out), "files": [str(f) for f in files], "summary": summ["line"]}


def movie_label(folder: RunFolder) -> str:
    s = folder.load_setup()
    bits = [s.get("sample_id") or folder.name]
    bits += [b for b in (s.get("genotype"), f"rep {s['replicate']}" if s.get("replicate") else "") if b]
    return " · ".join(bits)


def compare_row(folder: RunFolder) -> dict:
    """One movie for a side-by-side comparison, as the app shows it (a person's checks where they gave them, the
    model's readings elsewhere) and in its own units, with its germination curve for plotting."""
    import json

    doc = model_doc = None
    labels = folder.review_labels
    if labels.exists():
        try:
            doc = json.loads(labels.read_text())
            model = labels.with_suffix(".model.json")
            model_doc = json.loads(model.read_text()) if model.exists() else None
        except (OSError, ValueError):
            doc = model_doc = None
    d = RunData(folder, doc, model_doc)
    grains = d.grains()
    pop = d.population(grains)
    sm = d.summary(grains, pop)
    u, s = d.units, d.setup
    counted = [g for g in grains if g["isolated"] and not g["excluded"] and g["status"] != "unobservable"]
    kept, iv, _ = d.onset_intervals(grains)   # per grain, in the movie's units: what genotypes.resampled draws from
    up = [g["status"] in EMERGED for g in kept]
    sample = {"iv": [(u.time(lo), u.time(hi)) for lo, hi in iv],
              "rate": [u.rate(g["rate"]) if e and g["rate"] else math.nan for g, e in zip(kept, up)],
              "final": [u.length(g["final"]) if e and g["final"] > 0 else math.nan for g, e in zip(kept, up)]}
    return {
        "sample": sample,
        "folder": str(folder.root), "name": folder.name, "label": movie_label(folder),
        "sample_id": s.get("sample_id", ""), "genotype": s.get("genotype", ""), "replicate": s.get("replicate", ""),
        "timed": u.timed, "scaled": u.scaled, "time_unit": u.time_unit, "length_unit": u.length_unit,
        "rate_unit": u.rate_unit, "grains": sm["n"], "germinated": sm["share"],
        "t50": None if pop["t50_frame"] is None else u.time(pop["t50_frame"]),
        "median_rate": None if sm["median_rate"] is None else u.rate(sm["median_rate"]),
        "median_final": None if sm["median_final"] is None else u.length(sm["median_final"]),
        "ranges": {q: tuple(f(v) for v in sm["ranges"][q]) for q, f in (("t50", u.time), ("rate", u.rate), ("final", u.length))
                   if q in sm["ranges"]},
        "two_tubes": sm.get("two_tubes", 0), "two_tubes_maybe": sm.get("two_tubes_maybe", 0),
        "lost": sm["lost"], "checked": sm["reviewed"], "all": sm["grains"],
        "rates": [u.rate(g["rate"]) for g in counted if g["status"] in EMERGED and g["rate"]],
        "curve": {"t": [u.time(d.frame(b)) for b in range(d.n_bins)], "y": list(pop["certain"])},
    }


def compare_rows(folders: list[RunFolder]) -> list[dict]:
    return [compare_row(f) for f in folders]


def export_summary(folders: list[RunFolder], out: Path, rows: list[dict] | None = None, log=lambda *a: None) -> dict:
    """``summary.csv`` and ``summary.png`` in ``out``: the movies side by side as the Compare window shows them (each
    as the app shows it, in its own units)."""
    rows = rows if rows is not None else compare_rows(folders)
    out.mkdir(parents=True, exist_ok=True)
    head = ["movie", "sample_id", "genotype", "replicate", "grains_counted", "germinated_share", "t50", "time_unit",
            "median_growth", "growth_unit", "median_final_length", "length_unit", "lost_partway", "grains_checked",
            "grains_total", "t50_low", "t50_high", "growth_low", "growth_high", "final_length_low", "final_length_high", "two_tubes", "two_tubes_one_screen_only"]
    write_csv(out / "summary.csv", head, [
        [r["name"], r["sample_id"], r["genotype"], r["replicate"], r["grains"], _num(r["germinated"], 3), _num(r["t50"], 1),
         r["time_unit"], _num(r["median_rate"], 4), r["rate_unit"], _num(r["median_final"], 2), r["length_unit"],
         r["lost"], r["checked"], r["all"],
         *(_num(v, nd) for q, nd in (("t50", 1), ("rate", 4), ("final", 2)) for v in (r.get("ranges") or {}).get(q, (None, None))),
         r.get("two_tubes", 0), r.get("two_tubes_maybe", 0)]
        for r in rows])
    comparison_figure(rows, out / "summary.png")
    files = [out / "summary.csv", out / "summary.png"]
    table = genotypes.table(rows)
    for name in ("genotypes.csv", "genotype_differences.csv"):   # of an earlier export with other movies ticked
        (out / name).unlink(missing_ok=True)
    if len(table) >= 2 or any(t["movies"] >= 2 for t in table):
        cols = (("share", "germinated_share", 3), ("t50", "t50", 1), ("rate", "growth", 4), ("final", "final_length", 2))
        write_csv(out / "genotypes.csv",
                  ["genotype", "movies", "grains_counted",
                   *(f"{name}{end}" for _, name, _ in cols for end in ("", "_least", "_most")),
                   "time_unit", "growth_unit", "length_unit", "movie_names"],
                  [[t["genotype"], t["movies"], t["grains"],
                    *(_num(v, nd) for q, _, nd in cols for v in (t[q], *(t[q + "_range"] or (None, None)))),
                    t["units"]["t50"], t["units"]["rate"], t["units"]["final"], "; ".join(t["names"])] for t in table])
        files.append(out / "genotypes.csv")
    diffs = genotypes.differences(rows, genotypes.cached_draws)
    if diffs:
        write_csv(out / "genotype_differences.csv",
                  ["genotype", "against", "movies", "movies_against", "number", "kind", "difference", "low_95", "high_95",
                   "unit", "interval_from"],
                  [[d["genotype"], d["against"], *d["movies"], genotypes.WORDS[q], "ratio" if rec["ratio"] else "difference",
                    *(_num(v, 4) for v in (rec["value"], rec["low"], rec["high"])),
                    "" if rec["ratio"] else "share" if q == "share" else rec["unit"], rec["basis"]]
                   for d in diffs for q, rec in d["numbers"].items()])
        files.append(out / "genotype_differences.csv")
    return {"folder": str(out), "files": [str(f) for f in files]}


def comparison_figure(rows: list[dict], path: Path) -> None:
    """Germination curves (one time unit: movies without a duration are left out if any has one) and growth rates."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    timed = any(r["timed"] for r in rows)
    plotted = [r for r in rows if r["timed"] == timed]
    rate_unit = plotted[0]["rate_unit"] if plotted else ""
    rated = [r for r in plotted if r["rate_unit"] == rate_unit]
    from . import theme
    colour = lambda r: "#%02x%02x%02x" % theme.readable(theme.PALETTE[rows.index(r) % len(theme.PALETTE)],
                                                        (255, 255, 255), least=3.0)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2), dpi=150, gridspec_kw={"width_ratios": [3, 2]})
    fig.patch.set_facecolor(report.SURFACE)
    for ax in (a1, a2):
        _axes(ax)
    for r in plotted:
        c = colour(r)
        a1.plot(r["curve"]["t"], r["curve"]["y"], color=c, linewidth=2, label=r["sample_id"] or r["name"])
        if r["t50"] is not None:
            a1.plot([r["t50"]], [0.5], "o", color=c, markersize=5)
    a1.set_ylim(0, 1.02)
    a1.set_xlabel("Time (min)" if timed else "Source frame", fontsize=9, color=report.INK2)
    a1.set_ylabel("Fraction germinated", fontsize=9, color=report.INK2)
    if plotted:
        a1.legend(fontsize=7, frameon=False)
    for x, r in enumerate(rated):
        c = colour(r)
        rates = [v for v in r["rates"] if v is not None]
        a2.plot([x + ((k * 37) % 21 - 10) / 50.0 for k in range(len(rates))], rates, "o", color=c, markersize=3)
        if r["median_rate"] is not None:
            a2.plot([x - 0.3, x + 0.3], [r["median_rate"]] * 2, color=report.INK, linewidth=2)
    a2.set_xticks(range(len(rated)))
    a2.set_xticklabels([r["sample_id"] or r["name"] for r in rated], fontsize=7, rotation=20, ha="right")
    a2.set_ylabel(f"Growth ({rate_unit})", fontsize=9, color=report.INK2)
    left_out = [r["sample_id"] or r["name"] for r in rows if r not in plotted]
    note = "Each movie as the app shows it: checks where given, the model elsewhere. Dots on the curves: T50."
    if left_out:
        note += f" Not plotted (no real time given): {', '.join(left_out)}."
    fig.text(0.01, 0.01, note, fontsize=7, color=report.MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, facecolor=report.SURFACE)
    plt.close(fig)
