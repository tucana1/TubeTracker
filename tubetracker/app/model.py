"""An analysis as the app shows it: every grain with its tube at every time, the movie's events, the check list.

Read from a run folder: SparseTrack's predictions (``analysis/predictions.json``), the cache's grain census and
metadata, the movie's setup (units) and, once checking has started, the review labels file
(``review/review_labels.json``: the labelling tool's format, pre-filled with the model's answers). Where a person
answered, the display follows them: their onset, and the model's own readings corrected near the lengths they
checked (``sparsetrack.review.reviewed_series``, as in the reviewed exports).

Time is in bins: bin ``b`` averages source frames ``[b * fpb, (b + 1) * fpb)`` and stands at its centre frame
``b * fpb + fpb // 2``. SparseTrack's per-grain series start at the movie's reference bin; here every series is
by bin from bin 0. Coordinates are the cache's reference coordinates; a grain the analysis followed as it moved is
at its census place plus its drift, and its tube route is in its own frame (``overlay``).

Texts are short phrases (``text``) with a sentence for details on demand (``detail``).
"""

from __future__ import annotations

import json
import math

import numpy as np

from sparsetrack import report
from sparsetrack.bench.server import trace_bins
from sparsetrack.review import (carried_segments, changed_trace, human_burst_bin, lengths_by_bin, reviewed_series,
                                trace_confidence)

from . import overlay
from .genotypes import curve_numbers
from .overlay import EMERGED
from .runfolder import RunFolder
from .units import Units

UNSURE = 0.5          # the model is less sure than this of a tube's length: worth a look
STALL_BINS = 15       # a tube that has not grown for this many bins before the end (or its loss) has stopped
STALL_MIN_PX = 8.0    # ...if it is at least this long
GROWTH_EPS = 0.25     # px per bin: less than this is standing still (as review.trace_confidence counts it)
# the order a grain's reasons are listed in (the first one sets the time the check list shows it at)
REASON_ORDER = ("lost", "tip_of", "two_tubes", "no_grain", "drawn", "unsure", "focus", "onset", "contact", "unfollowed", "coverage", "path",
                "short")


def by_bin(values: list, res: dict, fpb: int, n_bins: int) -> list:
    """A per-reading series of ``res`` (aligned with its length frames) by bin from 0: the first value before the
    reference bin, the last after the series end."""
    frames = (res.get("length") or {}).get("frames") or []
    if not values or not frames:
        return []
    start = int(frames[0]) // fpb
    out = [values[0]] * start + list(values[: max(n_bins - start, 0)])
    return out + [out[-1]] * (n_bins - len(out))


def by_bin_list(index: list, res: dict, fpb: int, n_bins: int) -> list:
    """A per-reading index series by bin (``by_bin``), -1 (the stored route) before and after the series."""
    out = by_bin(index, res, fpb, n_bins)
    frames = (res.get("length") or {}).get("frames") or []
    start = int(frames[0]) // fpb if frames else 0
    return [-1] * min(start, n_bins) + out[start:] if out else []


def _r(v, nd=1):
    return round(float(v), nd)


def stall_bin(L, last: int) -> int | None:
    """The bin a tube stopped growing at, if it then stood still for ``STALL_BINS`` bins or more before ``last``
    (its last observed bin): a real stop, a burst tip, or the reader losing the tube."""
    L = np.asarray(L[: last + 1], float)
    if len(L) < 2 or L[-1] < STALL_MIN_PX:
        return None
    grew = np.flatnonzero(np.diff(L) > GROWTH_EPS)
    if not len(grew):
        return None
    stop = int(grew[-1]) + 1
    return stop if last - stop >= STALL_BINS else None


# a model flag as a short phrase (None: not shown as a phrase) and in a sentence
PHRASES = {
    "reader": "read from the tube model", "shared_change_split": "shares growth with a neighbour",
    "drift_rejected": "not followed", "onset_at_focus_change": "onset at focus change",
    "onset_moved_to_front": "onset moved back", "onset_from_front": "onset from later growth",
    "seen_before_onset": "onset moved to when the tube was seen",
    "contact_censored": "reaches another grain", "no_grain": "no grain outline", "front_too_short": "too short for a tube",
    "degenerate_path": "no tube path found", "tube_map_without_onset": "growth but no onset",
    "second_attached_component": "a second growth touches it", "path_by_growth": "path chosen by growth",
    "flood_found_no_tube": "no tube found", "route_given": "path given", "grain_lost_after": "lost partway",
    "settled_from_bin": "settling at start", "touches": "touches {}", "tip_of": "on the tip of {}", "rotates": "turns {}",
    "tip_continued": "tip followed on {}", "onset_lookback": "onset moved back {} steps",
}


def flag_phrase(flag: str) -> str:
    name, _, arg = flag.partition(":")
    if name == "path_coverage":
        return f"growth off the tube ({100 * float(arg or 0):.0f}% on it)"
    if name == "rotates":
        arg = arg.replace("deg", "°")
    return PHRASES.get(name, flag.replace("_", " ")).format(arg)


FLAG_DETAIL = {
    "tip_of": "The reading jumped onto the end of another grain's tube: from then on it is most likely that tube, not "
              "this grain's.",
    "reader": "Its surroundings are crowded or noisy, so it was read with the tube model's help.",
    "shared_change_split": "Its growth runs into a neighbour's; what grew was split between them.",
    "drift_rejected": "The grain moved in a way that could not be followed; it was read at its first place.",
    "onset_at_focus_change": "The movie's focus changed then: the tube may have come out earlier, unseen.",
    "seen_before_onset": "The tube was seen leaving the grain before it was first read: the onset was moved back to then.",
    "onset_moved_to_front": "The onset was moved back to when the tube was first seen growing.",
    "onset_from_front": "No clear stub showed at first: the onset was read back from where the tube was later seen "
                        "growing.",
    "contact_censored": "The tube reaches another grain; its length stops there.",
    "no_grain": "No grain outline in the first frames: probably debris (Not a grain, X).",
    "front_too_short": "What grew never got longer than 8 px.",
    "degenerate_path": "No path for a tube could be traced from the grain.",
    "tube_map_without_onset": "Something grew next to the grain, but no tube was seen leaving it.",
    "second_attached_component": "Something else that grew touches the grain: a second tube, or a neighbour's.",
    "path_by_growth": "Several paths were possible; the one that grew most like a tube was kept.",
    "touches": "Its tube runs into a neighbour's: the length may include part of the other tube.",
    "rotates": "The grain and its tube turn during the movie.",
    "grain_lost_after": "It burst, drifted out of view or was swept off; its numbers are held from then.",
    "settled_from_bin": "The grain was still settling at the start and is read from later on.",
    "tip_continued": "The tube turned back along its grain; the reading followed it on.",
    "onset_lookback": "The onset was moved back to when the tube first showed at the grain.",
    "path_coverage": "Much of what grew round the grain is not on the tube drawn: the tube may curl or branch, or "
                     "another may be close.",
    "drawn_off_tube": "Most of the tube drawn then does not lie on a tube in the movie: the reading may have taken "
                      "another tube, or lost its own.",
}


class RunData:
    """One analysed movie, read from its run folder, with the review labels document if there is one."""

    def __init__(self, folder: RunFolder, doc: dict | None = None, model_doc: dict | None = None):
        self.folder = folder
        self.meta = folder.cache_meta()
        self.census = {g["id"]: g for g in json.loads((folder.cache / "grains.json").read_text())["grains"]}
        self.pred = json.loads(folder.predictions.read_text())
        self.fpb = int(self.pred.get("frames_per_bin") or self.meta["frames_per_bin"])
        self.n_bins = int(self.meta["n_bins"])
        self.ref_start = int(self.meta.get("ref_start", 0))
        movie = self.meta.get("movie") or {}
        self.width, self.height = int(movie.get("width", 0)), int(movie.get("height", 0))
        self.model = {g["id"]: g for g in self.pred.get("grains", [])}
        self.order = [g["id"] for g in self.pred.get("grains", [])]
        self.doc = doc
        self.model_doc = model_doc
        self.set_units(folder.load_setup())

    # ---- time and units --------------------------------------------------------------------
    def frame(self, b: int) -> int:
        return int(b) * self.fpb + self.fpb // 2

    def when(self, frame: float | None) -> str:
        """A source frame as a short time: ``143 min`` when the movie's duration is known, else ``frame 17250``."""
        if frame is None:
            return "-"
        m = self.units.minutes(frame)
        return f"{m:.0f} min" if m is not None else f"frame {int(frame)}"

    def when_range(self, after: float | None, by: float | None) -> str:
        """An onset interval: ``119-121 min`` (or ``frame 5250-5550``; ``by 121 min`` when only its end is known)."""
        if by is None:
            return "-"
        if after is None:
            return f"by {self.when(by)}"
        a, b = self.units.minutes(after), self.units.minutes(by)
        if a is None:
            return f"frame {int(after)}-{int(by)}"
        return f"{b:.0f} min" if round(a) == round(b) else f"{a:.0f}-{b:.0f} min"

    def time_of(self, b: int) -> str:
        """Where bin ``b`` is in the movie, in words: ``37 of 120 min`` (``frame 16,350 of 52,350``)."""
        m, end = self.units.minutes(self.frame(b)), self.units.minutes(self.frame(self.n_bins - 1))
        if m is not None:
            return f"{m:.0f} of {end:.0f} min"
        return f"frame {self.frame(b):,} of {self.frame(self.n_bins - 1):,}"

    def length_words(self, px: float | None) -> str:
        if px is None:
            return "-"
        return f"{self.units.length(px):.1f} {self.units.length_unit}"

    def set_units(self, setup: dict) -> None:
        self.setup = setup
        self.units = Units.from_setup(setup, self.folder.n_frames(), self.meta.get("zoom"))
        if not any(f.startswith("tip_of:") for res in self.model.values() for f in res.get("flags", [])):
            from sparsetrack.follow import shared_tips      # an analysis from before 0.12.0: looked for now
            for gid, (b, owner) in shared_tips(list(self.model.values()), self.meta).items():
                self.model[gid]["flags"] = [*self.model[gid].get("flags", []), f"tip_of:{owner}:{self.frame(b)}"]
        self._static = {gid: self._model_part(res) for gid, res in self.model.items()}

    # ---- the model's readings (fixed) -------------------------------------------------------
    def _model_part(self, res: dict) -> dict:
        fpb, nb = self.fpb, self.n_bins
        L = lengths_by_bin(res, fpb, nb)
        rot = by_bin(res.get("rotation_deg") or [], res, fpb, nb)
        drift = by_bin((res.get("drift") or {}).get("xy") or [], res, fpb, nb)
        status = res.get("status")
        fv = None
        if status == "emerged_within" and res.get("onset_frame") is not None:
            fv = int(res["onset_frame"]) // fpb
        elif status == "emerged_at_start":
            fv = int(((res.get("length") or {}).get("frames") or [0])[0]) // fpb
        conf = unsure = None
        if status in EMERGED and L.any():
            plan = trace_bins(fv if status == "emerged_within" else 0, nb) or [nb - 1]
            conf, unsure = min((trace_confidence(L, b), b) for b in plan)
        lost = lost_why = None
        if res.get("observed_until_frame") is not None and any(f.startswith("grain_lost") for f in res.get("flags", [])):
            lost = min(int(res["observed_until_frame"]) // fpb + 1, nb - 1)
            lost_why = res.get("lost_reason") or "gap"
        bend = None
        if res.get("bend") and res.get("path"):
            from sparsetrack import routes
            pts = np.asarray(res["path"], float)
            bend = {"step": float(res["bend"]["step_px"]), "rows": by_bin(res["bend"]["px10"], res, fpb, nb),
                    "s": routes.arc(pts), "n": routes.normals(pts)}
        own = None  # the flood's own routes for some bins
        if (res.get("path_by_bin") or {}).get("routes"):
            own = {"routes": res["path_by_bin"]["routes"], "index": by_bin_list(res["path_by_bin"]["index"], res, fpb, nb)}
        pivot = None
        if res.get("path"):
            exit_pivot = (self.pred.get("params") or {}).get("rot_pivot") == "exit" and res.get("exit_xy")
            pivot = res["exit_xy"] if exit_pivot else [res["x"], res["y"]]
        second = None   # a second tube from this grain, where the analysis' two screens found one (sparsetrack/two_tubes.py)
        st2 = res.get("second_tube") or {}
        if (st2.get("length") or {}).get("px"):
            second = {"by": st2.get("by"), "exit_deg": float(st2.get("exit_deg") or 0.0),
                      "from": int(st2.get("from_frame") or 0) // fpb, "final": float(st2.get("final_px") or 0.0),
                      "L": by_bin(st2["length"]["px"], res, fpb, nb), "routes": st2.get("routes") or {"bins": [], "xy": []}}
        flags = list(res.get("flags", []))
        cov = res.get("path_coverage")
        if cov is not None and cov < report.COVERAGE_MIN:
            flags.append(f"path_coverage:{cov:.2f}")
        return {"L": L, "rot": rot if any(abs(a) > 0.05 for a in rot) else None, "drift": drift or None, "bend": bend,
                "by_bin": own,
                "status": status, "fv": fv, "conf": conf, "unsure": unsure, "lost": lost, "lost_why": lost_why,
                "pivot": pivot, "flags": flags, "path": res.get("path") or [], "second": second,
                "rate": report.growth_rate([self.frame(b) for b in range(nb)], L) if status in EMERGED else None,
                "census": self.census.get(res["id"], {})}

    # ---- the review ---------------------------------------------------------------------------
    def label(self, gid: str) -> dict:
        return ((self.doc or {}).get("labels") or {}).get(gid) or {}

    def excluded(self, gid: str) -> str | None:
        g = ((self.doc or {}).get("grains") or {}).get(gid) or {}
        return (g.get("exclude_reason") or "other") if g.get("excluded") else None

    @staticmethod
    def human(rec: dict | None) -> bool:
        return bool(rec) and rec.get("review_origin", "human") == "human"

    def human_traces(self, gid: str) -> list[dict]:
        out = []
        for t in (self.label(gid).get("traces") or {}).values():
            if not self.human(t):
                continue
            pts = t.get("path_xy_view") or []
            rec = {"bin": int(t["bin"]), "state": t["state"], "L": _r(t.get("length_px") or 0.0, 2)}
            if t["state"] in ("full", "partial") and len(pts) >= 2:
                rec["pts"] = [[_r(x, 2), _r(y, 2)] for x, y in pts]
            out.append(rec)
        return sorted(out, key=lambda t: t["bin"])

    def review_state(self, gid: str, model_L) -> dict:
        """What a person has done with this grain: onset and lengths checked or changed, or excluded."""
        lab = self.label(gid)
        excl = self.excluded(gid)
        on = lab.get("onset") or {}
        mlab = ((self.model_doc or {}).get("labels") or {}).get(gid) or {}
        mon = mlab.get("onset") or {}
        onset = "model"
        if on and self.human(on):
            same = (on.get("verdict"), on.get("first_visible_bin")) == (mon.get("verdict"), mon.get("first_visible_bin"))
            onset = "checked" if same or not mon else "changed"  # without the model's proposal: no change to tell
        traces = lab.get("traces") or {}
        n_human = changed = 0
        for b, t in traces.items():
            if not self.human(t):
                continue
            n_human += 1
            model_t = (mlab.get("traces") or {}).get(str(b))
            if model_t is None:  # a time the model was not asked at: against its own reading there
                Lm = float(model_L[int(b)]) if int(b) < len(model_L) else 0.0
                model_t = {"state": "full" if Lm >= 2 else "no_tube", "length_px": Lm}
            changed += bool(changed_trace(t, model_t))
        open_ = sum(1 for t in traces.values() if not self.human(t))
        if excl:
            state = "excluded"
        elif onset == "changed" or changed:
            state = "corrected"
        elif onset == "checked" and not open_:
            state = "checked"
        elif onset != "model" or n_human:
            state = "partly checked"
        else:
            state = "model"
        return {"state": state, "onset": onset, "traces_checked": n_human, "traces_changed": changed,
                "traces_open": open_, "excluded": excl}

    # ---- one grain as the app shows it -----------------------------------------------------------
    def grain(self, gid: str) -> dict:
        res = self.model[gid]
        s = self._static[gid]
        nb = self.n_bins
        c = s["census"]
        lab = self.label(gid)
        on = lab.get("onset") or {}
        review = self.review_state(gid, s["L"])
        status, fv = s["status"], s["fv"]
        after = by = None
        if status == "emerged_within" and res.get("onset_interval"):
            after, by = res["onset_interval"]
        L = s["L"]
        lost, lost_why = s["lost"], s["lost_why"]
        human = self.human_traces(gid)
        if on and (self.human(on) or human):  # a person answered: the display follows the review
            status = on.get("verdict")
            fv = on.get("first_visible_bin") if status in EMERGED else None
            if status == "emerged_at_start":
                fv = 0
            after, by = on.get("last_absent_frame"), on.get("first_visible_frame")
            rv = reviewed_series(self.doc, gid, res)
            if rv is None:
                L = np.zeros(nb)
            else:
                L = np.asarray(rv["px"], float)
                L = np.r_[L, np.full(nb - len(L), L[-1] if len(L) else 0.0)]  # held after a burst
            burst = human_burst_bin(lab)
            if burst is not None:
                lost, lost_why = burst, "burst"
        last = lost - 1 if lost is not None else nb - 1
        stall = stall_bin(L, last) if status in EMERGED else None
        final = float(L[max(last, 0)]) if status in EMERGED else 0.0
        rate = s["rate"] if L is s["L"] else (report.growth_rate([self.frame(b) for b in range(nb)], L)
                                             if status in EMERGED else None)
        rec = {
            "id": gid, "x": _r(res["x"], 2), "y": _r(res["y"], 2), "r": _r(res.get("r") or c.get("r") or 12.0, 2),
            "isolated": bool(c.get("isolated", True)), "edge": bool(c.get("border")), "clump": int(c.get("clump_size") or 1),
            "status": status, "model_status": s["status"], "onset": fv, "model_onset": s["fv"],
            "onset_after": after, "onset_by": by,
            "L": [_r(v) for v in L], "path": s["path"], "pivot": s["pivot"], "rot": s["rot"], "drift": s["drift"],
            "bend": s["bend"], "by_bin": s["by_bin"],
            "human": human, "lost": lost, "lost_why": lost_why, "stall": stall,
            "conf": None if s["conf"] is None else _r(s["conf"], 3), "unsure": s["unsure"],
            "final": _r(final, 2), "rate": rate, "flags": s["flags"], "review": review, "excluded": review["excluded"],
        }
        if L is not s["L"]:
            rec["Lm"] = [_r(v) for v in s["L"]]
            carried = [{"from": q["from_bin"], "to": q["to_bin"], "bins": sorted(int(k) for k in q.get("routes") or {}),
                        "routes": {int(k): v for k, v in (q.get("routes") or {}).items()}}
                       for q in carried_segments(self.doc, gid)]
            if carried:
                rec["carried"] = carried
        # tubes from this grain: what a person said (2 toggles it), else two where both screens found a second one on a
        # grain on its own; what only one screen found is not counted, but kept to be looked at ("second_maybe")
        second = s.get("second")
        said = lab.get("tubes") if self.human(lab.get("tubes")) else None
        both = bool(second) and second["by"] == "both" and bool(c.get("isolated", True))
        rec["tubes"] = int(said["n"]) if said else (2 if both else 1)
        rec["tubes_by"] = "you" if said else "model"
        rec["second"] = second
        rec["second_maybe"] = bool(second) and not said and not both
        rec["check"] = self.reasons(rec, s)
        asked = any(r["code"] == "two_tubes" for r in rec["check"])
        rec["done"] = review["state"] != "model" and not asked
        if asked and review["state"] != "model":   # checked before a second tube was found: only that is left to answer
            rec["check"] = [r for r in rec["check"] if r["code"] == "two_tubes"]
        return rec

    def reasons(self, rec: dict, s: dict) -> list[dict]:
        """Why a person should look at this grain, most important first: a short phrase, a sentence of detail, and
        the time to look at."""
        flags = s["flags"]
        last = self.n_bins - 2
        onset_bin = rec["onset"] if rec["onset"] is not None else last
        out = []

        def add(code, text, detail, b):
            out.append({"code": code, "text": text, "detail": detail, "bin": int(max(0, min(b, self.n_bins - 1)))})

        has = lambda *names: [f for f in flags if f.startswith(names)]
        if s["lost"] is not None:
            add("lost", f"lost at {self.when(self.frame(s['lost']))}", FLAG_DETAIL["grain_lost_after"], s["lost"] - 1)
        if has("no_grain"):
            add("no_grain", "no grain rim", FLAG_DETAIL["no_grain"], self.ref_start)
        for f in has("tip_of:"):
            owner, _, fr = f.partition(":")[2].rpartition(":")
            add("tip_of", f"jumps to {owner}'s tip at {self.when(int(fr))}", FLAG_DETAIL["tip_of"], int(fr) // self.fpb)
        sec = rec.get("second")
        if sec and rec.get("tubes") == 2 and rec.get("tubes_by") == "model":
            at = next((b for b, v in enumerate(sec["L"]) if v >= min(20.0, 0.8 * sec["final"])), self.n_bins - 2)
            add("two_tubes", "two tubes?",
                f"A second tube leaves this grain from {self.when(self.frame(sec['from']))} and is "
                f"{self.length_words(sec['final'])} long at the end (drawn in violet). Enter confirms; 2 says it has one "
                f"tube only.", min(at + 5, self.n_bins - 2))
        for f in has("drawn_off_tube"):
            fr = int(f.partition(":")[2] or 0)
            add("drawn", f"drawn off the tube at {self.when(fr)}", FLAG_DETAIL["drawn_off_tube"], fr // self.fpb)
        if s["conf"] is not None and s["conf"] < UNSURE:
            Lu = float(s["L"][s["unsure"]])
            reading = f"reads {self.length_words(Lu)}" if Lu >= overlay.MIN_TUBE_PX else "reads no tube yet"
            add("unsure", "unsure length", f"At {self.when(self.frame(s['unsure']))} the model {reading}: its least sure "
                                           f"reading of this tube ({100 * s['conf']:.0f}% confidence).", s["unsure"])
        if has("onset_at_focus_change"):
            add("focus", "onset at focus change", FLAG_DETAIL["onset_at_focus_change"], onset_bin)
        for f in has("seen_before_onset", "onset_moved_to_front", "onset_from_front", "settled_from_bin"):
            add("onset", flag_phrase(f), FLAG_DETAIL[f.partition(":")[0]], onset_bin)
        for f in has("touches:", "shared_change_split", "contact_censored"):
            add("contact", flag_phrase(f), FLAG_DETAIL[f.partition(":")[0]], last)
        if has("drift_rejected"):
            add("unfollowed", "not followed", FLAG_DETAIL["drift_rejected"], last)
        for f in has("path_coverage"):
            add("coverage", flag_phrase(f), FLAG_DETAIL["path_coverage"], last)
        for f in has("degenerate_path", "tube_map_without_onset"):
            add("path", flag_phrase(f), FLAG_DETAIL[f], last)
        if has("front_too_short"):
            add("short", flag_phrase("front_too_short"), FLAG_DETAIL["front_too_short"], last)
        seen, uniq = set(), []
        for r in sorted(out, key=lambda r: REASON_ORDER.index(r["code"])):
            if r["text"] not in seen:
                seen.add(r["text"])
                uniq.append(r)
        return uniq

    def made(self) -> str:
        """When and with which SparseTrack the movie was analysed, in words (and whether this one is newer)."""
        import re
        import time as _time

        from sparsetrack import __version__
        m = re.search(r"\b(\d+\.\d+(?:\.\d+)?)\b", self.pred.get("method") or "")
        version = m.group(1) if m else ""
        when = ""
        try:
            when = _time.strftime("%-d %b %H:%M", _time.strptime(self.pred.get("created", "")[:19], "%Y-%m-%dT%H:%M:%S"))
        except ValueError:
            pass
        out = "Analysed" + (f" {when}" if when else "") + (f" with SparseTrack {version}" if version else "") + "."
        if version and version != __version__:
            out += f" Analyse Again (Movie menu) would use {__version__}."
        return out

    def notes(self, g: dict) -> list[str]:
        """What else the analysis found about a grain, as short phrases (its reasons to check aside)."""
        out = []
        shown = {r["text"] for r in g.get("check") or []}
        for f in g["flags"]:
            name, _, arg = f.partition(":")
            if name == "tip_continued":
                out.append(f"tube turns back along the grain (followed {arg.replace('px', '')} px on)")
            elif name == "tube_at_frame_edge":
                out.append("tube reaches the edge of the field")
            elif name == "second_attached_component" and flag_phrase(f) not in shown:
                out.append(flag_phrase(f))
        d = np.asarray(g["drift"] or [[0.0, 0.0]], float)
        moved = float(np.max(np.hypot(*(d - d[0]).T))) if len(d) else 0.0
        if moved >= 3.0:
            out.append(f"moved {self.length_words(moved)} and was followed")
        if g["lost"] is not None and g["lost_why"] == "frame":
            out.append("lost: it left the field")
        return out

    # ---- the whole movie -------------------------------------------------------------------------------
    def grains(self) -> list[dict]:
        return [self.grain(gid) for gid in self.order]

    def onset_intervals(self, grains: list[dict]) -> tuple[list[dict], list[tuple[float, float]], dict]:
        """The grains the germination curve is of (isolated, not excluded, readable), each one's onset as an interval
        in frames (germinated between; before the start: from -inf; not germinated: from when it was last seen to
        inf), and how many germinated, did not, or were lost before."""
        fpb = self.fpb
        first, end = self.frame(self.ref_start), self.frame(self.n_bins - 1)
        kept, iv, counts = [], [], {"germinated": 0, "not_germinated": 0, "lost_before": 0}
        for g in grains:
            if not g["isolated"] or g["excluded"] or g["status"] not in (*EMERGED, "no_emergence_by_end"):
                continue
            kept.append(g)
            if g["status"] == "emerged_within" and g["onset_by"] is not None:
                by = float(g["onset_by"])
                iv.append((float(g["onset_after"]) if g["onset_after"] is not None else by - fpb, by))
                counts["germinated"] += 1
            elif g["status"] in EMERGED:
                iv.append((-math.inf, float(first)))
                counts["germinated"] += 1
            else:
                until = self.frame(g["lost"] - 1) if g["lost"] is not None else end
                iv.append((float(until), math.inf))
                counts["lost_before" if g["lost"] is not None else "not_germinated"] += 1
        return kept, iv, counts

    def population(self, grains: list[dict]) -> dict:
        """The germination curve of the isolated grains as shown (reviewed onsets where a person answered):
        Turnbull's estimate for interval-censored onsets, by bin, with T50 (the time by which half had surely
        germinated) and the share germinated by the end."""
        nb, fpb = self.n_bins, self.fpb
        _, iv, counts = self.onset_intervals(grains)
        masses = report.turnbull(iv) if iv else []
        frames = np.array([self.frame(b) for b in range(nb)], float)
        certain = np.zeros(nb)
        possible = np.zeros(nb)
        for q, p, m in masses:
            certain += m * (p <= frames)
            possible += m * (q < frames)
        t50, share = curve_numbers(masses)
        return {"n": len(iv), "counts": counts, "certain": certain.round(4).tolist(),
                "possible": possible.round(4).tolist(), "t50_frame": t50,
                "t50_bin": None if t50 is None else int(t50) // fpb, "germinated_share": share}

    def events(self, grains: list[dict], population: dict) -> list[dict]:
        """What happened when (short phrases): germinations, grains lost partway, tubes that stopped growing, the
        grains to check (at the time the check list opens them), focus changes, T50."""
        out = []
        for g in grains:
            if g["excluded"]:
                continue
            gid = g["id"]
            n0 = len(out)
            if g["status"] == "emerged_within" and g["onset"] is not None:
                out.append({"kind": "germination", "bin": g["onset"], "gid": gid, "text": f"{gid} germinates"})
            if g["lost"] is not None:
                out.append({"kind": "lost", "bin": g["lost"], "gid": gid,
                            "text": f"{gid} {'burst' if g['lost_why'] == 'burst' else 'lost'}"})
            if g["stall"] is not None:
                out.append({"kind": "stall", "bin": g["stall"], "gid": gid, "text": f"{gid} stops growing"})
            if g["check"] and not g["done"]:  # where the check list opens it
                out.append({"kind": "check", "bin": g["check"][0]["bin"], "gid": gid,
                            "text": f"{gid} to check: {g['check'][0]['text']}"})
            counted = g["isolated"] and g["status"] != "unobservable"
            for ev in out[n0:]:
                ev["counted"] = counted
                if not counted:
                    ev["text"] += " (not counted)"
        for f in self.pred.get("focus_changes") or []:
            out.append({"kind": "focus", "bin": int(f["bin"]), "gid": None, "text": "focus change"})
        if population.get("t50_bin") is not None:
            out.append({"kind": "t50", "bin": population["t50_bin"], "gid": None, "text": "T50"})
        return sorted(out, key=lambda e: (e["bin"], e["kind"]))

    def checks(self, grains: list[dict]) -> list[dict]:
        """The check list: grains with reasons to look; not yet looked at first, isolated grains first, then those that
        jumped onto another tube's tip (``sparsetrack.follow.shared_tips``: 8 of 10 wrong), then the model's least
        sure first (the order that fixed the most readings soonest, runs/review_triage)."""
        items = [g for g in grains if g["check"] and not g["excluded"]]
        key = lambda g: (g["done"], not g["isolated"], not any(f.startswith("tip_of:") for f in g["flags"]),
                         not any(r["code"] == "two_tubes" for r in g["check"]), g["conf"] is None, g["conf"] if g["conf"] is not None else 1.0,
                         g["id"])
        return [{"gid": g["id"], "bin": g["check"][0]["bin"], "reasons": [r["text"] for r in g["check"]],
                 "details": [r["detail"] for r in g["check"]], "conf": g["conf"], "done": g["done"],
                 "isolated": g["isolated"]} for g in sorted(items, key=key)]

    def summary(self, grains: list[dict], population: dict) -> dict:
        iso = [g for g in grains if g["isolated"] and not g["excluded"] and g["status"] != "unobservable"]
        germ = [g for g in iso if g["status"] in EMERGED]
        rates = [g["rate"] for g in germ if g["rate"]]
        finals = [g["final"] for g in germ if g["final"] > 0]
        u = self.units
        rate = float(np.median(rates)) if rates else None
        lost = sum(1 for g in iso if g["lost"] is not None)
        share = population.get("germinated_share")  # the germination curve's end (grains lost before germinating
        share = len(germ) / max(len(iso), 1) if share is None else share  # count until they were lost)
        by_curve = abs(share - len(germ) / max(len(iso), 1)) > 0.005
        parts = [f"{len(iso)} grains" + (" counted" if len(iso) < len(grains) else ""),
                 f"{len(germ)} germinated ({100 * share:.0f}%{' by the curve' if by_curve else ''})"]
        if population.get("t50_frame") is not None:
            parts.append(f"T50 {self.when(population['t50_frame'])}")
        if rate is not None:
            parts.append(f"growth {u.rate(rate):.3g} {u.rate_unit}")
        if lost:
            parts.append(f"{lost} lost")
        two = sum(1 for g in germ if g.get("tubes") == 2)
        maybe = sum(1 for g in iso if g.get("second_maybe"))
        if two:
            parts.append(f"{two} with two tubes")
        live = [g for g in grains if not g["excluded"]]
        apart = sum(1 for g in live if not g["isolated"])
        unread = sum(1 for g in live if g["isolated"] and g["status"] == "unobservable")
        left_out = [f"{apart} in clumps or at the edge" if apart else "",
                    f"{unread} not readable" if unread else "",
                    f"{len(grains) - len(live)} excluded" if len(live) < len(grains) else ""]
        detail = (f"Counted: the {len(iso)} grains on their own (not in a clump or at the edge of the field), readable "
                  f"and not excluded. The germination numbers, the curve and T50 are of these.")
        if any(left_out):
            detail += f" Not counted: {', '.join(x for x in left_out if x)}."
        early = (population.get("counts") or {}).get("lost_before") or 0
        if early:
            detail += (f" The share germinated is where the germination curve ends: the {early} grain"
                       f"{'s' if early > 1 else ''} lost before germinating count{'' if early > 1 else 's'} only "
                       f"until lost, so it is not simply germinated over counted.")
        if rate is not None:
            detail += (" Growth: the median over the tubes of the length each gained between reaching 10% and 90% of "
                       "its final length, over that time.")
        out = {"two_tubes": two, "two_tubes_maybe": maybe, "n": len(iso), "germinated": len(germ), "share": share, "by_curve": by_curve,
                "t50_frame": population.get("t50_frame"),
                "median_rate": rate, "median_final": float(np.median(finals)) if finals else None, "tubes": len(rates),
                "lost": lost, "reviewed": sum(1 for g in grains if g["review"]["state"] != "model"),
                "grains": len(grains), "line": "  ·  ".join(parts), "detail": detail}
        out["ranges"] = self.ranges(grains, out)
        return out

    def ranges(self, grains: list[dict], summary: dict) -> dict[str, tuple[float, float]]:
        """Where the movie's numbers likely lie, given how wrong the model can be on the grains nobody has checked
        (``sparsetrack.error_bars``): {"t50": frames, "rate": px a frame, "final": px}, each (low, high). Empty while
        fewer than ten counted grains are checked, or when all are."""
        from sparsetrack import error_bars as eb
        counted = [g for g in grains if g["isolated"] and not g["excluded"] and g["status"] in (*EMERGED, "no_emergence_by_end")
                   and not (g["status"] not in EMERGED and g["lost"] is not None)]
        checked = [g["review"]["state"] in ("checked", "corrected") for g in counted]
        if sum(checked) < eb.MIN_CHECKED or all(checked):
            return {}
        fpb, nan = float(self.fpb), math.nan

        def values(g, status, final, rate, onset):
            up = status in EMERGED
            return (final if up and final else nan, rate * fpb if up and rate else nan,
                    eb.NEVER if not up else -1.0 if status == "emerged_at_start" or not onset else float(onset))
        shown = np.array([values(g, g["status"], g["final"], g["rate"], g["onset"]) for g in counted], float).T
        model = []
        for g in counted:
            s = self._static[g["id"]]
            last = (s["lost"] if s["lost"] is not None else self.n_bins) - 1
            model.append(values(g, s["status"], float(s["L"][max(last, 0)]), s["rate"], s["fv"]))
        model = np.array(model, float).T
        conf = [1.0 if g["conf"] is None else g["conf"] for g in counted]
        own = eb.errors(shown[0], model[0], shown[1], model[1], shown[2], model[2])
        own = {"conf": conf, **{q: np.where(checked, v, nan) for q, v in own.items()}}
        off = eb.ranges(dict(zip(eb.NUMBERS, shown)), conf, checked, own)
        out = {}
        for q, key, scale in (("t50", "t50_frame", fpb), ("rate", "median_rate", 1 / fpb), ("final", "median_final", 1.0)):
            if q in off and summary.get(key) is not None:
                out[q] = tuple(max(summary[key] + d * scale, 0.0) for d in off[q])
        return out

    def range_words(self, summary: dict) -> dict[str, str]:
        """``summary["ranges"]`` in the movie's units: {"t50": "115-150", ...}."""
        u, r = self.units, summary.get("ranges") or {}
        out = {}
        for q, unit, fmt in (("t50", u.time, "{:.0f}"), ("rate", u.rate, "{:.3g}"), ("final", u.length, "{:.1f}")):
            if q in r:
                lo, hi = (fmt.format(unit(v)) for v in r[q])
                out[q] = lo if lo == hi else f"{lo}-{hi}"
        return out

    def warnings(self) -> list[dict]:
        """Movie-level problems as short phrases (with the sentence as detail)."""
        isolated = {gid for gid, c in self.census.items() if c.get("isolated", True)}
        grains = [g for g in self.pred.get("grains", []) if g["id"] in isolated]
        out = []
        for f in self.pred.get("focus_changes") or []:
            when = self.when(f["frame"])
            out.append({"text": f"focus change at {when}", "bin": int(f["bin"]),
                        "detail": f"The movie's focus changed at {when}: tubes may look different from then on, and "
                                  f"onsets right at it are among the grains to check."})
        unfollowed = sum(1 for g in grains if "drift_rejected" in g.get("flags", []))
        lost = sum(1 for g in grains if any(f.startswith("grain_lost") for f in g.get("flags", [])))
        if grains and unfollowed / len(grains) > 0.25:
            out.append({"text": f"{unfollowed} of {len(grains)} grains not followed", "bin": None,
                        "detail": "Many grains moved in ways that could not be followed, so they were read where they "
                                  "first were: their tubes may be drawn off. Check a few."})
        if grains and lost / len(grains) > 0.25:
            out.append({"text": f"{lost} of {len(grains)} grains lost partway", "bin": None,
                        "detail": "Many grains burst, drifted out of view or were swept off: their numbers stop when "
                                  "they were lost."})
        jumped = sum(1 for g in grains if any(f.startswith("tip_of:") for f in g.get("flags", [])))
        if len(grains) >= 10 and jumped / len(grains) > 0.1:
            out.append({"text": f"crowded: {jumped} of {len(grains)} tubes confused", "bin": None,
                        "detail": "Tubes cross a lot here, and some readings have jumped onto another grain's tube. They are "
                                  "first in the checks."})
        seen = self.meta.get("keyframes_per_bin") or []
        if seen and float(np.median(seen)) < 8:
            out.append({"text": "few frames", "bin": None,
                        "detail": f"Only about {np.median(seen):.0f} full frames go into each time step (8 or more are wanted): the "
                                  f"pictures are noisy, and faint or young tubes will be missed more often. Record more often, or "
                                  f"save the movie with more keyframes."})
        zoom = float(self.meta.get("zoom") or 1.0)
        if not 0.4 <= zoom <= 2.5:
            out.append({"text": f"{'small' if zoom > 1 else 'large'} grains", "bin": None,
                        "detail": f"The grains are {'much smaller' if zoom > 1 else 'much larger'} in this movie than in the ones "
                                  f"TubeTracker was made on. Check the first readings closely."})
        return out

    def route(self, gid: str, b: int) -> tuple[list, bool]:
        """The route the tube is drawn along at bin ``b`` (``overlay.route_at``)."""
        return overlay.route_at(self.grain(gid), b)

    def drift_at(self, gid: str, b: int) -> tuple[float, float]:
        d = self._static[gid]["drift"]
        return (float(d[b][0]), float(d[b][1])) if d else (0.0, 0.0)
