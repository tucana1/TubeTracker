"""Synthetic benchmark movies with exact ground truth.

A synthetic movie reuses a real pre-germination field (the registered reference of a
prepared cache: real grains, real optics) and grows synthetic tubes from its grains:
a slow start then steady growth, a wandering heading, a real cross-section profile
(dark line or bright core with dark walls), contrast that matures after the front
passes, rigid rotation of some grain + tube pairs, drifting debris, slow illumination
change, random drift and a stage jump. Each rendered frame stands for one keyframe of
the real movies and is encoded as an intra frame with the real movies' x264 settings
(QP 30 floor, AQ on), then written with its truth in the benchmark-label format.

Time units in the synthetic movie are its own frames (= keyframes of the real movies);
``frames_per_bin`` 25 matches the real 300-frame bins.
"""

from __future__ import annotations

import json
import math
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree
from scipy.special import erfc

from . import stack
from .cli import registered_mean
from .video import FFMPEG

X264 = ("keyint=1:min-keyint=1:scenecut=0:bframes=0:ref=3:cabac=1:deblock=0,0:me=hex:subme=7:psy-rd=1.00,0.00:"
        "mixed-refs=1:merange=16:trellis=1:8x8dct=1:deadzone-inter=21:deadzone-intra=11:fast-pskip=1:"
        "chroma-qp-offset=-2:slices=4:sliced-threads=1:nr=0:qpmin=30:qpmax=50:qpstep=4:ipratio=1.40:"
        "pbratio=1.30:aq-mode=1:aq-strength=1.0:mbtree=0:qcomp=1.0:ratetol=1.0")


@dataclass
class SynthConfig:
    n_frames: int = 4382                 # = keyframes of the real sparse movie
    frames_per_bin: int = 25
    seed: int = 0
    noise_sigma: float = 4.5             # calibrated: keyframe temporal std 0.46 vs real 0.47
    p_germinate: float = 0.85
    onset_bins: tuple = (6.0, 115.0)     # physical onset, in bins
    rate_px_per_bin: tuple = (0.15, 1.0)
    lag_bins: tuple = (2.0, 12.0)        # slow start: growth at slow_factor x rate for this long
    slow_factor: float = 0.3
    curvature: float = 0.035             # heading random walk (rad per sqrt px)
    max_length: float = 160.0
    p_bright_core: float = 0.3
    amplitude: tuple = (0.9, 2.0)        # x the post-codec real profile: encoded tubes then match real ones
    maturation_bins: tuple = (0.0, 10.0)  # contrast reaches 63% this long after the front passes
    p_rotate: float = 0.3
    rotate_deg: float = 40.0
    n_debris: int = 5
    jump_px: tuple = (-10.5, -1.0)
    jump_bin: tuple = (40.0, 80.0)
    drift_sigma: float = 0.01            # px per frame random walk
    gain_amp: float = 0.02
    encode: bool = True                  # False writes a lossless (FFV1) movie: the no-codec control
    # realism options seen on the real sparse movie; all off in the v1 preset (see ``preset``)
    foreign_sources: bool = False        # clump / low-contrast grains grow tubes too (foreign material)
    p_free: float = 0.0                  # a tube ignores other grains and tubes (touches, crosses)
    p_curl: float = 0.0                  # a tube turns steadily (curls, can wrap round its grain)
    curl_rate: tuple = (0.03, 0.08)      # rad per px
    width: tuple = (1.0, 1.0)            # cross-section scale
    p_stop: float = 0.0                  # growth stops for good at a random time
    pauses: float = 0.0                  # mean number of growth pauses per tube
    pause_bins: tuple = (3.0, 15.0)
    rate_jitter: float = 0.0             # smooth multiplicative rate noise (log-sd)
    p_move: float = 0.0                  # a grain (with its tube) drifts rigidly after the reference bins
    move_px: tuple = (5.0, 30.0)
    p_dock: float = 0.0                  # a particle docks on the rim: a change that is not a tube
    p_evolve: float = 0.0                # a bright-cored tube starts as a dark line, turning bright-cored with age
    evolve_bins: tuple = (3.0, 15.0)
    p_anchor: float = 0.0                # a tube stuck to the substrate: its grain drifts, only the base bends
    anchor_px: tuple = (3.0, 10.0)
    bend_px: tuple = (8.0, 20.0)
    p_arrive: float = 0.0                # a grain still landing during the first bins (the census sees a blur)
    arrive_px: tuple = (20.0, 60.0)
    arrive_bins: tuple = (1.5, 5.0)
    p_sway: float = 0.0                  # the tube sways sideways over time (more further from its base)
    sway_px: tuple = (2.0, 8.0)
    sway_base_px: tuple = (15.0, 40.0)   # ...reaching full amplitude this far along
    tip_blur_px: float = 0.0             # optical blur of the tube's end (Gaussian sigma along the tube)
    p_stub: float = 0.0                  # a short fat tube that stops early
    stub_len: tuple = (8.0, 14.0)
    stub_width: tuple = (1.8, 2.5)
    # v6 realism, all off before v6. Young real tubes emerge as rounded bulbs (5-8 px across) and keep a
    # rounded tip; and near the rim the change is dominated by the grain itself: on both labelled movies
    # grains shift a median 0.2-0.5 px against the registered field, the focus changes field-wide by up to
    # ~1.5 px (Gaussian sigma, either way) and interiors change by a median 5-10% (up to ~50%) around
    # germination (measured 29 Sep 2026, prototypes/synth_v6/grainstats.py)
    tip_bulb: tuple = (0.0, 0.0)         # a: the tube widens towards its apex, w(s) = w (1 + a exp(-(L - s) / l))
    tip_bulb_px: tuple = (2.0, 4.0)      # l (px)
    tip_round: bool = False              # a closed, rounded apex (a dome) instead of a cut-off cross-section
    body_change: tuple = (0.0, 0.0)      # a germinating grain's interior contrast changes by +/- this share...
    body_bins: tuple = (10.0, 30.0)      # ...over this many bins,
    body_lead_bins: tuple = (-2.0, 4.0)  # ...starting this many bins after its onset (negative: before - real rims
                                         # change before a tube emerges)
    p_body: float = 0.8                  # share of germinating grains whose interior changes
    p_body_idle: float = 0.0             # share of the other grains whose interior changes, at a random time
    focus_px: float = 0.0                # field-wide focus drift: blur sigma (px) up to this, blurrier or sharper
    focus_grain_px: float = 0.0          # + each grain's own focus / halo drift, up to this
    focus_bins: float = 8.0              # smoothing of the focus wander (bins)
    focus_max_px: float = 2.0            # limit of the focus shift; beyond 2 px the halo change grows linearly
    jitter_px: tuple = (0.0, 0.0)        # each grain's own slow wander: largest excursion (px), log-uniform in this
    # more than one tube from a grain (prototypes/multi_tube), off by default. Second tubes are drawn from their own
    # generator after everything else: a scene with them is the scene without them (same seed) plus those tubes
    p_second: float = 0.0                # a scored grain with a tube grows a second one (its own onset, rate, look)...
    second_sep_deg: float = 60.0         # ...leaving the rim at least this far round it from the first tube's exit


# v6's realism options (their defaults switch them off). The grain's own change was calibrated on its size inside
# r + 3 px against the real movies at matched times since the reference (prototypes/synth_v6/crescent.py): movie 2's
# median grows from ~2 grey levels (first 30 bins) to ~10 (120-150 bins) and the dev movie's faster
V6_REALISM = dict(tip_bulb=(0.5, 1.2), tip_bulb_px=(2.0, 4.0), tip_round=True, body_change=(0.1, 0.25),
                  body_bins=(10.0, 30.0), body_lead_bins=(-30.0, 4.0), p_body=0.8, p_body_idle=0.3,
                  focus_px=3.0, focus_grain_px=1.2, focus_bins=4.0, focus_max_px=3.0, jitter_px=(0.3, 4.0))
_V6_DEFAULTS = {k: SynthConfig.__dataclass_fields__[k].default for k in V6_REALISM}
# options added after v6: like v6's, left out of a truth file's config while at their defaults (older truth files
# stay as they were)
_LATER_DEFAULTS = {k: SynthConfig.__dataclass_fields__[k].default for k in ("p_second", "second_sep_deg")}


def preset(name: str, **kw) -> SynthConfig:
    """``v1``: isolated clean tubes (the first benchmark). ``v2``: adds the failure classes seen
    on the real sparse movie - foreign tubes from clumps, touching and crossing tubes, curls,
    growth that pauses or stops, width changes, drifting grains and docking particles. ``v3``:
    also tubes that start dark and turn bright-cored, tubes stuck to the substrate while their
    grain drifts, grains still landing in the first bins, and short fat stubs. ``v4``: also
    sideways sway of the tube over time. ``v5``: v4 with the tube's end blurred like real tips. ``v6``: v5 with
    young tubes emerging as rounded bulbs and a grain body that changes (focus, sub-pixel wander, cytoplasm)."""
    if name == "v1":
        return SynthConfig(**kw)
    v2 = dict(foreign_sources=True, p_free=0.35, p_curl=0.25, width=(0.8, 1.3), p_stop=0.35, pauses=0.7,
              rate_jitter=0.25, p_move=0.2, p_dock=0.15)
    if name == "v2":
        return SynthConfig(**{**v2, **kw})
    v3 = {**v2, **dict(p_move=0.12, p_evolve=0.6, p_anchor=0.15, p_arrive=0.08, p_stub=0.08)}
    if name == "v3":  # + tubes whose look changes with age, tubes stuck to the substrate, landing grains, stubs
        return SynthConfig(**{**v3, **kw})
    if name == "v4":  # + sideways sway of the tube (measured on real tubes: 2-8 px against the end state)
        return SynthConfig(**{**v3, **dict(p_sway=0.7), **kw})
    if name == "v5":  # calibrated on the human benchmark: real fronts run ~2.9 px past the clicked apex,
        # so tips are blurred over ~2.5 px and barely mature (strong maturation would pull fronts back)
        return SynthConfig(**{**v3, **dict(p_sway=0.7, tip_blur_px=2.5, maturation_bins=(0.0, 3.0)), **kw})
    if name == "v6":  # v5 + bulbs and rounded tips, and the grain body's own change (V6_REALISM)
        return SynthConfig(**{**v3, **dict(p_sway=0.7, tip_blur_px=2.5, maturation_bins=(0.0, 3.0)), **V6_REALISM,
                              **kw})
    raise ValueError(f"unknown synthetic preset {name!r}")


def tube_profile(d: np.ndarray, bright: bool) -> np.ndarray:
    """Intensity change across a tube at distance ``d`` from its centreline (real-tube fits).

    These shapes were measured on the *encoded* real movies. The QP-30 codec passes
    strong thin structures almost intact but attenuates faint ones (measured transfer
    for a dark line: 50% at 5 grey levels, 64% at 10, 83% at 20, ~100% from 45; bright
    cores: 5% at 5, 62% at 10, ~97% from 30), so the pre-codec amplitudes are drawn at
    0.9-2x these shapes to make encoded synthetic tubes match the real ones.
    """
    if bright:  # bright core with dark walls (g033/g036-like)
        return 11.0 * np.exp(-d ** 2 / 2.0) - 14.0 * np.exp(-(np.abs(d) - 3.5) ** 2 / 1.28)
    return -23.0 * np.exp(-d ** 2 / 3.4) + 1.5 * np.exp(-(np.abs(d) - 4.2) ** 2 / 0.5)  # dark line (median)


# v6 tips: the widest a bulb gets (profile units: a dark line 3.1 px FWHM x w, a light core's walls at +/-3.5 w)
# and where the apex dome is centred, in tip widths behind the apex (a dark bulb's middle; a light-cored tip's
# wall wraps round ~1 px beyond the apex, as on real tips)
TIP_WIDTH_MAX = {False: 2.6, True: 1.25}
TIP_CAP = {False: 0.0, True: 2.5}
EDGE_IN = (2.5, 1.0)  # a v6 tube fades out between these depths inside the census circle (the grain's visible edge)
FOCUS_LEVELS = (0.5, 1.0, 1.5, 2.0)


def _focus_stack(img: np.ndarray) -> np.ndarray:
    """An image's change when it blurs by each of FOCUS_LEVELS (Gaussian sigma, px)."""
    img = np.asarray(img, np.float32)
    return np.stack([cv2.GaussianBlur(img, (0, 0), s) - img for s in FOCUS_LEVELS])


def _focus_delta(stack_: np.ndarray, sigma: float, limit: float = FOCUS_LEVELS[-1]) -> np.ndarray | float:
    """Change for a focus shift of ``sigma`` px: blurrier if > 0; sharper if < 0 (the mirror image, an unsharp
    mask), interpolated between the stack's levels; up to ``limit``, beyond the last level linearly extrapolated
    (a stronger halo change than a pure blur, as out-of-focus bright-field rims show)."""
    a = min(abs(float(sigma)), limit)
    if a < 1e-3:
        return 0.0
    if a > FOCUS_LEVELS[-1]:
        out = stack_[-1] * (a / FOCUS_LEVELS[-1])
        return out if sigma > 0 else -out
    i = int(np.searchsorted(FOCUS_LEVELS, a))  # FOCUS_LEVELS[i - 1] < a <= FOCUS_LEVELS[i]
    lo_s, lo = (0.0, 0.0) if i == 0 else (FOCUS_LEVELS[i - 1], stack_[i - 1])
    w = (a - lo_s) / (FOCUS_LEVELS[i] - lo_s)
    out = lo * (1.0 - w) + stack_[i] * w
    return out if sigma > 0 else -out


def _walk(rng, n: int, smooth: float, zero_at: float, dims: int = 1) -> np.ndarray:
    """Smooth random wander over n frames, zero at frame ``zero_at``, largest excursion 1."""
    pad = int(3 * smooth)
    w = np.cumsum(rng.normal(0, 1, (n + 2 * pad, dims)), axis=0)
    w = cv2.GaussianBlur(w.astype(np.float64), (1, 0), 0, sigmaY=smooth)[pad:pad + n]
    w = w - w[int(np.clip(zero_at, 0, n - 1))]
    w = w / (np.abs(w).max() + 1e-9)
    return w[:, 0] if dims == 1 else w


def _ramp(x: np.ndarray) -> np.ndarray:
    return 0.5 - 0.5 * np.cos(np.pi * np.clip(x, 0.0, 1.0))


@dataclass
class Tube:
    grain: dict
    onset: float                  # frame at which growth starts (physical emergence)
    rate: float                   # px per frame after the slow start
    lag: float                    # frames of slow start
    slow: float
    bright: bool
    amp: float
    tau: float                    # maturation time constant (frames)
    path: np.ndarray = field(default=None)       # (n, 2) centreline from the exit, 0.25 px steps
    rot: np.ndarray = field(default=None)        # rotation (deg) per frame, or None
    width: float = 1.0
    sched: np.ndarray = field(default=None)      # length per frame (pauses, stops, rate noise), or None
    move: np.ndarray = field(default=None)       # (n_frames, 2) grain displacement, or None
    scored: bool = True                          # False: a foreign-material source (clump grain...)
    info: dict = field(default_factory=dict)
    evolve_tau: float = 0.0                      # frames for a bright-cored tube to lose its young dark look
    anchor: np.ndarray = field(default=None)     # (n_frames, 2) grain drift for a tube stuck to the substrate
    bend: float = 0.0                            # ...only this much of its base follows the grain
    sway: np.ndarray = field(default=None)       # (n_frames,) sideways displacement at full amplitude (px)
    sway_base: float = 20.0
    bulb: float = 0.0                            # v6: extra width at the apex (x width), before TIP_WIDTH_MAX
    bulb_px: float = 3.0                         # ...fading over this far back from the apex
    second: bool = False                         # its grain's second tube (SynthConfig.p_second)
    _anchor_maps: dict = field(default_factory=dict)
    _sway_maps: dict = field(default_factory=dict)

    def swayed_maps(self, k: int, xx: np.ndarray, yy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(arclength, distance) maps of the tube displaced sideways, more so further from its base."""
        key = int(round(self.sway[k] * 4))  # 0.25 px steps
        if key not in self._sway_maps:
            s = np.arange(len(self.path)) * 0.25
            tang = np.gradient(self.path, axis=0)
            tang /= np.linalg.norm(tang, axis=1, keepdims=True) + 1e-9
            normal = np.stack([-tang[:, 1], tang[:, 0]], axis=1)
            w = np.clip(s / max(self.sway_base, 1e-6), 0.0, 1.0)[:, None]
            bent = self.path + w * normal * (key / 4.0)
            d, idx = cKDTree(bent).query(np.stack([xx.ravel(), yy.ravel()], 1))
            self._sway_maps[key] = ((idx * 0.25).reshape(xx.shape).astype(np.float32),
                                    d.reshape(xx.shape).astype(np.float32))
        return self._sway_maps[key]

    def anchored_maps(self, k: int, xx: np.ndarray, yy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(arclength, distance) maps of the tube with its base bent towards the drifted grain."""
        dx, dy = self.anchor[k]
        key = (int(round(dx * 2)), int(round(dy * 2)))
        if key not in self._anchor_maps:
            s = np.arange(len(self.path)) * 0.25
            w = np.clip(1.0 - s / max(self.bend, 1e-6), 0.0, 1.0)[:, None]
            bent = self.path + w * (np.array(key, np.float64) / 2.0)
            d, idx = cKDTree(bent).query(np.stack([xx.ravel(), yy.ravel()], 1))
            self._anchor_maps[key] = ((idx * 0.25).reshape(xx.shape).astype(np.float32),
                                      d.reshape(xx.shape).astype(np.float32))
        return self._anchor_maps[key]

    def length(self, t: np.ndarray) -> np.ndarray:
        cap = (len(self.path) - 1) * 0.25
        if self.sched is not None:
            return np.minimum(np.interp(t, np.arange(len(self.sched)), self.sched), cap)
        dt = np.clip(t - self.onset, 0.0, None)
        slow_part = np.minimum(dt, self.lag) * self.rate * self.slow
        fast_part = np.clip(dt - self.lag, 0.0, None) * self.rate
        return np.minimum(slow_part + fast_part, cap)

    def birth(self, s: np.ndarray) -> np.ndarray:
        """Frame at which the front reached arclength s (inverse of length)."""
        if self.sched is not None:
            return np.maximum(np.searchsorted(self.sched, s, side="left").astype(np.float64), self.onset)
        s_slow = self.lag * self.rate * self.slow
        return np.where(s <= s_slow, self.onset + s / (self.rate * self.slow),
                        self.onset + self.lag + (s - s_slow) / self.rate)


def _schedule(rng, cfg: SynthConfig, onset: float, rate: float, lag: float) -> np.ndarray:
    """Length per frame: slow start, then growth with smooth rate noise, pauses and maybe a stop."""
    n, fpb = cfg.n_frames, cfg.frames_per_bin
    k = np.arange(n, dtype=np.float64)
    r = np.where(k >= onset, rate, 0.0)
    r[(k >= onset) & (k < onset + lag)] *= cfg.slow_factor
    if cfg.rate_jitter > 0:
        noise = cv2.GaussianBlur(rng.normal(0, 1, (1, n)), (0, 0), 10 * fpb).ravel()
        r *= np.exp(cfg.rate_jitter * noise / (noise.std() + 1e-9))
    for _ in range(rng.poisson(cfg.pauses)):
        start = int(rng.uniform(onset + lag, n))
        r[start:start + int(rng.uniform(*cfg.pause_bins) * fpb)] = 0.0
    if rng.random() < cfg.p_stop:
        r[int(rng.uniform(onset + lag + 10 * fpb, n + 60 * fpb)):] = 0.0
    return np.cumsum(r)


def _trajectory(rng, cfg: SynthConfig, max_px: float) -> np.ndarray:
    """Smooth random drift, zero through the reference bins, scaled to max_px."""
    n, fpb = cfg.n_frames, cfg.frames_per_bin
    start = int(rng.uniform(5 * fpb, 0.7 * n))
    w = cv2.GaussianBlur(np.cumsum(rng.normal(0, 1, (n, 2)), axis=0).astype(np.float64), (1, 0), 0,
                         sigmaY=8 * fpb)
    w = w - w[start]
    w[:start] = 0.0
    return w / (np.abs(np.hypot(*w.T)).max() + 1e-9) * max_px


def _arrival(rng, cfg: SynthConfig) -> np.ndarray:
    """A grain gliding in and landing (decelerating) within the first bins; still afterwards."""
    n, fpb = cfg.n_frames, cfg.frames_per_bin
    land = rng.uniform(*cfg.arrive_bins) * fpb
    a = rng.uniform(0, 2 * np.pi)
    d0 = rng.uniform(*cfg.arrive_px) * np.array([math.cos(a), math.sin(a)])
    k = np.arange(n, dtype=np.float64)
    return d0[None, :] * (np.clip(1.0 - k / land, 0.0, None) ** 2)[:, None]


def _paste(img: np.ndarray, sprite: np.ndarray, alpha: np.ndarray, x0: float, y0: float,
           interp: int = cv2.INTER_LINEAR) -> None:
    """Alpha-blend ``sprite`` into ``img`` with its top-left corner at subpixel (x0, y0)."""
    ix, iy = int(math.floor(x0)), int(math.floor(y0))
    m = np.float32([[1, 0, x0 - ix], [0, 1, y0 - iy]])
    hs, ws = sprite.shape
    sp = cv2.warpAffine(sprite, m, (ws + 1, hs + 1), flags=interp, borderMode=cv2.BORDER_REPLICATE)
    al = cv2.warpAffine(alpha, m, (ws + 1, hs + 1), flags=cv2.INTER_LINEAR, borderValue=0)
    h, w = img.shape
    x_a, y_a, x_b, y_b = max(ix, 0), max(iy, 0), min(ix + ws + 1, w), min(iy + hs + 1, h)
    if x_b <= x_a or y_b <= y_a:
        return
    sp, al = sp[y_a - iy:y_b - iy, x_a - ix:x_b - ix], al[y_a - iy:y_b - iy, x_a - ix:x_b - ix]
    img[y_a:y_b, x_a:x_b] = img[y_a:y_b, x_a:x_b] * (1 - al) + sp * al


def _sprite(background: np.ndarray, g: dict, rim: float = 5.0) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Grain cut-out (with its dark rim) and a feathered alpha disc; returns sprite, alpha, x0, y0."""
    half = int(math.ceil(g["r"] + rim + 3))
    x0, y0 = int(round(g["x"])) - half, int(round(g["y"])) - half
    h, w = background.shape
    xa, ya = max(x0, 0), max(y0, 0)
    sprite = np.full((2 * half, 2 * half), float(np.median(background)), np.float32)
    sub = background[ya:min(y0 + 2 * half, h), xa:min(x0 + 2 * half, w)]
    sprite[ya - y0:ya - y0 + sub.shape[0], xa - x0:xa - x0 + sub.shape[1]] = sub
    yy, xx = np.mgrid[0:2 * half, 0:2 * half].astype(np.float32)
    d = np.hypot(xx + x0 - g["x"], yy + y0 - g["y"])
    alpha = np.clip((g["r"] + rim - d) / 2.5, 0.0, 1.0).astype(np.float32)
    return sprite, alpha, float(x0), float(y0)


def _grow_path(rng, g: dict, obstacles: list[tuple[float, float, float]], lines: list[np.ndarray],
               max_len: float, shape: tuple[int, int], curvature: float, tries: int = 40, turn: float = 0.0,
               free: bool = False, exit_range: tuple[float, float] | None = None) -> np.ndarray:
    """Centreline from a random exit on the grain rim, avoiding other grains, tubes and the border.

    ``turn`` (rad per px) makes it curl (it then also avoids itself); a ``free`` tube ignores
    other grains and tubes. Keeps the longest of up to ``tries`` attempts; stops early once
    one reaches max_len. ``exit_range``: the exit's angle (rad) is drawn from this interval instead of the
    whole rim (a second tube keeps clear of the first one's exit).
    """
    h, w = shape
    best = np.zeros((0, 2))
    for _ in range(tries):
        a = rng.uniform(0, 2 * np.pi) if exit_range is None else rng.uniform(*exit_range)
        pts = [np.array([g["x"] + g["r"] * np.cos(a), g["y"] + g["r"] * np.sin(a)])]
        heading = a + rng.normal(0, 0.25)
        for _ in range(int(max_len / 0.25)):
            heading += rng.normal(0, curvature * 0.5) + turn * 0.25
            nxt = pts[-1] + 0.25 * np.array([np.cos(heading), np.sin(heading)])
            if np.hypot(nxt[0] - g["x"], nxt[1] - g["y"]) < g["r"] - 0.25:
                heading += 0.3 if turn >= 0 else -0.3  # steer away from its own grain
                continue
            if not (8 < nxt[0] < w - 8 and 8 < nxt[1] < h - 8):
                break
            if not free and any(np.hypot(nxt[0] - ox, nxt[1] - oy) < orr + 7 for ox, oy, orr in obstacles):
                break
            if not free and lines and len(pts) % 8 == 0 and any(np.min(np.hypot(*(ln - nxt).T)) < 9 for ln in lines):
                break
            if turn and len(pts) > 120 and len(pts) % 8 == 0 and np.min(np.hypot(*(np.array(pts[:-100]) - nxt).T)) < 6:
                break  # a curl does not run over itself
            pts.append(nxt)
        if len(pts) > len(best):
            best = np.array(pts)
        if (len(best) - 1) * 0.25 >= 0.95 * max_len:
            break
    return best


class Scene:
    def __init__(self, cache_dir: str | Path, cfg: SynthConfig):
        self.cfg = cfg
        bins, meta = stack.load(cache_dir)
        rs = int(meta.get("ref_start", 0))
        self.background = registered_mean(bins, meta["shifts"], [rs, rs + 1, rs + 2]).astype(np.float32)
        self.h, self.w = self.background.shape
        census = json.loads((Path(cache_dir) / "grains.json").read_text())["grains"]
        rng = np.random.default_rng(cfg.seed)
        self.rng = rng
        grains = [g for g in census if g["isolated"] and g.get("ring_contrast", 0) >= 20]
        scored = {g["id"] for g in grains}
        sources = grains + ([g for g in census if g["id"] not in scored and not g.get("border")]
                            if cfg.foreign_sources else [])
        obstacles = [(g["x"], g["y"], g["r"]) for g in census]
        fpb = cfg.frames_per_bin
        self.tubes: list[Tube] = []
        self.controls: list[dict] = []
        lines: list[np.ndarray] = []
        varied = cfg.p_stop > 0 or cfg.pauses > 0 or cfg.rate_jitter > 0
        for g in sources:
            is_scored = g["id"] in scored
            if rng.random() > cfg.p_germinate:
                if is_scored:
                    self.controls.append(g)
                continue
            onset = rng.uniform(*cfg.onset_bins) * fpb
            rate = rng.uniform(*cfg.rate_px_per_bin) / fpb
            remaining = cfg.n_frames - onset
            free = cfg.p_free > 0 and rng.random() < cfg.p_free
            turn = (rng.uniform(*cfg.curl_rate) * rng.choice([-1.0, 1.0])
                    if cfg.p_curl > 0 and rng.random() < cfg.p_curl else 0.0)
            sched, lag = None, None
            if varied:
                lag = rng.uniform(*cfg.lag_bins) * fpb
                sched = _schedule(rng, cfg, onset, rate, lag)
                max_len = min(cfg.max_length, float(sched[-1]) + 6)
            else:
                max_len = min(cfg.max_length, rate * remaining + 6)
            others = [o for o in obstacles if (o[0], o[1]) != (g["x"], g["y"])]
            path = _grow_path(rng, g, others, lines, max_len, (self.h, self.w), cfg.curvature, turn=turn, free=free)
            if len(path) < 8:
                if is_scored:
                    self.controls.append(g)
                continue
            lines.append(path[::4])
            t = Tube(grain=g, onset=onset, rate=rate, lag=lag if lag is not None else rng.uniform(*cfg.lag_bins) * fpb,
                     slow=cfg.slow_factor, bright=bool(rng.random() < cfg.p_bright_core),
                     amp=float(rng.uniform(*cfg.amplitude)), tau=float(rng.uniform(*cfg.maturation_bins) * fpb),
                     path=path, sched=sched, scored=is_scored)
            if cfg.width != (1.0, 1.0):
                t.width = float(rng.uniform(*cfg.width))
            t.info = {"free": free, "curl_rad_per_px": round(float(turn), 4)}
            if cfg.p_stub > 0 and t.sched is not None and rng.random() < cfg.p_stub:
                stop = float(rng.uniform(*cfg.stub_len))
                t.sched = np.minimum(t.sched, stop)
                t.width = float(rng.uniform(*cfg.stub_width))
                t.path = t.path[:int(stop / 0.25) + 2]
                t.info["stub"] = True
            if cfg.p_evolve > 0 and t.bright and rng.random() < cfg.p_evolve:
                t.evolve_tau = float(rng.uniform(*cfg.evolve_bins) * fpb)
                t.info["evolves"] = True
            if cfg.p_sway > 0 and rng.random() < cfg.p_sway:
                walk = cv2.GaussianBlur(np.cumsum(rng.normal(0, 1, cfg.n_frames)).reshape(1, -1), (0, 0),
                                        15 * fpb).ravel()
                walk -= walk[-1]  # no sway at the end: the traced end state
                t.sway = walk / (np.abs(walk).max() + 1e-9) * rng.uniform(*cfg.sway_px)
                t.sway_base = float(rng.uniform(*cfg.sway_base_px))
                t.info["sways_px"] = round(float(np.abs(t.sway).max()), 2)
            if rng.random() < cfg.p_rotate:
                steps = rng.normal(0, 1, cfg.n_frames).cumsum()
                steps = cv2.GaussianBlur(steps.reshape(1, -1), (0, 0), 200).ravel()
                steps -= steps[-1]  # rotation is 0 at the end, like the traced end state
                t.rot = steps / (np.abs(steps).max() + 1e-9) * rng.uniform(10, cfg.rotate_deg)
            self.tubes.append(t)
        # drifting grains (scored ones, with their tubes) and particles docking on rims
        self.moves: dict[str, np.ndarray] = {}
        self.sprites: dict[str, tuple] = {}
        self.docks: list[tuple] = []
        original = self.background.copy()
        self.anchored: set[str] = set()
        self.arriving: set[str] = set()
        if cfg.p_move > 0 or cfg.p_anchor > 0 or cfg.p_arrive > 0:
            hole = np.zeros((self.h, self.w), np.uint8)
            for g in grains:
                if cfg.p_move > 0 and rng.random() < cfg.p_move:
                    self.moves[g["id"]] = _trajectory(rng, cfg, rng.uniform(*cfg.move_px))
                elif cfg.p_anchor > 0 and rng.random() < cfg.p_anchor:
                    self.moves[g["id"]] = _trajectory(rng, cfg, rng.uniform(*cfg.anchor_px))
                    self.anchored.add(g["id"])
                elif cfg.p_arrive > 0 and rng.random() < cfg.p_arrive:
                    self.moves[g["id"]] = _arrival(rng, cfg)
                    self.arriving.add(g["id"])
                else:
                    continue
                self.sprites[g["id"]] = _sprite(original, g)
                cv2.circle(hole, (int(round(g["x"])), int(round(g["y"]))), int(math.ceil(g["r"] + 6)), 255, -1)
            if self.moves:
                u8 = np.clip(np.round(original), 0, 255).astype(np.uint8)
                filled = cv2.inpaint(u8, hole, 9, cv2.INPAINT_TELEA).astype(np.float32)
                self.background = np.where(hole > 0, filled, original).astype(np.float32)
        if cfg.p_dock > 0:
            exits = {t.grain["id"]: math.atan2(t.path[0, 1] - t.grain["y"], t.path[0, 0] - t.grain["x"])
                     for t in self.tubes}
            donors = [g for g in census if g.get("ring_contrast", 0) >= 20]
            for g in grains:
                if rng.random() >= cfg.p_dock:
                    continue
                phi = rng.uniform(0, 2 * np.pi)
                if g["id"] in exits:  # keep clear of the tube exit, so the truth stays unambiguous
                    phi = exits[g["id"]] + np.pi + rng.uniform(-2.0, 2.0)
                rad = float(rng.uniform(3.0, 6.5))
                donor = donors[int(rng.integers(len(donors)))]
                sp, al, _, _ = _sprite(original, donor, rim=3.0)
                scale = rad / donor["r"]
                size = max(4, int(round(sp.shape[0] * scale)))
                sp = cv2.resize(sp, (size, size), interpolation=cv2.INTER_AREA)
                al = cv2.resize(al, (size, size), interpolation=cv2.INTER_AREA)
                start = float(rng.uniform(5 * fpb, cfg.n_frames * 0.9))
                self.docks.append((g, phi, rad, sp, al, start))
        for t in self.tubes:
            if t.sway is not None and (t.rot is not None or t.grain["id"] in self.moves):
                t.sway = None  # sway is rendered only on tubes that neither rotate nor drift
                t.info.pop("sways_px", None)
            if t.grain["id"] in self.anchored:
                t.anchor, t.bend, t.rot = self.moves[t.grain["id"]], float(rng.uniform(*cfg.bend_px)), None
                t.info["anchored"] = True
            else:
                t.move = self.moves.get(t.grain["id"])
            if t.grain["id"] in self.arriving:
                t.info["arriving"] = True
        if cfg.p_second > 0:  # second tubes, from their own generator: nothing above or below is drawn differently
            self._second_tubes(obstacles, lines, varied)
        # v6 draws come from their own generator: the scene above (and its noise) is v5's for the same seed
        v6 = any(getattr(cfg, k) != v for k, v in _V6_DEFAULTS.items())
        rng6 = np.random.default_rng([cfg.seed, 6]) if v6 else None
        if cfg.tip_bulb[1] > 0:
            for t in self.tubes:
                if t.second:  # drawn with the tube (_second_tubes)
                    continue
                t.bulb = float(rng6.uniform(*cfg.tip_bulb))
                t.bulb_px = float(rng6.uniform(*cfg.tip_bulb_px))
                t.info["bulb"] = round(t.bulb, 3)
        # per-tube lookup maps in the grain frame: nearest centreline arclength and distance
        self.maps = []
        for t in self.tubes:
            pad = 8 + (max(0, int(math.ceil(6 * t.width * (1 + t.bulb) - 8))) if t.bulb > 0 else 0)
            lo = np.floor(t.path.min(axis=0) - pad).astype(int)
            hi = np.ceil(t.path.max(axis=0) + pad).astype(int)
            gx, gy = t.grain["x"], t.grain["y"]
            if t.rot is not None:  # a rotating tube sweeps a disc around its grain
                reach = float(np.max(np.hypot(t.path[:, 0] - gx, t.path[:, 1] - gy))) + pad
                lo = np.floor([gx - reach, gy - reach]).astype(int)
                hi = np.ceil([gx + reach, gy + reach]).astype(int)
            drift = t.move if t.move is not None else t.anchor
            if drift is not None:  # ...and a drifting one wherever its grain goes
                m = int(math.ceil(np.abs(drift).max())) + 2
                lo, hi = lo - m, hi + m
            if t.sway is not None:
                m = int(math.ceil(np.abs(t.sway).max())) + 2
                lo, hi = lo - m, hi + m
            lo = np.maximum(lo, 0)
            hi = np.minimum(hi, [self.w - 1, self.h - 1])
            yy, xx = np.mgrid[lo[1]:hi[1] + 1, lo[0]:hi[0] + 1].astype(np.float32)
            tree = cKDTree(t.path)
            d, idx = tree.query(np.stack([xx.ravel(), yy.ravel()], 1))
            s = (idx * 0.25).reshape(xx.shape).astype(np.float32)
            d = d.reshape(xx.shape).astype(np.float32)
            self.maps.append((lo, hi, xx, yy, s, d))
        # debris blobs: straight drifting paths over a window of frames
        self.debris = []
        for _ in range(cfg.n_debris):
            start = rng.uniform(0, cfg.n_frames * 0.9)
            dur = rng.uniform(20, 60) * fpb / 25 * 25
            p0 = rng.uniform([50, 50], [self.w - 50, self.h - 50])
            v = rng.normal(0, 1, 2)
            v = v / np.linalg.norm(v) * rng.uniform(150, 300) / dur
            self.debris.append((start, dur, p0, v, rng.uniform(7, 14), rng.uniform(10, 25)))
        jb = rng.uniform(*cfg.jump_bin) * fpb
        drift = np.cumsum(rng.normal(0, cfg.drift_sigma, (cfg.n_frames, 2)), axis=0)
        drift[int(jb):] += cfg.jump_px
        self.drift = drift
        self.gain = 1.0 + cfg.gain_amp * np.sin(np.linspace(0, rng.uniform(1, 3) * np.pi, cfg.n_frames))
        self.focus, self.bg_focus = None, None     # v6: field-wide focus shift per frame (px), background's stack
        self.dyn: dict[str, dict] = {}              # v6: each grain's own change (focus, wander, interior)
        self.dsprites: dict[str, tuple] = {}        # v6: sprites of the grains that do not drift
        if v6 and (cfg.body_change[1] > 0 or cfg.focus_px > 0 or cfg.focus_grain_px > 0 or cfg.jitter_px[1] > 0):
            self._grain_dynamics(rng6, census, original)

    def _second_tubes(self, obstacles: list[tuple[float, float, float]], lines: list[np.ndarray], varied: bool) -> None:
        """``cfg.p_second``: a scored grain with a tube grows a second one from another place of its rim, with its
        own onset, rate, slow start and contrast (and, where the preset has them, pauses, a stop, a curl, sway, a
        look that changes with age; light-cored or dark as the first). It leaves the rim at least ``second_sep_deg``
        round it from the first tube's exit and 40 degrees from a particle docked on the grain, keeps clear of every
        other tube and grain (it is never ``free``; a grain with no room for one keeps one tube), and turns, drifts
        or bends with its grain exactly as the first tube does. All of it is drawn from a generator of its own after
        the rest of the scene: grains, first tubes, debris, drift and noise are those of the scene without second
        tubes. The new tubes are appended to ``self.tubes`` (``Tube.second``), after every first tube."""
        cfg, fpb = self.cfg, self.cfg.frames_per_bin
        rng = np.random.default_rng([cfg.seed, 7])
        sep, clear = math.radians(cfg.second_sep_deg), math.radians(40.0)
        docked: dict[str, list[float]] = {}
        for g, phi, *_ in self.docks:
            docked.setdefault(g["id"], []).append(float(phi))
        added = []
        for t in list(self.tubes):
            if not t.scored or rng.random() >= cfg.p_second:
                continue
            g = t.grain
            a1 = math.atan2(t.path[0, 1] - g["y"], t.path[0, 0] - g["x"])
            free_rim = [(a1 + sep, a1 + 2 * np.pi - sep)]  # the rim left for a second exit, as intervals from a1 on
            for phi in docked.get(g["id"], []):
                u = a1 + (phi - a1) % (2 * np.pi)
                free_rim = [(lo, hi) for a, b in free_rim for lo, hi in ((a, min(b, u - clear)), (max(a, u + clear), b))
                            if hi - lo > 1e-3]
            if not free_rim:
                continue
            spans = np.array([hi - lo for lo, hi in free_rim])
            exit_range = free_rim[int(rng.choice(len(free_rim), p=spans / spans.sum()))]
            onset = rng.uniform(*cfg.onset_bins) * fpb
            rate = rng.uniform(*cfg.rate_px_per_bin) / fpb
            lag = rng.uniform(*cfg.lag_bins) * fpb
            turn = (rng.uniform(*cfg.curl_rate) * rng.choice([-1.0, 1.0])
                    if cfg.p_curl > 0 and rng.random() < cfg.p_curl else 0.0)
            sched = _schedule(rng, cfg, onset, rate, lag) if varied else None
            max_len = min(cfg.max_length, (float(sched[-1]) if varied else rate * (cfg.n_frames - onset)) + 6)
            others = [o for o in obstacles if (o[0], o[1]) != (g["x"], g["y"])]
            path = _grow_path(rng, g, others, lines, max_len, (self.h, self.w), cfg.curvature, turn=turn,
                              exit_range=exit_range)
            if len(path) < 8:
                continue
            lines.append(path[::4])
            t2 = Tube(grain=g, onset=onset, rate=rate, lag=lag, slow=cfg.slow_factor, bright=t.bright,
                      amp=float(rng.uniform(*cfg.amplitude)), tau=float(rng.uniform(*cfg.maturation_bins) * fpb),
                      path=path, sched=sched, scored=True, second=True)
            if cfg.width != (1.0, 1.0):
                t2.width = float(rng.uniform(*cfg.width))
            t2.info = {"free": False, "curl_rad_per_px": round(float(turn), 4)}
            if cfg.p_evolve > 0 and t2.bright and rng.random() < cfg.p_evolve:
                t2.evolve_tau = float(rng.uniform(*cfg.evolve_bins) * fpb)
                t2.info["evolves"] = True
            if g["id"] in self.anchored:  # with its grain, as the first tube: bent at its base, drifting or turning
                t2.anchor, t2.bend = t.anchor, float(rng.uniform(*cfg.bend_px))
                t2.info["anchored"] = True
            else:
                t2.rot, t2.move = t.rot, t.move
            if g["id"] in self.arriving:
                t2.info["arriving"] = True
            if cfg.p_sway > 0 and rng.random() < cfg.p_sway and t2.rot is None and g["id"] not in self.moves:
                walk = cv2.GaussianBlur(np.cumsum(rng.normal(0, 1, cfg.n_frames)).reshape(1, -1), (0, 0),
                                        15 * fpb).ravel()
                walk -= walk[-1]
                t2.sway = walk / (np.abs(walk).max() + 1e-9) * rng.uniform(*cfg.sway_px)
                t2.sway_base = float(rng.uniform(*cfg.sway_base_px))
                t2.info["sways_px"] = round(float(np.abs(t2.sway).max()), 2)
            if cfg.tip_bulb[1] > 0:
                t2.bulb = float(rng.uniform(*cfg.tip_bulb))
                t2.bulb_px = float(rng.uniform(*cfg.tip_bulb_px))
                t2.info["bulb"] = round(t2.bulb, 3)
            added.append(t2)
        self.tubes += added

    def _grain_dynamics(self, rng, census: list[dict], original: np.ndarray) -> None:
        """v6: every grain becomes a sprite whose focus, position (sub-pixel) and interior change over time,
        relative to the reference bins: rim rings and crescents, and cytoplasm moving at germination."""
        cfg, n, fpb = self.cfg, self.cfg.n_frames, self.cfg.frames_per_bin
        ref = 1.5 * fpb  # the reference bins' centre: no change there
        k = np.arange(n, dtype=np.float64)
        if cfg.focus_px > 0:  # a slow wander, and in half the movies a refocus step
            phi = _walk(rng, n, cfg.focus_bins * fpb, ref) * rng.uniform(0.3, 1.0) * cfg.focus_px
            if rng.random() < 0.5:
                k0 = rng.uniform(0.1, 0.8) * n
                phi = phi + rng.uniform(-1.0, 1.0) * cfg.focus_px / (1.0 + np.exp(-(k - k0) / (0.5 * fpb)))
            self.focus = np.clip(phi - phi[int(ref)], -cfg.focus_max_px, cfg.focus_max_px)
        first = {}  # grain -> (onset, exit angle) of its first tube
        for t in self.tubes:
            if t.second:  # the grain's own change goes with its first tube, as in the scene without second tubes
                continue
            a = math.atan2(t.path[0, 1] - t.grain["y"], t.path[0, 0] - t.grain["x"])
            if t.grain["id"] not in first or t.onset < first[t.grain["id"]][0]:
                first[t.grain["id"]] = (t.onset, a)
        # grains whose sprites overlap share one wander (a clump moves as one)
        parent = {g["id"]: g["id"] for g in census}

        def root(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i
        for i, g in enumerate(census):
            for o in census[i + 1:]:
                if math.hypot(g["x"] - o["x"], g["y"] - o["y"]) < g["r"] + o["r"] + 16:
                    parent[root(g["id"])] = root(o["id"])
        walks = {}
        hole = np.zeros((self.h, self.w), np.uint8)
        for g in census:
            gid = g["id"]
            if gid in self.sprites:  # a drifting grain (v2+) keeps its own motion
                sp = self.sprites[gid]
            else:
                sp = _sprite(original, g)
                self.dsprites[gid] = sp
                cv2.circle(hole, (int(round(g["x"])), int(round(g["y"]))), int(math.ceil(g["r"] + 6)), 255, -1)
            S, al, x0, y0 = sp
            c = root(gid)
            if c not in walks:
                walks[c] = (_walk(rng, n, 2 * fpb, ref, dims=2) *
                            math.exp(rng.uniform(math.log(max(cfg.jitter_px[0], 1e-3)), math.log(cfg.jitter_px[1])))
                            if cfg.jitter_px[1] > 0 else None,
                            _walk(rng, n, 0.75 * cfg.focus_bins * fpb, ref) * rng.uniform(0.0, cfg.focus_grain_px)
                            if cfg.focus_grain_px > 0 else None)
            d = {"D": _focus_stack(S) if (cfg.focus_px > 0 or cfg.focus_grain_px > 0) else None,
                 "jit": walks[c][0] if gid in self.dsprites else None, "focus": walks[c][1], "c": None, "M": None}
            if cfg.body_change[1] > 0:
                germ = gid in first
                if rng.random() < (cfg.p_body if germ else cfg.p_body_idle):
                    start = (first[gid][0] + rng.uniform(*cfg.body_lead_bins) * fpb if germ
                             else rng.uniform(5.0, 0.9 * n / fpb) * fpb)
                    theta = first[gid][1] if germ else rng.uniform(0, 2 * np.pi)
                    final = float(rng.uniform(*cfg.body_change) * rng.choice([-1.0, 1.0]))
                    d["c"] = final * _ramp((k - start) / (rng.uniform(*cfg.body_bins) * fpb))
                    yy, xx = np.mgrid[0:S.shape[0], 0:S.shape[1]].astype(np.float32)
                    px, py = xx + x0 + 0.5 - g["x"], yy + y0 + 0.5 - g["y"]
                    dc = np.hypot(px, py)
                    inner = np.clip((g["r"] - 2.0 - dc) / 1.5, 0.0, 1.0)
                    bg = float(np.median(S[dc > g["r"] + 6])) if np.any(dc > g["r"] + 6) else float(np.median(S))
                    tilt = rng.uniform(0.0, 1.0) * (px * math.cos(theta) + py * math.sin(theta)) / g["r"]
                    d["M"] = (inner * (1.0 + tilt) * (S - bg)).astype(np.float32)  # cytoplasm gathers towards the pore
                    d["body_change"] = round(final, 3)
            self.dyn[gid] = d
        if hole.any():
            u8 = np.clip(np.round(self.background), 0, 255).astype(np.uint8)
            filled = cv2.inpaint(u8, hole, 9, cv2.INPAINT_TELEA).astype(np.float32)
            self.background = np.where(hole > 0, filled, self.background).astype(np.float32)
        if self.focus is not None:
            self.bg_focus = _focus_stack(self.background)
        for t in self.tubes:
            bc = self.dyn.get(t.grain["id"], {}).get("body_change")
            if bc is not None:
                t.info["body_change"] = bc

    def _grain_delta(self, gid: str, k: int):
        """v6: the change of grain ``gid``'s sprite at frame ``k`` (focus shift and interior change)."""
        d = self.dyn[gid]
        out = 0.0
        if d["D"] is not None:
            f = (self.focus[k] if self.focus is not None else 0.0) + (d["focus"][k] if d["focus"] is not None else 0.0)
            out = out + _focus_delta(d["D"], f, self.cfg.focus_max_px)
        if d["c"] is not None and d["c"][k] != 0.0:
            out = out + d["c"][k] * d["M"]
        return out

    def render(self, k: int) -> np.ndarray:
        cfg = self.cfg
        img = self.background * self.gain[k]
        if self.bg_focus is not None:
            img = img + _focus_delta(self.bg_focus, self.focus[k], cfg.focus_max_px) * self.gain[k]
        for gid, (sp, al, x0, y0) in self.sprites.items():
            dx, dy = self.moves[gid][k]
            if gid in self.dyn:
                sp = sp + self._grain_delta(gid, k)
            _paste(img, sp * self.gain[k], al, x0 + dx, y0 + dy)
        for gid, (sp, al, x0, y0) in self.dsprites.items():  # v6: the other grains' own change
            jit = self.dyn[gid]["jit"]
            jx, jy = (float(jit[k, 0]), float(jit[k, 1])) if jit is not None else (0.0, 0.0)
            _paste(img, (sp + self._grain_delta(gid, k)) * self.gain[k], al, x0 + jx, y0 + jy, cv2.INTER_CUBIC)
        for t, (lo, hi, xx, yy, s, d) in zip(self.tubes, self.maps):
            L = float(t.length(np.array([k]))[0])
            if L <= 0:
                continue
            ss, dd = s, d
            rot = t.rot is not None and abs(t.rot[k]) > 1e-3
            mv = t.move is not None and bool(np.any(np.abs(t.move[k]) > 1e-3))
            if t.anchor is not None and bool(np.any(np.abs(t.anchor[k]) > 0.25)):
                ss, dd = t.anchored_maps(k, xx, yy)
            elif t.sway is not None and abs(t.sway[k]) > 0.125 and not (rot or mv):
                ss, dd = t.swayed_maps(k, xx, yy)
            elif rot or mv:
                # look up the unmoved, unrotated tube at each pixel
                a = math.radians(-t.rot[k]) if rot else 0.0
                mx, my = t.move[k] if mv else (0.0, 0.0)
                gx, gy = t.grain["x"], t.grain["y"]
                px, py = xx - mx - gx, yy - my - gy
                rx = gx + math.cos(a) * px - math.sin(a) * py - lo[0]
                ry = gy + math.sin(a) * px + math.cos(a) * py - lo[1]
                rx, ry = rx.astype(np.float32), ry.astype(np.float32)
                ss = cv2.remap(s, rx, ry, cv2.INTER_NEAREST, borderValue=1e6)
                dd = cv2.remap(d, rx, ry, cv2.INTER_NEAREST, borderValue=1e6)
            blur = cfg.tip_blur_px
            if t.bulb > 0 or cfg.tip_round:
                self._draw_v6(img, t, k, L, lo, hi, xx, yy, ss, dd)
                continue
            on = (ss <= L + 3 * blur) & (dd < 6 * t.width)
            if not on.any():
                continue
            s_on = np.minimum(ss[on], L)  # beyond the apex the blur shows the apex's own look
            age = np.maximum(k - t.birth(s_on), 0.0)
            mature = 1.0 - np.exp(-age / t.tau) if t.tau > 0 else np.ones_like(age)
            if blur > 0:  # the tube's end is blurred by the optics: half contrast at the apex
                mature = mature * 0.5 * erfc((ss[on] - L) / (math.sqrt(2.0) * blur))
            prof = tube_profile(dd[on] / t.width, t.bright)
            if t.evolve_tau > 0:  # young tube: a dark line; the bright core comes with age
                wgt = 1.0 - np.exp(-age / t.evolve_tau)
                prof = wgt * prof + (1.0 - wgt) * tube_profile(dd[on] / t.width, False)
            patch = img[lo[1]:hi[1] + 1, lo[0]:hi[0] + 1]
            patch[on] += t.amp * prof * mature
        for g, phi, rad, sp, al, start in self.docks:
            if k < start:
                continue
            fade = min(1.0, (k - start) / cfg.frames_per_bin)
            mx, my = self.moves[g["id"]][k] if g["id"] in self.moves else (0.0, 0.0)
            cx = g["x"] + mx + (g["r"] + 0.7 * rad) * math.cos(phi)
            cy = g["y"] + my + (g["r"] + 0.7 * rad) * math.sin(phi)
            _paste(img, sp * self.gain[k], al * fade, cx - sp.shape[1] / 2, cy - sp.shape[0] / 2)
        for start, dur, p0, v, rad, con in self.debris:
            if start <= k < start + dur:
                c = p0 + v * (k - start)
                x0, x1 = int(max(0, c[0] - 3 * rad)), int(min(self.w, c[0] + 3 * rad))
                y0, y1 = int(max(0, c[1] - 3 * rad)), int(min(self.h, c[1] + 3 * rad))
                if x1 <= x0 or y1 <= y0:  # the blob has drifted out of the field
                    continue
                yy, xx = np.mgrid[y0:y1, x0:x1]
                img[y0:y1, x0:x1] -= con * np.exp(-((xx - c[0]) ** 2 + (yy - c[1]) ** 2) / (2 * rad ** 2))
        dx, dy = self.drift[k]
        img = cv2.warpAffine(img, np.float32([[1, 0, dx], [0, 1, dy]]), (self.w, self.h), flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REPLICATE)
        img = img + self.rng.standard_normal(img.shape, dtype=np.float32) * np.float32(cfg.noise_sigma)
        return np.clip(np.round(img), 0, 255).astype(np.uint8)

    def tip_width(self, t: Tube, bright: bool, L: float, s: np.ndarray) -> np.ndarray | float:
        """v6: the tube's width at arclength ``s`` when it is ``L`` long - wider towards the apex (a bulb),
        but never beyond TIP_WIDTH_MAX (so wide tubes and fat stubs are not blown up)."""
        a = max(0.0, min(t.width * (1.0 + t.bulb), max(t.width, TIP_WIDTH_MAX[bright])) / t.width - 1.0)
        if a <= 0:
            return t.width
        return t.width * (1.0 + a * np.exp(-np.clip(L - s, 0.0, None) / t.bulb_px))

    def tip_distance(self, t: Tube, bright: bool, L: float, s: np.ndarray, d: np.ndarray, w) -> np.ndarray:
        """v6: distance used for the cross-section: to the centreline, or beyond the dome's centre to that
        centre (a rounded, closed apex)."""
        if not self.cfg.tip_round:
            return d
        c = L - TIP_CAP[bright] * float(self.tip_width(t, bright, L, np.float64(L)))
        return np.where(s > c, np.hypot(d, s - c), d)

    @staticmethod
    def outside_grain(t: Tube, k: int, xx: np.ndarray, yy: np.ndarray) -> np.ndarray:
        """v6: 0 inside the grain, 1 outside its visible edge (a tube is not drawn over its own grain)."""
        gx, gy = t.grain["x"], t.grain["y"]
        for off in (t.move, t.anchor):
            if off is not None:
                gx, gy = gx + float(off[k][0]), gy + float(off[k][1])
        dc = np.hypot(xx - gx, yy - gy)
        return np.clip((dc - (t.grain["r"] - EDGE_IN[0])) / (EDGE_IN[0] - EDGE_IN[1]), 0.0, 1.0)

    def _draw_v6(self, img: np.ndarray, t: Tube, k: int, L: float, lo, hi, xx, yy, ss: np.ndarray,
                 dd: np.ndarray) -> None:
        cfg = self.cfg
        blur = cfg.tip_blur_px
        wmax = t.width * (1.0 + t.bulb)
        on = (ss <= L + max(3 * blur, 3 * wmax)) & (dd < 6 * wmax)
        if not on.any():
            return
        s_raw, d_raw = ss[on], dd[on]
        age = np.maximum(k - t.birth(np.minimum(s_raw, L)), 0.0)
        mature = 1.0 - np.exp(-age / t.tau) if t.tau > 0 else np.ones_like(age)
        if blur > 0:  # the tube's end is blurred by the optics: half contrast at the apex
            mature = mature * 0.5 * erfc((s_raw - L) / (math.sqrt(2.0) * blur))

        def look(bright: bool) -> np.ndarray:
            w = self.tip_width(t, bright, L, np.minimum(s_raw, L))
            return tube_profile(self.tip_distance(t, bright, L, s_raw, d_raw, w) / w, bright)
        prof = look(t.bright)
        if t.evolve_tau > 0:  # young tube: a dark line; the bright core comes with age
            wgt = 1.0 - np.exp(-age / t.evolve_tau)
            prof = wgt * prof + (1.0 - wgt) * look(False)
        patch = img[lo[1]:hi[1] + 1, lo[0]:hi[0] + 1]
        patch[on] += t.amp * prof * mature * self.outside_grain(t, k, xx[on], yy[on])

    def truth(self, name: str) -> dict:
        """Benchmark-format labels (reference coordinates, synthetic frame units)."""
        cfg, fpb = self.cfg, self.cfg.frames_per_bin
        n_bins = -(-cfg.n_frames // fpb)
        centres = np.array([b * fpb + fpb // 2 for b in range(n_bins)])
        grains, labels = {}, {}
        docked = {g["id"]: (start, phi) for g, phi, _, _, _, start in self.docks}
        second = {t.grain["id"]: t for t in self.tubes if t.second}  # census grain -> its second tube (cfg.p_second)
        for i, t in enumerate(self.tubes):
            if t.second:  # written with its grain's first tube: truth["second"]
                continue
            gid = f"s{i + 1:03d}" if t.scored else f"f{i + 1:03d}"
            grains[gid] = {**{k: t.grain[k] for k in ("x", "y", "r")}, "id": gid, "isolated": t.scored,
                           "source": "synthetic", "census_id": t.grain["id"]}
            L = t.length(centres.astype(float))
            visible = int(np.argmax(L >= 2.0)) if np.any(L >= 2.0) else None
            traces = {}
            for b in range(8, n_bins - 1, 12):
                traces[str(b)] = ({"state": "full", "length_px": round(float(L[b]), 3), "source_frame": int(centres[b])}
                                  if L[b] > 0 else {"state": "no_tube", "length_px": 0.0,
                                                    "source_frame": int(centres[b])})
            if visible is None:
                onset = {"verdict": "no_emergence_by_end"}
            else:
                onset = {"verdict": "emerged_within", "last_absent_frame": int(t.onset),
                         "first_visible_frame": int(centres[visible])}
            labels[gid] = {"onset": onset, "traces": traces,
                           "truth": {"onset_frame": float(t.onset), "rate_px_per_bin": t.rate * fpb,
                                     "lag_bins": t.lag / fpb, "tau_bins": t.tau / fpb, "bright_core": t.bright,
                                     "amplitude": t.amp, "rotates": t.rot is not None,
                                     "max_rotation_deg": float(np.abs(t.rot).max()) if t.rot is not None else 0.0,
                                     "final_length_px": float(L[-1]), "width": t.width, **t.info,
                                     "max_drift_px": (float(np.hypot(*t.move.T).max()) if t.move is not None
                                                      else float(np.hypot(*t.anchor.T).max()) if t.anchor is not None
                                                      else 0.0),
                                     "dock_frame": docked.get(t.grain["id"], (None,))[0],
                                     "path_rel": np.round(t.path[::8] - [t.grain["x"], t.grain["y"]], 2).tolist()}}
            if t.scored and t.grain["id"] in second:
                labels[gid]["truth"]["second"] = self._second_truth(second[t.grain["id"]], t, centres)
        for j, g in enumerate(self.controls):
            gid = f"c{j + 1:03d}"
            grains[gid] = {**{k: g[k] for k in ("x", "y", "r")}, "id": gid, "isolated": True, "source": "synthetic",
                           "census_id": g["id"]}
            labels[gid] = {"onset": {"verdict": "no_emergence_by_end"},
                           "traces": {str(b): {"state": "no_tube", "length_px": 0.0, "source_frame": int(centres[b])}
                                      for b in range(8, n_bins - 1, 24)},
                           "truth": {"dock_frame": docked.get(g["id"], (None,))[0],
                                     "max_drift_px": (float(np.hypot(*self.moves[g["id"]].T).max())
                                                      if g["id"] in self.moves else 0.0),
                                     "anchored": g["id"] in self.anchored, "arriving": g["id"] in self.arriving,
                                     **({"body_change": self.dyn.get(g["id"], {}).get("body_change")}
                                        if self.dyn else {})}}
        quiet = {**_V6_DEFAULTS, **_LATER_DEFAULTS}  # options not written while at their defaults
        config = {k: v for k, v in asdict(cfg).items() if k not in quiet or v != quiet[k]}
        return {"schema": "sparsetrack.bench.v1", "origin": f"synthetic movie {name}", "config": config,
                "frames_per_bin": fpb, "n_bins": n_bins, "grains": grains, "labels": labels,
                "retest": {"grains": [], "labels": {}}}

    def _second_truth(self, t: Tube, first: Tube, centres: np.ndarray) -> dict:
        """A second tube's truth, kept under its grain's label as ``truth["second"]``: timing, look and route as the
        first tube's own entries, where it leaves the rim ("exit_deg": degrees in image axes, 0 = +x, 90 = +y, down
        on screen; of the tube as drawn at the end, when a turning grain is back at 0), how far round the rim that
        is from the first tube's exit, and its length at every bin (the first tube has a trace every 12 bins)."""
        fpb, g = self.cfg.frames_per_bin, t.grain
        L = t.length(centres.astype(float))
        visible = int(np.argmax(L >= 2.0)) if np.any(L >= 2.0) else None

        def exit_deg(q: Tube) -> float:
            return math.degrees(math.atan2(q.path[0, 1] - g["y"], q.path[0, 0] - g["x"])) % 360.0
        return {"onset_frame": float(t.onset), "first_visible_frame": None if visible is None else int(centres[visible]),
                "rate_px_per_bin": t.rate * fpb, "lag_bins": t.lag / fpb, "tau_bins": t.tau / fpb,
                "bright_core": t.bright, "amplitude": t.amp, "final_length_px": float(L[-1]), "width": t.width,
                **t.info, "exit_deg": round(exit_deg(t), 2), "first_exit_deg": round(exit_deg(first), 2),
                "separation_deg": round(abs((exit_deg(t) - exit_deg(first) + 180.0) % 360.0 - 180.0), 2),
                "length_px": np.round(L, 2).tolist(),
                "path_rel": np.round(t.path[::8] - [g["x"], g["y"]], 2).tolist()}


def make_direct_cache(cache_dir: str | Path, out_cache: str | Path, cfg: SynthConfig, name: str = "synth",
                      log=print) -> Path:
    """No-codec control: bin the rendered frames straight into a cache (no encoding at all)."""
    out_cache = Path(out_cache)
    out_cache.mkdir(parents=True, exist_ok=True)
    started = time.time()
    scene = Scene(cache_dir, cfg)
    counts = stack.build_bins(((k, scene.render(k)) for k in range(cfg.n_frames)), cfg.n_frames, cfg.frames_per_bin,
                              (scene.h, scene.w), out_cache / "bins.npy")
    bins = np.load(out_cache / "bins.npy", mmap_mode="r")
    shifts, raw, outlier = stack.estimate_shifts(bins, ref_bins=3)
    meta = {"schema": stack.SCHEMA, "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "movie": {"path": f"(direct render of {name})", "name": f"{name}_direct", "size_bytes": 0,
                      "width": scene.w, "height": scene.h, "n_frames": cfg.n_frames},
            "frames_per_bin": cfg.frames_per_bin, "n_bins": int(len(counts)), "keyframes_per_bin": counts.tolist(),
            "ref_bins": 3, "ref_start": 0, "shifts": np.round(shifts, 3).tolist(),
            "raw_shifts": np.round(raw, 3).tolist(), "shift_outlier_bins": [], "jump_bins": []}
    (out_cache / "meta.json").write_text(json.dumps(meta, indent=1))
    from .cli import write_census
    write_census(out_cache, 3, False)
    (out_cache.parent / f"{name}_truth.json").write_text(json.dumps(scene.truth(name)))
    log(f"{name}: direct (no-codec) cache in {time.time() - started:.0f} s -> {out_cache}")
    return out_cache


def make_movie(cache_dir: str | Path, out_dir: str | Path, cfg: SynthConfig, name: str = "synth", log=print) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    scene = Scene(cache_dir, cfg)
    log(f"{name}: {len(scene.tubes)} growing tubes, {len(scene.controls)} controls "
        f"({sum(t.rot is not None for t in scene.tubes)} rotating)")
    movie = out_dir / f"{name}.{'mp4' if cfg.encode else 'mkv'}"
    codec = (["-c:v", "libx264", "-preset", "medium", "-b:v", "12000k", "-x264-params", X264, "-pix_fmt", "yuv420p"]
             if cfg.encode else ["-c:v", "ffv1", "-pix_fmt", "gray"])
    cmd = [FFMPEG, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{scene.w}x{scene.h}",
           "-r", "14/12", "-i", "-", *codec, str(movie)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        for k in range(cfg.n_frames):
            proc.stdin.write(scene.render(k).tobytes())
    finally:
        proc.stdin.close()
        proc.wait()
    (out_dir / f"{name}_truth.json").write_text(json.dumps(scene.truth(name)))
    log(f"{name}: rendered and encoded {cfg.n_frames} frames in {time.time() - started:.0f} s -> {movie}")
    return movie
