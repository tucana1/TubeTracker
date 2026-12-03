"""Where a tube starts without the keypoint network: the two rules the tracker has, and two simple fits.

- census: the census circle (radius r from the Hough transform) along the exit direction.
- edge: the tracker's rule (``sparsetrack/tiptraj.py``): r + the grain's visible edge there, ``analyze.exit_edge`` on
  the mean of the first three bins, read at the nearest of 72 directions and clipped to +/- ``EDGE_CLIP`` px
  (``lengths()``).
- edge, calibrated: a + b x that offset, (a, b) fitted on the training movies (least absolute deviations).
- rim profile ridge (the simple learned alternative): the exit's radial offset regressed on oriented radial profiles of
  the version 3 inputs at the trace's bin (``rim_profiles``), ridge strength chosen by grouped cross-validation over the
  training movies' grains.
All four place the exit ON a given direction (the annotator's exit angle, or the tracker's tip direction): they answer
"how far out", never "which way".
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from sparsetrack.analyze import exit_edge
from sparsetrack.tiptraj import WEIGHTS

EDGE_CLIP = float(WEIGHTS["edge_clip"])
RHO = np.arange(-12.0, 10.01, 0.5)            # radial samples round r (px)
PHI_MID = np.deg2rad(np.arange(-8.0, 8.01, 4.0))
PHI_SIDE = np.deg2rad(np.concatenate([np.arange(-40.0, -15.9, 4.0), np.arange(16.0, 40.01, 4.0)]))
PROFILE_HALF = 40
ALPHAS = (3.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0)
DR_CLIP = 6.0                                  # targets of the fits are clipped here (tubes from inside the outline)


def edges72(src, cx: float, cy: float, r: float) -> np.ndarray:
    """The visible-edge offsets the tracker keeps per grain (``tiptraj.candidates``): 72 directions, 5 degrees apart,
    from the mean of the first three bins centred on the grain where it is then."""
    early = np.mean([np.nan_to_num(src.R.crop(k, cx, cy, 64)) for k in range(src.rs, src.rs + 3)], axis=0)
    return np.array([exit_edge(early, 63.5, r, math.radians(5.0 * k)) for k in range(72)])


def edge_at(edges: np.ndarray, theta: float) -> float:
    return float(edges[int(round(math.degrees(theta) % 360 / 5.0)) % 72])


def rim_profiles(src, b: int, centre, r: float, theta: float) -> np.ndarray:
    """Oriented radial profiles of the version 3 inputs of bin b: per channel the median over the directions within
    +/- 8 degrees of ``theta`` and the mean over the flanks 16-40 degrees either side, at r - 12 .. r + 10 px from
    ``centre``; (5 x 2 x 45,) flattened."""
    cx, cy = float(round(centre[0])), float(round(centre[1]))
    x = src.inputs3(b, cx, cy, PROFILE_HALF)
    g = np.asarray(centre, float) - (np.array([cx, cy]) - PROFILE_HALF + 0.5)
    out = []
    for phis, red in ((PHI_MID, np.median), (PHI_SIDE, np.mean)):
        a = theta + phis
        xs = (g[0] + (r + RHO)[None] * np.cos(a)[:, None]).astype(np.float32)
        ys = (g[1] + (r + RHO)[None] * np.sin(a)[:, None]).astype(np.float32)
        out.append(np.stack([red(cv2.remap(ch, xs, ys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), axis=0)
                             for ch in x]))
    return np.stack(out, 1).reshape(-1).astype(np.float32)


class Ridge:
    """Ridge regression on standardised features, its strength chosen by grouped cross-validation (groups = grains)."""

    def fit(self, X: np.ndarray, y: np.ndarray, groups: np.ndarray, alphas=ALPHAS, folds: int = 5, seed: int = 0):
        X, y = np.asarray(X, np.float64), np.clip(np.asarray(y, np.float64), -DR_CLIP, DR_CLIP)
        ug = np.unique(groups)
        part = np.random.default_rng(seed).permutation(len(ug)) % folds
        fold = part[np.searchsorted(ug, groups)]
        cv = {}
        for a in alphas:
            err = []
            for k in range(folds):
                tr, te = fold != k, fold == k
                if te.any() and tr.any():
                    err.extend(np.abs(self._solve(X[tr], y[tr], a)(X[te]) - y[te]))
            cv[a] = float(np.median(err))
        self.alpha = min(cv, key=cv.get)
        self.cv = cv
        self.predict = self._solve(X, y, self.alpha)
        return self

    @staticmethod
    def _solve(X, y, alpha):
        mu, sd = X.mean(0), X.std(0) + 1e-6
        Z = (X - mu) / sd
        ym = y.mean()
        # dual form: fewer samples than features
        K = Z @ Z.T
        w = Z.T @ np.linalg.solve(K + alpha * np.eye(len(Z)), y - ym)
        return lambda Xn: ((np.asarray(Xn, np.float64) - mu) / sd) @ w + ym


def fit_line(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """(a, b) of y ~ a + b x by least absolute deviations (iteratively reweighted least squares), y clipped."""
    x, y = np.asarray(x, float), np.clip(np.asarray(y, float), -DR_CLIP, DR_CLIP)
    A = np.stack([np.ones_like(x), x], 1)
    w = np.ones_like(x)
    for _ in range(50):
        coef = np.linalg.lstsq(A * w[:, None], y * w, rcond=None)[0]
        w = 1.0 / np.sqrt(np.maximum(np.abs(y - A @ coef), 1e-3))
    return float(coef[0]), float(coef[1])
