"""Makes the example movie the packaged app offers on its start screen: wholly computer-generated (drawn grains, not
the lab's images), small and quick to analyse.

    python packaging/make_example.py packaging/example/Example_movie.mp4
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sparsetrack import cli, stack, synth  # noqa: E402

W, H, SEED = 800, 640, 11
GRID = [(130, 120), (330, 95), (560, 130), (700, 270), (110, 330), (330, 320), (520, 400), (170, 530), (400, 540),
        (665, 540)]


def field(rng) -> np.ndarray:
    """An empty field with uneven light, and grains: a dark rim round a paler, shaded body."""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    img = 182 + 12 * np.sin(xx / W * 2.2) - 9 * (yy / H)
    img += cv2.GaussianBlur(rng.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 25) * 60
    for x, y in GRID:
        x, y = x + rng.uniform(-18, 18), y + rng.uniform(-18, 18)
        r, a, sq = rng.uniform(11.5, 13.5), rng.uniform(0, np.pi), rng.uniform(0.93, 1.0)
        u, v = (xx - x) * np.cos(a) + (yy - y) * np.sin(a), -(xx - x) * np.sin(a) + (yy - y) * np.cos(a)
        d = np.hypot(u, v / sq)
        inside = np.clip((r - d) / 1.5, 0, 1)
        spot = np.exp(-((u - 2) ** 2 + (v + 2) ** 2) / (2 * (0.4 * r) ** 2))
        img = img * (1 - inside) + inside * (88 + 70 * spot)
        img -= 95 * np.exp(-((d - r) / 2.2) ** 2)
    return np.clip(img + rng.normal(0, 1.2, img.shape), 0, 255).astype(np.float32)


def main(out: Path) -> None:
    rng = np.random.default_rng(SEED)
    with tempfile.TemporaryDirectory() as tmp:
        cache = Path(tmp) / "cache"
        cache.mkdir()
        img = field(rng)
        np.save(cache / "bins.npy", np.stack([img] * 4).astype(np.float32))
        (cache / "meta.json").write_text(json.dumps({"schema": stack.SCHEMA, "n_bins": 4, "ref_start": 0, "frames_per_bin": 25,
                                                     "shifts": [[0.0, 0.0]] * 4, "movie": {"n_frames": 100}}))
        cli.write_census(cache, 3, True)
        cfg = synth.preset("v5", seed=SEED, n_frames=2200, frames_per_bin=12, p_germinate=0.85, p_dock=0.0, p_free=0.0,
                           p_curl=0.1, p_stub=0.0, p_arrive=0.0, p_move=0.0, p_anchor=0.0, p_sway=0.0, p_rotate=0.0, max_length=260.0,
                           rate_px_per_bin=(1.0, 2.2), amplitude=(2.2, 3.2))
        movie = synth.make_movie(cache, Path(tmp) / "out", cfg, "example")
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(movie), out)
    print(out, f"{out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
