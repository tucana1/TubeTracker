"""Movies at another magnification: the grain size is measured, the frames resized, lengths given in the movie's pixels."""
import json

import cv2
import numpy as np
import pytest

from sparsetrack import grains, stack
from tubetracker.app.units import Units


@pytest.fixture(scope="module")
def field():
    """The example movie's first frames, averaged, at another magnification (its ten grains: about 14 px radius)."""
    import itertools
    from pathlib import Path
    from sparsetrack import video
    if video.FFMPEG == "ffmpeg":
        pytest.skip("no ffmpeg")
    info = video.probe(Path(__file__).resolve().parents[1] / "packaging/example/Example_movie.mp4")
    ref = np.mean([im.astype(np.float32) for _, im in itertools.islice(video.iter_keyframes(info), 25)], axis=0)
    return lambda z: cv2.resize(ref, None, fx=z, fy=z, interpolation=cv2.INTER_AREA if z < 1 else cv2.INTER_CUBIC)


def test_movies_like_the_labs_are_taken_as_they_are(field):
    for z in (0.8, 0.9, 1.0):
        f, r, n = grains.find_zoom(field(z))
        assert f == 1.0 and n >= 8 and r == pytest.approx(14.0 * z, rel=0.12)


@pytest.mark.parametrize("z", [0.5, 0.65, 1.6, 2.5])
def test_the_grain_size_is_found_at_other_magnifications(field, z):
    f, r, n = grains.find_zoom(field(z))
    assert n >= 8 and r == pytest.approx(14.0 * z, rel=0.12) and f == pytest.approx(12.7 / r)


def test_no_grains_no_resizing():
    rng = np.random.default_rng(0)
    assert grains.find_zoom(rng.normal(180, 2, (480, 640)).astype(np.float32))[0] == 1.0


def test_a_movie_of_big_grains_is_prepared_resized(field, tmp_path, monkeypatch):
    frames = [(i, field(1.6)) for i in range(60)]
    info = stack.MovieInfo("m", frames[0][1].shape[1], frames[0][1].shape[0], 60, 10.0, tuple(range(60)))
    monkeypatch.setattr(stack, "probe", lambda p: info)
    monkeypatch.setattr(stack, "iter_keyframes", lambda i: iter(frames))
    monkeypatch.setattr(stack, "movie_identity", lambda p: {"name": "m", "path": "m"})
    meta = stack.prepare("m", tmp_path, frames_per_bin=5, log=lambda *a: None)
    assert meta["zoom"] == pytest.approx(12.7 / 22.4, rel=0.12) and meta["movie"]["source_width"] == info.width
    bins, _ = stack.load(tmp_path)
    assert bins.shape[1:] == (meta["movie"]["height"], meta["movie"]["width"])
    found = grains.detect(np.asarray(bins[0], np.float32), flatfield=True)
    assert len(found) == 10 and 10 <= np.median([g["r"] for g in found]) <= 15
    assert json.loads((tmp_path / "meta.json").read_text())["zoom"] == meta["zoom"]


def test_lengths_come_back_in_the_movies_own_pixels():
    plain, half = Units(2.0, 0.5), Units(2.0, 0.5, zoom=0.5)
    assert half.um(10) == 2 * plain.um(10) == 10.0 and half.length_unit == "µm"
    assert half.rate(0.1) == pytest.approx(2 * plain.rate(0.1)) and half.pair() == (1.0, 2.0)
    assert Units(zoom=0.5).length(10) == 20.0 and Units(zoom=0.5).length_unit == "px"
