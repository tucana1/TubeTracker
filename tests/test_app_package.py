"""What the packaged app relies on: reading movies with the bundled ffmpeg alone, the example, folders of its own for
movies of the same name."""
import shutil
from pathlib import Path

import pytest

from sparsetrack import video
from tubetracker.app import system
from tubetracker.app.runfolder import folder_for, movie_frame_count

EXAMPLE = Path(__file__).resolve().parents[1] / "packaging" / "example" / "Example_movie.mp4"


@pytest.mark.parametrize("movie", [EXAMPLE, EXAMPLE.parents[2] / "sample_movie.avi"])
def test_bundled_ffmpeg_reads_what_ffprobe_reads(movie, monkeypatch):
    ffmpeg = pytest.importorskip("imageio_ffmpeg").get_ffmpeg_exe()
    with_probe = video.probe(movie) if video.FFPROBE else None
    monkeypatch.setattr(video, "FFMPEG", ffmpeg)
    monkeypatch.setattr(video, "FFPROBE", None)
    alone = video.probe(movie)
    assert with_probe is None or alone == with_probe
    assert alone.n_frames == movie_frame_count(movie) > 100 and alone.keyframes[0] == 0


def test_not_a_movie_is_said_plainly(tmp_path, monkeypatch):
    ffmpeg = pytest.importorskip("imageio_ffmpeg").get_ffmpeg_exe()
    monkeypatch.setattr(video, "FFMPEG", ffmpeg)
    monkeypatch.setattr(video, "FFPROBE", None)
    (tmp_path / "broken.mp4").write_bytes(b"not a movie")
    with pytest.raises(RuntimeError, match="could not be read"):
        video.probe(tmp_path / "broken.mp4")


def test_same_name_other_movie_gets_its_own_folder(tmp_path):
    runs = tmp_path / "runs"
    for day, content in (("mon", b"a" * 10), ("tue", b"b" * 20)):
        (tmp_path / day).mkdir()
        (tmp_path / day / "movie.mp4").write_bytes(content)
    monday, tuesday = tmp_path / "mon" / "movie.mp4", tmp_path / "tue" / "movie.mp4"
    first = folder_for(monday, runs)
    first.save_setup({"movie": str(monday), "movie_size": 10})
    second = folder_for(tuesday, runs)
    assert first.root.name == "movie" and second.root.name == "movie-2"
    second.save_setup({"movie": str(tuesday), "movie_size": 20})
    assert folder_for(tuesday, runs).root == second.root
    shutil.move(monday, tmp_path / "movie.mp4")  # moved: still the same movie
    assert folder_for(tmp_path / "movie.mp4", runs).root == first.root


def test_shortcuts_follow_the_computer(monkeypatch):
    monkeypatch.setattr(system, "MAC", True)
    assert system.keys("Undo (Cmd-Z)") == "Undo (Cmd-Z)"
    monkeypatch.setattr(system, "MAC", False)
    assert system.keys("Undo (Cmd-Z)") == "Undo (Ctrl-Z)"
